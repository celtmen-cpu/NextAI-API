"""NextAI-API: a lightweight, OpenAI-compatible HTTP inference server."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .config import MODEL_CONTEXT_LENGTH, get_settings
from .inference import (
    EmptyPromptError,
    InferenceEngine,
    ModelNotReadyError,
    QueueTimeoutError,
)
from .schemas import (
    AssistantMessage,
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    QueueStatus,
    RootInfo,
    Usage,
)

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

logger = logging.getLogger("nextai.api")
engine = InferenceEngine(settings)
STARTED_AT = time.time()

DESCRIPTION = (
    "Self-hosted AI API for HuggingFaceTB/SmolLM2-135M-Instruct. "
    "Chat responses follow the OpenAI chat.completion format."
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Starting NextAI-API %s", __version__)
    logger.info("Model: %s", settings.model_id)
    try:
        await asyncio.to_thread(engine.load)
    except Exception:
        logger.exception("The model could not be loaded. The server will stop.")
        raise
    logger.info(
        "Server ready on %s with %s (%s)",
        engine.device_name,
        engine.dtype_name,
        "/docs",
    )
    try:
        yield
    finally:
        engine.unload()
        logger.info("Model unloaded. NextAI-API stopped.")


app = FastAPI(
    title="NextAI-API",
    version=__version__,
    summary="Lightweight OpenAI-compatible AI API",
    description=DESCRIPTION,
    lifespan=lifespan,
)

_cors_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,
)


def _error(
    status_code: int,
    message: str,
    error_type: str,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        message = str(first.get("msg", "Invalid value"))
        if location:
            message = f"{location}: {message}"
    else:
        message = "Invalid request body"
    return _error(422, message, "invalid_request_error", "validation_error")


@app.exception_handler(HTTPException)
async def _http_error_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request failed"
    error_type = "server_error" if exc.status_code >= 500 else "invalid_request_error"
    headers = dict(exc.headers) if exc.headers else None
    return _error(exc.status_code, message, error_type, headers=headers)


@app.exception_handler(Exception)
async def _unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error", exc_info=exc)
    return _error(500, "Internal server error", "server_error", "internal_error")


def _require_ready() -> None:
    if not engine.ready:
        raise HTTPException(status_code=503, detail="The model is still loading. Retry in a few seconds.")


def _validate_model_name(requested: str | None) -> None:
    if requested is None:
        return
    if requested not in {"default", settings.model_id}:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{requested}' is not available. Call GET /models to list models.",
        )


def _generation_error(exc: EmptyPromptError | ModelNotReadyError | QueueTimeoutError) -> HTTPException:
    if isinstance(exc, EmptyPromptError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(
        status_code=503,
        detail=str(exc),
        headers={"Retry-After": "10"},
    )


@app.get("/", response_model=RootInfo, tags=["meta"], summary="API information")
async def root() -> RootInfo:
    return RootInfo(
        name="NextAI-API",
        version=__version__,
        description=DESCRIPTION,
        model=settings.model_id,
        device=engine.device_name,
        dtype=engine.dtype_name,
        docs="/docs",
        endpoints=[
            "GET /",
            "GET /health",
            "GET /models",
            "POST /v1/chat/completions",
            "POST /v1/generate",
        ],
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"], summary="Server health")
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if engine.ready else "loading",
        uptime_seconds=round(time.time() - STARTED_AT, 3),
        model=settings.model_id,
        model_loaded=engine.ready,
        device=engine.device_name,
        dtype=engine.dtype_name,
        queue=QueueStatus(**engine.queue_stats()),
    )


@app.get("/models", response_model=ModelsResponse, tags=["meta"], summary="Available models")
async def models() -> ModelsResponse:
    _require_ready()
    return ModelsResponse(
        data=[
            ModelInfo(
                id=settings.model_id,
                created=int(engine.loaded_at or STARTED_AT),
                context_length=MODEL_CONTEXT_LENGTH,
                max_input_tokens=settings.max_input_tokens,
                max_output_tokens=settings.max_new_tokens_limit,
                dtype=engine.dtype_name,
            )
        ]
    )


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["inference"],
    summary="Chat completion (OpenAI-compatible)",
)
async def chat_completions(payload: ChatCompletionRequest) -> ChatCompletionResponse:
    _require_ready()
    _validate_model_name(payload.model)
    try:
        result = await engine.chat(
            payload.messages,
            max_new_tokens=payload.max_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k=payload.top_k,
            repetition_penalty=payload.repetition_penalty,
        )
    except (EmptyPromptError, ModelNotReadyError, QueueTimeoutError) as exc:
        raise _generation_error(exc) from exc

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=settings.model_id,
        choices=[
            ChatChoice(
                index=0,
                message=AssistantMessage(content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
    )


@app.post(
    "/v1/generate",
    response_model=GenerateResponse,
    tags=["inference"],
    summary="Plain text generation",
)
async def generate(payload: GenerateRequest) -> GenerateResponse:
    _require_ready()
    try:
        result = await engine.generate(
            payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k=payload.top_k,
            repetition_penalty=payload.repetition_penalty,
        )
    except (EmptyPromptError, ModelNotReadyError, QueueTimeoutError) as exc:
        raise _generation_error(exc) from exc

    return GenerateResponse(
        model=settings.model_id,
        created=int(time.time()),
        text=result.text,
        finish_reason=result.finish_reason,
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
    )
