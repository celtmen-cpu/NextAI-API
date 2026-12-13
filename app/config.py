"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

# Load .env before transformers / huggingface_hub are imported, so that
# variables such as HF_HOME are visible to them.
load_dotenv()

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_CONTEXT_LENGTH = 8192
ALLOWED_DTYPES = ("auto", "float16", "float32", "bfloat16")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """All tunable values of the server."""

    model_id: str
    model_revision: str | None
    device: str
    dtype: str
    max_input_tokens: int
    max_new_tokens: int
    max_new_tokens_limit: int
    max_concurrent_generations: int
    queue_timeout_seconds: float
    torch_num_threads: int
    default_temperature: float
    default_top_p: float
    default_top_k: int
    default_repetition_penalty: float
    log_level: str
    cors_origins: str

    @classmethod
    def from_env(cls) -> "Settings":
        model_id = _env("MODEL_ID", DEFAULT_MODEL_ID) or DEFAULT_MODEL_ID

        device = (_env("DEVICE", "cpu") or "cpu").lower()
        if device != "cpu" and not device.startswith(("cuda", "mps")):
            raise ValueError(f"DEVICE must be cpu, cuda, cuda:N or mps, got {device!r}")

        dtype = (_env("DTYPE", "auto") or "auto").lower()
        if dtype not in ALLOWED_DTYPES:
            raise ValueError(f"DTYPE must be one of {', '.join(ALLOWED_DTYPES)}, got {dtype!r}")

        max_new_tokens_limit = _env_int(
            "MAX_NEW_TOKENS_LIMIT", 512, minimum=1, maximum=MODEL_CONTEXT_LENGTH
        )
        max_new_tokens = _env_int(
            "MAX_NEW_TOKENS", 256, minimum=1, maximum=max_new_tokens_limit
        )
        max_input_tokens = _env_int(
            "MAX_INPUT_TOKENS", 1024, minimum=1, maximum=MODEL_CONTEXT_LENGTH
        )
        if max_input_tokens + max_new_tokens_limit > MODEL_CONTEXT_LENGTH:
            raise ValueError(
                "MAX_INPUT_TOKENS + MAX_NEW_TOKENS_LIMIT must not exceed "
                f"the model context length ({MODEL_CONTEXT_LENGTH})"
            )

        log_level = (_env("LOG_LEVEL", "INFO") or "INFO").upper()
        if log_level not in LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}, got {log_level!r}")

        return cls(
            model_id=model_id,
            model_revision=_env("MODEL_REVISION"),
            device=device,
            dtype=dtype,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
            max_new_tokens_limit=max_new_tokens_limit,
            max_concurrent_generations=_env_int(
                "MAX_CONCURRENT_GENERATIONS", 1, minimum=1, maximum=16
            ),
            queue_timeout_seconds=_env_float(
                "QUEUE_TIMEOUT_SECONDS", 120.0, minimum=1.0, maximum=3600.0
            ),
            torch_num_threads=_env_int("TORCH_NUM_THREADS", 2, minimum=1, maximum=64),
            default_temperature=_env_float(
                "DEFAULT_TEMPERATURE", 0.7, minimum=0.0, maximum=2.0
            ),
            default_top_p=_env_float("DEFAULT_TOP_P", 0.95, minimum=0.01, maximum=1.0),
            default_top_k=_env_int("DEFAULT_TOP_K", 50, minimum=0, maximum=100),
            default_repetition_penalty=_env_float(
                "DEFAULT_REPETITION_PENALTY", 1.1, minimum=0.1, maximum=3.0
            ),
            log_level=log_level,
            cors_origins=_env("CORS_ORIGINS", "*") or "*",
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the settings once, so every module sees the same values."""

    return Settings.from_env()
