"""Pydantic request and response models for the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "user", "assistant"]
FinishReason = Literal["stop", "length"]


class ChatMessage(BaseModel):
    """One message of an OpenAI-compatible conversation."""

    role: Role
    content: str = Field(..., min_length=1, max_length=32_000, description="Text of the message.")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat request. Unknown fields are ignored."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                    "messages": [
                        {"role": "system", "content": "You are a concise assistant."},
                        {"role": "user", "content": "What is the capital of France?"},
                    ],
                    "max_tokens": 64,
                    "temperature": 0.2,
                }
            ]
        },
    )

    model: str | None = Field(
        None, description="Model id or 'default'. The only served model is returned by GET /models."
    )
    messages: list[ChatMessage] = Field(
        ..., min_length=1, max_length=64, description="Conversation history, oldest first."
    )
    temperature: float | None = Field(
        None, ge=0.0, le=2.0, description="0 uses greedy decoding. Default comes from the server."
    )
    top_p: float | None = Field(None, gt=0.0, le=1.0, description="Nucleus sampling probability.")
    top_k: int | None = Field(None, ge=0, le=100, description="0 disables top-k filtering.")
    max_tokens: int | None = Field(
        None, ge=1, description="Maximum new tokens. The server caps it at MAX_NEW_TOKENS_LIMIT."
    )
    repetition_penalty: float | None = Field(None, gt=0.0, le=3.0)
    stream: bool = Field(False, description="Streaming is not supported. Must be false.")

    @model_validator(mode="after")
    def _reject_stream(self) -> "ChatCompletionRequest":
        if self.stream:
            raise ValueError("stream=true is not supported; send stream=false")
        return self


class GenerateRequest(BaseModel):
    """Plain text generation request."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "prompt": "The Sun is a star that",
                    "max_new_tokens": 48,
                    "temperature": 0.7,
                }
            ]
        },
    )

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32_000,
        description="Instruction sent to the model as one user message.",
    )
    max_new_tokens: int | None = Field(
        None, ge=1, description="Maximum new tokens. The server caps it at MAX_NEW_TOKENS_LIMIT."
    )
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = Field(None, ge=0, le=100)
    repetition_penalty: float | None = Field(None, gt=0.0, le=3.0)


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    index: int
    message: AssistantMessage
    finish_reason: FinishReason


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage


class GenerateResponse(BaseModel):
    model: str
    created: int
    text: str
    finish_reason: FinishReason
    usage: Usage


class QueueStatus(BaseModel):
    active: int = Field(..., description="Generations currently running.")
    waiting: int = Field(..., description="Requests waiting for a free generation slot.")
    max_concurrent: int = Field(..., description="Maximum number of parallel generations.")


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    uptime_seconds: float
    model: str
    model_loaded: bool
    device: str
    dtype: str
    queue: QueueStatus


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "nextai"
    context_length: int
    max_input_tokens: int
    max_output_tokens: int
    dtype: str


class ModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


class RootInfo(BaseModel):
    name: str
    version: str
    description: str
    model: str
    device: str
    dtype: str
    docs: str
    endpoints: list[str]
