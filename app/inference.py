"""Model loading and serialized text generation."""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .config import Settings
from .schemas import ChatMessage

logger = logging.getLogger(__name__)

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}


class InferenceError(Exception):
    """Base class for errors raised by the inference layer."""


class ModelNotReadyError(InferenceError):
    """Raised when a generation is requested before the model is loaded."""


class EmptyPromptError(InferenceError):
    """Raised when a request produces no tokens to send to the model."""


class QueueTimeoutError(InferenceError):
    """Raised when a request waits too long for a free generation slot."""


@dataclass(frozen=True, slots=True)
class GenerationParams:
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    latency_ms: float


def _dtype_is_usable(dtype: torch.dtype) -> bool:
    """Check that basic float operations work with this dtype on this machine."""

    try:
        sample = torch.randn(8, 8, dtype=dtype)
        output = torch.softmax(sample @ sample, dim=-1)
        return bool(torch.isfinite(output).all())
    except (RuntimeError, TypeError):
        return False


def resolve_torch_dtype(name: str) -> torch.dtype:
    """Map DTYPE to a torch dtype. 'auto' prefers float16 when it is usable."""

    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "auto":
        if _dtype_is_usable(torch.float16):
            logger.info("DTYPE=auto selected float16")
            return torch.float16
        logger.info("DTYPE=auto selected float32 because float16 is not usable")
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


class InferenceEngine:
    """Loads the model once and limits how many generations run at the same time."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._device = torch.device(settings.device)
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._dtype: torch.dtype | None = None
        self._eos_token_ids: list[int] = []
        self._pad_token_id = 0
        self._loaded_at: float | None = None
        self._state_lock = threading.Lock()
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_generations)
        self._active = 0
        self._waiting = 0

    @property
    def ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def device_name(self) -> str:
        return str(self._device)

    @property
    def dtype_name(self) -> str:
        if self._dtype is None:
            return "unknown"
        return _DTYPE_NAMES.get(self._dtype, str(self._dtype))

    @property
    def loaded_at(self) -> float | None:
        return self._loaded_at

    def queue_stats(self) -> dict[str, int]:
        return {
            "active": self._active,
            "waiting": self._waiting,
            "max_concurrent": self._settings.max_concurrent_generations,
        }

    def load(self) -> None:
        """Download the model if needed and load it on CPU (or the configured device)."""

        if self.ready:
            return
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DEVICE requests CUDA, but CUDA is not available")
        if self._device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("DEVICE requests MPS, but MPS is not available")

        torch.set_num_threads(self._settings.torch_num_threads)
        dtype = resolve_torch_dtype(self._settings.dtype)
        started = time.perf_counter()
        logger.info(
            "Downloading/loading %s (revision=%s, dtype=%s, device=%s). "
            "The first start downloads the model weights.",
            self._settings.model_id,
            self._settings.model_revision or "default",
            _DTYPE_NAMES.get(dtype, str(dtype)),
            self._device,
        )

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self._settings.model_id,
                revision=self._settings.model_revision,
                use_fast=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                self._settings.model_id,
                revision=self._settings.model_revision,
                torch_dtype=dtype,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Cannot download or load model '{self._settings.model_id}'. "
                "Check the network, the Hugging Face cache directory (HF_HOME) and its permissions."
            ) from exc

        model.to(self._device)
        model.eval()

        # Keep the end of long conversations when the input is truncated,
        # because the last user message is the most important one.
        tokenizer.truncation_side = "left"

        eos_ids: list[int] = []
        if tokenizer.eos_token_id is not None:
            eos_ids.append(int(tokenizer.eos_token_id))
        if "<|im_end|>" in tokenizer.get_vocab():
            im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
            if im_end_id not in eos_ids:
                eos_ids.append(im_end_id)

        with self._state_lock:
            self._tokenizer = tokenizer
            self._model = model
            self._dtype = dtype
            self._eos_token_ids = eos_ids
            self._pad_token_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
            self._loaded_at = time.time()

        logger.info(
            "Model %s loaded in %.1f s (dtype=%s, device=%s, threads=%d)",
            self._settings.model_id,
            time.perf_counter() - started,
            self.dtype_name,
            self._device,
            self._settings.torch_num_threads,
        )

    def unload(self) -> None:
        """Release the model so the process can exit cleanly."""

        with self._state_lock:
            model = self._model
            self._model = None
            self._tokenizer = None
            self._dtype = None
            self._eos_token_ids = []
            self._loaded_at = None
        del model
        gc.collect()

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> GenerationResult:
        tokenizer = self._require_tokenizer()
        if not messages:
            raise EmptyPromptError("messages must contain at least one message")

        chat = [{"role": message.role, "content": message.content} for message in messages]
        try:
            prompt = tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
        except (TypeError, ValueError) as exc:
            raise EmptyPromptError(f"Cannot format the chat messages: {exc}") from exc
        if not isinstance(prompt, str) or not prompt.strip():
            raise EmptyPromptError("The chat messages produce an empty prompt")

        return await self._submit(
            prompt,
            self._resolve_params(max_new_tokens, temperature, top_p, top_k, repetition_penalty),
        )

    async def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> GenerationResult:
        tokenizer = self._require_tokenizer()
        prompt = prompt.strip()
        if not prompt:
            raise EmptyPromptError("prompt must not be empty")

        # SmolLM2 is an instruct model: a bare instruction can make it emit an
        # end token immediately. Send the prompt as one user message instead.
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except (TypeError, ValueError) as exc:
            raise EmptyPromptError(f"Cannot format the prompt: {exc}") from exc

        return await self._submit(
            formatted,
            self._resolve_params(max_new_tokens, temperature, top_p, top_k, repetition_penalty),
        )

    def _require_tokenizer(self) -> PreTrainedTokenizerBase:
        tokenizer = self._tokenizer
        if tokenizer is None or self._model is None:
            raise ModelNotReadyError("The model is not loaded yet. Retry in a few seconds.")
        return tokenizer

    def _resolve_params(
        self,
        max_new_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float | None,
    ) -> GenerationParams:
        requested_tokens = max_new_tokens or self._settings.max_new_tokens
        return GenerationParams(
            max_new_tokens=max(1, min(requested_tokens, self._settings.max_new_tokens_limit)),
            temperature=self._settings.default_temperature if temperature is None else temperature,
            top_p=self._settings.default_top_p if top_p is None else top_p,
            top_k=self._settings.default_top_k if top_k is None else top_k,
            repetition_penalty=(
                self._settings.default_repetition_penalty
                if repetition_penalty is None
                else repetition_penalty
            ),
        )

    async def _submit(self, prompt: str, params: GenerationParams) -> GenerationResult:
        self._waiting += 1
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(), timeout=self._settings.queue_timeout_seconds
            )
        except TimeoutError as exc:
            raise QueueTimeoutError(
                "The server is busy and the request waited too long. Retry in a few seconds."
            ) from exc
        finally:
            self._waiting -= 1

        self._active += 1
        try:
            return await asyncio.to_thread(self._generate_sync, prompt, params)
        finally:
            self._active -= 1
            self._semaphore.release()

    def _generate_sync(self, prompt: str, params: GenerationParams) -> GenerationResult:
        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None:
            raise ModelNotReadyError("The model is not loaded yet.")

        started = time.perf_counter()
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._settings.max_input_tokens,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"]
        prompt_tokens = int(input_ids.shape[-1])
        if prompt_tokens == 0:
            raise EmptyPromptError("The prompt produces no tokens")

        inputs: dict[str, Any] = {"input_ids": input_ids.to(self._device)}
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask.to(self._device)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": params.max_new_tokens,
            "pad_token_id": self._pad_token_id,
            "use_cache": True,
        }
        if self._eos_token_ids:
            generation_kwargs["eos_token_id"] = self._eos_token_ids
        if params.repetition_penalty != 1.0:
            generation_kwargs["repetition_penalty"] = params.repetition_penalty

        if params.temperature > 0:
            generation_kwargs.update(
                do_sample=True,
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
            )
        else:
            generation_kwargs["do_sample"] = False

        with torch.inference_mode():
            sequences = model.generate(**inputs, **generation_kwargs)

        generated = [int(token) for token in sequences[0, prompt_tokens:].tolist()]
        raw_completion_tokens = len(generated)
        ended_with_eos = bool(generated) and generated[-1] in self._eos_token_ids
        while generated and generated[-1] in self._eos_token_ids:
            generated.pop()

        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        finish_reason = (
            "stop"
            if ended_with_eos or raw_completion_tokens < params.max_new_tokens
            else "length"
        )
        completion_tokens = len(generated)
        latency_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "Generated %d tokens from %d prompt tokens in %.0f ms (max=%d, finish=%s)",
            completion_tokens,
            prompt_tokens,
            latency_ms,
            params.max_new_tokens,
            finish_reason,
        )

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )
