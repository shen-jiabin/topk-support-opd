"""Local chat client with first-token-only tool-entry logit bias."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor


DTYPES = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"


class FirstTokenBiasProcessor(LogitsProcessor):
    """Apply a scalar bias to one token only at the first generated position."""

    def __init__(self, prompt_length: int, token_id: int, bias: float):
        self.prompt_length = int(prompt_length)
        self.token_id = int(token_id)
        self.bias = float(bias)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[-1] == self.prompt_length and self.bias != 0.0:
            scores[:, self.token_id] = scores[:, self.token_id] + self.bias
        return scores


@dataclass
class LocalStrictChatClient:
    model_path: str
    tool_entry_token_id: int
    first_token_tool_bias: float = 0.0
    dtype: str = "bfloat16"
    device_map: str = "auto"
    max_model_len: int | None = None

    def __post_init__(self) -> None:
        torch_dtype = DTYPES.get(self.dtype)
        if torch_dtype is None:
            raise ValueError(f"unknown dtype {self.dtype!r}; expected one of {sorted(DTYPES)}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": self.device_map,
        }
        if torch_dtype != "auto":
            model_kwargs["torch_dtype"] = torch_dtype
        if self.max_model_len is not None:
            model_kwargs["max_position_embeddings"] = self.max_model_len
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **model_kwargs)
        self.model.eval()

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        prompt = self._format_prompt(messages)
        output_prefix = NON_THINKING_PREFIX if prompt.endswith(NON_THINKING_PREFIX) else ""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.model.device)

        prompt_length = int(input_ids.shape[-1])
        processors = [
            FirstTokenBiasProcessor(
                prompt_length=prompt_length,
                token_id=self.tool_entry_token_id,
                bias=self.first_token_tool_bias,
            )
        ]

        do_sample = temperature is not None and temperature > 0.0
        generation_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "logits_processor": processors,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if attention_mask is not None:
            generation_kwargs["attention_mask"] = attention_mask
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p

        with torch.inference_mode():
            output_ids = self.model.generate(**generation_kwargs)

        new_tokens = output_ids[0, prompt_length:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return f"{output_prefix}{decoded}".strip()
