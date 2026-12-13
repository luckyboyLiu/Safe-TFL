from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

Message = Dict[str, str]


@dataclass
class LocalNPUChatClient:
    """Direct local NPU client using the same loading path as BOxi/chat_qwen35.py."""

    model_path: str = "models/local-model"
    npu: int = 4
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        import torch
        import torch_npu  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.npu.set_device(self.npu)
        self.torch = torch
        dtype = torch.bfloat16 if self.dtype.lower() in {"bf16", "bfloat16"} else torch.float16
        print(f"[maia:npu{self.npu}] loading {self.model_path} dtype={dtype}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to("npu").eval()
        print(f"[maia:npu{self.npu}] model ready", flush=True)

    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer(text, return_tensors="pt").to("npu")
        do_sample = bool(temperature and temperature > 0)
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                use_cache=True,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[-1]
        return self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
