"""Local CPU LLM via llama-cpp-python. No paid API calls."""
from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
DEFAULT_MODEL_NAME = "Qwen2.5-1.5B-Instruct-Q4_K_M"


class LocalLlama:
    def __init__(
        self,
        model_path: str | Path | None = None,
        n_ctx: int = 8192,
        n_threads: int | None = None,
    ) -> None:
        from llama_cpp import Llama

        path = Path(model_path or os.environ.get("CONTEXTCON_MODEL", DEFAULT_MODEL))
        if not path.exists():
            raise FileNotFoundError(f"GGUF not found: {path}")
        threads = n_threads or int(os.environ.get("CONTEXTCON_THREADS", "0")) or os.cpu_count() or 4
        self.model_name = path.stem
        self.default_seed = None
        self.llm = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_threads=threads,
            n_gpu_layers=0,
            verbose=False,
        )

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict:
        t0 = time.time()
        kwargs = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        use_seed = seed if seed is not None else self.default_seed
        if use_seed is not None:
            kwargs["seed"] = int(use_seed)
        out = self.llm.create_chat_completion(**kwargs)
        choice = (out.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = out.get("usage") or {}
        return {
            "text": text.strip(),
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
            "latency_s": time.time() - t0,
            "model": self.model_name,
            "finish_reason": choice.get("finish_reason"),
        }
