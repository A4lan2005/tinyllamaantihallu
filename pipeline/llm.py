"""Shared Ollama chat wrapper (no stream for batch pipelines)."""

from __future__ import annotations

from typing import Any, Sequence

from ollama import chat

from pipeline.config_loader import load_config


def _opts(cfg: dict) -> dict[str, Any]:
    return {
        "num_predict": cfg.get("num_predict", 512),
        "num_ctx": cfg.get("num_ctx", 4096),
    }


def generate(
    messages: Sequence[dict[str, str]],
    *,
    temperature: float = 0.3,
    stream: bool = False,
    model: str | None = None,
    cfg: dict | None = None,
) -> str:
    cfg = cfg or load_config()
    m = model or cfg.get("ollama_model", "tinyllama")
    opts = _opts(cfg)
    opts["temperature"] = temperature
    r = chat(model=m, messages=list(messages), stream=stream, options=opts)
    if stream:
        parts: list[str] = []
        for chunk in r:
            parts.append(chunk["message"]["content"] or "")
        return "".join(parts)
    return (r["message"]["content"] or "").strip()
