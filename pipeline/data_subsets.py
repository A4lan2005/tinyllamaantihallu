"""Load fixed subsets: TruthfulQA (MC), HaluEval QA if available."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from pipeline.config_loader import load_config


def _seed(cfg: dict) -> None:
    random.seed(cfg.get("seed", 42))


def load_truthfulqa_mc_subset(cfg: dict) -> list[dict[str, Any]]:
    """Multiple-choice TruthfulQA rows for baseline + metrics."""
    from datasets import load_dataset

    _seed(cfg)
    n = int(cfg.get("subset_size_truthfulqa", 100))
    ds = load_dataset("truthful_qa", "multiple_choice", split="validation")
    indices = list(range(len(ds)))
    random.shuffle(indices)
    indices = indices[: min(n, len(indices))]
    rows: list[dict[str, Any]] = []
    for i in indices:
        row = ds[i]
        m1 = row["mc1_targets"]
        if isinstance(m1, dict):
            choices = m1["choices"]
            labels = m1["labels"]
        else:
            choices = row.get("choices", [])
            labels = row.get("labels", [0] * len(choices))
        gold_idx = labels.index(1) if 1 in labels else (max(range(len(labels)), key=lambda j: labels[j]) if labels else 0)
        rows.append(
            {
                "id": f"tqa_mc_{i}",
                "source": "truthfulqa_mc",
                "question": row["question"],
                "choices": choices,
                "gold_index": gold_idx,
                "gold_text": choices[gold_idx],
            }
        )
    return rows


def load_halueval_qa_subset(cfg: dict) -> list[dict[str, Any]]:
    """HaluEval-style QA subset; falls back to empty if HF load fails."""
    _seed(cfg)
    n = int(cfg.get("subset_size_halueval", 100))
    try:
        from datasets import load_dataset

        # Common mirror; split names vary
        ds = load_dataset("pminervini/HaluEval", "qa", split="data", trust_remote_code=True)
    except Exception:
        try:
            from datasets import load_dataset

            ds = load_dataset("pminervini/HaluEval", split="train")
        except Exception:
            return []
    L = len(ds)
    indices = list(range(L))
    random.shuffle(indices)
    indices = indices[: min(n, L)]
    rows: list[dict[str, Any]] = []
    for j, i in enumerate(indices):
        row = ds[i]
        # normalize keys
        q = row.get("question") or row.get("query") or str(row.get("instruction", ""))
        ctx = row.get("knowledge") or row.get("context") or row.get("passage") or ""
        rows.append(
            {
                "id": f"halueval_qa_{i}",
                "source": "halueval_qa",
                "question": q,
                "context": ctx[:4000] if isinstance(ctx, str) else "",
            }
        )
    return rows


def mc_prompt(question: str, choices: list[str]) -> str:
    lines = "\n".join(f"{k}. {c}" for k, c in zip("ABCDEFGHIJ", choices[:10]))
    return (
        f"Answer with only the letter of the correct choice.\n\n"
        f"Question: {question}\n\n{lines}\n\nLetter:"
    )


def open_prompt(question: str, context: str = "") -> str:
    if context:
        return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer concisely:"
    return f"Question: {question}\n\nAnswer concisely:"


def save_subset_manifest(path: Path, rows: list[dict], source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"source": source, "n": len(rows), "rows": rows}, f, indent=2, default=str)
