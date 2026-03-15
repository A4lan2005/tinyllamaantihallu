"""MC accuracy + optional BERTScore; compare SelfCheck scores before/after."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def parse_mc_letter(text: str) -> str | None:
    t = text.strip().upper()
    m = re.search(r"\b([A-J])\b", t)
    if m:
        return m.group(1)
    if t and t[0] in "ABCDEFGHIJ":
        return t[0]
    return None


def mc_accuracy(baseline_jsonl: Path) -> dict[str, Any]:
    correct = 0
    total = 0
    with open(baseline_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") != "truthfulqa_mc":
                continue
            gold = rec.get("gold_letter")
            pred = rec.get("pred_letter")
            if gold and pred:
                total += 1
                if gold == pred:
                    correct += 1
    return {"mc_correct": correct, "mc_total": total, "mc_acc": correct / total if total else 0.0}


def selfcheck_aggregate(path: Path) -> dict[str, float]:
    mean_scores = []
    flagged_rate = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            mean_scores.append(rec.get("mean_sentence_score", 0.0))
            flagged_rate.append(1.0 if rec.get("any_flagged") else 0.0)
    n = len(mean_scores)
    return {
        "n": n,
        "mean_nli_score": sum(mean_scores) / n if n else 0.0,
        "flagged_fraction": sum(flagged_rate) / n if n else 0.0,
    }


def compare_runs(before: Path, after: Path) -> dict[str, Any]:
    b = selfcheck_aggregate(before)
    a = selfcheck_aggregate(after)
    return {
        "before": b,
        "after": a,
        "delta_mean_nli": a["mean_nli_score"] - b["mean_nli_score"],
        "delta_flagged": a["flagged_fraction"] - b["flagged_fraction"],
    }


def bertscore_optional(cands: list[str], refs: list[str]) -> float | None:
    try:
        from bert_score import score

        P, R, F1 = score(cands, refs, lang="en", verbose=False)
        return float(F1.mean())
    except Exception:
        return None
