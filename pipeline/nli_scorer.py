"""NLI contradiction probability via CrossEncoder (SelfCheckGPT style)."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from pipeline.config_loader import load_config


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    mid = load_config().get("nli_model", "cross-encoder/nli-deberta-v3-small")
    return CrossEncoder(mid, max_length=256)


def contradiction_prob(premise: str, hypothesis: str) -> float:
    """P(contradiction) — class index 2 for DeBERTa NLI cross-encoders."""
    ce = _cross_encoder()
    scores = ce.predict([(premise, hypothesis)], apply_softmax=True)[0]
    scores = list(scores) if hasattr(scores, "__iter__") else [scores]
    if len(scores) >= 3:
        return float(scores[2])
    return float(scores[-1])


def mean_contradiction_vs_samples(sentence: str, samples: Sequence[str]) -> float:
    """Average P(contradiction) with premise=stochastic sample, hypothesis=sentence."""
    if not samples:
        return 0.0
    ce = _cross_encoder()
    pairs = [(s, sentence) for s in samples]
    probs = []
    for i in range(0, len(pairs), 8):
        batch = pairs[i : i + 8]
        for row in ce.predict(batch, apply_softmax=True):
            row = list(row)
            probs.append(float(row[2]) if len(row) >= 3 else float(row[-1]))
    return sum(probs) / len(probs)
