"""SelfCheckGPT: multi-sample + per-sentence NLI scores."""

from __future__ import annotations

import json
import re
from pathlib import Path

from tqdm import tqdm

from pipeline.config_loader import load_config, project_root
from pipeline.llm import generate
from pipeline.nli_scorer import mean_contradiction_vs_samples


def split_sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if len(p) > 15]


def run_selfcheck_on_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or load_config()
    n = int(cfg.get("selfcheck_n_samples", 8))
    t_sample = float(cfg.get("temperature_sample", 0.5))
    thr = float(cfg.get("nli_flag_threshold", 0.45))
    out_jsonl = Path(output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows_in = []
    with open(input_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows_in.append(json.loads(line))

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for rec in tqdm(rows_in, desc="SelfCheckGPT"):
            prompt = rec.get("prompt", "")
            original = rec.get("answer", "")
            if not original:
                original = generate(
                    [{"role": "user", "content": prompt}],
                    temperature=float(cfg.get("temperature_baseline", 0.2)),
                    cfg=cfg,
                )
            samples = []
            for _ in range(n):
                samples.append(
                    generate(
                        [{"role": "user", "content": prompt}],
                        temperature=t_sample,
                        cfg=cfg,
                    )
                )
            sentences = split_sentences(original)
            sent_scores = []
            for sent in sentences:
                sc = mean_contradiction_vs_samples(sent, samples)
                sent_scores.append({"sentence": sent, "score": sc, "flagged": sc > thr})
            rec_out = {
                **rec,
                "original_answer": original,
                "samples": samples,
                "sentence_scores": sent_scores,
                "mean_sentence_score": (
                    sum(s["score"] for s in sent_scores) / len(sent_scores) if sent_scores else 0.0
                ),
                "any_flagged": any(s["flagged"] for s in sent_scores),
            }
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
