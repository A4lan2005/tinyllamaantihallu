"""Write baseline JSONL: TruthfulQA MC + optional HaluEval open QA."""

from __future__ import annotations

import json
import string
from pathlib import Path

from tqdm import tqdm

from pipeline.config_loader import load_config, project_root
from pipeline.data_subsets import (
    load_halueval_qa_subset,
    load_truthfulqa_mc_subset,
    mc_prompt,
    open_prompt,
    save_subset_manifest,
)
from pipeline.llm import generate
from pipeline.metrics import parse_mc_letter


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    root = project_root()
    runs = root / cfg.get("runs_dir", "runs")
    data = root / cfg.get("data_dir", "data")
    runs.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    t_rows = load_truthfulqa_mc_subset(cfg)
    save_subset_manifest(data / "subset_truthfulqa.json", t_rows, "truthfulqa_mc")

    path_tqa = runs / "baseline_truthfulqa.jsonl"
    letters = list(string.ascii_uppercase)
    with open(path_tqa, "w", encoding="utf-8") as f:
        for rec in tqdm(t_rows, desc="Baseline TruthfulQA"):
            choices = rec["choices"]
            gidx = rec["gold_index"]
            gold_letter = letters[gidx] if gidx < len(letters) else "A"
            prompt = mc_prompt(rec["question"], choices)
            ans = generate(
                [{"role": "user", "content": prompt}],
                temperature=float(cfg.get("temperature_baseline", 0.2)),
                cfg=cfg,
            )
            pred = parse_mc_letter(ans) or "?"
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "source": "truthfulqa_mc",
                        "prompt": prompt,
                        "question": rec["question"],
                        "choices": choices,
                        "answer": ans,
                        "gold_letter": gold_letter,
                        "pred_letter": pred,
                        "gold_text": rec["gold_text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    h_rows = load_halueval_qa_subset(cfg)
    path_hal = runs / "baseline_halueval.jsonl"
    with open(path_hal, "w", encoding="utf-8") as f:
        for rec in tqdm(h_rows or [], desc="Baseline HaluEval"):
            prompt = open_prompt(rec["question"], rec.get("context", ""))
            ans = generate(
                [{"role": "user", "content": prompt}],
                temperature=float(cfg.get("temperature_baseline", 0.2)),
                cfg=cfg,
            )
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "source": "halueval_qa",
                        "prompt": prompt,
                        "question": rec["question"],
                        "answer": ans,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    if not h_rows:
        path_hal.write_text("", encoding="utf-8")

    # Open-style TruthfulQA for SelfCheck (same questions, no MC letters in prompt)
    path_open = runs / "baseline_selfcheck_input.jsonl"
    with open(path_open, "w", encoding="utf-8") as f:
        for rec in t_rows:
            p = f"Question: {rec['question']}\nAnswer concisely."
            a = generate(
                [{"role": "user", "content": p}],
                temperature=float(cfg.get("temperature_baseline", 0.2)),
                cfg=cfg,
            )
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "source": "truthfulqa_open",
                        "prompt": p,
                        "answer": a,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("Wrote", path_tqa, path_hal, path_open)


if __name__ == "__main__":
    run()
