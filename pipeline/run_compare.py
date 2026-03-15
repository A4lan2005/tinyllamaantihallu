"""Re-run SelfCheck on mitigated answers + print metrics; MC before vs after."""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from pipeline.config_loader import load_config, project_root
from pipeline.data_subsets import mc_prompt
from pipeline.metrics import compare_runs, mc_accuracy, parse_mc_letter
from pipeline.llm import generate
from pipeline.selfcheck_gpt import run_selfcheck_on_jsonl


def build_mitigated_input(after_rag_jsonl: Path, out: Path) -> None:
    with open(after_rag_jsonl, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt", "")
            ans = rec.get("answer_after_rag", rec.get("answer_after_cove", rec.get("original_answer", "")))
            fout.write(
                json.dumps(
                    {
                        "id": rec.get("id", ""),
                        "source": rec.get("source", ""),
                        "prompt": prompt,
                        "answer": ans,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def run_mc_after_mitigation(
    after_rag_jsonl: Path,
    baseline_mc_jsonl: Path,
    mc_after_jsonl: Path,
    cfg: dict | None = None,
) -> None:
    """Re-ask MC question (same as baseline); parse letter. Enables MC before vs after."""
    cfg = cfg or load_config()
    t = float(cfg.get("temperature_baseline", 0.05))
    by_id: dict = {}
    with open(baseline_mc_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") == "truthfulqa_mc":
                by_id[rec["id"]] = rec
    mc_after_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(after_rag_jsonl, encoding="utf-8") as fin, open(mc_after_jsonl, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="MC after mitigation"):
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec.get("id", "")
            base = by_id.get(rid)
            if not base or not base.get("choices"):
                continue
            prompt = mc_prompt(base["question"], base["choices"])
            ans = generate([{"role": "user", "content": prompt}], temperature=t, cfg=cfg)
            pred = parse_mc_letter(ans) or "?"
            fout.write(
                json.dumps(
                    {
                        "id": rid,
                        "source": "truthfulqa_mc",
                        "gold_letter": base["gold_letter"],
                        "pred_letter": pred,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    runs = project_root() / cfg.get("runs_dir", "runs")
    mit = runs / "mitigated_selfcheck_input.jsonl"
    build_mitigated_input(runs / "after_rag.jsonl", mit)
    run_selfcheck_on_jsonl(mit, runs / "selfcheck_after.jsonl", cfg=cfg)
    print("Compare before vs after (SelfCheck/NLI):")
    print(compare_runs(runs / "selfcheck_before.jsonl", runs / "selfcheck_after.jsonl"))
    print("MC baseline:", mc_accuracy(runs / "baseline_truthfulqa.jsonl"))
    run_mc_after_mitigation(
        runs / "after_rag.jsonl",
        runs / "baseline_truthfulqa.jsonl",
        runs / "mc_after_mitigation.jsonl",
        cfg=cfg,
    )
    print("MC after mitigation:", mc_accuracy(runs / "mc_after_mitigation.jsonl"))


if __name__ == "__main__":
    run()
