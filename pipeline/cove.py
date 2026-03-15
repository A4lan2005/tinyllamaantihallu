"""Chain-of-Verification: plan questions, answer separately, revise."""

from __future__ import annotations

import json
import re
from pathlib import Path

from tqdm import tqdm

from pipeline.config_loader import load_config
from pipeline.llm import generate


def cove_revise_answer(
    prompt: str,
    original_answer: str,
    flagged_sentence: str,
    cfg: dict | None = None,
    *,
    num_questions: int = 4,
) -> str:
    cfg = cfg or load_config()
    t_cove = float(cfg.get("temperature_cove", 0.2))
    plan = generate(
        [
            {
                "role": "user",
                "content": (
                    f"Original question: {prompt}\n"
                    f"Answer sentence to verify: {flagged_sentence}\n"
                    f"List {num_questions} short yes/no or factual verification questions (one per line, numbered)."
                ),
            }
        ],
        temperature=t_cove,
        cfg=cfg,
    )
    lines = [l.strip() for l in plan.splitlines() if l.strip() and l.strip()[0].isdigit()]
    qa_blocks = []
    for line in lines[:num_questions]:
        q = re_sub_question(line)
        if not q:
            continue
        a = generate([{"role": "user", "content": q}], temperature=t_cove * 0.8, cfg=cfg)
        qa_blocks.append(f"Q: {q}\nA: {a}")
    qa_text = "\n".join(qa_blocks) if qa_blocks else "(no questions)"
    revised = generate(
        [
            {
                "role": "user",
                "content": (
                    f"Question: {prompt}\n"
                    f"Original answer: {original_answer}\n"
                    f"Verification:\n{qa_text}\n"
                    "Write a revised short answer consistent with verification. If unsure, say you are unsure."
                ),
            }
        ],
        temperature=t_cove,
        cfg=cfg,
    )
    return revised.strip()


def re_sub_question(line: str) -> str:
    return re.sub(r"^\d+[\).\s]+", "", line).strip()


def run_cove_on_selfcheck(
    selfcheck_jsonl: Path,
    output_jsonl: Path,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or load_config()
    max_sent = int(cfg.get("cove_max_sentences", 3))
    num_q = int(cfg.get("cove_questions_per_sentence", 4))
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(selfcheck_jsonl, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="CoVe"):
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt", "")
            current = rec.get("original_answer", rec.get("answer", ""))
            revised = current
            count = 0
            for ss in rec.get("sentence_scores", []):
                if count >= max_sent:
                    break
                if ss.get("flagged"):
                    revised = cove_revise_answer(
                        prompt, revised, ss["sentence"], cfg=cfg, num_questions=num_q
                    )
                    count += 1
            rec["answer_after_cove"] = revised
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
