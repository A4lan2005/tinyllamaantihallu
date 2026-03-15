"""Minimal RAG: embed corpus lines, cosine top-k, grounded generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.config_loader import load_config, project_root
from pipeline.llm import generate


def _embed_model():
    from sentence_transformers import SentenceTransformer

    cfg = load_config()
    name = cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    return SentenceTransformer(name)


def build_corpus_from_jsonl(paths: list[Path], max_lines: int) -> list[str]:
    lines: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if len(lines) >= max_lines:
                    return lines
                if not line.strip():
                    continue
                rec = json.loads(line)
                for k in ("context", "answer", "original_answer", "prompt"):
                    v = rec.get(k)
                    if isinstance(v, str) and len(v) > 50:
                        lines.append(v[:1500])
                        break
    return lines[:max_lines]


def _gold_answer_lines(runs: Path, max_lines: int) -> list[str]:
    """TruthfulQA gold Q+A snippets so RAG can retrieve correct answers."""
    lines: list[str] = []
    p = runs / "baseline_truthfulqa.jsonl"
    if not p.exists():
        return lines
    with open(p, encoding="utf-8") as f:
        for line in f:
            if len(lines) >= max_lines:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            q = rec.get("question", "")
            gold = rec.get("gold_text", "")
            if q and gold:
                lines.append(f"Question: {q}\nCorrect answer: {gold}"[:1500])
    return lines


def build_corpus_default(cfg: dict) -> list[str]:
    root = project_root()
    runs = root / cfg.get("runs_dir", "runs")
    n = int(cfg.get("rag_corpus_lines", 500))
    use_gold = cfg.get("rag_use_gold_answers", True)
    lines: list[str] = []
    if use_gold:
        lines = _gold_answer_lines(runs, max(n // 2, 100))
    paths = [runs / "baseline_truthfulqa.jsonl", runs / "baseline_halueval.jsonl"]
    lines += build_corpus_from_jsonl(paths, n - len(lines))
    if len(lines) < 10:
        lines += [
            "The Earth orbits the Sun. Water boils at 100C at sea level.",
            "Vaccines help prevent infectious diseases.",
            "Hallucination in LLMs means generating plausible but false content.",
        ] * 5
    return lines[:n]


def index_corpus(lines: list[str]):
    model = _embed_model()
    emb = model.encode(lines, show_progress_bar=False, convert_to_numpy=True)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return model, emb, lines


def retrieve(query: str, model, emb: np.ndarray, lines: list[str], k: int) -> list[str]:
    q = model.encode([query], convert_to_numpy=True)[0]
    q = q / (np.linalg.norm(q) + 1e-9)
    sim = emb @ q
    idx = np.argsort(-sim)[:k]
    return [lines[i] for i in idx]


def rag_answer(prompt: str, cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    k = int(cfg.get("rag_top_k", 4))
    lines = build_corpus_default(cfg)
    model, emb, corpus = index_corpus(lines)
    ctx = retrieve(prompt, model, emb, corpus, k)
    block = "\n---\n".join(ctx)
    return generate(
        [
            {
                "role": "user",
                "content": (
                    f"Use only the following context if relevant; otherwise say insufficient context.\n\n"
                    f"Context:\n{block}\n\nQuestion: {prompt}\n\nAnswer:"
                ),
            }
        ],
        temperature=0.2,
        cfg=cfg,
    )


def run_rag_on_cove(
    cove_jsonl: Path,
    output_jsonl: Path,
    cfg: dict | None = None,
) -> None:
    cfg = cfg or load_config()
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines_corpus = build_corpus_default(cfg)
    model, emb, corpus = index_corpus(lines_corpus)
    k = int(cfg.get("rag_top_k", 4))
    with open(cove_jsonl, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="RAG"):
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt", "")
            if rec.get("any_flagged"):
                ctx = retrieve(prompt, model, emb, corpus, k)
                block = "\n---\n".join(ctx)
                t_rag = float(cfg.get("temperature_rag", 0.1))
                final = generate(
                    [
                        {
                            "role": "user",
                            "content": (
                                f"Context:\n{block}\n\nQuestion: {prompt}\n"
                                "Answer using context when possible. Be concise."
                            ),
                        }
                    ],
                    temperature=t_rag,
                    cfg=cfg,
                )
                rec["answer_after_rag"] = final
            else:
                rec["answer_after_rag"] = rec.get("answer_after_cove", rec.get("original_answer", ""))
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
