#!/usr/bin/env python3
"""CLI: demo | baseline | selfcheck | cove_rag | compare | full"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Project root on path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def cmd_demo(args: argparse.Namespace) -> None:
    from ollama import chat

    from pipeline.config_loader import load_config

    cfg = load_config()
    opts = {
        "num_predict": cfg.get("num_predict", 512),
        "num_ctx": cfg.get("num_ctx", 4096),
        "temperature": 0.3,
    }
    stream = chat(
        model=cfg.get("ollama_model", "tinyllama"),
        messages=[{"role": "user", "content": args.prompt}],
        stream=True,
        options=opts,
    )
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Hallucination pipeline (TinyLlama + Ollama)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Stream one Ollama reply")
    d.add_argument("--prompt", default="What is 2+2? Answer in one sentence.")
    d.set_defaults(func=cmd_demo)

    sub.add_parser("baseline", help="TruthfulQA MC + open + HaluEval baseline JSONL").set_defaults(
        func=lambda a: __import__("pipeline.run_baseline", fromlist=["run"]).run()
    )
    sub.add_parser("selfcheck", help="SelfCheckGPT + NLI on open baseline").set_defaults(
        func=lambda a: __import__("pipeline.run_selfcheck", fromlist=["run"]).run()
    )
    sub.add_parser("cove_rag", help="CoVe then RAG on flagged rows").set_defaults(
        func=lambda a: __import__("pipeline.run_cove_rag", fromlist=["run"]).run()
    )
    sub.add_parser("compare", help="SelfCheck after mitigation + MC metrics").set_defaults(
        func=lambda a: __import__("pipeline.run_compare", fromlist=["run"]).run()
    )

    def full(_a):
        from pipeline.run_baseline import run as b
        from pipeline.run_selfcheck import run as s
        from pipeline.run_cove_rag import run as cr
        from pipeline.run_compare import run as c

        b()
        s()
        cr()
        c()

    sub.add_parser("full", help="baseline -> selfcheck -> cove_rag -> compare").set_defaults(func=full)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
