from pathlib import Path

from pipeline.config_loader import load_config, project_root
from pipeline.selfcheck_gpt import run_selfcheck_on_jsonl


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    root = project_root()
    runs = root / cfg.get("runs_dir", "runs")
    run_selfcheck_on_jsonl(
        runs / "baseline_selfcheck_input.jsonl",
        runs / "selfcheck_before.jsonl",
        cfg=cfg,
    )
    print("Wrote", runs / "selfcheck_before.jsonl")


if __name__ == "__main__":
    run()
