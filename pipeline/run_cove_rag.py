from pipeline.config_loader import load_config, project_root
from pipeline.cove import run_cove_on_selfcheck
from pipeline.rag import run_rag_on_cove


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    runs = project_root() / cfg.get("runs_dir", "runs")
    run_cove_on_selfcheck(
        runs / "selfcheck_before.jsonl",
        runs / "after_cove.jsonl",
        cfg=cfg,
    )
    run_rag_on_cove(
        runs / "after_cove.jsonl",
        runs / "after_rag.jsonl",
        cfg=cfg,
    )
    print("Wrote after_cove.jsonl, after_rag.jsonl")


if __name__ == "__main__":
    run()
