"""Bar chart: mean NLI score and flagged fraction before vs after."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from pipeline.config_loader import project_root
from pipeline.metrics import selfcheck_aggregate


def main() -> None:
    runs = project_root() / "runs"
    before = runs / "selfcheck_before.jsonl"
    after = runs / "selfcheck_after.jsonl"
    if not before.exists() or not after.exists():
        print("Need runs/selfcheck_before.jsonl and selfcheck_after.jsonl")
        sys.exit(1)
    b = selfcheck_aggregate(before)
    a = selfcheck_aggregate(after)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("pip install matplotlib")
        sys.exit(1)
    labels = ["mean_nli", "flagged_frac"]
    x = range(2)
    plt.bar([i - 0.2 for i in x], [b["mean_nli_score"], b["flagged_fraction"]], width=0.4, label="before")
    plt.bar([i + 0.2 for i in x], [a["mean_nli_score"], a["flagged_fraction"]], width=0.4, label="after")
    plt.xticks(x, labels)
    plt.ylabel("score")
    plt.legend()
    plt.title("SelfCheck before vs after mitigation")
    out = runs / "report_compare.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("Saved", out)


if __name__ == "__main__":
    main()
