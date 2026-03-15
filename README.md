# Hallucination pipeline (TinyLlama + Ollama)

Measure → Address (CoVe + RAG) → Re-measure on benchmark subsets. See [plan.txt](plan.txt).

## Prerequisites

- **Ollama** running locally: `ollama pull tinyllama`
- Python 3.10+ (venv recommended)
- NVIDIA GPU optional but recommended (NLI + embeddings); CPU works slower

## Setup

```bash
cd GenAIProject
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: install PyTorch with CUDA from [pytorch.org](https://pytorch.org) before `pip install -r requirements.txt` if you want GPU for transformers.

## Config

Edit [config.yaml](config.yaml):

- `subset_size_truthfulqa` / `subset_size_halueval` — rows per run (keep small on one GPU)
- `selfcheck_n_samples` — SelfCheckGPT stochastic samples (5–10 typical)
- `nli_model` — default `cross-encoder/nli-deberta-v3-small` (downloads on first run)

## Commands

| Command | Description |
|--------|-------------|
| `python main.py demo` | One streaming TinyLlama reply |
| `python main.py baseline` | Builds `runs/baseline_*.jsonl` + TruthfulQA MC accuracy inputs |
| `python main.py selfcheck` | SelfCheckGPT + NLI → `runs/selfcheck_before.jsonl` |
| `python main.py cove_rag` | CoVe + RAG → `runs/after_cove.jsonl`, `after_rag.jsonl` |
| `python main.py compare` | SelfCheck on mitigated answers + console metrics |
| `python main.py full` | Runs baseline → selfcheck → cove_rag → compare |

**Order:** Always run `baseline` before `selfcheck`. Run `cove_rag` after `selfcheck`. Run `compare` after `cove_rag`.

## Outputs

- `runs/baseline_truthfulqa.jsonl` — MC prompts + model letter + gold
- `runs/baseline_selfcheck_input.jsonl` — open QA for SelfCheckGPT
- `runs/selfcheck_before.jsonl` — per-sentence NLI scores + flags
- `runs/after_rag.jsonl` — CoVe/RAG revised answers
- `runs/selfcheck_after.jsonl` — NLI scores after mitigation
- `data/subset_truthfulqa.json` — frozen subset manifest

## HaluEval

If `pminervini/HaluEval` fails to load (network/config), HaluEval baseline will be empty; TruthfulQA paths still work.

## Report plots (optional)

```bash
python scripts/report_plots.py
```

Requires `matplotlib` and completed `runs/selfcheck_before.jsonl` + `selfcheck_after.jsonl`.
# tinyllamaantihallu
