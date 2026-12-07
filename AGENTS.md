# Agent notes

FastAPI package in `src/cctv/`, React/Vite UI in `frontend/`. The only coupling is HTTP (`/api`).

For a full project brief (purpose, `dev` architecture, and the separate apron VLM benchmark on branch `evaluation`), read [`docs/PROJECT_SCOPE.md`](docs/PROJECT_SCOPE.md).

## Run

```bash
make install_dev   # Python package (including pytest) and frontend deps
make up            # full app in one Docker container at :8000 (make run is an alias)
make api           # API only, for native development
make ui            # Vite UI at :5173, for native development
make test          # pytest, mocked HTTP, no live network
make eval          # run 3-condition evals: tools-off (raw), tools-on (raw), preproc-on (tools+denoise+CLAHE)
make eval-report   # rewrite grading.csv for the latest run under outputs/end_to_end_eval/, no model calls
make eval-charts   # PNG charts and summary.csv in the latest run's charts/ folder, no model calls
uv run cctv-eval --charts --all-runs   # pool every run into outputs/charts/
```

The native Vite UI proxies `/api` to port 8000. `make eval` creates three separate dated runs (`tools-off`, `tools-on`, and `preproc-on` with bilateral denoise + CLAHE; `--compare-tools` and `--compare-preprocessing` run two-way subsets) without changing `configs/agent.yaml`. A standard single run uses `uv run cctv-eval`; `--run <id>` continues that run. Evaluations need provider credentials and reachable cameras. `--screenshot` (`uv run cctv-eval --screenshot`) also needs `make up` and `uv run playwright install chromium`. Questions live in `configs/eval_questions.yaml`.

## Config and secrets

- Camera catalog, including scene analysis: [`configs/cameras.yaml`](configs/cameras.yaml).
- Agent settings (models, which of those are enabled, selected model, tool and preprocessing flags): [`configs/agent.yaml`](configs/agent.yaml).
- Thesis rationale for preprocessing & 3-condition ablation design: [`docs/THESIS_PREPROCESSING_NOTES.md`](docs/THESIS_PREPROCESSING_NOTES.md).
- Evaluation questions: [`configs/eval_questions.yaml`](configs/eval_questions.yaml).
- The Config panel writes those two files.
- Azure OpenAI, OpenRouter, and other secrets stay in the environment / FastAPI. Never put keys in the frontend.

## Runtime

Read [`docs/AGENT.md`](docs/AGENT.md) before changing the Azure tool loop, camera catalog, or tool registration. This is a custom Azure function-calling loop, not Deep Agents / LangGraph.

## Git

Develop on `dev`. The apron stand-state VLM benchmark lives on branch `evaluation` (top-level `eval/`, not `src/cctv/eval/`). Notebooks and old experiment data live on branch `experiments` and tag `archive/experiments`.
