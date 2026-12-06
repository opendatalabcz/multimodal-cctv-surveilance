# Project scope (agent onboarding)

Thesis prototype for **multimodal CCTV / public-camera analysis with VLMs**. Two largely separate lines of work live on different branches:

| Branch | What it is |
| --- | --- |
| **`dev`** (default for app work) | End-to-end **chat agent** over a live camera catalog + optional tools; FastAPI + React; agent-level eval via `cctv-eval` |
| **`evaluation`** | Standalone **airport apron stand-state** VLM benchmark on fixed videos; top-level `eval/` package only |
| `experiments` / tag `archive/experiments` | Notebooks and older experiment data |

Do **not** confuse `dev`’s `src/cctv/eval/` (agent Q&A eval) with the `evaluation` branch’s top-level `eval/` (frame classification benchmark). They share providers (Azure / OpenRouter) but not code layout or metrics.

---

## Thesis goal

Use vision-language models on **JPEG stills** from public cameras (and, on `evaluation`, from apron videos) to answer operational questions—traffic, walkability, weather vs visible conditions, wildlife livestreams, and (benchmark) aircraft stand state. Not continuous video analytics and not a LangGraph research harness.

---

## `dev` — implementation (chat agent)

**Package:** `src/cctv/` (Python 3.11–3.12, `uv`, scripts `cctv-api` / `cctv-eval`). **UI:** `frontend/` (Vite + React + MUI). **Coupling:** HTTP `/api` only. Secrets stay in env / FastAPI, never in YAML or the frontend.

### Architecture

```
Config panel → configs/cameras.yaml + configs/agent.yaml
Chat UI → FastAPI run_chat_turn → chat_with_tools → tools → get_camera_image
       → fetch/get_image → JPEG on disk → VLM (+ /api/images/...)
```

| Layer | Path | Role |
| --- | --- | --- |
| UI | `frontend/` | Chat + config; SSE progress (not token stream) |
| API | `src/cctv/api/` | Config CRUD, in-memory conversations, SSE turns, image serving |
| Agent loop | `src/cctv/analysis/azure_vision.py` (`chat_with_tools`) | Custom Azure/OpenRouter function-calling; injects JPEG vision parts from frame-refs |
| Tools | `src/cctv/tools/` | Schemas + executors; capability gate = which schemas are sent |
| Catalog / prompt | `src/cctv/config/` | YAML load/save, effective enablement, system prompt |
| Fetch | `src/cctv/fetch/` | Prague portal id / image URL / one YouTube live frame (`yt-dlp`) |
| Agent eval | `src/cctv/eval/` | End-to-end questions, grading CSV, charts, optional Playwright screenshot |
| Observability | `src/cctv/observability/` | Optional Langfuse (env-gated) |
| Providers | `src/cctv/utils/{azure,openrouter,providers}.py` | Resolve client by model `provider`/`transport` |

Canonical runtime docs: [`docs/AGENT.md`](AGENT.md). Package map: [`src/cctv/README.md`](../src/cctv/README.md). Run notes: [`AGENTS.md`](../AGENTS.md), [`README.md`](../README.md).

### Agent loop (critical)

- **Custom function-calling loop**, not Deep Agents / LangGraph: need path→JPEG vision injection and existing Azure `api-key` transport.
- Always-on tools: `list_cameras`, `get_camera_image` (paged by `max_images_per_request`), `submit_answer`.
- Optional: `web_search` (`tools.internet` → DuckDuckGo), `get_weather` (`tools.weather` → Open-Meteo), annotation overlays (`tools.annotations`).
- A turn **ends only** via `submit_answer` (markdown + frames to show + ≤3 follow-ups + optional shapes). Plain-text ending is rejected once with tool required.
- `MAX_TOOL_ROUNDS = 16`. Config reloads each message.
- Frame-refs: paths + camera ids in transcript; only the **latest** page expands to vision (`detail: high`); older frames become “Previously viewed” stubs. Served as `/api/images/...`, not base64 in JSON.
- Camera-first routing in `config/prompt.py`: fetch all matching cameras in one call when possible.

### Camera catalog

- Hierarchy: **sector → location → camera** in `configs/cameras.yaml`.
- Effectively enabled iff `sector.enabled ∧ location.enabled ∧ camera.enabled`.
- **27 cameras / 3 sectors / 19 locations:** 22 Prague portal stills; 2 Japan YouTube lives; 3 Namibia YouTube lives.
- Ids: Prague `{location_id}_{portal id}`; livestreams end `_live`.
- Low-level `get_image` is **not** a model-facing tool.

### Config

- `configs/cameras.yaml` — catalog + scene analysis fields.
- `configs/agent.yaml` — models, selected model, reasoning/verbosity, tool flags.
- `configs/eval_questions.yaml` — agent eval questions + `expected_cameras`.
- `PUT /api/config` ignores client `models` list; rejects unknown/disabled model or illegal reasoning/verbosity.

### Models (catalog highlights)

Azure Responses (reasoning/verbosity): e.g. `gpt-5.6-luna`, `gpt-6-astra`, `gpt-6.1-terra`, `gpt-6.2-sol`. Azure Chat Completions: `gpt-4o`. OpenRouter: Gemma / Qwen variants (many disabled in YAML). Luna/Terra/etc. use Responses because Azure rejects function tools + explicit reasoning on Chat Completions.

### Run (`dev`)

```bash
make install_dev          # uv sync --group dev + npm install
make up                   # Docker full app :8000 (alias: make run)
make api                  # uv run cctv-api
make ui                   # Vite :5173, proxies /api → :8000
make test                 # pytest, mocked HTTP
```

### Agent eval on `dev` (`cctv-eval`)

End-to-end graded Q&A against live/reachable cameras and current tool settings.

```bash
make eval                 # compare internet/weather off vs on (separate dated runs; does not edit agent.yaml)
make eval-report          # rewrite grading.csv for latest run, no model calls
make eval-charts          # PNG + summary.csv for latest run
uv run cctv-eval          # single run with current tool settings
uv run cctv-eval --run <id>   # continue a run
uv run cctv-eval --screenshot # needs make up + playwright chromium
uv run cctv-eval --charts --all-runs   # pool every run into outputs/charts/
```

- Questions: `configs/eval_questions.yaml`.
- Outputs: `outputs/end_to_end_eval/` (gitignored).
- Needs provider credentials + reachable cameras; API process required only for `--screenshot`.
- Concurrency: workers over question×model cases (see recent `dev` commits).

### Out of scope on `dev` (documented)

LangGraph, auth, conversation persistence, token streaming, typed clarifying protocol, turn-by-turn navigation.

### Quick file map (`dev`)

| Change this… | Look here |
| --- | --- |
| Tool loop / vision | `src/cctv/analysis/azure_vision.py`, `presentation.py` |
| New tool | `src/cctv/tools/*.py` + `__init__.py` + `registry.py` + `prompt.py` + test |
| Catalog / enablement | `configs/cameras.yaml`, `config/effective.py` |
| Models / flags | `configs/agent.yaml` |
| System behavior | `src/cctv/config/prompt.py` |
| Chat HTTP | `src/cctv/api/{app,chat,stream,store}.py` |
| UI chat/config | `frontend/src/features/{chat,config}/` |
| Agent eval | `src/cctv/eval/`, `configs/eval_questions.yaml` |

---

## `evaluation` — apron stand-state VLM benchmark

**Separate tree** (not a merge of the app). Tip is additive: `.gitignore`, `LICENSE`, `README.md`, `assignment.txt`, `timestamps.csv`, `eval/**` only. Inspect without checkout:

```bash
git show evaluation:README.md
git ls-tree -r --name-only evaluation
```

### Purpose

Score VLMs on **single frames** from a fixed airport apron camera for three booleans:

| State | Meaning |
| --- | --- |
| `parked` | Nose wheel on yellow parking cross |
| `tunnel_attached` | Jet bridge fully docked |
| `doors_open` | Cargo hold open (not passenger doors) |

Ground truth: root `timestamps.csv`. Videos (gitignored `raw_videos/`): `cloudy_6`, `night_6`, `rainy_6`, `sunny_6`; few-shot held out from `cloudy1`. Default sample grid: every **60s**; frames within **20s** of a state change → `near_boundary`.

### Layout

| Path | Role |
| --- | --- |
| `eval/run_experiment.py` | Main CLI: sample → smoke → score → reports |
| `eval/labels.py` | Interval labeling, phases, near-boundary |
| `eval/frames.py` | JPEG extract + contact sheets |
| `eval/prompt.py` | Prompt levels 1–4 + JSON parse/repair |
| `eval/few_shot.py` | Held-out 4-shot / 6-shot from `cloudy1` |
| `eval/azure_client.py` | Azure Responses/Chat + OpenRouter; disk cache |
| `eval/concurrency.py` | Thread pool + adaptive gate (halves on 429/5xx) |
| `eval/scoring.py` | Acc/P/R/F1, exact_match, flicker, latency |
| `eval/cost.py` | Azure $/1M token pricing |
| `eval/visualize_results.py` | Offline PNGs from `report_level*.json` |
| `eval/requirements.txt` | pip deps (venv; no `uv`/Makefile on this branch) |

### Prompt levels & models

1. Simple schema  
2. Descriptive cues  
3. Descriptive + **4-shot**  
4. Descriptive + **6-shot**  

Invalid JSON → one repair pass; still bad → incorrect. Few-shot frames from `cloudy1` are **held out** of scored samples (data-leak fix).

| Flag | Models |
| --- | --- |
| default | `gpt-5.6-luna`, `gpt-6-luna`, `gpt-4o` |
| `--mid` | + `gpt-6.1-terra`, `gpt-6.2-sol` |
| `--high` | + `gpt-6-astra`, `google/gemma-4-31b-it`, `qwen/qwen3.8-flash` |

Transport: GPT-5.6/6.* → Azure Responses (`reasoning.effort=medium`); `gpt-4o` → Chat Completions; Gemma/Qwen → OpenRouter.

### Run (`evaluation` branch)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r eval/requirements.txt
python -m eval.test_labels   # also test_visualizations, test_azure_client
python -m eval.run_experiment
python -m eval.run_experiment --prompt-level 3 --mid
python -m eval.run_experiment --models gpt-4o,gpt-5.6-luna
python -m eval.visualize_results   # charts only; no model calls
```

Env: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`; `OPENROUTER_API_KEY` for `--high`; Langfuse only with `--langfuse`.

Concurrency: default `--max-concurrent-models 3` (uncached); per-model semaphore 1; adaptive backoff on 429/5xx. Disk cache under `outputs/vlm_eval/cache/` reused across runs; run dirs are never overwritten.

### Metrics & outputs

Per-state accuracy/precision/recall/F1; `exact_match`; parse failures; **flicker** (pred flips with stable GT); latency; cost. Layout under `outputs/vlm_eval/` (gitignored): `run-<UTC>/` with frames, manifests, predictions JSONL, `report_level*.json`, plots.

---

## Contrast: two eval systems

| | **`evaluation` branch** | **`dev` agent eval** |
| --- | --- | --- |
| What | Frame VLM stand-state | Full agent Q&A over cameras |
| Code | Top-level `eval/` | `src/cctv/eval/` |
| CLI | `python -m eval.run_experiment` | `uv run cctv-eval` / `make eval` |
| Labels / questions | `timestamps.csv` | `configs/eval_questions.yaml` |
| Outputs | `outputs/vlm_eval/` | `outputs/end_to_end_eval/` |
| Charts | `eval.visualize_results` | `make eval-charts` / `--charts` |
| Compare-tools | Absent | `make eval` (internet/weather off vs on) |

---

## Git conventions

- Develop the app on **`dev`**.
- Apron VLM benchmark work on **`evaluation`** (checkout or `git show`; do not mix trees casually).
- Notebooks / old data: **`experiments`** / `archive/experiments`.
- When changing how someone runs, configures, or uses the app on `dev`, keep `README.md`, `src/cctv/README.md`, `docs/AGENT.md`, and `AGENTS.md` in sync (see `.cursor/rules/keep-docs-current.mdc`).
