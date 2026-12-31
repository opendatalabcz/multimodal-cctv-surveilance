# CCTV agent

A FastAPI chat API and a React UI for looking at configured CCTV stills. The model runs a custom Azure function-calling loop: it fetches frames, then finishes the turn by calling `submit_answer`. The UI talks to the API over `/api` only.

Runtime detail is in [docs/AGENT.md](docs/AGENT.md).

## Catalog

Cameras are grouped **sector → location → camera**. A camera is available only when the sector, the location, and the camera are all enabled.

The committed catalog has **27 cameras** in three sectors:

| Sector | Locations | Cameras |
| --- | --- | --- |
| Prague | 14 | 22 stills from the city camera portal |
| Japan | Tokachi-Obihiro, Tokyo Airport | 2 YouTube livestreams |
| Namibia | Desert, Small Pond, River | 3 YouTube livestreams |

Prague locations: Charles Bridge (2), Holešovičky (2), Budějovická (1), Nuselský most (2), Barrandovský most (2), Hybernská (1), Bělocerkevská (1), Ječná (1), Mariánské náměstí (1), Argentinská (3), Strahovský tunel (2), Tunel Mrázovka (2), Náměstí Kinských (1), Malostranská (1).

A Prague camera id is `{location_id}_{portal id}` and its name is that portal id, for example `charles_bridge_101200` / `101200`. A livestream id ends in `_live`, for example `tokachi_obihiro_live`.

## Config

| File | What it holds |
| --- | --- |
| `configs/cameras.yaml` | Sectors, locations, cameras, and scene analysis |
| `configs/agent.yaml` | Model catalog, selected model, reasoning, verbosity, and tool toggles |
| `configs/eval_questions.yaml` | Questions asked by `make eval` |

`GET/PUT /api/config` reads and writes those files. The Config panel saves camera edits to `cameras.yaml`, and model, reasoning, verbosity, and tool toggles to `agent.yaml`. Secrets stay in the environment.

## Chat

- The header lists every enabled model in `configs/agent.yaml`. Set `enabled: false` on a catalog entry to keep it in the file without offering it in the header or including it in `make eval`. The saved default is GPT-6.1 Terra. GPT-4o, GPT-5.6 Luna, GPT-6 Astra, GPT-6.2 Sol, and GPT-6 Luna are the other enabled Azure models. GPT-5.6 Luna, GPT-6.1 Terra, and GPT-6 Luna can set reasoning effort, including `none`, and verbosity. GPT-6 Astra and GPT-6.2 Sol can set the same efforts except `none`, and verbosity. GPT-4o cannot. Gemma 4 31B (paid) and Qwen3.8 Flash are also enabled via OpenRouter, so they appear in the header and in `make eval`. Additional OpenRouter or Azure models can be added directly under `models:` in `configs/agent.yaml` without code changes.
- `list_cameras` and `get_camera_image` are always available. Image results are paged using the selected model's `max_images_per_request` (32 for the shipped models), with `next_offset` when another page remains.
- Optional tools follow two independent toggles: `internet` (DuckDuckGo) and `weather` (Open-Meteo). A third toggle, `annotations`, is on by default. Toggles apply on the next message.
- A turn ends only when the model calls `submit_answer` with the visible markdown, the frames to show, and up to three follow-up questions. With `annotations` on, the model adds a box, point, line, or polygon for each object the user asks about in any way (where it is, whether it is there, how many) when it is sure of what it is and where it sits, and leaves annotations empty for a general scene description, an object that is not visible, or when it is unsure. A shape with an unknown type, a wrong point count, or coordinates that are not whole numbers from 0 to 1000 is sent back to the model once to fix; after that the valid shapes are shown and the rest are dropped. The answer text does not draw on the picture. A follow-up can mark a frame already shown; that still is shown again with the new marks. With the toggle off, the model is told to leave annotations empty and the UI hides marks already stored on a turn. Turning it back on shows those stored marks. Valid highlights are not limited to eight; a 1,000-annotation platform guard protects the response.
- Conversations live in memory and reset when the API stops. Each turn also appends a line to `logs/chat_turns.jsonl`. Langfuse tracing is off unless `LANGFUSE_ENABLED` and both Langfuse keys are set.

External services are public demo APIs without an uptime guarantee.

## Run locally

To run the full app in one Docker container:

```bash
make up
```

Open http://localhost:8000. `make run` is an alias for `make up`; both build and start the Docker Compose app. Copy `.env.example` to `.env` and add at least one provider API key (`OPENROUTER_API_KEY` is the quickest way to test the app without Azure OpenAI access). When only one provider has credentials configured in `.env`, the UI automatically hides unconfigured providers' models and selects the first available model without overwriting `configs/agent.yaml`. Credentials are passed to the container at runtime and excluded from the image.

For user-configured HTTP camera URLs, the fetcher enforces an SSRF guard (blocking loopback, private RFC 1918, link-local, and metadata IPs unless `CCTV_ALLOW_PRIVATE_URLS=1` is explicitly set), enforces TLS verification on all HTTPS hosts except `bezpecnost.praha.eu` (which serves a self-signed chain), and caps downloaded image payloads at 15 MiB.

For native development with Vite hot reload, run `make install_dev`, then start `make api` and `make ui` in separate terminals. The UI is at http://localhost:5173 and proxies `/api` to the API on port 8000. `make help` lists every target.

See [frontend/README.md](frontend/README.md) for Docker details.

## Evaluation

```bash
make eval
```

`make eval` (`uv run cctv-eval --compare-conditions`) runs three dated condition suites across all questions and enabled models: `tools-off` (raw stills, external tools disabled), `tools-on` (raw stills with internet and weather enabled), and `preproc-on` (`denoise` + `clahe` preprocessing with external tools enabled). Each condition gets a separate dated run folder under `outputs/end_to_end_eval/`; `run.json` records its tool and preprocessing settings, and each `result.json` records the tools actually called. Within each run, every question uses a fresh chat at medium verbosity and that model's catalog reasoning default (`medium` for reasoning-capable models). GPT-6.1 Terra also sweeps `low`/`high` verbosity (at `medium` reasoning) and `low`/`high` reasoning effort (at `medium` verbosity), yielding 60 cases per condition. Up to eight cases run concurrently by default (`--workers N` changes that limit). This comparison does not change `configs/agent.yaml`. It makes more model calls than a single evaluation and incurs API costs. API credentials and reachable cameras are required; the API server itself does not need to be running.

To run one standard evaluation using the current tool settings instead of the paired comparison, use `uv run cctv-eval`. The `--compare-tools` option is also available on that command.

```bash
uv run cctv-eval --model gpt-4o --question charles-bridge-walk
uv run cctv-eval --compare-tools --workers 2
uv run cctv-eval --run 2026-11-17T113445
uv run cctv-eval --run 2026-11-17T113445 --verbosity low --force
uv run cctv-eval --screenshot
```

`--run` continues that folder. A question that already has `result.json` is skipped. `--force` replaces those finished questions, and it only applies together with `--run`.

`--screenshot` also saves `screenshot.png` from the UI and runs cases sequentially because they share the UI and temporarily modify `configs/agent.yaml`. That needs `make up` and a one-time `uv run playwright install chromium`. The browser asks the question again, and the header's model, reasoning, and verbosity selects save `configs/agent.yaml` for that turn. The runner restores the file afterward. If the browser step fails, the answer files stay and the error is recorded in `result.json`.

### Grading

```bash
make eval-report
```

`make eval-report` makes no model calls. It rewrites `grading.csv` inside the latest run folder from that run's `result.json` files, with one row per answer. `uv run cctv-eval --report --run 2026-11-17T113445` rewrites one earlier run. Token counts and `model_calls` cover the whole turn, and the token columns read both Azure names (`input_tokens`) and chat-completions names (`prompt_tokens`). `retrieval_precision` and `retrieval_recall` compare the cameras the model tried during the turn with `expected_cameras` in `configs/eval_questions.yaml`. Tried (`attempted_camera_ids`) means every camera it requested, mapped to its catalog id, plus every camera that was fetched, so a camera whose fetch failed still counts. A requested name that matches no camera stays as typed and counts as a wrong pick. `selection_precision` and `selection_recall` do the same for the cameras the answer showed. Rewriting the sheet reads that file again, so changing a list updates the scores without another model run. A question with no list stays blank. Fill in `correctness_1_to_5`, `clarity_1_to_5`, and `notes` by hand. Regenerating the sheet keeps those three columns.

- **Correctness (1–5):** 5 means every claim matches the frames the answer showed, and nothing it says is missing from the question's scope. 1 means it describes something the frames do not show.
- **Clarity (1–5):** 5 means a reader can act on the answer without re-reading it. 1 means it is hard to follow or repeats itself.

### Charts

```bash
make eval-charts
uv run cctv-eval --charts --run 2026-11-17T113445
uv run cctv-eval --charts --all-runs
```

`make eval-charts` makes no model calls. It writes PNG charts and `summary.csv` into `charts/` inside the latest run folder (`--run` picks another). `--all-runs` pools every run under `outputs/end_to_end_eval/` and writes to `outputs/charts/`, which sits outside that folder because the runner treats any folder there that is not a run id as old results. The charts use plotnine and are installed by `make install_dev`.

- `duration.png` and `duration_per_call.png` show horizontal distributions per model/configuration, with each case as a dot. Duration includes camera fetches; per-call duration is an estimate, not individual call timing.
- `tokens.png` and `model_calls.png` show mean input and output tokens and mean model calls per case.
- `retrieval.png` and `selection.png` show mean precision and recall against `expected_cameras`. Selection reads low when a model correctly leaves out a camera that returned a placeholder image.
- `success.png` compares the share of cases completed successfully.
- `correctness.png` shows the hand-entered scores from each run's `grading.csv`. It stays empty until those columns are filled in.
- `duration_by_run.png` (only with `--all-runs`) draws a median line per model over the runs in which it appears.
- `summary.csv` holds the numbers behind the charts: case count, failed count, medians, means, and run count per model and verbosity.

Only successful cases are charted. A model with no verbosity setting is labeled `default`. Each label carries its case count, and a model seen in one run is marked `1 run`. `outputs/` is gitignored, so back up the run folders yourself: the pooled charts only cover the runs still on disk.

## Tests

```bash
make test
```

Default tests mock external HTTP across 19 test modules (253 passed, 1 live integration test skipped offline); no live network or API keys required.
