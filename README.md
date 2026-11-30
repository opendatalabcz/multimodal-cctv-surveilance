# Stand-state evaluation

This evaluation scores vision models on single frames from a fixed airport apron camera. Each frame is judged for three states:

- `parked` — the aircraft nose wheel is stopped on the yellow parking cross
- `tunnel_attached` — the passenger jet bridge is fully docked
- `doors_open` — a cargo hold is open (passenger doors do not count)

Ground truth is `timestamps.csv`. `eval/run_experiment.py` samples the videos in `raw_videos/`, calls Azure OpenAI (and OpenRouter for the Gemma and Qwen models), and writes accuracy, flicker, and cost under `outputs/vlm_eval/`. Langfuse dataset experiments and traces are disabled by default; pass `--langfuse` to enable them.

## Data

Four clips, named by weather: `cloudy_6`, `night_6`, `rainy_6`, `sunny_6`.

`timestamps.csv` has one row per video. A state is true from its start time up to, but not including, its end time. The value `end` means the state lasts until the video ends.

| State | Start column | End column |
| --- | --- | --- |
| `parked` | `parked` | `left_parking` |
| `tunnel_attached` | `tunnel_attached` | `tunnel_detached` |
| `doors_open` | `doors_open` | `doors_closed` |

The default grid is one frame every 60 seconds, starting at 0, while the timestamp is at least one second inside the file. A frame within 20 seconds of a state change is marked `near_boundary`.

## Prompt levels and examples

The model must return one JSON object with `parked`, `tunnel_attached`, `doors_open`, and `description`. By default, `eval/run_experiment.py` runs all four levels in order; `--prompt-level` selects only the specified level. The prompt text is in `eval/prompt.py`, and the example frames are in `eval/few_shot.py`.
Use `--output-dir` to choose a different base directory for timestamped run folders and the shared cache.

| Level | Prompt | Examples sent with each frame |
| --- | --- | --- |
| 1 | Simple: the three states and the output format, no visual hints | none |
| 2 | Descriptive: adds what to focus on and what to avoid for each state | none |
| 3 | Descriptive | `4-shot`: all-false, parked, parked+tunnel, and all-true frames from `cloudy1.mp4` |
| 4 | Descriptive | `6-shot`: the four level-3 examples plus all-true and parked-with-tunnel-and-cargo-doors closed frames from `cloudy1.mp4` |

The example frames are held out from `cloudy1.mp4` and are never scored. To inspect them without making model or Langfuse requests, run `python -m eval.run_experiment --prepare-examples-only`. The command prints the generated HTML paths; use `--prompt-level 3` or `--prompt-level 4` to preview one set.

When all prompt levels are selected, prompt-level runs overlap. A shared adaptive request gate limits the total number of uncached API calls to `--max-concurrent-models`, and a per-model semaphore ensures each model has only one in-flight uncached request. Cached responses do not occupy either limiter. On HTTP 429 or 502/503/504 responses, the gate halves the current limit (minimum 1). The limit does not increase automatically during the run. At most three API calls run concurrently by default. `--high` includes eight models, so the default cap runs them in several waves.

If the first reply is not that JSON object, the frame is sent once more with a repair prompt. A reply that still does not parse counts as wrong.

## Models

| Deployment | API | Level | Input / cached / output, USD per 1M tokens |
| --- | --- | --- | --- |
| `gpt-5.6-luna` | Responses API, reasoning effort `medium` | default | 0.20 / 0.02 / 1.20 |
| `gpt-6-luna` | Responses API, reasoning effort `medium` | default | 0.10 / 0.01 / 0.50 |
| `gpt-4o` | Chat Completions | default | 2.50 / 1.25 / 10.00 |
| `gpt-6.1-terra` | Responses API, reasoning effort `medium` | `--mid` | 1.00 / 0.05 / 5.00 |
| `gpt-6.2-sol` | Responses API, reasoning effort `medium` | `--mid` | 2.00 / 0.10 / 10.00 |
| `gpt-6-astra` | Responses API, reasoning effort `medium` | `--high` | 10.00 / 1.00 / 50.00 |
| `google/gemma-4-31b-it` | OpenRouter chat completions (paid) | `--high` | token counts only |
| `qwen/qwen3.8-flash` | OpenRouter chat completions | `--high` | token counts only |

Prices are Azure OpenAI Global Standard, short context. Confirm the `gpt-6.2-sol` price in the Azure portal before trusting the cost column. The OpenRouter models have no price in `eval/cost.py`, so only their token counts are recorded.

Levels include the ones before them:

- **Default** (`python -m eval.run_experiment`): `gpt-5.6-luna`, `gpt-6-luna`, `gpt-4o`
- **`--mid`**: default plus `gpt-6.1-terra` and `gpt-6.2-sol`
- **`--high`**: every model above, including `gpt-6-astra`, Gemma 4 31B, and Qwen3.8 Flash

`--models` takes an exact comma-separated list instead of a level. Passing `--models` with `--mid` or `--high`, or passing two level flags, is an error.

Before each level's full scoring, every selected model is checked against up to eight smoke frames, respecting the model concurrency cap. A model's smoke check stops at its first invalid reply; full scoring starts only if every selected model passes.

The OpenRouter models need `OPENROUTER_API_KEY` in `.env`. `OPEN_ROUTER_API_KEY` is also accepted. The run stops before any frame is sent if a selected model needs the key and it is missing.

Each answer is cached under `outputs/vlm_eval/cache/` by model, interval, input fingerprint, prompt id, and few-shot id. A transport failure is not cached, so a later run can retry it. Token cost uses the Azure prices in `eval/cost.py`.

## Metrics

For each state: accuracy, precision, recall, and F1. `exact_match` is the share of frames where all three booleans are correct. Parse failures count as incorrect and are reported separately.

Flicker is a prediction change between two adjacent frames on the same video whose ground truth did not change.

Figures are written overall, per video, and for the near-boundary frames.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt
```

Put these in `.env` at the project root. The endpoint may be the Azure resource root or a URL that already ends in `/openai/v1`.

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `OPENROUTER_API_KEY` — only for `--high` or `--models` that include Gemma or Qwen
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` (or `LANGFUSE_HOST`) — only when using `--langfuse`
- `LANGFUSE_CAPTURE_IMAGES` — set to `true` to attach the JPEGs to Langfuse traces

## Run

```bash
python -m eval.test_labels
python -m eval.test_visualizations
python -m eval.test_azure_client
python -m eval.run_experiment --prepare-examples-only                # create example JPEGs/HTML only; no model calls
python -m eval.run_experiment --prepare-examples-only --prompt-level 4
python -m eval.run_experiment                                  # levels 1–4, default models; no Langfuse
python -m eval.run_experiment --max-concurrent-models 2        # lower parallel model cap
python -m eval.run_experiment --langfuse                       # enable Langfuse dataset experiments and traces
python -m eval.run_experiment --prompt-level 1
python -m eval.run_experiment --prompt-level 3 --mid
python -m eval.run_experiment --prompt-level 4 --high --interval-seconds 60
python -m eval.run_experiment --prompt-level 4 --models gpt-4o,gpt-5.6-luna
```

## Visualize results

After generating experiment reports, create static accuracy plots without sending model requests or Langfuse traces:

```bash
uv pip install --python .venv/bin/python -r eval/requirements.txt
uv run --python .venv/bin/python python -m eval.visualize_results
uv run --python .venv/bin/python python -m eval.visualize_results --model gpt-4o --prompt-level 3
```

The default command uses the latest run that contains reports, then plots exact-match and per-state accuracy across prompt levels for each interval/model tier. Pass `--reports-dir outputs/vlm_eval/<run-id>` to select an earlier run. Add `--model` and `--prompt-level` together to also generate four confusion matrices (combined across all three state decisions, then one per state). The combined and per-state matrices use Yes/No axes and count annotations; parse failures are excluded and noted. Use `--model-level` and/or `--interval-seconds` to filter reports or resolve an ambiguous model selection. PNGs are written to that run's `plots/` directory by default; `--output-dir` changes the destination.

Accuracy plots now include three views per interval/model tier: an all-model comparison with distinct categorical colors, a selected-small-model comparison with shades ordered by public release date, and a GPT-6-only comparison ordered by official product tier as a qualitative size proxy (not parameter counts, which OpenAI does not publish). The small-model dates are based on the [GPT-4o announcement](https://openai.com/index/hello-gpt-4o/) and the [OpenAI API changelog](https://developers.openai.com/api/docs/changelog); the GPT-6 proxy order is Luna, Terra, Sol, Astra. Confusion matrices retain their model-family shades.

## Outputs

Each experiment or preview gets a unique `run-<UTC timestamp>/` folder under `outputs/vlm_eval/`. `--run-id` can set a readable folder name; existing run folders are never overwritten. Each experiment's `run.json` records its settings, video and timestamp-file SHA-256 hashes, and an input fingerprint.

Within each run folder:

- `frames/{interval}s/` — one JPEG per scored timestamp
- `manifest_level{n}_{interval}s.json` — the scored samples and their labels for each prompt level
- `contact_sheet_level{n}.html` — each prompt level's frame set with labels; near-boundary frames are highlighted
- `few_shot/` — example JPEGs and HTML previews for the sets used by that run
- `predictions/{model-slug}_level{n}.jsonl` — per-frame truth, prediction, raw/parsed output, parse/cache status, usage, and latency
- `report_level{n}_{model_level}.json` — one summary per prompt level and model level
- `run.json` — run settings, status, and input fingerprints
- `plots/` — accuracy-comparison PNGs and optional confusion matrices

The shared `outputs/vlm_eval/cache/` stores raw model replies keyed by the input fingerprint and prompt configuration, so identical inputs can reuse results across runs without mixing changed source videos.

`raw_videos/` and `outputs/` are gitignored. Place scoring clips directly under `raw_videos/` and training-only clips under `raw_videos/training/`; the experiment runner scores only the direct videos and loads few-shot examples from either location. `camera_images/` is earlier collected stills and is not read by this evaluation.
