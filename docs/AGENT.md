# CCTV agent runtime

This project uses a **custom Azure OpenAI function-calling loop**, not [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) (LangGraph). Deep Agents is a harness for long-running work (planning files, a virtual filesystem, subagents, summarization). Here the job is: read configured cameras, fetch a still, show it to the vision model, answer in chat.

Stay on this loop because:

- Frames are injected as JPEG parts after a tool returns a file path. LangChain-style tool results are usually text; we would still custom-wire vision.
- Azure is already called with `api-key` headers in `cctv.utils.azure`.
- The React UI talks only to FastAPI. Swapping the agent runtime would not change the HTTP contract.

Revisit Deep Agents only if you need long research traces, parallel subagents, or LangSmith as a thesis chapter. Tools are registered in one place so fetch code would not need a rewrite.

## Layout

| Piece | Role |
| --- | --- |
| `frontend/` | React chat + config panel |
| `src/cctv/api/` | FastAPI: config, conversations, chat turns, image files |
| `src/cctv/analysis/` | `chat_with_tools`, camera metadata, frame selection |
| `src/cctv/tools/` | Tool schemas + executors |
| `src/cctv/config/` | YAML load/save, effective enablement, system prompt |
| `src/cctv/fetch/` | Stills from Prague ids, image URLs, and YouTube live |
| `src/cctv/observability/` | Optional Langfuse tracing |
| `src/cctv/utils/` | Azure env config and filesystem paths |
| `configs/cameras.yaml` | Sector, location, and camera catalog, including scene analysis |
| `configs/agent.yaml` | Model catalog, selected model, reasoning, verbosity, tool flags, and preprocessing flags |

```mermaid
flowchart LR
  configPanel[Config panel]
  cameraYaml[cameras.yaml catalog]
  agentYaml[agent.yaml settings]
  chatUI[Chat UI]
  fastApi[FastAPI run_chat_turn]
  chatLoop[chat_with_tools]
  tools[Enabled tools]
  getCamera[get_camera_image]
  fetch[get_image]
  jpeg[JPEG on disk]
  vlm[VLM + UI image URLs]

  configPanel --> cameraYaml
  configPanel --> agentYaml
  chatUI --> fastApi
  fastApi --> chatLoop
  chatLoop --> tools
  tools --> getCamera
  getCamera --> cameraYaml
  getCamera --> fetch
  fetch --> jpeg
  jpeg --> vlm
```

## Config (`cameras.yaml` + `agent.yaml`)

`configs/cameras.yaml` is the camera catalog, including scene analysis. `configs/agent.yaml` is the model catalog, the selected model, and the tool flags. `GET/PUT /api/config` reads and writes those files. The Config panel saves camera edits to the camera file, and tool toggles, model, reasoning, and verbosity to the agent file.

The example below is the loaded shape. Sectors, locations, and cameras live in the camera file. Tools and models live in the agent file.

```yaml
sectors:
  - id: prague
    name: Prague
    enabled: true
  - id: japan
    name: Japan
    enabled: true
locations:
  - id: charles_bridge
    name: Charles Bridge
    sector_id: prague
    enabled: true
    lat: 50.0865
    lon: 14.4119
cameras:
  - id: charles_bridge_101200
    name: "101200"
    source: "https://.../cameras/101200/image"
    sector_id: prague
    location_id: charles_bridge
    enabled: true
tools:
  internet: false   # Internet search (web_search via DuckDuckGo)
  weather: false    # Open-Meteo measured/forecast data
  annotations: true   # Draw model highlights on shown frames
preprocessing:
  denoise: false    # Edge-preserving bilateral filter on YCbCr luminance
  clahe: false      # 8x8 tile CLAHE (clip_limit=2.0) on luminance
  sharpen: false    # Unsharp masking (radius=1.2, percent=110, threshold=3)
models:
  - id: gpt-5.6-luna
    label: GPT-5.6 Luna
    provider: azure
    transport: responses
    max_images_per_request: 32
    reasoning:
      choices: [none, low, medium, high, xhigh, max]
      default: medium
      locked: false
    verbosity:
      choices: [low, medium, high]
      default: medium
      locked: false
  - id: gpt-4o
    label: GPT-4o
    provider: azure
    transport: chat_completions
    max_images_per_request: 32
    reasoning:
      choices: []
      default: default
      locked: true
    verbosity:
      choices: []
      default: medium
      locked: true
  - id: gpt-6-astra
    label: GPT-6 Astra
    provider: azure
    transport: responses
    max_images_per_request: 32
    reasoning:
      choices: [low, medium, high, xhigh, max]
      default: medium
      locked: false
    verbosity:
      choices: [low, medium, high]
      default: medium
      locked: false
  - id: gpt-6.1-terra
    label: GPT-6.1 Terra
    provider: azure
    transport: responses
    max_images_per_request: 32
    reasoning:
      choices: [none, low, medium, high, xhigh, max]
      default: medium
      locked: false
    verbosity:
      choices: [low, medium, high]
      default: medium
      locked: false
  - id: gpt-6.2-sol
    label: GPT-6.2 Sol
    provider: azure
    transport: responses
    max_images_per_request: 32
    reasoning:
      choices: [low, medium, high, xhigh, max]
      default: medium
      locked: false
    verbosity:
      choices: [low, medium, high]
      default: medium
      locked: false
  - id: gpt-6-luna
    label: GPT-6 Luna
    provider: azure
    transport: responses
    max_images_per_request: 32
    reasoning:
      choices: [none, low, medium, high, xhigh, max]
      default: medium
      locked: false
    verbosity:
      choices: [low, medium, high]
      default: medium
      locked: false
model: gpt-4o
```

The chat header selects `model` and, when the model allows it, `reasoning` and `verbosity`. Each model keeps its own values. The model catalog, the selected model, and any reasoning or verbosity value that differs from that model's catalog default are stored in `configs/agent.yaml`. A catalog entry with `enabled: false` stays in the file. The header omits it, a saved selection of that id falls back to the first enabled model, and `make eval` skips it. `cctv-eval --model` rejects a disabled id. A missing `enabled` flag means the model is in use, and a save omits `enabled: true`. `PUT /api/config` ignores a client `models` list and rejects an unknown model id, a disabled model id, or a value that model does not allow. If `AZURE_OPENAI_MODEL` names a deployment missing from the file, that deployment is appended so it stays selectable. A legacy Luna `default` reasoning value is clamped to its explicit catalog default, `medium`.

GPT-5.6 Luna, GPT-6 Astra, GPT-6.1 Terra, GPT-6.2 Sol, and GPT-6 Luna use the Responses API (`/openai/v1/responses`) for tool-enabled chat because Azure rejects function tools combined with explicit reasoning on Chat Completions. Their effort is sent as `reasoning.effort`; non-medium verbosity is sent as `text.verbosity`. Each response asks for `reasoning.encrypted_content`. Those reasoning items are stored only on the in-memory Azure transcript and replayed before the matching function calls, so the model can continue the thought without writing it into the visible answer. GPT-5.6 Luna, GPT-6.1 Terra, and GPT-6 Luna support `none`, `low`, `medium`, `high`, `xhigh`, and `max`; Astra and GPT-6.2 Sol support the same list except `none`. GPT-4o stays on Chat Completions with no reasoning or verbosity control, and those fields are omitted. Camera metadata analysis sends no tools and neither setting, so it stays on Chat Completions for every model. Each assistant reply stores the deployment id, and the UI shows its catalog label. The welcome message is unlabeled. `provider` is `azure` for the Azure deployments and `openrouter` for the free Gemma entries. `cctv.utils.providers.resolve_model_config` picks the client for the selected model; an unknown provider is rejected before any request is made.

OpenRouter models (`provider: openrouter`) use chat completions at `https://openrouter.ai/api/v1/chat/completions` with `Authorization: Bearer` from `OPENROUTER_API_KEY` (`OPEN_ROUTER_API_KEY` is also read). The payload sends `max_tokens`, not `max_completion_tokens`, because the free endpoints do not accept the Azure name. Reasoning and verbosity are locked to their defaults and omitted. The two free Gemma entries are `enabled: false`. Gemma 4 31B (paid) and Qwen3.8 Flash are enabled, so the header and `make eval` offer them. Qwen3.8 Flash's default thinking is left on because reasoning is locked to the default. Camera metadata analysis uses the selected model, so it goes to OpenRouter too when one of these models is selected. OpenRouter endpoints can route frames to third-party providers that may log them, free or paid; check the OpenRouter privacy settings before sending live footage.

### Catalog hierarchy

Config is **sector → location → camera**. GPS lives on **locations**; cameras inherit location coordinates for routing and prompts unless a camera sets its own optional override.

Committed catalog counts:

| Level | Count | Notes |
| --- | --- | --- |
| Sectors | 3 | Prague, Japan, Namibia (+ implicit Unassigned for legacy) |
| Locations | 19 | 14 Prague + 2 Japan + 3 Namibia |
| Cameras | 27 | 22 Prague portal stills + 5 YouTube livestreams |

Prague locations: Charles Bridge (2), Holešovičky (2), Budějovická (1), Nuselský most (2), Barrandovský most (2), Hybernská (1), Bělocerkevská (`410034`), Ječná (1), Mariánské náměstí (1), Argentinská (3), Strahovský tunel (2), Tunel Mrázovka (2), Náměstí Kinských (1), Malostranská (`101046`). Japan is Tokachi-Obihiro (`3nsYPW9PtDY`) and Tokyo Airport (`2PIdi3Xa7TY`). Namibia is three watering-hole livestreams: Desert (`AeMUdOPFcXI`), Small Pond (`ydYDqZQpim8`), and River (`qwvk5hbEJnY`).

A Prague camera id is `{location_id}_{portal id}` and its name is that portal id. A livestream id ends in `_live`.

### Sectors, locations, and effective enablement

Each **sector**, **location**, and **camera** has an `enabled` toggle. A camera is **effectively enabled** only when **all three** are on:

`sector.enabled AND location.enabled AND camera.enabled`

```mermaid
flowchart LR
  sectorSwitch[Sector on]
  locationSwitch[Location on]
  cameraSwitch[Camera on]
  effective[Agent can fetch]
  sectorSwitch --> effective
  locationSwitch --> effective
  cameraSwitch --> effective
```

- Disabled entries stay in YAML; child switches keep their saved state when a parent is off.
- They are excluded from `list_cameras`, the system prompt, and successful `get_camera_image` fetches.
- Legacy configs without `locations` or `location_id` load under an implicit **Unassigned** location under the camera’s sector (or global Unassigned).
- Saving rejects removing a **location** while any camera still references it, or removing a **sector** while any location (or camera) still references it (HTTP 400 from `PUT /api/config`).

Turning `internet` on alone does **not** enable weather. A leftover `maps` or `google_maps` flag in an older file is ignored.

`GET` returns the loaded config. Tool toggles take effect on the **next chat message** without restarting the API.

If a place is missing, the agent should tell the user to add it in the Config panel (name, location GPS, source). It must not invent URLs.

## Camera-first routing

The system prompt (`src/cctv/config/prompt.py`) instructs the model to:

- Fetch **all configured cameras** that match a named place (by name or GPS area) in **one** `get_camera_image` call (`cameras: [...]`), not a single random sample and not one tool call per camera.
- For questions with **no location**, sample **one camera per configured location** when locations exist (otherwise fall back to GPS clustering).
- Fetch every matching camera. `get_camera_image` pages the requested camera list using the selected model's `max_images_per_request` (32 for the shipped models). A result with `next_offset` means the model should request the next page with the same camera list.
- Describe **visible** conditions from camera frames first.
- Use `get_weather` only when the Weather toggle is on, and clearly label measured/forecast data vs camera-observed conditions.
- Use `web_search` for news/context when Internet search is on — **not** as a weather API.
- Never claim Internet or weather capabilities when those toggles are off.

`run_chat_turn` reloads config before every user message and passes `max_tool_rounds=16` so a generous camera batch plus optional external calls can complete. Optional `model`, `reasoning`, and `verbosity` arguments apply to that call only and are not written to `configs/agent.yaml`. `cctv-eval` asks each question in `configs/eval_questions.yaml` once per enabled model at verbosity medium and the model's catalog reasoning default. GPT-6.1 Terra also runs reasoning `low` and `high` at verbosity `medium`. `--verbosity` forces that one level on every model that allows it. `none`, `xhigh`, and `max` stay header choices.

## Model-facing tools

Tools exposed to Azure depend on the current toggles (`cctv.tools.tool_schemas_for_config`):

| Name | When enabled | Effect |
| --- | --- | --- |
| `list_cameras` | always | JSON list of **effectively enabled** cameras (id, name, GPS, source, source_type, sector_id, location_id, location_name) |
| `get_camera_image` | always | Resolves YAML `source` for one or more **effectively enabled** cameras, fetches one model-sized page of stills (in parallel), and returns metadata + JPEG paths + `next_offset` when another page remains; disabled or unknown ids return a clear error per camera |
| `submit_answer` | always | Ends the turn. Arguments are the visible markdown, the frames to show (with optional box, point, line, or polygon highlights when `annotations` is on), and up to three follow-up questions. A plain-text ending is not shown; the loop asks once more with this tool required |
| `web_search` | `internet` | Up to 5 DuckDuckGo text results (title, URL, snippet) via `ddgs` |
| `get_weather` | `weather` | Open-Meteo current conditions + 3-day forecast (coordinates or place name) |

All executors are registered in `src/cctv/tools/__init__.py`. Only enabled schemas are sent to Azure; absence from the schema list is the capability gate.

Low-level `get_image(source)` remains as **implementation**. It is not registered as a model tool.

### External service limits (demo / research grade)

These are free public services without uptime guarantees:

| Service | Module | Limits / notes |
| --- | --- | --- |
| DuckDuckGo (`ddgs`) | `web_search.py` | Max 5 results; empty/rate-limited responses return a tool error |
| Open-Meteo | `weather.py` | No API key; geocoding via Open-Meteo search API |

External failures return a tool result (not a chat crash) so the model can explain that the source was unavailable.

After `get_camera_image` succeeds, `chat_with_tools` appends a **frame-ref** user message (JPEG paths and camera ids, not base64). Each Azure POST expands only the **latest** frame-ref to vision parts (`detail: high`), up to the selected model's `max_images_per_request`; older refs become a `Previously viewed: …` stub. Across paged calls, every fetched frame remains selectable by `submit_answer`. `images` selects which frames stay on the latest ref, in that order. A follow-up with no new fetch can still see those stills and can show them again, including new annotations. An empty list shows no frames. A camera id that was neither fetched this turn nor still attached is dropped. Highlights are drawn only from each image's annotations, not from the answer text. The `annotations` flag in `tools` (off by default) gates that instruction and the overlay. On, the model marks each object the user asks about in any way (where it is, whether it is there, how many) when it is sure of what it is and where it sits, and leaves annotations empty for a general scene description, an object that is not visible, or when it is unsure. Off, it is told to leave annotations empty, and the UI hides stored marks until the flag is turned on again. Shapes are: `box` (two opposite corners), `point` (one point), `line` (2–8 points), or `polygon` (3–12 points). Coordinates are integers from 0 to 1000, with x and y normalized independently. Unknown cameras and duplicate frames are dropped. When `annotations` is on and a submitted annotation has an unknown type, a wrong point count, or coordinates that are not whole numbers from 0 to 1000, `submit_answer` returns an error that names each problem and the model gets one retry; this matters because Responses tools are sent with `strict: false`, so the schema is not enforced and a model can send decimals or pixel values. After the retry the valid annotations are shown and the invalid ones are dropped. Valid annotations are retained up to a 1,000-item platform guard per image. FastAPI sends each kept frame as `{ url, cameraId, annotations }` with a URL like `/api/images/...`. Resting marks are thin outlines on the thumbnail and in the expanded view. Hovering the interior of a shape's box, or its legend row, thickens that outline; the others stay thin. Thumbnails have no labels. The stored transcript is a normal assistant message, not the tool call. Do not put large base64 blobs in stored transcripts. `get_camera_image` accepts `cameras: [id or name, ...]`, optional `offset` / `limit`, and `camera` for a single name.

Each chat turn appends one JSON line to `logs/chat_turns.jsonl` under the data directory (`turn_id`, `conversation_id`, tool rounds/names, presented camera ids and annotation types, `annotation_retried`, `annotations_dropped`, Azure `usage`, `duration_ms`). `turn_id` is also the Langfuse trace id when tracing is on.

## LLM tracing (Langfuse)

Tracing is optional and off unless `LANGFUSE_ENABLED=true` and both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set. The API reads those from the environment, not from YAML or the browser. `LANGFUSE_BASE_URL` defaults to Langfuse Cloud EU (`https://cloud.langfuse.com`).

The free Hobby plan includes 50,000 units per month and about 30 days of history. It is meant for development and live demos, not a permanent archive. A shared trace includes whatever was exported. Hobby allows two users.

Each user message becomes one `answer-chat` agent trace, tagged `chat`. The conversation id is the Langfuse session. Nested observations are one `generate-reply` generation per Azure request and one `tool` or `retriever` observation per tool call. Camera metadata analysis is its own `describe-camera` generation, tagged `camera-metadata`. Traces are marked `development` unless `LANGFUSE_TRACING_ENVIRONMENT` is set. The trace records the prompt, answer, tool arguments, tool text, model, transport, reasoning, verbosity, latency, and normalized token counts. Azure deployment names such as `gpt-5.6-luna` are not in Langfuse's public price list, so a blank dollar cost is expected; token counts are the source of truth.

Secrets and `encrypted_content` are removed before anything is sent to Langfuse. Frame bytes are not uploaded unless `LANGFUSE_CAPTURE_IMAGES=true`. With that switch on, each fetched JPEG is attached once, on the tool span that fetched it. Later model calls keep the camera id, path, and image metadata. Camera metadata analysis is the exception: its single generation carries the frame when capture is on, because there is no tool span. Public CCTV frames can still show identifiable people, so treat the Langfuse project as sensitive and do not leave capture on unless you want those images in the trace.

Export failures are logged and do not fail the chat. The UI path flushes after the answer is queued. Process shutdown flushes anything still batched. The local JSONL summary is written either way.

## How to add a tool

1. Add `YOUR_TOOL` schema and `execute_your_tool(arguments) -> { "tool_content": str, "image_path": str | None, "image_paths"?: list[str] }` in `src/cctv/tools/`.
2. `register_tool(YOUR_TOOL, execute_your_tool)` in `src/cctv/tools/__init__.py`.
3. Wire the name into `tool_names_for_config` in `registry.py` if it is toggle-gated, or `_BASE_NAMES` if always on.
4. Mention it in `build_system_prompt` if the model needs extra policy.
5. Add a unit test that calls `execute_tool("your_tool", ...)` with HTTP mocked.

The chat loop already dispatches by name and injects any `image_path` / `image_paths`.

## HTTP API (chat)

- `GET/PUT /api/config` — `sectors`, `locations`, `cameras`, `tools`: `{ "internet": bool, "weather": bool, "annotations": bool }`
- `POST /api/conversations`
- `GET /api/conversations/{id}`
- `POST /api/conversations/{id}/messages/stream` with `{ "content": "..." }` — SSE `status` / `done` / `error` events. Does not stream tokens.
- `GET /api/images/{relative-path}` — JPEG under the data directory only

Conversations are in memory and reset when the API process stops. The UI stores the conversation id in `sessionStorage` and resumes via `GET /api/conversations/{id}` (New chat creates a fresh id). Each successful or failed chat turn appends a line to `logs/chat_turns.jsonl` under the data directory. `tokens` is summed over every model call in the turn, not just the last one. `chat_with_tools` also returns `model_calls`, `fetched_camera_ids`, and `requested_camera_ids` for a successful turn. While a turn is running, the chat bubble shows tool-progress text (fetching cameras, analyzing frames, weather/search) from the stream endpoint.

## Run

From this directory:

```bash
make install_dev
make up
```

`make up` builds and starts the full Docker Compose app (FastAPI API + built React UI) on [http://localhost:8000](http://localhost:8000). For local hot-reloading, `make api` runs FastAPI on port 8000 and `make ui` runs Vite on [http://localhost:5173](http://localhost:5173) (proxying `/api`). Set Azure OpenAI env vars for the API process, and set `OPENROUTER_API_KEY` too if you select an OpenRouter model.

`make eval` runs `cctv-eval` and writes a new `outputs/end_to_end_eval/<local time>/` folder. It does not need the API process. It does need Azure credentials and reachable cameras. `--screenshot` is the exception: it opens the UI, so `make up` has to be running, and it asks the question a second time in the browser. The UI saves the selected model, reasoning, and verbosity for that turn; the runner puts `configs/agent.yaml` back afterward. `cctv-eval --report` and `--charts` read the saved `result.json` files and call no model. Retrieval precision and recall use the cameras the model tried: each requested id or name is mapped to a catalog id with `resolve_camera`, then joined with the fetched ids.

## Tests

Default pytest uses mocked HTTP — no live network:

```bash
make test
```

## Config panel UI

The sidebar groups cameras into collapsible **sector accordions**, each containing nested **location accordions**:

- **Sector switch** — top-level enable toggle; persists immediately (optimistic update with rollback on failure).
- **Location switch** — middle-level enable toggle; same immediate persistence. When the sector is disabled, location switches show saved state but are non-interactive.
- **Camera switch** — leaf enable toggle; same immediate persistence. When the sector or location is disabled, camera switches show saved state but are non-interactive; parents are visually muted.
- **Active count** — number of cameras that are effectively enabled in that sector or location.
- **Structural edits** (sector/location/camera names, assignments, add/remove) are local until **Save configuration**. The Save bar shows unsaved changes and the browser warns before leaving with a dirty catalog.
- **Location removal** is blocked while cameras are assigned; **sector removal** is blocked while locations (or cameras) are assigned. The UI shows the reason and the API returns 400.
- Accordion expand/collapse is UI-only and not persisted.
- Below 960px wide, the Config panel moves into a right-side drawer opened from the chat header so camera frames retain a useful display width.

## Out of scope

- Deep Agents / LangGraph
- Typed clarifying-question protocol
- Auth, conversation persistence across restarts, token-by-token text streaming
- Turn-by-turn routing / navigation
