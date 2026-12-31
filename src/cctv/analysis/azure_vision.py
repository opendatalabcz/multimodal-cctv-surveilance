from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

import cctv.tools  # noqa: F401  — register default tools
from cctv.analysis.presentation import (
    FetchedFrame,
    annotation_problems,
    frames_from_tool_result,
    normalize_followups,
    select_presented_images,
)
from cctv.config.models import DEFAULT_MAX_IMAGES_PER_REQUEST, PreprocessingConfig
from cctv.config.prompt import annotation_guidance
from cctv.observability.tracing import (
    capture_images_enabled,
    exported_image,
    start_generation,
    start_tool,
    tracing_enabled,
)
from cctv.api.turn_log import tool_names_from_messages
from cctv.observability.usage import normalize_usage
from cctv.tools.get_camera import _camera_queries, scoped_max_images, scoped_preprocessing
from cctv.tools.registry import default_tool_schemas, execute_tool
from cctv.tools.submit_answer import (
    SUBMIT_ANSWER,
    SUBMIT_ANSWER_TOOL,
    annotation_error,
    empty_answer_error,
    wait_for_tools_error,
)
from cctv.utils.azure import AzureOpenAIConfig, load_azure_openai_config
from cctv.utils.openrouter import OpenRouterConfig
from cctv.utils.paths import data_root
from cctv.utils.providers import ChatConfig

CCTV_FRAMES_TYPE = "cctv_frames"
ProgressCallback = Callable[[dict[str, Any]], None]

_TOOL_STATUS: dict[str, str] = {
    "web_search": "Searching the web…",
    "get_weather": "Looking up weather…",
    "list_cameras": "Listing cameras…",
}


def _emit_progress(
    on_progress: ProgressCallback | None,
    detail: str,
) -> None:
    if on_progress is None:
        return
    on_progress({"type": "status", "detail": detail})


def _progress_for_tool(name: str, arguments: dict[str, Any]) -> str:
    if name == "get_camera_image":
        queries = _camera_queries(arguments)
        offset = arguments.get("offset", 0)
        limit = arguments.get("limit", len(queries))
        offset = offset if isinstance(offset, int) and not isinstance(offset, bool) else 0
        limit = limit if isinstance(limit, int) and not isinstance(limit, bool) else len(queries)
        count = len(queries[max(0, offset) : max(0, offset) + max(1, limit)])
        if count == 1:
            return f"Fetching {queries[0]}…"
        if count > 1:
            return f"Fetching {count} cameras…"
        return "Fetching cameras…"
    return _TOOL_STATUS.get(name, f"Running {name or 'a tool'}…")


def encode_image_to_base64(image_path: str | Path) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def _raise_for_azure_status(response: requests.Response) -> None:
    if response.ok:
        return
    detail = (response.text or "").strip().replace("\n", " ")[:1500]
    if detail:
        raise requests.HTTPError(
            f"{response.status_code} {response.reason} for url: {response.url}: {detail}",
            response=response,
        )
    response.raise_for_status()


def _parse_json_payload(analysis_text: str) -> dict:
    json_start = analysis_text.find("{")
    json_end = analysis_text.rfind("}") + 1
    if json_start >= 0 and json_end > json_start:
        return json.loads(analysis_text[json_start:json_end])
    return {"raw_response": analysis_text}


def _relative_to_data_root(path: str | Path) -> str:
    path = Path(path).resolve()
    root = data_root().resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def analyze_images(
    image_paths: list[str | Path],
    prompt: str,
    config: ChatConfig | None = None,
    *,
    max_tokens: int = 1500,
    response_format: dict[str, Any] | None = None,
) -> dict:
    """Send one or more JPEG images plus a prompt to the selected vision model.

    ``max_tokens`` is sent as ``max_completion_tokens`` (or ``max_tokens`` on OpenRouter).
    """
    config = config or load_azure_openai_config()
    if not config.is_configured or not config.api_url:
        return {"success": False, "error": "Azure OpenAI configuration missing"}

    try:
        encoded_images = [encode_image_to_base64(path) for path in image_paths]
    except Exception as exc:
        return {"success": False, "error": f"Failed to encode images: {exc}"}

    content: list[dict] = [{"type": "text", "text": prompt}]
    for encoded in encoded_images:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{encoded}",
                    "detail": "high",
                },
            }
        )

    payload: dict = {
        "model": config.model,
        "messages": [{"role": "user", "content": content}],
        **_token_limit_field(config, max_tokens),
    }
    if response_format is not None:
        payload["response_format"] = response_format
    try:
        names = [Path(path).name for path in image_paths]
        print(f"Analyzing {len(image_paths)} image(s): {', '.join(names)}")
        try:
            result = _traced_post(
                config.api_url or "",
                payload,
                config,
                timeout=90,
                name="describe-camera",
                tags=["camera-metadata"],
                model_parameters=_model_parameters(
                    transport="chat_completions",
                    max_tokens=max_tokens,
                ),
                metadata={
                    "image_paths": [str(path) for path in image_paths],
                    "image_count": len(image_paths),
                },
                include_images=capture_images_enabled(),
            )
        except requests.exceptions.HTTPError as exc:
            if response_format is not None and exc.response is not None and exc.response.status_code == 400:
                fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
                result = _traced_post(
                    config.api_url or "",
                    fallback_payload,
                    config,
                    timeout=90,
                    name="describe-camera",
                    tags=["camera-metadata"],
                    model_parameters=_model_parameters(
                        transport="chat_completions",
                        max_tokens=max_tokens,
                    ),
                    metadata={
                        "image_paths": [str(path) for path in image_paths],
                        "image_count": len(image_paths),
                    },
                    include_images=capture_images_enabled(),
                )
            else:
                raise
        analysis_text = result["choices"][0]["message"]["content"]
        try:
            analysis = _parse_json_payload(analysis_text)
        except json.JSONDecodeError:
            analysis = {"raw_response": analysis_text}
        return {
            "success": True,
            "analysis": analysis,
            "raw_response": analysis_text,
            "usage": result.get("usage", {}),
            "timestamp": datetime.now().isoformat(),
            "image_paths": [_relative_to_data_root(path) for path in image_paths],
            "image_count": len(image_paths),
            "model": config.model,
        }
    except requests.exceptions.RequestException as exc:
        if "content_policy_violation" in str(exc):
            return {
                "success": False,
                "error": (
                    "Provider content safety blocked one of the camera frames "
                    "(content_policy_violation). Try re-asking or checking another camera."
                ),
            }
        return {"success": False, "error": f"Model API request failed: {exc}"}
    except Exception as exc:
        return {"success": False, "error": f"Unexpected error: {exc}"}


def _token_limit_field(config: ChatConfig, max_tokens: int) -> dict[str, int]:
    # Azure takes max_completion_tokens. OpenRouter's free endpoints take max_tokens only.
    if isinstance(config, OpenRouterConfig):
        return {"max_tokens": max_tokens}
    return {"max_completion_tokens": max_tokens}


def _with_text_content(message: dict[str, Any]) -> dict[str, Any]:
    """Send ``content: ""`` on tool-call turns and strip Responses-only metadata."""
    cleaned = {
        key: value
        for key, value in message.items()
        if key not in ("reasoning_items", "model")
    }
    if cleaned.get("role") == "assistant" and cleaned.get("content") is None:
        cleaned["content"] = ""
    return cleaned


def _chat_completion_payload(
    messages: list[dict[str, Any]],
    config: ChatConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1500,
    reasoning: str | None = None,
    verbosity: str | None = None,
    tool_choice: dict[str, Any] | None = None,
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [
            _with_text_content(message)
            for message in materialize_for_azure(messages, max_images=max_images)
        ],
        **_token_limit_field(config, max_tokens),
    }
    if isinstance(config, OpenRouterConfig) and config.model == "qwen/qwen3.8-flash":
        payload["provider"] = {"only": ["Alibaba"]}
    if reasoning and reasoning != "default":
        payload["reasoning_effort"] = reasoning
    if verbosity and verbosity != "medium":
        payload["verbosity"] = verbosity
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    return payload


def _auth_headers(config: ChatConfig) -> dict[str, str | None]:
    headers: dict[str, str | None] = {"Content-Type": "application/json"}
    if isinstance(config, OpenRouterConfig):
        headers["Authorization"] = f"Bearer {config.api_key}"
    else:
        headers["api-key"] = config.api_key
    return headers


_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_HTTP_RETRIES = 2


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    if response is not None and isinstance(getattr(response, "headers", None), dict):
        raw = response.headers.get("Retry-After")
        if isinstance(raw, str):
            try:
                return min(max(float(raw.strip()), 0.1), 5.0)
            except ValueError:
                pass
    return min(0.5 * (2**attempt), 5.0)


def _post_json(
    url: str,
    payload: dict[str, Any],
    config: ChatConfig,
    *,
    timeout: int = 90,
) -> dict[str, Any]:
    for attempt in range(_MAX_HTTP_RETRIES + 1):
        try:
            response = requests.post(url, headers=_auth_headers(config), json=payload, timeout=timeout)
            if (
                not response.ok
                and getattr(response, "status_code", None) in _TRANSIENT_HTTP_STATUSES
                and attempt < _MAX_HTTP_RETRIES
            ):
                time.sleep(_retry_delay(response, attempt))
                continue
            _raise_for_azure_status(response)
            return response.json()
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt >= _MAX_HTTP_RETRIES:
                raise
            time.sleep(_retry_delay(None, attempt))
    raise AssertionError("unreachable")


def _post_chat_completion(
    payload: dict[str, Any],
    config: ChatConfig,
    *,
    timeout: int = 90,
) -> dict[str, Any]:
    if not config.api_url:
        raise requests.RequestException("Azure OpenAI configuration missing")
    return _post_json(config.api_url, payload, config, timeout=timeout)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _model_parameters(
    *,
    transport: str,
    max_tokens: int,
    reasoning: str | None = None,
    verbosity: str | None = None,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {"transport": transport, "max_tokens": max_tokens}
    if reasoning:
        parameters["reasoning"] = reasoning
    if verbosity:
        parameters["verbosity"] = verbosity
    return parameters


def _latest_image_refs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for message in reversed(messages):
        frames = _frames_from_message(message)
        if frames:
            return [
                {
                    "path": frame.path,
                    "camera_id": frame.camera_id,
                    "camera_name": frame.camera_name,
                }
                for frame in frames
            ]
    return []


def _parsed_tool_content(exec_result: dict[str, Any]) -> Any:
    content = exec_result.get("tool_content")
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def _tool_succeeded(parsed: Any) -> bool:
    return not (isinstance(parsed, dict) and parsed.get("success") is False)


def _traced_post(
    url: str,
    payload: dict[str, Any],
    config: ChatConfig,
    *,
    timeout: int,
    name: str,
    metadata: dict[str, Any] | None = None,
    model_parameters: dict[str, Any] | None = None,
    include_images: bool = False,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    observed = dict(metadata or {})
    with start_generation(
        name=name,
        model=config.model,
        input=payload,
        model_parameters=model_parameters,
        metadata=observed,
        include_images=include_images,
        tags=tags,
    ) as generation:
        started = time.perf_counter()
        try:
            if config.api_url and url == config.api_url:
                result = _post_chat_completion(payload, config, timeout=timeout)
            else:
                result = _post_json(url, payload, config, timeout=timeout)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            generation.update(
                level="ERROR",
                status_message=str(exc),
                metadata={**observed, "http_status": status, "duration_ms": _elapsed_ms(started)},
            )
            raise
        except Exception as exc:
            generation.update(
                level="ERROR",
                status_message=str(exc),
                metadata={**observed, "duration_ms": _elapsed_ms(started)},
            )
            raise
        generation.update(
            output=result,
            usage_details=normalize_usage(result.get("usage")),
            metadata={**observed, "http_status": 200, "duration_ms": _elapsed_ms(started)},
        )
        return result


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") or {}
        converted.append(
            {
                "type": "function",
                "name": function.get("name") or "",
                "description": function.get("description") or "",
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
                "strict": False,
            }
        )
    return converted


def _responses_content(content: Any, *, role: str) -> list[dict[str, Any]] | str:
    text_type = "output_text" if role == "assistant" else "input_text"
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type == "text":
            parts.append({"type": text_type, "text": part.get("text") or ""})
        elif part_type == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            detail = image.get("detail") if isinstance(image, dict) else None
            if url:
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": url,
                        "detail": detail or "high",
                    }
                )
    return parts


def _responses_input(
    messages: list[dict[str, Any]],
    *,
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
    model: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Turn stored chat messages into Responses instructions plus input items."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for message in materialize_for_azure(messages, max_images=max_images):
        role = message.get("role")
        if role == "system":
            content = message.get("content")
            if isinstance(content, str) and content:
                instructions.append(content)
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id") or "",
                    "output": message.get("content") if isinstance(message.get("content"), str) else "",
                }
            )
            continue
        tool_calls = message.get("tool_calls") or []
        if role == "assistant" and (
            model is None or message.get("model") in (None, model)
        ):
            items.extend(_stored_reasoning_items(message))
        content = _responses_content(message.get("content"), role=role or "user")
        has_text = (isinstance(content, str) and content) or (
            isinstance(content, list) and len(content) > 0
        )
        if has_text:
            items.append({"type": "message", "role": role or "user", "content": content})
        for call in tool_calls:
            function = call.get("function") or {}
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.get("id") or "",
                    "name": function.get("name") or "",
                    "arguments": function.get("arguments") or "{}",
                }
            )
    return "\n\n".join(instructions), items


def _responses_payload(
    messages: list[dict[str, Any]],
    config: AzureOpenAIConfig,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1500,
    reasoning: str | None = None,
    verbosity: str | None = None,
    tool_choice: dict[str, Any] | None = None,
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> dict[str, Any]:
    instructions, items = _responses_input(
        messages,
        max_images=max_images,
        model=config.model,
    )
    effective_reasoning = "medium" if not reasoning or reasoning == "default" else reasoning
    payload: dict[str, Any] = {
        "model": config.model,
        "input": items,
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": effective_reasoning},
        "include": ["reasoning.encrypted_content"],
    }
    if verbosity and verbosity != "medium":
        payload["text"] = {"verbosity": verbosity}
    if instructions:
        payload["instructions"] = instructions
    if tools:
        payload["tools"] = _responses_tools(tools)
        if tool_choice:
            payload["tool_choice"] = tool_choice
    return payload


def _responses_output_text(result: dict[str, Any]) -> str:
    """Visible assistant text only. Reasoning items and summaries stay hidden."""
    chunks: list[str] = []
    for item in result.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "output_text":
                chunks.append(part.get("text") or "")
    return "\n".join(chunk for chunk in chunks if chunk)


def _reasoning_replay_item(item: dict[str, Any]) -> dict[str, Any]:
    """Opaque fields Azure needs to continue a thought. Readable reasoning is dropped."""
    record = {"type": "reasoning"}
    for field in ("id", "summary", "encrypted_content"):
        if field in item and item[field] is not None:
            record[field] = item[field]
    return record


def _stored_reasoning_items(message: dict[str, Any]) -> list[dict[str, Any]]:
    stored = message.get("reasoning_items") or []
    if not isinstance(stored, list):
        return []
    return [
        item
        for item in stored
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ]


def _assistant_message_from_responses(
    result: dict[str, Any],
    *,
    model: str | None = None,
) -> dict[str, Any]:
    tool_calls = []
    reasoning_items = []
    for item in result.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning":
            reasoning_items.append(_reasoning_replay_item(item))
            continue
        if item.get("type") != "function_call":
            continue
        tool_calls.append(
            {
                "id": item.get("call_id") or item.get("id") or "",
                "type": "function",
                "function": {
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments") or "{}",
                },
            }
        )
    message: dict[str, Any] = {"role": "assistant", "content": _responses_output_text(result)}
    if reasoning_items:
        message["reasoning_items"] = reasoning_items
        if model:
            message["model"] = model
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _vision_image_part(image_path: str | Path) -> dict[str, Any]:
    encoded = encode_image_to_base64(image_path)
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{encoded}",
            "detail": "high",
        },
    }


def _frame_label(frame: FetchedFrame) -> str:
    return frame.camera_id or Path(frame.path).stem


def _frames_payload(frames: list[FetchedFrame]) -> list[dict[str, Any]]:
    return [
        {
            "path": frame.path,
            "camera_id": frame.camera_id,
            "camera_name": frame.camera_name,
        }
        for frame in frames
    ]


def _fetched_images_message(
    frames: list[FetchedFrame],
    *,
    annotations: bool = False,
) -> dict[str, Any]:
    labels: list[str] = []
    for index, frame in enumerate(frames, start=1):
        camera_id = _frame_label(frame)
        if frame.camera_name:
            labels.append(f"{index}. id={camera_id} name={frame.camera_name}")
        else:
            labels.append(f"{index}. id={camera_id}")
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Here are the fetched frames for analysis, in this order. "
                "When you finish, list the frames to show in submit_answer images. "
                f"{annotation_guidance(annotations)}\n"
                + "\n".join(labels)
            ),
        },
        {"type": CCTV_FRAMES_TYPE, "frames": _frames_payload(frames)},
    ]
    return {"role": "user", "content": content}


def _frames_from_part(part: dict[str, Any]) -> list[FetchedFrame]:
    if part.get("type") != CCTV_FRAMES_TYPE:
        return []
    raw = part.get("frames")
    if not isinstance(raw, list):
        return []
    frames: list[FetchedFrame] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        camera_id = item.get("camera_id")
        camera_name = item.get("camera_name")
        frames.append(
            FetchedFrame(
                path=str(item["path"]),
                camera_id=str(camera_id) if camera_id else None,
                camera_name=str(camera_name) if camera_name else None,
            )
        )
    return frames


def _frames_from_message(message: dict[str, Any]) -> list[FetchedFrame]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    frames: list[FetchedFrame] = []
    for part in content:
        if isinstance(part, dict):
            frames.extend(_frames_from_part(part))
    return frames


def _add_usage(total: dict[str, Any], usage: Any) -> None:
    """Sum token counts, including nested detail maps, across model calls."""
    if not isinstance(usage, dict):
        return
    for key, value in usage.items():
        if isinstance(value, dict):
            _add_usage(total.setdefault(key, {}), value)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value


def _requested_cameras(args: dict[str, Any]) -> list[str]:
    """Camera ids or names a get_camera_image call asked for, before any check."""
    return _string_list(args.get("cameras")) + _string_list(args.get("camera"))


def _stored_frames(messages: list[dict[str, Any]]) -> list[FetchedFrame]:
    """Frame-refs still attached to the transcript, oldest first."""
    frames: list[FetchedFrame] = []
    for message in messages:
        frames.extend(_frames_from_message(message))
    return frames


def _has_visual_payload(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == CCTV_FRAMES_TYPE and _frames_from_part(part):
            return True
        if part.get("type") == "image_url":
            return True
    return False


def _previously_viewed_text(frames: list[FetchedFrame]) -> str:
    labels = [_frame_label(frame) for frame in frames if _frame_label(frame)]
    if not labels:
        return "Previously viewed camera frames (no longer attached)."
    return "Previously viewed: " + ", ".join(labels)


def _stub_user_message(frames: list[FetchedFrame]) -> dict[str, Any]:
    return {"role": "user", "content": _previously_viewed_text(frames)}


def _expand_visual_message(
    message: dict[str, Any],
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    text_parts = [
        part for part in content if isinstance(part, dict) and part.get("type") == "text"
    ]
    image_parts = [
        part for part in content if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    frames = _frames_from_message(message)
    if image_parts and not frames:
        return {**message, "content": [*text_parts, *image_parts[:max_images]]}
    expanded = list(text_parts)
    for frame in frames[:max_images]:
        try:
            expanded.append(_vision_image_part(frame.path))
        except OSError:
            continue
    return {**message, "content": expanded}


def materialize_for_azure(
    messages: list[dict[str, Any]],
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
) -> list[dict[str, Any]]:
    """Expand only the latest frame-ref (or legacy vision) message for Azure."""
    visual_indices = [index for index, message in enumerate(messages) if _has_visual_payload(message)]
    latest = visual_indices[-1] if visual_indices else None
    materialized: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not _has_visual_payload(message):
            materialized.append(message)
            continue
        if index == latest:
            materialized.append(_expand_visual_message(message, max_images=max_images))
        else:
            materialized.append(_stub_user_message(_frames_from_message(message)))
    return materialized


def _compact_frame_refs_for_storage(
    messages: list[dict[str, Any]],
    kept_frames: list[FetchedFrame],
    *,
    annotations: bool = False,
) -> list[dict[str, Any]]:
    visual_indices = [index for index, message in enumerate(messages) if _has_visual_payload(message)]
    latest = visual_indices[-1] if visual_indices else None
    compacted: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not _has_visual_payload(message):
            compacted.append(message)
            continue
        frames = _frames_from_message(message)
        if index == latest and kept_frames:
            compacted.append(_fetched_images_message(kept_frames, annotations=annotations))
        else:
            compacted.append(_stub_user_message(frames))
    return compacted


def _kept_frames(
    fetched_frames: list[FetchedFrame],
    display_paths: list[str],
) -> list[FetchedFrame]:
    by_path = {str(frame.path): frame for frame in fetched_frames}
    kept: list[FetchedFrame] = []
    seen: set[str] = set()
    for path in display_paths:
        key = str(path)
        frame = by_path.get(key)
        if frame is None or key in seen:
            continue
        seen.add(key)
        kept.append(frame)
    return kept


def _submit_tool_choice(transport: str) -> dict[str, Any]:
    if transport == "responses":
        return {"type": "function", "name": SUBMIT_ANSWER}
    return {"type": "function", "function": {"name": SUBMIT_ANSWER}}


def _tools_including_submit(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for tool in tools:
        function = tool.get("function") or {}
        if function.get("name") == SUBMIT_ANSWER:
            return tools
    return [*tools, SUBMIT_ANSWER_TOOL]


def _tool_call_name(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") or {}
    return str(function.get("name") or "")


def _tool_call_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function") or {}
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    items: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        items.append(text)
    return items


def _submission(arguments: dict[str, Any]) -> tuple[str, list[Any], list[str]] | None:
    answer = arguments.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    images = arguments.get("images")
    if not isinstance(images, list):
        images = []
    return answer.strip(), images, normalize_followups(_string_list(arguments.get("followups")))


def _tool_error_message(tool_call: dict[str, Any], content: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call.get("id") or "",
        "content": content,
    }


_NO_SUBMISSION = "The model did not submit an answer"
# Reasoning/thinking tokens count toward the output limit, and multi-camera
# submit_answer JSON plus annotations needs room.
DEFAULT_CHAT_MAX_TOKENS = 8000


def _finalize_submission(
    answer: str,
    result: dict[str, Any],
    *,
    messages: list[dict[str, Any]],
    fetched_frames: list[FetchedFrame],
    images: list[Any],
    followups: list[str],
    tool_rounds: int,
    config: AzureOpenAIConfig,
    annotations: bool = False,
) -> dict[str, Any]:
    # This turn's fetches come last so a fresh still wins over the one already on screen.
    presented = select_presented_images(
        [*_stored_frames(messages), *fetched_frames],
        images,
    )
    display_paths = [item.frame.path for item in presented]
    message = {"role": "assistant", "content": answer}
    stored = list(messages)
    if fetched_frames:
        stored = _compact_frame_refs_for_storage(
            stored,
            _kept_frames(fetched_frames, display_paths),
            annotations=annotations,
        )
    return {
        "success": True,
        "analysis": answer,
        "raw_response": answer,
        "usage": result.get("usage", {}),
        "timestamp": datetime.now().isoformat(),
        "image_paths": [_relative_to_data_root(path) for path in display_paths],
        "image_count": len(display_paths),
        "images": [
            {
                "path": _relative_to_data_root(item.frame.path),
                "camera_id": item.frame.camera_id,
                "annotations": [annotation.as_dict() for annotation in item.annotations],
            }
            for item in presented
        ],
        "model": config.model,
        "tool_rounds": tool_rounds,
        "tool_names": [*tool_names_from_messages(messages), SUBMIT_ANSWER],
        "messages": stored + [message],
        "followups": followups,
    }


def chat_with_tools(
    messages: list[dict[str, Any]],
    config: ChatConfig | None = None,
    *,
    system_prompt: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = DEFAULT_CHAT_MAX_TOKENS,
    max_tool_rounds: int = 3,
    request_timeout: int = 90,
    on_progress: ProgressCallback | None = None,
    reasoning: str | None = None,
    verbosity: str | None = None,
    transport: str = "chat_completions",
    max_images: int = DEFAULT_MAX_IMAGES_PER_REQUEST,
    annotations: bool = False,
    preprocessing: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Run a multi-turn Azure vision chat with function calling.

    Default tools are ``list_cameras``, ``get_camera_image``, and
    ``submit_answer``. ``messages`` uses the Azure chat format (roles such as
    user/assistant/tool). When a tool returns ``image_path`` / ``image_paths``,
    a frame-ref user message is stored (paths, not base64). Each Azure POST
    expands only the latest frame-ref to vision parts. A turn succeeds only
    when ``submit_answer`` returns a non-empty answer. Plain text is sent back
    once with that tool required, then dropped. ``images`` are the frames the
    model chose to show, with any valid annotations. On success, ``messages`` is
    the compact history plus a normal assistant message. ``on_progress`` receives
    status dicts (stage + detail) for the UI.
    """
    config = config or load_azure_openai_config()
    if not config.is_configured or not config.api_url:
        return {"success": False, "error": "Azure OpenAI configuration missing"}
    if transport == "responses" and not config.responses_url:
        return {"success": False, "error": "Azure OpenAI configuration missing"}

    active_tools = tools if tools is not None else default_tool_schemas()
    history = [message for message in messages if message.get("role") != "system"]
    conversation: list[dict[str, Any]] = []
    if system_prompt:
        conversation.append({"role": "system", "content": system_prompt})
    conversation.extend(history)
    fetched_frames: list[FetchedFrame] = []
    requested_cameras: list[str] = []
    usage_total: dict[str, Any] = {}
    model_calls = 0
    tool_rounds = 0
    force_submit = False
    rejected_prose: dict[str, Any] | None = None
    annotation_retried = False
    last_finish_reason: str | None = None

    def _no_submission_failure() -> dict[str, Any]:
        return {
            "success": False,
            "error": _NO_SUBMISSION,
            "usage": usage_total,
            "model_calls": model_calls,
            "tool_rounds": tool_rounds,
            "finish_reason": last_finish_reason,
            "fetched_camera_ids": _string_list([frame.camera_id for frame in fetched_frames]),
            "requested_camera_ids": _string_list(requested_cameras),
        }

    try:
        while tool_rounds <= max_tool_rounds:
            _emit_progress(on_progress, "Thinking…")
            if force_submit:
                round_tools = _tools_including_submit(active_tools)
                tool_choice = _submit_tool_choice(transport)
            else:
                round_tools = active_tools if tool_rounds < max_tool_rounds else None
                tool_choice = None
            parameters = _model_parameters(
                transport=transport,
                max_tokens=max_tokens,
                reasoning=reasoning,
                verbosity=verbosity,
            )
            metadata: dict[str, Any] = {"round": tool_rounds + 1, "transport": transport}
            image_refs = _latest_image_refs(conversation)
            if image_refs:
                metadata["images"] = image_refs
            if transport == "responses":
                payload = _responses_payload(
                    conversation,
                    config,
                    tools=round_tools,
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                    verbosity=verbosity,
                    tool_choice=tool_choice,
                    max_images=max_images,
                )
                result = _traced_post(
                    config.responses_url or "",
                    payload,
                    config,
                    timeout=request_timeout,
                    name="generate-reply",
                    metadata=metadata,
                    model_parameters=parameters,
                )
                last_finish_reason = (
                    (result.get("incomplete_details") or {}).get("reason")
                    or result.get("status")
                )
                message = _assistant_message_from_responses(result, model=config.model)
            else:
                payload = _chat_completion_payload(
                    conversation,
                    config,
                    tools=round_tools,
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                    verbosity=verbosity,
                    tool_choice=tool_choice,
                    max_images=max_images,
                )
                result = _traced_post(
                    config.api_url or "",
                    payload,
                    config,
                    timeout=request_timeout,
                    name="generate-reply",
                    metadata=metadata,
                    model_parameters=parameters,
                )
                last_finish_reason = result["choices"][0].get("finish_reason")
                message = result["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []
            _add_usage(usage_total, result.get("usage"))
            model_calls += 1

            if not tool_calls:
                if force_submit or tool_rounds >= max_tool_rounds:
                    return _no_submission_failure()
                conversation.append(message)
                rejected_prose = message
                force_submit = True
                tool_rounds += 1
                continue

            submit_calls = [
                tool_call for tool_call in tool_calls if _tool_call_name(tool_call) == SUBMIT_ANSWER
            ]
            if len(submit_calls) == len(tool_calls):
                submission = _submission(_tool_call_arguments(submit_calls[0]))
                if submission is None:
                    if force_submit:
                        return _no_submission_failure()
                    conversation.append(message)
                    conversation.extend(
                        _tool_error_message(tool_call, empty_answer_error())
                        for tool_call in submit_calls
                    )
                    tool_rounds += 1
                    continue
                answer, images, followups = submission
                problems = annotation_problems(images)
                # An invalid mark would vanish while the answer still says it was drawn.
                # Ask once, then show whatever is valid.
                if (
                    problems
                    and annotations
                    and not annotation_retried
                    and tool_rounds < max_tool_rounds
                ):
                    annotation_retried = True
                    conversation.append(message)
                    conversation.extend(
                        _tool_error_message(tool_call, annotation_error(problems))
                        for tool_call in submit_calls
                    )
                    tool_rounds += 1
                    continue
                if rejected_prose is not None:
                    conversation = [item for item in conversation if item is not rejected_prose]
                final = _finalize_submission(
                    answer,
                    result,
                    messages=conversation,
                    fetched_frames=fetched_frames,
                    images=images,
                    followups=followups,
                    tool_rounds=tool_rounds,
                    config=config,
                    annotations=annotations,
                )
                # The finalizer only sees the last response; report the whole turn.
                final["usage"] = usage_total
                final["model_calls"] = model_calls
                final["annotation_retried"] = annotation_retried
                final["annotations_dropped"] = len(problems)
                final["fetched_camera_ids"] = _string_list(
                    [frame.camera_id for frame in fetched_frames]
                )
                final["requested_camera_ids"] = _string_list(requested_cameras)
                return final
            if force_submit:
                return _no_submission_failure()

            conversation.append(message)
            round_frames: list[FetchedFrame] = []
            for tool_call in tool_calls:
                name = _tool_call_name(tool_call)
                args = _tool_call_arguments(tool_call)
                if name == "get_camera_image":
                    requested_cameras.extend(_requested_cameras(args))
                if name == SUBMIT_ANSWER:
                    conversation.append(_tool_error_message(tool_call, wait_for_tools_error()))
                    continue
                detail = _progress_for_tool(name, args)
                _emit_progress(on_progress, detail)
                with start_tool(name=name or "tool", arguments=args) as tool_span:
                    tool_started = time.perf_counter()
                    try:
                        with scoped_max_images(max_images), scoped_preprocessing(preprocessing):
                            exec_result = execute_tool(name, args)
                    except Exception as exc:
                        tool_span.update(
                            level="ERROR",
                            status_message=str(exc),
                            metadata={
                                "duration_ms": _elapsed_ms(tool_started),
                                "success": False,
                            },
                        )
                        raise
                    parsed = _parsed_tool_content(exec_result)
                    succeeded = _tool_succeeded(parsed)
                    frames = frames_from_tool_result(exec_result, args)
                    images = (
                        [
                            exported_image(
                                frame.path,
                                camera_id=frame.camera_id,
                                camera_name=frame.camera_name,
                            )
                            for frame in frames
                        ]
                        if tracing_enabled()
                        else []
                    )
                    tool_metadata = {
                        "duration_ms": _elapsed_ms(tool_started),
                        "success": succeeded,
                        "image_count": len(frames),
                    }
                    if succeeded:
                        tool_span.update(
                            output={"content": parsed, "images": images},
                            metadata=tool_metadata,
                        )
                    else:
                        error = parsed.get("error") if isinstance(parsed, dict) else None
                        tool_span.update(
                            output={"content": parsed, "images": images},
                            metadata=tool_metadata,
                            level="ERROR",
                            status_message=str(error or "Tool failed"),
                        )
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": exec_result["tool_content"],
                    }
                )

                fetched_frames.extend(frames)
                round_frames.extend(frames)

            # Azure rejects the request unless every tool_call_id is answered by an
            # uninterrupted run of tool messages, so images follow the whole batch.
            if round_frames:
                conversation.append(
                    _fetched_images_message(round_frames, annotations=annotations)
                )
                count = len(round_frames)
                analyzing = (
                    "Analyzing the camera frame…"
                    if count == 1
                    else f"Analyzing {count} camera frames…"
                )
                _emit_progress(on_progress, analyzing)

            tool_rounds += 1

        return {"success": False, "error": f"Exceeded max tool rounds ({max_tool_rounds})"}
    except requests.exceptions.RequestException as exc:
        if "content_policy_violation" in str(exc):
            return {
                "success": False,
                "error": (
                    "Provider content safety blocked one of the camera frames "
                    "(content_policy_violation). Try re-asking or checking another camera."
                ),
            }
        return {"success": False, "error": f"Model API request failed: {exc}"}
    except Exception as exc:
        return {"success": False, "error": f"Unexpected error: {exc}"}
