"""Model-facing tool: fetch stills by configured camera id or name."""

from __future__ import annotations

import json
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from cctv.config.agent_yaml import load_agent_config
from cctv.config.effective import is_camera_effective
from cctv.config.models import (
    DEFAULT_MAX_IMAGES_PER_REQUEST,
    CameraConfig,
    PreprocessingConfig,
    model_by_id,
)
from cctv.fetch.preprocess import preprocess_image_file
from cctv.tools.get_image import execute_get_image

_FETCH_WORKERS = 4
_ACTIVE_MAX_IMAGES: ContextVar[int | None] = ContextVar("_ACTIVE_MAX_IMAGES", default=None)
_ACTIVE_PREPROCESSING: ContextVar[PreprocessingConfig | None] = ContextVar(
    "_ACTIVE_PREPROCESSING",
    default=None,
)


@contextmanager
def scoped_max_images(max_images: int) -> Generator[None]:
    token = _ACTIVE_MAX_IMAGES.set(max_images)
    try:
        yield
    finally:
        _ACTIVE_MAX_IMAGES.reset(token)


@contextmanager
def scoped_preprocessing(preprocessing: PreprocessingConfig | None) -> Generator[None]:
    token = _ACTIVE_PREPROCESSING.set(preprocessing)
    try:
        yield
    finally:
        _ACTIVE_PREPROCESSING.reset(token)

GET_CAMERA_IMAGE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_camera_image",
        "description": (
            "Fetch current frames from effectively enabled cameras listed in the Config panel / "
            "cameras.yaml. Pass one or more camera ids or display names in `cameras` (preferred). "
            "`camera` is accepted for a single name. Do not issue one tool call per camera. "
            "Include every camera that matches the question. Results are paged; if the result "
            "has next_offset, call again with the same cameras and that offset. "
            "Unknown names: tell the user to add name, optional GPS, and source URL "
            "in the Config panel. Do not pass raw URLs here."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Configured camera ids or names, e.g. [\"charles_bridge_101200\", \"101201\"]. "
                        "A single string is also accepted."
                    ),
                },
                "camera": {
                    "type": "string",
                    "description": "Single camera id or name if you are not using cameras[].",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Zero-based camera offset for the next page. Defaults to 0.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Requested page size. Defaults to and cannot exceed the selected "
                        "model's max_images_per_request."
                    ),
                },
            },
        },
    },
}


def resolve_camera(query: str) -> CameraConfig | None:
    needle = (query or "").strip().lower()
    if not needle:
        return None
    for camera in load_agent_config().cameras:
        if camera.id.lower() == needle or camera.name.lower() == needle:
            return camera
    return None


def _camera_queries(arguments: dict[str, Any]) -> list[str]:
    raw: list[Any] = []
    cameras = arguments.get("cameras")
    if isinstance(cameras, str):
        raw.append(cameras)
    elif isinstance(cameras, list):
        raw.extend(cameras)
    camera = arguments.get("camera")
    if camera not in (None, ""):
        raw.append(camera)

    queries: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = str(item).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(text)
    return queries


def _unknown_result(query: str) -> dict[str, Any]:
    return {
        "success": False,
        "query": query,
        "error": (
            f"Unknown camera {query!r}. Call list_cameras, or ask the user to add "
            "it in the Config panel (name, optional GPS, YouTube or image URL)."
        ),
    }


def _disabled_result(query: str, camera: CameraConfig) -> dict[str, Any]:
    return {
        "success": False,
        "query": query,
        "camera_id": camera.id,
        "camera_name": camera.name,
        "error": (
            f"Camera {query!r} is disabled. Enable its sector, location, and camera toggles "
            "in the Config panel before fetching."
        ),
    }


def _active_preprocessing() -> PreprocessingConfig:
    active = _ACTIVE_PREPROCESSING.get()
    if active is not None:
        return active
    return load_agent_config().preprocessing


def _fetch_one(
    query: str,
    preprocessing: PreprocessingConfig | None = None,
) -> tuple[dict[str, Any], str | None]:
    from pathlib import Path

    config = load_agent_config()
    active_preproc = preprocessing if preprocessing is not None else config.preprocessing
    camera = resolve_camera(query)
    if camera is None:
        return _unknown_result(query), None
    if not is_camera_effective(config, camera):
        return _disabled_result(query, camera), None
    result = execute_get_image(camera.source)
    meta = json.loads(result["tool_content"])
    meta["query"] = query
    meta["camera_id"] = camera.id
    meta["camera_name"] = camera.name
    path = result.get("image_path")
    if path and active_preproc.any_enabled:
        source_file = Path(path)
        if source_file.is_file():
            processed = preprocess_image_file(source_file, active_preproc)
            path = str(processed)
            meta["filepath"] = path
            meta["filename"] = processed.name
            meta["size_bytes"] = processed.stat().st_size
            meta["preprocessing"] = list(active_preproc.active_stages())
    return meta, path if path else None


def _fetch_many(
    queries: list[str],
    preprocessing: PreprocessingConfig | None = None,
) -> list[tuple[dict[str, Any], str | None]]:
    if len(queries) == 1:
        return [_fetch_one(queries[0], preprocessing)]
    ordered: list[tuple[dict[str, Any], str | None] | None] = [None] * len(queries)
    workers = min(_FETCH_WORKERS, len(queries))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_fetch_one, query, preprocessing): index
            for index, query in enumerate(queries)
        }
        for future in as_completed(futures):
            ordered[futures[future]] = future.result()
    return [item for item in ordered if item is not None]


def _nonnegative_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _model_page_limit() -> int:
    active = _ACTIVE_MAX_IMAGES.get()
    if active is not None:
        return active
    config = load_agent_config()
    option = model_by_id(config.models, config.model)
    if option is None:
        return DEFAULT_MAX_IMAGES_PER_REQUEST
    return option.max_images_per_request


def execute_get_camera_image(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    all_queries = _camera_queries(args)
    if not all_queries:
        return {
            "tool_content": json.dumps(
                {
                    "success": False,
                    "error": "Missing camera name. Pass cameras: [id or name, ...].",
                },
                ensure_ascii=False,
            ),
            "image_path": None,
            "image_paths": [],
            "image_labels": [],
        }

    max_limit = _model_page_limit()
    preprocessing = _active_preprocessing()
    offset = _nonnegative_int(args.get("offset"), 0)
    requested_limit = _nonnegative_int(args.get("limit"), max_limit)
    limit = min(max(1, requested_limit), max_limit)
    queries = all_queries[offset : offset + limit]

    rows = _fetch_many(queries, preprocessing)
    results: list[dict[str, Any]] = []
    image_paths: list[str] = []
    image_labels: list[dict[str, str]] = []
    for meta, path in rows:
        results.append(meta)
        if path:
            image_paths.append(path)
            label: dict[str, str] = {"path": path}
            if meta.get("camera_id"):
                label["camera_id"] = str(meta["camera_id"])
            if meta.get("camera_name"):
                label["camera_name"] = str(meta["camera_name"])
            image_labels.append(label)

    payload: dict[str, Any] = {
        "success": bool(image_paths) or (len(results) == 1 and results[0].get("success") is True),
        "count": len(results),
        "fetched": len(image_paths),
        "total": len(all_queries),
        "offset": offset,
        "limit": limit,
        "results": results,
    }
    next_offset = offset + len(queries)
    if next_offset < len(all_queries):
        payload["next_offset"] = next_offset
    if len(results) == 1:
        payload.update(results[0])

    return {
        "tool_content": json.dumps(payload, ensure_ascii=False),
        "image_path": image_paths[0] if image_paths else None,
        "image_paths": image_paths,
        "image_labels": image_labels,
    }
