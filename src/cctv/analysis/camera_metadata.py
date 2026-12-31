from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

from cctv.analysis.azure_vision import analyze_images
from cctv.config.agent_yaml import load_agent_config, save_agent_config
from cctv.config.models import CameraAnalysis, CameraConfig, SceneTag
from cctv.tools.get_image import execute_get_image
from cctv.utils.providers import ChatConfig, resolve_model_config
from cctv.utils.paths import data_root, images_dir

SCENE_TAG_VALUES = tuple(SceneTag.__args__)
_config_write_lock = Lock()

UNAVAILABLE_DESCRIPTION = "Camera was unavailable at the time of analysis; scene could not be inspected."

ANALYSIS_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "camera_metadata",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "available": {
                    "type": "boolean",
                    "description": (
                        "True if a real camera scene is visible; false if the image is an "
                        "offline/unavailable/sleep-mode placeholder, blank error screen, or "
                        "connectivity notice."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "One short sentence (<=160 chars) describing only the permanent field of view and static structures.",
                },
                "scene_tags": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(SCENE_TAG_VALUES)},
                },
            },
            "required": ["available", "description", "scene_tags"],
            "additionalProperties": False,
        },
    },
}

ANALYSIS_PROMPT = f"""First decide whether a real camera scene is visible ("available": true) or whether the image shows an offline/unavailable/sleep-mode placeholder, blank error screen, or connectivity notice ("available": false).
Return JSON only:
{{"available":true,"description":"one short sentence, at most 160 characters","scene_tags":["tag"]}}
If "available" is false, set "scene_tags" to [] and "description" to "{UNAVAILABLE_DESCRIPTION}".
If "available" is true:
- Choose zero to six scene_tags only from: {", ".join(SCENE_TAG_VALUES)}.
- Describe only the permanent field of view and static layout (for example, distinguish a road carrying vehicles from a pedestrian bridge, panorama, airport apron, or public square).
- Do not mention time of day (day/night/dusk), lighting, weather, season, or momentary traffic/animals."""


def source_fingerprint(source: str) -> str:
    return hashlib.sha256(source.strip().encode("utf-8")).hexdigest()[:16]


def analyze_camera_metadata(
    camera_id: str,
    *,
    azure_config: ChatConfig | None = None,
) -> CameraConfig:
    config = load_agent_config()
    camera = next((item for item in config.cameras if item.id.lower() == camera_id.lower()), None)
    if camera is None:
        raise ValueError(f"Unknown camera: {camera_id}")

    expected_source = camera.source
    try:
        fetched = execute_get_image(expected_source)
    except Exception as exc:
        raise RuntimeError(f"Could not fetch camera frame: {exc}") from exc
    image_path = fetched.get("image_path")
    if not image_path:
        metadata = _tool_error(fetched)
        raise RuntimeError(f"Could not fetch camera frame: {metadata}")

    if azure_config is None:
        try:
            azure_config = resolve_model_config(config)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

    result = analyze_images(
        [image_path],
        ANALYSIS_PROMPT,
        config=azure_config,
        max_tokens=4000,
        response_format=ANALYSIS_RESPONSE_FORMAT,
    )
    if not result.get("success"):
        raise RuntimeError(str(result.get("error") or "Vision analysis failed"))

    # Reload immediately before writing so unrelated edits made while the model
    # was running are retained. Refuse to attach stale metadata to a changed URL.
    with _config_write_lock:
        latest = load_agent_config()
        index = next(
            (i for i, item in enumerate(latest.cameras) if item.id.lower() == camera_id.lower()),
            None,
        )
        if index is None:
            raise ValueError(f"Camera was removed during analysis: {camera_id}")
        current = latest.cameras[index]
        if current.source != expected_source:
            raise RuntimeError("Camera source changed during analysis; retry with the new source")
        raw_analysis = result.get("analysis")
        if _is_unavailable_payload(raw_analysis):
            if _has_valid_existing_analysis(current.analysis, expected_source):
                return current
            raw_analysis = {
                "available": False,
                "description": UNAVAILABLE_DESCRIPTION,
                "scene_tags": [],
            }
        analysis = _validated_analysis(
            raw_analysis,
            expected_source,
            preview_path=_persist_preview(current.id, image_path),
        )
        updated = current.model_copy(update={"analysis": analysis})
        latest.cameras[index] = updated
        save_agent_config(latest)
    return updated


def _is_saved_unavailable_description(description: str) -> bool:
    text = description.lower()
    return (
        "unavailable at the time of analysis" in text
        or "camera-unavailable notice" in text
        or "no camera view is available" in text
    )


def _is_unavailable_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if "available" in payload and isinstance(payload["available"], bool):
        return not payload["available"]
    if payload.get("unavailable") is True:
        return True
    return False


def _has_valid_existing_analysis(existing: CameraAnalysis | None, source: str) -> bool:
    if existing is None:
        return False
    if existing.source_fingerprint != source_fingerprint(source):
        return False
    return bool(existing.description.strip()) and not _is_saved_unavailable_description(
        existing.description
    )


def _preview_filename(camera_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in camera_id.strip())
    return f"{safe or 'camera'}.jpg"


def _persist_preview(camera_id: str, image_path: str) -> str:
    source = Path(image_path)
    if not source.is_file():
        raise RuntimeError("Fetched camera frame is missing on disk")
    dest_dir = images_dir() / "previews"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / _preview_filename(camera_id)
    shutil.copy2(source, dest)
    return dest.resolve().relative_to(data_root().resolve()).as_posix()


def _validated_analysis(payload: Any, source: str, preview_path: str | None = None) -> CameraAnalysis:
    if not isinstance(payload, dict):
        raise RuntimeError("Vision model did not return camera metadata JSON")
    description = str(payload.get("description") or "").strip()
    if not description:
        raise RuntimeError("Vision model returned an empty camera description")
    description = description[:240]
    raw_tags = payload.get("scene_tags")
    if not isinstance(raw_tags, list):
        raw_tags = []
    tags = list(dict.fromkeys(str(tag).strip().lower() for tag in raw_tags if str(tag).strip()))
    invalid = [tag for tag in tags if tag not in SCENE_TAG_VALUES]
    if invalid:
        raise RuntimeError(f"Vision model returned unsupported scene tags: {', '.join(invalid)}")
    return CameraAnalysis(
        description=description,
        scene_tags=tags[:6],
        source_fingerprint=source_fingerprint(source),
        analyzed_at=datetime.now().astimezone(),
        preview_path=preview_path,
    )


def _tool_error(result: dict[str, Any]) -> str:
    try:
        payload = json.loads(result.get("tool_content") or "{}")
        if isinstance(payload, dict) and payload.get("error"):
            return str(payload["error"])
    except (TypeError, json.JSONDecodeError):
        pass
    return "unknown fetch error"
