import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from cctv.api.app import create_app
from cctv.config.agent_yaml import load_agent_config, save_agent_config
from cctv.config.models import AgentConfig, CameraConfig, PreprocessingConfig
from cctv.fetch.preprocess import (
    bilateral_denoise_luminance,
    clahe_luminance,
    preprocess_image_file,
    preprocess_pil_image,
)
from cctv.tools.get_camera import scoped_preprocessing
from cctv.tools.registry import execute_tool


def _sample_low_contrast_image(width: int = 96, height: int = 64) -> Image.Image:
    """Dark low-contrast RGB frame with a bright step edge and mild interior noise."""
    rng = np.random.default_rng(42)
    base = np.full((height, width), 32, dtype=np.int16)
    base[:, width // 2 :] = 72
    noise = rng.integers(-4, 5, size=(height, width), dtype=np.int16)
    lum = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([lum, np.clip(lum + 10, 0, 255), np.clip(lum - 5, 0, 255)], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_preprocessing_config_stage_order_is_canonical() -> None:
    cfg = PreprocessingConfig(sharpen=True, clahe=True, denoise=True)
    assert cfg.any_enabled is True
    assert cfg.active_stages() == ("denoise", "clahe", "sharpen")
    assert PreprocessingConfig().any_enabled is False
    assert PreprocessingConfig().active_stages() == ()


def test_bilateral_denoise_reduces_flat_noise_while_preserving_step_edge() -> None:
    rng = np.random.default_rng(7)
    img = np.full((48, 64), 50, dtype=np.int16)
    img[:, 32:] = 200
    noisy = np.clip(img + rng.integers(-8, 9, size=img.shape), 0, 255).astype(np.uint8)

    denoised = bilateral_denoise_luminance(noisy)

    # Variance inside each flat half drops, while the sharp jump across column 31->32 remains.
    assert float(np.std(denoised[:, :28])) < float(np.std(noisy[:, :28]))
    assert float(np.std(denoised[:, 36:])) < float(np.std(noisy[:, 36:]))
    edge_jump = float(np.mean(denoised[:, 33]) - np.mean(denoised[:, 30]))
    assert edge_jump > 120.0


def test_clahe_expands_dynamic_range_without_lifting_uniform_black() -> None:
    # Uniform pure-black night sky stays black.
    black = np.zeros((64, 64), dtype=np.uint8)
    assert int(clahe_luminance(black).max()) == 0

    # Low-contrast gradient expands in dynamic range.
    gradient = np.tile(np.linspace(30, 80, 96, dtype=np.uint8), (64, 1))
    equalized = clahe_luminance(gradient)
    raw_span = int(gradient.max()) - int(gradient.min())
    eq_span = int(equalized.max()) - int(equalized.min())
    assert eq_span > raw_span


def test_preprocess_image_file_noop_vs_sibling_output(tmp_path: Path) -> None:
    raw_path = tmp_path / "camera_101200.jpg"
    _sample_low_contrast_image().save(raw_path, format="JPEG", quality=90)

    untouched = preprocess_image_file(raw_path, PreprocessingConfig())
    assert untouched == raw_path

    cfg = PreprocessingConfig(denoise=True, clahe=True, sharpen=False)
    processed = preprocess_image_file(raw_path, cfg)
    assert processed == tmp_path / "camera_101200_denoise_clahe.jpg"
    assert processed.is_file()
    assert raw_path.is_file()
    with Image.open(processed) as out:
        assert out.size == (96, 64)

    full = preprocess_pil_image(
        _sample_low_contrast_image(),
        PreprocessingConfig(denoise=True, clahe=True, sharpen=True),
    )
    assert full.size == (96, 64)


def test_scoped_preprocessing_applies_across_multicamera_threadpool(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: config_path)
    save_agent_config(
        AgentConfig(
            cameras=[
                CameraConfig(id="cam_a", name="Cam A", source="101200"),
                CameraConfig(id="cam_b", name="Cam B", source="101201"),
            ],
            preprocessing=PreprocessingConfig(denoise=False, clahe=False, sharpen=False),
        ),
        config_path,
    )

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    def fake_execute_get_image(source: str):
        cam_num = "101200" if "101200" in source else "101201"
        jpg = frames_dir / f"raw_{cam_num}.jpg"
        _sample_low_contrast_image().save(jpg, format="JPEG", quality=90)
        return {
            "tool_content": json.dumps(
                {
                    "success": True,
                    "source": source,
                    "source_type": "prague_camera",
                    "filepath": str(jpg),
                    "filename": jpg.name,
                }
            ),
            "image_path": str(jpg),
            "fetch_result": {"success": True},
        }

    override = PreprocessingConfig(denoise=True, clahe=True, sharpen=False)
    with (
        patch("cctv.tools.get_camera.execute_get_image", side_effect=fake_execute_get_image),
        scoped_preprocessing(override),
    ):
        result = execute_tool("get_camera_image", {"cameras": ["cam_a", "cam_b"]})

    assert len(result["image_paths"]) == 2
    assert all(path.endswith("_denoise_clahe.jpg") for path in result["image_paths"])
    assert all(Path(path).is_file() for path in result["image_paths"])
    payload = json.loads(result["tool_content"])
    assert [row["preprocessing"] for row in payload["results"]] == [
        ["denoise", "clahe"],
        ["denoise", "clahe"],
    ]
    # Disk config stays untouched.
    assert load_agent_config(config_path).preprocessing == PreprocessingConfig()


def test_api_config_round_trips_preprocessing_flags(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: config_path)
    save_agent_config(AgentConfig(), config_path)

    client = TestClient(create_app())
    initial = client.get("/api/config")
    assert initial.status_code == 200
    body = initial.json()
    assert body["preprocessing"] == {"denoise": False, "clahe": False, "sharpen": False}

    body["preprocessing"] = {"denoise": True, "clahe": True, "sharpen": False}
    updated = client.put("/api/config", json=body)
    assert updated.status_code == 200
    assert updated.json()["preprocessing"] == {
        "denoise": True,
        "clahe": True,
        "sharpen": False,
    }
    assert load_agent_config().preprocessing == PreprocessingConfig(
        denoise=True, clahe=True, sharpen=False
    )
