import pytest

from cctv.config.agent_yaml import config_with_server_catalog, load_agent_config, save_agent_config
from cctv.config.effective import UNASSIGNED_SECTOR_ID
from cctv.config.models import (
    AgentConfig,
    CameraAnalysis,
    CameraConfig,
    ModelOption,
    SectorConfig,
    ToolsConfig,
    default_model_catalog,
)


def _cam(camera_id: str, name: str, source: str = "101048") -> CameraConfig:
    return CameraConfig(id=camera_id, name=name, source=source)


def test_load_default_agent_config(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "agent.yaml"
    config_path.write_text(
        """\
cameras:
  - id: test_cam
    name: Test Camera
    lat: 50.0
    lon: 14.0
    source: "101048"
tools:
  internet: true
  weather: false
  maps: false
""",
        encoding="utf-8",
    )

    config = load_agent_config(config_path)
    assert len(config.cameras) == 1
    assert config.cameras[0].id == "test_cam"
    assert config.cameras[0].name == "Test Camera"
    assert config.tools.internet is True
    assert config.tools.weather is False


def test_legacy_map_flags_are_ignored(tmp_path) -> None:
    config_path = tmp_path / "agent.yaml"
    config_path.write_text(
        """\
tools:
  internet: true
  google_maps: true
  maps: true
""",
        encoding="utf-8",
    )

    config = load_agent_config(config_path)
    assert config.tools.internet is True
    assert config.tools.weather is False
    assert not hasattr(config.tools, "maps")


def test_internet_on_does_not_enable_weather(tmp_path) -> None:
    config_path = tmp_path / "agent.yaml"
    config_path.write_text("tools:\n  internet: true\n", encoding="utf-8")
    config = load_agent_config(config_path)
    assert config.tools.internet is True
    assert config.tools.weather is False


def test_save_agent_config_round_trip(tmp_path) -> None:
    config_path = tmp_path / "configs" / "agent.yaml"
    original = AgentConfig(
        cameras=[
            CameraConfig(
                id="hybernska",
                name="Hybernská",
                lat=None,
                lon=None,
                source="https://example.test/cameras/101048/image",
            )
        ],
        tools=ToolsConfig(internet=True, weather=False),
    )

    save_agent_config(original, config_path)
    loaded = load_agent_config(config_path)

    assert loaded.cameras[0].id == "hybernska"
    assert loaded.cameras[0].sector_id == UNASSIGNED_SECTOR_ID
    assert any(sector.id == UNASSIGNED_SECTOR_ID for sector in loaded.sectors)
    assert loaded.tools.internet is True
    assert loaded.tools.weather is False


def test_load_missing_config_returns_defaults(tmp_path) -> None:
    config = load_agent_config(tmp_path / "missing.yaml")
    assert config.cameras == []
    assert config.tools.internet is False
    assert config.tools.weather is False


def test_save_writes_cameras_and_agent_files(tmp_path, monkeypatch) -> None:
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge")],
            tools=ToolsConfig(internet=False, weather=False),
        ),
        base_path,
    )

    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge"), _cam("airport", "Airport", "https://youtu.be/x")],
            tools=ToolsConfig(internet=True, weather=False),
        )
    )

    camera_text = (tmp_path / "cameras.yaml").read_text(encoding="utf-8")
    agent_text = base_path.read_text(encoding="utf-8")
    assert "airport" in camera_text
    assert "cameras:" not in agent_text
    assert "internet: true" in agent_text
    assert not (tmp_path / "agent.local.yaml").is_file()
    assert not (tmp_path / "cameras.local.yaml").is_file()

    loaded = load_agent_config()
    assert [camera.id for camera in loaded.cameras] == ["bridge", "airport"]
    assert loaded.tools.internet is True


def test_save_replaces_removed_camera(tmp_path, monkeypatch) -> None:
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge"), _cam("street", "Street")],
            tools=ToolsConfig(),
        ),
        base_path,
    )

    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Charles Bridge")],
            tools=ToolsConfig(),
        )
    )

    loaded = load_agent_config()
    assert [camera.id for camera in loaded.cameras] == ["bridge"]
    assert loaded.cameras[0].name == "Charles Bridge"


def test_generated_camera_metadata_is_stored_in_camera_catalog(tmp_path, monkeypatch) -> None:
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    base = AgentConfig(cameras=[_cam("bridge", "Bridge")])
    save_agent_config(base, base_path)
    current = load_agent_config()
    current.cameras[0].analysis = CameraAnalysis(
        description="A pedestrian bridge.",
        scene_tags=["bridge", "pedestrian"],
        source_fingerprint="abc",
        analyzed_at="2026-09-16T12:00:00Z",
    )
    save_agent_config(current)

    camera_text = (tmp_path / "cameras.yaml").read_text(encoding="utf-8")
    assert "A pedestrian bridge." in camera_text
    assert load_agent_config().cameras[0].analysis.description == "A pedestrian bridge."


def test_save_writes_selected_model_to_agent_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-5.6-luna")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    base = AgentConfig(cameras=[_cam("bridge", "Bridge")])
    save_agent_config(base, base_path)

    save_agent_config(base.model_copy(update={"model": "gpt-4o"}))

    text = base_path.read_text(encoding="utf-8")
    assert "model: gpt-4o" in text
    assert "cameras:" not in text
    loaded = load_agent_config()
    assert loaded.model == "gpt-4o"
    assert [item.id for item in loaded.models] == [item.id for item in default_model_catalog()]


def test_env_deployment_is_appended_when_missing_from_catalog(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "custom-deploy")
    config_path = tmp_path / "agent.yaml"
    save_agent_config(AgentConfig(cameras=[_cam("bridge", "Bridge")]), config_path)

    loaded = load_agent_config(config_path)

    assert [item.id for item in loaded.models] == [
        *[item.id for item in default_model_catalog()],
        "custom-deploy",
    ]
    assert loaded.models[-1] == ModelOption(id="custom-deploy", label="custom-deploy", provider="azure")


def test_save_stores_non_default_settings_per_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-6.1-terra")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    save_agent_config(AgentConfig(cameras=[_cam("bridge", "Bridge")]), base_path)

    save_agent_config(AgentConfig(cameras=[_cam("bridge", "Bridge")], reasoning="high"))
    text = base_path.read_text(encoding="utf-8")
    assert "gpt-6.1-terra: high" in text
    assert "\nverbosity:" not in text
    loaded = load_agent_config()
    assert loaded.reasoning["gpt-6.1-terra"] == "high"
    assert loaded.reasoning["gpt-6-astra"] == "medium"
    assert loaded.verbosity["gpt-6.1-terra"] == "medium"

    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge")],
            model="gpt-6-astra",
            reasoning={"gpt-5.6-luna": "high", "gpt-6-astra": "max"},
            verbosity={"gpt-5.6-luna": "low", "gpt-6-astra": "high"},
        )
    )
    text = base_path.read_text(encoding="utf-8")
    assert "model: gpt-6-astra" in text
    assert "gpt-5.6-luna: high" in text
    assert "gpt-6-astra: max" in text
    assert "gpt-5.6-luna: low" in text
    assert "gpt-6-astra: high" in text
    merged = load_agent_config()
    assert merged.model == "gpt-6-astra"
    assert merged.reasoning["gpt-5.6-luna"] == "high"
    assert merged.reasoning["gpt-6-astra"] == "max"
    assert merged.reasoning["gpt-4o"] == "default"
    assert merged.verbosity["gpt-5.6-luna"] == "low"
    assert merged.verbosity["gpt-6-astra"] == "high"
    assert merged.verbosity["gpt-4o"] == "medium"

    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge")],
            model="gpt-5.6-luna",
            reasoning=merged.reasoning,
            verbosity=merged.verbosity,
        )
    )
    kept = load_agent_config()
    assert kept.model == "gpt-5.6-luna"
    assert kept.reasoning["gpt-6-astra"] == "max"
    assert kept.verbosity["gpt-5.6-luna"] == "low"


def test_disabled_model_stays_in_the_catalog_and_is_not_selected(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-6.1-terra")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    models = default_model_catalog()
    models[0] = models[0].model_copy(update={"enabled": False})
    save_agent_config(
        AgentConfig(
            cameras=[_cam("bridge", "Bridge")],
            models=models,
            model="gpt-6.1-terra",
        )
    )

    text = base_path.read_text(encoding="utf-8")
    assert "enabled: false" in text
    assert "enabled: true" not in text
    loaded = load_agent_config()
    assert loaded.models[0].id == "gpt-6.1-terra"
    assert loaded.models[0].enabled is False
    assert loaded.model == "gpt-5.6-luna"

    with pytest.raises(ValueError, match="disabled"):
        config_with_server_catalog(AgentConfig(model="gpt-6.1-terra"))


def test_luna_catalog_uses_responses_with_explicit_reasoning_default() -> None:
    luna = next(item for item in default_model_catalog() if item.id == "gpt-5.6-luna")

    assert luna.transport == "responses"
    assert luna.reasoning.default == "medium"
    assert luna.reasoning.choices == ["none", "low", "medium", "high", "xhigh", "max"]
    assert "default" not in luna.reasoning.choices


def test_legacy_luna_default_reasoning_clamps_to_medium(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-5.6-luna")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    base_path.write_text(
        "model: gpt-5.6-luna\nreasoning:\n  gpt-5.6-luna: default\n",
        encoding="utf-8",
    )

    merged = load_agent_config()

    assert merged.reasoning["gpt-5.6-luna"] == "medium"


def test_legacy_reasoning_string_loads_for_the_selected_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-5.6-luna")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    base_path.write_text("model: gpt-6-astra\nreasoning: low\n", encoding="utf-8")

    merged = load_agent_config()
    assert merged.model == "gpt-6-astra"
    assert merged.reasoning["gpt-6-astra"] == "low"
    assert merged.reasoning["gpt-5.6-luna"] == "medium"


def test_split_files_load_cameras_and_agent_settings(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_MODEL", "gpt-5.6-luna")
    base_path = tmp_path / "agent.yaml"
    monkeypatch.setattr("cctv.config.agent_yaml.agent_config_path", lambda: base_path)
    (tmp_path / "cameras.yaml").write_text(
        "cameras:\n- id: bridge\n  name: Bridge\n  source: '101200'\n",
        encoding="utf-8",
    )
    base_path.write_text(
        "tools:\n  internet: true\n  weather: false\nmodel: gpt-4o\n",
        encoding="utf-8",
    )

    loaded = load_agent_config()

    assert loaded.cameras[0].id == "bridge"
    assert loaded.tools.internet is True
    assert loaded.model == "gpt-4o"
