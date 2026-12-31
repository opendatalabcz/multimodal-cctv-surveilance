from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

import cctv.tools  # noqa: F401  — register default tools
from cctv.analysis.azure_vision import _chat_completion_payload, _post_json, chat_with_tools
from cctv.config.models import AgentConfig, ModelOption
from cctv.utils.openrouter import OPENROUTER_CHAT_URL, OpenRouterConfig
from cctv.utils.providers import resolve_model_config

GEMMA = "google/gemma-4-31b-it:free"


def _openrouter_agent() -> AgentConfig:
    return AgentConfig(
        models=[ModelOption(id=GEMMA, label="Gemma", provider="openrouter")],
        model=GEMMA,
    )


def test_openrouter_model_resolves_with_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    resolved = resolve_model_config(_openrouter_agent())

    assert isinstance(resolved, OpenRouterConfig)
    assert resolved.api_key == "or-key"
    assert resolved.model == GEMMA
    assert resolved.api_url == OPENROUTER_CHAT_URL
    assert resolved.responses_url is None
    assert resolved.is_configured


def test_openrouter_without_key_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    config = OpenRouterConfig(api_key=None, model=GEMMA)

    assert not config.is_configured


def test_openrouter_payload_uses_max_tokens_not_max_completion_tokens() -> None:
    config = OpenRouterConfig(api_key="or-key", model=GEMMA)

    payload = _chat_completion_payload(
        [{"role": "user", "content": "hello"}],
        config,
        max_tokens=123,
    )

    assert payload["model"] == GEMMA
    assert payload["max_tokens"] == 123
    assert "max_completion_tokens" not in payload
    assert "provider" not in payload


def test_qwen_openrouter_payload_is_restricted_to_alibaba() -> None:
    config = OpenRouterConfig(api_key="or-key", model="qwen/qwen3.8-flash")

    payload = _chat_completion_payload([{"role": "user", "content": "hello"}], config)

    assert payload["provider"] == {"only": ["Alibaba"]}


def test_openrouter_payload_sends_empty_content_on_tool_call_turns() -> None:
    # Qwen via Alibaba returns content: null on tool-call turns and rejects replaying it.
    config = OpenRouterConfig(api_key="or-key", model="qwen/qwen3.8-flash")
    history = [
        {"role": "user", "content": "Walk on the bridge?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_list",
                    "type": "function",
                    "function": {"name": "list_cameras", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_list", "content": "[]"},
    ]

    payload = _chat_completion_payload(history, config)

    assistant = payload["messages"][1]
    assert assistant["content"] == ""
    assert assistant["tool_calls"][0]["id"] == "call_list"
    assert all(message.get("content") is not None for message in payload["messages"])
    # The stored transcript itself is not mutated.
    assert history[1]["content"] is None


def test_openrouter_chat_with_tools_replays_null_content_as_empty_string() -> None:
    config = OpenRouterConfig(api_key="or-key", model="qwen/qwen3.8-flash")
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_list",
                                "type": "function",
                                "function": {"name": "list_cameras", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ],
            "usage": {},
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_submit",
                                "type": "function",
                                "function": {
                                    "name": "submit_answer",
                                    "arguments": json.dumps(
                                        {"answer": "Quiet.", "images": [], "followups": []}
                                    ),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {},
        },
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock(ok=True)
        response.json.return_value = responses[len(posted) - 1]
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "Walk on the bridge?"}],
            config=config,
        )

    assert result["success"] is True
    assert result["analysis"] == "Quiet."
    assert len(posted) == 2
    replayed = [message for message in posted[1]["messages"] if message["role"] == "assistant"]
    assert replayed[0]["content"] == ""


def test_filter_config_hides_unconfigured_providers_and_switches_default() -> None:
    from cctv.utils.providers import filter_config_for_available_providers

    cfg = AgentConfig(
        model="gpt-6.1-terra",
        models=[
            ModelOption(id="gpt-6.1-terra", label="Terra", provider="azure", enabled=True),
            ModelOption(id="google/gemma-4-31b-it", label="Gemma", provider="openrouter", enabled=True),
            ModelOption(id="qwen/qwen3.8-flash", label="Qwen", provider="openrouter", enabled=True),
        ],
    )
    # OpenRouter only -> hides Azure and switches selected model to Qwen3.8-Flash
    with patch(
        "cctv.utils.providers.provider_has_credentials",
        side_effect=lambda p: p == "openrouter",
    ):
        or_only = filter_config_for_available_providers(cfg)
    assert or_only.model == "qwen/qwen3.8-flash"
    assert [m.id for m in or_only.models if m.enabled] == [
        "google/gemma-4-31b-it",
        "qwen/qwen3.8-flash",
    ]

    # Azure only -> hides OpenRouter and keeps Azure default
    with patch(
        "cctv.utils.providers.provider_has_credentials",
        side_effect=lambda p: p == "azure",
    ):
        az_only = filter_config_for_available_providers(cfg)
    assert az_only.model == "gpt-6.1-terra"
    assert [m.id for m in az_only.models if m.enabled] == ["gpt-6.1-terra"]

    # Neither configured -> leaves all enabled models visible
    with patch("cctv.utils.providers.provider_has_credentials", return_value=False):
        none_cfg = filter_config_for_available_providers(cfg)
    assert none_cfg.model == "gpt-6.1-terra"
    assert len([m for m in none_cfg.models if m.enabled]) == 3


def test_post_json_retries_chunked_encoding_error() -> None:
    import requests
    from cctv.analysis.azure_vision import _post_json

    config = OpenRouterConfig(api_key="or-key", model="qwen/qwen3.8-flash")
    ok_resp = MagicMock(ok=True)
    ok_resp.json.return_value = {"choices": []}
    calls = 0

    def flaky_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")
        return ok_resp

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=flaky_post),
        patch("cctv.analysis.azure_vision.time.sleep"),
    ):
        out = _post_json("https://example.test/chat", {}, config)

    assert out == {"choices": []}
    assert calls == 2


def test_openrouter_request_sends_bearer_token_to_chat_url() -> None:
    config = OpenRouterConfig(api_key="or-key", model=GEMMA)
    response = MagicMock(ok=True)
    response.json.return_value = {"choices": []}

    with patch("cctv.analysis.azure_vision.requests.post", return_value=response) as post:
        _post_json(OPENROUTER_CHAT_URL, {"model": GEMMA}, config)

    assert post.call_args.args[0] == OPENROUTER_CHAT_URL
    headers = post.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer or-key"
    assert "api-key" not in headers
