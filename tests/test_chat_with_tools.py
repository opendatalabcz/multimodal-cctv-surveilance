import json as json_mod
from unittest.mock import MagicMock, patch

import cctv.tools  # noqa: F401
from cctv.analysis.azure_vision import (
    _chat_completion_payload,
    _responses_payload,
    chat_with_tools,
)
from cctv.utils.azure import AzureOpenAIConfig


def _presented(camera_ids: list[str] | None = None) -> list[dict]:
    return [{"camera_id": camera_id, "annotations": []} for camera_id in (camera_ids or [])]


def _submit_message(answer: str, camera_ids: list[str] | None = None) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_submit",
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "arguments": json_mod.dumps(
                        {
                            "answer": answer,
                            "images": _presented(camera_ids),
                            "followups": [],
                        }
                    ),
                },
            }
        ],
    }


def _fake_config() -> AzureOpenAIConfig:
    return AzureOpenAIConfig(
        api_key="test-key",
        endpoint="https://example.openai.azure.com",
        model="gpt-test",
    )


def test_chat_with_tools_multi_turn_history() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": _submit_message("I can check that camera for you."),
                }
            ],
            "usage": {"total_tokens": 5},
        },
        {
            "choices": [
                {
                    "message": _submit_message("It looks quiet now."),
                }
            ],
            "usage": {"total_tokens": 8},
        },
    ]

    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        first_result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )
        history = list(first_result["messages"])
        history.append({"role": "user", "content": "What changed since last time?"})
        second_result = chat_with_tools(
            history,
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert first_result["success"] is True
    assert first_result["analysis"] == "I can check that camera for you."
    assert second_result["success"] is True
    assert second_result["analysis"] == "It looks quiet now."
    assert len(posted_payloads) == 2

    second_messages = posted_payloads[1]["messages"]
    roles = [message["role"] for message in second_messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert second_messages[-1]["content"] == "What changed since last time?"


def test_parallel_tool_calls_answer_every_id_before_images() -> None:
    tool_calls = [
        {
            "id": "call_one",
            "type": "function",
            "function": {"name": "get_camera_image", "arguments": '{"camera": "cam_a"}'},
        },
        {
            "id": "call_two",
            "type": "function",
            "function": {"name": "get_camera_image", "arguments": '{"camera": "cam_b"}'},
        },
    ]
    responses = [
        {
            "choices": [
                {"message": {"role": "assistant", "content": None, "tool_calls": tool_calls}}
            ],
            "usage": {},
        },
        {
            "choices": [
                {"message": _submit_message("Both look clear.", ["cam_a", "cam_b"])}
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        return {
            "tool_content": f'{{"success": true, "camera": "{camera}"}}',
            "image_path": f"/tmp/{camera}.jpg",
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Compare both cameras."}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert result["success"] is True
    sent = posted_payloads[1]["messages"]
    assert [message["role"] for message in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    assert [message["tool_call_id"] for message in sent if message["role"] == "tool"] == [
        "call_one",
        "call_two",
    ]
    image_parts = [part for part in sent[-1]["content"] if part["type"] == "image_url"]
    assert len(image_parts) == 2
    assert result["image_count"] == 2


def test_batch_camera_tool_injects_all_image_paths() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_batch",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"cameras": ["cam_a", "cam_b"]}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {},
        },
        {
            "choices": [
                {"message": _submit_message("Both look clear.", ["cam_a", "cam_b"])}
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_path": f"/tmp/{cameras[0]}.jpg",
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Compare both cameras."}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert result["success"] is True
    sent = posted_payloads[1]["messages"]
    assert [message["role"] for message in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    image_parts = [part for part in sent[-1]["content"] if part["type"] == "image_url"]
    assert [part["image_url"]["url"] for part in image_parts] == [
        "/tmp/cam_a.jpg",
        "/tmp/cam_b.jpg",
    ]
    assert "id=cam_a" in sent[-1]["content"][0]["text"]
    assert "id=cam_b" in sent[-1]["content"][0]["text"]
    assert result["image_count"] == 2


def test_on_progress_emits_fetching_then_analyzing() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_batch",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"cameras": ["cam_a", "cam_b"]}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {},
        },
        {
            "choices": [
                {"message": _submit_message("Both look clear.", ["cam_a", "cam_b"])}
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []
    progress: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
            "image_labels": [
                {"path": f"/tmp/{camera}.jpg", "camera_id": camera}
                for camera in cameras
            ],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Compare both cameras."}],
            config=_fake_config(),
            on_progress=progress.append,
        )

    assert result["success"] is True
    assert [event["detail"] for event in progress] == [
        "Thinking…",
        "Fetching 2 cameras…",
        "Analyzing 2 camera frames…",
        "Thinking…",
    ]
    assert progress[1]["detail"] == "Fetching 2 cameras…"
    assert progress[2]["detail"] == "Analyzing 2 camera frames…"
    assert all(event["type"] == "status" for event in progress)
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_batch",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"cameras": ["cam_a", "cam_b"]}',
                                },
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
                        **_submit_message("Only A is busy.", ["cam_a"]),
                    }
                }
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
            "image_labels": [
                {
                    "path": f"/tmp/{camera}.jpg",
                    "camera_id": camera,
                    "camera_name": camera,
                }
                for camera in cameras
            ],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Compare both cameras."}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert result["success"] is True
    assert result["analysis"] == "Only A is busy."
    assert result["image_count"] == 1
    assert str(result["image_paths"][0]).endswith("cam_a.jpg")
    assert result["messages"][-1]["content"] == "Only A is busy."


def test_empty_images_list_hides_all_fetched_images() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_one",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"camera": "cam_a"}',
                                },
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
                        **_submit_message("I will not show a frame."),
                    }
                }
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        return {
            "tool_content": '{"success": true}',
            "image_path": f"/tmp/{camera}.jpg",
            "image_paths": [f"/tmp/{camera}.jpg"],
            "image_labels": [{"path": f"/tmp/{camera}.jpg", "camera_id": camera}],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Do not attach images."}],
            config=_fake_config(),
        )

    assert result["image_paths"] == []
    assert result["image_count"] == 0
    assert not any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for message in result["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def test_presented_annotations_drop_invalid_geometry() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_one",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"cameras": ["cam_a", "cam_b"]}',
                                },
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
                                    "arguments": json_mod.dumps(
                                        {
                                            "answer": "A is stopped.",
                                            "images": [
                                                {
                                                    "camera_id": "cam_b",
                                                    "annotations": [],
                                                },
                                                {
                                                    "camera_id": "cam_a",
                                                    "annotations": [
                                                        {
                                                            "type": "box",
                                                            "label": "Stopped vehicle",
                                                            "points": [[420, 510], [600, 670]],
                                                        },
                                                        {
                                                            "type": "point",
                                                            "points": [[1200, 10]],
                                                        },
                                                        {"type": "arrow", "points": [[1, 1]]},
                                                    ],
                                                },
                                                {"camera_id": "missing", "annotations": []},
                                            ],
                                            "followups": [],
                                        }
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

    def fake_post(url, headers=None, json=None, timeout=None):
        response = MagicMock()
        response.json.return_value = responses.pop(0)
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
            "image_labels": [
                {"path": f"/tmp/{camera}.jpg", "camera_id": camera} for camera in cameras
            ],
        }

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch(
            "cctv.analysis.azure_vision._vision_image_part",
            side_effect=lambda path: {"type": "image_url", "image_url": {"url": str(path)}},
        ),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "What is stopped?"}],
            config=_fake_config(),
        )

    assert result["success"] is True
    assert result["image_paths"][0].endswith("cam_b.jpg")
    assert result["image_paths"][1].endswith("cam_a.jpg")
    assert result["images"][0]["camera_id"] == "cam_b"
    assert result["images"][0]["annotations"] == []
    assert result["images"][1]["annotations"] == [
        {
            "type": "box",
            "points": [[420, 510], [600, 670]],
            "label": "Stopped vehicle",
        }
    ]


def _image_payloads(messages: list[dict]) -> list[list[str]]:
    urls: list[list[str]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = [
            part["image_url"]["url"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        if parts:
            urls.append(parts)
    return urls


def test_stored_history_keeps_frame_refs_not_base64() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_one",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"camera": "cam_a"}',
                                },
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
                        **_submit_message("Busy.", ["cam_a"]),
                    }
                }
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted_payloads) - 1]
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg"],
            "image_labels": [{"path": f"/tmp/{camera}.jpg", "camera_id": camera}],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{path}"}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "How is cam_a?"}],
            config=_fake_config(),
        )

    stored = json_mod.dumps(result["messages"])
    assert "data:image" not in stored
    assert "cctv_frames" in stored
    assert len(_image_payloads(posted_payloads[1]["messages"])) == 1


def test_follow_up_without_fetch_reattaches_presented_frames() -> None:
    fetch_responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_batch",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"cameras": ["cam_a", "cam_b"]}',
                                },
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
                        **_submit_message("Only A is busy.", ["cam_a"]),
                    }
                }
            ],
            "usage": {},
        },
    ]
    posted_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        response = MagicMock()
        response.json.return_value = (
            fetch_responses[len(posted_payloads) - 1]
            if len(posted_payloads) <= 2
            else {
                "choices": [{"message": _submit_message("The left side is a railing.", ["cam_a"])}],
                "usage": {},
            }
        )
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
            "image_labels": [
                {"path": f"/tmp/{camera}.jpg", "camera_id": camera, "camera_name": camera}
                for camera in cameras
            ],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        first = chat_with_tools(
            [{"role": "user", "content": "Compare both cameras."}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )
        history = list(first["messages"])
        history.append({"role": "user", "content": "What is on the left?"})
        second = chat_with_tools(
            history,
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert second["success"] is True
    follow_up = posted_payloads[2]["messages"]
    image_batches = _image_payloads(follow_up)
    assert len(image_batches) == 1
    assert image_batches[0] == ["/tmp/cam_a.jpg"]
    assert "data:image" not in json_mod.dumps(first["messages"])


def test_second_fetch_stubs_previous_frames() -> None:
    posted_payloads: list[dict] = []
    round_index = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None):
        posted_payloads.append(json)
        round_index["n"] += 1
        n = round_index["n"]
        response = MagicMock()
        if n in {1, 3}:
            camera = "cam_a" if n == 1 else "cam_c"
            response.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{camera}",
                                    "type": "function",
                                    "function": {
                                        "name": "get_camera_image",
                                        "arguments": json_mod.dumps({"camera": camera}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {},
            }
        else:
            camera = "cam_a" if n == 2 else "cam_c"
            response.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            **_submit_message(f"Looking at {camera}.", [camera]),
                        }
                    }
                ],
                "usage": {},
            }
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg"],
            "image_labels": [{"path": f"/tmp/{camera}.jpg", "camera_id": camera}],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        first = chat_with_tools(
            [{"role": "user", "content": "Show cam_a"}],
            config=_fake_config(),
        )
        history = list(first["messages"])
        history.append({"role": "user", "content": "Now cam_c"})
        chat_with_tools(
            history,
            config=_fake_config(),
        )

    after_second_fetch = posted_payloads[3]["messages"]
    stubs = [
        message["content"]
        for message in after_second_fetch
        if message.get("role") == "user" and isinstance(message.get("content"), str)
        and str(message["content"]).startswith("Previously viewed")
    ]
    assert any("cam_a" in stub for stub in stubs)
    image_batches = _image_payloads(after_second_fetch)
    assert image_batches == [["/tmp/cam_c.jpg"]]


def _submit_payload(answer: str, images: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_submit",
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "arguments": json_mod.dumps(
                        {"answer": answer, "images": images, "followups": []}
                    ),
                },
            }
        ],
    }


def test_follow_up_shows_annotations_on_a_frame_already_shown() -> None:
    """A later turn can mark the still already on screen without fetching again."""
    round_index = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None):
        round_index["n"] += 1
        n = round_index["n"]
        response = MagicMock()
        if n == 1:
            response.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_cam_a",
                                    "type": "function",
                                    "function": {
                                        "name": "get_camera_image",
                                        "arguments": json_mod.dumps({"camera": "cam_a"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {},
            }
        elif n == 2:
            response.json.return_value = {
                "choices": [{"message": _submit_message("Yellow cars.", ["cam_a"])}],
                "usage": {},
            }
        else:
            response.json.return_value = {
                "choices": [
                    {
                        "message": _submit_payload(
                            "I marked the bus.",
                            [
                                {
                                    "camera_id": "cam_a",
                                    "annotations": [
                                        {
                                            "type": "box",
                                            "label": "Bus",
                                            "points": [[770, 580], [999, 999]],
                                        }
                                    ],
                                },
                                {"camera_id": "cam_missing", "annotations": []},
                            ],
                        )
                    }
                ],
                "usage": {},
            }
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg"],
            "image_labels": [{"path": f"/tmp/{camera}.jpg", "camera_id": camera}],
        }

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch(
            "cctv.analysis.azure_vision._vision_image_part",
            side_effect=lambda path: {"type": "image_url", "image_url": {"url": str(path)}},
        ),
    ):
        first = chat_with_tools(
            [{"role": "user", "content": "Show the yellow cars."}],
            config=_fake_config(),
        )
        history = list(first["messages"])
        history.append({"role": "user", "content": "Mark the bus."})
        second = chat_with_tools(history, config=_fake_config())

    assert second["success"] is True
    assert second["tool_rounds"] == 0
    assert second["image_count"] == 1
    assert second["images"][0]["camera_id"] == "cam_a"
    assert second["images"][0]["path"].endswith("cam_a.jpg")
    assert second["images"][0]["annotations"] == [
        {"type": "box", "label": "Bus", "points": [[770, 580], [999, 999]]}
    ]


def test_fresh_fetch_wins_over_the_still_already_shown() -> None:
    round_index = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None):
        round_index["n"] += 1
        n = round_index["n"]
        response = MagicMock()
        if n in {1, 3}:
            camera = "cam_a"
            response.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{n}",
                                    "type": "function",
                                    "function": {
                                        "name": "get_camera_image",
                                        "arguments": json_mod.dumps({"camera": camera}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {},
            }
        elif n == 2:
            response.json.return_value = {
                "choices": [{"message": _submit_message("First still.", ["cam_a"])}],
                "usage": {},
            }
        else:
            response.json.return_value = {
                "choices": [{"message": _submit_message("Fresh still.", ["cam_a"])}],
                "usage": {},
            }
        return response

    def fake_execute(name, arguments):
        camera = arguments["camera"]
        path = "/tmp/cam_a.jpg" if round_index["n"] <= 2 else "/tmp/cam_a_fresh.jpg"
        return {
            "tool_content": '{"success": true}',
            "image_paths": [path],
            "image_labels": [{"path": path, "camera_id": camera}],
        }

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch(
            "cctv.analysis.azure_vision._vision_image_part",
            side_effect=lambda path: {"type": "image_url", "image_url": {"url": str(path)}},
        ),
    ):
        first = chat_with_tools(
            [{"role": "user", "content": "Show cam_a"}],
            config=_fake_config(),
        )
        history = list(first["messages"])
        history.append({"role": "user", "content": "Fetch it again."})
        second = chat_with_tools(history, config=_fake_config())

    assert second["image_count"] == 1
    assert second["images"][0]["path"].endswith("cam_a_fresh.jpg")


def test_chat_completions_omit_default_reasoning_and_verbosity() -> None:
    config = AzureOpenAIConfig(api_key="k", endpoint="https://example.test", model="gpt-4o")
    default_payload = _chat_completion_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="default",
    )
    medium_verbosity = _chat_completion_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="default",
        verbosity="medium",
    )
    low_verbosity = _chat_completion_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="default",
        verbosity="low",
    )
    assert "reasoning_effort" not in default_payload
    assert "verbosity" not in default_payload
    assert "verbosity" not in medium_verbosity
    assert low_verbosity["verbosity"] == "low"


def test_luna_responses_payload_normalizes_legacy_default_and_supports_none() -> None:
    config = AzureOpenAIConfig(
        api_key="k",
        endpoint="https://example.test",
        model="gpt-5.6-luna",
    )

    legacy_default = _responses_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="default",
    )
    without_reasoning = _responses_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="none",
        verbosity="high",
    )

    assert legacy_default["reasoning"] == {"effort": "medium"}
    assert without_reasoning["reasoning"] == {"effort": "none"}
    assert without_reasoning["text"] == {"verbosity": "high"}
    assert config.responses_url == "https://example.test/openai/v1/responses"


def test_astra_responses_payload_uses_medium_reasoning() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_cameras",
                "description": "List cameras",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    config = AzureOpenAIConfig(
        api_key="k",
        endpoint="https://example.test/openai/v1",
        model="gpt-6-astra",
    )
    payload = _responses_payload(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        config,
        tools=tools,
        reasoning="medium",
    )
    assert payload["reasoning"] == {"effort": "medium"}
    assert "text" not in payload
    assert "reasoning_effort" not in payload
    detailed = _responses_payload(
        [{"role": "user", "content": "hi"}],
        config,
        reasoning="max",
        verbosity="high",
    )
    assert detailed["reasoning"] == {"effort": "max"}
    assert detailed["text"] == {"verbosity": "high"}
    assert payload["instructions"] == "Be brief."
    assert payload["tools"][0]["name"] == "list_cameras"
    assert payload["tools"][0]["strict"] is False
    assert config.responses_url == "https://example.test/openai/v1/responses"


def test_luna_responses_tool_round_returns_assistant_text() -> None:
    posted: list[dict] = []
    bodies = [
        {
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": "enc",
                    "content": [{"type": "reasoning_text", "text": "secret plan"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "list_cameras",
                    "arguments": "{}",
                },
            ],
            "usage": {},
        },
        {
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_2",
                    "summary": [{"type": "summary_text", "text": "thinking aloud"}],
                    "encrypted_content": "enc2",
                },
                {"type": "text", "text": "leaked thought"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "also hidden"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_submit",
                    "name": "submit_answer",
                    "arguments": json_mod.dumps(
                        {
                            "answer": "Two cameras.",
                            "images": [],
                            "followups": [],
                        }
                    ),
                },
            ],
            "usage": {},
        },
    ]

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append({"url": url, "json": json})
        response = MagicMock()
        response.ok = True
        response.json.return_value = bodies.pop(0)
        return response

    config = AzureOpenAIConfig(
        api_key="k",
        endpoint="https://example.test",
        model="gpt-5.6-luna",
    )
    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch(
            "cctv.analysis.azure_vision.execute_tool",
            return_value={"tool_content": '{"cameras":[]}', "image_path": None, "image_paths": []},
        ) as execute,
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "What cameras are there?"}],
            config=config,
            system_prompt="Be brief.",
            tools=[{"type": "function", "function": {"name": "list_cameras", "parameters": {}}}],
            transport="responses",
            reasoning="high",
            verbosity="high",
        )

    execute.assert_called_once_with("list_cameras", {})
    assert all(item["url"].endswith("/responses") for item in posted)
    assert posted[0]["json"]["reasoning"] == {"effort": "high"}
    assert posted[0]["json"]["include"] == ["reasoning.encrypted_content"]
    assert "summary" not in posted[0]["json"]["reasoning"]
    assert posted[0]["json"]["text"] == {"verbosity": "high"}
    assert "reasoning_effort" not in posted[0]["json"]
    replayed = posted[1]["json"]["input"]
    reasoning_index = next(
        index for index, item in enumerate(replayed) if item.get("type") == "reasoning"
    )
    call_index = next(
        index for index, item in enumerate(replayed) if item.get("type") == "function_call"
    )
    assert reasoning_index < call_index
    assert replayed[reasoning_index] == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "enc",
    }
    assert replayed[-1]["type"] == "function_call_output"
    assert result["success"] is True
    assert result["analysis"] == "Two cameras."
    assert "secret plan" not in result["analysis"]
    assert "leaked thought" not in result["analysis"]
    assert "thinking aloud" not in result["analysis"]


def test_submit_answer_is_stored_as_an_assistant_message() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": _submit_message(
                        "The bridge is quiet.",
                        ["charles_bridge"],
                    )
                }
            ],
            "usage": {},
        }
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted) - 1]
        return response

    message = responses[0]["choices"][0]["message"]
    message["tool_calls"][0]["function"]["arguments"] = json_mod.dumps(
        {
            "answer": "The bridge is quiet.",
            "images": [{"camera_id": "charles_bridge", "annotations": []}],
            "followups": [
                "Has it cleared yet?",
                "Has it cleared yet?",
                "What about Ječná?",
                "x" * 200,
            ],
        }
    )

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "How is the bridge?"}],
            config=_fake_config(),
        )

    assert result["success"] is True
    assert result["analysis"] == "The bridge is quiet."
    assert result["followups"] == ["Has it cleared yet?", "What about Ječná?"]
    assert result["messages"][-1] == {
        "role": "assistant",
        "content": "The bridge is quiet.",
    }
    assert "tool_calls" not in result["messages"][-1]
    assert posted[0]["tool_choice"] == "auto"


def test_submit_answer_alongside_a_camera_fetch_waits() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_camera",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": '{"camera": "cam_a"}',
                                },
                            },
                            {
                                "id": "call_submit",
                                "type": "function",
                                "function": {
                                    "name": "submit_answer",
                                    "arguments": json_mod.dumps(
                                        {
                                            "answer": "Too early.",
                                            "images": [{"camera_id": "cam_a", "annotations": []}],
                                            "followups": [],
                                        }
                                    ),
                                },
                            },
                        ],
                    }
                }
            ],
            "usage": {},
        },
        {
            "choices": [{"message": _submit_message("Cam A is clear.", ["cam_a"])}],
            "usage": {},
        },
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted) - 1]
        return response

    def fake_execute(name, arguments):
        assert name == "get_camera_image"
        return {
            "tool_content": '{"success": true}',
            "image_paths": ["/tmp/cam_a.jpg"],
            "image_labels": [{"path": "/tmp/cam_a.jpg", "camera_id": "cam_a"}],
        }

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch(
            "cctv.analysis.azure_vision._vision_image_part",
            side_effect=lambda path: {"type": "image_url", "image_url": {"url": str(path)}},
        ),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Look at cam_a."}],
            config=_fake_config(),
        )

    assert result["success"] is True
    assert result["analysis"] == "Cam A is clear."
    assert result["image_count"] == 1
    tool_messages = [
        message for message in posted[1]["messages"] if message["role"] == "tool"
    ]
    assert tool_messages[1]["tool_call_id"] == "call_submit"
    assert "only after the other tools" in tool_messages[1]["content"]
    assert result["messages"][-1]["content"] == "Cam A is clear."


def test_plain_text_is_replaced_by_a_forced_submit_answer() -> None:
    responses = [
        {
            "choices": [
                {"message": {"role": "assistant", "content": "Draft ending in 国产自拍"}}
            ],
            "usage": {},
        },
        {
            "choices": [
                {
                    "message": _submit_message("The street is clear."),
                }
            ],
            "usage": {},
        },
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted) - 1]
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "What do you see?"}],
            config=_fake_config(),
            system_prompt="You are a CCTV assistant.",
        )

    assert result["success"] is True
    assert result["analysis"] == "The street is clear."
    assert "国产自拍" not in json_mod.dumps(result["messages"])
    assert posted[1]["tool_choice"] == {
        "type": "function",
        "function": {"name": "submit_answer"},
    }
    assert result["messages"][-1] == {
        "role": "assistant",
        "content": "The street is clear.",
    }


def test_responses_plain_text_forces_submit_answer_by_name() -> None:
    bodies = [
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Draft."}],
                }
            ],
            "usage": {},
        },
        {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_submit",
                    "name": "submit_answer",
                    "arguments": json_mod.dumps(
                        {"answer": "Final.", "images": [], "followups": []}
                    ),
                }
            ],
            "usage": {},
        },
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.ok = True
        response.json.return_value = bodies[len(posted) - 1]
        return response

    config = AzureOpenAIConfig(
        api_key="k",
        endpoint="https://example.test",
        model="gpt-5.6-luna",
    )
    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=config,
            transport="responses",
        )

    assert result["success"] is True
    assert result["analysis"] == "Final."
    assert "Draft." not in json_mod.dumps(result["messages"])
    assert posted[1]["tool_choice"] == {"type": "function", "name": "submit_answer"}


def test_a_failed_forced_submit_does_not_show_the_draft() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        response = MagicMock()
        response.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "Draft 国产自拍"}}],
            "usage": {},
        }
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=_fake_config(),
        )

    assert result["success"] is False
    assert result["error"] == "The model did not submit an answer"
    assert "messages" not in result


def test_usage_and_camera_ids_cover_every_model_call() -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_cams",
                                "type": "function",
                                "function": {
                                    "name": "get_camera_image",
                                    "arguments": json_mod.dumps({"cameras": ["cam_a", "cam_b"]}),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 10,
                "total_tokens": 110,
            },
        },
        {
            "choices": [{"message": _submit_message("Both clear.", ["cam_a"])}],
            "usage": {
                "input_tokens": 40,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 5,
                "total_tokens": 45,
            },
        },
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.json.return_value = responses[len(posted) - 1]
        return response

    def fake_execute(name, arguments):
        cameras = arguments["cameras"]
        return {
            "tool_content": '{"success": true}',
            "image_paths": [f"/tmp/{camera}.jpg" for camera in cameras],
            "image_labels": [
                {"path": f"/tmp/{camera}.jpg", "camera_id": camera} for camera in cameras
            ],
        }

    def fake_image_part(path):
        return {"type": "image_url", "image_url": {"url": str(path)}}

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch("cctv.analysis.azure_vision._vision_image_part", side_effect=fake_image_part),
    ):
        result = chat_with_tools([{"role": "user", "content": "Compare both."}], config=_fake_config())

    assert result["success"] is True
    assert result["model_calls"] == 2
    assert result["usage"] == {
        "input_tokens": 140,
        "input_tokens_details": {"cached_tokens": 60},
        "output_tokens": 15,
        "total_tokens": 155,
    }
    assert result["requested_camera_ids"] == ["cam_a", "cam_b"]
    assert result["fetched_camera_ids"] == ["cam_a", "cam_b"]
    assert result["image_count"] == 1


def test_chat_with_tools_missing_config() -> None:
    config = AzureOpenAIConfig(api_key=None, endpoint=None, model=None)
    result = chat_with_tools([{"role": "user", "content": "Hello"}], config=config)
    assert result["success"] is False
    assert "configuration missing" in result["error"]


def _fetch_one_camera_message() -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_fetch",
                "type": "function",
                "function": {
                    "name": "get_camera_image",
                    "arguments": '{"cameras": ["cam_a"]}',
                },
            }
        ],
    }


def _run_annotation_turn(submissions: list[list[dict]]) -> tuple[dict, list[dict]]:
    """Fetch cam_a, then answer with each submission in turn. Returns the result and POST bodies."""
    messages = [_fetch_one_camera_message()] + [
        _submit_payload("Person in red.", images) for images in submissions
    ]
    responses = [{"choices": [{"message": message}], "usage": {}} for message in messages]
    sent: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        response = MagicMock()
        response.json.return_value = responses.pop(0)
        return response

    def fake_execute(name, arguments):
        return {
            "tool_content": '{"success": true}',
            "image_paths": ["/tmp/cam_a.jpg"],
            "image_labels": [{"path": "/tmp/cam_a.jpg", "camera_id": "cam_a"}],
        }

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.execute_tool", side_effect=fake_execute),
        patch(
            "cctv.analysis.azure_vision._vision_image_part",
            side_effect=lambda path: {"type": "image_url", "image_url": {"url": str(path)}},
        ),
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Is anyone in red?"}],
            config=_fake_config(),
            annotations=True,
        )
    return result, sent


_DECIMAL_BOX = [
    {"camera_id": "cam_a", "annotations": [{"type": "box", "points": [[0.4, 0.5], [0.6, 0.7]]}]}
]
_GOOD_BOX = [
    {"camera_id": "cam_a", "annotations": [{"type": "box", "points": [[400, 500], [600, 700]]}]}
]


def test_invalid_annotations_are_sent_back_once_then_shown() -> None:
    result, sent = _run_annotation_turn([_DECIMAL_BOX, _GOOD_BOX])

    assert result["success"] is True
    assert result["annotation_retried"] is True
    assert result["annotations_dropped"] == 0
    assert result["images"][0]["annotations"] == [
        {"type": "box", "points": [[400, 500], [600, 700]]}
    ]
    assert len(sent) == 3
    errors = [m["content"] for m in sent[2]["messages"] if m.get("role") == "tool"]
    assert any("cam_a annotation 1" in text and "whole numbers" in text for text in errors)


def test_invalid_annotations_are_dropped_after_the_one_retry() -> None:
    result, sent = _run_annotation_turn([_DECIMAL_BOX, _DECIMAL_BOX])

    assert result["success"] is True
    assert result["annotation_retried"] is True
    assert result["annotations_dropped"] == 1
    assert result["images"][0]["annotations"] == []
    assert len(sent) == 3


def test_valid_annotations_are_not_retried() -> None:
    result, sent = _run_annotation_turn([_GOOD_BOX])

    assert result["annotation_retried"] is False
    assert result["annotations_dropped"] == 0
    assert len(sent) == 2


def test_chat_with_tools_defaults_to_8000_max_tokens() -> None:
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        response = MagicMock()
        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_submit",
                                "type": "function",
                                "function": {
                                    "name": "submit_answer",
                                    "arguments": json_mod.dumps({"answer": "All clear."}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {},
        }
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=_fake_config(),
        )

    assert result["success"] is True
    assert posted[0]["max_completion_tokens"] == 8000


def test_no_submission_failure_reports_usage_and_finish_reason() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        response = MagicMock()
        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "Draft"},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1500, "total_tokens": 1510},
        }
        return response

    with patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post):
        result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=_fake_config(),
        )

    assert result["success"] is False
    assert result["error"] == "The model did not submit an answer"
    assert "messages" not in result
    assert result["model_calls"] == 2
    assert result["tool_rounds"] == 1
    assert result["finish_reason"] == "length"
    assert result["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 3000,
        "total_tokens": 3020,
    }


def test_responses_payload_preserves_image_detail_high() -> None:
    payload = _responses_payload(
        [
            {"role": "user", "content": "Check camera"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Latest still:"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,/9j/2Q==",
                            "detail": "high",
                        },
                    },
                    {
                        "type": "image_url",
                        "image_url": "data:image/jpeg;base64,/9j/2Q==",
                    },
                ],
            },
        ],
        _fake_config(),
    )

    image_parts = [
        part
        for item in payload["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if part.get("type") == "input_image"
    ]
    assert len(image_parts) == 2
    assert image_parts[0]["detail"] == "high"
    assert image_parts[1]["detail"] == "high"


def test_post_json_retries_transient_429_and_succeeds() -> None:
    calls = 0

    def fake_post(url, headers=None, json=None, timeout=None):
        nonlocal calls
        calls += 1
        response = MagicMock()
        if calls == 1:
            response.ok = False
            response.status_code = 429
            response.reason = "Too Many Requests"
            response.text = "rate limit"
            response.headers = {"Retry-After": "0.1"}
            return response
        response.ok = True
        response.status_code = 200
        response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_submit",
                                "type": "function",
                                "function": {
                                    "name": "submit_answer",
                                    "arguments": json_mod.dumps({"answer": "Recovered."}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {},
        }
        return response

    with (
        patch("cctv.analysis.azure_vision.requests.post", side_effect=fake_post),
        patch("cctv.analysis.azure_vision.time.sleep") as sleep_mock,
    ):
        result = chat_with_tools(
            [{"role": "user", "content": "Hello"}],
            config=_fake_config(),
        )

    assert result["success"] is True
    assert result["tool_names"] == ["submit_answer"]
    assert calls == 2
    sleep_mock.assert_called_once()


def test_reasoning_items_are_not_replayed_across_models() -> None:
    from dataclasses import replace

    from cctv.analysis.azure_vision import _chat_completion_payload

    stored_history = [
        {"role": "user", "content": "Check bridge"},
        {
            "role": "assistant",
            "content": "Quiet.",
            "model": "gpt-5.6-luna",
            "reasoning_items": [{"type": "reasoning", "encrypted_content": "secret"}],
        },
        {"role": "user", "content": "Any change?"},
    ]

    same_model = _responses_payload(stored_history, replace(_fake_config(), model="gpt-5.6-luna"))
    assert any(item.get("type") == "reasoning" for item in same_model["input"])

    other_model = _responses_payload(stored_history, replace(_fake_config(), model="gpt-6-astra"))
    assert not any(item.get("type") == "reasoning" for item in other_model["input"])

    chat_payload = _chat_completion_payload(stored_history, replace(_fake_config(), model="gpt-4o"))
    assistant_msgs = [m for m in chat_payload["messages"] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert "reasoning_items" not in assistant_msgs[0]
    assert "model" not in assistant_msgs[0]


def test_scoped_max_images_overrides_model_page_limit() -> None:
    from cctv.tools.get_camera import _model_page_limit, scoped_max_images

    with scoped_max_images(25):
        assert _model_page_limit() == 25
