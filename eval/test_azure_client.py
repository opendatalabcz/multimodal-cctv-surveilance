"""Checks retry handling without making provider requests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from eval.azure_client import AzureVisionClient, _retry_after_seconds, _retry_delay


def test_retry_after_parses_seconds_and_http_dates() -> None:
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    retry_date = format_datetime(now + timedelta(seconds=12), usegmt=True)
    past_date = format_datetime(now - timedelta(seconds=12), usegmt=True)

    assert _retry_after_seconds("3", now=now) == 3
    assert _retry_after_seconds(retry_date, now=now) == 12
    assert _retry_after_seconds(past_date, now=now) == 0
    assert _retry_after_seconds("not-a-date", now=now) is None
    assert _retry_after_seconds("inf", now=now) is None


def test_retry_delay_uses_server_delay_or_jittered_backoff() -> None:
    with patch("eval.azure_client.random.uniform", return_value=0.25) as uniform:
        assert _retry_delay(3.0, 2.0) == 3.25
        assert _retry_delay(None, 2.0) == 0.25
    assert uniform.call_count == 2


def test_post_honors_retry_after_before_retrying() -> None:
    client = object.__new__(AzureVisionClient)
    client.timeout_s = 5
    limited = Mock(status_code=429, text="rate limited", headers={"Retry-After": "3"})
    success = Mock(status_code=200, ok=True)
    success.json.return_value = {"ok": True}

    with (
        patch("eval.azure_client.requests.post", side_effect=[limited, success]) as post,
        patch("eval.azure_client.time.sleep") as sleep,
        patch("eval.azure_client.random.uniform", return_value=0.5),
    ):
        body, error = client._post("https://example.invalid", {}, {})

    assert body == {"ok": True}
    assert error is None
    assert post.call_count == 2
    sleep.assert_called_once_with(3.5)


def test_uncached_calls_share_request_semaphore() -> None:
    client = object.__new__(AzureVisionClient)
    client.request_semaphore = threading.BoundedSemaphore(2)
    client.model_semaphore = None
    client.prompt_text = "Judge this frame."
    active = 0
    maximum_active = 0
    guard = threading.Lock()

    def call(_model: str, _image_path: object, _prompt: str) -> tuple[str, dict, None]:
        nonlocal active, maximum_active
        with guard:
            active += 1
            maximum_active = max(maximum_active, active)
        threading.Event().wait(0.02)
        with guard:
            active -= 1
        return '{"parked": false, "tunnel_attached": false, "doors_open": false, "description": "none"}', {}, None

    client._call = call

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: client._predict_uncached("gpt-4o", object()), range(4)))

    assert maximum_active == 2


if __name__ == "__main__":
    test_retry_after_parses_seconds_and_http_dates()
    test_retry_delay_uses_server_delay_or_jittered_backoff()
    test_post_honors_retry_after_before_retrying()
    test_uncached_calls_share_request_semaphore()
    print("retry checks passed")
