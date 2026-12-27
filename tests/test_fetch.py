from unittest.mock import MagicMock, patch

import pytest
import requests

from cctv.fetch.http import get_url, validate_public_url
from cctv.fetch.image_source import MAX_IMAGE_BYTES, get_image


def test_get_url_retries_without_verify_on_ssl_error() -> None:
    ok = MagicMock()
    ok.status_code = 200

    def fake_get(url, headers=None, timeout=None, verify=True):
        if verify is True:
            raise requests.exceptions.SSLError("self-signed certificate in certificate chain")
        return ok

    with patch("cctv.fetch.http.requests.get", side_effect=fake_get):
        response = get_url("https://bezpecnost.praha.eu/cameras/1/image")

    assert response is ok


def test_get_url_enforces_tls_on_non_prague_hosts() -> None:
    with patch(
        "cctv.fetch.http.requests.get",
        side_effect=requests.exceptions.SSLError("bad cert"),
    ):
        with pytest.raises(requests.exceptions.SSLError):
            get_url("https://untrusted.example.com/cam.jpg")


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:8000/secret",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/cam.jpg",
        "http://10.0.0.5/cam.jpg",
        "file:///etc/passwd",
    ],
)
def test_validate_public_url_blocks_non_public_targets(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_public_url(bad_url)


def test_validate_public_url_allows_private_with_env_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCTV_ALLOW_PRIVATE_URLS", "1")
    validate_public_url("http://192.168.1.10/cam.jpg")


def test_http_image_rejects_oversized_payload(tmp_path) -> None:
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.headers = {"Content-Type": "image/jpeg"}
    fake_resp.text = ""
    fake_resp.content = b"\xff" * (MAX_IMAGE_BYTES + 1)

    with patch("cctv.fetch.image_source.get_url", return_value=fake_resp):
        result = get_image("https://example.com/huge.jpg", output_dir=tmp_path)

    assert result["success"] is False
    assert "safety limit" in result["error"]
