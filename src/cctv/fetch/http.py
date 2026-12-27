"""HTTP GET with SSRF protection and a Prague-only TLS fallback."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

import requests
from requests.exceptions import SSLError
from urllib3.exceptions import InsecureRequestWarning

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

_TLS_FALLBACK_HOSTS = frozenset({"bezpecnost.praha.eu"})
_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})


def _is_non_public_ip(ip_text: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_url(url: str) -> None:
    """Reject non-HTTP(S) schemes and loopback/private/link-local targets (SSRF guard).

    Set ``CCTV_ALLOW_PRIVATE_URLS=1`` to permit local LAN IP cameras in trusted setups.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid HTTP(S) URL: {url!r}")

    if os.environ.get("CCTV_ALLOW_PRIVATE_URLS", "").strip().lower() in ("1", "true", "yes"):
        return

    host = parsed.hostname.strip().lower().rstrip(".")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError(f"Blocked non-public host: {host!r}")

    if _is_non_public_ip(host):
        raise ValueError(f"Blocked non-public IP address: {host!r}")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError:
        return
    for info in infos:
        ip_str = info[4][0]
        if _is_non_public_ip(ip_str):
            raise ValueError(f"Blocked host {host!r} resolving to non-public IP {ip_str!r}")


def get_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> requests.Response:
    """GET ``url`` after SSRF validation, with a Prague-only ``verify=False`` TLS fallback.

    Prague municipal cameras (``bezpecnost.praha.eu``) currently serve a
    self-signed certificate in the chain, which fails ``certifi`` verification.
    All other HTTPS hosts strictly enforce certificate verification.
    """
    validate_public_url(url)
    host = (urlparse(url).hostname or "").strip().lower()
    try:
        return requests.get(url, headers=headers, timeout=timeout)
    except SSLError:
        if host in _TLS_FALLBACK_HOSTS:
            return requests.get(url, headers=headers, timeout=timeout, verify=False)
        raise
