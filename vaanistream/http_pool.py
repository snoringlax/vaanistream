# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Shared httpx.AsyncClient with keep-alive pooling.

Turns reuse one client so STT, Prism, LLM, and TTS do not pay a fresh
TCP/TLS handshake on every stage. HTTP/2 is enabled when the optional
`h2` package is installed; otherwise the pool stays on HTTP/1.1 keep-alive.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

log = logging.getLogger("vaanistream.http")

_POOL: "HttpPool | None" = None


def http2_available() -> bool:
    try:
        import h2  # noqa: F401

        return True
    except ImportError:
        return False


def make_async_client(timeout_s: float = 60.0) -> httpx.AsyncClient:
    limits = httpx.Limits(
        max_connections=40,
        max_keepalive_connections=20,
        keepalive_expiry=30.0,
    )
    kwargs: dict[str, Any] = {
        "timeout": timeout_s,
        "limits": limits,
    }
    if http2_available():
        log.info("HTTP/2 multiplexed pool enabled")
        return httpx.AsyncClient(http2=True, **kwargs)
    log.info("h2 not installed; using HTTP/1.1 keep-alive pool")
    kwargs["headers"] = {"Connection": "keep-alive"}
    return httpx.AsyncClient(http2=False, **kwargs)


class HttpPool:
    def __init__(self, timeout_s: float = 60.0) -> None:
        self.timeout_s = timeout_s
        self.client = make_async_client(timeout_s)
        self.http2 = http2_available()
        self.request_count = 0
        self.closed = False

    @property
    def client_id(self) -> int:
        return id(self.client)

    def note_request(self) -> None:
        self.request_count += 1

    async def aclose(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.client.aclose()


def get_shared_pool(timeout_s: float = 60.0) -> HttpPool:
    global _POOL
    if _POOL is None or _POOL.closed:
        _POOL = HttpPool(timeout_s=timeout_s)
    return _POOL


async def close_shared_pool() -> None:
    global _POOL
    if _POOL is not None:
        await _POOL.aclose()
        _POOL = None
