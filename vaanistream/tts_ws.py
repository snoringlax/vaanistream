# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Persistent Bulbul WebSocket TTS with HTTP stream fallback.

The socket stays warm across clauses so LLM tokens can be flushed without a
new HTTP handshake. If the handshake or schema fails, callers fall back to
the HTTP/2 `/text-to-speech/stream` path.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator
from urllib.parse import urlencode

from vaanistream.config import TTS_MODEL, TTS_SPEAKER, TTS_WS_URL

log = logging.getLogger("vaanistream.tts_ws")


class TtsWebSocketError(RuntimeError):
    pass


class PersistentTtsSocket:
    def __init__(self, api_key: str, speaker: str = TTS_SPEAKER) -> None:
        self.api_key = api_key
        self.speaker = speaker
        self._ws: Any = None
        self._language: str | None = None
        self._lock = asyncio.Lock()
        self.connected = False
        self.last_error: str | None = None

    @property
    def url(self) -> str:
        query = urlencode({"model": TTS_MODEL, "send_completion_event": "true"})
        return f"{TTS_WS_URL}?{query}"

    async def connect(self, language_code: str) -> None:
        import websockets

        headers = {
            "api-subscription-key": self.api_key,
            "Api-Subscription-Key": self.api_key,
        }
        try:
            self._ws = await websockets.connect(
                self.url,
                additional_headers=headers,
                open_timeout=8,
                close_timeout=2,
                max_size=8 * 1024 * 1024,
            )
        except TypeError:
            # websockets<14 uses extra_headers
            self._ws = await websockets.connect(
                self.url,
                extra_headers=headers,
                open_timeout=8,
                close_timeout=2,
                max_size=8 * 1024 * 1024,
            )
        await self._ws.send(
            json.dumps(
                {
                    "type": "config",
                    "data": {
                        "language_code": language_code,
                        "speaker": self.speaker,
                        "output_audio_codec": "wav",
                        "speech_sample_rate": 16000,
                        "min_buffer_size": 30,
                    },
                }
            )
        )
        self._language = language_code
        self.connected = True
        self.last_error = None

    async def aclose(self) -> None:
        ws = self._ws
        self._ws = None
        self.connected = False
        self._language = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def synthesize(self, text: str, language_code: str) -> AsyncIterator[dict[str, Any]]:
        async with self._lock:
            if not self.connected or self._language != language_code or self._ws is None:
                await self.aclose()
                await self.connect(language_code)
            assert self._ws is not None
            started = time.perf_counter()
            first = True
            await self._ws.send(json.dumps({"type": "text", "data": {"text": text}}))
            await self._ws.send(json.dumps({"type": "flush"}))
            while True:
                try:
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=12)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = str(exc)
                    self.connected = False
                    raise TtsWebSocketError(f"tts websocket recv failed: {exc}") from exc
                if isinstance(raw, bytes):
                    now_ms = (time.perf_counter() - started) * 1000.0
                    yield {
                        "audio_bytes": raw,
                        "codec": "wav",
                        "first": first,
                        "ttfb_ms": now_ms if first else None,
                        "done": False,
                        "transport": "websocket",
                    }
                    first = False
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = str(payload.get("type") or "")
                if kind == "error":
                    message = str(payload.get("data") or payload)
                    self.last_error = message
                    raise TtsWebSocketError(message)
                if kind == "audio":
                    data = payload.get("data") or {}
                    audio_b64 = data.get("audio") if isinstance(data, dict) else None
                    if not audio_b64 and isinstance(payload.get("data"), str):
                        audio_b64 = payload.get("data")
                    if not audio_b64:
                        continue
                    now_ms = (time.perf_counter() - started) * 1000.0
                    yield {
                        "audio_b64": audio_b64,
                        "codec": "wav",
                        "first": first,
                        "ttfb_ms": now_ms if first else None,
                        "done": False,
                        "transport": "websocket",
                    }
                    first = False
                    continue
                event = payload.get("data") if isinstance(payload.get("data"), dict) else payload
                event_type = str((event or {}).get("event_type") or payload.get("event_type") or "")
                if kind in {"event", "final"} or event_type == "final":
                    yield {
                        "audio_bytes": b"",
                        "codec": "wav",
                        "first": False,
                        "ttfb_ms": None,
                        "done": True,
                        "transport": "websocket",
                        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                    }
                    return
