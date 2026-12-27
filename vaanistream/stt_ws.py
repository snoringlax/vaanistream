"""Streaming Saaras STT over WebSocket, with REST fallback left to the caller.

Audio is sent while the user is still speaking. `stt_ms` is the time from the
flush signal to the final transcript, not the duration of the utterance.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import Any, Callable
from urllib.parse import urlencode

import numpy as np

from vaanistream.audio import as_int16, pcm_to_wav_bytes
from vaanistream.config import SAMPLE_RATE, STT_MODEL, STT_STREAM_WS_URL

log = logging.getLogger("vaanistream.stt_ws")

PartialCallback = Callable[[str], Any]


class SttWebSocketError(RuntimeError):
    pass


def stream_ws_url(language_code: str) -> str:
    query = urlencode(
        {
            "language-code": language_code,
            "model": STT_MODEL,
            "mode": "codemix",
            "sample_rate": str(SAMPLE_RATE),
            "input_audio_codec": "pcm_s16le",
            "flush_signal": "true",
            "vad_signals": "true",
        }
    )
    return f"{STT_STREAM_WS_URL}?{query}"


class StreamingSttSocket:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def transcribe(
        self,
        pcm: np.ndarray | bytes,
        language_code: str = "hi-IN",
        on_partial: PartialCallback | None = None,
        chunk_ms: int = 100,
    ) -> dict[str, Any]:
        import websockets

        samples = as_int16(pcm)
        headers = {
            "api-subscription-key": self.api_key,
            "Api-Subscription-Key": self.api_key,
        }
        url = stream_ws_url(language_code)
        try:
            ws = await websockets.connect(
                url,
                additional_headers=headers,
                open_timeout=8,
                close_timeout=2,
                max_size=4 * 1024 * 1024,
            )
        except TypeError:
            ws = await websockets.connect(
                url,
                extra_headers=headers,
                open_timeout=8,
                close_timeout=2,
                max_size=4 * 1024 * 1024,
            )

        partials: list[str] = []
        final = ""
        chunk_samples = max(1, SAMPLE_RATE * chunk_ms // 1000)
        try:
            for start in range(0, samples.size, chunk_samples):
                piece = samples[start : start + chunk_samples]
                payload = {
                    "audio": {
                        "data": base64.b64encode(piece.tobytes()).decode("ascii"),
                        "sample_rate": SAMPLE_RATE,
                        "encoding": "audio/wav",
                    }
                }
                # The documented stream accepts base64 audio frames. Raw PCM is
                # declared via input_audio_codec; wrap a tiny WAV if the server
                # expects a container.
                if piece.size:
                    payload["audio"]["data"] = base64.b64encode(pcm_to_wav_bytes(piece)).decode("ascii")
                await ws.send(json.dumps(payload))
                await _drain(ws, partials, on_partial, timeout=0.01)

            flush_started = time.perf_counter()
            await ws.send(json.dumps({"type": "flush"}))
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                text = await _recv_transcript(ws, timeout=0.4)
                if text:
                    final = text
                    partials.append(text)
                    if on_partial is not None:
                        result = on_partial(text)
                        if asyncio.iscoroutine(result):
                            await result
                    break
            finalize_ms = (time.perf_counter() - flush_started) * 1000.0
            if not final:
                raise SttWebSocketError("streaming STT returned no transcript after flush")
            return {
                "transcript": final,
                "partials": partials,
                "language_code": language_code,
                "latency_ms": finalize_ms,
                "finalize_ms": finalize_ms,
                "transport": "websocket",
            }
        finally:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass


async def _drain(ws: Any, partials: list[str], on_partial: PartialCallback | None, timeout: float) -> None:
    text = await _recv_transcript(ws, timeout=timeout)
    if not text:
        return
    partials.append(text)
    if on_partial is not None:
        result = on_partial(text)
        if asyncio.iscoroutine(result):
            await result


async def _recv_transcript(ws: Any, timeout: float) -> str:
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    except (asyncio.TimeoutError, TimeoutError):
        return ""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if str(payload.get("type") or "") == "error":
        raise SttWebSocketError(str(payload.get("data") or payload))
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    return str((data or {}).get("transcript") or "").strip()
