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
from vaanistream.config import SAMPLE_RATE, STT_FRAME_MS, STT_MODEL, STT_STREAM_WS_URL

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
        chunk_ms: int = STT_FRAME_MS,
        flush_immediately: bool = True,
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
        stop_reader = asyncio.Event()

        async def _reader() -> None:
            while not stop_reader.is_set():
                text = await _recv_transcript(ws, timeout=0.05)
                if not text:
                    continue
                partials.append(text)
                if on_partial is not None:
                    result = on_partial(text)
                    if asyncio.iscoroutine(result):
                        await result

        reader = asyncio.create_task(_reader())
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
                # Zero client-side pacing: the next 40 ms frame goes out immediately.

            # VAD has already ended the utterance. Flush the socket at once.
            seen_before_flush = len(partials)
            flush_started = time.perf_counter()
            await ws.send(json.dumps({"type": "flush"}))
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                if len(partials) > seen_before_flush:
                    final = partials[-1]
                    break
                await asyncio.sleep(0.01)
            if not final and partials:
                final = partials[-1]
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
                "frame_ms": chunk_ms,
                "flush_immediate": True,
            }
        finally:
            stop_reader.set()
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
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
    if timeout <= 0:
        return ""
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
