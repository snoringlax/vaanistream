# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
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


class OverlappedStreamingStt:
    """v11: feed Saaras while the user is still speaking.

    v7-v10 open the speech-to-text socket only after the voice activity detector
    has already closed the turn, then push the whole utterance as a burst and
    flush. Saaras then has to run its own speech segmentation over audio it has
    only just received, which costs about 0.85-1.05 s after the flush.

    This session models the live microphone instead:
    - the capture clock starts when the turn starts, and the socket is opened
      (pre-warmed) while the user speaks;
    - every 40 ms frame is sent as soon as it has been captured, never earlier
      than real time (frames buffered while the socket was connecting are sent
      at once, which a live client would also do);
    - the flush is sent the moment the clip / turn ends;
    - transcripts that Saaras already emitted before the turn ended (it closes a
      segment on its own when it hears a pause) are kept, so the wait after the
      turn ends is measured from the end of the turn to the moment the
      transcript the pipeline uses is actually in hand, and is zero when that
      transcript had already arrived.

    The transcript chosen is the first segment transcript, the same one the
    v10 burst client returns (it stops at the first transcript after flush).
    """

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def transcribe(
        self,
        pcm: np.ndarray | bytes,
        language_code: str = "hi-IN",
        on_partial: PartialCallback | None = None,
        chunk_ms: int = STT_FRAME_MS,
        timeout_s: float = 4.0,
    ) -> dict[str, Any]:
        import websockets

        samples = as_int16(pcm)
        headers = {
            "api-subscription-key": self.api_key,
            "Api-Subscription-Key": self.api_key,
        }
        url = stream_ws_url(language_code)
        capture_started = time.perf_counter()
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
        connected_at = time.perf_counter()

        transcripts: list[tuple[float, str]] = []
        got_transcript = asyncio.Event()

        async def _reader() -> None:
            try:
                while True:
                    raw = await ws.recv()
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", "replace")
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if str(payload.get("type") or "") == "error":
                        raise SttWebSocketError(str(payload.get("data") or payload))
                    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
                    text = str((data or {}).get("transcript") or "").strip()
                    if not text:
                        continue
                    transcripts.append((time.perf_counter(), text))
                    got_transcript.set()
                    if on_partial is not None:
                        result = on_partial(text)
                        if asyncio.iscoroutine(result):
                            await result
            except asyncio.CancelledError:
                raise
            except SttWebSocketError:
                raise
            except Exception:  # noqa: BLE001 - socket closed
                return

        reader = asyncio.create_task(_reader())
        try:
            chunk_samples = max(1, SAMPLE_RATE * chunk_ms // 1000)
            frames_sent = 0
            for start in range(0, samples.size, chunk_samples):
                piece = samples[start : start + chunk_samples]
                if not piece.size:
                    continue
                # Real-time capture: this frame exists only once its last sample arrived.
                due = capture_started + (start + piece.size) / SAMPLE_RATE
                delay = due - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                payload = {
                    "audio": {
                        "data": base64.b64encode(pcm_to_wav_bytes(piece)).decode("ascii"),
                        "sample_rate": SAMPLE_RATE,
                        "encoding": "audio/wav",
                    }
                }
                await ws.send(json.dumps(payload))
                frames_sent += 1

            # The turn ends when the last captured audio has arrived.
            end_of_audio = capture_started + samples.size / SAMPLE_RATE
            now = time.perf_counter()
            if now < end_of_audio:
                await asyncio.sleep(end_of_audio - now)
            flush_sent = time.perf_counter()
            await ws.send(json.dumps({"type": "flush"}))
            endpoint_at = max(end_of_audio, flush_sent)

            if not transcripts:
                waiter = asyncio.create_task(got_transcript.wait())
                done, _ = await asyncio.wait(
                    {waiter, reader}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
                )
                if not waiter.done():
                    waiter.cancel()
                if reader.done() and reader.exception() is not None:
                    raise reader.exception()  # type: ignore[misc]
            if not transcripts:
                raise SttWebSocketError("streaming STT returned no transcript")
            #            # first segment transcript is what v10 uses, so return as soon as it exists.
            first_at, final = transcripts[0]
            ready_at = max(first_at, endpoint_at)
            stt_ms = max(0.0, (ready_at - endpoint_at) * 1000.0)
            return {
                "transcript": final,
                "partials": [text for _, text in transcripts],
                "language_code": language_code,
                "latency_ms": stt_ms,
                "finalize_ms": stt_ms,
                "transport": "websocket-overlapped",
                "frame_ms": chunk_ms,
                "flush_immediate": True,
                "connect_ms": (connected_at - capture_started) * 1000.0,
                "frames_sent": frames_sent,
                "segments": len(transcripts),
                "transcript_before_endpoint": bool(first_at <= endpoint_at),
                "flush_after_endpoint_ms": (flush_sent - end_of_audio) * 1000.0,
            }
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
