# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Async Sarvam API clients for STT, chat, and TTS."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator

import httpx

from vaanistream.audio import pcm_to_wav_bytes
from vaanistream.http_pool import HttpPool, get_shared_pool
from vaanistream.config import (
    CHAT_MODEL,
    CHAT_URL_V1,
    CHAT_URL_V2,
    STT_MODEL,
    STT_URL,
    SYSTEM_PROMPT,
    V6_SYSTEM_PROMPT,
    TTS_MODEL,
    TTS_SPEAKER,
    TTS_STREAM_URL,
    TTS_URL,
)
from vaanistream.stt_realtime import RealtimeEndpointStt
from vaanistream.stt_ws import OverlappedStreamingStt, StreamingSttSocket, SttWebSocketError
from vaanistream.tts_ws import PersistentTtsSocket, TtsWebSocketError

log = logging.getLogger("vaanistream.clients")


def auth_headers(api_key: str, json_body: bool = True) -> dict[str, str]:
    headers = {
        "api-subscription-key": api_key,
        "Authorization": f"Bearer {api_key}",
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:400]
    error = payload.get("error", payload) if isinstance(payload, dict) else payload
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)[:400]
    return str(payload)[:400]


def extract_chat_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("chat response missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        text = "".join(parts).strip()
        if text:
            return text
    raise ValueError("chat response missing message content")


def extract_delta(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str):
        return content
    message = choices[0].get("message") or {}
    text = message.get("content")
    return text if isinstance(text, str) else ""


def extract_audio_b64(payload: dict[str, Any]) -> str | None:
    audios = payload.get("audios")
    if isinstance(audios, list) and audios and isinstance(audios[0], str):
        return audios[0]
    audio = payload.get("audio")
    if isinstance(audio, str) and audio:
        return audio
    return None


class SarvamClients:
    def __init__(
        self,
        api_key: str,
        timeout_s: float = 60.0,
        pool: HttpPool | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.pool = pool
        if http_client is not None:
            self.http_client = http_client
            self._owns_client = False
        elif pool is not None:
            self.http_client = pool.client
            self._owns_client = False
        else:
            self.pool = get_shared_pool(timeout_s)
            self.http_client = self.pool.client
            self._owns_client = False
        self.request_count = 0
        self.tts_socket = PersistentTtsSocket(api_key)
        self.stt_socket = StreamingSttSocket(api_key)
        self.stt_overlapped = OverlappedStreamingStt(api_key)
        self.stt_realtime = RealtimeEndpointStt(api_key)
        self.last_tts_transport = "http"
        self.last_stt_transport = "http"

    def _note(self) -> None:
        self.request_count += 1
        if self.pool is not None:
            self.pool.note_request()

    async def aclose(self) -> None:
        await self.tts_socket.aclose()
        if self._owns_client:
            await self.http_client.aclose()

    async def transcribe(
        self,
        pcm: Any,
        language_code: str = "hi-IN",
        mode: str = "codemix",
    ) -> dict[str, Any]:
        wav_bytes = pcm_to_wav_bytes(pcm)
        started = time.perf_counter()
        data = {
            "model": STT_MODEL,
            "mode": mode,
            "language_code": language_code,
        }
        files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
        self._note()
        response = await self.http_client.post(
            STT_URL,
            headers=auth_headers(self.api_key, json_body=False),
            data=data,
            files=files,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            raise RuntimeError(f"stt HTTP {response.status_code}: {_error_detail(response)}")
        payload = response.json()
        transcript = str(payload.get("transcript") or "").strip()
        return {
            "transcript": transcript,
            "language_code": payload.get("language_code") or language_code,
            "latency_ms": elapsed_ms,
            "transport": "rest",
        }

    async def transcribe_streaming(
        self,
        pcm: Any,
        language_code: str = "hi-IN",
        on_partial: Any = None,
        chunk_ms: int | None = None,
    ) -> dict[str, Any]:
        try:
            kwargs = {"language_code": language_code, "on_partial": on_partial}
            if chunk_ms is not None:
                kwargs["chunk_ms"] = chunk_ms
            result = await self.stt_socket.transcribe(pcm, **kwargs)
            self.last_stt_transport = "websocket"
            return result
        except Exception as exc:  # noqa: BLE001
            log.warning("Streaming STT failed (%s); falling back to REST", exc)
            self.last_stt_transport = "rest"
            result = await self.transcribe(pcm, language_code=language_code)
            result["transport"] = "rest"
            result["finalize_ms"] = result["latency_ms"]
            return result

    async def transcribe_overlapped(
        self,
        pcm: Any,
        language_code: str = "hi-IN",
        on_partial: Any = None,
        chunk_ms: int | None = None,
    ) -> dict[str, Any]:
        """v11: stream audio to Saaras in real time while the user speaks."""
        try:
            kwargs: dict[str, Any] = {"language_code": language_code, "on_partial": on_partial}
            if chunk_ms is not None:
                kwargs["chunk_ms"] = chunk_ms
            result = await self.stt_overlapped.transcribe(pcm, **kwargs)
            self.last_stt_transport = "websocket-overlapped"
            return result
        except Exception as exc:  # noqa: BLE001
            log.warning("Overlapped streaming STT failed (%s); falling back to burst streaming STT", exc)
            result = await self.transcribe_streaming(pcm, language_code=language_code, on_partial=on_partial, chunk_ms=chunk_ms)
            result["overlapped_fallback"] = str(exc)
            return result

    async def chat_complete(self, text: str) -> dict[str, Any]:
        body = {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.6,
            "max_tokens": 120,
        }
        last_error = "llm request failed"
        started = time.perf_counter()
        for url in (CHAT_URL_V2, CHAT_URL_V1):
            self._note()
            response = await self.http_client.post(
                url, headers=auth_headers(self.api_key), json=body
            )
            if response.status_code < 400:
                reply = extract_chat_text(response.json())
                return {
                    "text": reply,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "ttft_ms": (time.perf_counter() - started) * 1000.0,
                    "url": url,
                }
            last_error = f"llm HTTP {response.status_code} {url}: {_error_detail(response)}"
            if response.status_code not in {400, 404, 422}:
                break
        raise RuntimeError(last_error)

    async def chat_stream(
        self, text: str, system_prompt: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        body = {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.6,
            "max_tokens": 120,
            "stream": True,
        }
        started = time.perf_counter()
        first_token_ms: float | None = None
        last_error = "llm stream failed"
        for url in (CHAT_URL_V2, CHAT_URL_V1):
            try:
                self._note()
                async with self.http_client.stream(
                    "POST",
                    url,
                    headers=auth_headers(self.api_key),
                    json=body,
                ) as response:
                    if response.status_code >= 400:
                        detail = (await response.aread()).decode("utf-8", "replace")[:400]
                        last_error = f"llm stream HTTP {response.status_code} {url}: {detail}"
                        if response.status_code in {400, 404, 422}:
                            continue
                        raise RuntimeError(last_error)
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data:"):
                            data = line[5:].strip()
                        else:
                            continue
                        if data == "[DONE]":
                            break
                        try:
                            payload = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        token = extract_delta(payload)
                        if not token:
                            continue
                        now_ms = (time.perf_counter() - started) * 1000.0
                        if first_token_ms is None:
                            first_token_ms = now_ms
                        yield {
                            "token": token,
                            "ttft_ms": first_token_ms,
                            "elapsed_ms": now_ms,
                        }
                    yield {
                        "token": "",
                        "done": True,
                        "ttft_ms": first_token_ms,
                        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                    }
                    return
            except httpx.HTTPError as exc:
                last_error = f"llm stream network error {url}: {exc}"
                log.warning("%s", last_error)
        raise RuntimeError(last_error)

    async def tts_full(self, text: str, language_code: str = "hi-IN") -> dict[str, Any]:
        bodies = [
            {
                "text": text,
                "language_code": language_code,
                "model": TTS_MODEL,
                "speaker": TTS_SPEAKER,
            },
            {
                "inputs": [text],
                "target_language_code": language_code,
                "model": TTS_MODEL,
                "speaker": TTS_SPEAKER,
            },
        ]
        last_error = "tts request failed"
        started = time.perf_counter()
        for body in bodies:
            self._note()
            response = await self.http_client.post(
                TTS_URL, headers=auth_headers(self.api_key), json=body
            )
            if response.status_code >= 400:
                last_error = f"tts HTTP {response.status_code}: {_error_detail(response)}"
                if response.status_code not in {400, 404, 422}:
                    break
                continue
            audio_b64 = extract_audio_b64(response.json())
            if not audio_b64:
                last_error = "tts response missing audio payload"
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return {
                "audio_b64": audio_b64,
                "codec": "wav",
                "latency_ms": elapsed_ms,
                "ttfb_ms": elapsed_ms,
            }
        raise RuntimeError(last_error)

    async def tts_stream(
        self,
        text: str,
        language_code: str = "hi-IN",
    ) -> AsyncIterator[dict[str, Any]]:
        body = {
            "text": text,
            "language_code": language_code,
            "model": TTS_MODEL,
            "speaker": TTS_SPEAKER,
            "output_audio_codec": "wav",
            "speech_sample_rate": 16000,
        }
        started = time.perf_counter()
        first = True
        self._note()
        async with self.http_client.stream(
            "POST",
            TTS_STREAM_URL,
            headers=auth_headers(self.api_key),
            json=body,
        ) as response:
            if response.status_code >= 400:
                # Fall back to the REST TTS path used on Day 1.
                result = await self.tts_full(text, language_code=language_code)
                yield {
                    "audio_bytes": None,
                    "audio_b64": result["audio_b64"],
                    "codec": "wav",
                    "first": True,
                    "ttfb_ms": result["ttfb_ms"],
                    "done": True,
                }
                return
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                now_ms = (time.perf_counter() - started) * 1000.0
                yield {
                    "audio_bytes": chunk,
                    "codec": "wav",
                    "first": first,
                    "ttfb_ms": now_ms if first else None,
                    "done": False,
                }
                first = False
        yield {
            "audio_bytes": b"",
            "codec": "wav",
            "first": False,
            "ttfb_ms": None,
            "done": True,
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        }

    async def tts_ws_or_http(
        self,
        text: str,
        language_code: str = "hi-IN",
    ) -> AsyncIterator[dict[str, Any]]:
        produced = False
        try:
            async for chunk in self.tts_socket.synthesize(text, language_code):
                produced = True
                self.last_tts_transport = "websocket"
                yield chunk
            if produced:
                return
            raise TtsWebSocketError("tts websocket returned no audio")
        except Exception as exc:  # noqa: BLE001
            if produced:
                raise
            log.warning("TTS websocket failed (%s); falling back to HTTP stream", exc)
            await self.tts_socket.aclose()
            self.last_tts_transport = "http2" if (self.pool and self.pool.http2) else "http"
            async for chunk in self.tts_stream(text, language_code=language_code):
                chunk = dict(chunk)
                chunk["transport"] = self.last_tts_transport
                yield chunk

    async def transcribe_realtime(
        self,
        pcm: Any,
        language_code: str = "hi-IN",
        endpoint_ms: float | None = None,
        decide: Any = None,
        chunk_ms: int | None = None,
        signal_lead_ms: float = 0.0,
        commit_guard_ms: float = 0.0,
    ) -> dict[str, Any]:
        """v12: realtime Saaras socket with speech_end at the neural endpoint."""
        try:
            kwargs: dict[str, Any] = {
                "language_code": language_code,
                "endpoint_ms": endpoint_ms,
                "decide": decide,
                "signal_lead_ms": signal_lead_ms,
                "commit_guard_ms": commit_guard_ms,
            }
            if chunk_ms is not None:
                kwargs["chunk_ms"] = chunk_ms
            result = await self.stt_realtime.transcribe(pcm, **kwargs)
            self.last_stt_transport = "websocket-realtime"
            return result
        except Exception as exc:  # noqa: BLE001
            log.warning("Realtime STT failed (%s); falling back to overlapped streaming STT", exc)
            result = await self.transcribe_overlapped(pcm, language_code=language_code, chunk_ms=chunk_ms)
            result["realtime_fallback"] = str(exc)
            return result
