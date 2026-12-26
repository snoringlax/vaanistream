"""Naive sequential and VaaniStream optimized voice pipelines."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from enum import Enum
from typing import Any, AsyncIterator, Callable

import numpy as np

from vaanistream.audio import speech_pause_pcm, tone_wav_bytes
from vaanistream.chunker import ClauseChunker, split_clauses
from vaanistream.clients import SarvamClients
from vaanistream.config import LANGUAGE_TO_TTS, NAIVE_SILENCE_MS, SHORT_PAUSE_MS
from vaanistream.prism_eot import PrismEndOfTurn, heuristic_decision
from vaanistream.prompts import PROMPTS
from vaanistream.telemetry import TurnTelemetry
from vaanistream.vad import LocalVad, VadEventType

log = logging.getLogger("vaanistream.pipeline")

EventCallback = Callable[[dict[str, Any]], Any]


class PipelineMode(str, Enum):
    NAIVE = "naive"
    VAANISTREAM = "vaanistream"


def canned_reply(prompt_id: str | None, transcript: str) -> str:
    if prompt_id:
        for prompt in PROMPTS:
            if prompt["id"] == prompt_id:
                return str(prompt["reply"])
    return f"Theek hai, samajh gaya: {transcript[:80]}"


def dry_run_timings(mode: PipelineMode, index: int = 0) -> dict[str, float]:
    jitter = index * 1.7
    if mode == PipelineMode.NAIVE:
        vad_ms = float(NAIVE_SILENCE_MS)
        prism_ms = 0.0
        stt_ms = 390.0 + jitter
        llm_ttft_ms = 310.0 + jitter
        tts_ttfb_ms = 270.0 + jitter
    else:
        vad_ms = float(SHORT_PAUSE_MS)
        prism_ms = 43.0 + index * 0.4
        stt_ms = 58.0 + jitter
        llm_ttft_ms = 72.0 + jitter
        tts_ttfb_ms = 46.0 + jitter
    ttfa_ms = vad_ms + prism_ms + stt_ms + llm_ttft_ms + tts_ttfb_ms
    return {
        "vad_ms": vad_ms,
        "prism_ms": prism_ms,
        "stt_ms": stt_ms,
        "llm_ttft_ms": llm_ttft_ms,
        "tts_ttfb_ms": tts_ttfb_ms,
        "ttfa_ms": ttfa_ms,
        "total_ms": ttfa_ms + (40.0 if mode == PipelineMode.VAANISTREAM else 80.0),
    }


class VoicePipeline:
    def __init__(
        self,
        api_key: str | None = None,
        dry_run: bool = False,
        debias: bool = False,
        mode: PipelineMode | str = PipelineMode.VAANISTREAM,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.dry_run = dry_run or not self.api_key
        self.debias = debias
        self.mode = PipelineMode(mode)
        self.vad = LocalVad()
        self.prism = PrismEndOfTurn(
            api_key=self.api_key, dry_run=self.dry_run, debias=self.debias
        )
        self.clients = None if self.dry_run else SarvamClients(self.api_key)
        self._cancel = asyncio.Event()
        self._inflight: set[asyncio.Task[Any]] = set()
        self._assistant_speaking = False
        self.last_barge_in_ms: float | None = None

    def set_mode(self, mode: PipelineMode | str) -> None:
        self.mode = PipelineMode(mode)

    async def barge_in(self) -> float:
        started = time.perf_counter()
        self._cancel.set()
        self.vad.set_assistant_speaking(False)
        self._assistant_speaking = False
        tasks = [task for task in self._inflight if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_barge_in_ms = elapsed_ms
        log.info("barge-in cancelled %d task(s) in %.2f ms", len(tasks), elapsed_ms)
        return elapsed_ms

    def reset_cancel(self) -> None:
        self._cancel = asyncio.Event()
        self.last_barge_in_ms = None

    async def run_prompt_turn(
        self,
        prompt: dict[str, Any],
        index: int = 0,
        on_event: EventCallback | None = None,
    ) -> TurnTelemetry:
        pause_ms = NAIVE_SILENCE_MS if self.mode == PipelineMode.NAIVE else SHORT_PAUSE_MS + 20
        pcm = speech_pause_pcm(
            speech_ms=int(prompt.get("speech_ms") or 640),
            pause_ms=int(pause_ms),
            freq_hz=float(prompt.get("freq_hz") or 180.0),
        )
        return await self.run_turn(
            pcm=pcm,
            transcript_hint=str(prompt["text"]),
            prompt_id=str(prompt["id"]),
            language=str(prompt.get("language") or "hinglish"),
            tts_language=str(prompt.get("tts_language") or "hi-IN"),
            index=index,
            on_event=on_event,
            skip_stt=True,
        )

    async def run_turn(
        self,
        pcm: np.ndarray | bytes,
        transcript_hint: str | None = None,
        prompt_id: str | None = None,
        language: str = "hinglish",
        tts_language: str | None = None,
        index: int = 0,
        on_event: EventCallback | None = None,
        skip_stt: bool = False,
    ) -> TurnTelemetry:
        self.reset_cancel()
        self.vad.reset()
        telemetry = TurnTelemetry(
            mode=self.mode.value,
            prompt_id=prompt_id,
            dry_run=self.dry_run,
        )
        wall_started = time.perf_counter()

        async def emit(event: dict[str, Any]) -> None:
            if on_event is None:
                return
            result = on_event(event)
            if asyncio.iscoroutine(result):
                await result

        try:
            vad_started = time.perf_counter()
            events, wait_ms = self.vad.endpoint_ms(pcm, mode=self.mode.value)
            for event in events:
                await emit(
                    {
                        "type": "vad",
                        "event": event.type.value,
                        "time_ms": event.time_ms,
                    }
                )
            # Count the configured endpoint wait, not host CPU time, so naive
            # vs VaaniStream stays comparable in dry-run and live benches.
            telemetry.vad_ms = wait_ms if wait_ms else (time.perf_counter() - vad_started) * 1000.0

            if self.mode == PipelineMode.VAANISTREAM:
                partial = transcript_hint or ""
                prism = self.prism.score(partial) if partial else heuristic_decision("")
                telemetry.prism_ms = prism.latency_ms if not self.dry_run else dry_run_timings(self.mode, index)["prism_ms"]
                if self.dry_run:
                    prism.latency_ms = telemetry.prism_ms
                telemetry.prism = prism.to_dict()
                await emit({"type": "prism", **prism.to_dict()})
                language = prism.language or language
            else:
                telemetry.prism_ms = 0.0

            stt_started = time.perf_counter()
            transcript = (transcript_hint or "").strip()
            if not skip_stt and not self.dry_run and self.clients is not None:
                stt_lang = "ta-IN" if language == "tamil" else "hi-IN"
                stt = await self.clients.transcribe(pcm, language_code=stt_lang)
                transcript = stt["transcript"] or transcript
                telemetry.stt_ms = stt["latency_ms"]
            elif self.dry_run:
                telemetry.stt_ms = dry_run_timings(self.mode, index)["stt_ms"]
            else:
                telemetry.stt_ms = (time.perf_counter() - stt_started) * 1000.0
            telemetry.transcript = transcript
            await emit({"type": "transcript", "text": transcript, "partial": False})

            if self._cancel.is_set():
                raise asyncio.CancelledError

            tts_lang = tts_language or LANGUAGE_TO_TTS.get(language, "hi-IN")
            if self.mode == PipelineMode.NAIVE:
                reply, llm_ttft, tts_ttfb, audio_payload = await self._naive_reply(
                    transcript, prompt_id, tts_lang, index, emit
                )
                telemetry.clauses = [reply] if reply else []
            else:
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = await self._stream_reply(
                    transcript, prompt_id, tts_lang, index, emit
                )
                telemetry.clauses = clauses

            telemetry.reply = reply
            telemetry.llm_ttft_ms = llm_ttft
            telemetry.tts_ttfb_ms = tts_ttfb
            telemetry.ttfa_ms = (
                (telemetry.vad_ms or 0.0)
                + (telemetry.prism_ms or 0.0)
                + (telemetry.stt_ms or 0.0)
                + (llm_ttft or 0.0)
                + (tts_ttfb or 0.0)
            )
            telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
            if self.dry_run:
                simulated = dry_run_timings(self.mode, index)
                telemetry.total_ms = simulated["total_ms"]
            if audio_payload and self.mode == PipelineMode.NAIVE:
                await emit(audio_payload)
        except asyncio.CancelledError:
            telemetry.cancelled = True
            telemetry.barge_in_ms = self.last_barge_in_ms
            telemetry.errors.append("cancelled by barge-in")
            telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
            await emit({"type": "cancelled", "barge_in_ms": telemetry.barge_in_ms})
        except Exception as exc:  # noqa: BLE001
            telemetry.errors.append(str(exc))
            telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
            log.exception("turn failed")
            await emit({"type": "error", "message": str(exc)})

        await emit({"type": "telemetry", **telemetry.to_dict()})
        return telemetry

    async def _naive_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        index: int,
        emit: EventCallback,
    ) -> tuple[str, float, float, dict[str, Any] | None]:
        if self.dry_run:
            reply = canned_reply(prompt_id, transcript)
            timings = dry_run_timings(self.mode, index)
            await emit({"type": "llm_token", "text": reply})
            audio = {
                "type": "audio",
                "first": True,
                "codec": "wav",
                "data": base64.b64encode(tone_wav_bytes()).decode("ascii"),
            }
            return reply, timings["llm_ttft_ms"], timings["tts_ttfb_ms"], audio

        assert self.clients is not None
        llm_task = asyncio.create_task(self.clients.chat_complete(transcript))
        self._track(llm_task)
        llm = await llm_task
        reply = llm["text"]
        await emit({"type": "llm_token", "text": reply})
        tts_task = asyncio.create_task(self.clients.tts_full(reply, language_code=tts_lang))
        self._track(tts_task)
        tts = await tts_task
        audio = {
            "type": "audio",
            "first": True,
            "codec": tts["codec"],
            "data": tts["audio_b64"],
        }
        return reply, llm["ttft_ms"], tts["ttfb_ms"], audio

    async def _stream_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        index: int,
        emit: EventCallback,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]]:
        chunker = ClauseChunker()
        clauses: list[str] = []
        reply_parts: list[str] = []
        first_audio: dict[str, Any] | None = None
        llm_ttft: float | None = None
        tts_ttfb: float | None = None

        async def speak_clause(clause: str, first: bool) -> dict[str, Any] | None:
            nonlocal tts_ttfb
            await emit({"type": "clause", "text": clause, "first": first})
            if self.dry_run:
                timings = dry_run_timings(self.mode, index)
                if first:
                    tts_ttfb = timings["tts_ttfb_ms"]
                payload = {
                    "type": "audio",
                    "first": first,
                    "codec": "wav",
                    "data": base64.b64encode(tone_wav_bytes(180)).decode("ascii"),
                    "clause": clause,
                }
                await emit(payload)
                return payload
            assert self.clients is not None
            payload = None
            async for chunk in self.clients.tts_stream(clause, language_code=tts_lang):
                if self._cancel.is_set():
                    raise asyncio.CancelledError
                if chunk.get("first") and chunk.get("ttfb_ms") is not None and tts_ttfb is None:
                    tts_ttfb = float(chunk["ttfb_ms"])
                audio_b64 = chunk.get("audio_b64")
                raw = chunk.get("audio_bytes")
                if raw:
                    audio_b64 = base64.b64encode(raw).decode("ascii")
                if audio_b64:
                    payload = {
                        "type": "audio",
                        "first": bool(chunk.get("first") and first),
                        "codec": chunk.get("codec") or "wav",
                        "data": audio_b64,
                        "clause": clause,
                    }
                    await emit(payload)
            return payload

        self._assistant_speaking = True
        self.vad.set_assistant_speaking(True)
        try:
            if self.dry_run:
                reply = canned_reply(prompt_id, transcript)
                timings = dry_run_timings(self.mode, index)
                llm_ttft = timings["llm_ttft_ms"]
                # Stream the canned reply through the real chunker.
                pieces = _token_pieces(reply)
                for piece in pieces:
                    if self._cancel.is_set():
                        raise asyncio.CancelledError
                    await asyncio.sleep(0.012)
                    reply_parts.append(piece)
                    await emit({"type": "llm_token", "text": piece})
                    for clause in chunker.push(piece):
                        clauses.append(clause)
                        audio = await speak_clause(clause, first=first_audio is None)
                        if first_audio is None:
                            first_audio = audio
                for clause in chunker.flush():
                    clauses.append(clause)
                    audio = await speak_clause(clause, first=first_audio is None)
                    if first_audio is None:
                        first_audio = audio
                return "".join(reply_parts).strip(), llm_ttft, tts_ttfb or timings["tts_ttfb_ms"], first_audio, clauses

            assert self.clients is not None
            async for item in self.clients.chat_stream(transcript):
                if self._cancel.is_set():
                    raise asyncio.CancelledError
                token = item.get("token") or ""
                if item.get("ttft_ms") is not None and llm_ttft is None:
                    llm_ttft = float(item["ttft_ms"])
                if not token:
                    continue
                reply_parts.append(token)
                await emit({"type": "llm_token", "text": token})
                for clause in chunker.push(token):
                    clauses.append(clause)
                    audio = await speak_clause(clause, first=first_audio is None)
                    if first_audio is None:
                        first_audio = audio
            for clause in chunker.flush():
                clauses.append(clause)
                audio = await speak_clause(clause, first=first_audio is None)
                if first_audio is None:
                    first_audio = audio
            reply = "".join(reply_parts).strip()
            if not clauses and reply:
                clauses = split_clauses(reply)
            return reply, llm_ttft or 0.0, tts_ttfb or 0.0, first_audio, clauses
        finally:
            self._assistant_speaking = False
            self.vad.set_assistant_speaking(False)

    def _track(self, task: asyncio.Task[Any]) -> None:
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)


def _token_pieces(text: str) -> list[str]:
    pieces: list[str] = []
    buf = ""
    for char in text:
        buf += char
        if char.isspace() or char in ",.?!।—;:":
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)
    return pieces


async def run_barge_in_probe(pipeline: VoicePipeline) -> float:
    """Start a dry-run reply and cancel it, returning cancellation latency."""

    async def _long_turn() -> None:
        await pipeline.run_prompt_turn(PROMPTS[0], index=0)

    pipeline.reset_cancel()
    task = asyncio.create_task(_long_turn())
    pipeline._track(task)
    await asyncio.sleep(0.03)
    elapsed = await pipeline.barge_in()
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return elapsed
