"""Naive sequential, VaaniStream v1 serial, and v2 speculative pipelines."""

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
from vaanistream.config import (
    LANGUAGE_TO_TTS,
    NAIVE_SILENCE_MS,
    SHORT_PAUSE_MS,
    canonical_mode,
)
from vaanistream.languages import normalize_language
from vaanistream.mock_runtime import MockSarvamRuntime, mock_stage_timings
from vaanistream.prism_eot import PrismEndOfTurn, heuristic_decision, language_code_from_prism
from vaanistream.prompts import PROMPTS
from vaanistream.telemetry import TurnTelemetry
from vaanistream.vad import LocalVad

log = logging.getLogger("vaanistream.pipeline")

EventCallback = Callable[[dict[str, Any]], Any]


class PipelineMode(str, Enum):
    NAIVE = "naive"
    VAANISTREAM = "vaanistream"
    VAANISTREAM_V1 = "vaanistream_v1"
    VAANISTREAM_V2 = "vaanistream_v2"

    @classmethod
    def parse(cls, mode: "PipelineMode | str") -> "PipelineMode":
        if isinstance(mode, cls):
            canonical = canonical_mode(mode.value)
        else:
            canonical = canonical_mode(str(mode))
        if canonical == "naive":
            return cls.NAIVE
        if canonical == "vaanistream_v2":
            return cls.VAANISTREAM_V2
        return cls.VAANISTREAM_V1


def canned_reply(prompt_id: str | None, transcript: str) -> str:
    if prompt_id:
        for prompt in PROMPTS:
            if prompt["id"] == prompt_id or prompt_id in (prompt.get("legacy_ids") or ()):
                return str(prompt["reply"])
    return f"Theek hai, samajh gaya: {transcript[:80]}"


def dry_run_timings(mode: PipelineMode | str, index: int = 0) -> dict[str, float]:
    parsed = PipelineMode.parse(mode)
    key = "naive" if parsed == PipelineMode.NAIVE else (
        "vaanistream_v2" if parsed == PipelineMode.VAANISTREAM_V2 else "vaanistream_v1"
    )
    return mock_stage_timings(key, index)


class VoicePipeline:
    def __init__(
        self,
        api_key: str | None = None,
        dry_run: bool = False,
        debias: bool = False,
        mode: PipelineMode | str = PipelineMode.VAANISTREAM_V2,
        mock: bool | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        use_mock = dry_run if mock is None else mock
        self.dry_run = bool(use_mock or not self.api_key)
        self.debias = debias
        self.mode = PipelineMode.parse(mode)
        self.vad = LocalVad()
        mock_prism_ms = None
        if self.dry_run and self.mode != PipelineMode.NAIVE:
            mock_prism_ms = mock_stage_timings(self._canonical_mode(), 0)["prism_ms"]
        self.prism = PrismEndOfTurn(
            api_key=self.api_key,
            dry_run=self.dry_run,
            debias=self.debias,
            mock_latency_ms=mock_prism_ms,
        )
        self.mock = MockSarvamRuntime() if self.dry_run else None
        self.clients = None if self.dry_run else SarvamClients(self.api_key)
        self._cancel = asyncio.Event()
        self._inflight: set[asyncio.Task[Any]] = set()
        self._assistant_speaking = False
        self.last_barge_in_ms: float | None = None
        self._expected_eot: bool | None = None
        self._turn_language: str | None = None

    def _canonical_mode(self) -> str:
        if self.mode == PipelineMode.NAIVE:
            return "naive"
        if self.mode == PipelineMode.VAANISTREAM_V2:
            return "vaanistream_v2"
        return "vaanistream_v1"

    def set_mode(self, mode: PipelineMode | str) -> None:
        self.mode = PipelineMode.parse(mode)
        if self.dry_run and self.mode != PipelineMode.NAIVE:
            self.prism.mock_latency_ms = mock_stage_timings(self._canonical_mode(), 0)["prism_ms"]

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
        language = str(prompt.get("language") or "hi-IN")
        return await self.run_turn(
            pcm=pcm,
            transcript_hint=str(prompt["text"]),
            prompt_id=str(prompt["id"]),
            language=language,
            tts_language=str(prompt.get("tts_language") or language),
            index=index,
            on_event=on_event,
            skip_stt=True,
            kind=str(prompt.get("kind") or ("eot" if prompt.get("eot", True) else "hesitation")),
            expected_eot=bool(prompt.get("eot", True)),
        )

    async def run_turn(
        self,
        pcm: np.ndarray | bytes,
        transcript_hint: str | None = None,
        prompt_id: str | None = None,
        language: str = "hi-IN",
        tts_language: str | None = None,
        index: int = 0,
        on_event: EventCallback | None = None,
        skip_stt: bool = False,
        kind: str | None = None,
        expected_eot: bool | None = None,
    ) -> TurnTelemetry:
        self.reset_cancel()
        self.vad.reset()
        telemetry = TurnTelemetry(
            mode=self._canonical_mode(),
            prompt_id=prompt_id,
            dry_run=self.dry_run,
            language=normalize_language(language),
            kind=kind,
        )
        self._expected_eot = expected_eot
        self._turn_language = normalize_language(language)
        wall_started = time.perf_counter()

        async def emit(event: dict[str, Any]) -> None:
            if on_event is None:
                return
            result = on_event(event)
            if asyncio.iscoroutine(result):
                await result

        try:
            vad_started = time.perf_counter()
            vad_mode = "naive" if self.mode == PipelineMode.NAIVE else "vaanistream"
            events, wait_ms = self.vad.endpoint_ms(pcm, mode=vad_mode)
            for event in events:
                await emit(
                    {
                        "type": "vad",
                        "event": event.type.value,
                        "time_ms": event.time_ms,
                    }
                )
            telemetry.vad_ms = wait_ms if wait_ms else (time.perf_counter() - vad_started) * 1000.0
            if self.dry_run:
                telemetry.vad_ms = dry_run_timings(self.mode, index)["vad_ms"]

            stt_started = time.perf_counter()
            transcript = (transcript_hint or "").strip()
            stt_lang = normalize_language(language)
            if not skip_stt and not self.dry_run and self.clients is not None:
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

            tts_lang = tts_language or LANGUAGE_TO_TTS.get(language, stt_lang)
            tts_lang = LANGUAGE_TO_TTS.get(tts_lang, tts_lang)

            if self.mode == PipelineMode.NAIVE:
                telemetry.prism_ms = 0.0
                telemetry.prism_overlap_ms = 0.0
                telemetry.eot_confirmed = True
                reply, llm_ttft, tts_ttfb, audio_payload = await self._naive_reply(
                    transcript, prompt_id, tts_lang, index, emit
                )
                telemetry.clauses = [reply] if reply else []
            elif self.mode == PipelineMode.VAANISTREAM_V2:
                result = await self._speculative_reply(
                    transcript, prompt_id, tts_lang, language, index, emit, telemetry
                )
                if result is None:
                    telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
                    if self.dry_run:
                        telemetry.total_ms = dry_run_timings(self.mode, index)["prism_ms"]
                    await emit({"type": "telemetry", **telemetry.to_dict()})
                    return telemetry
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = result
                telemetry.clauses = clauses
            else:
                result = await self._serial_v1_reply(
                    transcript, prompt_id, tts_lang, language, index, emit, telemetry
                )
                if result is None:
                    telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
                    await emit({"type": "telemetry", **telemetry.to_dict()})
                    return telemetry
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = result
                telemetry.clauses = clauses

            telemetry.reply = reply
            telemetry.llm_ttft_ms = llm_ttft
            telemetry.tts_ttfb_ms = tts_ttfb
            telemetry.ttfa_ms = self._ttfa(telemetry)
            telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
            if self.dry_run and telemetry.eot_confirmed:
                simulated = dry_run_timings(self.mode, index)
                telemetry.total_ms = simulated["total_ms"]
                telemetry.ttfa_ms = simulated["ttfa_ms"]
                telemetry.prism_overlap_ms = simulated["prism_overlap_ms"]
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

    def _ttfa(self, telemetry: TurnTelemetry) -> float:
        vad = telemetry.vad_ms or 0.0
        stt = telemetry.stt_ms or 0.0
        prism = telemetry.prism_ms or 0.0
        llm = telemetry.llm_ttft_ms or 0.0
        tts = telemetry.tts_ttfb_ms or 0.0
        if self.mode == PipelineMode.VAANISTREAM_V2:
            telemetry.prism_overlap_ms = min(prism, llm)
            return vad + stt + max(prism, llm) + tts
        telemetry.prism_overlap_ms = 0.0
        return vad + prism + stt + llm + tts

    async def _score_prism(self, transcript: str, index: int) -> Any:
        if self.dry_run:
            await asyncio.sleep(0.04)
            prism = heuristic_decision(transcript) if transcript else heuristic_decision("")
            if self._expected_eot is True:
                prism.end_of_turn = max(prism.end_of_turn, 0.88)
                prism.complete = True
            elif self._expected_eot is False:
                prism.end_of_turn = min(prism.end_of_turn, 0.22)
                prism.complete = False
            prism.latency_ms = dry_run_timings(self.mode, index)["prism_ms"]
            prism.language = self._turn_language
            return prism
        return await self.prism.score_async(transcript)

    async def _serial_v1_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        language: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]] | None:
        prism = await self._score_prism(transcript, index)
        telemetry.prism_ms = prism.latency_ms
        telemetry.prism = prism.to_dict()
        telemetry.eot_confirmed = bool(prism.complete)
        await emit({"type": "prism", **prism.to_dict()})
        telemetry.language = self._turn_language or language_code_from_prism(
            prism.language, normalize_language(language)
        )
        if not prism.complete:
            telemetry.cancelled = True
            telemetry.errors.append("prism rejected end-of-turn")
            await emit({"type": "eot_reject", "mode": telemetry.mode, "end_of_turn": prism.end_of_turn})
            return None
        return await self._stream_reply(
            transcript, prompt_id, tts_lang, index, emit, pipeline_tts=False
        )

    async def _speculative_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        language: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]] | None:
        telemetry.speculative = True
        buffer: list[dict[str, Any]] = []
        llm_ttft: float | None = None
        stream_done = asyncio.Event()
        stream_error: list[BaseException] = []

        async def pump() -> None:
            nonlocal llm_ttft
            try:
                async for item in self._llm_stream(transcript, prompt_id, index):
                    if self._cancel.is_set():
                        raise asyncio.CancelledError
                    token = item.get("token") or ""
                    if item.get("ttft_ms") is not None and llm_ttft is None:
                        llm_ttft = float(item["ttft_ms"])
                    if token:
                        buffer.append(item)
                        telemetry.buffered_tokens = len(buffer)
                        await emit({"type": "llm_token_buffered", "text": token, "n": len(buffer)})
                    if item.get("done"):
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                stream_error.append(exc)
            finally:
                stream_done.set()

        prism_task = asyncio.create_task(self._score_prism(transcript, index))
        pump_task = asyncio.create_task(pump())
        self._track(prism_task)
        self._track(pump_task)
        await emit({"type": "speculative_start", "mode": "vaanistream_v2"})

        prism = await prism_task
        telemetry.prism_ms = prism.latency_ms
        telemetry.prism = prism.to_dict()
        telemetry.eot_confirmed = bool(prism.complete)
        telemetry.language = self._turn_language or language_code_from_prism(
            prism.language, normalize_language(language)
        )
        await emit({"type": "prism", **prism.to_dict()})

        if not prism.complete:
            pump_task.cancel()
            await asyncio.gather(pump_task, return_exceptions=True)
            wasted = len(buffer)
            telemetry.speculative_cancels = 1
            telemetry.wasted_tokens = wasted
            telemetry.cancelled = True
            telemetry.llm_ttft_ms = llm_ttft
            telemetry.errors.append("prism rejected end-of-turn; speculative LLM cancelled")
            await emit(
                {
                    "type": "speculative_cancel",
                    "wasted_tokens": wasted,
                    "buffered_tokens": wasted,
                    "end_of_turn": prism.end_of_turn,
                }
            )
            return None

        await emit({"type": "speculative_confirm", "buffered_tokens": len(buffer)})
        return await self._flush_speculative(
            transcript,
            prompt_id,
            tts_lang,
            index,
            emit,
            buffer,
            pump_task,
            stream_done,
            stream_error,
            llm_ttft,
        )

    async def _flush_speculative(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        index: int,
        emit: EventCallback,
        buffer: list[dict[str, Any]],
        pump_task: asyncio.Task[Any],
        stream_done: asyncio.Event,
        stream_error: list[BaseException],
        llm_ttft: float | None,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]]:
        chunker = ClauseChunker()
        clauses: list[str] = []
        reply_parts: list[str] = []
        first_audio: dict[str, Any] | None = None
        tts_ttfb: float | None = None
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def speak_clause(clause: str, first: bool) -> dict[str, Any] | None:
            nonlocal tts_ttfb
            await emit({"type": "clause", "text": clause, "first": first})
            payload = None
            async for chunk in self._tts_stream(clause, tts_lang, index, first):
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

        async def tts_worker() -> None:
            nonlocal first_audio
            pending: asyncio.Task[Any] | None = None
            pending_clause: str | None = None
            first = True
            while True:
                clause = await tts_queue.get()
                if clause is None:
                    if pending is not None:
                        audio = await pending
                        if first_audio is None:
                            first_audio = audio
                    break
                # Prefetch this clause while the previous clause audio is still in flight.
                next_task = asyncio.create_task(speak_clause(clause, first=first and first_audio is None))
                self._track(next_task)
                if pending is not None:
                    audio = await pending
                    if first_audio is None:
                        first_audio = audio
                pending = next_task
                pending_clause = clause
                first = False
            _ = pending_clause

        self._assistant_speaking = True
        self.vad.set_assistant_speaking(True)
        worker = asyncio.create_task(tts_worker())
        self._track(worker)
        try:
            flushed = 0
            while True:
                while flushed < len(buffer):
                    item = buffer[flushed]
                    flushed += 1
                    token = item.get("token") or ""
                    if item.get("ttft_ms") is not None and llm_ttft is None:
                        llm_ttft = float(item["ttft_ms"])
                    if not token:
                        continue
                    reply_parts.append(token)
                    await emit({"type": "llm_token", "text": token})
                    for clause in chunker.push(token):
                        clauses.append(clause)
                        await tts_queue.put(clause)
                if stream_done.is_set() and flushed >= len(buffer):
                    break
                await asyncio.sleep(0.004)
            if stream_error:
                raise stream_error[0]
            if not pump_task.done():
                await pump_task
            for clause in chunker.flush():
                clauses.append(clause)
                await tts_queue.put(clause)
            await tts_queue.put(None)
            await worker
            reply = "".join(reply_parts).strip()
            if not clauses and reply:
                clauses = split_clauses(reply)
            timings = dry_run_timings(self.mode, index) if self.dry_run else None
            return (
                reply,
                llm_ttft or (timings["llm_ttft_ms"] if timings else 0.0),
                tts_ttfb or (timings["tts_ttfb_ms"] if timings else 0.0),
                first_audio,
                clauses,
            )
        finally:
            self._assistant_speaking = False
            self.vad.set_assistant_speaking(False)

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
        pipeline_tts: bool = False,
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
            payload = None
            async for chunk in self._tts_stream(clause, tts_lang, index, first):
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
            async for item in self._llm_stream(transcript, prompt_id, index):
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
            timings = dry_run_timings(self.mode, index) if self.dry_run else None
            return (
                reply,
                llm_ttft or (timings["llm_ttft_ms"] if timings else 0.0),
                tts_ttfb or (timings["tts_ttfb_ms"] if timings else 0.0),
                first_audio,
                clauses,
            )
        finally:
            self._assistant_speaking = False
            self.vad.set_assistant_speaking(False)

    async def _llm_stream(
        self, transcript: str, prompt_id: str | None, index: int
    ) -> AsyncIterator[dict[str, Any]]:
        reply = canned_reply(prompt_id, transcript)
        if self.dry_run:
            assert self.mock is not None
            async for item in self.mock.chat_stream(transcript, reply=reply):
                yield item
            return
        assert self.clients is not None
        async for item in self.clients.chat_stream(transcript):
            yield item

    async def _tts_stream(
        self, clause: str, tts_lang: str, index: int, first: bool
    ) -> AsyncIterator[dict[str, Any]]:
        if self.dry_run:
            assert self.mock is not None
            async for chunk in self.mock.tts_stream(clause, language_code=tts_lang):
                if chunk.get("first"):
                    chunk = dict(chunk)
                    chunk["ttfb_ms"] = dry_run_timings(self.mode, index)["tts_ttfb_ms"]
                yield chunk
            return
        assert self.clients is not None
        async for chunk in self.clients.tts_stream(clause, language_code=tts_lang):
            yield chunk

    def _track(self, task: asyncio.Task[Any]) -> None:
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)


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
