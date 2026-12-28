"""Naive sequential and VaaniStream v1-v8 voice pipelines."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from enum import Enum
from typing import Any, AsyncIterator, Callable

import numpy as np

from vaanistream.audio import speech_pause_pcm, tone_wav_bytes
from vaanistream.chunker import AdaptiveChunker, ClauseChunker, MicroChunker, split_clauses
from vaanistream.eot_fastpath import score_eot_fastpath
from vaanistream.clients import SarvamClients
from vaanistream.config import (
    LANGUAGE_TO_TTS,
    NAIVE_SILENCE_MS,
    PREFILL_LEAD_MS,
    SHORT_PAUSE_MS,
    STT_FRAME_MS,
    V6_SYSTEM_PROMPT,
    canonical_mode,
)
from vaanistream.http_pool import HttpPool, get_shared_pool
from vaanistream.languages import normalize_language
from vaanistream.mock_runtime import MockSarvamRuntime, mock_stage_timings
from vaanistream.prefix_guard import prefix_holds, stable_partial
from vaanistream.stability_gate import StabilityGate
from vaanistream.asr_normalize import normalize_asr_transcript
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
    VAANISTREAM_V3 = "vaanistream_v3"
    VAANISTREAM_V4 = "vaanistream_v4"
    VAANISTREAM_V5 = "vaanistream_v5"
    VAANISTREAM_V6 = "vaanistream_v6"
    VAANISTREAM_V7 = "vaanistream_v7"
    VAANISTREAM_V8 = "vaanistream_v8"

    @classmethod
    def parse(cls, mode: "PipelineMode | str") -> "PipelineMode":
        if isinstance(mode, cls):
            canonical = canonical_mode(mode.value)
        else:
            canonical = canonical_mode(str(mode))
        if canonical == "naive":
            return cls.NAIVE
        if canonical == "vaanistream_v8":
            return cls.VAANISTREAM_V8
        if canonical == "vaanistream_v7":
            return cls.VAANISTREAM_V7
        if canonical == "vaanistream_v6":
            return cls.VAANISTREAM_V6
        if canonical == "vaanistream_v5":
            return cls.VAANISTREAM_V5
        if canonical == "vaanistream_v4":
            return cls.VAANISTREAM_V4
        if canonical == "vaanistream_v3":
            return cls.VAANISTREAM_V3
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
    if parsed == PipelineMode.NAIVE:
        key = "naive"
    elif parsed == PipelineMode.VAANISTREAM_V8:
        key = "vaanistream_v8"
    elif parsed == PipelineMode.VAANISTREAM_V7:
        key = "vaanistream_v7"
    elif parsed == PipelineMode.VAANISTREAM_V6:
        key = "vaanistream_v6"
    elif parsed == PipelineMode.VAANISTREAM_V5:
        key = "vaanistream_v5"
    elif parsed == PipelineMode.VAANISTREAM_V4:
        key = "vaanistream_v4"
    elif parsed == PipelineMode.VAANISTREAM_V3:
        key = "vaanistream_v3"
    elif parsed == PipelineMode.VAANISTREAM_V2:
        key = "vaanistream_v2"
    else:
        key = "vaanistream_v1"
    return mock_stage_timings(key, index)


class VoicePipeline:
    def __init__(
        self,
        api_key: str | None = None,
        dry_run: bool = False,
        debias: bool = False,
        mode: PipelineMode | str = PipelineMode.VAANISTREAM_V8,
        mock: bool | None = None,
        pool: HttpPool | None = None,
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
        self.pool = None if self.dry_run else (pool or get_shared_pool())
        self.prism = PrismEndOfTurn(
            api_key=self.api_key,
            dry_run=self.dry_run,
            debias=self.debias,
            mock_latency_ms=mock_prism_ms,
            http_client=None if self.pool is None else self.pool.client,
        )
        self.mock = MockSarvamRuntime() if self.dry_run else None
        self.clients = None if self.dry_run else SarvamClients(self.api_key, pool=self.pool)
        self._cancel = asyncio.Event()
        self._inflight: set[asyncio.Task[Any]] = set()
        self._assistant_speaking = False
        self.last_barge_in_ms: float | None = None
        self.last_cancelled_tasks = 0
        self._expected_eot: bool | None = None
        self._turn_language: str | None = None
        self._gated_audio: list[dict[str, Any]] = []
        self._playback_gate_open = True
        self._stability_gate: StabilityGate | None = None

    def _canonical_mode(self) -> str:
        if self.mode == PipelineMode.NAIVE:
            return "naive"
        if self.mode == PipelineMode.VAANISTREAM_V8:
            return "vaanistream_v8"
        if self.mode == PipelineMode.VAANISTREAM_V7:
            return "vaanistream_v7"
        if self.mode == PipelineMode.VAANISTREAM_V6:
            return "vaanistream_v6"
        if self.mode == PipelineMode.VAANISTREAM_V5:
            return "vaanistream_v5"
        if self.mode == PipelineMode.VAANISTREAM_V4:
            return "vaanistream_v4"
        if self.mode == PipelineMode.VAANISTREAM_V3:
            return "vaanistream_v3"
        if self.mode == PipelineMode.VAANISTREAM_V2:
            return "vaanistream_v2"
        return "vaanistream_v1"

    async def aclose(self) -> None:
        if any(not task.done() for task in self._inflight):
            await self.barge_in()
        if self.clients is not None:
            await self.clients.aclose()

    def set_mode(self, mode: PipelineMode | str) -> None:
        self.mode = PipelineMode.parse(mode)
        if self.dry_run and self.mode != PipelineMode.NAIVE:
            self.prism.mock_latency_ms = mock_stage_timings(self._canonical_mode(), 0)["prism_ms"]

    async def barge_in(self) -> float:
        started = time.perf_counter()
        self._cancel.set()
        self.vad.set_assistant_speaking(False)
        self._assistant_speaking = False
        self._playback_gate_open = False
        self._gated_audio.clear()
        tasks = [task for task in self._inflight if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        leaked = [task for task in self._inflight if not task.done()]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_barge_in_ms = elapsed_ms
        self.last_cancelled_tasks = len(tasks)
        log.info(
            "barge-in cancelled %d task(s) in %.2f ms, leaked=%d",
            len(tasks),
            elapsed_ms,
            len(leaked),
        )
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
        self._playback_gate_open = True
        self._gated_audio = []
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
            tts_lang_early = tts_language or LANGUAGE_TO_TTS.get(language, normalize_language(language))
            tts_lang_early = LANGUAGE_TO_TTS.get(tts_lang_early, tts_lang_early)
            self._v6_prefill_task = None
            self._v6_partial = None
            self._v6_final_ready = asyncio.get_running_loop().create_future()
            self._stability_gate = StabilityGate() if self.mode == PipelineMode.VAANISTREAM_V8 else None
            if self._stability_gate is not None:
                telemetry.tts_stability_gated = True
                hint = (transcript_hint or "").strip()
                if hint and (self.dry_run or skip_stt):
                    now_ms = time.perf_counter() * 1000.0
                    if expected_eot is False:
                        # Hesitation partials keep a trailing filler, so TTS stays gated.
                        self._stability_gate.observe(hint, now_ms)
                        self._stability_gate.observe(hint, now_ms + 10.0)
                    else:
                        prefix = stable_partial(hint)
                        self._stability_gate.observe(prefix, now_ms)
                        self._stability_gate.observe(prefix, now_ms + 10.0)
                    telemetry.stability_reason = self._stability_gate.reason
            if self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8} and (transcript_hint or "").strip():
                self._v6_partial = stable_partial(transcript_hint or "")
                telemetry.speculative_prefix = self._v6_partial
                telemetry.prefill_lead_ms = float(PREFILL_LEAD_MS)
                await emit(
                    {
                        "type": "presilence_prefill",
                        "partial": self._v6_partial,
                        "lead_ms": PREFILL_LEAD_MS,
                    }
                )
                self._v6_prefill_task = asyncio.create_task(
                    self._speculative_v3_reply(
                        self._v6_partial,
                        prompt_id,
                        tts_lang_early,
                        language,
                        index,
                        emit,
                        telemetry,
                        adaptive=True,
                    )
                )
                self._track(self._v6_prefill_task)

            vad_started = time.perf_counter()
            if self.mode == PipelineMode.NAIVE:
                vad_mode = "naive"
            elif self.mode in {PipelineMode.VAANISTREAM_V5, PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
                vad_mode = "vaanistream_v5"
            else:
                vad_mode = "vaanistream"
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
                if self.mode in {PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
                    async def _partial(text: str) -> None:
                        if self._stability_gate is not None:
                            self._stability_gate.observe(text, time.perf_counter() * 1000.0)
                            telemetry.stability_reason = self._stability_gate.reason
                            await emit(
                                {
                                    "type": "stability_gate",
                                    "opened": self._stability_gate.opened,
                                    "reason": self._stability_gate.reason,
                                    "partial": text,
                                }
                            )
                        await emit({"type": "stt_partial", "text": text, "transport": "websocket"})

                    frame_ms = STT_FRAME_MS if self.mode == PipelineMode.VAANISTREAM_V8 else 100
                    stt = await self.clients.transcribe_streaming(
                        pcm,
                        language_code=stt_lang,
                        on_partial=_partial,
                        chunk_ms=frame_ms,
                    )
                    telemetry.stt_frame_ms = int(stt.get("frame_ms") or frame_ms)
                    telemetry.stt_transport = str(stt.get("transport") or "websocket")
                else:
                    stt = await self.clients.transcribe(pcm, language_code=stt_lang)
                    telemetry.stt_transport = str(stt.get("transport") or "rest")
                transcript = stt["transcript"] or transcript
                telemetry.stt_ms = float(stt.get("finalize_ms") or stt["latency_ms"])
            elif self.dry_run:
                telemetry.stt_ms = dry_run_timings(self.mode, index)["stt_ms"]
                if self.mode in {PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
                    telemetry.stt_transport = "websocket"
                    if self.mode == PipelineMode.VAANISTREAM_V8:
                        telemetry.stt_frame_ms = 40
                    if transcript:
                        await emit({"type": "stt_partial", "text": transcript, "transport": "websocket"})
                if not skip_stt and self.mock is not None:
                    stt = await self.mock.transcribe(pcm, language_code=stt_lang)
                    if stt.get("transcript"):
                        transcript = str(stt["transcript"]).strip()
                        telemetry.stt_ms = float(stt.get("latency_ms") or telemetry.stt_ms)
            else:
                telemetry.stt_ms = (time.perf_counter() - stt_started) * 1000.0
            transcript = normalize_asr_transcript(transcript) or transcript
            telemetry.transcript = transcript
            if self._stability_gate is not None and transcript:
                now_ms = time.perf_counter() * 1000.0
                self._stability_gate.observe(transcript, now_ms)
                self._stability_gate.observe(transcript, now_ms + 1.0)
                telemetry.stability_reason = self._stability_gate.reason
                await emit(
                    {
                        "type": "stability_gate",
                        "opened": self._stability_gate.opened,
                        "reason": self._stability_gate.reason,
                        "partial": transcript,
                    }
                )
            if self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8} and not self._v6_final_ready.done():
                self._v6_final_ready.set_result(transcript)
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
            elif self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
                result = await self._v6_reply(
                    transcript,
                    prompt_id,
                    tts_lang,
                    language,
                    index,
                    emit,
                    telemetry,
                    partial_hint=transcript_hint,
                )
                if result is None:
                    telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
                    if self.dry_run:
                        telemetry.total_ms = dry_run_timings(self.mode, index)["prism_ms"]
                    await emit({"type": "telemetry", **telemetry.to_dict()})
                    return telemetry
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = result
                telemetry.clauses = clauses
            elif self.mode == PipelineMode.VAANISTREAM_V5:
                telemetry.prism_called = True
                result = await self._speculative_v3_reply(
                    transcript,
                    prompt_id,
                    tts_lang,
                    language,
                    index,
                    emit,
                    telemetry,
                    adaptive=True,
                )
                if result is None:
                    telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
                    if self.dry_run:
                        telemetry.total_ms = dry_run_timings(self.mode, index)["prism_ms"]
                    await emit({"type": "telemetry", **telemetry.to_dict()})
                    return telemetry
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = result
                telemetry.clauses = clauses
            elif self.mode == PipelineMode.VAANISTREAM_V4:
                result = await self._v4_reply(
                    transcript, prompt_id, tts_lang, language, index, emit, telemetry
                )
                if result is None:
                    telemetry.total_ms = (time.perf_counter() - wall_started) * 1000.0
                    if self.dry_run:
                        telemetry.total_ms = dry_run_timings(self.mode, index).get(
                            "prism_ms", 1.2
                        ) or 1.2
                    await emit({"type": "telemetry", **telemetry.to_dict()})
                    return telemetry
                reply, llm_ttft, tts_ttfb, audio_payload, clauses = result
                telemetry.clauses = clauses
            elif self.mode == PipelineMode.VAANISTREAM_V3:
                result = await self._speculative_v3_reply(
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
                telemetry.tts_wait_after_eot_ms = simulated.get("tts_wait_after_eot_ms")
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
        if self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
            telemetry.prism_overlap_ms = min(prism, llm + float(PREFILL_LEAD_MS))
            remaining_llm = max(0.0, llm - float(PREFILL_LEAD_MS))
            tts_ready = remaining_llm + tts
            telemetry.tts_wait_after_eot_ms = max(0.0, tts_ready - prism)
            telemetry.prefill_lead_ms = float(PREFILL_LEAD_MS)
            return vad + stt + max(prism, tts_ready)
        if self.mode == PipelineMode.VAANISTREAM_V5:
            telemetry.prism_overlap_ms = min(prism, llm)
            tts_ready = llm + tts
            telemetry.tts_wait_after_eot_ms = max(0.0, tts_ready - prism)
            return vad + stt + max(prism, tts_ready)
        if self.mode == PipelineMode.VAANISTREAM_V4:
            local_ms = 1.2
            if telemetry.fast_path:
                telemetry.prism_overlap_ms = 0.0
                telemetry.tts_wait_after_eot_ms = tts
                return vad + stt + local_ms + llm + tts
            telemetry.prism_overlap_ms = min(prism, llm)
            tts_ready = llm + tts
            telemetry.tts_wait_after_eot_ms = max(0.0, tts_ready - prism)
            return vad + stt + max(prism, tts_ready)
        if self.mode == PipelineMode.VAANISTREAM_V3:
            telemetry.prism_overlap_ms = min(prism, llm)
            first_clause_ms = llm
            tts_ready = first_clause_ms + tts
            telemetry.tts_wait_after_eot_ms = max(0.0, tts_ready - prism)
            return vad + stt + max(prism, tts_ready)
        if self.mode == PipelineMode.VAANISTREAM_V2:
            telemetry.prism_overlap_ms = min(prism, llm)
            telemetry.tts_wait_after_eot_ms = tts
            return vad + stt + max(prism, llm) + tts
        telemetry.prism_overlap_ms = 0.0
        telemetry.tts_wait_after_eot_ms = tts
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

    async def _v6_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        language: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
        partial_hint: str | None = None,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]] | None:
        telemetry.prism_called = True
        partial = self._v6_partial or stable_partial(partial_hint or transcript)
        telemetry.speculative_prefix = partial
        task = self._v6_prefill_task
        drifted = bool(partial) and not prefix_holds(partial, transcript)
        if drifted:
            telemetry.prefix_drift_cancels = 1
            telemetry.speculative_cancels += 1
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            elif task is not None and task.done() and not task.cancelled():
                # The speculative stream finished on a drifted prefix; discard it.
                try:
                    stale = task.result()
                    if stale is not None:
                        telemetry.wasted_tokens += max(1, len((stale[0] or "").split()))
                        telemetry.wasted_tts_chars += len(stale[0] or "")
                except Exception:  # noqa: BLE001
                    pass
            self._gated_audio.clear()
            self._playback_gate_open = False
            await emit(
                {
                    "type": "prefix_drift",
                    "partial": partial,
                    "final": transcript,
                    "prefix_drift_cancels": telemetry.prefix_drift_cancels,
                }
            )
            task = None
        if task is None:
            return await self._speculative_v3_reply(
                transcript,
                prompt_id,
                tts_lang,
                language,
                index,
                emit,
                telemetry,
                adaptive=True,
            )
        return await task

    async def _v4_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        language: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]] | None:
        local = score_eot_fastpath(
            transcript,
            pause_ms=float(telemetry.vad_ms or SHORT_PAUSE_MS),
            language=language,
            energy_drop=True,
        )
        telemetry.local_eot = local.to_dict()
        await emit({"type": "local_eot", **local.to_dict()})

        if local.fast_path:
            telemetry.fast_path = True
            telemetry.prism_called = False
            telemetry.prism_calls_saved = 1
            telemetry.prism_ms = 0.0
            telemetry.eot_confirmed = True
            telemetry.speculative = False
            # A hesitation fixture must never take this path.
            if self._expected_eot is False:
                telemetry.false_early_commit = True
            await emit({"type": "fast_path", "reason": local.reason, "confidence": local.confidence})
            return await self._fast_micro_reply(
                transcript, prompt_id, tts_lang, index, emit, telemetry
            )

        telemetry.fast_path = False
        telemetry.prism_called = True
        telemetry.prism_calls_saved = 0
        await emit({"type": "prism_route", "reason": local.reason})
        return await self._speculative_v3_reply(
            transcript,
            prompt_id,
            tts_lang,
            language,
            index,
            emit,
            telemetry,
            micro=True,
        )

    async def _fast_micro_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]]:
        chunker = MicroChunker()
        chunks: list[str] = []
        reply_parts: list[str] = []
        first_audio: dict[str, Any] | None = None
        llm_ttft: float | None = None
        tts_ttfb: float | None = None
        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def speak_chunk(chunk: str, first: bool) -> dict[str, Any] | None:
            nonlocal tts_ttfb
            await emit({"type": "micro_chunk", "text": chunk, "first": first})
            payload = None
            async for item in self._tts_stream(chunk, tts_lang, index, first):
                if self._cancel.is_set():
                    raise asyncio.CancelledError
                if item.get("first") and item.get("ttfb_ms") is not None and tts_ttfb is None:
                    tts_ttfb = float(item["ttfb_ms"])
                    if self.dry_run:
                        tts_ttfb = dry_run_timings(self.mode, index)["tts_ttfb_ms"]
                audio_b64 = item.get("audio_b64")
                raw = item.get("audio_bytes")
                if raw:
                    audio_b64 = base64.b64encode(raw).decode("ascii")
                if audio_b64:
                    payload = {
                        "type": "audio",
                        "first": bool(item.get("first") and first),
                        "codec": item.get("codec") or "wav",
                        "data": audio_b64,
                        "clause": chunk,
                    }
                    await emit(payload)
            return payload

        async def worker() -> None:
            nonlocal first_audio
            pending: asyncio.Task[Any] | None = None
            first = True
            while True:
                chunk = await tts_queue.get()
                if chunk is None:
                    if pending is not None:
                        audio = await pending
                        if first_audio is None:
                            first_audio = audio
                    break
                next_task = asyncio.create_task(speak_chunk(chunk, first=first and first_audio is None))
                self._track(next_task)
                if pending is not None:
                    audio = await pending
                    if first_audio is None:
                        first_audio = audio
                pending = next_task
                first = False

        self._assistant_speaking = True
        self.vad.set_assistant_speaking(True)
        play = asyncio.create_task(worker())
        self._track(play)
        try:
            async for item in self._llm_stream(transcript, prompt_id, index):
                if self._cancel.is_set():
                    raise asyncio.CancelledError
                token = item.get("token") or ""
                if item.get("ttft_ms") is not None and llm_ttft is None:
                    llm_ttft = float(item["ttft_ms"])
                    if self.dry_run:
                        llm_ttft = dry_run_timings(self.mode, index)["llm_ttft_ms"]
                if not token:
                    continue
                reply_parts.append(token)
                await emit({"type": "llm_token", "text": token})
                for chunk in chunker.push(token):
                    chunks.append(chunk)
                    telemetry.micro_chunks = list(chunks)
                    await tts_queue.put(chunk)
            for chunk in chunker.flush():
                chunks.append(chunk)
                telemetry.micro_chunks = list(chunks)
                await tts_queue.put(chunk)
            await tts_queue.put(None)
            await play
            reply = "".join(reply_parts).strip()
            timings = dry_run_timings(self.mode, index) if self.dry_run else None
            return (
                reply,
                (timings["llm_ttft_ms"] if timings else (llm_ttft or 0.0)),
                (timings["tts_ttfb_ms"] if timings else (tts_ttfb or 0.0)),
                first_audio,
                chunks,
            )
        finally:
            self._assistant_speaking = False
            self.vad.set_assistant_speaking(False)

    async def _speculative_v3_reply(
        self,
        transcript: str,
        prompt_id: str | None,
        tts_lang: str,
        language: str,
        index: int,
        emit: EventCallback,
        telemetry: TurnTelemetry,
        micro: bool = False,
        adaptive: bool = False,
    ) -> tuple[str, float, float, dict[str, Any] | None, list[str]] | None:
        telemetry.speculative = True
        self._playback_gate_open = False
        self._gated_audio = []
        buffer: list[dict[str, Any]] = []
        reply_parts: list[str] = []
        clauses: list[str] = []
        if adaptive:
            chunker: ClauseChunker | MicroChunker | AdaptiveChunker = AdaptiveChunker()
        elif micro:
            chunker = MicroChunker()
        else:
            chunker = ClauseChunker()
        llm_ttft: float | None = None
        tts_ttfb: float | None = None
        first_audio: dict[str, Any] | None = None
        stream_done = asyncio.Event()
        stream_error: list[BaseException] = []
        tts_tasks: list[asyncio.Task[Any]] = []
        synthesized_chars = 0
        gated_chunks = 0
        use_stability = self.mode == PipelineMode.VAANISTREAM_V8
        pending_tts: list[tuple[str, bool]] = []
        if use_stability:
            telemetry.tts_stability_gated = True
            if self._stability_gate is None:
                self._stability_gate = StabilityGate()

        def gate_open() -> bool:
            if not use_stability:
                return True
            gate = self._stability_gate
            return bool(gate and gate.opened)

        async def synth_clause(clause: str, first: bool) -> dict[str, Any] | None:
            nonlocal tts_ttfb, first_audio, synthesized_chars, gated_chunks
            synthesized_chars += len(clause)
            await emit({"type": "speculative_tts_start", "clause": clause, "gated": not self._playback_gate_open})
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
                if not audio_b64:
                    continue
                payload = {
                    "type": "audio",
                    "first": bool(chunk.get("first") and first),
                    "codec": chunk.get("codec") or "wav",
                    "data": audio_b64,
                    "clause": clause,
                    "gated": not self._playback_gate_open,
                }
                if self._playback_gate_open:
                    await emit(payload)
                    if first_audio is None:
                        first_audio = payload
                else:
                    self._gated_audio.append(payload)
                    gated_chunks += 1
                    telemetry.gated_audio_chunks = gated_chunks
            return payload

        async def start_synth(clause: str, first: bool) -> None:
            if use_stability and not gate_open():
                pending_tts.append((clause, first))
                await emit({"type": "tts_stability_hold", "clause": clause, "reason": (self._stability_gate.reason if self._stability_gate else "waiting")})
                return
            task = asyncio.create_task(synth_clause(clause, first=first))
            self._track(task)
            tts_tasks.append(task)
            self._assistant_speaking = True
            self.vad.set_assistant_speaking(True)

        async def flush_pending_tts() -> None:
            held = list(pending_tts)
            pending_tts.clear()
            for clause, first in held:
                await start_synth(clause, first)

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
                        reply_parts.append(token)
                        telemetry.buffered_tokens = len(buffer)
                        await emit({"type": "llm_token_buffered", "text": token, "n": len(buffer)})
                        now_ms = time.perf_counter() * 1000.0
                        pushed = (
                            chunker.push(token, now_ms)
                            if isinstance(chunker, AdaptiveChunker)
                            else chunker.push(token)
                        )
                        for clause in pushed:
                            clauses.append(clause)
                            await start_synth(clause, first=len(clauses) == 1)
                    if item.get("done"):
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                stream_error.append(exc)
            finally:
                stream_done.set()

        async def adaptive_watch() -> None:
            if not isinstance(chunker, AdaptiveChunker):
                return
            while not stream_done.is_set():
                if self._cancel.is_set():
                    return
                now_ms = time.perf_counter() * 1000.0
                for clause in chunker.poll(now_ms):
                    clauses.append(clause)
                    await start_synth(clause, first=len(clauses) == 1)
                await asyncio.sleep(0.02)

        async def stability_watch() -> None:
            if not use_stability:
                return
            while True:
                if self._cancel.is_set():
                    return
                gate = self._stability_gate
                if gate is not None and not gate.opened and gate.partials:
                    gate.observe(gate.partials[-1], time.perf_counter() * 1000.0, repeat_counts=False)
                if gate is not None and gate.opened:
                    telemetry.stability_reason = gate.reason
                    await flush_pending_tts()
                    return
                if stream_done.is_set() and not pending_tts:
                    return
                await asyncio.sleep(0.01)

        async def score_when_final() -> Any:
            scored = transcript
            if self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}:
                ready = getattr(self, "_v6_final_ready", None)
                if ready is not None:
                    scored = await ready
            return await self._score_prism(scored, index)

        prism_task = asyncio.create_task(score_when_final())
        pump_task = asyncio.create_task(pump())
        watch_task = asyncio.create_task(adaptive_watch())
        stability_task = asyncio.create_task(stability_watch())
        self._track(prism_task)
        self._track(pump_task)
        self._track(watch_task)
        self._track(stability_task)
        await emit({"type": "speculative_start", "mode": self._canonical_mode()})

        try:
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
                watch_task.cancel()
                stability_task.cancel()
                pending_tts.clear()
                for task in tts_tasks:
                    task.cancel()
                await asyncio.gather(pump_task, watch_task, stability_task, *tts_tasks, return_exceptions=True)
                wasted = len(buffer)
                telemetry.speculative_cancels = 1
                telemetry.wasted_tokens = wasted
                telemetry.wasted_tts_chars = synthesized_chars
                telemetry.cancelled = True
                telemetry.llm_ttft_ms = llm_ttft
                telemetry.gated_audio_chunks = 0
                self._gated_audio.clear()
                telemetry.errors.append(
                    "prism rejected end-of-turn; speculative LLM and TTS cancelled"
                )
                await emit(
                    {
                        "type": "speculative_cancel",
                        "wasted_tokens": wasted,
                        "wasted_tts_chars": synthesized_chars,
                        "buffered_tokens": wasted,
                        "gated_audio_discarded": gated_chunks,
                        "end_of_turn": prism.end_of_turn,
                    }
                )
                return None

            if use_stability and self._stability_gate is not None and not self._stability_gate.opened:
                # Final transcript is stable enough to speak once Prism confirms EOT.
                self._stability_gate.opened = True
                self._stability_gate.reason = "eot-confirm"
                telemetry.stability_reason = "eot-confirm"
            if use_stability:
                await flush_pending_tts()
            self._playback_gate_open = True
            await emit(
                {
                    "type": "playback_gate_open",
                    "gated_audio_chunks": len(self._gated_audio),
                    "buffered_tokens": len(buffer),
                    "stability_reason": telemetry.stability_reason,
                }
            )
            held = list(self._gated_audio)
            self._gated_audio.clear()
            for payload in held:
                released = dict(payload)
                released["gated"] = False
                released["first"] = first_audio is None and bool(payload.get("first"))
                await emit(released)
                if first_audio is None:
                    first_audio = released

            if not pump_task.done():
                await pump_task
            watch_task.cancel()
            stability_task.cancel()
            await asyncio.gather(watch_task, stability_task, return_exceptions=True)
            if stream_error:
                raise stream_error[0]
            for clause in chunker.flush():
                clauses.append(clause)
                await start_synth(clause, first=first_audio is None)
            if use_stability:
                await flush_pending_tts()
            if tts_tasks:
                await asyncio.gather(*tts_tasks)
            reply = "".join(reply_parts).strip()
            if not clauses and reply:
                clauses = split_clauses(reply)
            timings = dry_run_timings(self.mode, index) if self.dry_run else None
            telemetry.llm_ttft_ms = llm_ttft
            return (
                reply,
                llm_ttft or (timings["llm_ttft_ms"] if timings else 0.0),
                tts_ttfb or (timings["tts_ttfb_ms"] if timings else 0.0),
                first_audio,
                clauses,
            )
        except asyncio.CancelledError:
            pump_task.cancel()
            watch_task.cancel()
            stability_task.cancel()
            pending_tts.clear()
            for task in tts_tasks:
                task.cancel()
            await asyncio.gather(pump_task, watch_task, stability_task, *tts_tasks, return_exceptions=True)
            self._gated_audio.clear()
            telemetry.wasted_tokens = max(telemetry.wasted_tokens, len(buffer))
            telemetry.wasted_tts_chars = max(telemetry.wasted_tts_chars, synthesized_chars)
            raise
        finally:
            self._assistant_speaking = False
            self.vad.set_assistant_speaking(False)
            self._playback_gate_open = True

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
        prompt = V6_SYSTEM_PROMPT if self.mode in {PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8} else None
        async for item in self.clients.chat_stream(transcript, system_prompt=prompt):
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
        stream = (
            self.clients.tts_ws_or_http(clause, language_code=tts_lang)
            if self.mode in {PipelineMode.VAANISTREAM_V5, PipelineMode.VAANISTREAM_V6, PipelineMode.VAANISTREAM_V7, PipelineMode.VAANISTREAM_V8}
            else self.clients.tts_stream(clause, language_code=tts_lang)
        )
        async for chunk in stream:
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
    await asyncio.sleep(0.05)
    elapsed = await pipeline.barge_in()
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return elapsed
