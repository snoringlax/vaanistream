#!/usr/bin/env python3
# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""FastAPI server for the VaaniStream 4-mode latency demo."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from vaanistream.audio import as_int16
from vaanistream.http_pool import close_shared_pool, get_shared_pool
from vaanistream.languages import locked_languages, public_languages
from vaanistream.licensing import CommercialLicenseError, license_status
from vaanistream.pipeline import NEURAL_VAD_MODES,  PipelineMode, VoicePipeline
from vaanistream.prompts import PROMPTS, prompt_by_id, prompts_for_language, public_prompt

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
RESULTS_PATH = ROOT / "results" / "compare.json"

load_dotenv()
log = logging.getLogger("vaanistream.server")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not replay_default():
        get_shared_pool()
    try:
        yield
    finally:
        await close_shared_pool()


app = FastAPI(title="VaaniStream", version="0.9.0", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def api_key() -> str:
    return os.getenv("SARVAM_API_KEY", "").strip()


def replay_default() -> bool:
    flag = os.getenv("VAANISTREAM_DRY_RUN", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    return not api_key()


def runtime_label() -> str:
    return "replay" if replay_default() else "live"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
async def health() -> dict[str, Any]:
    replay = replay_default()
    return {
        "ok": True,
        "service": "vaanistream",
        "version": "0.9.0",
        "dry_run": replay,
        "replay": replay,
        "runtime": runtime_label(),
        "has_api_key": bool(api_key()),
        "modes": ["naive", "vaanistream_v1", "vaanistream_v2", "vaanistream_v3", "vaanistream_v4", "vaanistream_v5", "vaanistream_v6", "vaanistream_v7", "vaanistream_v8"],
        "languages": [item["code"] for item in public_languages() if item.get("licensed") == "true"],
        "license": license_status(),
    }


@app.get("/api/languages")
async def languages() -> dict[str, Any]:
    return {
        "languages": public_languages(),
        "locked_languages": locked_languages(),
        "license": license_status(),
    }


@app.get("/api/prompts")
async def prompts(language: str | None = None) -> dict[str, Any]:
    try:
        items = prompts_for_language(language) if language else PROMPTS
    except CommercialLicenseError as exc:
        return JSONResponse({"error": str(exc), "language": exc.language, "license": "commercial"}, status_code=402)
    return {"prompts": [public_prompt(item) for item in items]}


@app.get("/api/runtime")
async def runtime() -> dict[str, Any]:
    replay = replay_default()
    return {
        "runtime": runtime_label(),
        "replay": replay,
        "live": not replay,
        "has_api_key": bool(api_key()),
        "note": (
            "Replay/Demo mode: SARVAM_API_KEY is not set. Waterfall numbers are "
            "simulated from the Day-2 live public-API bench. Set SARVAM_API_KEY "
            "to switch to live Sarvam APIs."
            if replay
            else "Live Sarvam APIs: sarvam-prism, sarvam-105b, bulbul:v4-flash, saaras:v4."
        ),
    }


@app.api_route("/api/benchmark", methods=["GET", "POST"])
async def benchmark(language: str | None = None) -> JSONResponse:
    from benchmark_compare import run_compare

    payload = await run_compare(
        dry_run=replay_default(),
        debias=False,
        api_key=api_key(),
        language=language,
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return JSONResponse(payload)


@app.get("/api/demo")
async def demo(language: str | None = None, mode: str = "vaanistream_v8") -> JSONResponse:
    pipeline = VoicePipeline(
        api_key=api_key(),
        dry_run=replay_default(),
        mode=mode,
        pool=None if replay_default() else get_shared_pool(),
    )
    try:
        items = prompts_for_language(language) if language else PROMPTS[:2]
        prompt = next((item for item in items if item.get("eot")), items[0])
        telemetry = await pipeline.run_prompt_turn(prompt)
    except CommercialLicenseError as exc:
        return JSONResponse({"error": str(exc), "language": exc.language, "license": "commercial"}, status_code=402)
    finally:
        await pipeline.aclose()
    return JSONResponse(
        {
            "runtime": runtime_label(),
            "replay": replay_default(),
            "prompt": public_prompt(prompt),
            "telemetry": telemetry.to_dict(),
        }
    )


class VoiceSession:
    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self.mode = PipelineMode.VAANISTREAM_V8
        self.language = "hi-IN"
        self.dry_run = replay_default()
        self.pipeline = VoicePipeline(
            api_key=api_key(),
            dry_run=self.dry_run,
            mode=self.mode,
            pool=None if self.dry_run else get_shared_pool(),
        )
        self.pcm_chunks: list[np.ndarray] = []
        self.turn_task: asyncio.Task[Any] | None = None
        self.mic_on = False

    async def send(self, payload: dict[str, Any]) -> None:
        await self.ws.send_json(payload)

    async def handle(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "set_mode":
            self.mode = PipelineMode.parse(message.get("mode") or "vaanistream_v8")
            self.pipeline.set_mode(self.mode)
            await self.send({"type": "mode", "mode": self.pipeline._canonical_mode()})
            return
        if kind == "set_language":
            requested = str(message.get("language") or "hi-IN")
            try:
                from vaanistream.languages import normalize_language

                self.language = normalize_language(requested)
                prompts = [public_prompt(item) for item in prompts_for_language(self.language)]
            except CommercialLicenseError as exc:
                await self.send(
                    {
                        "type": "error",
                        "license": "commercial",
                        "language": requested,
                        "message": str(exc),
                    }
                )
                return
            await self.send(
                {
                    "type": "language",
                    "language": self.language,
                    "prompts": prompts,
                }
            )
            return
        if kind == "start_mic":
            self.pcm_chunks = []
            self.mic_on = True
            self.pipeline.vad.reset()
            await self.send({"type": "mic", "on": True})
            return
        if kind == "pcm":
            await self._on_pcm(message.get("data") or "")
            return
        if kind == "stop_mic":
            self.mic_on = False
            await self._finish_mic_turn()
            await self.send({"type": "mic", "on": False})
            return
        if kind == "test_turn":
            prompt = prompt_by_id(str(message.get("id") or PROMPTS[0]["id"]))
            await self._start_prompt_turn(prompt)
            return
        if kind == "barge_in":
            await self._ack_barge_in()
            return
        if kind == "run_benchmark":
            from benchmark_compare import run_compare

            payload = await run_compare(
                self.dry_run, False, api_key(), language=message.get("language")
            )
            await self.send({"type": "benchmark", **payload})
            return
        await self.send({"type": "error", "message": f"unknown message type: {kind}"})

    async def _on_pcm(self, data_b64: str) -> None:
        if not data_b64:
            return
        raw = base64.b64decode(data_b64)
        pcm = as_int16(raw)
        self.pcm_chunks.append(pcm)
        if (
            self.pipeline.mode in NEURAL_VAD_MODES
            and self.pipeline._assistant_speaking
        ):
            # v10: listener audio goes through the neural voice activity
            # detector and then the backchannel-aware interruption controller,
            # so short "haan"/"hmm" acknowledgements duck instead of cancelling.
            self.pcm_chunks.pop()
            result = await self.pipeline.observe_listener_pcm(pcm)
            if result.get("actions"):
                await self.send(
                    {
                        "type": "listener",
                        "actions": result["actions"],
                        "gain": result.get("gain", 1.0),
                        "vad_backend": result.get("vad_backend"),
                    }
                )
            if result.get("cancelled"):
                await self._ack_barge_in()
            return
        events = self.pipeline.vad.process_pcm(pcm)
        for event in events:
            await self.send(
                {"type": "vad", "event": event.type.value, "time_ms": event.time_ms}
            )
            if event.type.value == "BARGE_IN":
                await self._ack_barge_in()
            target = "LONG_SILENCE" if self.mode == PipelineMode.NAIVE else "SHORT_PAUSE"
            if event.type.value == target and self.mic_on:
                await self._finish_mic_turn()

    async def _finish_mic_turn(self) -> None:
        if not self.pcm_chunks:
            return
        pcm = np.concatenate(self.pcm_chunks)
        self.pcm_chunks = []
        await self._start_audio_turn(pcm)

    async def _start_prompt_turn(self, prompt: dict[str, Any]) -> None:
        await self._cancel_turn()
        self.turn_task = asyncio.create_task(self._run_prompt(prompt))

    async def _start_audio_turn(self, pcm: np.ndarray) -> None:
        await self._cancel_turn()
        self.turn_task = asyncio.create_task(self._run_audio(pcm))

    async def _run_prompt(self, prompt: dict[str, Any]) -> None:
        async def on_event(event: dict[str, Any]) -> None:
            await self.send(event)

        try:
            await self.pipeline.run_prompt_turn(prompt, on_event=on_event)
        except CommercialLicenseError as exc:
            await self.send({"type": "error", "license": "commercial", "message": str(exc)})

    async def _run_audio(self, pcm: np.ndarray) -> None:
        async def on_event(event: dict[str, Any]) -> None:
            await self.send(event)

        hint = None
        if self.dry_run:
            matches = prompts_for_language(self.language)
            hint = matches[0]["text"] if matches else "Mic turn"
        try:
            await self.pipeline.run_turn(
                pcm=pcm,
                skip_stt=self.dry_run,
                transcript_hint=hint,
                language=self.language,
                tts_language=self.language,
                on_event=on_event,
            )
        except CommercialLicenseError as exc:
            await self.send({"type": "error", "license": "commercial", "message": str(exc)})

    async def _ack_barge_in(self) -> None:
        elapsed = await self.pipeline.barge_in()
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
            try:
                await self.turn_task
            except (asyncio.CancelledError, Exception):
                pass
        leaked = sum(1 for task in self.pipeline._inflight if not task.done())
        payload = {
            "type": "barge_in_ack",
            "barge_in_ms": round(elapsed, 2),
            "cancelled_tasks": self.pipeline.last_cancelled_tasks,
            "leaked_tasks": leaked,
        }
        await self.send(payload)
        await self.send({"type": "barge_in", "barge_in_ms": round(elapsed, 2)})

    async def _cancel_turn(self) -> None:
        if self.turn_task and not self.turn_task.done():
            await self._ack_barge_in()
        self.turn_task = None


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket) -> None:
    await websocket.accept()
    session = VoiceSession(websocket)
    replay = session.dry_run
    await session.send(
        {
            "type": "hello",
            "mode": session.pipeline._canonical_mode(),
            "dry_run": replay,
            "replay": replay,
            "runtime": "replay" if replay else "live",
            "language": session.language,
            "languages": public_languages(),
            "prompts": [public_prompt(item) for item in prompts_for_language(session.language)],
            "note": (
                "Replay/Demo mode — not live Sarvam audio. Numbers follow the Day-2 public API bench."
                if replay
                else "Live Sarvam APIs"
            ),
        }
    )
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await session.send({"type": "error", "message": "invalid JSON"})
                continue
            if not isinstance(message, dict):
                await session.send({"type": "error", "message": "expected a JSON object"})
                continue
            try:
                await session.handle(message)
            except Exception as exc:  # noqa: BLE001
                log.exception("ws handler failed")
                await session.send({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        if session.turn_task and not session.turn_task.done():
            session.turn_task.cancel()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VaaniStream demo server.")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force replay/demo even if SARVAM_API_KEY is set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        os.environ["VAANISTREAM_DRY_RUN"] = "1"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    import uvicorn

    uvicorn.run("server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
