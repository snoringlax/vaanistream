#!/usr/bin/env python3
"""Local FastAPI server for the VaaniStream latency comparison UI."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from vaanistream.audio import as_int16
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.prompts import PROMPTS, prompt_by_id

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
RESULTS_PATH = ROOT / "results" / "compare.json"

load_dotenv()
log = logging.getLogger("vaanistream.server")

app = FastAPI(title="VaaniStream", version="0.2.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def api_key() -> str:
    return os.getenv("SARVAM_API_KEY", "").strip()


def dry_run_default() -> bool:
    flag = os.getenv("VAANISTREAM_DRY_RUN", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    return not api_key()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "vaanistream",
        "dry_run": dry_run_default(),
        "has_api_key": bool(api_key()),
    }


@app.get("/api/prompts")
async def prompts() -> dict[str, Any]:
    return {
        "prompts": [
            {"id": item["id"], "text": item["text"], "language": item["language"]}
            for item in PROMPTS
        ]
    }


@app.api_route("/api/benchmark", methods=["GET", "POST"])
async def benchmark() -> JSONResponse:
    from benchmark_compare import run_compare

    payload = await run_compare(
        dry_run=dry_run_default(),
        debias=False,
        api_key=api_key(),
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return JSONResponse(payload)


class VoiceSession:
    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self.mode = PipelineMode.VAANISTREAM
        self.dry_run = dry_run_default()
        self.pipeline = VoicePipeline(
            api_key=api_key(), dry_run=self.dry_run, mode=self.mode
        )
        self.pcm_chunks: list[np.ndarray] = []
        self.turn_task: asyncio.Task[Any] | None = None
        self.mic_on = False

    async def send(self, payload: dict[str, Any]) -> None:
        await self.ws.send_json(payload)

    async def handle(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "set_mode":
            self.mode = PipelineMode(message.get("mode") or "vaanistream")
            self.pipeline.set_mode(self.mode)
            await self.send({"type": "mode", "mode": self.mode.value})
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
            elapsed = await self.pipeline.barge_in()
            if self.turn_task and not self.turn_task.done():
                self.turn_task.cancel()
            await self.send({"type": "barge_in", "barge_in_ms": round(elapsed, 2)})
            return
        if kind == "run_benchmark":
            from benchmark_compare import run_compare

            payload = await run_compare(self.dry_run, False, api_key())
            await self.send({"type": "benchmark", **payload})
            return
        await self.send({"type": "error", "message": f"unknown message type: {kind}"})

    async def _on_pcm(self, data_b64: str) -> None:
        if not data_b64:
            return
        raw = base64.b64decode(data_b64)
        pcm = as_int16(raw)
        self.pcm_chunks.append(pcm)
        events = self.pipeline.vad.process_pcm(pcm)
        for event in events:
            await self.send(
                {"type": "vad", "event": event.type.value, "time_ms": event.time_ms}
            )
            if event.type.value == "BARGE_IN":
                elapsed = await self.pipeline.barge_in()
                await self.send({"type": "barge_in", "barge_in_ms": round(elapsed, 2)})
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

        await self.pipeline.run_prompt_turn(prompt, on_event=on_event)

    async def _run_audio(self, pcm: np.ndarray) -> None:
        async def on_event(event: dict[str, Any]) -> None:
            await self.send(event)

        await self.pipeline.run_turn(
            pcm=pcm,
            skip_stt=self.dry_run,
            transcript_hint="Mic turn" if self.dry_run else None,
            on_event=on_event,
        )

    async def _cancel_turn(self) -> None:
        if self.turn_task and not self.turn_task.done():
            await self.pipeline.barge_in()
            self.turn_task.cancel()
            try:
                await self.turn_task
            except (asyncio.CancelledError, Exception):
                pass
        self.turn_task = None


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket) -> None:
    await websocket.accept()
    session = VoiceSession(websocket)
    await session.send(
        {
            "type": "hello",
            "mode": session.mode.value,
            "dry_run": session.dry_run,
            "prompts": [
                {"id": item["id"], "text": item["text"], "language": item["language"]}
                for item in PROMPTS
            ],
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
    parser = argparse.ArgumentParser(description="Run the VaaniStream local UI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run even if SARVAM_API_KEY is set.",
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
