"""v12: Saaras realtime socket with interim transcripts and an early speech_end.

The legacy streaming socket used by v11 only returns a final transcript, about
420-520 ms after the flush at the end of the clip. The realtime socket
(``/speech-to-text-realtime/ws``) emits ``transcript.partial`` updates while the
user speaks and, in ``endpointing=manual`` mode, finalizes as soon as the client
sends ``{"event": "speech_end"}``.

v12 therefore:
- opens the realtime socket when the turn starts and streams 40 ms frames in
  real time, exactly like the v11 overlapped client;
- sends ``speech_end`` when the v4 neural voice detector reaches the v12
  endpoint (60 ms of silence after the last speech frame), which is before the
  clip ends because the cached clips carry trailing silence;
- uses the first interim transcript after that signal that the local turn
  detector can decide on safely (a clear hesitation hold, or a completion cue
  that is a whole word), and otherwise waits for ``transcript.final``;
- measures the speech-recognition wait from the v12 endpoint, not from the end
  of the clip, so trailing silence in the recording is not counted as free time.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Callable
from urllib.parse import urlencode

from vaanistream.audio import as_int16
from vaanistream.config import SAMPLE_RATE, STT_FRAME_MS
from vaanistream.stt_ws import SttWebSocketError

REALTIME_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

# Completion reasons that name a whole final word (question particle, imperative,
# copula, capability question). The generic "confident-complete" score is not
# trusted on interim text because interim text often ends mid-word.
SAFE_PARTIAL_CUES = {
    "imperative",
    "capability-question",
    "request-or-copula-final",
    "marathi-question-particle",
    "english-question",
    "english-request",
    "alternative-question",
    "why-final",
    "medial-why",
    "closing",
    "future-final",
}

# Whole final words that finish a request but that the local detector leaves
# undecided on interim text (no sentence punctuation yet).
TERMINAL_PARTIAL_WORDS = {
    "लिए",
    "liye",
    "ಪ್ಲೀಸ್",
    "please",
    "ਮਿਲੇਗਾ",
    "मिलेगा",
    "પઠાન્તુ",
    "ପଠାନ୍ତୁ",
    "કરું",
    "करूं",
    "करूँ",
}


def realtime_ws_url(language_code: str) -> str:
    lang = "or-IN" if language_code in {"od-IN", "or-IN"} else language_code
    query = urlencode(
        {
            "language_code": lang,
            "model": "saaras:v4",
            "mode": "codemix",
            "stream_type": "fast",
            "endpointing": "manual",
            "sample_rate": str(SAMPLE_RATE),
            "encoding": "linear16",
        }
    )
    return f"{REALTIME_WS_URL}?{query}"


def _last_word(text: str) -> str:
    words = (text or "").strip().split()
    if not words:
        return ""
    return words[-1].strip(".,?!।;:\"'()")


def classify_partial(text: str, local_decision: Any) -> str | None:
    """Return 'hold', 'complete' or None (undecided) for an interim transcript."""
    if local_decision is None:
        if _last_word(text) in TERMINAL_PARTIAL_WORDS and len((text or "").split()) >= 3:
            return "complete"
        return None
    if not local_decision.complete:
        source = str(local_decision.source or "")
        if "floor-holding:" in source:
            return "hold"
        return None
    reason = str(local_decision.source or "").split(":")[-1]
    if reason in SAFE_PARTIAL_CUES:
        return "complete"
    if _last_word(text) in TERMINAL_PARTIAL_WORDS:
        return "complete"
    return None


class RealtimeEndpointStt:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def transcribe(
        self,
        pcm: Any,
        language_code: str = "hi-IN",
        endpoint_ms: float | None = None,
        decide: Callable[[str], Any] | None = None,
        chunk_ms: int = STT_FRAME_MS,
        timeout_s: float = 4.0,
        signal_lead_ms: float = 0.0,
        commit_guard_ms: float = 0.0,
    ) -> dict[str, Any]:
        import websockets

        samples = as_int16(pcm)
        headers = {
            "api-subscription-key": self.api_key,
            "Api-Subscription-Key": self.api_key,
        }
        url = realtime_ws_url(language_code)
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
        await ws.send(json.dumps({"event": "speech_start"}))

        duration_ms = samples.size * 1000.0 / SAMPLE_RATE
        if endpoint_ms is None or endpoint_ms <= 0 or endpoint_ms > duration_ms:
            endpoint_ms = duration_ms
        endpoint_at = capture_started + endpoint_ms / 1000.0
        # v13: tell Saaras the speech ended ``signal_lead_ms`` before the endpoint
        # (at the acoustic end of speech when the lead equals the silence wait),
        # so the decoder starts finalizing earlier. The turn is still only
        # committed at or after the endpoint, so the silence boundary is unchanged.
        signal_lead_ms = max(0.0, min(float(signal_lead_ms or 0.0), float(endpoint_ms)))
        signal_ms = endpoint_ms - signal_lead_ms
        signal_at = capture_started + signal_ms / 1000.0
        # v13: a completion may be committed this many ms before the endpoint when
        # the interim transcript is already complete (never a hold).
        commit_guard_ms = max(0.0, min(float(commit_guard_ms or 0.0), float(endpoint_ms)))
        commit_at = endpoint_at - commit_guard_ms / 1000.0
        presignal: list[tuple[float, str, str | None]] = []

        partials: list[tuple[float, str]] = []
        finals: list[tuple[float, str]] = []
        chosen: dict[str, Any] = {}
        decided = asyncio.Event()
        hold_partial: tuple[float, str] | None = None

        def consider_partial(at: float, text: str) -> None:
            nonlocal hold_partial
            if at < signal_at - 0.005:
                return
            if decide is None or chosen:
                return
            kind = classify_partial(text, decide(text))
            if signal_lead_ms > 0 and at < endpoint_at - 0.005:
                # Before the endpoint only a clear hesitation hold counts: a
                # completion cue here can still be a clause the speaker continues.
                presignal.append((at, text, kind))
                if kind == "hold":
                    hold_partial = (at, text)
                    chosen.update(at=at, text=text, source="partial-hold")
                    decided.set()
                return
            if kind == "hold":
                hold_partial = (at, text)
                chosen.update(at=at, text=text, source="partial-hold")
                decided.set()
            elif kind == "complete":
                chosen.update(at=at, text=text, source="partial-complete")
                decided.set()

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
                    event = str(payload.get("event") or "")
                    if event == "error" and payload.get("is_fatal"):
                        raise SttWebSocketError(str(payload.get("message") or payload))
                    text = str(payload.get("text") or "").strip()
                    now = time.perf_counter()
                    if event == "transcript.partial" and text:
                        partials.append((now, text))
                        consider_partial(now, text)
                    elif event == "transcript.final" and text:
                        finals.append((now, text))
                        if signal_lead_ms > 0 and now < endpoint_at - 0.005 and not chosen:
                            kind = None if decide is None else classify_partial(text, decide(text))
                            presignal.append((now, text, kind))
                            if kind == "hold":
                                hold_partial = (now, text)
                                chosen.update(at=now, text=text, source="partial-hold")
                                decided.set()
                            continue
                        if not chosen:
                            chosen.update(at=now, text=text, source="final")
                            decided.set()
                        elif chosen.get("source") == "partial-complete":
                            pass
            except asyncio.CancelledError:
                raise
            except SttWebSocketError:
                raise
            except Exception:  # noqa: BLE001 - socket closed
                return

        reader = asyncio.create_task(_reader())
        try:
            chunk_samples = max(1, SAMPLE_RATE * chunk_ms // 1000)
            signal_sent_at: float | None = None
            frames_sent = 0
            for start in range(0, samples.size, chunk_samples):
                piece = samples[start : start + chunk_samples]
                if not piece.size:
                    continue
                start_ms = start * 1000.0 / SAMPLE_RATE
                if signal_sent_at is None and start_ms >= signal_ms - 1e-6 and signal_ms < duration_ms:
                    # The endpoint falls on this frame boundary: tell Saaras the
                    # speech ended before sending the trailing audio.
                    due = signal_at
                    delay = due - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    signal_sent_at = time.perf_counter()
                    await ws.send(json.dumps({"event": "speech_end"}))
                elif (
                    signal_lead_ms > 0
                    and signal_sent_at is None
                    and signal_ms < duration_ms
                    and (start + piece.size) * 1000.0 / SAMPLE_RATE > signal_ms + 1e-6
                ):
                    # The acoustic end falls inside this frame: send the audio up to
                    # that instant, then speech_end, then the rest of the frame.
                    cut = int(round(signal_ms * SAMPLE_RATE / 1000.0)) - start
                    cut = max(0, min(cut, piece.size))
                    if cut > 0:
                        due = capture_started + (start + cut) / SAMPLE_RATE
                        delay = due - time.perf_counter()
                        if delay > 0:
                            await asyncio.sleep(delay)
                        await ws.send(
                            json.dumps(
                                {
                                    "event": "audio_input",
                                    "audio": base64.b64encode(piece[:cut].tobytes()).decode("ascii"),
                                }
                            )
                        )
                    delay = signal_at - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    signal_sent_at = time.perf_counter()
                    await ws.send(json.dumps({"event": "speech_end"}))
                    piece = piece[cut:]
                    start = start + cut
                    if not piece.size:
                        frames_sent += 1
                        continue
                due = capture_started + (start + piece.size) / SAMPLE_RATE
                delay = due - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                await ws.send(
                    json.dumps(
                        {
                            "event": "audio_input",
                            "audio": base64.b64encode(piece.tobytes()).decode("ascii"),
                        }
                    )
                )
                frames_sent += 1

            end_of_audio = capture_started + samples.size / SAMPLE_RATE
            now = time.perf_counter()
            if now < end_of_audio:
                await asyncio.sleep(end_of_audio - now)
            if signal_sent_at is None:
                signal_sent_at = time.perf_counter()
                await ws.send(json.dumps({"event": "speech_end"}))

            if not decided.is_set():
                waiter = asyncio.create_task(decided.wait())
                await asyncio.wait({waiter, reader}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
                if not waiter.done():
                    waiter.cancel()
                if reader.done() and reader.exception() is not None:
                    raise reader.exception()  # type: ignore[misc]
            if signal_lead_ms > 0 and chosen.get("source") != "partial-hold":
                # A completion that arrived between the early speech_end and the
                # endpoint is usable once the silence boundary has passed, and it
                # is earlier than anything decided after the endpoint.
                for at, text, kind in presignal:
                    if kind == "complete":
                        ready = max(at, commit_at)
                        if not chosen or ready < float(chosen["at"]):
                            chosen.update(at=ready, text=text, source="partial-complete-early")
                        break
                if not chosen:
                    for at, text in finals:
                        if at < endpoint_at - 0.005:
                            chosen.update(at=endpoint_at, text=text, source="final")
                            break
            if not chosen:
                if partials:
                    at, text = partials[-1]
                    chosen.update(at=at, text=text, source="partial-last")
                else:
                    raise SttWebSocketError("realtime STT returned no transcript")

            # A hesitation seen in an interim transcript stays a hesitation even if
            # the final transcript drops the filler and looks finished.
            if hold_partial is not None and chosen.get("source") != "partial-hold":
                chosen.update(at=hold_partial[0], text=hold_partial[1], source="partial-hold")
            if chosen.get("source") == "final" and decide is not None:
                for at, text in partials:
                    if at >= endpoint_at - 0.005 and classify_partial(text, decide(text)) == "hold":
                        chosen.update(at=at, text=text, source="partial-hold")
                        break

            if (
                commit_guard_ms > 0
                and chosen.get("source") in {"partial-complete", "partial-complete-early"}
                and float(chosen["at"]) > commit_at
            ):
                chosen["at"] = max(commit_at, float(chosen["at"]))
            ready_at = float(chosen["at"])
            stt_ms = (ready_at - endpoint_at) * 1000.0
            if commit_guard_ms <= 0 or chosen.get("source") not in {"partial-complete", "partial-complete-early"}:
                stt_ms = max(0.0, stt_ms)
            final_text = finals[0][1] if finals else None
            return {
                "transcript": str(chosen["text"]),
                "partials": [text for _, text in partials],
                "language_code": language_code,
                "latency_ms": stt_ms,
                "finalize_ms": stt_ms,
                "transport": "websocket-realtime",
                "frame_ms": chunk_ms,
                "connect_ms": (connected_at - capture_started) * 1000.0,
                "frames_sent": frames_sent,
                "segments": len(finals),
                "transcript_before_endpoint": bool(ready_at <= endpoint_at),
                "stt_choice": chosen.get("source"),
                "final_transcript": final_text,
                "endpoint_ms": endpoint_ms,
                "signal_after_endpoint_ms": (signal_sent_at - endpoint_at) * 1000.0,
                "final_after_endpoint_ms": None if not finals else (finals[0][0] - endpoint_at) * 1000.0,
                "clip_end_after_endpoint_ms": duration_ms - endpoint_ms,
                "signal_lead_ms": signal_lead_ms,
                "signal_ms": signal_ms,
                "commit_guard_ms": commit_guard_ms,
                "presignal_events": [
                    {"after_acoustic_ms": round((at - signal_at) * 1000.0, 1), "kind": kind, "text": text}
                    for at, text, kind in presignal
                ],
                "partial_timeline": [
                    {"after_endpoint_ms": round((at - endpoint_at) * 1000.0, 1), "text": text}
                    for at, text in partials
                ],
            }
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
