#!/usr/bin/env python3
# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Naive sequential VaaniStream baseline.

Measures Prism end-of-turn, sarvam-105b-conversations, and bulbul:v4-flash
one after another across five Hinglish/Indic prompts. This is the Day-1
REST baseline, not the streaming runtime.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from dotenv import load_dotenv

API_BASE = "https://api.sarvam.ai"
PRISM_URL = f"{API_BASE}/v2/systemone"
CHAT_URL = f"{API_BASE}/v1/chat/completions"
TTS_URL = f"{API_BASE}/text-to-speech"

PRISM_MODEL = "sarvam-prism"
CHAT_MODEL = "sarvam-105b-conversations"
TTS_MODEL = "bulbul:v4-flash"
TTS_LANGUAGE = "hi-IN"
TTS_SPEAKER = "shubh_enhi_ads"

RESULTS_PATH = Path("results/baseline.json")
REQUEST_TIMEOUT_S = 60

PROMPTS = [
    {
        "id": "hinglish-redis",
        "text": "Bhai Redis aur Memcached mein kya difference hai? Short mein batao.",
    },
    {
        "id": "hinglish-booking",
        "text": "Kal subah 9 baje ke liye ek cab book karni hai airport ke liye.",
    },
    {
        "id": "hindi-weather",
        "text": "Aaj Delhi mein mausam kaisa rahega? Baarish hogi kya?",
    },
    {
        "id": "hinglish-otp",
        "text": "Mera OTP nahi aa raha, do minute ho gaye. Ab kya karun?",
    },
    {
        "id": "tamil-mix-support",
        "text": "En order status enna? Tracking ID SMS la varala, please check pannunga.",
    },
]

SYSTEM_PROMPT = (
    "You are a concise Indian-language voice assistant. "
    "Reply in the same language mix as the user, in one or two short spoken sentences. "
    "Do not use markdown, lists, or emoji."
)

log = logging.getLogger("vaanistream.baseline")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), q))


def auth_headers(api_key: str) -> dict[str, str]:
    return {
        "api-subscription-key": api_key,
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:400]
    error = payload.get("error", payload)
    if isinstance(error, dict):
        message = error.get("message") or error.get("code") or json.dumps(error)
        return str(message)[:400]
    return str(payload)[:400]


def post_json(
    url: str,
    api_key: str,
    body: dict[str, Any],
) -> tuple[requests.Response, float]:
    started = time.perf_counter()
    response = requests.post(
        url,
        headers=auth_headers(api_key),
        json=body,
        timeout=REQUEST_TIMEOUT_S,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return response, elapsed_ms


def parse_prism_answer(payload: dict[str, Any]) -> dict[str, Any]:
    answers = payload.get("answers") or {}
    end_of_turn = answers.get("end_of_turn") or {}
    language = answers.get("language") or {}
    interrupt = answers.get("interrupt") or {}

    noul = end_of_turn.get("noul")
    if noul is None and "end_of_turn" in payload:
        noul = payload.get("end_of_turn")

    return {
        "end_of_turn": noul,
        "language": language.get("choice"),
        "interrupt": interrupt.get("noul"),
        "raw_keys": sorted(answers.keys()) if isinstance(answers, dict) else [],
    }


def call_prism(api_key: str, text: str) -> dict[str, Any]:
    """Ask Prism whether the user turn is complete.

    Falls back to a simpler question schema if the first request is rejected.
    On any remaining API error, logs clearly and continues so the rest of the
    sequential baseline can still run.
    """
    primary_body = {
        "model": PRISM_MODEL,
        "state": text,
        "questions": {
            "end_of_turn": {
                "type": "noul",
                "instructions": (
                    "Has the speaker finished their turn and is waiting for a reply?"
                ),
                "criteria": {
                    "true": "The speaker completed the thought and expects a response.",
                    "false": "The speaker is still talking, pausing mid-thought, or waiting.",
                },
            },
            "language": {
                "type": "choice",
                "instructions": "Which language mix is the speaker using?",
                "criteria": {
                    "hinglish": "Hindi mixed with English",
                    "hindi": "Mostly Hindi",
                    "english": "Mostly English",
                    "other_indic": "Another Indian language, possibly mixed with English",
                },
            },
            "interrupt": {
                "type": "noul",
                "instructions": "Is the speaker trying to interrupt or barge in?",
            },
        },
    }
    fallback_body = {
        "model": PRISM_MODEL,
        "state": text,
        "questions": {
            "end_of_turn": {
                "type": "noul",
                "instructions": "Has the user finished speaking?",
            }
        },
    }

    attempts = [("primary", primary_body), ("fallback", fallback_body)]
    last_error = "prism request failed"

    for label, body in attempts:
        try:
            response, elapsed_ms = post_json(PRISM_URL, api_key, body)
        except requests.RequestException as exc:
            last_error = f"prism {label} network error: {exc}"
            log.warning("%s", last_error)
            continue

        if response.ok:
            try:
                payload = response.json()
            except ValueError:
                last_error = f"prism {label} returned non-JSON body"
                log.warning("%s", last_error)
                continue
            parsed = parse_prism_answer(payload)
            if parsed["end_of_turn"] is None:
                log.warning(
                    "prism %s succeeded but end_of_turn was missing; keys=%s",
                    label,
                    parsed["raw_keys"],
                )
            else:
                log.info(
                    "prism %s ok in %.1f ms (end_of_turn=%s)",
                    label,
                    elapsed_ms,
                    parsed["end_of_turn"],
                )
            return {
                "ok": True,
                "schema": label,
                "latency_ms": elapsed_ms,
                "decision": parsed,
                "error": None,
            }

        last_error = (
            f"prism {label} HTTP {response.status_code}: {error_detail(response)}"
        )
        log.warning("%s", last_error)
        if response.status_code not in {400, 404, 422}:
            break

    log.error("prism unavailable, continuing sequential baseline: %s", last_error)
    return {
        "ok": False,
        "schema": None,
        "latency_ms": None,
        "decision": None,
        "error": last_error,
    }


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


def call_llm(api_key: str, text: str) -> dict[str, Any]:
    body = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.6,
        "max_tokens": 120,
    }
    try:
        response, elapsed_ms = post_json(CHAT_URL, api_key, body)
    except requests.RequestException as exc:
        error = f"llm network error: {exc}"
        log.error("%s", error)
        return {"ok": False, "latency_ms": None, "text": None, "error": error}

    if not response.ok:
        error = f"llm HTTP {response.status_code}: {error_detail(response)}"
        log.error("%s", error)
        return {"ok": False, "latency_ms": elapsed_ms, "text": None, "error": error}

    try:
        reply = extract_chat_text(response.json())
    except (ValueError, TypeError) as exc:
        error = f"llm schema error: {exc}"
        log.error("%s", error)
        return {"ok": False, "latency_ms": elapsed_ms, "text": None, "error": error}

    log.info("llm ok in %.1f ms (%d chars)", elapsed_ms, len(reply))
    return {"ok": True, "latency_ms": elapsed_ms, "text": reply, "error": None}


def tts_bodies(text: str) -> list[tuple[str, dict[str, Any]]]:
    current = {
        "text": text,
        "language_code": TTS_LANGUAGE,
        "model": TTS_MODEL,
        "speaker": TTS_SPEAKER,
    }
    # Older Bulbul REST payloads used target_language_code / inputs.
    legacy = {
        "inputs": [text],
        "target_language_code": TTS_LANGUAGE,
        "model": TTS_MODEL,
        "speaker": TTS_SPEAKER,
    }
    return [("current", current), ("legacy", legacy)]


def extract_audio_b64(payload: dict[str, Any]) -> str | None:
    audios = payload.get("audios")
    if isinstance(audios, list) and audios:
        first = audios[0]
        if isinstance(first, str) and first:
            return first
    audio = payload.get("audio")
    if isinstance(audio, str) and audio:
        return audio
    return None


def call_tts(api_key: str, text: str) -> dict[str, Any]:
    last_error = "tts request failed"
    last_latency = None

    for label, body in tts_bodies(text):
        try:
            response, elapsed_ms = post_json(TTS_URL, api_key, body)
        except requests.RequestException as exc:
            last_error = f"tts {label} network error: {exc}"
            log.warning("%s", last_error)
            continue

        last_latency = elapsed_ms
        if response.ok:
            try:
                payload = response.json()
            except ValueError:
                last_error = f"tts {label} returned non-JSON body"
                log.warning("%s", last_error)
                continue
            audio_b64 = extract_audio_b64(payload)
            if not audio_b64:
                last_error = f"tts {label} response missing audio payload"
                log.warning("%s", last_error)
                continue
            log.info(
                "tts %s ok in %.1f ms (%d base64 chars)",
                label,
                elapsed_ms,
                len(audio_b64),
            )
            return {
                "ok": True,
                "schema": label,
                "latency_ms": elapsed_ms,
                "audio_chars": len(audio_b64),
                "error": None,
            }

        last_error = f"tts {label} HTTP {response.status_code}: {error_detail(response)}"
        log.warning("%s", last_error)
        if response.status_code not in {400, 404, 422}:
            break

    log.error("tts failed: %s", last_error)
    return {
        "ok": False,
        "schema": None,
        "latency_ms": last_latency,
        "audio_chars": 0,
        "error": last_error,
    }


def dry_run_turn(prompt: dict[str, str], index: int) -> dict[str, Any]:
    # Deterministic stand-in numbers so --dry-run can be checked without a key.
    prism_ms = 42.0 + index * 1.5
    llm_ms = 280.0 + index * 12.0
    tts_ms = 190.0 + index * 8.0
    total_ms = prism_ms + llm_ms + tts_ms
    reply = f"[dry-run] reply for {prompt['id']}"
    return {
        "id": prompt["id"],
        "prompt": prompt["text"],
        "reply": reply,
        "prism_ms": round(prism_ms, 2),
        "llm_ms": round(llm_ms, 2),
        "tts_ms": round(tts_ms, 2),
        "total_ms": round(total_ms, 2),
        "prism_ok": True,
        "llm_ok": True,
        "tts_ok": True,
        "prism_decision": {
            "end_of_turn": 0.94,
            "language": "hinglish",
            "interrupt": 0.04,
        },
        "errors": [],
        "dry_run": True,
    }


def run_turn(api_key: str, prompt: dict[str, str]) -> dict[str, Any]:
    errors: list[str] = []
    wall_started = time.perf_counter()

    prism = call_prism(api_key, prompt["text"])
    if prism["error"]:
        errors.append(prism["error"])

    llm = call_llm(api_key, prompt["text"])
    if llm["error"]:
        errors.append(llm["error"])

    reply = llm["text"] or "Sorry, main abhi jawab nahi de paya."
    tts = call_tts(api_key, reply)
    if tts["error"]:
        errors.append(tts["error"])

    wall_ms = (time.perf_counter() - wall_started) * 1000.0
    prism_ms = prism["latency_ms"]
    llm_ms = llm["latency_ms"]
    tts_ms = tts["latency_ms"]
    stage_values = [v for v in (prism_ms, llm_ms, tts_ms) if v is not None]
    total_ms = sum(stage_values) if stage_values else wall_ms

    return {
        "id": prompt["id"],
        "prompt": prompt["text"],
        "reply": llm["text"],
        "prism_ms": None if prism_ms is None else round(prism_ms, 2),
        "llm_ms": None if llm_ms is None else round(llm_ms, 2),
        "tts_ms": None if tts_ms is None else round(tts_ms, 2),
        "total_ms": round(total_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prism_ok": prism["ok"],
        "llm_ok": llm["ok"],
        "tts_ok": tts["ok"],
        "prism_schema": prism["schema"],
        "tts_schema": tts["schema"],
        "prism_decision": prism["decision"],
        "errors": errors,
        "dry_run": False,
    }


def summarize(turns: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("prism_ms", "llm_ms", "tts_ms", "total_ms"):
        values = [float(turn[key]) for turn in turns if turn.get(key) is not None]
        summary[key] = {
            "n": len(values),
            "p50": None if not values else round(percentile(values, 50) or 0.0, 2),
            "p95": None if not values else round(percentile(values, 95) or 0.0, 2),
            "mean": None if not values else round(float(np.mean(values)), 2),
        }
    summary["ok_turns"] = sum(
        1 for turn in turns if turn.get("llm_ok") and turn.get("tts_ok")
    )
    summary["n_turns"] = len(turns)
    return summary


def print_turn(turn: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        return "n/a" if value is None else f"{value:.1f}"

    print(
        f"{turn['id']}: prism_ms={fmt(turn['prism_ms'])}  "
        f"llm_ms={fmt(turn['llm_ms'])}  tts_ms={fmt(turn['tts_ms'])}  "
        f"total_ms={fmt(turn['total_ms'])}"
    )
    if turn.get("reply"):
        print(f"  reply: {turn['reply']}")
    for error in turn.get("errors") or []:
        print(f"  error: {error}")


def print_summary(summary: dict[str, Any]) -> None:
    print("\nSummary (ms)")
    print(f"{'stage':<10} {'n':>3} {'p50':>8} {'p95':>8} {'mean':>8}")
    for key in ("prism_ms", "llm_ms", "tts_ms", "total_ms"):
        row = summary[key]
        def fmt(value: Any) -> str:
            return "n/a" if value is None else f"{value:.1f}"
        print(
            f"{key:<10} {row['n']:>3} {fmt(row['p50']):>8} "
            f"{fmt(row['p95']):>8} {fmt(row['mean']):>8}"
        )
    print(f"ok turns: {summary['ok_turns']}/{summary['n_turns']}")


def write_results(payload: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    log.info("wrote %s", RESULTS_PATH)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the naive sequential VaaniStream REST baseline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip API calls and emit stand-in latencies. No API key required.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    load_dotenv()

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        log.error("SARVAM_API_KEY is not set. Export it, put it in .env, or pass --dry-run.")
        return 2

    mode = "dry-run" if args.dry_run else "live"
    print(f"VaaniStream naive sequential baseline ({mode})")
    print(f"models: {PRISM_MODEL} -> {CHAT_MODEL} -> {TTS_MODEL}")

    turns: list[dict[str, Any]] = []
    for index, prompt in enumerate(PROMPTS):
        print(f"\n[{index + 1}/{len(PROMPTS)}] {prompt['text']}")
        if args.dry_run:
            turn = dry_run_turn(prompt, index)
        else:
            turn = run_turn(api_key, prompt)
        turns.append(turn)
        print_turn(turn)

    summary = summarize(turns)
    print_summary(summary)

    payload = {
        "project": "VaaniStream",
        "mode": mode,
        "pipeline": "naive-sequential",
        "models": {
            "prism": PRISM_MODEL,
            "llm": CHAT_MODEL,
            "tts": TTS_MODEL,
        },
        "endpoints": {
            "prism": PRISM_URL,
            "llm": CHAT_URL,
            "tts": TTS_URL,
        },
        "turns": turns,
        "summary": summary,
    }
    write_results(payload)
    print(f"\nWrote {RESULTS_PATH}")

    if args.dry_run:
        return 0
    if summary["ok_turns"] == 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
