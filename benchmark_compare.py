#!/usr/bin/env python3
# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Nine-way latency bench: naive vs VaaniStream v1 through v8.

Naive waits for 600 ms of silence, then runs STT, a full LLM completion, and
full-utterance TTS. v1 scores Prism on the serial path. v2 overlaps Prism with
speculative LLM prefill. v3 also starts TTS on the first speculative clause
and holds playback until Prism confirms EOT.

--mock uses deterministic Day-2 live latency numbers. --live needs SARVAM_API_KEY.
--audio-live feeds cached Indic WAVs through saaras:v4 so STT is measured end-to-end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from vaanistream.audio_cache import ensure_prompt_audio
from vaanistream.clients import SarvamClients
from vaanistream.http_pool import close_shared_pool, get_shared_pool
from vaanistream.languages import language_codes, public_languages
from vaanistream.pipeline import PipelineMode, VoicePipeline, run_barge_in_probe
from vaanistream.prompts import all_prompts, eot_prompts, hesitation_prompts, public_prompt
from vaanistream.telemetry import STAGE_KEYS

RESULTS_PATH = Path("results/compare.json")
log = logging.getLogger("vaanistream.compare")

MODES = (
    PipelineMode.NAIVE,
    PipelineMode.VAANISTREAM_V1,
    PipelineMode.VAANISTREAM_V2,
    PipelineMode.VAANISTREAM_V3,
    PipelineMode.VAANISTREAM_V4,
    PipelineMode.VAANISTREAM_V5,
    PipelineMode.VAANISTREAM_V6,
    PipelineMode.VAANISTREAM_V7,
    PipelineMode.VAANISTREAM_V8,
    PipelineMode.VAANISTREAM_V9,
    PipelineMode.VAANISTREAM_V10,
    PipelineMode.VAANISTREAM_V11,
    PipelineMode.VAANISTREAM_V12,
    PipelineMode.VAANISTREAM_V13,
)
MODE_KEYS = (
    "naive",
    "vaanistream_v1",
    "vaanistream_v2",
    "vaanistream_v3",
    "vaanistream_v4",
    "vaanistream_v5",
    "vaanistream_v6",
    "vaanistream_v7",
    "vaanistream_v8",
    "vaanistream_v9",
    "vaanistream_v10",
    "vaanistream_v11",
    "vaanistream_v12",
    "vaanistream_v13",
)


def _language_list(language: str | None) -> list[str] | None:
    if not language:
        return None
    from vaanistream.languages import normalize_language

    from vaanistream.licensing import CommercialLicenseError

    codes = []
    for part in language.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            codes.append(normalize_language(token))
        except CommercialLicenseError as exc:
            raise SystemExit(str(exc)) from exc
    return codes or None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), q))


def summarize(turns: list[dict[str, Any]], eot_only: bool = True) -> dict[str, Any]:
    scored = [
        turn
        for turn in turns
        if (not eot_only) or turn.get("kind") != "hesitation"
    ]
    summary: dict[str, Any] = {}
    for key in STAGE_KEYS:
        values = [float(turn[key]) for turn in scored if turn.get(key) is not None]
        summary[key] = {
            "n": len(values),
            "p50": None if not values else round(percentile(values, 50) or 0.0, 2),
            "p95": None if not values else round(percentile(values, 95) or 0.0, 2),
            "p99": None if not values else round(percentile(values, 99) or 0.0, 2),
            "mean": None if not values else round(float(np.mean(values)), 2),
        }
    hesitation = [turn for turn in turns if turn.get("kind") == "hesitation"]
    cancels = sum(int(turn.get("speculative_cancels") or 0) for turn in turns)
    wasted = sum(int(turn.get("wasted_tokens") or 0) for turn in turns)
    wasted_tts = sum(int(turn.get("wasted_tts_chars") or 0) for turn in turns)
    summary["n_turns"] = len(turns)
    summary["ok_turns"] = sum(1 for turn in turns if not turn.get("errors") or turn.get("kind") == "hesitation")
    summary["cancelled_turns"] = sum(1 for turn in turns if turn.get("cancelled"))
    summary["eot_turns"] = sum(1 for turn in turns if turn.get("kind") != "hesitation")
    summary["hesitation_turns"] = len(hesitation)
    summary["speculative_cancels"] = cancels
    summary["wasted_tokens"] = wasted
    summary["wasted_tts_chars"] = wasted_tts
    summary["prefix_drift_cancels"] = sum(int(turn.get("prefix_drift_cancels") or 0) for turn in turns)
    fast_turns = sum(1 for turn in turns if turn.get("fast_path"))
    saved = sum(int(turn.get("prism_calls_saved") or 0) for turn in turns)
    false_commits = sum(1 for turn in turns if turn.get("false_early_commit"))
    hesitation_ok = sum(
        1
        for turn in hesitation
        if not turn.get("fast_path") and (turn.get("cancelled") or turn.get("speculative_cancels"))
    )
    summary["fast_path_rate"] = round(fast_turns / max(1, len(turns)), 4)
    summary["prism_calls_saved"] = saved
    summary["false_early_commit_rate"] = (
        0.0 if not hesitation else round(false_commits / len(hesitation), 4)
    )
    summary["hesitation_cancel_accuracy"] = (
        None if not hesitation else round(hesitation_ok / len(hesitation), 4)
    )
    summary["speculative_cancel_rate"] = (
        None if not hesitation else round(cancels / max(1, len(hesitation)), 4)
        if any(turn.get("speculative") for turn in turns)
        else 0.0
    )
    return summary


def per_language_summary(turns: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for code in language_codes():
        lang_turns = [turn for turn in turns if turn.get("language") == code]
        if not lang_turns:
            continue
        out[code] = summarize(lang_turns)
    return out


def print_mode_summary(mode: str, summary: dict[str, Any]) -> None:
    print(f"\n{mode} (ms)")
    print(f"{'stage':<24} {'n':>3} {'p50':>8} {'p95':>8} {'p99':>8} {'mean':>8}")
    for key in STAGE_KEYS:
        row = summary[key]
        def fmt(value: Any) -> str:
            return "n/a" if value is None else f"{value:.1f}"
        print(
            f"{key:<24} {row['n']:>3} {fmt(row['p50']):>8} "
            f"{fmt(row['p95']):>8} {fmt(row['p99']):>8} {fmt(row['mean']):>8}"
        )
    print(
        f"speculative_cancels={summary['speculative_cancels']}  "
        f"wasted_tokens={summary['wasted_tokens']}  "
        f"wasted_tts_chars={summary['wasted_tts_chars']}  "
        f"cancel_rate={summary['speculative_cancel_rate']}  "
        f"fast_path_rate={summary['fast_path_rate']}  "
        f"prism_saved={summary['prism_calls_saved']}  "
        f"false_early={summary['false_early_commit_rate']}"
    )


def print_comparison(summaries: dict[str, dict[str, Any]]) -> None:
    print("\nNaive vs v1 vs v2 vs v3  p50 / p95")
    header = (
        f"{'stage':<24} {'naive p50':>10} {'v1 p50':>10} {'v2 p50':>10} {'v3 p50':>10} "
        f"{'naive p95':>10} {'v1 p95':>10} {'v2 p95':>10} {'v3 p95':>10}"
    )
    print(header)
    for key in (
        "vad_ms",
        "prism_ms",
        "prism_overlap_ms",
        "stt_ms",
        "llm_ttft_ms",
        "tts_ttfb_ms",
        "tts_wait_after_eot_ms",
        "ttfa_ms",
        "total_ms",
    ):
        def fmt(mode: str, field: str) -> str:
            value = summaries[mode][key][field]
            return "n/a" if value is None else f"{value:.1f}"
        print(
            f"{key:<24} {fmt('naive', 'p50'):>10} {fmt('vaanistream_v1', 'p50'):>10} "
            f"{fmt('vaanistream_v2', 'p50'):>10} {fmt('vaanistream_v3', 'p50'):>10} "
            f"{fmt('naive', 'p95'):>10} {fmt('vaanistream_v1', 'p95'):>10} "
            f"{fmt('vaanistream_v2', 'p95'):>10} {fmt('vaanistream_v3', 'p95'):>10}"
        )


def print_pareto(summaries: dict[str, dict[str, Any]]) -> None:
    naive_p50 = summaries["naive"]["ttfa_ms"]["p50"]
    print("\n9-way Pareto")
    print(
        f"{'mode':<18} {'ttfa p50':>9} {'ttfa p95':>9} {'vs naive':>9} "
        f"{'tts wait':>9} {'fast':>7} {'hes_acc':>8} {'w_tok':>7} {'w_tts':>7}"
    )
    for mode in MODE_KEYS:
        summary = summaries[mode]
        ttfa = summary["ttfa_ms"]["p50"]
        ttfa95 = summary["ttfa_ms"]["p95"]
        wait = summary["tts_wait_after_eot_ms"]["p50"]
        delta = None if ttfa is None or naive_p50 is None else ttfa - naive_p50
        acc = summary.get("hesitation_cancel_accuracy")
        print(
            f"{mode:<18} {('n/a' if ttfa is None else f'{ttfa:.1f}'):>9} "
            f"{('n/a' if ttfa95 is None else f'{ttfa95:.1f}'):>9} "
            f"{('n/a' if delta is None else f'{delta:.1f}'):>9} "
            f"{('n/a' if wait is None else f'{wait:.1f}'):>9} "
            f"{summary.get('fast_path_rate', 0)!s:>7} "
            f"{('n/a' if acc is None else f'{acc:.2f}'):>8} "
            f"{summary['wasted_tokens']:>7} "
            f"{summary['wasted_tts_chars']:>7}"
        )


def print_language_table(by_mode: dict[str, list[dict[str, Any]]]) -> None:
    print("\nPer-language TTFA p50 (EOT turns)")
    print(f"{'lang':<8} {'naive':>10} {'v1':>10} {'v2':>10} {'v3':>10} {'v4':>10} {'v5':>10} {'v6':>10} {'v7':>10} {'v8':>10}")
    for code in language_codes():
        cells = []
        for mode in MODE_KEYS:
            lang_turns = [
                turn
                for turn in by_mode[mode]
                if turn.get("language") == code and turn.get("kind") != "hesitation"
            ]
            values = [float(turn["ttfa_ms"]) for turn in lang_turns if turn.get("ttfa_ms") is not None]
            cells.append("n/a" if not values else f"{percentile(values, 50):.1f}")
        print(
            f"{code:<8} {cells[0]:>10} {cells[1]:>10} {cells[2]:>10} {cells[3]:>10} {cells[4]:>10} {cells[5]:>10} {cells[6]:>10} {cells[7]:>10} {cells[8]:>10}"
        )


def mode_key(mode: PipelineMode) -> str:
    if mode == PipelineMode.NAIVE:
        return "naive"
    if mode == PipelineMode.VAANISTREAM_V13:
        return "vaanistream_v13"
    if mode == PipelineMode.VAANISTREAM_V12:
        return "vaanistream_v12"
    if mode == PipelineMode.VAANISTREAM_V11:
        return "vaanistream_v11"
    if mode == PipelineMode.VAANISTREAM_V10:
        return "vaanistream_v10"
    if mode == PipelineMode.VAANISTREAM_V9:
        return "vaanistream_v9"
    if mode == PipelineMode.VAANISTREAM_V8:
        return "vaanistream_v8"
    if mode == PipelineMode.VAANISTREAM_V7:
        return "vaanistream_v7"
    if mode == PipelineMode.VAANISTREAM_V6:
        return "vaanistream_v6"
    if mode == PipelineMode.VAANISTREAM_V5:
        return "vaanistream_v5"
    if mode == PipelineMode.VAANISTREAM_V4:
        return "vaanistream_v4"
    if mode == PipelineMode.VAANISTREAM_V3:
        return "vaanistream_v3"
    if mode == PipelineMode.VAANISTREAM_V2:
        return "vaanistream_v2"
    return "vaanistream_v1"


async def run_mode(
    mode: PipelineMode,
    api_key: str,
    mock: bool,
    debias: bool,
    language: str | None = None,
    audio_live: bool = False,
) -> list[dict[str, Any]]:
    pipeline = VoicePipeline(api_key=api_key, dry_run=mock, debias=debias, mode=mode)
    turns: list[dict[str, Any]] = []
    languages = _language_list(language)
    catalog = all_prompts()
    prompts = catalog if not languages else [p for p in catalog if p["language"] in languages]
    cache_clients = None
    if audio_live and not mock and api_key:
        cache_clients = SarvamClients(api_key, pool=get_shared_pool())
    try:
        for index, prompt in enumerate(prompts):
            print(f"  [{pipeline._canonical_mode()} {index + 1}/{len(prompts)}] {prompt['id']}")
            if audio_live:
                if mock and pipeline.mock is not None:
                    async def _transcribe(pcm, language_code="hi-IN", mode="codemix", _prompt=prompt):
                        return {
                            "transcript": str(_prompt["text"]),
                            "language_code": language_code,
                            "latency_ms": 410.0,
                        }
                    pipeline.mock.transcribe = _transcribe  # type: ignore[method-assign]
                pcm = await ensure_prompt_audio(prompt, clients=cache_clients, mock=mock or not api_key)
                telemetry = await pipeline.run_turn(
                    pcm=pcm,
                    transcript_hint=str(prompt["text"]),
                    prompt_id=str(prompt["id"]),
                    language=str(prompt.get("language") or "hi-IN"),
                    tts_language=str(prompt.get("tts_language") or prompt.get("language") or "hi-IN"),
                    index=index,
                    skip_stt=False,
                    kind=str(prompt.get("kind") or ("eot" if prompt.get("eot", True) else "hesitation")),
                    expected_eot=bool(prompt.get("eot", True)),
                )
            else:
                telemetry = await pipeline.run_prompt_turn(prompt, index=index)
            row = telemetry.to_dict()
            turns.append(row)
            ttfa = row.get("ttfa_ms")
            extra = ""
            if row.get("speculative_cancels"):
                extra = (
                    f"  cancel wasted_tokens={row.get('wasted_tokens')}"
                    f" wasted_tts_chars={row.get('wasted_tts_chars')}"
                )
            print(
                f"    ttfa_ms={ttfa if ttfa is not None else 'n/a'}  "
                f"eot={row.get('eot_confirmed')}  reply={row.get('reply')}{extra}"
            )
            for error in row.get("errors") or []:
                print(f"    note: {error}")
    finally:
        await pipeline.aclose()
        if cache_clients is not None:
            await cache_clients.aclose()
    return turns


async def run_compare(
    dry_run: bool,
    debias: bool,
    api_key: str,
    language: str | None = None,
    audio_live: bool = False,
    modes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    mock = dry_run
    selected = MODES if not modes else tuple(m for m in MODES if mode_key(m) in modes or m.value in modes)
    selected_keys = tuple(mode_key(m) for m in selected)
    print("VaaniStream 9-way comparison: naive vs v1 vs v2 vs v3 vs v4 vs v5 vs v6 vs v7 vs v8")
    print(f"mode: {'audio-live' if audio_live and not mock else ('mock' if mock else 'live')}")
    if language:
        print(f"language: {language}")

    by_mode: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    try:
        for mode in selected:
            turns = await run_mode(
                mode,
                api_key,
                mock,
                debias=debias if mode != PipelineMode.NAIVE else False,
                language=language,
                audio_live=audio_live,
            )
            key = mode_key(mode)
            by_mode[key] = turns
            summaries[key] = summarize(turns)
            summaries[key]["by_language"] = per_language_summary(turns)

        barge_pipeline = VoicePipeline(api_key=api_key, dry_run=True, mode=PipelineMode.VAANISTREAM_V8)
        barge_in_ms = await run_barge_in_probe(barge_pipeline)
        await barge_pipeline.aclose()
    finally:
        if not mock:
            await close_shared_pool()

    for key in selected_keys:
        print_mode_summary(key, summaries[key])
    if all(k in summaries for k in MODE_KEYS):
        print_comparison(summaries)
        print_language_table(by_mode)
        print_pareto(summaries)
    print("\nPareto (time to first audio)")
    naive_p50 = summaries.get("naive", {}).get("ttfa_ms", {}).get("p50")
    for key in selected_keys:
        s_ = summaries[key]
        p50 = s_["ttfa_ms"]["p50"]
        speed = None if not p50 or naive_p50 is None else naive_p50 / p50
        print(
            f"{key:<18} ttfa p50={p50} p95={s_['ttfa_ms']['p95']} "
            f"speedup_vs_naive={None if speed is None else round(speed, 2)} "
            f"hesitation_cancel_accuracy={s_.get('hesitation_cancel_accuracy')} "
            f"wasted_tokens={s_['wasted_tokens']} wasted_tts_chars={s_['wasted_tts_chars']} "
            f"prism_calls_saved={s_.get('prism_calls_saved')} prism_p50={s_['prism_ms']['p50']}"
        )

    v2_ttfa = summaries.get("vaanistream_v2", {}).get("ttfa_ms", {}).get("p50")
    v3_ttfa = summaries.get("vaanistream_v3", {}).get("ttfa_ms", {}).get("p50")
    overlap = summaries.get("vaanistream_v3", {}).get("prism_overlap_ms", {}).get("p50")
    tts_wait = summaries.get("vaanistream_v3", {}).get("tts_wait_after_eot_ms", {}).get("p50")
    print(f"\nprism overlap savings p50: {overlap} ms")
    print(f"v3 TTS wait after EOT confirm p50: {tts_wait} ms")
    if v2_ttfa is not None and v3_ttfa is not None:
        print(f"v3 TTFA p50 vs v2: {v2_ttfa:.1f} -> {v3_ttfa:.1f} ms")
    print(f"barge-in cancel probe: {barge_in_ms:.2f} ms")

    payload = {
        "project": "VaaniStream",
        "mode": "audio-live" if audio_live and not mock else ("mock" if mock else "live"),
        "audio_live": audio_live,
        "debias": debias,
        "language": language,
        "languages": public_languages(),
        "prompts": [public_prompt(prompt) for prompt in all_prompts()],
        "eot_prompt_ids": [
            prompt["id"]
            for prompt in eot_prompts()
            if not _language_list(language) or prompt["language"] in _language_list(language)
        ],
        "hesitation_prompt_ids": [
            prompt["id"]
            for prompt in hesitation_prompts()
            if not _language_list(language) or prompt["language"] in _language_list(language)
        ],
        **{
            key: {"turns": by_mode[key], "summary": summaries[key]}
            for key in selected_keys
        },
        **(
            {"vaanistream": {"turns": by_mode["vaanistream_v1"], "summary": summaries["vaanistream_v1"]}}
            if "vaanistream_v1" in by_mode
            else {}
        ),
        "prism_overlap_savings_ms": overlap,
        "tts_wait_after_eot_ms": tts_wait,
        "pareto": {
            key: {
                "ttfa_p50_ms": summaries[key]["ttfa_ms"]["p50"],
                "speculative_cancel_rate": summaries[key]["speculative_cancel_rate"],
                "wasted_tokens": summaries[key]["wasted_tokens"],
                "wasted_tts_chars": summaries[key]["wasted_tts_chars"],
            }
            for key in selected_keys
        },
        "modes_run": list(selected_keys),
        "barge_in_ms": round(barge_in_ms, 2),
        "day2_live_reference": {
            "naive_ttfa_p50_ms": 5000.5,
            "naive_ttfa_p95_ms": 6065.5,
            "naive_tts_ttfb_p50_ms": 3162.4,
            "v1_ttfa_p50_ms": 3922.3,
            "v1_ttfa_p95_ms": 4052.4,
            "v1_tts_ttfb_p50_ms": 1298.8,
            "prism_p50_ms": 1315.2,
            "prism_p95_ms": 1466.3,
        },
    }
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare naive, VaaniStream v1 through v8 latency."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Deterministic offline mode with Day-2 live simulated latencies.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --mock.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call real Sarvam APIs. Requires SARVAM_API_KEY.",
    )
    parser.add_argument(
        "--audio-live",
        action="store_true",
        help="Feed cached Indic WAVs through saaras:v4 STT. Requires SARVAM_API_KEY unless --mock.",
    )
    parser.add_argument(
        "--debias",
        action="store_true",
        help="Average Prism scores from forward and reversed option order.",
    )
    parser.add_argument(
        "--language",
        help="Restrict the bench to one or more language codes, e.g. ta-IN or hi-IN,ta-IN.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument(
        "--modes",
        help="Comma-separated subset of modes to run, e.g. naive,v7,v8,v9. Default: all.",
    )
    parser.add_argument(
        "--output",
        help="Where to write the JSON results (default results/compare.json).",
    )
    return parser.parse_args(argv)


def _parse_modes(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    from vaanistream.config import canonical_mode

    return tuple(canonical_mode(part.strip()) for part in raw.split(",") if part.strip())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    mock = bool(args.mock or args.dry_run or (not args.live and not args.audio_live and not api_key))
    if args.live or args.audio_live:
        mock = bool(args.mock or args.dry_run)
    if not mock and not api_key:
        log.error("SARVAM_API_KEY is not set. Export it, put it in .env, or pass --mock.")
        return 2

    payload = asyncio.run(
        run_compare(
            mock,
            args.debias,
            api_key,
            language=args.language,
            audio_live=bool(args.audio_live),
            modes=_parse_modes(args.modes),
        )
    )
    out_path = Path(args.output) if args.output else RESULTS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {out_path}")

    if mock:
        return 0
    ok = all(payload[key]["summary"]["ok_turns"] > 0 for key in payload.get("modes_run", MODE_KEYS))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
