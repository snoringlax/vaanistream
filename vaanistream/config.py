# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Shared endpoints, model IDs, and pipeline defaults."""

from __future__ import annotations

API_BASE = "https://api.sarvam.ai"

PRISM_URL = f"{API_BASE}/v2/systemone"
CHAT_URL_V2 = f"{API_BASE}/v2/chat/completions"
CHAT_URL_V1 = f"{API_BASE}/v1/chat/completions"
TTS_URL = f"{API_BASE}/text-to-speech"
TTS_STREAM_URL = f"{API_BASE}/text-to-speech/stream"
TTS_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"
STT_URL = f"{API_BASE}/speech-to-text"
STT_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
STT_STREAM_WS_URL = "wss://api.sarvam.ai/speech-to-text/ws"

PRISM_MODEL = "sarvam-prism"
CHAT_MODEL = "sarvam-105b-conversations"
TTS_MODEL = "bulbul:v4-flash"
STT_MODEL = "saaras:v4"
TTS_SPEAKER = "shubh_enhi_ads"

SAMPLE_RATE = 16_000
FRAME_MS = 20
NAIVE_SILENCE_MS = 600
SHORT_PAUSE_MS = 180
PRE_VAD_PAUSE_MS = 90
PREFILL_LEAD_MS = 180
STT_FRAME_MS = 40
STABILITY_HOLD_MS = 70
ADAPTIVE_FLUSH_WORDS = 8
ADAPTIVE_FLUSH_MS = 220
LONG_SILENCE_MS = 600
EOT_THRESHOLD = 0.62

SYSTEM_PROMPT = (
    "You are a concise Indian-language voice assistant. "
    "Reply in the same language mix as the user, in one or two short spoken sentences. "
    "Do not use markdown, lists, or emoji."
)

# Fixed prefix so provider KV cache can hit across turns. Keep the opening clause short.
V6_SYSTEM_PROMPT = "Voice reply. Same language. One short sentence. Start with the answer."

# Free build language codes. Hindi and English ship under Apache 2.0.
# The other Indic codes remain valid Sarvam API identifiers, but VaaniStream
# turn detection for those languages is a commercial module.
FREE_LANGUAGE_CODES = (
    "hi-IN",
    "en-IN",
)
PAID_LANGUAGE_CODES = (
    "ta-IN",
    "te-IN",
    "kn-IN",
    "bn-IN",
    "mr-IN",
    "gu-IN",
    "ml-IN",
    "pa-IN",
    "od-IN",
)
# Sarvam Saaras and Bulbul accept these Indic codes. Odia is od-IN on REST
# speech recognition and synthesis (or-IN is the realtime spelling).
INDIC_LANGUAGE_CODES = FREE_LANGUAGE_CODES + PAID_LANGUAGE_CODES

LANGUAGE_TO_TTS = {
    "hinglish": "hi-IN",
    "hindi": "hi-IN",
    "english": "en-IN",
    "tamil": "ta-IN",
    "telugu": "te-IN",
    "kannada": "kn-IN",
    "bengali": "bn-IN",
    "marathi": "mr-IN",
    "gujarati": "gu-IN",
    "malayalam": "ml-IN",
    "punjabi": "pa-IN",
    "odia": "od-IN",
    "other_indic": "hi-IN",
    "ta-IN": "ta-IN",
    "hi-IN": "hi-IN",
    "te-IN": "te-IN",
    "kn-IN": "kn-IN",
    "bn-IN": "bn-IN",
    "mr-IN": "mr-IN",
    "gu-IN": "gu-IN",
    "ml-IN": "ml-IN",
    "pa-IN": "pa-IN",
    "od-IN": "od-IN",
    "en-IN": "en-IN",
}

# Day-2 live public-API observations used by --mock / replay.
# Prism p50 1315.2 ms is the serial bottleneck v2 overlaps with LLM prefill.
MOCK_LIVE = {
    "naive": {
        "vad_ms": 600.0,
        "prism_ms": 0.0,
        "stt_ms": 412.0,
        "llm_ttft_ms": 826.1,
        "llm_full_ms": 826.1,
        "tts_ttfb_ms": 3162.4,
        "ttfa_p50_ms": 5000.5,
        "ttfa_p95_ms": 6065.5,
    },
    "vaanistream_v1": {
        "vad_ms": 180.0,
        "prism_ms": 1315.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "tts_ttfb_ms": 1298.8,
        "ttfa_p50_ms": 3922.3,
        "ttfa_p95_ms": 4052.4,
    },
    "vaanistream_v2": {
        "vad_ms": 180.0,
        "prism_ms": 1315.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "tts_ttfb_ms": 1298.8,
    },
    "vaanistream_v3": {
        "vad_ms": 180.0,
        "prism_ms": 1315.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "tts_ttfb_ms": 1298.8,
    },
    "vaanistream_v4": {
        "vad_ms": 180.0,
        "prism_ms": 0.0,
        "local_eot_ms": 1.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "llm_micro_ms": 412.0,
        "tts_ttfb_ms": 618.0,
        "prism_fallback_ms": 1315.2,
    },
    "vaanistream_v5": {
        "vad_ms": 90.0,
        "prism_ms": 1315.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
    },
    "vaanistream_v6": {
        "vad_ms": 90.0,
        "prism_ms": 1315.2,
        "stt_ms": 410.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v7": {
        "vad_ms": 90.0,
        "prism_ms": 1315.2,
        "stt_ms": 180.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v13": {
        "vad_ms": 60.0,
        "prism_ms": 0.17,
        "stt_ms": 20.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v12": {
        "vad_ms": 60.0,
        "prism_ms": 0.17,
        "stt_ms": 40.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v11": {
        "vad_ms": 90.0,
        "prism_ms": 0.17,
        "stt_ms": 60.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v10": {
        "vad_ms": 90.0,
        "prism_ms": 0.17,
        "stt_ms": 120.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v9": {
        "vad_ms": 90.0,
        "prism_ms": 0.17,
        "stt_ms": 120.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "vaanistream_v8": {
        "vad_ms": 90.0,
        "prism_ms": 1315.2,
        "stt_ms": 120.0,
        "llm_ttft_ms": 718.3,
        "first_chunk_ms": 520.0,
        "tts_ttfb_ms": 286.0,
        "prefill_lead_ms": 180.0,
    },
    "prism_p95_ms": 1466.3,
}

MODE_ALIASES = {
    "naive": "naive",
    "serial": "naive",
    "vaanistream": "vaanistream_v1",
    "vaanistream_v1": "vaanistream_v1",
    "v1": "vaanistream_v1",
    "vaanistream_v2": "vaanistream_v2",
    "v2": "vaanistream_v2",
    "speculative": "vaanistream_v2",
    "vaanistream_v3": "vaanistream_v3",
    "v3": "vaanistream_v3",
    "gated": "vaanistream_v3",
    "vaanistream_v4": "vaanistream_v4",
    "v4": "vaanistream_v4",
    "micro": "vaanistream_v4",
    "vaanistream_v5": "vaanistream_v5",
    "v5": "vaanistream_v5",
    "adaptive": "vaanistream_v5",
    "vaanistream_v6": "vaanistream_v6",
    "v6": "vaanistream_v6",
    "presilence": "vaanistream_v6",
    "vaanistream_v7": "vaanistream_v7",
    "v7": "vaanistream_v7",
    "streamstt": "vaanistream_v7",
    "vaanistream_v8": "vaanistream_v8",
    "v8": "vaanistream_v8",
    "stable": "vaanistream_v8",
    "vaanistream_v9": "vaanistream_v9",
    "v9": "vaanistream_v9",
    "pipeline_v9": "vaanistream_v9",
    "vaanistream_v10": "vaanistream_v10",
    "v10": "vaanistream_v10",
    "pipeline_v10": "vaanistream_v10",
    "vaanistream_v11": "vaanistream_v11",
    "v11": "vaanistream_v11",
    "pipeline_v11": "vaanistream_v11",
    "vaanistream_v12": "vaanistream_v12",
    "v12": "vaanistream_v12",
    "pipeline_v12": "vaanistream_v12",
    "vaanistream_v13": "vaanistream_v13",
    "v13": "vaanistream_v13",
    "pipeline_v13": "vaanistream_v13",
}


def canonical_mode(mode: str | None) -> str:
    key = (mode or "vaanistream_v8").strip().lower()
    if key not in MODE_ALIASES:
        raise ValueError(f"unknown pipeline mode: {mode}")
    return MODE_ALIASES[key]
