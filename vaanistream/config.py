"""Shared endpoints, model IDs, and pipeline defaults."""

from __future__ import annotations

API_BASE = "https://api.sarvam.ai"

PRISM_URL = f"{API_BASE}/v2/systemone"
CHAT_URL_V2 = f"{API_BASE}/v2/chat/completions"
CHAT_URL_V1 = f"{API_BASE}/v1/chat/completions"
TTS_URL = f"{API_BASE}/text-to-speech"
TTS_STREAM_URL = f"{API_BASE}/text-to-speech/stream"
STT_URL = f"{API_BASE}/speech-to-text"
STT_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

PRISM_MODEL = "sarvam-prism"
CHAT_MODEL = "sarvam-105b-conversations"
TTS_MODEL = "bulbul:v4-flash"
STT_MODEL = "saaras:v4"
TTS_SPEAKER = "shubh_enhi_ads"

SAMPLE_RATE = 16_000
FRAME_MS = 20
NAIVE_SILENCE_MS = 600
SHORT_PAUSE_MS = 180
LONG_SILENCE_MS = 600

SYSTEM_PROMPT = (
    "You are a concise Indian-language voice assistant. "
    "Reply in the same language mix as the user, in one or two short spoken sentences. "
    "Do not use markdown, lists, or emoji."
)

LANGUAGE_TO_TTS = {
    "hinglish": "hi-IN",
    "hindi": "hi-IN",
    "english": "en-IN",
    "tamil": "ta-IN",
    "other_indic": "hi-IN",
    "ta-IN": "ta-IN",
    "hi-IN": "hi-IN",
    "en-IN": "en-IN",
}
