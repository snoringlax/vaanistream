"""Curated Hinglish, Hindi, and Tamil-English turns for the Day-2 bench."""

from __future__ import annotations

from typing import Any

PROMPTS: list[dict[str, Any]] = [
    {
        "id": "hinglish-redis",
        "text": "Bhai Redis aur Memcached mein kya difference hai? Short mein batao.",
        "language": "hinglish",
        "tts_language": "hi-IN",
        "reply": (
            "Simple hai — Redis data structures aur persistence deta hai, "
            "Memcached sirf cache hai."
        ),
        "speech_ms": 720,
        "freq_hz": 170.0,
    },
    {
        "id": "hinglish-booking",
        "text": "Kal subah 9 baje ke liye ek cab book karni hai airport ke liye.",
        "language": "hinglish",
        "tts_language": "hi-IN",
        "reply": "Theek hai, kal subah 9 baje airport ke liye cab hold kar deta hoon.",
        "speech_ms": 680,
        "freq_hz": 190.0,
    },
    {
        "id": "hindi-weather",
        "text": "Aaj Delhi mein mausam kaisa rahega? Baarish hogi kya?",
        "language": "hindi",
        "tts_language": "hi-IN",
        "reply": "Aaj Delhi mein mausam saaf rahega, baarish ke chances kam hain.",
        "speech_ms": 640,
        "freq_hz": 160.0,
    },
    {
        "id": "hinglish-otp",
        "text": "Mera OTP nahi aa raha, do minute ho gaye. Ab kya karun?",
        "language": "hinglish",
        "tts_language": "hi-IN",
        "reply": "OTP resend try karo, aur spam folder bhi check kar lo.",
        "speech_ms": 700,
        "freq_hz": 200.0,
    },
    {
        "id": "tamil-mix-support",
        "text": "En order status enna? Tracking ID SMS la varala, please check pannunga.",
        "language": "tamil",
        "tts_language": "ta-IN",
        "reply": "Order packed status la irukku, tracking ID konjam neram la SMS varum.",
        "speech_ms": 760,
        "freq_hz": 185.0,
    },
]


def prompt_by_id(prompt_id: str) -> dict[str, Any]:
    for prompt in PROMPTS:
        if prompt["id"] == prompt_id:
            return prompt
    raise KeyError(prompt_id)
