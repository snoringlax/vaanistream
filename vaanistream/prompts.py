# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Demo turns for the free VaaniStream languages: Hindi and English.

Each language has a true end-of-turn prompt and a mid-utterance hesitation.
Hesitation turns exist so speculative modes can measure cancels and wasted tokens.
Paid-language demo prompts ship only with the commercial module.
"""

from __future__ import annotations

from typing import Any

from vaanistream.languages import language_codes, normalize_language
from vaanistream.licensing import CommercialLicenseError, is_paid_language, load_commercial_plugin

PROMPTS: list[dict[str, Any]] = [
    {
        "id": "hi-IN-eot-redis",
        "legacy_ids": ("hinglish-redis",),
        "text": "Bhai Redis aur Memcached mein kya difference hai? Short mein batao.",
        "language": "hi-IN",
        "tts_language": "hi-IN",
        "kind": "eot",
        "eot": True,
        "reply": (
            "Simple hai — Redis data structures aur persistence deta hai, "
            "Memcached sirf cache hai."
        ),
        "speech_ms": 720,
        "freq_hz": 170.0,
    },
    {
        "id": "hi-IN-hesitation",
        "text": "Bhai Redis aur Memcached mein, matlab...",
        "language": "hi-IN",
        "tts_language": "hi-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Haan, bolo, main sun raha hoon.",
        "speech_ms": 540,
        "freq_hz": 172.0,
    },
    {
        "id": "hi-IN-eot-booking",
        "legacy_ids": ("hinglish-booking", "hindi-weather", "hinglish-otp"),
        "text": "Kal subah 9 baje ke liye ek cab book karni hai airport ke liye.",
        "language": "hi-IN",
        "tts_language": "hi-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Theek hai, kal subah 9 baje airport ke liye cab hold kar deta hoon.",
        "speech_ms": 680,
        "freq_hz": 190.0,
    },
    {
        "id": "en-IN-eot-balance",
        "text": "What is my account balance? Please read the last three transactions.",
        "language": "en-IN",
        "tts_language": "en-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Your available balance is ready, and I can read the last three transactions.",
        "speech_ms": 700,
        "freq_hz": 165.0,
    },
    {
        "id": "en-IN-hesitation",
        "text": "I wanted to ask about my refund, umm...",
        "language": "en-IN",
        "tts_language": "en-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Sure, go ahead. I am listening.",
        "speech_ms": 520,
        "freq_hz": 168.0,
    },
]


def _plugin_prompts() -> list[dict[str, Any]]:
    plugin = load_commercial_plugin()
    if plugin is None:
        return []
    extra = getattr(plugin, "paid_prompts", None)
    if callable(extra):
        return list(extra())
    return []


def all_prompts() -> list[dict[str, Any]]:
    return list(PROMPTS) + _plugin_prompts()


def prompt_by_id(prompt_id: str) -> dict[str, Any]:
    for prompt in all_prompts():
        if prompt["id"] == prompt_id:
            return prompt
        if prompt_id in (prompt.get("legacy_ids") or ()):
            return prompt
    raise KeyError(prompt_id)


def prompts_for_language(language: str | None) -> list[dict[str, Any]]:
    catalog = all_prompts()
    if not language:
        return list(catalog)
    raw = str(language).strip()
    if is_paid_language(raw) or raw.lower() in {
        "tamil",
        "telugu",
        "kannada",
        "bengali",
        "marathi",
        "gujarati",
        "malayalam",
        "punjabi",
        "odia",
    }:
        code = normalize_language(raw)
        return [prompt for prompt in catalog if prompt["language"] == code]
    code = normalize_language(language)
    return [prompt for prompt in catalog if prompt["language"] == code]


def eot_prompts(language: str | None = None) -> list[dict[str, Any]]:
    return [prompt for prompt in prompts_for_language(language) if prompt.get("eot")]


def hesitation_prompts(language: str | None = None) -> list[dict[str, Any]]:
    return [prompt for prompt in prompts_for_language(language) if not prompt.get("eot")]


def languages_covered() -> list[str]:
    found = {str(prompt["language"]) for prompt in all_prompts()}
    return [code for code in language_codes() if code in found]


def public_prompt(prompt: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": prompt["id"],
        "text": prompt["text"],
        "language": prompt["language"],
        "kind": prompt.get("kind") or ("eot" if prompt.get("eot") else "hesitation"),
        "eot": bool(prompt.get("eot")),
    }
