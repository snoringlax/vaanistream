"""Ten Indic languages supported by Saaras STT and Bulbul TTS."""

from __future__ import annotations

from typing import Any

from vaanistream.config import INDIC_LANGUAGE_CODES

LANGUAGES: list[dict[str, Any]] = [
    {
        "code": "hi-IN",
        "name": "Hindi",
        "native": "हिन्दी",
        "mix": "Hinglish",
        "markers": ("kya", "hai", "mein", "nahi", "hogi", "karun", "baje", "aur", "matlab"),
    },
    {
        "code": "ta-IN",
        "name": "Tamil",
        "native": "தமிழ்",
        "mix": "Tanglish",
        "markers": ("enna", "pannunga", "varala", "irukku", "la", "unga", "konjam"),
    },
    {
        "code": "te-IN",
        "name": "Telugu",
        "native": "తెలుగు",
        "mix": "Tenglish",
        "markers": ("enti", "cheyandi", "undi", "ledu", "kavali", "cheppandi"),
    },
    {
        "code": "kn-IN",
        "name": "Kannada",
        "native": "ಕನ್ನಡ",
        "mix": "Kanglish",
        "markers": ("enu", "madi", "ide", "illa", "beku", "heli"),
    },
    {
        "code": "bn-IN",
        "name": "Bengali",
        "native": "বাংলা",
        "mix": "Banglish",
        "markers": ("ki", "ache", "nei", "korbo", "bolo", "ekhon"),
    },
    {
        "code": "mr-IN",
        "name": "Marathi",
        "native": "मराठी",
        "mix": "Marathi-English",
        "markers": ("kay", "aahe", "nahi", "kara", "sanga", "mala"),
    },
    {
        "code": "gu-IN",
        "name": "Gujarati",
        "native": "ગુજરાતી",
        "mix": "Gujlish",
        "markers": ("shu", "chhe", "nathi", "karo", "kaho", "mane"),
    },
    {
        "code": "ml-IN",
        "name": "Malayalam",
        "native": "മലയാളം",
        "mix": "Manglish",
        "markers": ("entha", "aanu", "illa", "cheyyamo", "parayu", "undu"),
    },
    {
        "code": "pa-IN",
        "name": "Punjabi",
        "native": "ਪੰਜਾਬੀ",
        "mix": "Punjabi-English",
        "markers": ("ki", "hai", "nahi", "karo", "daso", "menu"),
    },
    {
        "code": "od-IN",
        "name": "Odia",
        "native": "ଓଡ଼ିଆ",
        "mix": "Odia-English",
        "markers": ("kana", "achi", "nahin", "karantu", "kuhantu", "mate"),
    },
]

LANGUAGE_BY_CODE = {item["code"]: item for item in LANGUAGES}

# Prism language-choice labels used by the Day-2 gate, mapped onto BCP-47.
PRISM_LANGUAGE_TO_CODE = {
    "hinglish": "hi-IN",
    "hindi": "hi-IN",
    "tamil": "ta-IN",
    "telugu": "te-IN",
    "kannada": "kn-IN",
    "bengali": "bn-IN",
    "marathi": "mr-IN",
    "gujarati": "gu-IN",
    "malayalam": "ml-IN",
    "punjabi": "pa-IN",
    "odia": "od-IN",
    "english": "en-IN",
    "other_indic": "hi-IN",
}


def language_codes() -> list[str]:
    return list(INDIC_LANGUAGE_CODES)


def language_info(code: str) -> dict[str, Any]:
    if code in LANGUAGE_BY_CODE:
        return LANGUAGE_BY_CODE[code]
    mapped = PRISM_LANGUAGE_TO_CODE.get(code)
    if mapped and mapped in LANGUAGE_BY_CODE:
        return LANGUAGE_BY_CODE[mapped]
    return LANGUAGE_BY_CODE["hi-IN"]


def normalize_language(code: str | None, default: str = "hi-IN") -> str:
    if not code:
        return default
    raw = str(code).strip()
    if raw in LANGUAGE_BY_CODE:
        return raw
    mapped = PRISM_LANGUAGE_TO_CODE.get(raw.lower())
    if mapped in LANGUAGE_BY_CODE:
        return mapped
    if raw.lower() in {"tamil", "ta"}:
        return "ta-IN"
    return default


def public_languages() -> list[dict[str, str]]:
    return [
        {
            "code": item["code"],
            "name": item["name"],
            "native": item["native"],
            "mix": item["mix"],
        }
        for item in LANGUAGES
    ]
