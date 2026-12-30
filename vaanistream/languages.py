# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Language catalog for the free VaaniStream build.

Hindi and English ship in the free core. The other nine language entries
from the original ten-language catalog are commercial. Their display
metadata lives in the optional ``vaanistream_pro`` package.
"""

from __future__ import annotations

from typing import Any

from vaanistream.licensing import (
    FREE_LANGUAGE_CODES,
    PAID_LANGUAGE_CODES,
    PAID_LANGUAGE_NAMES,
    CommercialLicenseError,
    available_language_codes,
    commercial_plugin_loaded,
    is_paid_language,
    load_commercial_plugin,
    require_language,
)

# Free languages. Hindi covers Hindi and Hinglish speech.
FREE_LANGUAGES: list[dict[str, Any]] = [
    {
        "code": "hi-IN",
        "name": "Hindi",
        "native": "हिन्दी",
        "mix": "Hinglish",
        "markers": ("kya", "hai", "mein", "nahi", "hogi", "karun", "baje", "aur", "matlab"),
        "tier": "free",
    },
    {
        "code": "en-IN",
        "name": "English",
        "native": "English",
        "mix": "Indian English",
        "markers": ("what", "please", "account", "refund", "ticket", "order"),
        "tier": "free",
    },
]

# Prism language-choice labels used by the Day-2 gate, mapped onto BCP-47.
PRISM_LANGUAGE_TO_CODE = {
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
}


def _paid_language_stubs() -> list[dict[str, Any]]:
    plugin = load_commercial_plugin()
    if plugin is not None and hasattr(plugin, "paid_languages"):
        return list(plugin.paid_languages())
    return [
        {
            "code": code,
            "name": PAID_LANGUAGE_NAMES[code],
            "native": PAID_LANGUAGE_NAMES[code],
            "mix": PAID_LANGUAGE_NAMES[code],
            "markers": (),
            "tier": "commercial",
        }
        for code in PAID_LANGUAGE_CODES
    ]


def all_known_languages() -> list[dict[str, Any]]:
    return list(FREE_LANGUAGES) + _paid_language_stubs()


# Backwards-compatible name: free languages always, plus paid languages when licensed.
LANGUAGES: list[dict[str, Any]] = FREE_LANGUAGES

LANGUAGE_BY_CODE = {item["code"]: item for item in FREE_LANGUAGES}


def language_codes() -> list[str]:
    return list(available_language_codes())


def language_info(code: str) -> dict[str, Any]:
    catalog = {item["code"]: item for item in all_known_languages()}
    if code in catalog:
        return catalog[code]
    mapped = PRISM_LANGUAGE_TO_CODE.get(code)
    if mapped and mapped in catalog:
        return catalog[mapped]
    return catalog["hi-IN"]


def normalize_language(code: str | None, default: str = "hi-IN") -> str:
    if not code:
        return default
    raw = str(code).strip()
    mapped = PRISM_LANGUAGE_TO_CODE.get(raw.lower(), raw)
    aliases = {
        "tamil": "ta-IN",
        "ta": "ta-IN",
        "telugu": "te-IN",
        "kannada": "kn-IN",
        "bengali": "bn-IN",
        "marathi": "mr-IN",
        "gujarati": "gu-IN",
        "malayalam": "ml-IN",
        "punjabi": "pa-IN",
        "odia": "od-IN",
        "hindi": "hi-IN",
        "hinglish": "hi-IN",
        "english": "en-IN",
        "en": "en-IN",
        "hi": "hi-IN",
    }
    mapped = aliases.get(raw.lower(), mapped)
    if mapped in FREE_LANGUAGE_CODES or mapped in available_language_codes():
        return mapped
    if is_paid_language(mapped):
        require_language(mapped)
    return default


def public_languages() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    available = set(available_language_codes())
    for item in all_known_languages():
        licensed = item["code"] in available
        rows.append(
            {
                "code": item["code"],
                "name": item["name"],
                "native": item["native"],
                "mix": item["mix"],
                "tier": "free" if item["code"] in FREE_LANGUAGE_CODES else "commercial",
                "licensed": "true" if licensed else "false",
            }
        )
    return rows


def locked_languages() -> list[dict[str, str]]:
    if commercial_plugin_loaded():
        return []
    return [
        {
            "code": code,
            "name": PAID_LANGUAGE_NAMES[code],
            "tier": "commercial",
        }
        for code in PAID_LANGUAGE_CODES
    ]
