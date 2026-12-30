# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Free versus commercial language support for VaaniStream.

The free Apache-licensed build includes turn detection for Hindi and English.
Turn detection for Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi,
Gujarati, Punjabi, and Odia is a commercial module. That module is loaded
only when the optional ``vaanistream_pro`` package is installed.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

FREE_LANGUAGE_CODES = ("hi-IN", "en-IN")
PAID_LANGUAGE_CODES = (
    "bn-IN",
    "ta-IN",
    "te-IN",
    "kn-IN",
    "ml-IN",
    "mr-IN",
    "gu-IN",
    "pa-IN",
    "od-IN",
)
PAID_LANGUAGE_NAMES = {
    "bn-IN": "Bengali",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "gu-IN": "Gujarati",
    "pa-IN": "Punjabi",
    "od-IN": "Odia",
}

COMMERCIAL_CONTACT_PLACEHOLDER = (
    "[OWNER: replace this line with the commercial licensing contact]"
)

_PLUGIN: Any = None
_PLUGIN_ATTEMPTED = False
_PLUGIN_ERROR: str | None = None


class CommercialLicenseError(RuntimeError):
    """Raised when a paid language is requested without a commercial module."""

    def __init__(self, language: str, message: str | None = None) -> None:
        self.language = language
        super().__init__(message or commercial_license_message(language))


def commercial_license_message(language: str | None = None) -> str:
    name = PAID_LANGUAGE_NAMES.get(str(language or ""), str(language or "this language"))
    return (
        f"{name} turn detection is a VaaniStream commercial module. "
        "The free build supports Hindi and English only. "
        "A paid commercial license is required for Bengali, Tamil, Telugu, "
        "Kannada, Malayalam, Marathi, Gujarati, Punjabi, and Odia. "
        "See COMMERCIAL.md and LICENSE-COMMERCIAL.md. "
        f"Contact: {COMMERCIAL_CONTACT_PLACEHOLDER}"
    )


def commercial_plugin_disabled() -> bool:
    flag = os.getenv("VAANISTREAM_DISABLE_PRO", "").strip().lower()
    return flag in {"1", "true", "yes"}


def load_commercial_plugin() -> Any:
    """Import and apply ``vaanistream_pro`` when it is installed."""
    global _PLUGIN, _PLUGIN_ATTEMPTED, _PLUGIN_ERROR
    if _PLUGIN_ATTEMPTED:
        return _PLUGIN
    _PLUGIN_ATTEMPTED = True
    if commercial_plugin_disabled():
        _PLUGIN_ERROR = "commercial plugin disabled by VAANISTREAM_DISABLE_PRO"
        return None
    try:
        module = importlib.import_module("vaanistream_pro")
    except ImportError:
        return None
    apply = getattr(module, "apply", None)
    if callable(apply):
        apply()
    _PLUGIN = module
    return _PLUGIN


def commercial_plugin_loaded() -> bool:
    return load_commercial_plugin() is not None


def reset_commercial_plugin_for_tests() -> None:
    """Clear plugin cache. Tests only."""
    global _PLUGIN, _PLUGIN_ATTEMPTED, _PLUGIN_ERROR
    _PLUGIN = None
    _PLUGIN_ATTEMPTED = False
    _PLUGIN_ERROR = None


def is_paid_language(code: str | None) -> bool:
    return str(code or "") in PAID_LANGUAGE_CODES


def is_free_language(code: str | None) -> bool:
    return str(code or "") in FREE_LANGUAGE_CODES


def available_language_codes() -> tuple[str, ...]:
    if commercial_plugin_loaded():
        extra = tuple(getattr(load_commercial_plugin(), "PAID_LANGUAGE_CODES", PAID_LANGUAGE_CODES))
        return FREE_LANGUAGE_CODES + extra
    return FREE_LANGUAGE_CODES


def require_language(code: str | None) -> str:
    """Return a usable language code, or raise a commercial-license error."""
    raw = str(code or "hi-IN").strip() or "hi-IN"
    if raw in available_language_codes():
        return raw
    if is_paid_language(raw) or raw in PAID_LANGUAGE_NAMES.values():
        raise CommercialLicenseError(raw)
    # Unknown codes fall back to Hindi, matching the previous default.
    return "hi-IN"


def license_status() -> dict[str, Any]:
    loaded = commercial_plugin_loaded()
    return {
        "free_languages": list(FREE_LANGUAGE_CODES),
        "paid_languages": list(PAID_LANGUAGE_CODES),
        "commercial_plugin_loaded": loaded,
        "available_languages": list(available_language_codes()),
        "commercial_contact": COMMERCIAL_CONTACT_PLACEHOLDER,
    }
