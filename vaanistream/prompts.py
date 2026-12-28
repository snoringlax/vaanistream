"""Code-switched turns for 10 Indic languages.

Each language has a true end-of-turn prompt and a mid-utterance hesitation.
Hesitation turns exist so v2 can measure speculative cancels and wasted tokens.
"""

from __future__ import annotations

from typing import Any

from vaanistream.languages import language_codes, normalize_language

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
        "id": "ta-IN-eot-support",
        "legacy_ids": ("tamil-mix-support",),
        "text": "En order status enna? Tracking ID SMS la varala, please check pannunga.",
        "language": "ta-IN",
        "tts_language": "ta-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Order packed status la irukku, tracking ID konjam neram la SMS varum.",
        "speech_ms": 760,
        "freq_hz": 185.0,
    },
    {
        "id": "ta-IN-hesitation",
        "text": "En order status, wait, tracking ID...",
        "language": "ta-IN",
        "tts_language": "ta-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Sollunga, naan kekkuren.",
        "speech_ms": 520,
        "freq_hz": 188.0,
    },
    {
        "id": "te-IN-eot-delivery",
        "text": "Na order ekkada undi? Tracking SMS raledu, please check cheyandi.",
        "language": "te-IN",
        "tts_language": "te-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Order packed lo undi, tracking ID konchem sepatlo SMS vastundi.",
        "speech_ms": 740,
        "freq_hz": 178.0,
    },
    {
        "id": "te-IN-hesitation",
        "text": "Na order status enti, ante...",
        "language": "te-IN",
        "tts_language": "te-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Cheppandi, nenu vintunnanu.",
        "speech_ms": 500,
        "freq_hz": 180.0,
    },
    {
        "id": "kn-IN-eot-refund",
        "text": "Nanna refund innu baralilla, UPI reversal status heli please.",
        "language": "kn-IN",
        "tts_language": "kn-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Refund process alli ide, UPI reversal innonda eradu dina tagobahudu.",
        "speech_ms": 730,
        "freq_hz": 168.0,
    },
    {
        "id": "kn-IN-hesitation",
        "text": "Nanna refund, andre...",
        "language": "kn-IN",
        "tts_language": "kn-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Heli, nanu keluttiddini.",
        "speech_ms": 480,
        "freq_hz": 166.0,
    },
    {
        "id": "bn-IN-eot-train",
        "text": "Kal সকালে Howrah theke train ticket lagbe, window seat pawa jabe?",
        "language": "bn-IN",
        "tts_language": "bn-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Kal সকালের Howrah train e window seat hold kore dichhi.",
        "speech_ms": 750,
        "freq_hz": 174.0,
    },
    {
        "id": "bn-IN-hesitation",
        "text": "Kal সকালে train, mane...",
        "language": "bn-IN",
        "tts_language": "bn-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Bolo, ami shunchhi.",
        "speech_ms": 510,
        "freq_hz": 176.0,
    },
    {
        "id": "mr-IN-eot-bill",
        "text": "Maza electricity bill due date kay aahe? Late fee lagel ka?",
        "language": "mr-IN",
        "tts_language": "mr-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Due date 28 tarikh aahe, aaj bharla tar late fee nahi lagnaar.",
        "speech_ms": 710,
        "freq_hz": 182.0,
    },
    {
        "id": "mr-IN-hesitation",
        "text": "Maza electricity bill, mhanje...",
        "language": "mr-IN",
        "tts_language": "mr-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Sanga, mi aiktoy.",
        "speech_ms": 490,
        "freq_hz": 184.0,
    },
    {
        "id": "gu-IN-eot-otp",
        "text": "Maro OTP nathi aavto, be minute thai gaya. Have shu karu?",
        "language": "gu-IN",
        "tts_language": "gu-IN",
        "kind": "eot",
        "eot": True,
        "reply": "OTP resend try karo, ane spam folder pan check kari lo.",
        "speech_ms": 700,
        "freq_hz": 196.0,
    },
    {
        "id": "gu-IN-hesitation",
        "text": "Maro OTP, matlab...",
        "language": "gu-IN",
        "tts_language": "gu-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Kaho, hu sambhlu chhu.",
        "speech_ms": 470,
        "freq_hz": 198.0,
    },
    {
        "id": "ml-IN-eot-bus",
        "text": "Naale morning Kochi bus ticket undo? Window seat venam.",
        "language": "ml-IN",
        "tts_language": "ml-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Naale morning Kochi bus il window seat hold cheythu vekkam.",
        "speech_ms": 720,
        "freq_hz": 164.0,
    },
    {
        "id": "ml-IN-hesitation",
        "text": "Naale morning bus, athu...",
        "language": "ml-IN",
        "tts_language": "ml-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Parayu, njan kelkkunnund.",
        "speech_ms": 500,
        "freq_hz": 162.0,
    },
    {
        "id": "pa-IN-eot-doctor",
        "text": "Kal shaam doctor appointment book karni hai, 6 baje slot milega?",
        "language": "pa-IN",
        "tts_language": "pa-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Kal shaam 6 baje da slot hold kar ditta hai.",
        "speech_ms": 730,
        "freq_hz": 186.0,
    },
    {
        "id": "pa-IN-hesitation",
        "text": "Kal shaam doctor, matlab...",
        "language": "pa-IN",
        "tts_language": "pa-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Daso, main sun reha haan.",
        "speech_ms": 510,
        "freq_hz": 188.0,
    },
    {
        "id": "od-IN-eot-balance",
        "text": "Mo account re balance kana achi? Mini statement pathantu.",
        "language": "od-IN",
        "tts_language": "od-IN",
        "kind": "eot",
        "eot": True,
        "reply": "Balance check karideli, mini statement apanka SMS re pathauchi.",
        "speech_ms": 710,
        "freq_hz": 158.0,
    },
    {
        "id": "od-IN-hesitation",
        "text": "Mo account balance, mane...",
        "language": "od-IN",
        "tts_language": "od-IN",
        "kind": "hesitation",
        "eot": False,
        "reply": "Kuhantu, mu sunuchi.",
        "speech_ms": 490,
        "freq_hz": 160.0,
    },
]


def prompt_by_id(prompt_id: str) -> dict[str, Any]:
    for prompt in PROMPTS:
        if prompt["id"] == prompt_id:
            return prompt
        if prompt_id in (prompt.get("legacy_ids") or ()):
            return prompt
    raise KeyError(prompt_id)


def prompts_for_language(language: str | None) -> list[dict[str, Any]]:
    if not language:
        return list(PROMPTS)
    code = normalize_language(language)
    return [prompt for prompt in PROMPTS if prompt["language"] == code]


def eot_prompts(language: str | None = None) -> list[dict[str, Any]]:
    return [prompt for prompt in prompts_for_language(language) if prompt.get("eot")]


def hesitation_prompts(language: str | None = None) -> list[dict[str, Any]]:
    return [prompt for prompt in prompts_for_language(language) if not prompt.get("eot")]


def languages_covered() -> list[str]:
    found = {str(prompt["language"]) for prompt in PROMPTS}
    return [code for code in language_codes() if code in found]


def public_prompt(prompt: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": prompt["id"],
        "text": prompt["text"],
        "language": prompt["language"],
        "kind": prompt.get("kind") or ("eot" if prompt.get("eot") else "hesitation"),
        "eot": bool(prompt.get("eot")),
    }
