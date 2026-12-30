# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""VaaniStream upgraded Indian-language turn detector, version 2.

Version 2 keeps the version 1 hashed n-gram model (trained only on the
development split) and adds two things that version 1 lacked:

1. Question and command endings for the free languages. A finished Hindi
   question can end in "kyun", and a polite Hindi command can end in
   "-kijiye" or "-karo". English questions and requests are recognised
   from their opening words. These endings raise the completion
   probability. Paid-language endings load only from the commercial plugin.

2. Smooth pause-duration confidence fusion. Version 1 used three hard
   bands, so a finished sentence that the text model scored as
   "confident incomplete" waited until the 2400 ms safety timeout and was
   effectively never committed. Version 2 lowers the commit threshold
   smoothly as silence grows, but only when the clause does not end in a
   hesitation, a conjunction/postposition, a conditional ending, a
   dictation fragment, or an unfinished noun phrase (a bare noun after a
   postposition or a relative clause). Those floor-holding endings keep
   waiting until the safety timeout.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from vaanistream.turn_detector import (
    CONTINUATION_WORDS,
    DICTATION_CUES,
    FILLERS,
    MODEL_PATH,
    IndicTurnDetector,
    canonical_script,
    ends_with_hesitation,
    terminal_punctuation_complete,
    tokenize,
)

_PUNCT = {"?", ".", ",", "!", "।", "॥"}

# ---------------------------------------------------------------------------
# Clause-final "why" question words (finished questions), native + romanised.
# ---------------------------------------------------------------------------
WHY_FINAL = {
    # Hindi / Hinglish
    "kyun", "kyon", "kyu", "kyoon", "क्यों", "क्यूँ", "क्यु",
    # English
    "why",
}
# Marathi/Hindi "ka"/"का": handled separately because Hindi "ka" is the
# possessive postposition ("mere bete ka ...") which holds the floor.
KA_WORDS = {"ka", "का"}

# Clause-final yes/no question particles.
YESNO_FINAL = {"kya", "क्या", "na", "ना"}

# ---------------------------------------------------------------------------
# Imperative (command) endings.
# ---------------------------------------------------------------------------
IMPERATIVE_WORDS = {
    # Hindi / Hinglish
    "karo", "kariye", "kijiye", "kijiyega", "dijiye", "dijiyega", "deejiye", "lijiye", "leejiye",
    "batao", "bataiye", "bataiye", "bataye", "batayein", "bhejo", "bhejiye", "bhejdo", "dikhao",
    "dikhaiye", "suniye", "suno", "boliye", "bolo", "likhiye", "likho", "badlo", "badla", "badaliye",
    "kar do", "kardo", "do", "lo", "rakho", "rakhiye", "hatao", "hataiye", "jodo", "jodiye",
    "chalu", "bandh", "roko", "rok",
    # Devanagari
    "करो", "करें", "कीजिए", "कीजिये", "दीजिए", "दीजिये", "लीजिए", "लीजिये", "बताओ", "बताइए",
    "बताइये", "भेजो", "भेजिए", "दिखाइए", "सुनिए", "बोलिए", "लिखिए", "बदलो", "दो", "लो", "रखो",
    "रखिए", "हटाइए", "रोकिए", "कीजिए।",
    # English
    "please",
}
# Imperative suffixes (native script + romanised) for verbs not in the list.
IMPERATIVE_SUFFIXES = (
    # Hindi polite
    "ijiye", "iyega", "iye", "इजिए", "ियेगा", "िए",
)
# Words that end like an imperative but hold the floor ("wait"): never boost.
IMPERATIVE_BLOCKLIST = {
    "ruko", "rukiye", "raho", "wait", "रुको", "रुकिए",
}

# Request / desire endings ("I want ...") are finished requests.
DESIRE_FINAL = {
    "chahiye", "चाहिए",
    "hai", "है",
}

# English request frames that are complete when they do not end in a function word.
ENGLISH_REQUEST_STARTS = (
    ("i", "want"), ("i", "need"), ("i", "would", "like"), ("i", "wish"), ("i'd", "like"),
    ("can", "you"), ("could", "you"), ("would", "you"), ("please",), ("help", "me"),
)
ENGLISH_QUESTION_STARTS = {
    "what", "where", "when", "why", "how", "who", "which", "is", "are", "was", "were", "do",
    "does", "did", "can", "could", "will", "would", "should", "have", "has",
}

# ---------------------------------------------------------------------------
# Floor-holding endings that must keep waiting.
# ---------------------------------------------------------------------------
CONDITIONAL_FINAL = {
    "toh", "तो", "agar", "अगर", "tab", "तब",
    "to", "na", "if", "then",
}
BECAUSE_FINAL = {
    "kyunki", "kyonki", "क्योंकि", "because",
}
# "kem" is Gujarati "why" (complete) — remove from because set.
BECAUSE_FINAL.discard("kem")
# Tamil/Hindi "na" is ambiguous: clause-final "na" after a verb is a tag
# question in Hindi ("hai na" = finished) but a conditional in Tamil
# ("peinjudhu na" = if it rains). Handled in code.

HESITATION_PHRASES = (
    ("kya", "kehte", "hain"), ("क्या", "कहते", "हैं"), ("kya", "bolte", "hain"),
    ("kya", "hai", "na"), ("wo", "kya", "hai"),
)
HESITATION_FINAL = {
    "matlab", "मतलब", "like", "umm", "uh",
}
HESITATION_WAIT_WORDS = {
    "ruko", "rukiye", "raho", "wait",
    "second", "minute", "hold", "रुको",
}

# Postpositions that mark a noun phrase which still expects its verb.
POSTPOSITIONS = {
    "ka", "ke", "ki", "ko", "se", "mein", "me", "par", "pe", "tak", "liye", "wala", "wale",
    "का", "के", "की", "को", "से", "में", "पर", "तक", "लिए",
    "of", "for", "to", "with", "my", "the", "a", "an", "in", "on", "at", "from", "about",
}
# Relative-clause markers: "the ticket that I booked ..." is unfinished.
RELATIVE_MARKERS = {
    "jo", "जो",
    "that", "which", "booked", "ordered",
}
RELATIVE_SUFFIXES = ()
RESUMPTIVE_FINAL = {"wo", "woh", "वो"}



# A stall phrase at the START ("ek second, ...", "thoda ruko, ...") means the
# speaker is asking for time and still holds the floor, even if the words after
# it look like a finished clause.
LEADING_STALLS = (
    ("ek", "second"), ("ek", "sec"), ("ek", "minute"), ("one", "moment"),
    ("one", "second"), ("give", "me", "a"), ("zara", "rukiye"), ("zara", "ruko"), ("thoda", "ruko"),
    ("hold", "on"), ("wait",), ("ruko",),
    ("एक", "सेकंड"), ("एक", "मिनट"), ("ज़रा", "रुकिए"), ("जरा", "रुकिए"),
)

# Capability / possibility question endings ("... முடியுமா", "... যাবে", "... శకాయ").
CAPABILITY_SUFFIXES = (
    "sakta", "sakti", "sakte",
)
# Future / "when will it be ready" verb endings that close a question.
FUTURE_FINAL = {
    "hoga", "होगा",
    "hogi", "होगी",
}
# Polite closings.
CLOSING_PHRASES = (
    ("bas", "itna", "hi", "poochna", "tha"), ("बस", "इतना", "ही", "पूछना", "था"), ("bas", "itna", "hi"), ("बस", "इतना", "ही"), ("koi", "baat", "nahi"), ("कोई", "बात", "नहीं"),
    ("rehne", "do"),
    ("no", "worries"), ("that's", "all"), ("thats", "all"),
)
BECAUSE_EXTRA = set()


RELATIVE_PARTICIPLES_END = (
    "hua", "hui", "हुआ",
)


def _relative_participle_noun(words: list[str]) -> bool:
    prev = words[-2]
    if completion_cue([words[-1]], "") is not None:
        return False
    if prev in RELATIVE_PARTICIPLES_END or any(prev.endswith(suf) for suf in ("kelela", "karelun", "chesina", "cheytha", "madida")):
        # last word should not itself be a verb/question ending
        last = words[-1]
        if last in FUTURE_FINAL or _in(last, DESIRE_FINAL, _DESIRE_C):
            return False
        return True
    return False


def ends_with_alternative(words: list[str]) -> bool:
    return len(words) >= 3 and tuple(words[-2:]) in {("ya", "nahi"), ("ya", "nahin"), ("या", "नहीं"), ("or", "not"), ("ki", "nahi")}


def leading_stall(words: list[str]) -> bool:
    for stall in LEADING_STALLS:
        n = len(stall)
        if len(words) > n and tuple(words[:n]) == stall:
            return True
    return False


def medial_why_question(words: list[str]) -> bool:
    """A why-word anywhere before the end, with a verb-like ending, is a finished question."""
    if len(words) < 3:
        return False
    if not any(_in(w, WHY_FINAL, _WHY_C) for w in words[:-1]):
        return False
    last = words[-1]
    if _in(last, BECAUSE_FINAL, _BECAUSE_C) or last in BECAUSE_EXTRA:
        return False
    return True


def _words(text: str) -> list[str]:
    return [w for w in tokenize(text) if w not in _PUNCT and w != "…"]


def script_key(word: str) -> str:
    """Script-insensitive key for matching Indic words across scripts.

    canonical_script folds the parallel Brahmi blocks, but several letters do
    not line up exactly: nukta letters, the Tamil grantha letters, Malayalam
    chillu letters, and anusvara versus chandrabindu. Normalising those gives
    one key per sound, so a list written in Devanagari also matches Gurmukhi,
    Tamil, Telugu, Kannada and Malayalam spellings.
    """
    text = unicodedata.normalize("NFKD", word or "")
    text = canonical_script(text)
    out = []
    for ch in text:
        o = ord(ch)
        if ch in ("़", "்"):
            continue  # nukta, Tamil pulli
        if 0x0D7A <= o <= 0x0D7F:  # Malayalam chillu letters
            base = {0x0D7A: "ण", 0x0D7B: "न", 0x0D7C: "र", 0x0D7D: "ल", 0x0D7E: "ळ", 0x0D7F: "क"}[o]
            out.append(base)
            continue
        if ch in ("ऩ", "ऱ", "ऴ"):
            ch = {"ऩ": "न", "ऱ": "र", "ऴ": "ळ"}[ch]
        if ch in ("ं", "ँ", "ഀ"):
            ch = "ं"
        if ch == "क़":
            ch = "क"
        out.append(ch)
    return "".join(out)


def _in(word: str, plain: set[str], canon: set[str]) -> bool:
    return word in plain or script_key(word) in canon


def _canon_set(words: set[str]) -> set[str]:
    return words | {script_key(w) for w in words}


_WHY_C = _canon_set(WHY_FINAL)
_IMP_C = _canon_set(IMPERATIVE_WORDS)
_DESIRE_C = _canon_set(DESIRE_FINAL)
_COND_C = _canon_set(CONDITIONAL_FINAL)
_BECAUSE_C = _canon_set(BECAUSE_FINAL)
_POST_C = _canon_set(POSTPOSITIONS)
_CONT_C = _canon_set(CONTINUATION_WORDS)
_FILL_C = _canon_set(FILLERS)
_BLOCK_C = _canon_set(IMPERATIVE_BLOCKLIST)
_WAIT_C = _canon_set(HESITATION_WAIT_WORDS)
_HESF_C = _canon_set(HESITATION_FINAL)
_REL_C = _canon_set(RELATIVE_MARKERS)
_RES_C = _canon_set(RESUMPTIVE_FINAL)
TELL_IMPERATIVES = {
    "batao", "bataiye", "bolo", "boliye",
    "kaho", "tell", "say",
}
MARATHI_RULES_ENABLED = False
POSSESSIVE_FINAL = {
    "my", "your", "his", "her", "their", "our", "mera", "meri", "mere", "apna", "apni", "apne",
    "a", "an", "the", "this", "that", "ek", "एक", "मेरा", "मेरी", "मेरे", "अपना",
}


_TELL_C = _canon_set(TELL_IMPERATIVES)
_POSS_C = _canon_set(POSSESSIVE_FINAL)
_FUTURE_C = _canon_set(FUTURE_FINAL)


def is_dictation_fragment(words: list[str]) -> bool:
    if not words:
        return False
    last = words[-1]
    if last.isdigit():
        return True
    if last in DICTATION_CUES and any(w.isdigit() for w in words):
        return True
    # Spelled letters: "P N R 4 5" style fragments.
    if len(last) == 1 and last.isascii() and last.isalpha() and len(words) >= 2 and len(words[-2]) == 1:
        return True
    return False


def hesitation_phrase(words: list[str]) -> bool:
    for phrase in HESITATION_PHRASES:
        n = len(phrase)
        if len(words) >= n and tuple(words[-n:]) == phrase:
            return True
        # phrase followed by a tag particle "na"
        if len(words) >= n + 1 and tuple(words[-n - 1:-1]) == phrase and words[-1] in {"na", "ना"}:
            return True
    if words and _in(words[-1], HESITATION_WAIT_WORDS, _WAIT_C) and len(words) <= 4:
        # "ek minute ruko", "swalpa wait madi", "thoda thamba"
        if any(w in {"ek", "ikk", "oru", "okka", "ondu", "ektu", "thoda", "swalpa", "zara", "konjam", "konchem", "kurachu", "एक", "ਇੱਕ"} or w in {"minute", "second", "nimisham"} for w in words[:-1]) or words[-1] in {"wait"}:
            return True
    return False


def floor_holding(text: str, words: list[str]) -> str | None:
    """Return a reason if the clause ending shows the speaker still holds the floor."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    if not words:
        return "empty"
    last = words[-1]
    prev = words[-2] if len(words) > 1 else ""
    if raw.endswith(("...", "…")) or ends_with_hesitation(raw):
        return "hesitation"
    if leading_stall(words):
        return "leading-stall"
    if "whether" in words:
        idx = words.index("whether")
        after = words[idx + 1:]
        verbs = {"is", "are", "was", "were", "has", "have", "had", "do", "does", "did", "can", "could", "will", "would", "should"}
        if not any(w in verbs or w.endswith("ed") for w in after):
            return "embedded-question-open"
    # "... ki kya" / "... that whether" opens an embedded question that has not been asked yet.
    if len(words) >= 2 and last in {"kya", "क्या"} and prev in {"ki", "कि"}:
        return "embedded-question-open"
    # Relative clause whose main verb has not arrived: "mi online order kelela jevan"
    # (the food that I ordered online ...). A participle followed by a bare noun.
    if len(words) >= 3 and _relative_participle_noun(words):
        return "relative-clause-fragment"
    if last in BECAUSE_EXTRA or last in {"liye", "लिए"}:
        return "purpose-or-because"
    if hesitation_phrase(words):
        return "hesitation-phrase"
    if _in(last, HESITATION_FINAL, _HESF_C):
        return "hesitation-final"
    if prev in {"wait", "hold"} or (last in {"id", "number", "नंबर"} and any(w in {"wait", "second", "minute"} for w in words)):
        return "hesitation-phrase"
    if raw.endswith(","):
        return "trailing-comma"
    if is_dictation_fragment(words):
        return "dictation"
    if _in(last, BECAUSE_FINAL, _BECAUSE_C):
        return "because"
    if last in {"na"} and prev and canonical_script(prev) != canonical_script("hai"):
        return "conditional"
    if _in(last, CONDITIONAL_FINAL, _COND_C) and last not in {"na", "to"}:
        return "conditional"
    if last == "to" and len(words) >= 3 and any(w in {"jo", "agar", "jab", "if"} for w in words):
        return "conditional"
    if _in(last, CONTINUATION_WORDS, _CONT_C) and not _in(last, WHY_FINAL, _WHY_C):
        # Marathi clause-final "ka" is a question particle, not a continuation.
        if not (last in KA_WORDS and _looks_marathi(words)):
            return "continuation"
    if _in(last, FILLERS, _FILL_C):
        return "filler"
    if _in(last, RESUMPTIVE_FINAL, _RES_C) and any(_in(w, RELATIVE_MARKERS, _REL_C) or w.endswith(RELATIVE_SUFFIXES) for w in words[:-1]):
        return "relative-resumptive"
    return None


_MARATHI_HINTS: set[str] = set()
_HINDI_HINTS = {"mera", "meri", "mere", "mujhe", "hai", "hain", "nahi", "kya", "kaise", "मेरा", "मेरी", "मुझे", "है", "हैं", "नहीं", "क्या"}


def _looks_marathi(words: list[str]) -> bool:
    if not MARATHI_RULES_ENABLED:
        return False
    m = sum(1 for w in words if w in _MARATHI_HINTS)
    h = sum(1 for w in words if w in _HINDI_HINTS)
    deva = any("ऀ" <= ch <= "ॿ" for w in words for ch in w)
    if m > h:
        return True
    if h > m:
        return False
    # Ambiguous: Marathi question particle follows a verb ("येईल का", "आला नाही का").
    if len(words) < 2:
        return False
    prev = words[-2]
    if prev in {"nahi", "नाही", "aahe", "आहे", "kay", "काय"}:
        return True
    return prev.endswith(("ल", "ईल", "तील", "ला", "ली", "ले", "ता", "ते", "तो", "il", "el", "la", "ta", "to"))


def noun_phrase_fragment(words: list[str]) -> bool:
    """A bare noun phrase that still expects a verb: postposition/relative marker earlier,
    and the last word is not a verb, question word, command or request ending."""
    if len(words) < 3:
        return False
    last = words[-1]
    if completion_cue(words, "") is not None:
        return False
    earlier = words[:-1]
    has_post = any(_in(w, POSTPOSITIONS, _POST_C) for w in earlier)
    has_rel = any(_in(w, RELATIVE_MARKERS, _REL_C) or w.endswith(RELATIVE_SUFFIXES) for w in earlier)
    return has_post or has_rel


def completion_cue(words: list[str], raw: str) -> str | None:
    """Return the name of a linguistic completion cue at the end of the clause, if any."""
    if not words:
        return None
    last = words[-1]
    prev = words[-2] if len(words) > 1 else ""
    canon_last = canonical_script(last)
    if _in(last, BECAUSE_FINAL, _BECAUSE_C):
        return None
    for phrase in CLOSING_PHRASES:
        n = len(phrase)
        if len(words) >= n and tuple(words[-n:]) == phrase:
            return "closing"
    if medial_why_question(words):
        return "medial-why"
    if last in FUTURE_FINAL or script_key(last) in _FUTURE_C:
        return "future-final"
    for suffix in CAPABILITY_SUFFIXES:
        if len(last) >= len(suffix) and (last.endswith(suffix) or script_key(last).endswith(script_key(suffix))):
            return "capability-question"
    if _in(last, WHY_FINAL, _WHY_C):
        # An imperative of telling followed by "why" ("sollu yen" = "tell [me], because ...")
        # introduces a reason that has not been spoken yet.
        if prev in TELL_IMPERATIVES or script_key(prev) in _TELL_C:
            return None
        return "why-final"
    if last in KA_WORDS and _looks_marathi(words):
        return "marathi-question-particle"
    if last in {"kya", "क्या"} and len(words) >= 3:
        if prev in {"ki", "कि", "ke", "that"}:
            return None
        return "yesno-final"
    if _in(last, IMPERATIVE_BLOCKLIST, _BLOCK_C):
        return None
    if _in(last, IMPERATIVE_WORDS, _IMP_C) and last not in {"please", "do", "lo", "to"}:
        return "imperative"
    if last == "do" and prev in {"kar", "bhej", "bata", "de", "le", "bhar", "jama"}:
        return "imperative"
    for suffix in IMPERATIVE_SUFFIXES:
        s = suffix
        if len(last) > len(s) + 1 and (last.endswith(s) or canon_last.endswith(canonical_script(s))):
            return "imperative-suffix"
    if _in(last, DESIRE_FINAL, _DESIRE_C) and len(words) >= 2:
        return "request-or-copula-final"
    # English
    if all(w.isascii() for w in words):
        if words[0] in ENGLISH_QUESTION_STARTS and len(words) >= 3:
            if "whether" in words or ("if" in words[1:]):
                idx = words.index("whether") if "whether" in words else words.index("if", 1)
                after = words[idx + 1:]
                verbs = {"is", "are", "was", "were", "has", "have", "had", "do", "does", "did", "can", "could", "will", "would", "should", "went", "came"}
                if not any(w in verbs or w.endswith("ed") for w in after):
                    return None
            if last in POSSESSIVE_FINAL or last in {"cylinder", } and False:
                return None
            return "english-question"
        for start in ENGLISH_REQUEST_STARTS:
            if tuple(words[: len(start)]) == start and len(words) >= len(start) + 2:
                if last in POSSESSIVE_FINAL or script_key(last) in _POSS_C:
                    return None
                if any(w in {"ki", "that", "whether", "if"} for w in words[len(start):]) and last in POSSESSIVE_FINAL:
                    return None
                return "english-request"
    return None


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


@dataclass
class TurnDecisionV2:
    end_of_turn: bool
    probability: float
    reason: str
    pause_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "end_of_turn": self.end_of_turn,
            "probability": round(self.probability, 4),
            "reason": self.reason,
            "pause_ms": round(float(self.pause_ms), 1),
        }


class IndicTurnDetectorV2:
    """Version 1 model + regional ending rules + smooth pause fusion."""

    def __init__(
        self,
        base: IndicTurnDetector | None = None,
        *,
        short_commit_ms: float = 200.0,
        fusion_start_ms: float = 700.0,
        fusion_end_ms: float = 1100.0,
        fusion_floor: float = 0.0,
        safety_timeout_ms: float = 2400.0,
        fragment_fusion: bool = False,
        fusion_min_probability: float = 0.04,
    ) -> None:
        self.base = base or IndicTurnDetector()
        self.short_commit_ms = short_commit_ms
        self.fusion_start_ms = fusion_start_ms
        self.fusion_end_ms = fusion_end_ms
        self.fusion_floor = fusion_floor
        self.safety_timeout_ms = safety_timeout_ms
        self.fragment_fusion = fragment_fusion
        self.fusion_min_probability = fusion_min_probability
        self.high = self.base.high
        self.low = self.base.low

    def analyse(self, text: str) -> tuple[float, str | None, str | None, bool]:
        from vaanistream.asr_normalize import normalize_asr_transcript

        norm = normalize_asr_transcript(text) or text
        prob = self.base.probability(text)
        raw = unicodedata.normalize("NFKC", norm or "").strip()
        words = _words(raw)
        hold = floor_holding(raw, words)
        cue = None if hold else completion_cue(words, raw)
        if hold:
            prob = min(prob, 0.05)
        elif cue is not None:
            prob = max(prob, 0.93)
        elif terminal_punctuation_complete(raw):
            prob = max(prob, 0.99)
        fragment = (not hold) and cue is None and noun_phrase_fragment(words)
        if (not hold) and cue is None and prob < self.fusion_min_probability:
            fragment = True  # the text model is sure this is unfinished; do not fuse
        # A noun-phrase fragment is only trusted as unfinished when the text
        # model also thinks it is unfinished. If the model gives it a middling
        # score, let pause fusion decide so a finished question is not stuck.
        if fragment and prob >= 0.30:
            fragment = False
        if (not hold) and cue is None and ends_with_alternative(words):
            cue = "alternative-question"
            prob = max(prob, 0.93)
            fragment = False
        return prob, hold, cue, fragment

    def probability(self, text: str) -> float:
        return self.analyse(text)[0]

    def commit_threshold(self, pause_ms: float, fragment: bool) -> float:
        """Threshold on the completion probability, smoothly lowered with silence."""
        if pause_ms < self.short_commit_ms:
            return 2.0  # never commit before the short pause
        if fragment and not self.fragment_fusion:
            return self.high
        progress = smoothstep((pause_ms - self.fusion_start_ms) / max(1.0, self.fusion_end_ms - self.fusion_start_ms))
        return self.high - progress * (self.high - self.fusion_floor)

    def commit_time_ms(self, text: str) -> float:
        prob, hold, cue, fragment = self.analyse(text)
        if hold:
            return self.safety_timeout_ms if prob >= self.fusion_floor else self.safety_timeout_ms
        if prob >= self.high:
            return self.short_commit_ms
        # Find the earliest pause where prob >= threshold(pause).
        if fragment and not self.fragment_fusion:
            return self.safety_timeout_ms
        if prob < self.fusion_floor:
            return self.safety_timeout_ms
        # invert smoothstep approximately by scanning at 10 ms resolution (cheap)
        pause = self.fusion_start_ms
        while pause <= self.fusion_end_ms:
            if prob >= self.commit_threshold(pause, fragment):
                return max(pause, self.short_commit_ms)
            pause += 10.0
        return self.fusion_end_ms if prob >= self.fusion_floor else self.safety_timeout_ms

    def decide(self, text: str, pause_ms: float) -> TurnDecisionV2:
        prob, hold, cue, fragment = self.analyse(text)
        pause = float(pause_ms)
        if pause >= self.safety_timeout_ms:
            return TurnDecisionV2(True, prob, "safety-timeout", pause)
        if hold:
            return TurnDecisionV2(False, prob, "floor-holding:" + hold, pause)
        if pause < self.short_commit_ms:
            return TurnDecisionV2(False, prob, "pause-too-short", pause)
        threshold = self.commit_threshold(pause, fragment)
        if prob >= threshold:
            reason = cue or ("confident-complete" if prob >= self.high else "pause-fusion")
            return TurnDecisionV2(True, prob, reason, pause)
        return TurnDecisionV2(False, prob, "noun-fragment-wait" if fragment else "wait", pause)

    def predict(self, text: str, pause_ms: float, language: str | None = None) -> tuple[bool, float]:
        d = self.decide(text, pause_ms)
        return d.end_of_turn, d.probability

    def footprint_bytes(self) -> int:
        return Path(MODEL_PATH).stat().st_size


def refresh_rule_indexes() -> None:
    """Rebuild script-insensitive lookup sets after a commercial plugin merge."""
    global _WHY_C, _IMP_C, _DESIRE_C, _COND_C, _BECAUSE_C, _POST_C, _CONT_C
    global _FILL_C, _BLOCK_C, _WAIT_C, _HESF_C, _REL_C, _RES_C, _TELL_C, _POSS_C, _FUTURE_C
    _WHY_C = _canon_set(WHY_FINAL)
    _IMP_C = _canon_set(IMPERATIVE_WORDS)
    _DESIRE_C = _canon_set(DESIRE_FINAL)
    _COND_C = _canon_set(CONDITIONAL_FINAL)
    _BECAUSE_C = _canon_set(BECAUSE_FINAL)
    _POST_C = _canon_set(POSTPOSITIONS)
    _CONT_C = _canon_set(CONTINUATION_WORDS)
    _FILL_C = _canon_set(FILLERS)
    _BLOCK_C = _canon_set(IMPERATIVE_BLOCKLIST)
    _WAIT_C = _canon_set(HESITATION_WAIT_WORDS)
    _HESF_C = _canon_set(HESITATION_FINAL)
    _REL_C = _canon_set(RELATIVE_MARKERS)
    _RES_C = _canon_set(RESUMPTIVE_FINAL)
    _TELL_C = _canon_set(TELL_IMPERATIVES)
    _POSS_C = _canon_set(POSSESSIVE_FINAL)
    _FUTURE_C = _canon_set(FUTURE_FINAL)
    default_detector_v2.cache_clear()


def merge_commercial_rules(payload: dict[str, Any]) -> None:
    """Union paid-language tables into the live detector."""
    global IMPERATIVE_SUFFIXES, RELATIVE_SUFFIXES, LEADING_STALLS, CAPABILITY_SUFFIXES
    global CLOSING_PHRASES, RELATIVE_PARTICIPLES_END, MARATHI_RULES_ENABLED
    set_names = (
        "WHY_FINAL", "KA_WORDS", "YESNO_FINAL", "IMPERATIVE_WORDS", "IMPERATIVE_BLOCKLIST",
        "DESIRE_FINAL", "CONDITIONAL_FINAL", "BECAUSE_FINAL", "HESITATION_FINAL",
        "HESITATION_WAIT_WORDS", "POSTPOSITIONS", "RELATIVE_MARKERS", "RESUMPTIVE_FINAL",
        "FUTURE_FINAL", "BECAUSE_EXTRA", "TELL_IMPERATIVES", "POSSESSIVE_FINAL",
    )
    tuple_names = (
        "IMPERATIVE_SUFFIXES", "RELATIVE_SUFFIXES", "LEADING_STALLS", "CAPABILITY_SUFFIXES",
        "CLOSING_PHRASES", "RELATIVE_PARTICIPLES_END", "HESITATION_PHRASES",
    )
    for name in set_names:
        extra = payload.get(name)
        if extra:
            globals()[name].update(extra)
    for name in tuple_names:
        extra = payload.get(name)
        if extra:
            current = globals()[name]
            globals()[name] = tuple(current) + tuple(item for item in extra if item not in current)
    if payload.get("MARATHI_RULES_ENABLED"):
        MARATHI_RULES_ENABLED = True
    extra_hints = payload.get("_MARATHI_HINTS")
    if extra_hints:
        _MARATHI_HINTS.update(extra_hints)
    refresh_rule_indexes()


@lru_cache(maxsize=1)
def default_detector_v2() -> IndicTurnDetectorV2:
    from vaanistream.licensing import load_commercial_plugin

    load_commercial_plugin()
    return IndicTurnDetectorV2()


def decide_end_of_turn_v2(text: str, pause_ms: float) -> TurnDecisionV2:
    return default_detector_v2().decide(text, pause_ms)
