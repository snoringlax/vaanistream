"""sarvam-prism semantic end-of-turn gate.

Scores whether a partial Hinglish/Indic utterance is turn-complete or a
mid-thought pause, plus language mix and barge-in intent. Optional
permutation averaging counters residual option-order bias. Offline and
API-error paths use a deterministic heuristic.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from vaanistream.config import EOT_THRESHOLD, PRISM_MODEL, PRISM_URL
from vaanistream.languages import LANGUAGES, PRISM_LANGUAGE_TO_CODE

log = logging.getLogger("vaanistream.prism")

COMPLETE_ENDINGS = ("?", "!", ".", "।")
INCOMPLETE_TAILS = {
    "aur",
    "and",
    "or",
    "ki",
    "ke",
    "ka",
    "toh",
    "to",
    "matlab",
    "mane",
    "mhanje",
    "ante",
    "andre",
    "athu",
    "like",
    "because",
    "kyunki",
    "ya",
    "the",
    "a",
    "ek",
    "wait",
}
QUESTION_WORDS = {
    "kya",
    "kaisa",
    "kaisi",
    "kaise",
    "kab",
    "kahan",
    "kyun",
    "enna",
    "enti",
    "enu",
    "ki",
    "kay",
    "shu",
    "entha",
    "kana",
    "what",
    "how",
    "why",
    "when",
}
TAMIL_MARKERS = {"enna", "pannunga", "varala", "irukku", "la", "unga"}
HINDI_MARKERS = {"kya", "hai", "mein", "nahi", "hogi", "karun", "baje"}

Transport = Callable[[dict[str, Any]], dict[str, Any]]
AsyncTransport = Callable[[dict[str, Any]], Any]


@dataclass
class PrismDecision:
    end_of_turn: float
    language: str
    interrupt: float
    complete: bool
    source: str
    latency_ms: float
    debiased: bool = False
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "end_of_turn": round(self.end_of_turn, 4),
            "language": self.language,
            "interrupt": round(self.interrupt, 4),
            "complete": self.complete,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 2),
            "debiased": self.debiased,
            "error": self.error,
        }


def heuristic_decision(
    text: str,
    latency_ms: float = 0.4,
    complete_threshold: float = EOT_THRESHOLD,
) -> PrismDecision:
    from vaanistream.asr_normalize import normalize_asr_transcript

    stripped = normalize_asr_transcript(text)
    language = guess_language(stripped)
    if not stripped:
        return PrismDecision(0.05, language, 0.02, False, "heuristic", latency_ms)

    lowered = stripped.lower()
    tokens = [tok.strip(".,?!।").lower() for tok in stripped.split() if tok.strip(".,?!।")]
    interrupt = 0.86 if any(tok in {"ruko", "stop", "wait", "bas", "chup"} for tok in tokens[:3]) else 0.04

    from vaanistream.asr_normalize import HESITATION_CUES

    if stripped.endswith(("...", "…")):
        score = 0.18
    elif "?" not in stripped and any(tok in HESITATION_CUES for tok in tokens[-3:]):
        score = 0.18
    elif stripped.endswith(COMPLETE_ENDINGS):
        score = 0.93
    elif stripped.endswith(",") or (tokens and tokens[-1] in INCOMPLETE_TAILS):
        score = 0.18
    elif any(word in tokens for word in QUESTION_WORDS) and len(tokens) >= 5:
        score = 0.80
    elif len(tokens) >= 8:
        score = 0.72
    else:
        score = 0.38

    if "short mein" in lowered or lowered.endswith("batao"):
        score = max(score, 0.88)

    return PrismDecision(
        end_of_turn=score,
        language=language,
        interrupt=interrupt,
        complete=score >= complete_threshold,
        source="heuristic",
        latency_ms=latency_ms,
    )


def guess_language(text: str) -> str:
    tokens = {tok.strip(".,?!।").lower() for tok in text.split()}
    scores: dict[str, int] = {}
    for item in LANGUAGES:
        scores[item["code"]] = len(tokens & set(item["markers"]))
    best_code = max(scores, key=scores.get)
    if scores[best_code] >= 1:
        # Keep Day-2 labels for Hindi/Tamil so existing tests stay stable.
        if best_code == "ta-IN":
            return "tamil"
        if best_code == "hi-IN":
            latin = sum(1 for tok in tokens if tok.isascii() and tok.isalpha())
            hindi = len(tokens & HINDI_MARKERS)
            if hindi and latin:
                return "hinglish"
            return "hindi" if hindi else "hinglish"
        return best_code
    latin = sum(1 for tok in tokens if tok.isascii() and tok.isalpha())
    if latin:
        return "english"
    return "hinglish"


def reverse_criteria(criteria: dict[str, Any] | None) -> dict[str, Any] | None:
    if not criteria:
        return criteria
    return {key: criteria[key] for key in reversed(list(criteria.keys()))}


def language_criteria() -> dict[str, str]:
    criteria = {
        "hinglish": "Hindi mixed with English",
        "hindi": "Mostly Hindi",
        "english": "Mostly English",
        "tamil": "Tamil, possibly mixed with English",
    }
    for item in LANGUAGES:
        if item["code"] == "hi-IN":
            continue
        key = item["name"].lower()
        criteria[key] = f"{item['name']}, possibly mixed with English"
    criteria["other_indic"] = "Another Indian language, possibly mixed with English"
    return criteria


def build_questions(reverse: bool = False) -> dict[str, Any]:
    lang_criteria = language_criteria()
    eot_criteria = {
        "true": "The speaker completed the thought and expects a response.",
        "false": "The speaker is still talking, pausing mid-thought, or waiting.",
    }
    interrupt_criteria = {
        "true": "The speaker is trying to interrupt, stop, or barge in.",
        "false": "The speaker is not interrupting.",
    }
    if reverse:
        lang_criteria = reverse_criteria(lang_criteria) or lang_criteria
        eot_criteria = reverse_criteria(eot_criteria) or eot_criteria
        interrupt_criteria = reverse_criteria(interrupt_criteria) or interrupt_criteria
    return {
        "end_of_turn": {
            "type": "noul",
            "instructions": "Has the speaker finished their turn and is waiting for a reply?",
            "criteria": eot_criteria,
        },
        "language": {
            "type": "choice",
            "instructions": "Which language mix is the speaker using?",
            "criteria": lang_criteria,
        },
        "interrupt": {
            "type": "noul",
            "instructions": "Is the speaker trying to interrupt or barge in?",
            "criteria": interrupt_criteria,
        },
    }


def parse_prism_payload(payload: dict[str, Any]) -> dict[str, Any]:
    answers = payload.get("answers") or {}
    end_of_turn = answers.get("end_of_turn") or {}
    language = answers.get("language") or {}
    interrupt = answers.get("interrupt") or {}
    noul = end_of_turn.get("noul")
    if noul is None:
        noul = payload.get("end_of_turn")
    lang = language.get("choice")
    probs = language.get("probabilities") if isinstance(language, dict) else None
    interrupt_noul = interrupt.get("noul")
    return {
        "end_of_turn": None if noul is None else float(noul),
        "language": lang,
        "language_probabilities": probs if isinstance(probs, dict) else {},
        "interrupt": None if interrupt_noul is None else float(interrupt_noul),
    }


def average_parsed(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    def avg(a: float | None, b: float | None, default: float) -> float:
        values = [v for v in (a, b) if v is not None]
        if not values:
            return default
        return sum(values) / len(values)

    lang_probs: dict[str, float] = {}
    keys = set(first.get("language_probabilities") or {}) | set(
        second.get("language_probabilities") or {}
    )
    for key in keys:
        lang_probs[key] = avg(
            (first.get("language_probabilities") or {}).get(key),
            (second.get("language_probabilities") or {}).get(key),
            0.0,
        )
    language = first.get("language") or second.get("language") or "hinglish"
    if lang_probs:
        language = max(lang_probs, key=lang_probs.get)
    return {
        "end_of_turn": avg(first.get("end_of_turn"), second.get("end_of_turn"), 0.5),
        "language": language,
        "language_probabilities": lang_probs,
        "interrupt": avg(first.get("interrupt"), second.get("interrupt"), 0.0),
    }


def language_code_from_prism(label: str | None, fallback: str = "hi-IN") -> str:
    if not label:
        return fallback
    if label in PRISM_LANGUAGE_TO_CODE:
        return PRISM_LANGUAGE_TO_CODE[label]
    if label.endswith("-IN"):
        return label
    return fallback


class PrismEndOfTurn:
    def __init__(
        self,
        api_key: str | None = None,
        dry_run: bool = False,
        debias: bool = False,
        timeout_s: float = 8.0,
        complete_threshold: float = EOT_THRESHOLD,
        transport: Transport | None = None,
        async_transport: AsyncTransport | None = None,
        mock_latency_ms: float | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.dry_run = dry_run or not self.api_key
        self.debias = debias
        self.timeout_s = timeout_s
        self.complete_threshold = complete_threshold
        self.transport = transport
        self.async_transport = async_transport
        self.mock_latency_ms = mock_latency_ms
        self.http_client = http_client

    def score(self, text: str) -> PrismDecision:
        started = time.perf_counter()
        if self.dry_run and self.transport is None:
            decision = heuristic_decision(text, complete_threshold=self.complete_threshold)
            elapsed = (time.perf_counter() - started) * 1000.0
            decision.latency_ms = self.mock_latency_ms if self.mock_latency_ms is not None else elapsed
            return decision

        try:
            first = self._call(build_questions(reverse=False), text)
            parsed = parse_prism_payload(first)
            debiased = False
            if self.debias:
                second = self._call(build_questions(reverse=True), text)
                parsed = average_parsed(parsed, parse_prism_payload(second))
                debiased = True
            latency_ms = (time.perf_counter() - started) * 1000.0
            return self._decision_from_parsed(text, parsed, latency_ms, debiased)
        except Exception as exc:  # noqa: BLE001 - gate must not crash the turn
            latency_ms = (time.perf_counter() - started) * 1000.0
            log.warning("prism unavailable, using heuristic: %s", exc)
            fallback = heuristic_decision(
                text, latency_ms=latency_ms, complete_threshold=self.complete_threshold
            )
            fallback.error = str(exc)
            fallback.source = "heuristic-fallback"
            return fallback

    async def score_async(self, text: str) -> PrismDecision:
        from vaanistream.asr_normalize import normalize_asr_transcript

        text = normalize_asr_transcript(text)
        started = time.perf_counter()
        if self.dry_run and self.transport is None and self.async_transport is None:
            # Keep a short sleep so speculative LLM tokens can land in the buffer.
            await asyncio.sleep(0.04)
            decision = heuristic_decision(text, complete_threshold=self.complete_threshold)
            elapsed = (time.perf_counter() - started) * 1000.0
            decision.latency_ms = self.mock_latency_ms if self.mock_latency_ms is not None else elapsed
            return decision

        try:
            first = await self._call_async(build_questions(reverse=False), text)
            parsed = parse_prism_payload(first)
            debiased = False
            if self.debias:
                second = await self._call_async(build_questions(reverse=True), text)
                parsed = average_parsed(parsed, parse_prism_payload(second))
                debiased = True
            latency_ms = (time.perf_counter() - started) * 1000.0
            return self._decision_from_parsed(text, parsed, latency_ms, debiased)
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000.0
            log.warning("prism unavailable, using heuristic: %s", exc)
            fallback = heuristic_decision(
                text, latency_ms=latency_ms, complete_threshold=self.complete_threshold
            )
            fallback.error = str(exc)
            fallback.source = "heuristic-fallback"
            return fallback

    def _decision_from_parsed(
        self,
        text: str,
        parsed: dict[str, Any],
        latency_ms: float,
        debiased: bool,
    ) -> PrismDecision:
        if parsed["end_of_turn"] is None:
            fallback = heuristic_decision(
                text, latency_ms=latency_ms, complete_threshold=self.complete_threshold
            )
            fallback.error = "prism response missing end_of_turn"
            fallback.source = "heuristic-fallback"
            return fallback
        language = parsed["language"] or guess_language(text)
        interrupt = 0.0 if parsed["interrupt"] is None else float(parsed["interrupt"])
        eot = float(parsed["end_of_turn"])
        return PrismDecision(
            end_of_turn=eot,
            language=str(language),
            interrupt=interrupt,
            complete=eot >= self.complete_threshold,
            source="prism-debiased" if debiased else "prism",
            latency_ms=latency_ms,
            debiased=debiased,
            raw=parsed,
        )

    def _headers(self) -> dict[str, str]:
        return {
            "api-subscription-key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _call(self, questions: dict[str, Any], text: str) -> dict[str, Any]:
        body = {"model": PRISM_MODEL, "state": text, "questions": questions}
        if self.transport is not None:
            return self.transport(body)
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY is not set")
        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(PRISM_URL, headers=self._headers(), json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"prism HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("prism returned non-object JSON")
        return payload

    async def _call_async(self, questions: dict[str, Any], text: str) -> dict[str, Any]:
        body = {"model": PRISM_MODEL, "state": text, "questions": questions}
        if self.async_transport is not None:
            result = self.async_transport(body)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        if self.transport is not None:
            return await asyncio.to_thread(self.transport, body)
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY is not set")
        if self.http_client is not None:
            response = await self.http_client.post(
                PRISM_URL, headers=self._headers(), json=body
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                response = await client.post(PRISM_URL, headers=self._headers(), json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"prism HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("prism returned non-object JSON")
        return payload
