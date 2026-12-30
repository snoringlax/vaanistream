# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Indic prosody-aware streaming speech chunker (VaaniStream upgraded chunker).

The chunker turns a token stream from the language model into speakable
chunks for voice synthesis.

Goals:
* Emit the first speakable clause quickly, at a natural Indian-language
  clause boundary (comma, danda, semicolon, dash, or a coordinating
  conjunction) or, if no boundary arrives, after a small prosody-safe word
  count.
* Never cut inside a number or currency amount (Rs. 1,250.50, ₹1,250.50),
  a time (5:30 PM), a title or initial (Dr. Sharma, A. P. J.), a URL or
  email, or a decimal.
* Never end a chunk on a dangling function word (a postposition, article,
  conjunction or title) and never emit a one-word fragment unless it is a
  complete short reply.
* Adaptive size: a short first chunk for fast time to first audio, then
  longer chunks so later speech keeps natural prosody.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SENTENCE_END = {".", "?", "!", "।", "॥"}
CLAUSE_PUNCT = {",", ";", ":", "—", "–"}

TITLES = {
    "dr", "mr", "mrs", "ms", "prof", "shri", "smt", "sri", "srimati", "kum",
    "डॉ", "श्री", "श्रीमती", "सुश्री", "प्रो", "no", "rs", "st", "mt",
}

# Words that should not be the last word of a chunk: the phrase continues.
DANGLING = {
    "a", "an", "the", "my", "your", "our", "to", "of", "for", "from", "with", "and", "or",
    "but", "in", "on", "at", "by", "is", "are", "was", "please",
    "ka", "ke", "ki", "ko", "se", "mein", "me", "par", "pe", "aur", "ya", "lekin", "toh",
    "का", "के", "की", "को", "से", "में", "पर", "और", "या", "लेकिन", "तो",
    "dr", "mr", "mrs", "ms", "prof", "shri", "डॉ",
}

# Coordinating conjunctions that can start the next clause. A chunk may end
# just before one of these once the current clause is long enough.
CONJUNCTION_START = {
    "and", "but", "so", "because", "aur", "lekin", "kyunki", "और", "लेकिन", "क्योंकि",
    "மற்றும்", "மற்றும்", "மற்றும்", "மற்றும்", "மற்றும்",
    "మరియు", "కానీ", "এবং", "কিন্তু", "आणि", "पण", "ಮತ್ತು", "ഒപ്പം", "અને", "ਅਤੇ",
}

LIGHT_VERBS = {
    "kar", "karo", "kare", "karke", "kiya", "kiye", "ho", "hua", "gaya", "gayi", "hai", "hain",
    "कर", "करो", "किया", "हो", "हुआ", "गया", "है", "हैं", "ली", "लिया",
    "pannu", "sei", "chey", "koro", "maadi",
}

URL_HINTS = ("http://", "https://", "www.", ".com", ".in", ".org", "@")


def _strip_word(word: str) -> str:
    return word.strip(".,?!।;:—–()[]\"'" ).lower()


def _is_url_like(word: str) -> bool:
    low = word.lower()
    return any(h in low for h in URL_HINTS)


def protected_boundary(text: str, index: int) -> bool:
    """True if the punctuation at text[index] is inside a number, time, title, initial or URL."""
    ch = text[index]
    prev = text[index - 1] if index > 0 else ""
    nxt = text[index + 1] if index + 1 < len(text) else ""
    if ch in {".", ",", ":"}:
        if prev.isdigit() and nxt.isdigit():
            return True
        # "1,250" already covered. "5:30" covered.
        if ch == "." and prev.isdigit() and nxt == "":
            # Could be the end of a sentence after a number, or a decimal whose
            # fraction has not streamed yet. Treat as protected until we see more
            # or the stream ends.
            return True
        if ch == "." and prev.isdigit() and not nxt.isspace() and nxt != "":
            return True
    if ch == ".":
        # Title or initial: the word before the dot.
        start = index - 1
        while start >= 0 and not text[start].isspace():
            start -= 1
        word = text[start + 1:index]
        if word.lower().strip("(") in TITLES:
            return True
        if len(word) == 1 and word.isalpha():
            return True
        # URL / email containing dots
        end = index + 1
        while end < len(text) and not text[end].isspace():
            end += 1
        token = text[start + 1:end]
        if _is_url_like(token):
            return True
    if ch == "," and prev.isdigit():
        # Indian digit grouping 1,250 — protected even if next digit not yet arrived
        if nxt == "" or nxt.isdigit():
            return True
    return False


def words_of(text: str) -> list[str]:
    return [w for w in text.split() if w]


@dataclass
class ProsodyChunker:
    """Streaming chunker with prosody-safe boundaries and adaptive chunk size."""

    first_min_words: int = 3
    first_max_words: int = 3
    later_min_words: int = 8
    later_max_words: int = 16
    _buffer: str = ""
    _emitted: int = 0
    chunks: list[str] = field(default_factory=list)
    finished: bool = False

    def push(self, piece: str) -> list[str]:
        if piece:
            self._buffer += piece
        ready: list[str] = []
        while True:
            chunk = self._take_ready(final=False)
            if chunk is None:
                break
            ready.append(chunk)
        return ready

    def flush(self) -> list[str]:
        ready: list[str] = []
        while True:
            chunk = self._take_ready(final=True)
            if chunk is None:
                break
            ready.append(chunk)
        leftover = self._buffer.strip()
        self._buffer = ""
        if leftover:
            # Avoid a dangling one-word tail if it can join the previous chunk
            # and the previous chunk is still short. Otherwise emit it.
            if (
                self.chunks
                and len(words_of(leftover)) <= 1
                and len(words_of(self.chunks[-1])) + len(words_of(leftover)) <= self.later_max_words + 2
                and not self.finished
            ):
                self.chunks[-1] = (self.chunks[-1] + " " + leftover).strip()
                ready.append("")  # marker removed below
                ready = [r for r in ready if r]
            else:
                self.chunks.append(leftover)
                self._emitted += 1
                ready.append(leftover)
        self.finished = True
        return ready

    def _limits(self) -> tuple[int, int]:
        if self._emitted == 0:
            return self.first_min_words, self.first_max_words
        return self.later_min_words, self.later_max_words

    def _take_ready(self, final: bool) -> str | None:
        text = self._buffer
        if not text.strip():
            return None
        min_words, max_words = self._limits()
        cut = self._find_boundary(text, min_words, max_words, final)
        if cut is None:
            return None
        chunk = text[:cut].strip()
        self._buffer = text[cut:].lstrip()
        if not chunk:
            return None
        self.chunks.append(chunk)
        self._emitted += 1
        return chunk

    def _find_boundary(self, text: str, min_words: int, max_words: int, final: bool) -> int | None:
        # 1. Prefer sentence or clause punctuation once the chunk has enough words.
        best: int | None = None
        for index, ch in enumerate(text):
            if ch not in SENTENCE_END and ch not in CLAUSE_PUNCT:
                continue
            if protected_boundary(text, index):
                continue
            # Need the next character to know the punctuation is not inside a token,
            # unless this is the final flush.
            if index + 1 >= len(text) and not final:
                continue
            if index + 1 < len(text) and not text[index + 1].isspace() and text[index + 1] not in SENTENCE_END:
                # punctuation glued to the next token, e.g. inside URL
                if _is_url_like(text[max(0, index - 12): index + 12]):
                    continue
            end = index + 1
            prefix_words = words_of(text[:end])
            if not prefix_words:
                continue
            if len(prefix_words) < 2 and ch in CLAUSE_PUNCT:
                continue
            # Sentence end is always a good boundary.
            if ch in SENTENCE_END:
                return end
            # Clause punctuation: accept if we have at least 2 words for the first
            # chunk, or min_words later. For the first chunk, a comma after 2+
            # words is a natural boundary.
            need = 2 if self._emitted == 0 else max(3, min_words - 2)
            if len(prefix_words) >= need:
                return end
            best = end
        # 2. Conjunction boundary: cut before a conjunction if the left side is long enough.
        conj_cut = self._conjunction_cut(text, min_words, final)
        if conj_cut is not None:
            return conj_cut
        # 3. Word-count fallback, but only at a safe word boundary.
        if text[-1].isspace() or final:
            safe = self._safe_word_cut(text, min_words, max_words, final)
            if safe is not None:
                return safe
        return None

    def _conjunction_cut(self, text: str, min_words: int, final: bool) -> int | None:
        words = words_of(text)
        if len(words) < min_words + 1:
            return None
        # Find character offsets of word starts.
        offsets: list[int] = []
        in_word = False
        for i, ch in enumerate(text):
            if ch.isspace():
                in_word = False
            elif not in_word:
                offsets.append(i)
                in_word = True
        need = 2 if self._emitted == 0 else min_words
        for wi in range(need, len(words)):
            if _strip_word(words[wi]) in CONJUNCTION_START and wi < len(offsets):
                # don't cut if the conjunction is the last token and stream continues
                if wi == len(words) - 1 and not final and not text[-1].isspace():
                    continue
                left = words[:wi]
                if left and _strip_word(left[-1]) in DANGLING:
                    continue
                return offsets[wi]
        return None

    def _safe_word_cut(self, text: str, min_words: int, max_words: int, final: bool) -> int | None:
        words = words_of(text)
        # If the buffer is still short, wait.
        complete_words = len(words) if (text[-1].isspace() or final) else max(0, len(words) - 1)
        if complete_words < max_words:
            return None
        # Wait until the word after the candidate cut has arrived, so a compound
        # verb ("दर्ज कर") is not split just because the light verb is still streaming.
        if not final and complete_words < max_words + 1:
            return None
        # Cut at max_words, then back up if the cut ends on a dangling word or
        # would split a protected token.
        offsets_end: list[int] = []
        in_word = False
        for i, ch in enumerate(text):
            if ch.isspace():
                if in_word:
                    offsets_end.append(i)
                    in_word = False
            else:
                in_word = True
        if final and in_word:
            offsets_end.append(len(text))
        if len(offsets_end) < max_words:
            return None
        cut_index = max_words  # number of words
        # back up over dangling endings, but keep at least min_words
        while cut_index > min_words and _strip_word(words[cut_index - 1]) in DANGLING:
            cut_index -= 1
        if cut_index < min_words:
            return None
        if _strip_word(words[cut_index - 1]) in DANGLING and cut_index <= min_words:
            return None
        # Don't cut right before a unit that belongs with the previous token? skip
        # Do not split a compound verb: noun/verb stem followed by a light verb
        # such as "दर्ज कर", "register kar", "save ho".
        while cut_index > min_words and cut_index < len(words) and _strip_word(words[cut_index]) in LIGHT_VERBS:
            cut_index -= 1
        if cut_index < len(words) and _strip_word(words[cut_index]) in LIGHT_VERBS:
            return None
        end = offsets_end[cut_index - 1]
        return end


class SentenceChunker:
    """Industry standard A: emit only at sentence-ending punctuation."""

    def __init__(self) -> None:
        self._buffer = ""
        self.chunks: list[str] = []

    def push(self, piece: str) -> list[str]:
        self._buffer += piece
        ready: list[str] = []
        while True:
            cut = self._sentence_cut(self._buffer, final=False)
            if cut is None:
                break
            chunk = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if chunk:
                self.chunks.append(chunk)
                ready.append(chunk)
        return ready

    def flush(self) -> list[str]:
        ready: list[str] = []
        while True:
            cut = self._sentence_cut(self._buffer, final=True)
            if cut is None:
                break
            chunk = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if chunk:
                self.chunks.append(chunk)
                ready.append(chunk)
        leftover = self._buffer.strip()
        self._buffer = ""
        if leftover:
            self.chunks.append(leftover)
            ready.append(leftover)
        return ready

    def _sentence_cut(self, text: str, final: bool) -> int | None:
        for index, ch in enumerate(text):
            if ch not in SENTENCE_END:
                continue
            if ch == "." and protected_boundary(text, index):
                # protected_boundary treats trailing "digit." as protected until more arrives.
                if index + 1 >= len(text) and final:
                    return index + 1
                continue
            if index + 1 >= len(text) and not final:
                continue
            return index + 1
        return None


class FixedWordChunker:
    """Industry standard B: emit every 6 words."""

    def __init__(self, words_per_chunk: int = 6) -> None:
        self.words_per_chunk = words_per_chunk
        self._buffer = ""
        self.chunks: list[str] = []

    def push(self, piece: str) -> list[str]:
        self._buffer += piece
        ready: list[str] = []
        while True:
            words = words_of(self._buffer)
            if len(words) < self.words_per_chunk or not self._buffer[-1:].isspace():
                break
            cut = _word_end(self._buffer, self.words_per_chunk)
            chunk = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if chunk:
                self.chunks.append(chunk)
                ready.append(chunk)
        return ready

    def flush(self) -> list[str]:
        leftover = self._buffer.strip()
        self._buffer = ""
        if leftover:
            self.chunks.append(leftover)
            return [leftover]
        return []


def _word_end(text: str, count: int) -> int:
    seen = 0
    in_word = False
    for index, ch in enumerate(text):
        if ch.isspace():
            if in_word:
                seen += 1
                in_word = False
                if seen >= count:
                    return index + 1
        else:
            in_word = True
    return len(text)
