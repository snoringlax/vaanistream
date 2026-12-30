# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Hinglish/Indic clause chunker for first-audio TTS.

Splits on clause punctuation used in mixed Hindi/English and Tamil-English
speech, and falls back to a token-count threshold so TTS can start before
the full reply is done.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLAUSE_SEPARATORS = (",", ".", "?", "!", "।", "—", ";", ":")
_SEPARATOR_SET = set(CLAUSE_SEPARATORS)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    for char in text:
        if char.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
            continue
        if char in _SEPARATOR_SET:
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(char)
            continue
        buf.append(char)
    if buf:
        tokens.append("".join(buf))
    return tokens


def split_clauses(
    text: str,
    min_tokens: int = 8,
    first_chunk_tokens: int = 4,
) -> list[str]:
    chunker = ClauseChunker(min_tokens=min_tokens, first_chunk_tokens=first_chunk_tokens)
    clauses = chunker.push(text)
    clauses.extend(chunker.flush())
    return clauses


@dataclass
class ClauseChunker:
    min_tokens: int = 8
    first_chunk_tokens: int = 4
    _buffer: str = ""
    _emitted: int = 0
    clauses: list[str] = field(default_factory=list)

    def push(self, piece: str) -> list[str]:
        if not piece:
            return []
        self._buffer += piece
        ready: list[str] = []
        while True:
            clause = self._take_ready()
            if clause is None:
                break
            ready.append(clause)
        return ready

    def flush(self) -> list[str]:
        leftover = self._buffer.strip()
        self._buffer = ""
        if leftover:
            self.clauses.append(leftover)
            self._emitted += 1
            return [leftover]
        return []

    def _take_ready(self) -> str | None:
        text = self._buffer
        if not text:
            return None

        cut = self._punctuation_cut(text)
        if cut is None:
            tokens = tokenize(text)
            threshold = self.first_chunk_tokens if self._emitted == 0 else self.min_tokens
            if len(tokens) >= threshold and text[-1].isspace():
                cut = len(text)
            else:
                return None

        clause = text[:cut].strip()
        self._buffer = text[cut:].lstrip()
        if not clause:
            return None
        self.clauses.append(clause)
        self._emitted += 1
        return clause

    def _punctuation_cut(self, text: str) -> int | None:
        for index, char in enumerate(text):
            if char not in _SEPARATOR_SET:
                continue
            # Keep decimals and times like 9.30 together.
            if char == "." and index > 0 and index + 1 < len(text):
                if text[index - 1].isdigit() and text[index + 1].isdigit():
                    continue
            end = index + 1
            clause = text[:end].strip()
            if not clause:
                continue
            # Don't emit a 1-character clause unless it is the whole leftover later.
            if len(tokenize(clause)) < 1:
                continue
            return end
        return None


def word_tokens(text: str) -> list[str]:
    """Split on whitespace so Indic/Devanagari words stay intact."""
    return [part for part in (text or "").split() if part]


@dataclass
class MicroChunker:
    """Flush 4-6 words for first audio, then larger chunks for prosody."""

    first_words: int = 5
    later_words: int = 10
    _buffer: str = ""
    _emitted: int = 0
    chunks: list[str] = field(default_factory=list)

    def push(self, piece: str) -> list[str]:
        if not piece:
            return []
        self._buffer += piece
        ready: list[str] = []
        while True:
            chunk = self._take_ready()
            if chunk is None:
                break
            ready.append(chunk)
        return ready

    def flush(self) -> list[str]:
        leftover = self._buffer.strip()
        self._buffer = ""
        if leftover:
            self.chunks.append(leftover)
            self._emitted += 1
            return [leftover]
        return []

    def _take_ready(self) -> str | None:
        text = self._buffer
        if not text:
            return None
        words = word_tokens(text)
        threshold = self.first_words if self._emitted == 0 else self.later_words
        # Prefer a punctuation boundary once the first micro-chunk is long enough.
        punct = self._punct_cut(text)
        punct_words = len(word_tokens(text[:punct])) if punct is not None else 0
        if self._emitted == 0 and punct is not None and 1 <= punct_words <= 6:
            cut = punct
        elif self._emitted > 0 and punct is not None and punct_words >= 6:
            cut = punct
        elif len(words) >= threshold and (text[-1].isspace() or (punct is not None and punct_words >= threshold)):
            cut = self._word_cut(text, min(threshold, 6 if self._emitted == 0 else threshold))
        else:
            return None
        chunk = text[:cut].strip()
        self._buffer = text[cut:].lstrip()
        if not chunk:
            return None
        self.chunks.append(chunk)
        self._emitted += 1
        return chunk

    def _word_cut(self, text: str, count: int) -> int:
        seen = 0
        in_word = False
        for index, char in enumerate(text):
            if char.isspace():
                if in_word:
                    seen += 1
                    in_word = False
                    if seen >= count:
                        return index + 1
            else:
                in_word = True
        return len(text)

    def _punct_cut(self, text: str) -> int | None:
        for index, char in enumerate(text):
            if char not in _SEPARATOR_SET:
                continue
            if char == "." and index > 0 and index + 1 < len(text):
                if text[index - 1].isdigit() and text[index + 1].isdigit():
                    continue
            return index + 1
        return None


@dataclass
class AdaptiveChunker:
    """Flush on clause punctuation, 8 words, or 220 ms after the first token."""

    max_words: int = 8
    later_words: int = 14
    max_wait_ms: float = 220.0
    _buffer: str = ""
    _emitted: int = 0
    _first_token_ms: float | None = None
    chunks: list[str] = field(default_factory=list)

    def push(self, piece: str, now_ms: float | None = None) -> list[str]:
        if piece:
            if self._first_token_ms is None and now_ms is not None:
                self._first_token_ms = now_ms
            self._buffer += piece
        ready: list[str] = []
        while True:
            chunk = self._take_ready(now_ms)
            if chunk is None:
                break
            ready.append(chunk)
        return ready

    def poll(self, now_ms: float) -> list[str]:
        return self.push("", now_ms=now_ms)

    def flush(self) -> list[str]:
        leftover = self._buffer.strip()
        self._buffer = ""
        self._first_token_ms = None
        if leftover:
            self.chunks.append(leftover)
            self._emitted += 1
            return [leftover]
        return []

    def _take_ready(self, now_ms: float | None) -> str | None:
        text = self._buffer
        if not text.strip():
            return None
        words = word_tokens(text)
        punct = self._punct_cut(text)
        threshold = self.max_words if self._emitted == 0 else self.later_words
        timed_out = (
            now_ms is not None
            and self._first_token_ms is not None
            and (now_ms - self._first_token_ms) >= self.max_wait_ms
            and len(words) >= 1
        )
        if punct is not None:
            cut = punct
        elif len(words) >= threshold and (text[-1].isspace() or text[-1] in _SEPARATOR_SET):
            cut = len(text)
        elif timed_out:
            cut = len(text)
        else:
            return None
        chunk = text[:cut].strip()
        self._buffer = text[cut:].lstrip()
        if not chunk:
            return None
        self.chunks.append(chunk)
        self._emitted += 1
        if not self._buffer:
            self._first_token_ms = None
        elif now_ms is not None:
            self._first_token_ms = now_ms
        return chunk

    def _punct_cut(self, text: str) -> int | None:
        for index, char in enumerate(text):
            if char not in _SEPARATOR_SET:
                continue
            if char == "." and index > 0 and index + 1 < len(text):
                if text[index - 1].isdigit() and text[index + 1].isdigit():
                    continue
            clause = text[: index + 1].strip()
            if clause:
                return index + 1
        return None


def split_micro_chunks(text: str, first_words: int = 5, later_words: int = 10) -> list[str]:
    chunker = MicroChunker(first_words=first_words, later_words=later_words)
    chunks = chunker.push(text)
    chunks.extend(chunker.flush())
    return chunks

