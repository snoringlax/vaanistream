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
