# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0

"""Text segmentation and audio utilities for Qwen-TTS.

The sentence splitter is designed for TTS: text is broken into natural
sentence-sized chunks so the synthesiser can insert pauses between them and
report per-segment progress. The pipeline is:

    1. Split on newlines (the user's explicit semantic boundaries). A newline
       is a *hard* boundary: adjacent lines are never merged back together.
    2. Split each line at strong sentence boundaries (。！？.!?), while
       protecting abbreviations (``Dr.``), decimals (``3.14``) and ellipses.
    3. Force-split any piece that is still longer than ``max_chars``.
    4. Greedily merge short pieces up to a target length so very short
       fragments are not synthesised in isolation — but only *within* a line.
    5. Ensure every segment ends with terminal punctuation.
"""

import re
from typing import List, Optional

import numpy as np

from .loudness import normalize_segment_loudness
from .text_normalize import QUANTITY_UNIT_PATTERN


# ---- Character class constants ----

# Chinese sentence-ending punctuation
_CNS_END = "。！？"  # 。！？
# Chinese pause punctuation
_CNS_PAUSE = "；、，："  # ；、，：
# Chinese opening brackets/quotes
_CNS_OPEN = "“‘（【『「《〈"  # " ' （ 【 『 「 《 〈
# Chinese closing brackets/quotes
_CNS_CLOSE = "”’）】』」》〉"  # " ' ） 】 』 」 》 〉
_ASIDE_CLOSE = dict(zip("(（[【{", ")）]】}"))

# English sentence-ending punctuation
_EN_END = ".!?"
# English pause punctuation
_EN_PAUSE = ";:,"

# All characters that indicate a strong sentence break
_SENTENCE_END_CHARS = set(_CNS_END + _EN_END)
# All characters that indicate a weak pause (potential break point)
_PAUSE_CHARS = set(_CNS_PAUSE + _EN_PAUSE)
# Characters that qualify as valid terminal punctuation
_TERMINAL_CHECK = set("。！？.!?…—")
# Closing brackets/quotes — attached to the preceding sentence when splitting,
# and skipped over when checking for terminal punctuation.
_CLOSING_CHARS = set(_CNS_CLOSE + "\"'＂") | set(")]}）】」』》〉")

# Newline characters — a hard sentence boundary in the scanner. A newline
# always ends the current piece and is dropped from the output (runs of blank
# lines collapse into a single boundary).
_NEWLINE_CHARS = set("\r\n")

# Longest run of letters/dots scanned backwards when identifying the token
# before a period (``U.S.A`` / ``Dr``). Real abbreviations are far shorter;
# the cap keeps the scan linear on pathological input such as a long run of
# dots.
_MAX_ABBREV_TOKEN_SCAN = 32

# A numbered-list marker is at most this many digits (``1.`` .. ``999.``).
# Four or more digits is a year / quantity, not a marker, so ``1990.`` still
# ends a sentence.
_MAX_LIST_MARKER_DIGITS = 3

# Brackets that may wrap a list marker: ``(1.`` / ``（1.`` / ``[1.``.
_LIST_MARKER_OPEN = set(_CNS_OPEN) | set("([{")

# Characters that on their own carry nothing to synthesise: a segment made up
# exclusively of these is dropped (see ``split_text_into_sentences``). Anything
# else — letters, digits, emoji — counts as content.
_CONTENTLESS_CHARS = (
    set(_SENTENCE_END_CHARS) | set(_PAUSE_CHARS) | set(_CLOSING_CHARS)
    | set("\u3000…—·～~")
)

# Regex to detect Chinese characters / Japanese kana (CJK ideographs, CJK
# Extension A, hiragana + katakana). Used to pick a Chinese sentence-ending
# mark (``。``) and to join CJK pieces without a space.
_HAS_CHINESE_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff]")
# Atomic spoken tokens: words, decimals, dates, versions and abbreviations.
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._'’\-][A-Za-z0-9]+)*")
_NUMERAL_CHARS = "零一二两三四五六七八九十百千万亿点"
_SPOKEN_NUMBER = rf"[{_NUMERAL_CHARS}]+"
_WRITTEN_NUMBER = r"[0-9]+(?:[,，][0-9]{3})*(?:[.．][0-9]+)?"
_PROTECTED_SPEECH_RE = re.compile(
    r"银行行长|银行|行长|步行|重新称重|重新|称重|音乐|快乐"
    r"|[正负]?百分之" + _SPOKEN_NUMBER
    + r"|(?<![0-9])[+＋\-−]?" + _WRITTEN_NUMBER + r"[ \t]*[%％]"
    + r"|(?:(?<![0-9])" + _WRITTEN_NUMBER + rf"|(?<![{_NUMERAL_CHARS}])" + _SPOKEN_NUMBER + r")"
    + QUANTITY_UNIT_PATTERN
)

# Common English abbreviations whose trailing period should NOT be treated as a
# sentence boundary.
_EN_ABBREV: set = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "blvd",
    "etc", "vs", "viz", "ie", "eg", "am", "pm", "ltd", "inc", "co", "corp",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "dept", "univ", "est", "approx", "vol", "ed", "no", "nos",
    "fig", "figs", "al", "et", "gen", "govt", "hon", "ibid", "id", "min",
    "misc", "p", "pp", "ref", "refs", "rev", "spec", "usu",
}


def _is_abbrev_or_number_period(text: str, period_pos: int) -> bool:
    """
    Return True if the period at *period_pos* is part of an abbreviation
    (``Dr.``, ``U.S.``) or a decimal/token (``3.14``, ``README.md``) and
    therefore must NOT be treated as a sentence boundary.
    """
    if period_pos < 0 or period_pos >= len(text) or text[period_pos] != ".":
        return False

    # Decimal number: digit on both sides (e.g. ``3.14``, version ``1.0.0``).
    if 0 < period_pos < len(text) - 1:
        if text[period_pos - 1].isdigit() and text[period_pos + 1].isdigit():
            return True

    # File extension / token period: an ASCII letter or digit on both sides
    # with no space after the dot (``README.md``, ``file.txt``, ``v1.2``,
    # ``No.5``) — the dot is part of the token, not a sentence boundary.
    # Restricted to ASCII so CJK text like ``一点.第二点`` still splits, and an
    # uppercase letter after the dot is still a boundary so a missing space
    # (``I am 25.He is 30.``) does not silently merge two sentences.
    if 0 < period_pos < len(text) - 1:
        prev_ch, next_ch = text[period_pos - 1], text[period_pos + 1]
        if (
            prev_ch.isascii() and prev_ch.isalnum()
            and next_ch.isascii() and next_ch.isalnum()
            and not next_ch.isupper()
        ):
            return True

    # Abbreviation: scan backwards to collect the token (letters/dots) before it.
    start = period_pos - 1
    limit = max(0, period_pos - _MAX_ABBREV_TOKEN_SCAN)
    while start >= limit and (text[start].isalpha() or text[start] == "."):
        start -= 1
    token = text[start + 1 : period_pos]   # e.g. "U.S.A" or "Dr" or "U"
    word = token.replace(".", "").lower()
    if word in _EN_ABBREV:
        return True
    # Single letter (e.g. "U." in "U.S.").
    if len(word) == 1 and word.isalpha():
        return True
    # All-initials sequence: every segment between dots is a single letter
    # (e.g. "U.S.A", "U.K"). Empty segments (``".."``) are filtered out first,
    # otherwise ``all()`` over an empty sequence would be vacuously true.
    parts = [p for p in token.split(".") if p]
    if len(parts) > 1 and all(len(p) == 1 and p.isalpha() for p in parts):
        return True
    return False


def _has_chinese(text: str) -> bool:
    """Return True if *text* contains CJK ideographs or Japanese kana.

    These scripts share the ``。`` sentence terminator, so the check decides
    which terminal mark :func:`ensure_sentence_end` appends (and whether merged
    pieces are joined without a space). Korean is deliberately excluded — it
    uses ``.``.
    """
    return bool(_HAS_CHINESE_RE.search(text))


# ---- Public API ----

def ensure_sentence_end(text: str) -> str:
    """
    Ensure *text* ends with sentence-ending punctuation so TTS audio does not
    cut off abruptly.

    Walks backwards past closing brackets / quotes before making the decision.

    * If the last meaningful character is already terminal punctuation
      (``。！？.!?…—``), the text is returned with trailing whitespace stripped.
    * If the sentence ends on a *pause* mark (``，；、：,;:``) it is mid-clause:
      the dangling pause char(s) are dropped before a terminal is appended. This
      is critical for TTS — emitting a malformed ``，。`` makes the synthesiser
      render the final syllable with an unfinished, clipped "comma" prosody (the
      tail character is read only half-way), instead of a proper sentence-final
      falling tone. This is the most common cause of clipped tail syllables on
      the last sentence of long text and on force-split chunks.

    Appends ``。`` for Chinese text, ``.`` otherwise. Non-string or empty input
    is returned unchanged.
    """
    if not isinstance(text, str) or not text:
        return text
    stripped = text.rstrip()
    if not stripped:
        return text

    # Walk backwards past any closing brackets / quotes.
    idx = len(stripped) - 1
    while idx >= 0 and stripped[idx] in _CLOSING_CHARS:
        idx -= 1

    if idx >= 0 and stripped[idx] in _TERMINAL_CHECK:
        return stripped  # already has valid terminal punctuation

    # Last meaningful char is NOT terminal. Separate the trailing closing
    # brackets/quotes we walked over, then drop any dangling pause marks /
    # whitespace so we never emit a malformed "，。" sequence.
    closing = stripped[idx + 1:]
    core = stripped[: idx + 1]
    while core and (core[-1] in _PAUSE_CHARS or core[-1].isspace()):
        core = core[:-1]
    if not core:
        return text  # nothing but pause marks / whitespace — leave unchanged

    base = core + closing
    terminal = "。" if _has_chinese(base) else "."
    return base + terminal


def _scan_sentence_breaks(line: str) -> List[str]:
    """
    Scan *line* character by character and split it at sentence boundaries,
    returning a list of raw (un-merged) sentence pieces.

    A boundary is a sentence-ending character (``。！？.!?``) that is:
      * not an abbreviation or decimal period,
      * not part of a multi-dot ellipsis run (``...``),
    after which we also consume any run of trailing terminal punctuation
    (``？！`` → kept together) and any trailing closing quotes / brackets.

    A newline (``\\n`` or ``\\r``, e.g. from ``\\r\\n``) is also a hard
    boundary: the piece ends there and the newline itself is dropped from the
    output. Runs of consecutive newlines (blank lines) collapse into a single
    boundary and never produce an empty piece.
    """
    pieces: List[str] = []
    start = 0
    i = 0
    n = len(line)
    # An aside can contain its own question or exclamation without ending
    # the enclosing sentence. Unmatched brackets must not hide the rest.
    stack = []
    boundaries = {}
    previous = ""
    for pos, char in enumerate(line):
        if char in _ASIDE_CLOSE:
            stack.append((pos, _ASIDE_CLOSE[char], previous.isalnum()))
        elif stack and char == stack[-1][1]:
            opening, _, inline = stack.pop()
            if inline:
                boundaries[opening] = 1
                boundaries[pos] = -1
        if not char.isspace():
            previous = char
    aside_depth = 0

    while i < n:
        ch = line[i]
        aside_depth += boundaries.get(i, 0)
        if ch in _NEWLINE_CHARS:
            # Hard boundary: cut the accumulated piece, drop the newline(s).
            j = i
            while j < n and line[j] in _NEWLINE_CHARS:
                j += 1
            piece = line[start:i].strip()
            if piece:
                pieces.append(piece)
            start = j
            i = j
            continue
        if aside_depth or ch not in _SENTENCE_END_CHARS:
            i += 1
            continue

        # English '.' — ignore decimals, abbreviations and ellipsis runs.
        if ch == ".":
            if _is_abbrev_or_number_period(line, i):
                i += 1
                continue
            # List marker: digits immediately before the dot (``1.``),
            # optionally wrapped in an opening bracket (``（1.`` / ``(1.``). A
            # marker is preceded by whitespace (or the start of the piece) and
            # followed by whitespace — that is what separates ``1. First item``
            # from a period that ends a sentence, so ``I am 25.He is 30.`` still
            # splits. Capped at a few digits so a year / quantity
            # (``1990. Then …``) is not mistaken for a marker.
            j = i - 1
            while j >= start and (line[j].isdigit() or line[j] in _LIST_MARKER_OPEN):
                j -= 1
            marker = line[j + 1 : i].lstrip("".join(_LIST_MARKER_OPEN))
            if (
                marker.isdigit()
                and len(marker) <= _MAX_LIST_MARKER_DIGITS
                and (j < start or line[j].isspace())
                and (i + 1 >= n or line[i + 1].isspace())
            ):
                i += 1
                continue
            # part of "..." (dot immediately before or after)?
            if (i + 1 < n and line[i + 1] == ".") or (i > 0 and line[i - 1] == "."):
                i += 1
                continue

        # Consume a run of consecutive sentence-ending chars (e.g. "？！", "?!").
        j = i + 1
        while j < n and line[j] in _SENTENCE_END_CHARS:
            # stop the run at an abbreviation/decimal '.' that should not break
            if line[j] == "." and _is_abbrev_or_number_period(line, j):
                break
            j += 1
        # Attach trailing closing quotes / brackets to this sentence.
        while j < n and line[j] in _CLOSING_CHARS:
            j += 1

        piece = line[start:j].strip()
        if piece:
            pieces.append(piece)
        start = j
        i = j

    tail = line[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _find_force_split_point(text: str, target: int) -> int:
    """
    Find the best split position near *target* chars, preferring sentence-ending
    punctuation > pause marks > spaces, and falling back to *target* itself.
    Returns an index in ``(0, len(text))``.
    """
    n = len(text)
    if target >= n:
        return n
    best = target
    best_score = -(10 ** 9)
    window = max(40, target // 5)  # adaptive window

    lo = max(1, target - window)
    limit = int(target * 1.2)
    hi = min(n, target + window + 1, limit + 1)
    blocked = set()
    for pattern in (_ASCII_TOKEN_RE, _PROTECTED_SPEECH_RE):
        for token in pattern.finditer(text):
            if token.start() >= hi:
                break
            if token.end() - token.start() <= limit:
                blocked.update(range(token.start() + 1, min(token.end(), hi)))

    for pos in range(lo, hi):
        if pos in blocked:
            continue
        ch = text[pos - 1]  # the char that would end the left part
        if ch in _SENTENCE_END_CHARS:
            # A period that is part of a decimal / abbreviation (``1.0.0``,
            # ``Dr.``) is not a real boundary: cutting here would tear the token
            # and leave a piece ending in a dangling period.
            if ch == "." and _is_abbrev_or_number_period(text, pos - 1):
                continue
            score = 100
        elif ch in _PAUSE_CHARS:
            score = 50
        elif ch in (" ", "　"):
            score = 30
        else:
            continue
        score -= abs(pos - target)  # penalise distance from target
        if score > best_score:
            best_score = score
            best = pos

    # Protect normal words/numbers without weakening the established length
    # guard for pathological unbroken runs (e.g. hundreds of ASCII characters).
    if best in blocked:
        best = min(
            (pos for pos in range(1, hi) if pos not in blocked),
            key=lambda pos: abs(pos - target),
            default=target,
        )
    return best


def _force_split(piece: str, max_chars: int) -> List[str]:
    """Iteratively break *piece* into chunks no longer than ~``max_chars``."""
    out: List[str] = []
    rest = piece.strip()
    # Allow a little slack so we do not split a piece that is only marginally
    # over the limit.
    limit = int(max_chars * 1.2)
    while len(rest) > limit:
        cut = _find_force_split_point(rest, max_chars)
        if cut <= 0 or cut >= len(rest):
            break
        head = rest[:cut].strip()
        if head:
            out.append(head)
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return out


def split_line_by_punctuation(line: str, max_chars: int = 300) -> List[str]:
    """
    Split a single *line* into sentence pieces.

    * Splits at every strong sentence boundary (``。！？.!?``) regardless of the
      line length, keeping the punctuation at the end of each piece.
    * Newline characters (``\\n`` / ``\\r``) act as hard sentence boundaries
      too and are dropped from the output, so text with embedded line breaks
      (``"a\\nb"``) never leaks a raw newline into a piece.
    * English abbreviation periods (``Dr.``, ``U.S.``), decimal points and
      ellipses are not treated as boundaries.
    * Trailing closing quotes / brackets stay attached to their sentence.
    * Any resulting piece longer than ``max_chars`` (up to a 20% slack) is
      force-split near a pause or space.
    """
    if not isinstance(line, str):
        return []
    line = line.strip()
    if not line:
        return []
    if max_chars <= 0:
        max_chars = 300

    pieces = _scan_sentence_breaks(line)
    result: List[str] = []
    for piece in pieces:
        if len(piece) > int(max_chars * 1.2):
            result.extend(_force_split(piece, max_chars))
        else:
            result.append(piece)
    return result


def _merge_short_sentences(
    sentences: List[str],
    max_chars: int,
    min_chars: int,
) -> List[str]:
    """
    Greedily merge adjacent pieces so each output sentence reaches roughly
    *min_chars* without exceeding *max_chars*. A final tail shorter than
    *min_chars* is merged backwards into the previous sentence when it fits.
    """

    def _sep(a: str, b: str) -> str:
        """Separator when joining two pieces: none for CJK, a space otherwise."""
        return "" if (_has_chinese(a) or _has_chinese(b)) else " "

    merged: List[str] = []
    buf = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if not buf:
            buf = s
            continue
        sep = _sep(buf, s)
        # Keep accumulating while the buffer is still short and there is room.
        if len(buf) < min_chars and len(buf) + len(sep) + len(s) <= max_chars:
            buf = buf + sep + s
        else:
            merged.append(buf)
            buf = s
    if buf:
        merged.append(buf)

    # Backward pass for a still-too-short final piece.
    if len(merged) >= 2 and len(merged[-1]) < min_chars:
        last = merged.pop()
        prev = merged.pop()
        sep = _sep(prev, last)
        if len(prev) + len(sep) + len(last) <= max_chars:
            merged.append(prev + sep + last)
        else:
            merged.append(prev)
            merged.append(last)

    return merged


def split_text_into_sentences(
    text: str,
    max_chars_per_sentence: int = 300,
    min_chars_per_sentence: int = 50,
) -> List[str]:
    """
    Split long *text* into a list of TTS-ready sentence strings.

    Pipeline: newline split → sentence-boundary split → force-split over-long
    pieces → merge short pieces (within a line only) → enforce terminal
    punctuation.

    A newline is a *hard* boundary: each non-empty line yields its own
    segment(s), and adjacent lines are never merged back together, so the
    user's explicit line breaks are preserved in the TTS output.

    Parameters
    ----------
    text:
        Input text. Non-string or blank input yields ``[]``.
    max_chars_per_sentence:
        Target segment length; pieces longer than 120% of this are force-split
        near a pause or space. Values ``<= 0`` fall back to the default.
    min_chars_per_sentence:
        Pieces shorter than this are merged with neighbours *within the same
        line* when possible.

    Returns
    -------
    List[str]
        Cleaned sentence strings, each ending with terminal punctuation.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    if max_chars_per_sentence <= 0:
        max_chars_per_sentence = 300
    if min_chars_per_sentence < 0:
        min_chars_per_sentence = 0
    # min must never exceed max, or merging would loop indefinitely conceptually.
    min_chars_per_sentence = min(min_chars_per_sentence, max_chars_per_sentence)

    text = text.strip()

    # ---- Step 1: split on newlines (hard boundaries) ----
    # splitlines() handles \n, \r\n and \r consistently.
    all_sentences: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # ---- Step 2 & 3: sentence-boundary split → force split ----
        pieces = split_line_by_punctuation(line, max_chars_per_sentence)
        # ---- Step 4: merge short pieces within this line only; lines are
        # never merged across a newline boundary ----
        all_sentences.extend(
            _merge_short_sentences(pieces, max_chars_per_sentence, min_chars_per_sentence)
        )

    if not all_sentences:
        return []

    # ---- Step 5: enforce terminal punctuation ----
    # A piece made up entirely of punctuation (``，，，``) has no content to
    # synthesise and cannot be terminated, so it is dropped rather than sent to
    # the model as a sentence ending on a pause mark. Emoji and other non-CJK
    # symbols are content, so they are kept.
    return [
        ensure_sentence_end(s.strip())
        for s in all_sentences
        if s.strip() and any(ch not in _CONTENTLESS_CHARS for ch in s)
    ]


# ---- Audio helpers ----

def create_silence_waveform(duration_ms: int, sr: int) -> np.ndarray:
    """Create a silent waveform of *duration_ms* milliseconds at sample rate *sr*."""
    silence_len = int(sr * duration_ms / 1000)
    return np.zeros(max(0, silence_len), dtype=np.float32)


def merge_audio_segments(
    segments: List[np.ndarray],
    silence_ms: int = 150,
    sr: int = 24000,
    tail_silence_ms: int = 0,
    normalize_loudness: bool = False,
) -> np.ndarray:
    """
    Concatenate audio *segments*, inserting *silence_ms* of silence between each.

    *tail_silence_ms* provides a playback margin after the final segment
    (defaults to 0). It does not restore speech missing from the generated audio.
    *normalize_loudness* applies a constant gain to each raw segment before
    merging; the input arrays and their timing are left unchanged.

    Returns a single 1-D ``float32`` numpy array (empty if *segments* is empty).
    """
    if not segments:
        return np.array([], dtype=np.float32)

    if normalize_loudness:
        segments = [normalize_segment_loudness(seg, sr) for seg in segments]

    tail = create_silence_waveform(tail_silence_ms, sr) if tail_silence_ms > 0 else None

    if len(segments) == 1:
        only = np.asarray(segments[0], dtype=np.float32)
        if tail is not None and tail.size:
            return np.concatenate([only, tail])
        return only

    silence = create_silence_waveform(silence_ms, sr)
    parts = []
    for i, seg in enumerate(segments):
        if i > 0 and silence.size:
            parts.append(silence)
        parts.append(np.asarray(seg, dtype=np.float32))
    if tail is not None and tail.size:
        parts.append(tail)
    return np.concatenate(parts)
