"""Conservative inference scheduling; delivery order remains the manifest order.

SPDX-License-Identifier: 0BSD
"""
from collections import deque
from itertools import islice
import re
from typing import Iterator, Sequence

from ..text_utils import _scan_sentence_breaks

SEQUENTIAL = "sequential"
PAIRED = "paired"
SENTENCE_PAIRS = "sentence_pairs"
SPEED_MODES = (SEQUENTIAL, PAIRED, SENTENCE_PAIRS)


def plan_pairs(indices: Sequence[int], texts: Sequence[str]) -> Iterator[list[int]]:
    pending = deque(indices)
    lengths = [len(text.strip()) for text in texts]
    while pending:
        first = pending.popleft()
        length = lengths[first]
        candidates = [
            other for other in islice(pending, 4)
            if 0 < max(length, lengths[other]) <= 120
            and max(length, lengths[other]) * 2 <= min(length, lengths[other]) * 3
        ]
        if candidates:
            other = min(candidates, key=lambda index: abs(lengths[index] - length))
            pending.remove(other)
            yield [first, other]
        else:
            yield [first]


_CLOSE = dict(zip("“‘（【『「《〈([{", "”’）】』」》〉)]}"))
_SYMMETRIC_QUOTES = "\"＂'"
_TERMINAL = re.compile(r"""[。！？.!?][”’）】』」》〉)\]}"＂']*$""")


def sentence_chunks(text: str) -> list[str]:
    """Split only at complete natural sentence boundaries, never by length."""
    if len(text) <= 120 or "\n" in text or "\r" in text:
        return [text]
    pieces = _scan_sentence_breaks(text)
    chunks = []
    stack: list[str] = []
    start = end = 0
    for piece in pieces:
        pos = text.find(piece, end)
        end = pos + len(piece)
        for index, ch in enumerate(piece, pos):
            if ch == "'" and index and index + 1 < len(text):
                left, right = text[index - 1], text[index + 1]
                if left.isascii() and right.isascii() and left.isalnum() and right.isalnum():
                    continue
            if ch in _CLOSE:
                stack.append(_CLOSE[ch])
            elif stack and ch == stack[-1]:
                stack.pop()
            elif ch in _SYMMETRIC_QUOTES:
                stack.append(ch)
        # A closing quote can be followed by an attribution ("…。"她说。).
        # Keep that attachment rather than treating the quoted end as final.
        following = text[end:].lstrip()
        attached_quote = piece.endswith(tuple("”’」』" + _SYMMETRIC_QUOTES)) and following and following[0].isalnum()
        if not stack and not attached_quote and _TERMINAL.search(piece):
            chunks.append(text[start:end].strip())
            start = end
    # Leave incomplete tails or unbalanced quotes with their context.
    if text[start:].strip():
        return [text]
    return chunks if len(chunks) > 1 and all(any(c.isalnum() for c in s) for s in chunks) else [text]
