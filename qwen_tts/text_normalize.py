# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0

"""Chinese number-reading normalisation for TTS input.

The synthesiser reads whatever digits it is handed, which makes the reading of
a date a coin flip: ``2020年`` can come out as ``两千零二十年`` although a year
is always spoken digit by digit (``二零二零年``). This module rewrites such
expressions into the characters a speaker is expected to produce, so the
reading is decided by code instead of being left to the acoustic model.

Dates, clock times, ordinals, percentages and quantities with known units are
converted. Bare numbers, version strings, identifiers and URLs are preserved.
"""

import re
from typing import Callable, List, Match, Tuple

# ---- Chinese numerals ----

_DIGITS = "零一二三四五六七八九"
_UNITS = ("", "十", "百", "千")
_GROUP_UNITS = ("", "万", "亿", "万亿")
QUANTITY_UNIT_PATTERN = (
    r"(?:(?:万亿|[百千万亿])?(?:千克|公斤|公里|厘米|毫米|平方米|立方米|人民币|"
    r"元|人|个(?!月)人?|件|台|部|本|家|吨|克|米)|[万亿](?![\d万亿]))"
)


def _digits_to_chinese(digits: str) -> str:
    """Read *digits* one by one: ``"2020"`` -> ``"二零二零"``.

    This is how years are spoken.
    """
    return "".join(_DIGITS[int(ch)] for ch in digits)


def _int_to_chinese(n: int) -> str:
    """Read *n* as a cardinal number: ``15`` -> ``"十五"``, ``31`` ->
    ``"三十一"``, ``105`` -> ``"一百零五"``.

    Supports up to sixteen decimal digits, grouped by powers of ten thousand.
    """
    if n <= 0:
        return _DIGITS[0]
    if n >= 10000:
        parts = []
        zero = False
        for i, unit in reversed(list(enumerate(_GROUP_UNITS))):
            group, n = divmod(n, 10000 ** i)
            if not group:
                zero = bool(parts)
                continue
            if parts and (zero or group < 1000):
                parts.append("零")
            spoken = _int_to_chinese(group)
            if parts and 10 <= group < 20:
                spoken = "一" + spoken
            parts.append(spoken + unit)
            zero = False
        return "".join(parts)
    s = str(n)
    out: List[str] = []
    pending_zero = False
    for i, ch in enumerate(s):
        d = int(ch)
        if d == 0:
            # A run of zeros collapses into a single 零, and a trailing run is
            # dropped entirely (1000 -> 一千, not 一千零零零).
            pending_zero = True
            continue
        if pending_zero and out:
            out.append(_DIGITS[0])
        pending_zero = False
        out.append(_DIGITS[d] + _UNITS[len(s) - 1 - i])
    result = "".join(out)
    # 一十 is only correct inside a larger number; 10-19 read as 十..十九.
    if result.startswith("一十"):
        result = result[1:]
    return result


def _minute_to_chinese(minute: str) -> str:
    """Read a minute field from the raw digit string.

    The written form keeps its leading zero, and so does the reading: ``9:05``
    is ``九点零五分``, not ``九点五分``.
    """
    if len(minute) > 1 and minute[0] == "0":
        return _digits_to_chinese(minute)
    return _int_to_chinese(int(minute))


# ---- Rules ----

# Dash-like range separators, as *raw class members* (``-`` first so it stays a
# literal). Kept unbracketed so it can be spliced into a larger class below.
_RANGE_SEP_CHARS = "-~～—–－"

# ``2020-2021年`` / ``2020年到2021年`` / ``2020年-2021年`` / ``2020至2021年``.
# The middle ``年?`` is captured so that a source that spells the first year in
# full (``2020年到2021年``) keeps both 年 — dropping it would read as
# ``二零二零到二零二一年`` instead of ``二零二零年到二零二一年``. A dash form
# without it (``2020-2021年``) gains none. The trailing ``年`` is required (and
# consumed) so a bare ``2020-2021`` — a page range, say — is not a year span.
_YEAR_RANGE_RE = re.compile(
    rf"(?<!\d)(\d{{4}})\s*(年?)\s*([{_RANGE_SEP_CHARS}至到])\s*(\d{{4}})年"
)

# ``2020年``. The lookbehind keeps a longer digit run (``12345年``) intact.
_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(?=年)")

# ``15:30`` / ``9：05``; a trailing colon or digit means seconds / a longer
# field, which is left alone (``15:30:00``).
_CLOCK_RE = re.compile(r"(?<![\d:：])(\d{1,2})[:：](\d{2})(?![:：\d])")

# ``15点30分`` / ``9点05分``.
_DIAN_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2})点(\d{1,2})分")

# ``周3`` / ``星期3`` / ``礼拜3``.
_WEEK_RE = re.compile(r"(周|星期|礼拜)([1-7])(?!\d)")

# ``3月``. Out-of-range values (``0月`` / ``13月``) do not match the range
# check and are returned unchanged.
_MONTH_RE = re.compile(r"(?<!\d)(\d{1,2})(?=月)")

# ``15日`` / ``3号``.
_DAY_RE = re.compile(r"(?<!\d)(\d{1,2})(?=[日号])")

# ``第3章``. The lookahead requires a Chinese character after the number, so
# ``第3`` alone and ``第3.5`` (a decimal section) are left alone.
_ORDINAL_RE = re.compile(r"第(\d{1,4})(?=[\u4e00-\u9fff])")

_PROTECTED_RE = re.compile(
    r"https?://[^\s，。！？；、）】]+"
    r"|(?:编号|型号|版本(?:号)?|电话|手机(?:号)?|邮编)[：: \t]*[Vv]?[A-Za-z0-9][A-Za-z0-9._+\-/]*(?:号)?"
    r"|[A-Za-z0-9]+(?:\.[0-9]+){2,}"
    r"|[A-Za-z]+[0-9][A-Za-z0-9._-]*"
)
_INTEGER = r"(?:[0-9]{1,3}(?:[,，][0-9]{3})+|[0-9]{1,16})"
_NUMBER = rf"(?P<sign>[+＋\-−]?)(?P<int>{_INTEGER})(?:[.．](?P<frac>[0-9]+))?"
_NUMBER_START = r"(?<![A-Za-z0-9_./．+＋\-−])(?<![0-9],)(?<!第)"
_PERCENT_RE = re.compile(_NUMBER_START + _NUMBER + r"[ \t]*[%％]")
_QUANTITY_RE = re.compile(_NUMBER_START + _NUMBER + r"(?P<unit>" + QUANTITY_UNIT_PATTERN + r")")
_NUMBER_WITH_UNIT = rf"[+＋\-−]?{_INTEGER}(?:[.．][0-9]+)?(?:[ \t]*[%％]|{QUANTITY_UNIT_PATTERN})"
_NUMBER_RANGE_RE = re.compile(
    rf"{_NUMBER_START}({_NUMBER_WITH_UNIT})[ \t]*[-~～—–－][ \t]*({_NUMBER_WITH_UNIT})"
)


def _spoken_number(m: Match[str], prefix: str = "", suffix: str = "") -> str:
    integer = m["int"].replace(",", "").replace("，", "")
    if len(integer) > 16 or (len(integer) > 1 and integer.startswith("0")):
        return m[0]
    sign = {"-": "负", "−": "负", "+": "正", "＋": "正"}.get(m["sign"], "")
    fraction = "点" + _digits_to_chinese(m["frac"]) if m["frac"] else ""
    cardinal = _int_to_chinese(int(integer))
    if integer == "2" and not fraction and suffix.startswith(("个", "百", "千", "万", "亿")):
        cardinal = "两"
    return sign + prefix + cardinal + fraction + suffix


def _repl_year_range(m: Match[str]) -> str:
    # A dash is spoken as 到; a written 至 already carries its own reading.
    separator = "至" if m.group(3) == "至" else "到"
    return (
        f"{_digits_to_chinese(m.group(1))}{m.group(2)}{separator}"
        f"{_digits_to_chinese(m.group(4))}年"
    )


def _repl_year(m: Match[str]) -> str:
    return _digits_to_chinese(m.group(1))


def _repl_month(m: Match[str]) -> str:
    n = int(m.group(1))
    return _int_to_chinese(n) if 1 <= n <= 12 else m.group(0)


def _repl_day(m: Match[str]) -> str:
    n = int(m.group(1))
    return _int_to_chinese(n) if 1 <= n <= 31 else m.group(0)


def _repl_clock(m: Match[str]) -> str:
    hour, minute = int(m.group(1)), m.group(2)
    if not 0 <= hour <= 23 or int(minute) > 59:
        return m.group(0)
    if minute == "00":
        # ``15:00`` is spoken 十五点, never 十五点零零分.
        return f"{_int_to_chinese(hour)}点"
    return f"{_int_to_chinese(hour)}点{_minute_to_chinese(minute)}分"


def _repl_dian_clock(m: Match[str]) -> str:
    hour, minute = int(m.group(1)), m.group(2)
    if not 0 <= hour <= 23 or int(minute) > 59:
        return m.group(0)
    return f"{_int_to_chinese(hour)}点{_minute_to_chinese(minute)}分"


def _repl_week(m: Match[str]) -> str:
    return f"{m.group(1)}{_DIGITS[int(m.group(2))]}"


def _repl_ordinal(m: Match[str]) -> str:
    return f"第{_int_to_chinese(int(m.group(1)))}"


# Applied top to bottom. The year range runs before the plain year so it can
# consume the separator *and* the 年 between the two numbers; every other pair
# is anchored on a different unit and cannot overlap.
_RULES: List[Tuple[re.Pattern, Callable[[Match[str]], str]]] = [
    (_YEAR_RANGE_RE, _repl_year_range),
    (_YEAR_RE, _repl_year),
    (_CLOCK_RE, _repl_clock),
    (_DIAN_CLOCK_RE, _repl_dian_clock),
    (_WEEK_RE, _repl_week),
    (_MONTH_RE, _repl_month),
    (_DAY_RE, _repl_day),
    (_ORDINAL_RE, _repl_ordinal),
]


def normalize_zh(text: str) -> str:
    """Rewrite Chinese dates, times, ordinals, percentages and quantities.

    Years are read digit by digit (``2020年`` -> ``二零二零年``) while months,
    days, clock fields and ordinals use the cardinal reading (``3月15日`` ->
    ``三月十五日``, ``第3章`` -> ``第三章``).

    The conversion is idempotent: the output contains no digits where a rule
    matched, so applying it twice gives the same string. Text without any
    anchored expression is returned unchanged.

    Parameters
    ----------
    text:
        Input text. Non-string or empty input is returned as-is.

    Returns
    -------
    str
        The text with anchored numbers spelled out.
    """
    if not isinstance(text, str) or not text:
        return text
    def rewrite(part: str) -> str:
        for pattern, repl in _RULES:
            part = pattern.sub(repl, part)
        part = _NUMBER_RANGE_RE.sub(r"\1到\2", part)
        part = _PERCENT_RE.sub(lambda m: _spoken_number(m, prefix="百分之"), part)
        return _QUANTITY_RE.sub(lambda m: _spoken_number(m, suffix=m["unit"]), part)

    parts = []
    start = 0
    for protected in _PROTECTED_RE.finditer(text):
        parts.extend((rewrite(text[start:protected.start()]), protected[0]))
        start = protected.end()
    parts.append(rewrite(text[start:]))
    return "".join(parts)
