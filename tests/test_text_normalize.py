# coding=utf-8
"""Unit tests for qwen_tts.text_normalize Chinese number-reading rules."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qwen_tts.text_normalize import (
    normalize_zh,
    _int_to_chinese,
    _digits_to_chinese,
)


# ── Chinese numeral helpers ───────────────────────────────────────────────────

class TestDigitsToChinese:
    def test_year_reading(self):
        assert _digits_to_chinese("2020") == "二零二零"

    def test_leading_zeros_kept(self):
        assert _digits_to_chinese("05") == "零五"

    def test_all_digits(self):
        assert _digits_to_chinese("0123456789") == "零一二三四五六七八九"


class TestIntToChinese:
    def test_single_digit(self):
        assert _int_to_chinese(5) == "五"

    def test_ten_to_nineteen_drop_yi(self):
        assert _int_to_chinese(10) == "十"
        assert _int_to_chinese(12) == "十二"
        assert _int_to_chinese(19) == "十九"

    def test_twenties_and_beyond(self):
        assert _int_to_chinese(20) == "二十"
        assert _int_to_chinese(21) == "二十一"
        assert _int_to_chinese(31) == "三十一"
        assert _int_to_chinese(59) == "五十九"

    def test_hundreds_with_interior_zero(self):
        assert _int_to_chinese(100) == "一百"
        assert _int_to_chinese(105) == "一百零五"
        assert _int_to_chinese(110) == "一百一十"

    def test_thousands_with_interior_zero(self):
        assert _int_to_chinese(1000) == "一千"
        assert _int_to_chinese(1005) == "一千零五"
        assert _int_to_chinese(2020) == "二千零二十"

    def test_zero(self):
        assert _int_to_chinese(0) == "零"


# ── Years ─────────────────────────────────────────────────────────────────────

class TestYears:
    def test_year_read_digit_by_digit(self):
        assert normalize_zh("2020年") == "二零二零年"

    def test_year_with_nineties(self):
        assert normalize_zh("1998年") == "一九九八年"

    def test_year_with_zeros(self):
        assert normalize_zh("2000年") == "二零零零年"
        assert normalize_zh("1900年") == "一九零零年"

    def test_year_in_sentence(self):
        assert normalize_zh("他出生于1998年。") == "他出生于一九九八年。"

    def test_two_digit_year_is_left_alone(self):
        # "21年" is ambiguous (2021? a duration?) — the model decides.
        assert normalize_zh("工作21年") == "工作21年"

    def test_five_digit_run_is_not_a_year(self):
        # The lookbehind stops the regex from slicing 2345 out of 12345.
        assert normalize_zh("12345年") == "12345年"

    def test_bare_four_digits_unchanged(self):
        assert normalize_zh("2020") == "2020"

    def test_year_range_with_dash(self):
        assert normalize_zh("2020-2021年") == "二零二零到二零二一年"

    def test_year_range_with_到(self):
        assert normalize_zh("2020年到2021年") == "二零二零年到二零二一年"

    def test_year_range_with_至_keeps_zhi(self):
        assert normalize_zh("2020至2021年") == "二零二零至二零二一年"

    def test_year_range_with_tilde(self):
        assert normalize_zh("2020~2021年") == "二零二零到二零二一年"

    def test_year_range_with_em_dash(self):
        assert normalize_zh("2020—2021年") == "二零二零到二零二一年"

    def test_year_range_with_spaces(self):
        assert normalize_zh("2020 - 2021年") == "二零二零到二零二一年"

    def test_range_without_year_is_left_alone(self):
        # A page range / score range must not become a year span.
        assert normalize_zh("2020-2021") == "2020-2021"
        assert normalize_zh("第2020-2021页") == "第2020-2021页"


# ── Dates ─────────────────────────────────────────────────────────────────────

class TestDates:
    def test_full_date(self):
        assert normalize_zh("2021年3月15日") == "二零二一年三月十五日"

    def test_month_cardinal_reading(self):
        assert normalize_zh("3月") == "三月"
        assert normalize_zh("12月") == "十二月"
        assert normalize_zh("10月") == "十月"

    def test_day_cardinal_reading(self):
        assert normalize_zh("1日") == "一日"
        assert normalize_zh("15日") == "十五日"
        assert normalize_zh("31日") == "三十一日"

    def test_day_with_hao(self):
        assert normalize_zh("3号") == "三号"
        assert normalize_zh("20号") == "二十号"

    def test_month_zero_padding(self):
        assert normalize_zh("03月") == "三月"

    def test_out_of_range_month_unchanged(self):
        assert normalize_zh("0月") == "0月"
        assert normalize_zh("13月") == "13月"

    def test_out_of_range_day_unchanged(self):
        assert normalize_zh("32日") == "32日"

    def test_duration_with_ge_is_not_a_month(self):
        # "3个月" is a duration: the number is followed by 个, not by 月.
        assert normalize_zh("3个月") == "3个月"
        assert normalize_zh("等了3个月零5天") == "等了3个月零5天"


# ── Clock time ────────────────────────────────────────────────────────────────

class TestClockTime:
    def test_colon_time(self):
        assert normalize_zh("15:30") == "十五点三十分"

    def test_leading_zero_minute(self):
        assert normalize_zh("9:05") == "九点零五分"

    def test_whole_hour_drops_minutes(self):
        assert normalize_zh("15:00") == "十五点"

    def test_fullwidth_colon(self):
        assert normalize_zh("15：30") == "十五点三十分"

    def test_dian_fen_form(self):
        assert normalize_zh("15点30分") == "十五点三十分"

    def test_time_in_sentence(self):
        assert normalize_zh("会议在9:30开始。") == "会议在九点三十分开始。"

    def test_seconds_are_left_alone(self):
        # A trailing third field means a full timestamp; converting only the
        # first two fields would produce "十五点三十分:00".
        assert normalize_zh("15:30:00") == "15:30:00"

    def test_seconds_with_small_minute_fields_are_left_alone(self):
        for text in ["15:05:30", "9:00:00", "15：05：30", "09:23:59", "15:05：30"]:
            assert normalize_zh(text) == text

    def test_out_of_range_hour_unchanged(self):
        assert normalize_zh("25:30") == "25:30"

    def test_out_of_range_minute_unchanged(self):
        assert normalize_zh("15:75") == "15:75"


# ── Weekdays and ordinals ─────────────────────────────────────────────────────

class TestWeekdays:
    def test_zhou(self):
        assert normalize_zh("周3") == "周三"

    def test_xingqi(self):
        assert normalize_zh("星期3") == "星期三"

    def test_libai(self):
        assert normalize_zh("礼拜7") == "礼拜七"

    def test_all_valid_days(self):
        assert normalize_zh("周1到周5") == "周一到周五"

    def test_out_of_range_unchanged(self):
        assert normalize_zh("周8") == "周8"
        assert normalize_zh("周0") == "周0"


class TestOrdinals:
    def test_single_digit(self):
        assert normalize_zh("第3章") == "第三章"

    def test_tens(self):
        assert normalize_zh("第2次") == "第二次"
        assert normalize_zh("第15集") == "第十五集"

    def test_hundreds(self):
        assert normalize_zh("第105章") == "第一百零五章"

    def test_decimal_section_unchanged(self):
        assert normalize_zh("第3.5节") == "第3.5节"

    def test_bare_di_unchanged(self):
        assert normalize_zh("第3") == "第3"


# ── Non-matching input is passed through ──────────────────────────────────────

class TestPassthrough:
    def test_percent(self):
        assert normalize_zh("50%") == "百分之五十"

    def test_quantities_and_precision(self):
        raw = "增长12.05%，下降0.50％，共10008人，金额100000001元、2.30万元。"
        expected = "增长百分之十二点零五，下降百分之零点五零，共一万零八人，金额一亿零一元、二点三零万元。"
        assert normalize_zh(raw) == expected
        assert normalize_zh(expected) == expected

    def test_does_not_convert_parts_of_identifiers(self):
        raw = "编号0012号，版本1.2.3，型号A2026年，电话13812345678，网址https://a.cn/2026年。"
        assert normalize_zh(raw) == raw

    def test_grouped_and_signed_numbers(self):
        assert normalize_zh("共10,008人，变化-3.20%。") == "共一万零八人，变化负百分之三点二零。"

    def test_ranges_are_not_spoken_as_negative_numbers(self):
        assert normalize_zh("增长10%-20%，价格3元-5元，共1，234人。") == (
            "增长百分之十到百分之二十，价格三元到五元，共一千二百三十四人。"
        )

    def test_spoken_quantities_include_common_unit_shorthand(self):
        assert normalize_zh("订了2个，另有3千人咨询，金额2万元。") == (
            "订了两个，另有三千人咨询，金额两万元。"
        )

    def test_decimal_unchanged(self):
        assert normalize_zh("3.14") == "3.14"
        assert normalize_zh("1.0.0") == "1.0.0"

    def test_phone_number_unchanged(self):
        assert normalize_zh("13812345678") == "13812345678"

    def test_bare_number_unchanged(self):
        assert normalize_zh("型号123") == "型号123"

    def test_plain_chinese_unchanged(self):
        assert normalize_zh("今天天气真好，我们去公园玩吧。") == "今天天气真好，我们去公园玩吧。"

    def test_english_unchanged(self):
        assert normalize_zh("Hello world. It is 2020.") == "Hello world. It is 2020."

    def test_empty_and_non_string(self):
        assert normalize_zh("") == ""
        assert normalize_zh(None) is None


# ── Combined / properties ─────────────────────────────────────────────────────

class TestCombined:
    def test_realistic_sentence(self):
        text = "特别是在2020年到2021年，变化很大。"
        assert normalize_zh(text) == "特别是在二零二零年到二零二一年，变化很大。"

    def test_date_and_time_together(self):
        text = "2021年3月15日下午15:30开会。"
        assert normalize_zh(text) == "二零二一年三月十五日下午十五点三十分开会。"

    def test_idempotent(self):
        for text in [
            "2020-2021年", "2020年到2021年", "2021年3月15日",
            "15:30", "9:05", "15:00", "15点30分", "第105章",
            "礼拜7", "2020至2021年", "周3", "3月", "15日",
        ]:
            once = normalize_zh(text)
            assert normalize_zh(once) == once, f"not idempotent: {text!r} -> {once!r}"

    def test_output_has_no_anchored_digits(self):
        """No digit may survive directly in front of a unit this module owns."""
        import re
        pattern = re.compile(r"\d(?=年|月|日|号|[:：]\d|点\d|分)")
        for text in ["2020年", "3月", "15日", "3号", "15:30", "15点30分"]:
            assert not pattern.search(normalize_zh(text)), text
