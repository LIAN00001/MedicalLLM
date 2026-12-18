#!/usr/bin/env python3

import ast
import datetime as dt
import json
import math
import re
from dataclasses import dataclass
from typing import Any


MEDCALC_INTEGER_IDS = {
    4, 15, 16, 17, 18, 20, 21, 25, 27, 28, 29, 32, 33, 36, 43, 45, 48, 51
}

MEDCALC_DECIMAL_IDS = {
    2, 3, 5, 6, 7, 8, 9, 10, 11, 19, 22, 23, 24, 26, 30, 31,
    38, 39, 40, 44, 46, 49, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    65, 66, 67
}

MEDCALC_DATE_IDS = {13, 68}
MEDCALC_GESTATIONAL_IDS = {69}

MISSING_VALUES = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "not applicable",
    "-",
}

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


@dataclass
class ParseResult:
    parsed: Any
    status: str
    reason: str = ""


def extract_finish_reason(row: dict[str, Any]) -> str:
    keys = (
        "finish_reason",
        "stop_reason",
        "finish",
        "generation_finish_reason",
        "termination_reason",
    )

    for key in keys:
        value = row.get(key)
        if value is not None:
            return str(value).strip().lower()

    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        for key in keys:
            value = metadata.get(key)
            if value is not None:
                return str(value).strip().lower()

    return ""


def explicit_token_cap_guard(row: dict[str, Any]) -> str | None:
    finish = extract_finish_reason(row)

    if finish in {
        "length",
        "max_tokens",
        "token_limit",
        "max_output_tokens",
    }:
        return "TOKEN_CAP_TRUNCATION"

    if row.get("truncated") is True or row.get("token_cap") is True:
        return "EXPLICIT_TRUNCATION_FLAG"

    return None


def strip_code_fences(value: str) -> str:
    s = str(value).strip()
    s = re.sub(r"^\s*```(?:json|python)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```\s*$", "", s)
    return s.strip()


def balanced_objects(text: str) -> list[tuple[int, int, str]]:
    objects = []
    depth = 0
    start = None
    in_string = False
    quote = ""
    escaped = False

    for i, ch in enumerate(text):
        if depth == 0:
            if ch == "{":
                depth = 1
                start = i
                in_string = False
                quote = ""
                escaped = False
            continue

        if in_string:
            if escaped:
                escaped = False
                continue

            if ch == "\\":
                escaped = True
                continue

            if ch == quote:
                in_string = False

            continue

        if ch in {'"', "'"}:
            in_string = True
            quote = ch
            continue

        if ch == "{":
            depth += 1
            continue

        if ch == "}":
            depth -= 1

            if depth == 0 and start is not None:
                objects.append((start, i + 1, text[start:i + 1]))
                start = None

    return objects


def _recover_answer_mapping_objects(
    text: str,
) -> list[tuple[int, int, str]]:
    start_pattern = re.compile(
        r"""\{\s*["'](?:final_answer|FinalAnswer|Final Answer|answer|Answer|correct_answer)["']\s*:"""
    )

    recovered = []

    for match in start_pattern.finditer(text):
        start = match.start()

        depth = 0
        in_string = False
        quote = None
        escaped = False

        for i in range(start, len(text)):
            ch = text[i]

            if in_string:
                if escaped:
                    escaped = False
                    continue

                if ch == "\\":
                    escaped = True
                    continue

                if ch == quote:
                    in_string = False
                    quote = None

                continue

            if ch in {'"', "'"}:
                in_string = True
                quote = ch
                continue

            if ch == "{":
                depth += 1
                continue

            if ch == "}":
                depth -= 1

                if depth == 0:
                    raw = text[start:i + 1]

                    if (
                        parse_mapping_candidate(raw) is not None
                        and len(text) - (i + 1) <= 3300
                    ):
                        recovered.append(
                            (
                                start,
                                i + 1,
                                raw,
                            )
                        )

                    break

    return recovered


def parse_mapping_candidate(raw: str) -> dict[str, Any] | None:
    s = strip_code_fences(raw)

    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(s)
        except Exception:
            continue

        if isinstance(obj, dict):
            return obj

    return None


def _canonical_number(value: float) -> str:
    if not math.isfinite(value):
        return "N/A"

    if value == 0:
        return "0"

    if float(value).is_integer():
        return str(int(value))

    return format(float(value), ".15g")


def _valid_date(month: int, day: int, year: int) -> str | None:
    try:
        d = dt.date(year, month, day)
    except Exception:
        return None

    return d.strftime("%m/%d/%Y")


def _normalize_full_date(value: Any) -> str:
    s = str(value).strip().strip('"').strip("'")

    m = re.fullmatch(
        r"\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})\s*",
        s,
    )

    if not m:
        return "N/A"

    first = int(m.group(1))
    second = int(m.group(2))
    year = int(m.group(3))

    us = _valid_date(first, second, year)
    if us is not None:
        return us

    eu = _valid_date(second, first, year)
    if eu is not None:
        return eu

    return "N/A"


def _contains_invalid_complete_date(value: Any) -> bool:
    s = str(value)

    for m in re.finditer(
        r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})(?!\d)",
        s,
    ):
        first = int(m.group(1))
        second = int(m.group(2))
        year = int(m.group(3))

        if (
            _valid_date(first, second, year) is None
            and _valid_date(second, first, year) is None
        ):
            return True

    return False


def _normalize_gestational(value: Any) -> str:
    s = str(value).strip().strip('"').strip("'")

    patterns = [
        r"\(?\s*(\d+)\s*weeks?\s*,?\s*(\d+)\s*days?\s*\)?",
        r"\(\s*(\d+)\s*,\s*(\d+)\s*\)",
    ]

    for pattern in patterns:
        m = re.search(pattern, s, flags=re.I)
        if m:
            return f"({int(m.group(1))}, {int(m.group(2))})"

    return "N/A"


def _extract_single_numeric_token(value: Any) -> str:
    if isinstance(value, bool):
        return "N/A"

    if isinstance(value, (int, float)):
        return _canonical_number(float(value))

    s = str(value).strip().strip('"').strip("'")

    if not s or s.lower() in MISSING_VALUES:
        return "N/A"

    s = s.replace(",", "")
    s = s.replace("−", "-")
    s = s.replace("–", "-")
    s = s.replace("—", "-")
    s = re.sub(r"^([+-])\s+(?=(?:\d|\.))", r"\1", s)

    exact = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*(?:%|[A-Za-zµμ°²³/\-\s]+)?\s*",
        s,
    )

    if exact:
        suffix_start = exact.end(1)
        suffix = s[suffix_start:]

        extra_numbers = re.findall(
            r"(?<![A-Za-z])(?:\d+(?:\.\d*)?|\.\d+)",
            suffix,
        )

        if extra_numbers:
            return "N/A"

        try:
            return _canonical_number(float(exact.group(1)))
        except Exception:
            return "N/A"

    numbers = re.findall(
        r"(?<![A-Za-z0-9_.])"
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][+-]?\d+)?"
        r"(?![A-Za-z0-9_.])",
        s,
    )

    if len(numbers) != 1:
        return "N/A"

    number = numbers[0]
    before, after = s.split(number, 1)

    if re.search(r"[=+*]", before + after):
        return "N/A"

    if re.search(r"\d\s*/\s*\d", s):
        return "N/A"

    if re.search(r"\d\s*-\s*\d", s):
        return "N/A"

    try:
        return _canonical_number(float(number))
    except Exception:
        return "N/A"


def normalize_medcalc_value(value: Any, calculator_id: Any) -> str:
    try:
        calid = int(calculator_id)
    except Exception:
        return "N/A"

    if calid in MEDCALC_DATE_IDS:
        return _normalize_full_date(value)

    if calid in MEDCALC_GESTATIONAL_IDS:
        return _normalize_gestational(value)

    if calid in MEDCALC_INTEGER_IDS:
        number = _extract_single_numeric_token(value)

        if number == "N/A":
            return "N/A"

        try:
            return str(int(round(float(number))))
        except Exception:
            return "N/A"

    if calid in MEDCALC_DECIMAL_IDS:
        return _extract_single_numeric_token(value)

    return "N/A"


def _mapping_answer(obj: dict[str, Any], calculator_id: Any) -> tuple[str, str] | None:
    keys = (
        "final_answer",
        "FinalAnswer",
        "Final Answer",
        "answer",
        "Answer",
        "correct_answer",
    )

    for key in keys:
        if key not in obj:
            continue

        raw = obj[key]

        if raw in (None, ""):
            continue

        normalized = normalize_medcalc_value(raw, calculator_id)

        if normalized != "N/A":
            return normalized, key

    return None


def _explicit_numeric_candidates(
    text: str,
    calculator_id: Any,
) -> list[tuple[int, str, str]]:
    patterns = [
        (
            "correct_answer_is",
            r"(?i)\b(?:the\s+)?correct\s+answer\s+is"
            r"(?:\s+indeed)?\s*[:=]?\s*"
            r"([^\n\r.!?]+)",
        ),
        (
            "final_answer_is",
            r"(?i)\bfinal\s+(?:answer|calculation|result)\s+is"
            r"\s*[:=]?\s*([^\n\r.!?]+)",
        ),
        (
            "answer_is_strict",
            r"(?i)\b(?:the\s+)?answer\s+is"
            r"\s*[:=]?\s*([^\n\r.!?]+)",
        ),
        (
            "answer_line",
            r"(?im)^\s*(?:\*\*)?\s*answer\s*(?:\*\*)?"
            r"\s*[:：=]\s*(.+?)\s*$",
        ),
        (
            "final_answer",
            r"(?im)^\s*(?:\*\*)?\s*final\s+answer\s*(?:\*\*)?"
            r"\s*[:：=]\s*(.+?)\s*$",
        ),
    ]

    out = []

    for method, pattern in patterns:
        for match in re.finditer(pattern, text):
            normalized = normalize_medcalc_value(
                match.group(1),
                calculator_id,
            )

            if normalized != "N/A":
                out.append((match.start(), normalized, method))

    return out


def _boxed_candidates(
    text: str,
    calculator_id: Any,
) -> list[tuple[int, str, str]]:
    out = []

    for match in re.finditer(
        r"\\boxed\s*\{\s*([^{}]{1,80})\s*\}",
        text,
        flags=re.I,
    ):
        normalized = normalize_medcalc_value(
            match.group(1),
            calculator_id,
        )

        if normalized != "N/A":
            out.append((match.start(), normalized, "boxed"))

    return out


def _safe_date_fallback(text: str) -> str | None:
    candidates = []

    for match in re.finditer(
        r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})(?!\d)",
        text,
    ):
        first = int(match.group(1))
        second = int(match.group(2))
        year = int(match.group(3))

        value = _valid_date(first, second, year)

        if value is None:
            value = _valid_date(second, first, year)

        if value is not None:
            candidates.append((match.start(), value))

    month_names = "|".join(MONTHS)

    textual_patterns = [
        rf"(?i)\b({month_names})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})\b",
        rf"(?i)\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({month_names})\s*,?\s*(\d{{4}})\b",
    ]

    for pattern_index, pattern in enumerate(textual_patterns):
        for match in re.finditer(pattern, text):
            if pattern_index == 0:
                month = MONTHS[match.group(1).lower()]
                day = int(match.group(2))
                year = int(match.group(3))
            else:
                day = int(match.group(1))
                month = MONTHS[match.group(2).lower()]
                year = int(match.group(3))

            value = _valid_date(month, day, year)

            if value is not None:
                candidates.append((match.start(), value))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _safe_gestational_fallback(text: str) -> str | None:
    candidates = []

    patterns = [
        r"\(?\s*(\d+)\s*weeks?\s*,?\s*(\d+)\s*days?\s*\)?",
        r"\(\s*(\d+)\s*,\s*(\d+)\s*\)",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            candidates.append(
                (
                    match.start(),
                    f"({int(match.group(1))}, {int(match.group(2))})",
                )
            )

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _truncated_json_answer(
    text: str,
    calculator_id: Any,
) -> str | None:
    patterns = [
        r'(?is)^\s*```(?:json)?\s*\{\s*["\']answer["\']\s*:\s*["\']([^"\']{1,80})',
        r'(?is)^\s*\{\s*["\']answer["\']\s*:\s*["\']([^"\']{1,80})',
        r'(?is)^\s*```(?:json)?\s*\{\s*["\']answer["\']\s*:\s*([+-]?\d+(?:\.\d+)?)\s*,?',
        r'(?is)^\s*\{\s*["\']answer["\']\s*:\s*([+-]?\d+(?:\.\d+)?)\s*,?',
    ]

    for pattern in patterns:
        match = re.search(pattern, text)

        if not match:
            continue

        normalized = normalize_medcalc_value(
            match.group(1),
            calculator_id,
        )

        if normalized != "N/A":
            return normalized

    return None


def _short_reasoning_fallback(
    text: str,
    calculator_id: Any,
) -> str | None:
    if len(text) > 600:
        return None

    patterns = [
        r"(?i)\b(?:score|value|level|result)\s+(?:was|is|of)\s+"
        r"([+-]?\d+(?:\.\d+)?)\b",
        r"(?i)\brecorded\s+as\s+([+-]?\d+(?:\.\d+)?)\b",
        r"(?i)\bequivalent\s+to\s+(?:a\s+)?(?:score\s+of\s+)?"
        r"([+-]?\d+(?:\.\d+)?)\b",
        r"(?i)\binitial\s+(?:value|level)\b[^.\n]{0,80}?"
        r"([+-]?\d+(?:\.\d+)?)\b",
    ]

    found = []

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            normalized = normalize_medcalc_value(
                match.group(1),
                calculator_id,
            )

            if normalized != "N/A":
                found.append((match.start(), normalized))

    unique = []
    seen = set()

    for _, value in sorted(found):
        if value not in seen:
            seen.add(value)
            unique.append(value)

    if len(unique) == 1:
        return unique[0]

    return None




def _has_high_confidence_json_correction(text: str) -> bool:
    context = text.lower()

    phrases = (
        "corrected output",
        "i apologize for the mistake",
        "previous response was incorrect",
        "made a mistake",
        "i apologize for my mistake",
        "corrected answer",
        "corrected calculation",
        "corrected response",
    )

    return any(
        phrase in context
        for phrase in phrases
    )


def _use_narrow_repeated_json_fallback(
    mappings: list[dict[str, Any]],
    text: str,
) -> bool:
    if len(mappings) != 3:
        return False

    first_mapping, second_mapping, third_mapping = mappings

    if first_mapping["answer"] == second_mapping["answer"]:
        return False

    if second_mapping["answer"] != third_mapping["answer"]:
        return False

    first_gap = text[
        first_mapping["end"]:second_mapping["start"]
    ].lower()

    second_gap = text[
        second_mapping["end"]:third_mapping["start"]
    ].lower()

    substantive_discovery = (
        "i noticed that" in first_gap
        and any(
            phrase in first_gap
            for phrase in (
                "not used",
                "correct application",
                "correct value",
                "recalculate",
                "incorrect",
                "mistake",
            )
        )
    )

    first_output = "revised output" in first_gap

    second_confirmation = (
        "i apologize" in second_gap
        and any(
            phrase in second_gap
            for phrase in (
                "updated output",
                "revised output",
                "correct answer",
                "correct solution",
            )
        )
    )

    return (
        substantive_discovery
        and first_output
        and second_confirmation
    )


def parse_medcalc_record(row: dict[str, Any]) -> ParseResult:
    text = str(row.get("model_response", "") or "")
    calculator_id = row.get("calculator_id")

    if not text.strip():
        return ParseResult(None, "UNPARSED", "EMPTY")

    token_guard = explicit_token_cap_guard(row)

    if token_guard:
        return ParseResult(None, "INVALID", token_guard)

    try:
        calid = int(calculator_id)
    except Exception:
        return ParseResult(None, "INVALID", "INVALID_CALCULATOR_ID")

    objects = balanced_objects(text)

    known_spans = {
        (start, end)
        for start, end, _ in objects
    }

    for recovered in _recover_answer_mapping_objects(text):
        span = (recovered[0], recovered[1])

        if span not in known_spans:
            objects.append(recovered)
            known_spans.add(span)

    objects.sort(key=lambda item: (item[0], item[1]))

    mappings = []

    invalid_explicit_complete_date = False

    for start, end, raw_obj in objects:
        obj = parse_mapping_candidate(raw_obj)

        if not obj:
            continue

        for key in (
            "final_answer",
            "FinalAnswer",
            "Final Answer",
            "answer",
            "Answer",
            "correct_answer",
        ):
            if key in obj and _contains_invalid_complete_date(obj[key]):
                invalid_explicit_complete_date = True

        answer = _mapping_answer(obj, calculator_id)

        if answer is not None:
            mappings.append(
                {
                    "start": start,
                    "end": end,
                    "answer": answer[0],
                    "key": answer[1],
                }
            )

    explicit = _explicit_numeric_candidates(
        text,
        calculator_id,
    )

    boxed = _boxed_candidates(
        text,
        calculator_id,
    )

    strong_explicit = [
        item
        for item in explicit
        if item[2] in {
            "correct_answer_is",
            "final_answer_is",
        }
    ]

    if strong_explicit:
        strong_explicit.sort(key=lambda x: x[0])
        pos, answer, method = strong_explicit[-1]

        last_mapping_end = max(
            (item["end"] for item in mappings),
            default=-1,
        )

        if pos > last_mapping_end and mappings:
            correction_context = text[
                last_mapping_end:pos
            ]

            if _has_high_confidence_json_correction(
                correction_context
            ):
                return ParseResult(
                    answer,
                    "PARSED",
                    f"correction_override:{method}",
                )

        if not mappings:
            return ParseResult(
                answer,
                "PARSED",
                method,
            )

    if mappings:
        selected = mappings[0]
        used_json_correction = False

        for later in mappings[1:]:
            between = text[
                selected["end"]:later["start"]
            ]

            if _has_high_confidence_json_correction(
                between
            ):
                selected = later
                used_json_correction = True

        if (
            not used_json_correction
            and _use_narrow_repeated_json_fallback(
                mappings,
                text,
            )
        ):
            selected = mappings[-1]
            used_json_correction = True

        later_explicit = [
            item
            for item in explicit
            if item[0] > selected["end"]
        ]

        if later_explicit:
            later_explicit.sort(key=lambda x: x[0])
            pos, answer, method = later_explicit[-1]

            correction_context = text[
                selected["end"]:pos
            ]

            if _has_high_confidence_json_correction(
                correction_context
            ):
                return ParseResult(
                    answer,
                    "PARSED",
                    f"correction_override:{method}",
                )

        return ParseResult(
            selected["answer"],
            "PARSED",
            "correction_override:json_answer"
            if used_json_correction
            else "json_answer",
        )

    if boxed:
        boxed.sort(key=lambda x: x[0])
        return ParseResult(
            boxed[-1][1],
            "PARSED",
            "boxed",
        )

    if explicit:
        explicit.sort(key=lambda x: x[0])
        _, answer, method = explicit[-1]

        return ParseResult(
            answer,
            "PARSED",
            method,
        )

    if calid in MEDCALC_DATE_IDS:
        if invalid_explicit_complete_date:
            return ParseResult(
                None,
                "UNPARSED",
                "INVALID_EXPLICIT_DATE",
            )

        date_value = _safe_date_fallback(text)

        if date_value is not None:
            return ParseResult(
                date_value,
                "PARSED",
                "safe_last_line",
            )

    if calid in MEDCALC_GESTATIONAL_IDS:
        gestational = _safe_gestational_fallback(text)

        if gestational is not None:
            return ParseResult(
                gestational,
                "PARSED",
                "safe_last_line",
            )

    return ParseResult(
        None,
        "UNPARSED",
        "unextractable",
    )


def parse_medcalc(
    response: str,
    calculator_id: Any,
    metadata: dict[str, Any] | None = None,
) -> ParseResult:
    row = {
        "model_response": response,
        "calculator_id": calculator_id,
    }

    if isinstance(metadata, dict):
        row["metadata"] = metadata

        for key in (
            "finish_reason",
            "stop_reason",
            "finish",
            "generation_finish_reason",
            "termination_reason",
            "truncated",
            "token_cap",
        ):
            if key in metadata:
                row[key] = metadata[key]

    return parse_medcalc_record(row)
