#!/usr/bin/env python3

import json
import ast
import re


def _strip_outer_markdown(text):
    s = str(text or "").strip()

    changed = True
    while changed:
        changed = False

        for left, right in [
            ("**", "**"),
            ("__", "__"),
            ("`", "`"),
        ]:
            if (
                len(s) >= len(left) + len(right)
                and s.startswith(left)
                and s.endswith(right)
            ):
                inner = s[len(left):len(s) - len(right)].strip()

                if inner != s:
                    s = inner
                    changed = True

    return s.strip()


def _strip_reasoning_blocks(text):
    s = str(text or "")

    patterns = [
        r"(?is)<think>.*?</think>",
        r"(?is)<\|begin_of_thought\|>.*?<\|end_of_thought\|>",
        r"(?is)\[THINKING\].*?\[/THINKING\]",
    ]

    for pattern in patterns:
        s = re.sub(pattern, " ", s)

    s = re.sub(r"\n{3,}", "\n\n", s)

    return s.strip()


def _valid_letter(letter, options_num):
    if not letter:
        return ""

    letter = str(letter).strip().upper()

    if not re.fullmatch(r"[A-J]", letter):
        return ""

    try:
        n = int(options_num)
    except Exception:
        n = 10

    if n <= 0:
        return letter

    index = ord(letter) - ord("A")

    if 0 <= index < n:
        return letter

    return ""


def _normalize_option_text(text):
    s = str(text or "").strip()
    s = _strip_outer_markdown(s)
    s = s.strip().strip('"').strip("'")
    s = re.sub(r"\s+", " ", s)

    return s.casefold()


def _match_exact_option(text, options):
    if not options:
        return ""

    target = _normalize_option_text(text)

    if not target:
        return ""

    matches = []

    for index, option in enumerate(options):
        if _normalize_option_text(option) == target:
            matches.append(chr(ord("A") + index))

    if len(matches) == 1:
        return matches[0]

    return ""


def _parse_json_letter(text, options_num):
    s = str(text or "").strip()

    try:
        obj = json.loads(s)
    except Exception:
        try:
            obj = ast.literal_eval(s)
        except Exception:
            return ""

    if not isinstance(obj, dict):
        return ""

    for key in [
        "letter",
        "Letter",
        "answer",
        "Answer",
        "final_answer",
        "final answer",
        "FinalAnswer",
        "Final Answer",
    ]:
        if key not in obj:
            continue

        value = str(obj[key]).strip()

        match = re.fullmatch(
            r"\s*[\(\[\{]?\s*([A-J])\s*[\)\]\}]?[\.\:]?\s*",
            value,
            flags=re.IGNORECASE,
        )

        if match:
            return _valid_letter(match.group(1), options_num)

    return ""


def _last_valid_match(pattern, text, options_num, flags=0):
    matches = re.findall(pattern, text, flags)

    for candidate in reversed(matches):
        if isinstance(candidate, tuple):
            candidate = next(
                (x for x in candidate if x),
                "",
            )

        letter = _valid_letter(candidate, options_num)

        if letter:
            return letter

    return ""


def parse_medxpertqa_v3(response, options_num, options=None):
    if response is None:
        return "", "unextractable"

    raw = str(response)

    if not raw.strip():
        return "", "unextractable"

    if raw.startswith("API_ERROR:"):
        return "", "unextractable"

    options = options or []

    cleaned = _strip_reasoning_blocks(raw)
    whole = _strip_outer_markdown(cleaned)

    match = re.fullmatch(
        r"\s*[\(\[\{]?\s*([A-J])\s*[\)\]\}]?[\.\:]?\s*",
        whole,
        flags=re.IGNORECASE,
    )

    if match:
        letter = _valid_letter(match.group(1), options_num)

        if letter:
            return letter, "whole_response_letter"

    letter = _match_exact_option(whole, options)

    if letter:
        return letter, "whole_response_exact_option"

    letter = _parse_json_letter(whole, options_num)

    if letter:
        return letter, "json_letter"

    final_pattern = (
        r"\bfinal\s+answer"
        r"\s*[:=\-]?"
        r"\s*([A-J])"
    )

    letter = _last_valid_match(
        final_pattern,
        cleaned,
        options_num,
        re.IGNORECASE,
    )

    if letter:
        return letter, "final_answer_letter"

    boxed_pattern = (
        r"(?:\\boxed|\bboxed)"
        r"\s*[\{\(]"
        r"\s*([A-J])"
    )

    letter = _last_valid_match(
        boxed_pattern,
        cleaned,
        options_num,
        re.IGNORECASE,
    )

    if letter:
        return letter, "boxed_letter"

    answer_line_pattern = (
        r"^\s*"
        r"(?:\*\*)?"
        r"\s*answer"
        r"\s*(?:\*\*)?"
        r"\s*[:=\-]"
        r"\s*[\(\[]?"
        r"\s*([A-J])"
    )

    letter = _last_valid_match(
        answer_line_pattern,
        cleaned,
        options_num,
        re.IGNORECASE | re.MULTILINE,
    )

    if letter:
        return letter, "answer_line_letter"

    answer_is_pattern = (
        r"\b(?:answer|choice)\s+is\s+"
        r"(?:option\s*)?"
        r"\(?\s*([A-J])"
    )

    letter = _last_valid_match(
        answer_is_pattern,
        cleaned,
        options_num,
        re.IGNORECASE,
    )

    if letter:
        return letter, "answer_is_letter"

    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]

    if lines:
        last_line = _strip_outer_markdown(lines[-1])

        match = re.fullmatch(
            r"\s*[\(\[\{]?\s*([A-J])\s*[\)\]\}]?\.?\s*",
            last_line,
            flags=re.IGNORECASE,
        )

        if match:
            letter = _valid_letter(
                match.group(1),
                options_num,
            )

            if letter:
                return letter, "last_line_letter"

        letter = _match_exact_option(
            last_line,
            options,
        )

        if letter:
            return letter, "last_line_exact_option"

    return "", "unextractable"
