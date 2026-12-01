"""Frozen-evaluation scoring. All offsets index the unmodified response string."""
import re
from dataclasses import dataclass, replace

from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException
from sympy import Equality, Symbol

LABEL = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:✅[ \t]*)?(?:\*\*|__)?final[ \t]+answer"
    r"(?:\*\*|__)?[ \t]*(?:[:：](?:\*\*|__)?|(?=[ \t]*$))[ \t]*"
)
# Without a heading, require an affirmative conclusion immediately before the
# answer. A display after "intermediate value:" is insufficient.
CONCLUSION = re.compile(
    r"(?im)(?:(?:^|(?<=[.!?\n]))[ \t]*(?:thus,[ \t]*)?the "
    r"(?:final answer|solution) is(?: correctly computed as)?|^[ \t]*since [^\n]+, we conclude):[ \t]*"
)
BOX = re.compile(r"\\boxed\b")
BRACES = re.compile(r"\\.|[{}]", re.DOTALL)
WRAPPERS = {"$$": "$$", "$": "$", r"\[": r"\]", r"\(": r"\)"}
UNIT = (r"(?:(?:square|cubic) )?(?:units?|meters?|centimeters?|kilometers?|"
        r"feet|foot|inch(?:es)?|yards?|miles?|seconds?|minutes?|hours?|degrees?|dollars?)")
REQUESTED_UNIT = re.compile(r"\b(?:how many|express your answer in)\s+(" + UNIT + r")\b", re.I)
END = re.compile(r"\s*(?P<unit>" + UNIT + r")?[ \t]*[.!]?\s*\Z", re.I)
INNER_UNIT = re.compile(r"\\(?:text|mathrm)\{\s*(" + UNIT + r")\s*\}\s*$", re.I)
TEXT_ANSWER = re.compile(r"\\(?:text|mathrm)\{[\w -]+\}")
LATEX = LatexExtractionConfig()
LATEX = replace(LATEX, normalization_config=replace(
    LATEX.normalization_config, units=False, malformed_operators=False))
EQUALITY = re.compile(r"[\s\dA-Za-z()+*/^.=-]+")
SINGLE_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[+-]?\d+)?")
INTRO = re.compile(r"The (?:only )?(?:real )?value of [^\n:]+ is:\s*", re.I)


@dataclass(frozen=True)
class Evidence:
    status: str = "unparseable"
    method: str = "none"
    reason: str = ""
    section_start: int | None = None
    start: int | None = None
    end: int | None = None
    answer: str | None = None
    trailing_unit: str | None = None


def brace_end(text, opening):
    """Return offset after matching brace, skipping escaped literal braces."""
    depth = 0
    for token in BRACES.finditer(text, opening):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return token.end()
    return None


def boxed_span(text, marker):
    opening = marker.end()
    while opening < len(text) and text[opening].isspace():
        opening += 1
    if text[opening:opening + 1] != "{":
        return None
    end = brace_end(text, opening)
    return (opening + 1, end - 1) if end is not None else None


def equation_prefix(prefix):
    return (prefix.endswith("=") and EQUALITY.fullmatch(prefix)
            and not re.search(r"[A-Za-z]{2,}", prefix)
            and all(parse_answer(part.strip()) for part in prefix[:-1].split("=")))


def separate_unit(answer):
    unit = INNER_UNIT.search(answer)
    if unit and answer[:unit.start()].strip():
        return answer[:unit.start()].strip(), unit[1].lower()
    return answer, None


def normalized_unit(unit):
    words = unit.lower().split()
    noun = words[-1]
    words[-1] = {"feet": "foot", "inches": "inch"}.get(noun, noun.removesuffix("s"))
    return " ".join(words)


def expected_unit(gold, question):
    _, explicit = separate_unit(gold)
    if explicit:
        return explicit
    requested = REQUESTED_UNIT.findall(question)
    return requested[0] if len(requested) == 1 else None


def parse_answer(answer):
    if not answer or "$" in answer or BOX.search(answer) or re.search(r"\\[\[\]()]", answer):
        return []
    answer, _ = separate_unit(answer)
    if (re.search(r"\\(?:text|mathrm)\b", answer) and not TEXT_ANSWER.fullmatch(answer)
            or re.search(r"\b(?:or|maybe|possibly)\b", answer, re.I)):
        return []
    # Guard the surrounding math delimiters from malformed input.
    if brace_end("{" + answer + "}", 0) != len(answer) + 2:
        return []
    return parse("$" + answer + "$", extraction_config=[LATEX],
                 extraction_mode="first_match", fallback_mode="no_fallback")


def extract(response):
    labels = list(LABEL.finditer(response))
    if len(labels) > 1:
        return Evidence(reason="multiple_final_sections")
    if labels:
        start, method = labels[0].end(), "final_label"
    else:
        cues = list(CONCLUSION.finditer(response))
        if len(cues) > 1:
            return Evidence(reason="multiple_conclusions")
        start, method = (cues[0].end(), "conclusion") if cues else (0, "standalone")
    ev = Evidence(method=method, section_start=start)
    pos = start + len(response[start:]) - len(response[start:].lstrip())
    if labels and (intro := INTRO.match(response, pos)) and not BOX.search(intro[0]):
        pos = intro.end()
    wrapper = next((w for w in WRAPPERS if response.startswith(w, pos)), "")
    pos += len(wrapper)
    section = response[pos:]
    marker = BOX.search(section)
    if marker:
        prefix = section[:marker.start()].strip()
        if prefix and not (method != "standalone" and equation_prefix(prefix)):
            return replace(ev, reason="no_isolated_final_box")
        span = boxed_span(section, marker)
        if not span:
            return replace(ev, reason="malformed_box")
        left, right = span
        tail = section[right + 1:].lstrip()
        while (nested := BOX.search(section, left, right)):
            prefix = section[left:nested.start()].strip()
            inner = boxed_span(section, nested)
            if (not inner or inner[1] >= right or section[inner[1] + 1:right].strip()
                    or (prefix and not equation_prefix(prefix))):
                return replace(ev, reason="ambiguous_nested_box")
            left, right = inner
        left, right = pos + left, pos + right
    elif method != "standalone" and wrapper:
        close = section.find(WRAPPERS[wrapper])
        if close < 0:
            return replace(ev, reason="unclosed_math")
        left, right, tail = pos, pos + close, section[close:]
    elif labels and (number := SINGLE_NUMBER.match(section)):
        left, right, tail = pos, pos + number.end(), section[number.end():]
    else:
        return replace(ev, reason="no_isolated_final_answer")

    ev = replace(ev, start=left, end=right, answer=response[left:right])
    if wrapper:
        close = WRAPPERS[wrapper]
        if not tail.startswith(close):
            return replace(ev, reason="unclosed_math_or_extra_expression")
        tail = tail[len(close):]
    suffix = END.fullmatch(tail)
    if not suffix:
        return replace(ev, reason="extra_final_content")
    return replace(ev, trailing_unit=suffix["unit"])


def score_response(response, gold, truncated=False, *, gold_unit=None):
    if truncated:
        return Evidence(reason="truncated")
    ev = extract(response)
    if ev.reason:
        return ev
    _, inner_unit = separate_unit(ev.answer.strip())
    units = {normalized_unit(u.lower()) for u in (inner_unit, ev.trailing_unit, gold_unit) if u}
    if len(units) > 1:
        return replace(ev, reason="conflicting_units")
    prediction = parse_answer(ev.answer.strip())
    if not prediction:
        return replace(ev, reason="latex_parse_failed")
    # math_verify can compare a scalar to the RHS of *any* equation.
    # Only an explicit variable assignment can safely use that shortcut.
    if (isinstance(prediction[0], Equality) and not isinstance(gold[0], Equality)
            and not isinstance(prediction[0].lhs, Symbol)):
        return replace(ev, reason="equation_for_scalar")
    try:
        matches = verify(gold, prediction, raise_on_error=True)
    except (TimeoutException, Exception) as exc:
        return replace(ev, reason=f"verification_failed:{type(exc).__name__}")
    return replace(ev, status="correct" if matches else "incorrect", reason="verified")
