"""Strict numeric answer checker for GSM8K."""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

# Matches explicit final-answer markers.
FINAL_RE = re.compile(
    r"(?:final\s+answer(?:\s+is)?|####)\s*[:：]?\s*(.+)",
    re.IGNORECASE,
)


def parse_number(text: str):
    """Convert a numeric string into an exact Fraction."""
    text = text.strip().replace(",", "")

    # Optional currency prefix and terminal punctuation.
    text = text.removeprefix("$").strip()
    text = text.rstrip(".! ")

    try:
        if "/" in text:
            numerator, denominator = text.split("/")
            return (
                Fraction(Decimal(numerator.strip()))
                / Fraction(Decimal(denominator.strip()))
            )

        return Fraction(Decimal(text))

    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def extract_answer(response: str):
    """Extract the explicit final answer, or a numeric-only reply."""
    matches = FINAL_RE.findall(response)

    if matches:
        candidate = matches[-1].strip()
    else:
        # A plain numeric reply is also accepted.
        candidate = response.strip()

    return parse_number(candidate)


def check_answer(response: str, gold_answer: str) -> str:
    """
    Return: correct, incorrect, or unparseable.
    """
    gold = parse_number(gold_answer)

    if gold is None:
        raise ValueError(f"Invalid gold answer: {gold_answer}")

    prediction = extract_answer(response)

    if prediction is None:
        return "unparseable"

    return "correct" if prediction == gold else "incorrect"
