"""CPU-only reproducibility and leakage audit for frozen RSI MATH datasets.

Run after preparing eval split:
    python scripts/audit_rsi_data.py

No model, GPU, or external connections are needed.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOTS = [
    ("pilot_234", Path("results/math_pilot"), "questions.jsonl", "answer_key.jsonl", "train"),
    ("pilot_5", Path("results/math_pilot_l5"), "questions.jsonl", "answer_key.jsonl", "train"),
    ("rsi_train", Path("data/math_rsi_train"), "train_questions.jsonl", "train_answer_key.jsonl", "train"),
    ("rsi_test", Path("data/math_rsi_test"), "questions.jsonl", "answer_key.jsonl", "test"),
]


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def canonical(question):
    """Normalize whitespace only; avoids false overlap from line wrapping."""
    return re.sub(r"\s+", " ", question.strip())


def fail(msg):
    raise ValueError(msg)


def audit():
    collections = {}
    for label, directory, question_file, answer_file, expected_split in ROOTS:
        qp, ap = directory / question_file, directory / answer_file
        if not qp.exists() or not ap.exists():
            print(f"[MISSING] {label}: {qp} / {ap}", flush=True)
            continue
        q, a = rows(qp), rows(ap)
        q_ids = [r["id"] for r in q]
        a_ids = [r["id"] for r in a]
        if len(q_ids) != len(set(q_ids)):
            fail(f"duplicate question IDs: {label}")
        if len(a_ids) != len(set(a_ids)):
            fail(f"duplicate answer IDs: {label}")
        if set(q_ids) != set(a_ids):
            fail(f"question/key ID mismatch: {label}")
        text_ids = [canonical(r["question"]) for r in q]
        if len(set(text_ids)) != len(text_ids):
            fail(f"duplicate question text: {label}")
        for item in q:
            if not item["question"].strip():
                fail(f"empty question: {label}/{item['id']}")
        for answer in a:
            if not str(answer["gold"]).strip():
                fail(f"empty gold: {label}/{answer['id']}")
        manifest = directory / "manifest.json"
        if manifest.exists():
            metadata = json.loads(manifest.read_text())
            declared_split = metadata.get("split")
            if declared_split is not None and declared_split != expected_split:
                fail(f"wrong split: {label} is {declared_split}, expected {expected_split}")
        collections[label] = {
            "texts": set(text_ids),
            "ids": set(q_ids),
            "n": len(q),
            "levels": dict(Counter(r["level"] for r in q)),
        }
        print(f"[OK] {label}: {len(q)} samples; levels={collections[label]['levels']}", flush=True)

    labels = list(collections)
    for i, name_a in enumerate(labels):
        for name_b in labels[i + 1:]:
            shared = collections[name_a]["texts"] & collections[name_b]["texts"]
            if shared:
                fail(f"LEAKAGE! {name_a} vs {name_b}: {len(shared)} matching questions; examples: {list(shared)[:2]}")
            print(f"[DISJOINT] {name_a} vs {name_b}", flush=True)

    if "rsi_test" not in collections:
        print("[ACTION NEEDED] Run: python scripts/eval_sequential.py prepare", flush=True)
        return 2
    if "rsi_train" not in collections:
        print("[ACTION NEEDED] Training bank missing.", flush=True)
        return 2
    print("[PASS] Training, pilot and frozen test question sets are disjoint.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(audit())
    except (ValueError, KeyError) as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        sys.exit(1)
