"""Freeze or validate the subject-shifted Level 5 MATH evaluation (CPU)."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from eval_sequential import TEST_FILE
from final_eval_scorer import BOX, boxed_span, parse_answer
from math_pilot import DATASET, REVISION, read_rows, write_rows

SUBJECTS = ("Intermediate Algebra", "Precalculus", "Counting & Probability")
PER_SUBJECT = 20
SEED = 2031
DEST = Path("data/math_rsi_hard_test")
HISTORY = ("data/math_rsi_test/questions.jsonl", "data/math_rsi_train/train_questions.jsonl",
           "results/math_pilot/questions.jsonl", "results/math_pilot_l5/questions.jsonl")
VISUAL = re.compile(
    r"\[/?asy\]|\\(?:includegraphics|begin\{(?:asy|tikzpicture|picture)\})|"
    r"<img\b|!\[|(?:diagram|figure|image|picture|drawing|graph|table) (?:below|above|shown)|"
    r"(?:shown|pictured|depicted|illustrated) (?:below|above|in the)|"
    r"(?:following|accompanying|attached) (?:diagram|figure|drawing|image|graph)", re.I)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_hash(text):
    normalized = "".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def history(root):
    excluded, files = set(), {}
    for name in HISTORY:
        path = root / name
        rows = read_rows(path)
        if not rows:
            raise ValueError(f"Empty exclusion bank: {path}")
        excluded.update(content_hash(r["question"]) for r in rows)
        files[name] = {"sha256": sha(path), "rows": len(rows)}
    return excluded, files


@contextmanager
def new_directory(path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".hard-eval-") as tmp:
        stage = Path(tmp)
        yield stage
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)


def select(rows, excluded):
    pools = {s: [] for s in SUBJECTS}
    rejected, seen = [], set()
    for idx, row in enumerate(rows):
        if row["level"] != "Level 5" or row["type"] not in pools:
            continue
        question = row["problem"].strip()
        digest = content_hash(question)
        reason = None
        if not question or VISUAL.search(question):
            reason = "empty_or_visual"
        elif digest in excluded:
            reason = "historical_content_overlap"
        elif digest in seen:
            reason = "duplicate_content"
        else:
            solution = row["solution"]
            boxes = list(BOX.finditer(solution))
            span = boxed_span(solution, boxes[0]) if len(boxes) == 1 else None
            gold = solution[slice(*span)].strip() if span else ""
            if not gold or not parse_answer(gold):
                reason = "ambiguous_or_unparseable_reference"
        if reason:
            rejected.append(dict(source_row=idx, subject=row["type"], content_sha256=digest, reason=reason))
            continue
        seen.add(digest)
        key = "math-hard-test-" + digest[:16]
        pools[row["type"]].append((dict(id=key, question=question, level=5, subject=row["type"]),
                                   dict(id=key, gold=gold), dict(id=key, source_row=idx, content_sha256=digest)))
    counts = {s: len(pool) for s, pool in pools.items()}
    if min(counts.values()) < PER_SUBJECT:
        raise ValueError(f"Insufficient eligible questions for 20 per subject: {counts}")
    rng = random.Random(SEED)
    selected = []
    for pool in pools.values():
        selected.extend(rng.sample(pool, PER_SUBJECT))
    rng.shuffle(selected)
    return selected, counts, rejected


def validate(directory, root):
    manifest = json.loads((directory / "manifest.json").read_text())
    qpath, kpath = directory / "questions.jsonl", directory / "answer_key.jsonl"
    questions, keys = read_rows(qpath), read_rows(kpath)
    if (manifest["dataset"], manifest["revision"], manifest["split"], manifest["file"], manifest["seed"]) != (
            DATASET, REVISION, "test", TEST_FILE, SEED):
        raise ValueError("Incorrect source, split, or seed")
    if manifest["file_sha256"] != {p.name: sha(p) for p in (qpath, kpath)}:
        raise ValueError("Frozen file checksum mismatch")
    ids = [q["id"] for q in questions]
    selected = manifest["selected"]
    if (len(set(ids)) != len(ids) or ids != [k["id"] for k in keys]
            or ids != [x["id"] for x in selected]):
        raise ValueError("Duplicate IDs or mismatched questions, keys or manifest order")
    counts = Counter(q["subject"] for q in questions)
    if counts != {s: PER_SUBJECT for s in SUBJECTS} or counts != manifest["category_counts"]:
        raise ValueError(f"Unexpected category counts: {counts}")
    excluded, files = history(root)
    if files != manifest["exclusion_banks"]:
        raise ValueError("Historical exclusion bank checksum mismatch")
    if len({x["source_row"] for x in selected}) != len(ids):
        raise ValueError("Duplicate source row")
    for q, key, meta in zip(questions, keys, selected, strict=True):
        digest = content_hash(q["question"])
        if (digest in excluded or digest != meta["content_sha256"] or q["id"] != "math-hard-test-" + digest[:16]
                or q["level"] != 5 or VISUAL.search(q["question"]) or not parse_answer(key["gold"])):
            raise ValueError(f"Invalid frozen question or reference: {q['id']}")
    return questions, {row["id"]: row["gold"] for row in keys}


def prepare(directory, root):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    with new_directory(directory) as stage:
        path = Path(hf_hub_download(DATASET, TEST_FILE, repo_type="dataset", revision=REVISION))
        excluded, files = history(root)
        rows = pq.read_table(path).to_pylist()
        selected, eligible, rejected = select(rows, excluded)
        qs, keys, entries = map(list, zip(*selected))
        write_rows(stage / "questions.jsonl", qs)
        write_rows(stage / "answer_key.jsonl", keys)
        manifest = dict(dataset=DATASET, revision=REVISION, file=TEST_FILE, split="test",
                        parquet_sha256=sha(path), source_rows=len(rows), seed=SEED,
                        normalization="NFKC; remove Unicode whitespace; SHA-256 of UTF-8",
                        category_counts=dict(Counter(q["subject"] for q in qs)),
                        eligible_counts=eligible, exclusion_banks=files, excluded=rejected,
                        exclusion_counts=dict(Counter(r["reason"] for r in rejected)),
                        outside_level_or_subject=len(rows)-sum(eligible.values())-len(rejected),
                        selected=entries, math_verify_version=version("math-verify"),
                        file_sha256={f.name: sha(f) for f in stage.glob("*.jsonl")})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        validate(stage, root)
    print(f"Frozen {len(qs)} questions in {directory}; eligible pools {eligible}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Original experiment directory")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        qs, _ = validate(args.root / DEST, args.root)
        print("Validated", dict(Counter(q["subject"] for q in qs)))
    else:
        prepare(args.root / DEST, args.root)
