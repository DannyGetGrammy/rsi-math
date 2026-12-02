"""Score the three completed Plan A evaluations offline against the frozen hard test."""
import argparse
import csv
import json
import platform
import re
from collections import Counter
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

from sympy import FiniteSet, Interval, MatrixBase, Tuple
from math_verify import verify
from math_verify.errors import TimeoutException

from final_eval_scorer import expected_unit, parse_answer, score_response
from math_pilot import MODEL, read_rows, write_rows
from prepare_hard_math_eval import DEST, SUBJECTS, new_directory, sha, validate

ARMS = ("initial", "revised", "self_revised")
STATUSES = ("correct", "incorrect", "unparseable")
CHECKPOINTS = {"base": None, "standard": "results/magrpo_standard_full_v1/cycle_20",
               "partner": "results/magrpo_partner_full_v1/cycle_20"}
VERDICT = re.compile(r"^\s*(?:\*\*)?verdict(?:\*\*)?:\s*(?:\*\*)?(correct|incorrect|uncertain)\b", re.I)
TRANSITIONS = (("incorrect", "correct"), ("correct", "incorrect"),
               ("correct", "unparseable"), ("unparseable", "correct"))
# A trusted commitment to the source, sample, order, keys and exclusion banks.
MANIFEST_SHA = "11d116442474c3794cb323704aa9352b9c62c6358e09d9d0ff9b8e7f7bf2c50a"


def coordinate_entries(value):
    if isinstance(value, Interval) and value.left_open and value.right_open:
        return (value.start, value.end)
    return tuple(value) if isinstance(value, Tuple) else ()


def representation_issue(question, gold, parsed, evidence):
    """Only send doubtful v2 decisions to review. Never promote a response."""
    target = parse_answer(evidence.answer.strip())
    if not target:
        return "representation_parse_failed"
    ref, candidate = parsed[0], target[0]
    if isinstance(ref, MatrixBase):
        if not isinstance(candidate, MatrixBase) or ref.shape != candidate.shape:
            return "vector_or_matrix_notation"
    elif isinstance(ref, Tuple) or (isinstance(ref, Interval) and "ordered pair" in question.lower()):
        left, right = coordinate_entries(ref), coordinate_entries(candidate)
        if not right or not evidence.answer.strip().removeprefix(r"\left").startswith("("):
            return "ordered_coordinates_notation"
        try:
            ordered_match = len(left) == len(right) and all(
                verify(a, b, raise_on_error=True) for a, b in zip(left, right))
        except (Exception, TimeoutException):
            return "coordinate_verification_failed"
        if ordered_match != (evidence.status == "correct"):
            return "ordered_coordinates_disagree"
    elif isinstance(ref, (Interval, FiniteSet)) and not isinstance(candidate, type(ref)):
        return "set_or_interval_notation"
    # The LaTeX parser lowercases variables. Preserve case in symbolic references.
    if evidence.status == "correct" and getattr(ref, "free_symbols", None):
        for upper in re.findall(r"(?<![a-zA-Z\\])[A-Z](?![a-zA-Z])", gold):
            if upper not in evidence.answer:
                return "symbol_case_ambiguous"
    return None


def evaluate_response(response, question, gold, parsed):
    ev = score_response(response["text"], parsed, response["truncated"],
                        gold_unit=expected_unit(gold, question))
    if ev.status != "unparseable":
        issue = representation_issue(question, gold, parsed, ev)
        if issue:
            ev = replace(ev, status="unparseable", reason=issue)
    return ev


def raw_records(root, condition, ids):
    stem = root / "results" / f"eval_hard_{condition}"
    path, meta = stem.with_suffix(".jsonl"), stem.with_suffix(".config.json")
    config = json.loads(meta.read_text())
    expected = dict(checkpoint=CHECKPOINTS[condition], model=MODEL, eval_dir=str(DEST),
                    initial_tokens=1536, judge_tokens=512, revision_tokens=1536)
    if config != expected:
        raise ValueError(f"{condition}: unexpected inference configuration {config}")
    rows = read_rows(path)
    index = {row["id"]: row for row in rows}
    if len(rows) != 60 or len(index) != len(rows) or index.keys() != ids:
        raise ValueError(f"{condition}: expected exactly 60 unique frozen IDs")
    for row in rows:
        if row["level"] != 5:
            raise ValueError(f"{condition}/{row['id']}: invalid level")
        for arm in (*ARMS, "judge"):
            r = row[arm]
            if (not isinstance(r["text"], str) or type(r["truncated"]) is not bool
                    or type(r["tokens"]) is not int or r["tokens"] < 0):
                raise ValueError(f"{condition}/{row['id']}/{arm}: invalid generation")
    return index, {f.name: sha(f) for f in (path, meta)}


def rate(count, denominator):
    return dict(count=count, denominator=denominator,
                percent=100 * count / denominator if denominator else None)


def metrics(rows):
    n = len(rows)
    result = {}
    for arm in ARMS:
        statuses = Counter(r[arm]["status"] for r in rows)
        result[arm] = {s: rate(statuses[s], n) for s in STATUSES}
        result[arm]["accuracy"] = rate(statuses["correct"], n)
        reasons = Counter(r[arm]["evidence"]["reason"] for r in rows if r[arm]["status"] == "unparseable")
        result[arm]["review_reasons"] = {k: rate(v, n) for k, v in sorted(reasons.items())}
        if arm != "initial":
            for src, dst in TRANSITIONS:
                subset = [r for r in rows if r["initial"]["status"] == src]
                result[arm][f"{src}_to_{dst}"] = rate(sum(r[arm]["status"] == dst for r in subset), len(subset))
    pairs = Counter((r["initial"]["status"], r["judge_verdict"]) for r in rows)
    correct = sum(r["initial"]["status"] == "correct" for r in rows)
    incorrect = sum(r["initial"]["status"] == "incorrect" for r in rows)
    hits = pairs["correct", "correct"] + pairs["incorrect", "incorrect"]
    evaluable = hits + pairs["correct", "incorrect"] + pairs["incorrect", "correct"]
    result["judge"] = {
        "verdict_accuracy": rate(hits, evaluable), "coverage": rate(evaluable, n),
        "false_alarm_rate": rate(pairs["correct", "incorrect"], correct),
        "error_detection_recall": rate(pairs["incorrect", "incorrect"], incorrect),
        "missed_errors": rate(pairs["incorrect", "correct"], incorrect),
        "uncertain": rate(sum(r["judge_verdict"] == "uncertain" for r in rows), n),
        "unparseable": rate(sum(r["judge_verdict"] == "unparseable" for r in rows), n),
    }
    return result


def compare(scored, questions):
    for group in ("overall", *SUBJECTS):
        ids = [q["id"] for q in questions if group == "overall" or q["subject"] == group]
        for a, b in combinations(scored, 2):
            for arm in ARMS:
                pairs = Counter((scored[a][i][arm]["status"], scored[b][i][arm]["status"]) for i in ids)
                for left, right in product(STATUSES, repeat=2):
                    yield dict(group=group, condition_a=a, condition_b=b, arm=arm,
                               status_a=left, status_b=right, **rate(pairs[left, right], len(ids)))


def run(root):
    directory = root / DEST
    manifest_sha = sha(directory / "manifest.json")
    if manifest_sha != MANIFEST_SHA:
        raise ValueError("Unexpected hard-test manifest fingerprint")
    questions, keys = validate(directory, root)
    references = {k: parse_answer(v) for k, v in keys.items()}
    output = root / "results/eval_hard_scored"
    review, scored, hashes = [], {}, {}
    with new_directory(output) as stage:
        for condition in CHECKPOINTS:
            raw, inputs = raw_records(root, condition, keys.keys())
            hashes.update(inputs)
            rows = {}
            for q in questions:
                key = q["id"]
                row = {**raw[key], "subject": q["subject"], "gold": keys[key]}
                for arm in ARMS:
                    ev = evaluate_response(row[arm], q["question"], keys[key], references[key])
                    row[arm] = {**row[arm], "status": ev.status, "evidence": asdict(ev),
                                "review_required": ev.status == "unparseable"}
                    if row[arm]["review_required"]:
                        review.append(dict(condition=condition, id=key, subject=q["subject"], arm=arm,
                                           question=q["question"], gold=keys[key], **row[arm]))
                verdict = VERDICT.match(row["judge"]["text"])
                row["judge_verdict"] = verdict[1].lower() if verdict else "unparseable"
                rows[key] = row
            scored[condition] = rows
            write_rows(stage / f"{condition}_scored.jsonl", rows.values())
            summaries = {g: metrics([r for r in rows.values() if g == "overall" or r["subject"] == g])
                         for g in ("overall", *SUBJECTS)}
            (stage / f"{condition}_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        write_rows(stage / "scoring_review.jsonl", review)
        with (stage / "comparison_summary.csv").open("x", newline="") as f:
            columns = "group condition_a condition_b arm status_a status_b count denominator percent".split()
            writer = csv.DictWriter(f, columns)
            writer.writeheader()
            writer.writerows(compare(scored, questions))
        manifest = dict(dataset_manifest_sha256=manifest_sha, raw_and_config_sha256=hashes,
                        code_sha256={name: sha(Path(__file__).with_name(name)) for name in (
                            "prepare_hard_math_eval.py", "rescore_hard_eval.py", "final_eval_scorer.py",
                            "eval_sequential.py", "eval_sequential.sbatch")},
                        python=platform.python_version(), packages={p: version(p) for p in (
                            "math-verify", "sympy", "latex2sympy2-extended", "antlr4-python3-runtime")},
                        review_count=len(review), scorer="v2 with conservative representation review",
                        denominators=dict(accuracy="all questions in subset", transitions="initial source status",
                                          verdict_accuracy="binary verdict and parsed initial",
                                          false_alarm_rate="all correct initial", error_detection_recall="all incorrect initial",
                                          comparison="all matched IDs in subset"))
        (stage / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Scored 540 responses in {output}; {len(review)} require review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Original experiment directory")
    run(parser.parse_args().root)
