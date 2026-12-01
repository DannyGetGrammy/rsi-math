"""CPU-only audit of the three frozen evaluations. Always use a new output directory."""
import argparse
import csv
import hashlib
import json
import platform
import re
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from final_eval_scorer import expected_unit, parse_answer, score_response
from math_pilot import parse_latex, score_answer
from math_pilot_recover import check

CONDITIONS = ("base", "standard", "partner")
ARMS = ("initial", "revised", "self_revised")
STATUSES = ("correct", "incorrect", "unparseable")
# Keep the historical verdict reader fixed to isolate the Solver scoring change.
VERDICT = re.compile(r"(?im)^\s*(?:\*\*)?verdict:\s*(correct|incorrect|uncertain)\b")
TRANSITIONS = (("incorrect", "correct"), ("correct", "incorrect"),
               ("correct", "unparseable"), ("unparseable", "correct"))
AUDIT_FIELDS = ("condition", "id", "level", "arm", "gold", "previous_status",
                "label_checker_status", "status", "method", "reason",
                "section_start", "start", "end", "answer", "trailing_unit")


def read_file(path, hashes):
    content = path.read_bytes()
    hashes[path.name] = hashlib.sha256(content).hexdigest()
    return content.decode("utf-8")


def indexed(path, hashes, expected=None):
    result = {}
    for line in read_file(path, hashes).splitlines():
        item = json.loads(line)
        key = item["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"{path}: invalid or duplicate ID {key!r}")
        result[key] = item
    if len(result) != 40 or (expected is not None and result.keys() != expected):
        raise ValueError(f"{path}: expected exactly 40 IDs matching the frozen questions")
    return result


def load_test(eval_dir, hashes):
    questions = indexed(eval_dir / "questions.jsonl", hashes)
    keys = indexed(eval_dir / "answer_key.jsonl", hashes, questions.keys())
    manifest = json.loads(read_file(eval_dir / "manifest.json", hashes))
    counts = Counter(q["level"] for q in questions.values())
    if (manifest["split"] != "test" or set(counts) != {4, 5}
            or any(counts[n] != manifest[f"level{n}"] for n in counts)):
        raise ValueError("Frozen test split/level counts do not match the manifest")
    for key, q in questions.items():
        digest = hashlib.sha256(q["question"].encode()).hexdigest()
        if key != "math-test-" + digest[:16] or q["subject"] not in manifest["subjects"]:
            raise ValueError(f"Frozen question/ID/subject mismatch: {key}")
    golds = {}
    for key, row in keys.items():
        gold = row["gold"]
        parsed = parse_answer(gold) if isinstance(gold, str) and gold.strip() else []
        if not parsed:
            raise ValueError(f"Invalid gold for {key}: {gold!r}")
        golds[key] = (gold, parsed)
    return questions, golds


def check_archive(raw, archived):
    restored = dict(archived)
    restored.pop("judge_verdict")
    for arm in ARMS:
        restored[arm] = dict(restored[arm])
        if restored[arm].pop("status") not in STATUSES:
            raise ValueError(f"Invalid historical status for {raw['id']} {arm}")
    if restored != raw:
        raise ValueError(f"Archived scored record differs from raw generation: {raw['id']}")


def rescore(condition, raw_rows, archive, questions, golds, disagreements, review):
    scored = []
    for key, question in questions.items():
        row = dict(raw_rows[key])
        if row["level"] != question["level"]:
            raise ValueError(f"{condition}/{key}: wrong level")
        if archive is not None:
            check_archive(row, archive[key])
        gold, parsed = golds[key]
        # Historical comparisons use their original normalization and extraction.
        old_gold = parse_latex(gold)
        if not old_gold:
            raise ValueError(f"Invalid legacy reference: {key}")
        for arm in ARMS:
            response = row[arm]
            text, truncated = response["text"], response["truncated"]
            if not isinstance(text, str) or not isinstance(truncated, bool):
                raise ValueError(f"{condition}/{key}/{arm}: invalid response")
            old = (archive[key][arm]["status"] if archive is not None
                   else "unparseable" if truncated else check(text, old_gold))
            alternative = "unparseable" if truncated else score_answer(text, old_gold)
            ev = score_response(text, parsed, truncated, gold_unit=expected_unit(gold, question["question"]))
            evidence = asdict(ev)
            row[arm] = {**response, "previous_status": old, "label_checker_status": alternative,
                        "status": evidence.pop("status"), "evidence": evidence}
            audit = {"condition": condition, "id": key, "level": row["level"], "arm": arm,
                     "gold": gold, "previous_status": old, "label_checker_status": alternative,
                     **asdict(ev)}
            if len({old, alternative, ev.status}) > 1:
                disagreements.append(audit)
            if ev.status == "unparseable":
                review.append({**audit, "question": question["question"], "text": text})
        verdict = VERDICT.search(row["judge"]["text"])
        row["judge_verdict"] = verdict[1].lower() if verdict else "unparseable"
        if archive is not None and archive[key]["judge_verdict"] != row["judge_verdict"]:
            raise ValueError(f"{condition}/{key}: historical verdict mismatch")
        scored.append(row)
    return scored


def summarize(rows, field):
    summary = {}
    for level in ("overall", 4, 5):
        subset = [r for r in rows if level == "overall" or r["level"] == level]
        s = {"n": len(subset)}
        for arm in ARMS:
            counts = Counter(r[arm][field] for r in subset)
            metrics = {k: counts[k] for k in STATUSES}
            metrics["accuracy"] = counts["correct"] / len(subset)
            if arm != "initial":
                transitions = Counter((r["initial"][field], r[arm][field]) for r in subset)
                for before, after in TRANSITIONS:
                    metrics[f"{before}_to_{after}"] = transitions[before, after]
            s[arm] = metrics
        pairs = Counter((r["initial"][field], r["judge_verdict"]) for r in subset)
        hits = pairs["correct", "correct"] + pairs["incorrect", "incorrect"]
        false_alarms = pairs["correct", "incorrect"]
        missed = pairs["incorrect", "correct"]
        n = hits + false_alarms + missed
        s["judge_verdict"] = {
            "correct": hits, "evaluable": n, "accuracy": hits / n if n else None,
            "false_alarms": false_alarms, "missed_errors": missed, "excluded": len(subset) - n,
        }
        summary[str(level)] = s
    return summary


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=handle)


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(eval_dir, results_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new --output-dir: {output}")
    hashes = {}
    questions, golds = load_test(eval_dir, hashes)
    disagreements, review, comparison = [], [], []
    previous_sources = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rescore-", dir=output.parent) as stage:
        stage = Path(stage)
        for condition in CONDITIONS:
            stem = "eval_" + condition + "_final"
            raw = indexed(results_dir / (stem + ".jsonl"), hashes, questions.keys())
            previous_path = results_dir / (stem + "_scored.jsonl")
            archive = None
            if previous_path.exists():
                archive = indexed(previous_path, hashes, questions.keys())
            previous_sources[condition] = previous_path.name if archive is not None else "replayed strict checker"
            rows = rescore(condition, raw, archive, questions, golds, disagreements, review)
            write_jsonl(stage / f"{condition}_scored_v2.jsonl", rows)
            new, old = summarize(rows, "status"), summarize(rows, "previous_status")
            write_json(stage / f"{condition}_summary_v2.json", new)
            for level, subset in new.items():
                for arm in (*ARMS, "judge_verdict"):
                    for metric, value in subset[arm].items():
                        comparison.append(dict(condition=condition, level=level, n=subset["n"],
                                               arm=arm, metric=metric, previous=old[level][arm][metric],
                                               rescored=value))
        write_csv(stage / "scoring_disagreements.csv", AUDIT_FIELDS, disagreements)
        write_jsonl(stage / "scoring_review.jsonl", review)
        write_csv(stage / "comparison_summary.csv", comparison[0].keys(), comparison)
        write_json(stage / "scoring_manifest.json", {
            "scorer": "final_eval_v2", "python": platform.python_version(),
            "packages": {p: version(p) for p in ("math-verify", "sympy", "latex2sympy2-extended",
                                                  "antlr4-python3-runtime")},
            "input_sha256": hashes, "previous_status_sources": previous_sources,
            "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ("rescore_final_eval.py", "final_eval_scorer.py",
                                         "math_pilot.py", "math_pilot_recover.py")},
        })
        # Same filesystem: publish the complete nonempty directory in one rename.
        # A concurrent completed run also makes the rename fail (ENOTEMPTY).
        if output.exists():
            raise FileExistsError(f"Choose a new --output-dir: {output}")
        stage.rename(output)
    print(f"{output}: {len(comparison)} comparison metrics, {len(review)} responses for review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("data/math_rsi_test"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, help="New directory (default: RESULTS_DIR/eval_rescored)")
    args = parser.parse_args()
    run(args.eval_dir, args.results_dir, args.output_dir or args.results_dir / "eval_rescored")
