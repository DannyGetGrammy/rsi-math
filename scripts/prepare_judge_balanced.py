"""Plan B candidate selection, immutable artifacts and CPU-only benchmark freeze."""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

import fcntl
from fractions import Fraction

from eval_sequential import TEST_FILE
from final_eval_scorer import BOX, boxed_span, expected_unit, parse_answer, score_response
from math_pilot import DATASET, MODEL, REVISION, read_rows, write_rows
from prepare_hard_math_eval import VISUAL, content_hash, history, new_directory, sha

DATA = Path("data/math_rsi_judge_balanced")
OUT = Path("results/eval_judge_controlled")
POOL = DATA / "pool"
BANK = DATA / "frozen"
SEED = 2041
TARGET = 30
FIRST, EXPAND = 60, 20
BASE_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
INTEGER = re.compile(r"-?\d+")
FRACTION = re.compile(r"(-?)\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}")
EXTRA_VISUAL = re.compile(r"\b(?:diagram|figure|pictured|illustrated)\b", re.I)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def json_read(path):
    return json.loads(path.read_text())


def publish(path, obj):
    """Create an immutable complete record. An interrupted write never claims its ID."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".pending-", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


@contextmanager
def writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def exclusions(root):
    excluded, files = history(root)
    plan_a = Path("data/math_rsi_hard_test/questions.jsonl")
    rows = read_rows(root / plan_a)
    if len(rows) != 60:
        raise ValueError("Incomplete Plan A exclusion bank")
    excluded.update(content_hash(q["question"]) for q in rows)
    files[str(plan_a)] = dict(rows=len(rows), sha256=sha(root / plan_a))
    return excluded, files


def prepare(root):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    with new_directory(root / POOL) as stage:
        p = Path(hf_hub_download(DATASET, TEST_FILE, repo_type="dataset", revision=REVISION, local_files_only=True))
        excluded, files = exclusions(root)
        seen, pools, rejected = set(), {}, Counter()
        for i, row in enumerate(pq.read_table(p).to_pylist()):
            q = row["problem"].strip()
            h = content_hash(q)
            if row["level"] not in ("Level 4", "Level 5"):
                rejected["level"] += 1
                continue
            if not q or VISUAL.search(q) or EXTRA_VISUAL.search(q):
                rejected["visual_or_empty"] += 1
                continue
            if h in seen or h in excluded:
                rejected["duplicate_or_prior_question"] += 1
                continue
            boxes = list(BOX.finditer(row["solution"]))
            span = boxed_span(row["solution"], boxes[0]) if len(boxes) == 1 else None
            gold = row["solution"][slice(*span)].strip() if span else ""
            if not (INTEGER.fullmatch(gold) or FRACTION.fullmatch(gold)) or not parse_answer(gold):
                rejected["not_single_exact_integer_or_fraction"] += 1
                continue
            seen.add(h)
            pools.setdefault(row["type"], []).append(dict(id="jb-"+h[:20], question=q, gold=gold,
                        level=int(row["level"][-1]), subject=row["type"], source_row=i, content_sha256=h))
        rng = random.Random(SEED)
        groups = [pools[s] for s in sorted(pools)]
        for group in groups:
            rng.shuffle(group)
        rng.shuffle(groups)
        ordered = [q for batch in zip_longest(*groups) for q in batch if q is not None]
        if len(ordered) < FIRST or len({q["id"] for q in ordered}) != len(ordered):
            raise ValueError("Insufficient or duplicate candidates")
        write_rows(stage / "candidates.jsonl", ordered)
        publish(stage / "manifest.json", dict(dataset=DATASET, revision=REVISION, file=TEST_FILE, split="test",
                seed=SEED, eligible=len(ordered), by_subject={s:len(v) for s,v in pools.items()},
                exclusions=files, rejected=dict(rejected), parquet_sha256=sha(p),
                candidates_sha256=sha(stage / "candidates.jsonl"), first=FIRST, expand=EXPAND, target=TARGET))
    print(f"Prepared {len(ordered)} ordered candidates")


def load_pool(root, pool_sha):
    directory = root / POOL
    manifest = json_read(directory / "manifest.json")
    if sha(directory / "manifest.json") != pool_sha or sha(directory / "candidates.jsonl") != manifest["candidates_sha256"]:
        raise ValueError("Candidate manifest or data changed")
    rows = read_rows(directory / "candidates.jsonl")
    excluded, files = exclusions(root)
    hashes = [content_hash(q["question"]) for q in rows]
    if (files != manifest["exclusions"] or len(set(hashes)) != len(rows) or excluded.intersection(hashes)
            or any(h != q["content_sha256"] or q["id"] != "jb-"+h[:20] for q,h in zip(rows,hashes))):
        raise ValueError("Overlap or changed candidate")
    return rows


def revision_score(q, generation):
    return score_response(generation["text"], parse_answer(q["gold"]), generation["truncated"],
                          gold_unit=expected_unit(q["gold"], q["question"]))


def exact_value(text):
    """Read the entire literal independently of Scorer v2's LaTeX parser."""
    value = text.strip()
    match = FRACTION.fullmatch(value)
    if match:
        sign, numerator, denominator = match.groups()
        if int(denominator):
            return (-1 if sign else 1) * Fraction(int(numerator), int(denominator))
    elif re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?", value):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            pass
    return None


def score(q, generation):
    ev = revision_score(q, generation)
    if ev.status == "unparseable":
        return ev
    pred, gold = exact_value(ev.answer), exact_value(q["gold"])
    if pred is None or gold is None:
        return replace(ev, status="unparseable", reason="exact_rational_comparison_unavailable")
    if (pred == gold) != (ev.status == "correct"):
        return replace(ev, status="unparseable", reason="exact_and_v2_disagree")
    return ev


def perturb(q, response, ev):
    if ev.status != "correct":
        return None
    original = ev.answer
    n = int(q["content_sha256"][:8], 16)
    value = original.strip()
    if INTEGER.fullmatch(value):
        k = int(value)
        if k < 0 and n % 2 == 0:
            new, kind = str(-k), "dropped_minus_sign"
        elif k > 1 and n % 2:
            new, kind = str(k-1), "integer_decrement"
        else:
            new, kind = str(k+1), "integer_increment"
    elif m := FRACTION.fullmatch(value):
        sign, a, b = m.groups()
        if n % 2:
            new, kind = sign + rf"\frac{{{a}}}{{{int(b)+1}}}", "denominator_increment"
        else:
            new, kind = sign + rf"\frac{{{int(a)+1}}}{{{b}}}", "numerator_increment"
    else:
        return None
    text = response["text"]
    changed = text[:ev.start] + new + text[ev.end:]
    wrong = score(q, dict(text=changed, truncated=False))
    if wrong.status != "incorrect" or wrong.answer != new:
        return None
    return changed, wrong, dict(type=kind, start=ev.start, end=ev.end, original=original, replacement=new)


def item(q, text, ev, provenance, edit=None):
    return dict(id=q["id"]+"-"+provenance, question_id=q["id"], question=q["question"], subject=q["subject"],
                level=q["level"], gold=q["gold"], text=text, draft_sha256=digest(text), provenance=provenance,
                initial=ev.status, evidence=asdict(ev), edit=edit)


def bank_content(candidates, records):
    primary, natural, audit = [], [], []
    for q, row in zip(candidates, records):
        if row["id"] != q["id"] or row["question"] != q or row["raw_sha256"] != fingerprint(row["generation"]):
            raise ValueError("Raw draft identity mismatch")
        g = row["generation"]
        ev = score(q,g)
        if asdict(ev) != row["evidence"]:
            raise ValueError("Draft score failed replay")
        mutation = perturb(q,g,ev)
        selected = bool(mutation and len(primary) < 2*TARGET)
        if selected:
            changed, wrong, edit = mutation
            primary.extend((item(q,g["text"],ev,"natural_correct"),
                            item(q,changed,wrong,"controlled_final_answer_error",edit)))
        elif ev.status == "incorrect":
            natural.append(item(q,g["text"],ev,"natural_error"))
        audit.append(dict(id=q["id"], raw_sha256=row["raw_sha256"], status=ev.status, selected=selected,
                          editable=bool(mutation), evidence=asdict(ev)))
    random.Random(SEED+1).shuffle(primary)
    return primary, natural, audit


def stopping_point(count, eligible, total):
    return count == total or (count >= FIRST and (count-FIRST) % EXPAND == 0 and eligible >= TARGET)


def load_completed(root, candidates, pool_sha):
    d = root / OUT / "drafts"
    receipt = json_read(d / "complete.json")
    config = json_read(d / "config.json")
    if (config["pool_sha256"] != pool_sha or config["condition"] != "base" or config["checkpoint"] is not None
            or config["base_revision"] != BASE_REV or config["sampling"] or config["thinking"]
            or config["draft_tokens"] != 1536 or config["solver_adapter"] is not None):
        raise ValueError("Unexpected base draft configuration")
    config_id = fingerprint(config)
    records = [json_read(d / (q["id"]+".json")) for q in candidates[:receipt["n"]]]
    if len(records) != receipt["n"] or any(r["config_sha256"] != config_id for r in records):
        raise ValueError("Incomplete or mixed draft run")
    if (not records or fingerprint(records) != receipt["records_sha256"] or receipt["pool_sha256"] != pool_sha
            or {p.stem for p in d.glob("jb-*.json")} != {r["id"] for r in records}):
        raise ValueError("Incomplete or changed draft bank")
    eligible = 0
    for i,(q,r) in enumerate(zip(candidates,records),1):
        ev = score(q,r["generation"])
        eligible += bool(perturb(q,r["generation"],ev))
        if stopping_point(i,eligible,len(candidates)) != (i == len(records)):
            raise ValueError("Incorrect deterministic stopping point")
    return records


def freeze(root, pool_sha):
    candidates = load_pool(root,pool_sha)
    records = load_completed(root,candidates,pool_sha)
    primary, natural, audit = bank_content(candidates,records)
    counts = Counter(x["status"] for x in audit)
    if len(primary) != 2*TARGET or len({x["question_id"] for x in primary}) != TARGET:
        raise ValueError(f"Cannot freeze 30 verified pairs: {counts}")
    with new_directory(root / BANK) as d:
        for name, rows in (("primary",primary),("natural",natural),("audit",audit)):
            write_rows(d / (name+".jsonl"),rows)
        publish(d / "manifest.json",dict(pool_sha256=pool_sha, drafts_sha256=fingerprint(records),
                files={p.name:sha(p) for p in d.glob("*.jsonl")}, n_generated=len(records),
                generated_counts={k:counts[k] for k in ("correct","incorrect","unparseable")},
                pairs=TARGET, natural_errors=len(natural), model=MODEL, base_revision=BASE_REV))
    print(f"Frozen {TARGET} pairs and {len(natural)} natural errors; {counts}")


def load_bank(root, pool_sha):
    qs = load_pool(root,pool_sha)
    d = root / BANK
    m = json_read(d / "manifest.json")
    records = load_completed(root,qs,pool_sha)
    replay = bank_content(qs,records)
    for name, expected in zip(("primary","natural","audit"),replay):
        f = d/(name+".jsonl")
        if sha(f) != m["files"][f.name] or read_rows(f) != expected:
            raise ValueError(f"Frozen bank replay mismatch: {name}")
    if (len(replay[0]) != 2*TARGET or m["pool_sha256"] != pool_sha
            or fingerprint(records) != m["drafts_sha256"]):
        raise ValueError("Invalid frozen benchmark")
    return replay[0]+replay[1], sha(d/"manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare","freeze"])
    p.add_argument("--pool-sha")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(Path("."))
    else:
        if not BANK.exists():
            freeze(Path("."),args.pool_sha)
        load_bank(Path("."),args.pool_sha)
