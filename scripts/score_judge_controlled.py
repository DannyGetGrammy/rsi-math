"""Matched Plan B analysis. Run on CPU after all three condition receipts exist."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from eval_judge_controlled import CHECKPOINTS, judge_prompt, revision_prompt, run_config, verdict
from prepare_judge_balanced import (BANK, OUT, POOL, SEED, digest, fingerprint, json_read, load_bank,
                                    new_directory, publish, revision_score, sha)
from rescore_hard_eval import rate


def classification(rows):
    n = len(rows)
    pairs = Counter((r["initial"],r["verdict"]) for r in rows)
    tp, fn = pairs["incorrect","incorrect"], pairs["incorrect","correct"]
    tn, fp = pairs["correct","correct"], pairs["correct","incorrect"]
    wrong = sum(r["initial"] == "incorrect" for r in rows)
    right = n-wrong
    nonbinary = n-tp-fp-tn-fn
    return dict(n=n, tp=rate(tp,n), fp=rate(fp,n), tn=rate(tn,n), fn=rate(fn,n),
                recall=rate(tp,wrong), false_alarm_rate=rate(fp,right), specificity=rate(tn,right),
                precision=rate(tp,tp+fp), overall_accuracy=rate(tp+tn,n),
                binary_accuracy=rate(tp+tn,n-nonbinary), coverage=rate(n-nonbinary,n),
                balanced_accuracy_percent=50*(tp/wrong+tn/right) if wrong and right else None,
                abstention_rate=rate(nonbinary,n), other_verdicts={
                    k:rate(sum(r["verdict"]==k for r in rows),n) for k in
                    ("uncertain","missing","malformed","truncated")})


def summarize(rows):
    transitions = Counter((r["initial"],r["evidence"]["status"]) for r in rows)
    t = {src+"_to_"+dst:rate(transitions[src,dst],sum(r["initial"]==src for r in rows))
         for src in ("correct","incorrect") for dst in ("correct","incorrect","unparseable")}
    return dict(judge=classification(rows),transitions=t,
                correction_success=t["incorrect_to_correct"],harmful_revision=t["correct_to_incorrect"],
                revision_accuracy=rate(sum(r["evidence"]["status"]=="correct" for r in rows),len(rows)),
                revision_review=rate(sum(r["evidence"]["status"]=="unparseable" for r in rows),len(rows)))


def examples(rows):
    groups = defaultdict(list)
    for r in rows:
        initial, v, rev = r["initial"],r["verdict"],r["evidence"]["status"]
        tags = []
        if v == "incorrect" and initial == "incorrect":
            tags.append("detected_then_corrected" if rev=="correct" else "detected_without_verified_correction")
        if v in ("correct","incorrect") and v != initial:
            tags.append("incorrect_verdict")
        if v == "incorrect" and initial == "correct" and rev == "incorrect":
            tags.append("false_alarm_followed_by_harm")
        for tag in tags:
            if len(groups[tag]) < 3:
                groups[tag].append({k:r[k] for k in ("id","question","text","gold","judge","revision","evidence")})
    return groups


def pair_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["question_id"]].append(r)
    counts = Counter()
    for rs in groups.values():
        pair = {r["initial"]:r["verdict"] for r in rs}
        if len(rs)!=2 or set(pair)!={"correct","incorrect"}:
            raise ValueError("Incomplete primary pair")
        counts[pair["correct"]+"/"+pair["incorrect"]] += 1
    return dict(n_questions=len(groups),both_classified_correctly=rate(counts["correct/incorrect"],len(groups)),
                verdicts_on_correct_then_wrong={k:rate(v,len(groups)) for k,v in counts.items()})


def contributions(r):
    wrong = r["initial"] == "incorrect"
    flagged = r["verdict"] == "incorrect"
    rev = r["evidence"]["status"]
    return [(r["verdict"]==r["initial"],1), (wrong and flagged,wrong),
            (not wrong and flagged,not wrong), (rev=="correct",1),
            (wrong and rev=="correct",wrong), (not wrong and rev=="incorrect",not wrong)]


def bootstrap(first, second, repeats=2000):
    """Condition B minus A. One draw resamples questions with all their drafts."""
    groups = defaultdict(list)
    for a,b in zip(first,second,strict=True):
        if a["id"] != b["id"] or a["draft_sha256"] != b["draft_sha256"]:
            raise ValueError("Unmatched draft in paired comparison")
        groups[a["question_id"]].append([contributions(a),contributions(b)])
    if not groups:
        return {"n_questions":0}
    table = np.array([np.sum(v,axis=0) for v in groups.values()])
    def differences(t):
        num, den = t[...,0], t[...,1]
        ratios = np.divide(num,den,out=np.full(num.shape,np.nan),where=den!=0)
        return (ratios[...,1,:]-ratios[...,0,:])*100
    n = len(table)
    draws = np.random.default_rng(SEED).integers(n,size=(repeats,n))
    samples = differences(table[draws].sum(axis=1))
    point = differences(table.sum(axis=0))
    result = dict(n_questions=n, bootstrap_draws=repeats, seed=SEED)
    names = ("verdict_accuracy","recall","false_alarm_rate","revision_accuracy","correction_success","harmful_revision")
    for i,name in enumerate(names):
        values = samples[:,i]
        valid = values[np.isfinite(values)]
        result[name] = dict(delta_percentage_points=float(point[i]) if np.isfinite(point[i]) else None,
                            percentile_95=np.percentile(valid,[2.5,97.5]).tolist() if n>=2 and len(valid) else None)
    return result


def analyze(root, pool_sha):
    items, bank_sha = load_bank(root,pool_sha)
    with new_directory(root/OUT/"analysis") as d:
        all_rows = {}
        manifests = {}
        for condition in CHECKPOINTS:
            p = root/OUT/condition
            config = json_read(p/"config.json")
            if config != run_config(root,condition,pool_sha,bank_sha):
                raise ValueError(f"{condition}: config, code or checkpoint differs from run")
            receipt = json_read(p/"complete.json")
            raw = [json_read(p/(x["id"]+".json")) for x in items]
            if (receipt != dict(n=len(items),bank_sha256=bank_sha,records_sha256=fingerprint(raw))
                    or {f.stem for f in p.glob("jb-*.json")} != {x["id"] for x in items}):
                raise ValueError(f"{condition}: incomplete or changed outputs")
            rows = []
            for x,r in zip(items,raw):
                if (r["id"]!=x["id"] or r["draft_sha256"]!=x["draft_sha256"] or r["initial"]!=x["initial"]
                        or r["config_sha256"]!=fingerprint(config) or r["condition"]!=condition
                        or r["bank_sha256"]!=bank_sha or r["verdict"]!=verdict(r["judge"])
                        or r["checkpoint"]!=CHECKPOINTS[condition] or r["question_id"]!=x["question_id"]
                        or r["judge_prompt_sha256"]!=digest(judge_prompt(x["question"],x["text"]))
                        or r["revision_prompt_sha256"]!=digest(revision_prompt(x["question"],x["text"],r["judge"]["text"]))
                        or r["evidence"]!=asdict(revision_score(x,r["revision"]))):
                    raise ValueError(f"{condition}: record replay failed {x['id']}")
                rows.append({**x,**r})
            by_subset = {}
            for subset in ("primary","natural_errors"):
                rs = [r for r in rows if (r["provenance"]=="natural_error") == (subset=="natural_errors")]
                all_rows[condition,subset] = rs
                by_subset[subset] = dict(overall=summarize(rs), examples=examples(rs),
                    by_subject={s:summarize([r for r in rs if r["subject"]==s]) for s in sorted({r["subject"] for r in rs})})
                if subset == "primary":
                    by_subset[subset]["paired_questions"] = pair_summary(rs)
                    by_subset[subset]["by_edit"] = {}
                    for kind in sorted({r["edit"]["type"] for r in rs if r["edit"]}):
                        ids = {r["question_id"] for r in rs if r["edit"] and r["edit"]["type"]==kind}
                        by_subset[subset]["by_edit"][kind] = summarize([r for r in rs if r["question_id"] in ids])
            publish(d/(condition+".json"),by_subset)
            manifests[condition] = sha(p/"complete.json")
        comparisons = {subset:{b+"_minus_"+a:bootstrap(all_rows[a,subset],all_rows[b,subset])
                       for a,b in combinations(CHECKPOINTS,2)} for subset in ("primary","natural_errors")}
        publish(d/"matched.json",comparisons)
        primary = all_rows["base","primary"]
        publish(d/"baselines.json",{v:classification([dict(r,verdict=v) for r in primary])
                                    for v in ("correct","incorrect")})
        publish(d/"manifest.json",dict(bank_sha256=bank_sha,pool_sha256=pool_sha,receipts=manifests,
                benchmark=json_read(root/BANK/"manifest.json"),analysis_code=sha(Path(__file__)),
                report_sha256={f.name:sha(f) for f in sorted(d.glob("*.json"))},
                bootstrap_numpy=np.__version__))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    args = p.parse_args()
    analyze(args.root,sha(args.root/POOL/"manifest.json"))
