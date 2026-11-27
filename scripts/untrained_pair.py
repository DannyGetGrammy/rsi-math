"""Untrained Judge feedback vs self-revision on cached MATH solver drafts.

This script loads ONE untrained Qwen3-4B checkpoint for all roles to reduce memory;
the roles are distinguished by prompts. Trained experiments will use separate
Judge and Solver checkpoints. No reference solutions enter model prompts.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from math_pilot import MODEL, read_rows
from math_pilot_recover import check
from math_pilot import parse_latex

LEVELS = (3, 4, 5)
JUDGE_MAX_TOKENS = 512
REVISION_MAX_TOKENS = 1536
SYS_SOLVER = (
    "Solve the math problem. End with a single line formatted as "
    r"Final Answer: \boxed{your LaTeX answer}"
)
SYS_JUDGE = (
    "You are a mathematical correctness judge. Independently check the reasoning "
    "and calculations in the provided attempted solution. You do NOT have the "
    "reference answer. Do not automatically agree. Output exactly two sections: "
    "'Verdict: correct', 'Verdict: incorrect', or 'Verdict: uncertain' on the "
    "first line; then 'Feedback:' explaining any specific error and how to fix it. "
    "If the solution is correct, say so; do not invent errors."
)
VERDICT_RE = re.compile(r"(?im)^\s*(?:\*\*)?verdict:\s*(correct|incorrect|uncertain)\b")


def generate(model, tokenizer, messages, max_new_tokens):
    import torch
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt", return_dict=True,
    ).to("cuda")
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )[0, inputs["input_ids"].shape[-1]:]
    eos = model.generation_config.eos_token_id
    eos_set = {eos} if isinstance(eos, int) else set(eos or [])
    return (
        tokenizer.decode(output, skip_special_tokens=True),
        len(output),
        len(output) == max_new_tokens and output[-1].item() not in eos_set,
    )


def load_base(directories, levels):
    rows = []
    gold = {}
    for directory in directories:
        recovered = directory / "recovered_scored_drafts.jsonl"
        if not recovered.exists():
            raise FileNotFoundError(f"Run math_pilot_recover.py score first: {directory}")
        keys = read_rows(directory / "answer_key.jsonl")
        for item in keys:
            if item["id"] in gold:
                raise ValueError(f"Duplicate sample ID: {item['id']}")
            gold[item["id"]] = item["gold"]
        rows.extend(r for r in read_rows(recovered) if r["level"] in levels)
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Missing or duplicate samples")
    if any(r["id"] not in gold for r in rows):
        raise ValueError("Missing gold")
    return rows, gold


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required; submit via sbatch")
    data, _ = load_base([Path(x) for x in args.dirs], set(args.levels))
    # Exclude drafts still truncated after 1536 tokens: they lack complete initial answers.
    data = [r for r in data if not r["truncated"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = read_rows(args.output) if args.output.exists() else []
    done = {r["id"] for r in previous}
    if len(done) != len(previous):
        raise ValueError("Duplicate output rows")
    selected = [r for r in data if r["id"] not in done]
    print(f"Untrained pair: {len(selected)} pending, {len(done)} completed", flush=True)
    if not selected:
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    for index, row in enumerate(selected, 1):
        q, initial = row["question"], row["response"]
        judge_prompt = (
            "Math problem:\n" + q + "\n\nAttempted solution:\n" + initial
            + "\n\nReview this attempted solution."
        )
        judge, judge_tokens, judge_truncated = generate(
            model, tokenizer,
            [{"role": "system", "content": SYS_JUDGE},
             {"role": "user", "content": judge_prompt}],
            JUDGE_MAX_TOKENS,
        )
        revision_prompt = (
            "Problem:\n" + q + "\n\nYour previous solution:\n" + initial
            + "\n\nReviewer feedback:\n" + judge
            + "\n\nRecheck the solution and provide your revised answer. "
            "Do not blindly trust feedback."
        )
        revised, revised_tokens, revised_truncated = generate(
            model, tokenizer,
            [{"role": "system", "content": SYS_SOLVER},
             {"role": "user", "content": revision_prompt}],
            REVISION_MAX_TOKENS,
        )
        self_prompt = (
            "Problem:\n" + q + "\n\nYour previous solution:\n" + initial
            + "\n\nIndependently check your own solution for mistakes; revise if necessary. "
            "Output your final answer."
        )
        self_revised, self_tokens, self_truncated = generate(
            model, tokenizer,
            [{"role": "system", "content": SYS_SOLVER},
             {"role": "user", "content": self_prompt}],
            REVISION_MAX_TOKENS,
        )
        verdict_match = VERDICT_RE.search(judge)
        result = {
            "id": row["id"], "level": row["level"], "subject": row["subject"],
            "initial_status": row["status"], "judge": judge,
            "verdict": verdict_match.group(1).lower() if verdict_match else "unparseable",
            "judge_tokens": judge_tokens, "judge_truncated": judge_truncated,
            "revised": revised, "revised_tokens": revised_tokens,
            "revised_truncated": revised_truncated,
            "self_revised": self_revised, "self_tokens": self_tokens,
            "self_truncated": self_truncated,
        }
        with args.output.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
        print(f"Pair {index}/{len(selected)} id={row['id']}", flush=True)


def score(args):
    _, gold = load_base([Path(x) for x in args.dirs], set(args.levels))
    records = read_rows(args.output)
    if len(records) != len({r["id"] for r in records}):
        raise ValueError("Duplicate output records")
    for row in records:
        ref = parse_latex(gold[row["id"]])
        if not ref:
            raise ValueError(f"Failed to parse gold: {row['id']}")
        row["revised_status"] = (
            "unparseable" if row["revised_truncated"]
            else check(row["revised"], ref)
        )
        row["self_status"] = (
            "unparseable" if row["self_truncated"]
            else check(row["self_revised"], ref)
        )
    scored_path = args.output.with_name(args.output.stem + "_scored.jsonl")
    with scored_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    output = {}
    for level in sorted({r["level"] for r in records}):
        subset = [r for r in records if r["level"] == level]
        counts = Counter(r["initial_status"] for r in subset)
        summary = {"n": len(subset), "initial": dict(counts)}
        for arm, key in [("judge_feedback", "revised_status"), ("self_revision", "self_status")]:
            summary[arm] = {
                "correct": sum(r[key] == "correct" for r in subset),
                "incorrect": sum(r[key] == "incorrect" for r in subset),
                "unparseable": sum(r[key] == "unparseable" for r in subset),
                "wrong_to_right": sum(
                    r["initial_status"] != "correct" and r[key] == "correct"
                    for r in subset
                ),
                "right_to_wrong": sum(
                    r["initial_status"] == "correct" and r[key] != "correct"
                    for r in subset
                ),
            }
        verdict_known = [r for r in subset if r["verdict"] in ("correct", "incorrect")
                         and r["initial_status"] in ("correct", "incorrect")]
        summary["judge_verdict"] = {
            "recognized": len(verdict_known),
            "accurate": sum(r["verdict"] == r["initial_status"] for r in verdict_known),
        }
        output[f"Level {level}"] = summary
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "score"])
    parser.add_argument("--dirs", nargs="+", default=["results/math_pilot", "results/math_pilot_l5"])
    parser.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    parser.add_argument("--output", type=Path, default=Path("results/untrained_pair_l345.jsonl"))
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
