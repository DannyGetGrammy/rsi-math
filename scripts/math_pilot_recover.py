"""Rescore MATH pilot and retry only previously truncated answers."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from math_pilot import MODEL, parse_latex, read_rows, write_rows

MAX_RETRY_TOKENS = 1536
END_CHARS = re.compile(r"^[\s$#*_`\\\[\](),.:;!]*$")


def final_box(response):
    found = list(re.finditer(r"\\boxed\s*\{", response))
    if not found:
        return None
    start = found[-1].end()
    depth = 1
    for idx in range(start, len(response)):
        if response[idx] == "{":
            depth += 1
        elif response[idx] == "}":
            depth -= 1
            if depth == 0:
                if END_CHARS.fullmatch(response[idx + 1:]):
                    return response[start:idx].strip()
                return None
    return None


def check(response, gold):
    from math_verify import verify
    answer = final_box(response)
    if answer is None:
        return "unparseable"
    parsed = parse_latex(answer)
    if not parsed:
        return "unparseable"
    return "correct" if verify(gold, parsed) else "incorrect"


def score_one(directory):
    old_rows = read_rows(directory / "scored_drafts.jsonl")
    key_rows = read_rows(directory / "answer_key.jsonl")
    gold = {r["id"]: parse_latex(r["gold"]) for r in key_rows}
    if (len(gold) != len(key_rows) or any(not x for x in gold.values())
            or {r["id"] for r in old_rows} != set(gold)
            or len(old_rows) != len(gold)):
        raise ValueError(f"Invalid answer IDs or gold in {directory}")
    retry_path = directory / "truncated_retries_1536.jsonl"
    retry_rows = read_rows(retry_path) if retry_path.exists() else []
    retried = {r["id"]: r for r in retry_rows}
    if len(retried) != len(retry_rows):
        raise ValueError(f"Duplicate retries in {directory}")
    original_truncated = {r["id"] for r in old_rows if r["truncated"]}
    if not set(retried).issubset(original_truncated):
        raise ValueError(f"Unexpected retry IDs in {directory}")
    merged = []
    for original in old_rows:
        row = dict(original)
        retry = retried.get(row["id"])
        row["original_status"] = row["status"]
        row["original_truncated"] = row["truncated"]
        row["retried_1536"] = bool(retry)
        if retry:
            row.update({key: retry[key] for key in ("response", "generated_tokens", "truncated")})
        # Previously verified correct answers remain unchanged.
        row["status"] = (
            "correct" if retry is None and original["status"] == "correct"
            else "unparseable" if row["truncated"]
            else check(row["response"], gold[row["id"]])
        )
        merged.append(row)
    write_rows(directory / "recovered_scored_drafts.jsonl", merged)
    summary = {}
    for level in sorted({r["level"] for r in merged}):
        rows = [r for r in merged if r["level"] == level]
        counts = Counter(r["status"] for r in rows)
        summary[f"Level {level}"] = {
            "total": len(rows), "correct": counts["correct"],
            "incorrect": counts["incorrect"], "unparseable": counts["unparseable"],
            "truncated": sum(r["truncated"] for r in rows),
            "retried": sum(r["retried_1536"] for r in rows),
            "accuracy": counts["correct"] / len(rows),
        }
    (directory / "recovered_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(directory, json.dumps(summary, indent=2), flush=True)


def retry_all(directories):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Run retry on GH200 compute node")
    pending = []
    for directory in directories:
        old = read_rows(directory / "scored_drafts.jsonl")
        path = directory / "truncated_retries_1536.jsonl"
        done_rows = read_rows(path) if path.exists() else []
        done = {r["id"] for r in done_rows}
        if len(done) != len(done_rows):
            raise ValueError(f"Duplicate retries in {directory}")
        remaining = [r for r in old if r["truncated"] and r["id"] not in done]
        pending.extend((directory, r) for r in remaining)
        print(f"{directory}: {len(remaining)} remaining", flush=True)
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    for num, (directory, row) in enumerate(pending, 1):
        # Same prompt and decoding as the original 512-token baseline.
        messages = [
            {"role": "system", "content": "Solve the math problem. End with a single line formatted as "
             r"Final Answer: \boxed{your LaTeX answer}"},
            {"role": "user", "content": row["question"]},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=MAX_RETRY_TOKENS, do_sample=False,
                pad_token_id=pad_id,
            )[0, inputs["input_ids"].shape[-1]:]
        record = {
            "id": row["id"],
            "response": tokenizer.decode(generated, skip_special_tokens=True),
            "generated_tokens": len(generated),
            "truncated": len(generated) == MAX_RETRY_TOKENS
            and generated[-1].item() not in eos_ids,
        }
        with (directory / "truncated_retries_1536.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        print(f"Retry {num}/{len(pending)}: {row['id']} truncated={record['truncated']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "retry"])
    parser.add_argument("--dirs", nargs="+", default=["results/math_pilot", "results/math_pilot_l5"])
    args = parser.parse_args()
    directories = [Path(x) for x in args.dirs]
    if args.command == "retry":
        retry_all(directories)
    else:
        for directory in directories:
            score_one(directory)


if __name__ == "__main__":
    main()
