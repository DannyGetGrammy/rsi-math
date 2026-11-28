"""Frozen MATH test split evaluation for RSI Solver/Judge checkpoints.

Setup (CPU): python scripts/eval_sequential.py prepare
GPU: python scripts/eval_sequential.py run --output results/eval_base.jsonl
GPU: python scripts/eval_sequential.py run --checkpoint results/magrpo_standard_v2/cycle_01 --output results/eval_standard_v2.jsonl
CPU: python scripts/eval_sequential.py score --output results/eval_standard_v2.jsonl
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from math_pilot import DATASET, REVISION, MODEL, last_box, parse_latex, read_rows, write_rows
from math_pilot_recover import check

TEST_FILE = "data/test-00000-of-00001.parquet"
SUBJECTS = {"Algebra", "Prealgebra", "Number Theory"}

SOLVER_SYSTEM = (
    "Solve the math problem accurately and concisely. "
    r"End with Final Answer: \boxed{your LaTeX answer}"
)
JUDGE_SYSTEM = (
    "You are an independent math solution judge. Review the attempted solution "
    "without seeing the reference answer. Start with 'Verdict: correct', "
    "'Verdict: incorrect', or 'Verdict: uncertain'. Then write 'Feedback:' "
    "with specific mathematical checks and actionable advice. "
    "Do not invent errors and do not blindly agree."
)


def prepare(args):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    root = args.eval_dir
    root.mkdir(parents=True, exist_ok=True)
    questions_path = root / "questions.jsonl"
    keys_path = root / "answer_key.jsonl"
    if questions_path.exists() or keys_path.exists():
        raise FileExistsError("Evaluation questions/answers already exist; keep this test set frozen.")

    parquet_path = hf_hub_download(
        repo_id=DATASET, repo_type="dataset",
        filename=TEST_FILE, revision=REVISION,
    )
    test_split = load_dataset(
        "parquet", data_files={"test": parquet_path}, split="test"
    )
    excluded_ids = set()
    for path in (
        Path("results/math_pilot/questions.jsonl"),
        Path("results/math_pilot_l5/questions.jsonl"),
        Path("data/math_rsi_train/train_questions.jsonl"),
    ):
        if path.exists():
            excluded_ids.update(r["id"] for r in read_rows(path))
    pool = {4: [], 5: []}
    used = set()
    for row in test_split:
        if row["type"] not in SUBJECTS or row["level"] not in ("Level 4", "Level 5"):
            continue
        question = row["problem"].strip()
        if "[asy]" in question.lower():
            continue
        sample_id = "math-test-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        train_compatible = "math-train-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        if sample_id in used or train_compatible in excluded_ids:
            continue
        gold = last_box(row["solution"])
        if not gold or not parse_latex(gold):
            continue
        used.add(sample_id)
        level = int(row["level"][-1])
        pool[level].append((
            {"id": sample_id, "question": question, "level": level,
             "subject": row["type"]},
            {"id": sample_id, "gold": gold},
        ))
    random_generator = random.Random(args.seed)
    selected = []
    for level, count in ((4, args.level4), (5, args.level5)):
        random_generator.shuffle(pool[level])
        if len(pool[level]) < count:
            raise ValueError(f"Not enough level {level} test questions ({len(pool[level])} < {count})")
        selected.extend(pool[level][:count])
    random_generator.shuffle(selected)
    write_rows(questions_path, [pair[0] for pair in selected])
    write_rows(keys_path, [pair[1] for pair in selected])
    (root / "manifest.json").write_text(json.dumps({
        "dataset": DATASET, "revision": REVISION, "file": TEST_FILE,
        "split": "test", "seed": args.seed, "subjects": sorted(SUBJECTS),
        "level4": args.level4, "level5": args.level5,
        "excluded_existing_sample_ids": len(excluded_ids),
    }, indent=2) + "\n")
    print(f"Frozen MATH test: {len(selected)} questions "
          f"(L4={args.level4}, L5={args.level5})", flush=True)


def chat(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system},
         {"role": "user", "content": user}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt", return_dict=True,
    ).to("cuda")


def generate(model, tokenizer, system, user, tokens):
    import torch
    enc = chat(tokenizer, system, user)
    with torch.inference_mode():
        output = model.generate(
            **enc, do_sample=False, max_new_tokens=tokens,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )[0, enc["input_ids"].shape[-1]:]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    return {
        "text": tokenizer.decode(output, skip_special_tokens=True),
        "tokens": len(output),
        "truncated": (len(output) == tokens and output[-1].item() not in eos_ids),
    }


def get_adapter_model(checkpoint):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    if not checkpoint:
        return base.to("cuda").eval(), False
    solver = checkpoint / "solver"
    judge = checkpoint / "judge"
    if not solver.exists() or not judge.exists():
        raise FileNotFoundError(f"Missing LoRA adapters under {checkpoint}")
    model = PeftModel.from_pretrained(
        base, str(solver), adapter_name="solver", is_trainable=False
    )
    model.load_adapter(str(judge), adapter_name="judge", is_trainable=False)
    return model.to("cuda").eval(), True


def run(args):
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation inference requires GPU")
    questions = read_rows(args.eval_dir / "questions.jsonl")
    if not questions:
        raise ValueError("Missing evaluation questions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(".config.json")
    config = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "initial_tokens": args.initial_tokens,
        "judge_tokens": args.judge_tokens,
        "revision_tokens": args.revision_tokens,
        "eval_dir": str(args.eval_dir),
        "model": MODEL,
    }
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != config:
            raise ValueError("Evaluation configuration changed; use a new --output")
    elif args.output.exists():
        raise ValueError(f"Missing metadata for existing output: {args.output}")
    else:
        metadata_path.write_text(json.dumps(config, indent=2) + "\n")
    done_rows = read_rows(args.output) if args.output.exists() else []
    done = {row["id"] for row in done_rows}
    if len(done_rows) != len(done):
        raise ValueError("Duplicate evaluation records")
    expected = {row["id"] for row in questions}
    if not done.issubset(expected):
        raise ValueError("Previously evaluated IDs do not match frozen test set")
    pending = [row for row in questions if row["id"] not in done]
    print(f"Evaluation pending: {len(pending)} / {len(questions)}", flush=True)
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, has_adapters = get_adapter_model(args.checkpoint)

    def choose(role):
        if has_adapters:
            model.set_adapter(role)

    for i, row in enumerate(pending, 1):
        problem = row["question"]
        choose("solver")
        initial = generate(model, tokenizer, SOLVER_SYSTEM, problem, args.initial_tokens)
        choose("judge")
        judge = generate(
            model, tokenizer, JUDGE_SYSTEM,
            "Problem:\n" + problem + "\n\nAttempted solution:\n"
            + initial["text"], args.judge_tokens,
        )
        choose("solver")
        revised = generate(
            model, tokenizer, SOLVER_SYSTEM,
            "Problem:\n" + problem + "\n\nOriginal attempt:\n"
            + initial["text"] + "\n\nJudge feedback:\n"
            + judge["text"]
            + "\n\nRevise the solution after checking the critique.",
            args.revision_tokens,
        )
        self_revised = generate(
            model, tokenizer, SOLVER_SYSTEM,
            "Problem:\n" + problem + "\n\nOriginal attempt:\n"
            + initial["text"]
            + "\n\nIndependently check your own solution for mistakes; "
            "revise if necessary. Output your final answer.",
            args.revision_tokens,
        )
        record = {
            "id": row["id"], "level": row["level"],
            "initial": initial, "judge": judge,
            "revised": revised, "self_revised": self_revised,
        }
        with args.output.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        print(f"Evaluation {i}/{len(pending)} id={row['id']}", flush=True)


def score(args):
    rows = read_rows(args.output)
    key_rows = read_rows(args.eval_dir / "answer_key.jsonl")
    answer_keys = {row["id"]: parse_latex(row["gold"]) for row in key_rows}
    if len(answer_keys) != len(key_rows):
        raise ValueError("Duplicate reference IDs")
    if not set(r["id"] for r in rows).issubset(answer_keys.keys()):
        raise ValueError("Scored outputs contain IDs not in evaluation")
    scored = []
    for row in rows:
        if not answer_keys[row["id"]]:
            raise ValueError(f"Unparseable reference {row['id']}")
        row = dict(row)
        for arm in ("initial", "revised", "self_revised"):
            result = row[arm]
            result["status"] = (
                "unparseable" if result["truncated"]
                else check(result["text"], answer_keys[row["id"]])
            )
        judge_text = row["judge"]["text"]
        m = re.search(
            r"(?im)^\s*(?:\*\*)?verdict:\s*(correct|incorrect|uncertain)\b",
            judge_text,
        )
        row["judge_verdict"] = m.group(1).lower() if m else "unparseable"
        scored.append(row)

    out_path = args.output.with_name(args.output.stem + "_scored.jsonl")
    write_rows(out_path, scored)
    summaries = {}
    for level in ("overall", 4, 5):
        subset = [x for x in scored if level == "overall" or x["level"] == level]
        if not subset:
            continue
        s = {"n": len(subset)}
        for arm in ("initial", "revised", "self_revised"):
            status = Counter(row[arm]["status"] for row in subset)
            s[arm] = {
                **{key: status[key] for key in ("correct", "incorrect", "unparseable")},
                "accuracy": status["correct"] / len(subset),
                "truncated": sum(row[arm]["truncated"] for row in subset),
            }
        for arm in ("revised", "self_revised"):
            s[arm]["wrong_to_right"] = sum(
                row["initial"]["status"] == "incorrect"
                and row[arm]["status"] == "correct" for row in subset
            )
            s[arm]["right_to_wrong"] = sum(
                row["initial"]["status"] == "correct"
                and row[arm]["status"] != "correct" for row in subset
            )
        evaluable = [
            x for x in subset
            if x["initial"]["status"] in ("correct", "incorrect")
            and x["judge_verdict"] in ("correct", "incorrect")
        ]
        s["judge_verdict"] = {
            "evaluable": len(evaluable),
            "correct": sum(
                x["initial"]["status"] == x["judge_verdict"] for x in evaluable
            ),
            "uncertain_or_unparseable": sum(
                x["judge_verdict"] not in ("correct", "incorrect") for x in subset
            ),
        }
        summaries[str(level)] = s
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run", "score"])
    p.add_argument("--eval-dir", type=Path, default=Path("data/math_rsi_test"))
    p.add_argument("--output", type=Path, default=Path("results/eval_base.jsonl"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=2030)
    p.add_argument("--level4", type=int, default=15)
    p.add_argument("--level5", type=int, default=25)
    p.add_argument("--initial-tokens", type=int, default=1536)
    p.add_argument("--judge-tokens", type=int, default=512)
    p.add_argument("--revision-tokens", type=int, default=1536)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
