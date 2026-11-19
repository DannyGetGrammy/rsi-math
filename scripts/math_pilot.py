"""Prepare, generate and score the MATH difficulty pilot."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

DATASET = "SevenAIGmbH/MATH-lighteval"
REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"
TRAIN_FILE = "data/train-00000-of-00001.parquet"
SUBJECTS = {"Algebra", "Prealgebra", "Number Theory"}
DEFAULT_LEVELS = (2, 3, 4)
MODEL = "Qwen/Qwen3-4B"
MAX_NEW_TOKENS = 512
FINAL_LABEL = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?final[ \t]+answer[ \t]*[:：]"
    r"(?:\*\*)?[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


def last_box(text):
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if not boxes:
        return None
    start = boxes[-1].end()
    depth = 1
    for match in re.finditer(r"\\[{}]|[{}]", text[start:]):
        if match[0] == "{":
            depth += 1
        elif match[0] == "}":
            depth -= 1
            if depth == 0:
                return text[start:start + match.start()].strip()
    return None


def parse_latex(answer):
    from math_verify import LatexExtractionConfig, parse

    return parse(
        f"${answer}$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def score_answer(response, gold):
    from math_verify import verify

    labels = list(FINAL_LABEL.finditer(response))
    if not labels:
        return "unparseable"
    prediction = last_box(response[labels[-1].end():])
    parsed = parse_latex(prediction) if prediction else []
    if not parsed:
        return "unparseable"
    return "correct" if verify(gold, parsed) else "incorrect"


def smoke():
    examples = [
        (r"\frac{1}{2}", r"Final Answer: \boxed{0.5}", "correct"),
        (r"\sqrt{8}", r"Final Answer: \boxed{2\sqrt{2}}", "correct"),
        (r"x(x+2)", r"**Final Answer:** \boxed{x^2+2x}", "correct"),
        (r"\frac{1}{2}", r"Final Answer: \boxed{\frac{2}{3}}", "incorrect"),
        ("4", r"We calculated \boxed{4}.", "unparseable"),
        ("4", r"Final Answer: \boxed{4", "unparseable"),
    ]
    for expected_gold, response, expected in examples:
        gold = parse_latex(expected_gold)
        if not gold or score_answer(response, gold) != expected:
            raise RuntimeError(f"MATH checker smoke test failed: {response!r}")
    print(f"MATH checker: {len(examples)} smoke tests passed", flush=True)


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def write_rows(path, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def prepare(output_dir, per_level, seed, levels=DEFAULT_LEVELS):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    if (output_dir / "solver_drafts.jsonl").exists():
        raise FileExistsError("Use a new --output-dir for a different pilot")
    smoke()
    train_path = hf_hub_download(
        repo_id=DATASET, repo_type="dataset", filename=TRAIN_FILE, revision=REVISION,
    )
    train = load_dataset("parquet", data_files={"train": train_path}, split="train")
    level_labels = {f"Level {level}": level for level in levels}
    pools = {level: [] for level in level_labels.values()}
    seen = set()
    for row in train:
        if row["type"] not in SUBJECTS or row["level"] not in level_labels:
            continue
        question = row["problem"].strip()
        if "[asy]" in question.lower() or question in seen:
            continue
        seen.add(question)
        pools[level_labels[row["level"]]].append(row)

    rng = random.Random(seed)
    questions = []
    answers = []
    skipped = {level: [] for level in pools}
    for level, pool in pools.items():
        selected = 0
        rng.shuffle(pool)
        for row in pool:
            question = row["problem"].strip()
            sample_id = "math-train-" + hashlib.sha256(question.encode()).hexdigest()[:16]
            gold = last_box(row["solution"])
            if not gold or not parse_latex(gold):
                skipped[level].append(sample_id)
                continue
            questions.append({
                "id": sample_id, "level": level,
                "subject": row["type"], "question": question,
            })
            answers.append({"id": sample_id, "gold": gold})
            selected += 1
            if selected == per_level:
                break
        if selected != per_level:
            raise RuntimeError(f"Only {selected} scorable items found for Level {level}")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / "questions.jsonl", questions)
    write_rows(output_dir / "answer_key.jsonl", answers)
    manifest = {
        "dataset": DATASET, "revision": REVISION, "train_file": TRAIN_FILE,
        "split": "train", "seed": seed,
        "subjects": sorted(SUBJECTS), "counts": dict(Counter(row["level"] for row in questions)),
        "skipped_unparseable_gold_ids": skipped,
        "model": MODEL, "max_new_tokens": MAX_NEW_TOKENS, "thinking": False, "sampling": False,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def generate(output_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    questions = read_rows(output_dir / "questions.jsonl")
    output_path = output_dir / "solver_drafts.jsonl"
    if output_path.exists():
        raise FileExistsError(f"Drafts already exist: {output_path}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    drafts = []
    for question in questions:
        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the math problem. End with a single line formatted as "
                    r"Final Answer: \boxed{your LaTeX answer}"
                ),
            },
            {"role": "user", "content": question["question"]},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=pad_id,
            )[0, inputs["input_ids"].shape[-1]:]
        drafts.append({
            **question,
            "response": tokenizer.decode(generated, skip_special_tokens=True),
            "generated_tokens": len(generated),
            "truncated": len(generated) == MAX_NEW_TOKENS and generated[-1].item() not in eos_ids,
        })
        if len(drafts) % 10 == 0:
            print(f"Generated {len(drafts)}/{len(questions)} drafts", flush=True)
    write_rows(output_path, drafts)


def score(output_dir):
    drafts = read_rows(output_dir / "solver_drafts.jsonl")
    answer_rows = read_rows(output_dir / "answer_key.jsonl")
    answers = {row["id"]: row["gold"] for row in answer_rows}
    draft_ids = {row["id"] for row in drafts}
    if len(draft_ids) != len(drafts) or len(answers) != len(answer_rows) or draft_ids != answers.keys():
        raise RuntimeError("Draft and answer-key IDs are incomplete or duplicated")

    for draft in drafts:
        gold = parse_latex(answers[draft["id"]])
        if not gold:
            raise RuntimeError(f"Failed to parse gold for {draft['id']}")
        draft["status"] = score_answer(draft["response"], gold)
    write_rows(output_dir / "scored_drafts.jsonl", drafts)

    summary = {}
    for level in sorted({row["level"] for row in drafts}):
        rows = [row for row in drafts if row["level"] == level]
        counts = Counter(row["status"] for row in rows)
        summary[f"Level {level}"] = {
            "total": len(rows),
            "correct": counts["correct"],
            "incorrect": counts["incorrect"],
            "unparseable": counts["unparseable"],
            "truncated": sum(row["truncated"] for row in rows),
            "accuracy": counts["correct"] / len(rows),
        }
    result = json.dumps(summary, indent=2)
    (output_dir / "summary.json").write_text(result + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "prepare", "generate", "score"])
    parser.add_argument("--output-dir", type=Path, default=Path("results/math_pilot"))
    parser.add_argument("--per-level", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--levels", type=int, nargs="+", choices=range(1, 6),
        default=DEFAULT_LEVELS, help="Difficulty levels to sample when preparing data",
    )
    args = parser.parse_args()

    if args.command == "smoke":
        smoke()
    elif args.command == "prepare":
        if args.per_level < 1:
            parser.error("--per-level must be positive")
        prepare(args.output_dir, args.per_level, args.seed, args.levels)
    elif args.command == "generate":
        generate(args.output_dir)
    else:
        score(args.output_dir)


if __name__ == "__main__":
    main()
