import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="train"
    )

    if not 1 <= args.num_samples <= len(dataset):
        raise ValueError("Invalid num_samples")

    rng = random.Random(args.seed)
    indices = rng.sample(
        range(len(dataset)),
        args.num_samples
    )

    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    questions_path = output_dir / "smoke_questions.jsonl"
    answers_path = output_dir / "smoke_answer_key.jsonl"

    with questions_path.open("w") as fq, \
         answers_path.open("w") as fa:

        for idx in indices:
            example = dataset[idx]
            sample_id = f"gsm8k-train-{idx}"

            question_record = {
                "id": sample_id,
                "question": example["question"]
            }

            # GSM8K answers end with #### <answer>
            raw_answer = example["answer"]

            if "####" not in raw_answer:
                raise ValueError(
                    f"Missing answer marker: {sample_id}"
                )

            gold_answer = (
                raw_answer.rsplit("####", 1)[-1]
                .strip()
                .replace(",", "")
            )

            answer_record = {
                "id": sample_id,
                "gold_answer": gold_answer
            }

            fq.write(json.dumps(question_record) + "\n")
            fa.write(json.dumps(answer_record) + "\n")

    print(f"Prepared {len(indices)} GSM8K questions")
    print(f"Questions: {questions_path}")
    print(f"Answer key: {answers_path}")
    print(f"Seed: {args.seed}")


if __name__ == "__main__":
    main()
