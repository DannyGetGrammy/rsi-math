import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.rewards.answer_checker import check_answer

MODEL = "Qwen/Qwen3-4B"

with open("data/smoke_questions.jsonl") as f:
    example = json.loads(next(f))

question = example["question"]

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)

print("Loading model...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype="auto",
    device_map="auto",
)
model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "You are a math solver. Solve the problem "
            "carefully and end with exactly one line: "
            "Final Answer: <number>"
        ),
    },
    {"role": "user", "content": question},
]

input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    outputs = model.generate(
        input_ids,
        max_new_tokens=384,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

response = tokenizer.decode(
    outputs[0][input_ids.shape[-1]:],
    skip_special_tokens=True,
)

# Reference answer is loaded only after generation.
with open("data/smoke_answer_key.jsonl") as f:
    answers = {
        record["id"]: record["gold_answer"]
        for record in map(json.loads, f)
    }

gold = answers[example["id"]]
status = check_answer(response, gold)

print("\nQUESTION:\n", question)
print("\nSOLVER RESPONSE:\n", response)
print("\nGOLD ANSWER:", gold)
print("CHECKER RESULT:", status)

with open("results/smoke_solver_one.json", "w") as f:
    json.dump(
        {
            "id": example["id"],
            "model": MODEL,
            "response": response,
            "gold_answer": gold,
            "status": status,
        },
        f,
        indent=2,
    )
