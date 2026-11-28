"""Sequential Solver -> Judge -> Solver MAGRPO adapter for rsi-math.

Uses CoMLRL 27f309e's generation, NodeSample, and group-relative
policy-gradient optimizer. This is NOT the library's simultaneous-turn
rollout. Gold answers are used only for reward computation.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model
from comlrl.trainers.reinforce.magrpo import MAGRPOConfig, MAGRPOTrainer, NodeSample

from math_pilot import DATASET, REVISION, TRAIN_FILE, MODEL, last_box, parse_latex, read_rows, write_rows
from math_pilot_recover import check
from partner_sampling import (
    PARTNER_POLICY, historical_partners, choose_partner, solver_partner,
)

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
    """New MATH-train questions, excluding all pilot questions."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    args.data_dir.mkdir(parents=True, exist_ok=True)
    questions_path = args.data_dir / "train_questions.jsonl"
    key_path = args.data_dir / "train_answer_key.jsonl"
    if questions_path.exists() or key_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing training bank: {args.data_dir}")

    excluded = set()
    for directory in (Path("results/math_pilot"), Path("results/math_pilot_l5")):
        path = directory / "questions.jsonl"
        if path.exists():
            excluded.update(item["id"] for item in read_rows(path))

    file = hf_hub_download(DATASET, filename=TRAIN_FILE, repo_type="dataset", revision=REVISION)
    data = load_dataset("parquet", data_files={"train": file}, split="train")
    eligible = []
    for row in data:
        if row["level"] not in ("Level 3", "Level 4", "Level 5"):
            continue
        if row["type"] not in ("Algebra", "Prealgebra", "Number Theory"):
            continue
        question = row["problem"].strip()
        if "[asy]" in question.lower():
            continue
        identity = "math-train-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        if identity in excluded:
            continue
        answer = last_box(row["solution"])
        if not answer or not parse_latex(answer):
            continue
        eligible.append((
            {"id": identity, "level": int(row["level"][-1]),
             "subject": row["type"], "question": question},
            {"id": identity, "gold": answer}
        ))
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    selected = []
    levels = (3, 4, 5)
    for level in levels:
        part = [x for x in eligible if x[0]["level"] == level]
        if len(part) < args.per_level:
            raise ValueError(f"Not enough MATH level {level} questions: {len(part)}")
        selected.extend(part[:args.per_level])
    if len({x[0]["id"] for x in selected}) != len(selected):
        raise ValueError("Training bank duplicate ID")
    rng.shuffle(selected)
    write_rows(questions_path, [x[0] for x in selected])
    write_rows(key_path, [x[1] for x in selected])
    (args.data_dir / "manifest.json").write_text(json.dumps({
        "dataset": DATASET, "revision": REVISION, "train_file": TRAIN_FILE,
        "excluded_pilot_questions": len(excluded), "seed": args.seed,
        "counts": dict(Counter(x[0]["level"] for x in selected)),
    }, indent=2) + "\n")
    print(f"Prepared {len(selected)} non-pilot MATH training items.")


def make_agent(adapter_path=None):
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    base.config.use_cache = False
    if adapter_path:
        model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=True)
    else:
        config = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, config)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    return model


def build_trainer(adapter_paths, args, tokenizer):
    agents = [make_agent(path) for path in adapter_paths]
    config = MAGRPOConfig(
        num_agents=2, num_train_epochs=1,
        num_generations=args.group_size, num_turns=1,
        agent_learning_rate=args.lr,
        parallel_training="none", agent_devices=["cuda:0", "cuda:0"],
        max_new_tokens=args.revision_tokens, temperature=0.7,
        top_p=0.9, top_k=50, joint_mode="aligned",
        eval_interval=0, rollout_buffer_size=1, train_batch_size=1,
        advantage_mode="mean", advantage_normalization=True,
        skip_zero_grad_steps=True, reference_kl_enabled=False,
        early_termination_threshold=None,
    )
    return MAGRPOTrainer(
        agents=agents, num_agents=2, args=config, tokenizer=tokenizer,
        reward_func=lambda *a, **kw: [0.0],
        train_dataset=Dataset.from_list([{"prompt": "unused"}]),
        wandb_config=None,
    )


def chat(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system},
         {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def sample(trainer, agent_idx, prompt, k, tokens):
    model = trainer.agents[agent_idx]
    batch = trainer._generate_completions(
        model, [{"prompt": prompt}], agent_idx=agent_idx,
        num_return_sequences=k, max_new_tokens=tokens,
        prompts_override=[prompt],
    )
    texts = batch["completions"][0]
    if len(texts) != k:
        raise RuntimeError(f"Expected {k} generations, got {len(texts)}")
    return batch, texts


def node(trainer, agent_idx, turn, completion_batch, rewards):
    if len(completion_batch["completions"][0]) != len(rewards):
        raise ValueError("Group reward count mismatch")
    if not all(float("-inf") < x < float("inf") for x in rewards):
        raise ValueError(f"Nonfinite rewards {rewards}")
    trainer.env_step += len(rewards)
    return NodeSample(
        agent_idx=agent_idx, turn_idx=turn,
        completions_data=trainer._pack_completions_for_buffer(completion_batch),
        returns=list(map(float, rewards)),
        node_mean_reward=sum(rewards) / len(rewards),
        node_mean_return=sum(rewards) / len(rewards),
        node_env_step=trainer.env_step,
    )


def correct(text, ref):
    return float(check(text, ref) == "correct")


def verdict(text):
    import re
    m = re.search(r"(?im)^\s*(?:\*\*)?verdict:\s*(correct|incorrect|uncertain)\b", text)
    return m.group(1).lower() if m else "unparseable"


def adapter_fingerprint(model):
    """Hash trainable adapter tensors to independently verify weight changes."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        digest.update(name.encode())
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def update(trainer, agent_idx, samples, label, log):
    varied = sum(len({round(v, 6) for v in s.returns}) > 1 for s in samples)
    changed = False
    if varied:
        before = adapter_fingerprint(trainer.agents[agent_idx])
        trainer._update_from_samples(agent_idx, samples)
        changed = before != adapter_fingerprint(trainer.agents[agent_idx])
        if not changed:
            raise RuntimeError(
                f"{label}: reward varied, but the trainable adapter weights did not change"
            )
    log["updates"].append({
        "phase": label, "agent_idx": agent_idx,
        "groups": len(samples), "varied_groups": varied,
        "parameters_changed": changed,
        "mean_reward": (
            sum(s.node_mean_reward for s in samples) / len(samples)
            if samples else None
        ),
    })
    print(f"{label}: groups={len(samples)} reward_variation={varied} "
          f"parameters_changed={changed}", flush=True)


def judge_phase(trainer, tokenizer, entries, refs, args, rng, cycle, log):
    """Freeze Solver; optimize Judge feedback by downstream task improvement."""
    archive = historical_partners(args.output, cycle) if args.mode == "partner" else []
    log["partner_archive"] = [str(path) for path in archive]
    rows = entries[:args.questions_per_phase]
    for n, row in enumerate(rows, 1):
        q = row["question"]
        ref = refs[row["id"]]
        partner = choose_partner(args.mode, archive, rng)
        with solver_partner(trainer.agents[0], partner):
            solver_prompt = chat(tokenizer, SOLVER_SYSTEM, q)
            _, drafts = sample(trainer, 0, solver_prompt, 1, args.initial_tokens)
            draft = drafts[0]
            c0 = correct(draft, ref)
            jp = chat(tokenizer, JUDGE_SYSTEM,
                      "Problem:\n" + q + "\n\nAttempted solution:\n" + draft)
            judge_batch, feedbacks = sample(trainer, 1, jp, args.group_size, args.judge_tokens)
            rewards = []
            rows_log = []
            for fb in feedbacks:
                revision_prompt = chat(
                    tokenizer, SOLVER_SYSTEM,
                    "Problem:\n" + q + "\n\nOriginal attempt:\n" + draft
                    + "\n\nJudge feedback:\n" + fb
                    + "\n\nRevise the solution after checking the critique."
                )
                _, revisions = sample(trainer, 0, revision_prompt, 1, args.revision_tokens)
                c1 = correct(revisions[0], ref)
                v = verdict(fb)
                vgood = float(
                    (v == "correct" and c0 == 1.0)
                    or (v == "incorrect" and c0 == 0.0)
                )
                reward = 0.5 * vgood + 0.5 * (c1 - c0)
                rewards.append(reward)
                rows_log.append({"verdict": v, "c0": c0, "c1": c1, "reward": reward})
        sample_node = node(trainer, 1, 1, judge_batch, rewards)
        update(trainer, 1, [sample_node], "judge", log)
        log["rollouts"].append({
            "cycle": cycle, "phase": "judge", "id": row["id"],
            "early_solver_partner": partner is not None, "c0": c0,
            "solver_partner_kind": "historical" if partner is not None else "current",
            "solver_partner_checkpoint": str(
                partner if partner is not None
                else args.output / f"cycle_{cycle - 1:02d}" / "solver"
            ),
            "partner_history_available": bool(archive),
            "candidates": rows_log,
        })
        print(f"Cycle {cycle} Judge {n}/{len(rows)} id={row['id']}", flush=True)


def solver_phase(trainer, tokenizer, entries, refs, args, cycle, log):
    """Freeze Judge; optimize both initial and revised Solver policies."""
    rows = entries[:args.questions_per_phase]
    for n, row in enumerate(rows, 1):
        q, ref = row["question"], refs[row["id"]]
        sp = chat(tokenizer, SOLVER_SYSTEM, q)
        first_batch, drafts = sample(trainer, 0, sp, args.group_size, args.initial_tokens)
        first_returns = []
        reviser_nodes = []
        traces = []
        for draft in drafts:
            c0 = correct(draft, ref)
            jp = chat(tokenizer, JUDGE_SYSTEM,
                      "Problem:\n" + q + "\n\nAttempted solution:\n" + draft)
            _, feedbacks = sample(trainer, 1, jp, 1, args.judge_tokens)
            rp = chat(
                tokenizer, SOLVER_SYSTEM,
                "Problem:\n" + q + "\n\nOriginal attempt:\n" + draft
                + "\n\nJudge feedback:\n" + feedbacks[0]
                + "\n\nRevise the solution after checking the critique."
            )
            revision_batch, revision_texts = sample(
                trainer, 0, rp, args.group_size, args.revision_tokens
            )
            c1s = [correct(x, ref) for x in revision_texts]
            revise_returns = [c1 + 0.25 * (c1 - c0) for c1 in c1s]
            reviser_nodes.append(node(trainer, 0, 2, revision_batch, revise_returns))
            first_returns.append(0.25 * c0 + 0.75 * (sum(c1s) / len(c1s)))
            traces.append({
                "initial_correct": c0, "revised_correct": c1s,
                "verdict": verdict(feedbacks[0]),
            })
        initial_node = node(trainer, 0, 0, first_batch, first_returns)
        update(trainer, 0, reviser_nodes + [initial_node], "solver", log)
        log["rollouts"].append({
            "cycle": cycle, "phase": "solver", "id": row["id"],
            "candidates": traces,
        })
        print(f"Cycle {cycle} Solver {n}/{len(rows)} id={row['id']}", flush=True)


def save_cycle(trainer, output, cycle, mode, log):
    checkpoint = output / f"cycle_{cycle:02d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    trainer.agents[0].save_pretrained(checkpoint / "solver")
    trainer.agents[1].save_pretrained(checkpoint / "judge")
    torch.save({
        "optimizers": [x.state_dict() for x in trainer.optimizers],
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, checkpoint / "trainer_state.pt")
    (checkpoint / "metrics.json").write_text(json.dumps(log, indent=2) + "\n")
    temp = output / "run_state.json.tmp"
    temp.write_text(json.dumps({
        "mode": mode, "completed_cycles": cycle,
        "checkpoint": str(checkpoint),
        "comlrl_source_commit": "27f309ede",
        "partner_sampling_policy": PARTNER_POLICY,
    }, indent=2) + "\n")
    temp.replace(output / "run_state.json")
    print(f"Saved {checkpoint}", flush=True)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a GPU compute node via sbatch")
    questions = read_rows(args.data_dir / "train_questions.jsonl")
    questions = [row for row in questions if row["level"] in args.train_levels]
    answers = read_rows(args.data_dir / "train_answer_key.jsonl")
    refs = {x["id"]: parse_latex(x["gold"]) for x in answers}
    if len(refs) != len(answers) or any(not x for x in refs.values()):
        raise ValueError("Invalid training answer key")
    if len(questions) < args.questions_per_phase or len({r["id"] for r in questions}) != len(questions):
        raise ValueError("Not enough unique training questions")
    if any(x["id"] not in refs for x in questions):
        raise ValueError("Missing gold answer")
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "run_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    if state and state["mode"] != args.mode:
        raise ValueError("Cannot resume with a different mode")
    if (state and args.mode == "partner"
            and state.get("partner_sampling_policy") != PARTNER_POLICY):
        raise ValueError(
            "Legacy partner run used base-model sampling; start a new output directory"
        )
    start_cycle = int(state["completed_cycles"]) + 1 if state else 1
    adapter_paths = (
        [Path(state["checkpoint"]) / "solver",
         Path(state["checkpoint"]) / "judge"]
        if state else [None, None]
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    trainer = build_trainer(adapter_paths, args, tokenizer)

    if state:
        ckpt = torch.load(
            Path(state["checkpoint"]) / "trainer_state.pt",
            map_location="cpu", weights_only=False,
        )
        for optimizer, saved in zip(trainer.optimizers, ckpt["optimizers"]):
            optimizer.load_state_dict(saved)
        random.setstate(ckpt["python_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    else:
        save_cycle(trainer, args.output, 0, args.mode, {"updates": [], "rollouts": []})

    if start_cycle > args.cycles:
        print("Already complete", flush=True)
        return
    # Deterministic independent RNG per cycle, including after resume.
    for cycle in range(start_cycle, args.cycles + 1):
        rng = random.Random(args.seed + cycle)
        offset = ((cycle - 1) * args.questions_per_phase) % len(questions)
        batch = (questions[offset:] + questions[:offset])[:args.questions_per_phase]
        log = {"updates": [], "rollouts": [], "cycle": cycle, "mode": args.mode}
        judge_phase(trainer, tokenizer, batch, refs, args, rng, cycle, log)
        solver_phase(trainer, tokenizer, batch, refs, args, cycle, log)
        save_cycle(trainer, args.output, cycle, args.mode, log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "train"])
    p.add_argument("--data-dir", type=Path, default=Path("data/math_rsi_train"))
    p.add_argument("--output", type=Path, default=Path("results/magrpo_standard"))
    p.add_argument("--mode", choices=["standard", "partner"], default="standard")
    p.add_argument("--per-level", type=int, default=40)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--questions-per-phase", type=int, default=8)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--train-levels", type=int, nargs="+", choices=(3, 4, 5),
                   default=[4, 5])
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--initial-tokens", type=int, default=512)
    p.add_argument("--judge-tokens", type=int, default=256)
    p.add_argument("--revision-tokens", type=int, default=768)
    args = p.parse_args()
    if args.group_size < 2:
        p.error("Group size must be >=2")
    if args.command == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

