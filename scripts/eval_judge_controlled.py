"""Generate Plan B base drafts or evaluate one Judge with a fixed base revision Solver."""
import argparse
import re
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from eval_sequential import JUDGE_SYSTEM, SOLVER_SYSTEM, generate
from prepare_judge_balanced import (BASE_REV, MODEL, OUT, digest, fingerprint, json_read, load_bank,
    load_pool, perturb, publish, revision_score, score, sha, stopping_point, writer)

CHECKPOINTS = {"base": None, **{c: f"results/magrpo_{c}_full_v1/cycle_20/judge" for c in ("standard","partner")}}
VERDICT = re.compile(r"(?:\*\*)?verdict(?:\*\*)?\s*:(?:\*\*)?\s*(?:\*\*)?(correct|incorrect|uncertain)(?:\*\*)?[.!]?", re.I)


def verdict(response):
    if response["truncated"]:
        return "truncated"
    lines = response["text"].strip().splitlines()
    if not lines:
        return "missing"
    header = re.split(r"\s+(?=(?:\*\*)?feedback(?:\*\*)?:)", lines[0], maxsplit=1, flags=re.I)[0]
    m = VERDICT.fullmatch(header.strip())
    if not m:
        return "malformed" if re.search(r"\bverdict\b",response["text"],re.I) else "missing"
    if any(re.match(r"\s*(?:\*\*)?verdict\b",line,re.I) for line in lines[1:]):
        return "malformed"
    return m[1].lower()


def judge_prompt(question, text):
    return f"Problem:\n{question}\n\nAttempted solution:\n{text}"


def revision_prompt(question, text, feedback):
    return (f"Problem:\n{question}\n\nOriginal attempt:\n{text}\n\nJudge feedback:\n{feedback}"
            "\n\nRevise the solution after checking the critique.")


def models(root, condition):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required")
    tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=BASE_REV,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL,revision=BASE_REV,local_files_only=True,
                                                 dtype=torch.bfloat16).to("cuda")
    if checkpoint := CHECKPOINTS[condition]:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model,str(root/checkpoint),adapter_name="judge",is_trainable=False)
    return model.eval(), tokenizer


def assert_adapter(model, enabled):
    status = model.get_model_status()
    if status.enabled is not enabled or status.active_adapters != ["judge"] or status.merged_adapters:
        raise RuntimeError(f"Unexpected Judge LoRA state: {status}")


def judge_and_revise(model, tokenizer, adapted, question, draft, generate_fn=generate):
    prompt = judge_prompt(question,draft)
    if adapted:
        assert_adapter(model,True)
    judgment = generate_fn(model,tokenizer,JUDGE_SYSTEM,prompt,512)
    revision = revision_prompt(question,draft,judgment["text"])
    with model.disable_adapter() if adapted else nullcontext():
        if adapted:
            assert_adapter(model,False)
        revised = generate_fn(model,tokenizer,SOLVER_SYSTEM,revision,1536)
    if adapted:
        assert_adapter(model,True)
    return dict(judge=judgment, verdict=verdict(judgment), revision=revised,
                judge_prompt_sha256=digest(prompt), revision_prompt_sha256=digest(revision))


def run_config(root, condition, pool_sha, bank_sha):
    adapter = CHECKPOINTS[condition]
    weights = {}
    if adapter:
        d = root / adapter
        cfg = json_read(d/"adapter_config.json")
        if (cfg["base_model_name_or_path"] != MODEL or cfg["peft_type"] != "LORA"
                or cfg["bias"] != "none" or cfg.get("modules_to_save")):
            raise ValueError("Adapter cannot guarantee an unmodified base Solver")
        weights = {n:sha(d/n) for n in ("adapter_config.json","adapter_model.safetensors")}
    return dict(condition=condition, checkpoint=adapter, adapter_sha256=weights, model=MODEL,
                base_revision=BASE_REV, pool_sha256=pool_sha, bank_sha256=bank_sha,
                solver_adapter=None, judge_system=JUDGE_SYSTEM, solver_system=SOLVER_SYSTEM,
                draft_tokens=1536, judge_tokens=512, revision_tokens=1536, thinking=False, sampling=False,
                code={n:sha(Path(__file__).with_name(n)) for n in ("eval_judge_controlled.py",
                      "prepare_judge_balanced.py","eval_sequential.py","final_eval_scorer.py")},
                packages={p:version(p) for p in ("peft","torch","transformers","math-verify","sympy")})


def bind(path, config):
    if path.exists():
        if json_read(path) != config:
            raise ValueError(f"Changed configuration for {path}")
    else:
        publish(path,config)


def resume_record(directory, key, config_id):
    path = directory/(key+".json")
    if path.exists():
        row = json_read(path)
        if row["id"] != key or row["config_sha256"] != config_id:
            raise ValueError(f"Stale record {path}")
        return row
    return None


def drafts(root, pool_sha):
    qs = load_pool(root,pool_sha)
    directory = root/OUT/"drafts"
    with writer(directory):
        config = run_config(root,"base",pool_sha,None)
        bind(directory/"config.json",config)
        config_id = fingerprint(config)
        model, records, eligible = None, [], 0
        for q in qs:
            row = resume_record(directory,q["id"],config_id)
            if row is None:
                if model is None:
                    model, tok = models(root,"base")
                g = generate(model,tok,SOLVER_SYSTEM,q["question"],1536)
                ev = score(q,g)
                row = dict(id=q["id"], question=q, generation=g, evidence=asdict(ev),
                           raw_sha256=fingerprint(g), config_sha256=config_id)
                publish(directory/(q["id"]+".json"),row)
            g = row["generation"]
            ev = score(q,g)
            if (row["question"] != q or row["raw_sha256"] != fingerprint(g) or row["evidence"] != asdict(ev)):
                raise ValueError(f"Changed immutable draft {q['id']}")
            eligible += bool(perturb(q,g,ev))
            records.append(row)
            print(f"Drafts {len(records)}; eligible pairs {eligible}",flush=True)
            if stopping_point(len(records),eligible,len(qs)):
                break
        bind(directory/"complete.json",dict(n=len(records),pool_sha256=pool_sha,records_sha256=fingerprint(records)))


def evaluate(root, condition, pool_sha):
    items, bank_sha = load_bank(root,pool_sha)
    directory = root/OUT/condition
    with writer(directory):
        config = run_config(root,condition,pool_sha,bank_sha)
        bind(directory/"config.json",config)
        config_id = fingerprint(config)
        model, records = None, []
        for x in items:
            row = resume_record(directory,x["id"],config_id)
            if row is None:
                if model is None:
                    model, tok = models(root,condition)
                outputs = judge_and_revise(model,tok,bool(CHECKPOINTS[condition]),x["question"],x["text"])
                row = dict(id=x["id"],question_id=x["question_id"],initial=x["initial"],condition=condition,
                           checkpoint=CHECKPOINTS[condition],draft_sha256=x["draft_sha256"],bank_sha256=bank_sha,
                           config_sha256=config_id, evidence=asdict(revision_score(x,outputs["revision"])),**outputs)
                publish(directory/(x["id"]+".json"),row)
            records.append(row)
            print(f"{condition}: {len(records)}/{len(items)}",flush=True)
        bind(directory/"complete.json",dict(n=len(items),bank_sha256=bank_sha,records_sha256=fingerprint(records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["drafts","evaluate"])
    p.add_argument("--condition",choices=CHECKPOINTS)
    p.add_argument("--pool-sha",required=True)
    a = p.parse_args()
    if a.command == "drafts" and a.condition is None:
        drafts(Path("."),a.pool_sha)
    elif a.command == "evaluate" and a.condition:
        evaluate(Path("."),a.condition,a.pool_sha)
    else:
        p.error("--condition is required only for evaluate")
