# Plan B controlled Judge evaluation

The primary endpoint compares three Judges on 30 matched questions, each with one naturally generated correct final answer and one controlled final-answer error. This diagnostic measures behavior under a 50/50 constructed label distribution. The tags describe verified final-answer correctness. A correct final answer does not certify every line of a proof. Foundation-model pretraining exposure is unknown.

## Sampling and audit

The pool contains 1,597 official MATH test questions across seven subjects at Levels 4 and 5. The source revision is 0530c78699ea5e8eb5530600900e1f328b48acad. The Plan B pool manifest SHA-256 is d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8. Its normalized content hashes exclude the training, pilot, original final and Plan A question banks. Screening removes visual prompts and requires a single boxed integer or simple LaTeX fraction. This restriction supports auditable value edits and limits generalization to other answer forms.

Seed 2041 shuffles candidates within subjects, shuffles the subject order and interleaves their lists. The untrained Solver processes 60 candidates, then complete batches of 20 until 30 correct editable drafts exist or the pool ends. The first 30 qualifying drafts become positives. All confidently wrong natural drafts in the generated prefix form a separate, wrong-only subset. Other correct, truncated and ambiguous drafts remain in the audit. Neither trained Judge participates in selection. Inadequate natural-error counts support descriptive reporting only.

Every revision uses Scorer v2 directly, so an equivalent algebraic expression can receive credit. Draft selection adds an independent check of the entire extracted numeric literal. A conservative cross-check requires exact rational agreement or disagreement for automatic labels. Plain finite decimals can be checked exactly. Unsupported representations go to review. A hash of the question selects a reproducible integer, sign, numerator or denominator edit within the extracted span. An edit qualifies only when v2 and exact comparison confirm a different answer. The draft outside the edit is identical. The unchanged reasoning can reveal the discrepancy. The resulting negative is tagged controlled_final_answer_error. No claim of internally consistent flawed reasoning is made.

The CPU freeze replays generation order, stopping rule, draft scores, edits and counts. It writes primary.jsonl, natural.jsonl, audit.jsonl and manifest.json under data/math_rsi_judge_balanced/frozen. Each Judge replays the freeze before reading the identical shuffled primary list, followed by the same natural subset. Hashes cover the pool, drafts, benchmark, configurations and results. The GPU stage commits one immutable JSON file per completed item with a single writer lock. A successful receipt fingerprints the ordered set. Interrupted jobs can resume with the original arguments. A failed dependency requires diagnosis before any new submission.

## Models and execution

Base weights and tokenizer use the cached Qwen/Qwen3-4B snapshot 1cfa9a7208912126459214e8b04321603b3df60c. All stages use the existing chat template, greedy decoding and disabled thinking. Budgets are 1536 for the initial Solver draft, 512 for the Judge and 1536 for the revision. The Judge prompt contains only the problem and the draft. The revision prompt adds the verbatim Judge response. Gold, labels, edit metadata and condition names stay out of both prompts.

Only the selected cycle-20 Judge LoRA is loaded. Both adapters specify no saved bias or extra modules. At runtime the trained Judge requires an enabled, unmerged adapter named judge. Revision generation runs inside PEFT disable_adapter(), checks that the adapter layers are disabled and verifies restoration afterwards. A CPU test with nonzero LoRA weights checks that the Judge output changes, the revision uses the original base output and the adapter is restored. No trained Solver adapter is loaded. This protocol evaluates guided revisions only.

DeltaAI rejects GPU-free Slurm requests. The first batch job runs base draft generation, ends that Python process, then runs the CPU freeze with CUDA devices hidden in the same allocation. The three GPU Judge jobs depend on successful completion of that whole job. Each condition records full generations, counts, truncation flags, verdict, revision evidence and input hashes in results/eval_judge_controlled/{base,standard,partner}/. The cached MATH pilot, untrained-pair and final generations belong to excluded question banks. The existing dev200 and smoke runs use GSM8K. Original base generations and their receipts are in results/eval_judge_controlled/drafts/.

After all three conditions complete, run from the original experiment directory:

~~~bash
python scripts/score_judge_controlled.py
~~~

The analysis directory contains base.json, standard.json, partner.json, matched.json, baselines.json and manifest.json. Reports separate primary and natural samples, subjects and edit families. Edit-family summaries include the matched positive draft. Confusion matrix percentages use the full group size. Recall and specificity include abstentions in their true-class denominators. Overall accuracy uses all drafts. Binary accuracy uses only explicit correct/incorrect decisions. Truncated, missing, malformed and uncertain verdicts have separate counts. Precision uses flagged drafts. Balanced accuracy averages full-denominator sensitivity and specificity. Undefined rates are null.

Revision transitions include unparseable outputs and use the initial-status denominator. The primary pair table counts verdicts on the two members together. Matched comparisons report percentage-point differences and percentile intervals from 2,000 paired resamples of question IDs with seed 2041. Both drafts and both conditions travel together in every primary resample. Intervals are descriptive. The natural subset cannot estimate a false alarm rate. Examples show the full critiques and revisions for inspection. A detection followed by correction, or a false alarm followed by harm, is an observed sequence. Determining whether the critique is mathematically useful requires reading it; comparison against a separately generated self-revision is outside this run.

## DeltaAI submission record

On 2026-12-01 at 19:16 CST, Slurm reported the following jobs in the bgrd-dtai-gh account on ghx4. Each requests one GH200 and eight hours. The working directory is /projects/bgrd/xli63/rsi-math.

| ID | Job | State at verification | Dependency |
|---|---|---|---|
| 3710220 | rsi-judge-drafts | PENDING (Priority) | none |
| 3710221 | rsi-judge-base | PENDING (Dependency) | afterok:3710220 |
| 3710222 | rsi-judge-standard | PENDING (Dependency) | afterok:3710220 |
| 3710223 | rsi-judge-partner | PENDING (Dependency) | afterok:3710220 |

### Submission commands executed

~~~bash
cd /projects/bgrd/xli63/rsi-math
sbatch --parsable scripts/judge_drafts.sbatch d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
sbatch --parsable --job-name=rsi-judge-base --dependency=afterok:3710220 scripts/judge_controlled.sbatch base d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
sbatch --parsable --job-name=rsi-judge-standard --dependency=afterok:3710220 scripts/judge_controlled.sbatch standard d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
sbatch --parsable --job-name=rsi-judge-partner --dependency=afterok:3710220 scripts/judge_controlled.sbatch partner d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
squeue -j 3710220,3710221,3710222,3710223,3709980,3709981,3709983 -o '%i %j %T %E %R'
for job in 3710220 3710221 3710222 3710223; do scontrol show job -o "$job"; done
~~~

The four sbatch commands returned the IDs above in order. The queue had no preceding Plan B job and the output directories were absent before submission. The existing Plan A IDs were all still pending. Slurm reported the same pool digest on all four submission command lines and one requested GPU per job. Logs are logs/rsi-judge-drafts-3710220.{out,err} and logs/rsi-judge-{3710221,3710222,3710223}.{out,err}.

### Preflight commands and outcomes

In the development checkout, the following CPU test command passed 40 tests and 64 subtests.

~~~bash
module load python/miniforge3_pytorch/2.10.0 && source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate && export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' && python -m pytest -q tests
~~~

This CPU replay recreated the candidate and manifest files byte for byte from the pinned parquet, validated the Plan A bank and verified zero historical overlap.

~~~bash
module load python/miniforge3_pytorch/2.10.0 && source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate && export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' && PYTHONPATH=scripts python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from prepare_hard_math_eval import HISTORY, DEST, validate
from prepare_judge_balanced import POOL, prepare, sha, load_pool, content_hash, read_rows
root = Path("/projects/bgrd/xli63/rsi-math")
validate(root / DEST, root)
with TemporaryDirectory() as tmp:
    replay = Path(tmp)
    for name in (*HISTORY, str(DEST / "questions.jsonl")):
        dest = replay / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(root / name)
    prepare(replay)
    for name in ("manifest.json", "candidates.jsonl"):
        assert sha(replay / POOL / name) == sha(root / POOL / name)
qs = load_pool(root, sha(root / POOL / "manifest.json"))
hashes = {r["content_sha256"] for r in qs}
for name in ("data/smoke_questions.jsonl", "results/baseline_dev200.jsonl"):
    assert not hashes.intersection(content_hash(r["question"]) for r in read_rows(root / name))
print("Verified source replay, historical exclusions, GSM8K exclusions and Plan A integrity:", len(qs))
PY
~~~

In the experiment directory, both scripts passed bash syntax checks and the GPU requests passed Slurm validation. The CPU-only test request returned the cluster error `Jobs requesting no GPU resources cannot be submitted on DeltaAI.`

~~~bash
bash -n scripts/judge_drafts.sbatch
bash -n scripts/judge_controlled.sbatch
sbatch --test-only -A bgrd-dtai-gh -p ghx4 -N 1 -n 1 -c 1 --mem=4G -t 00:20:00 --wrap=true
sbatch --test-only scripts/judge_drafts.sbatch d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
sbatch --test-only --job-name=rsi-judge-standard scripts/judge_controlled.sbatch standard d3dbb48307652bb0aec95f550d89b7ef3319376afa7089e05a716dc08cb584b8
~~~

### Post-run CPU analysis

After all three Judge completion receipts exist, run the following once to publish results under results/eval_judge_controlled/analysis.

~~~bash
cd /projects/bgrd/xli63/rsi-math
module load python/miniforge3_pytorch/2.10.0
source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate
CUDA_VISIBLE_DEVICES="" python scripts/score_judge_controlled.py
~~~
