# Historical Solver partner sampling

Judge training chooses one Solver per question/group: 75% current Solver,
25% uniformly sampled earlier saved Solver adapters. The selected Solver
generates both the initial draft and every feedback-conditioned revision.
Only the Judge is updated in this phase. Solver training always updates the
current Solver with the current Judge, as before. Rewards and budgets are unchanged.

At the start of cycle N, the current Solver is cycle N-1. Eligible historical
adapters are cycle_00 through cycle_(N-2), from this run's own output directory.
cycle_00 is the saved initial adapter. Cycle 1 has no older version and uses
the current Solver. A missing historical adapter is an error, not a silent
fallback to the base model. Sampling is Bernoulli per group, so short runs
need not have exactly 25% historical groups.

The active adapter's tensor values are temporarily replaced, then restored in
a finally block. Parameter objects and optimizer states are preserved; no extra
base model is loaded. Historical parameters are frozen during generation.
Each Judge rollout records solver_partner_kind and solver_partner_checkpoint;
each cycle records partner_archive. Resume uses the same per-cycle sampling RNG.
Old Partner outputs without historical_solver_v1 metadata cannot be resumed.
Existing Standard checkpoints remain compatible.

## Validation before cluster submission

Run in the existing rsi-venv (requires torch, transformers, peft, safetensors):

```bash
python -m unittest discover -s tests -p test_partner_sampling.py -v
```

Tests cover the history pool, sampling distribution and determinism, real tiny
Qwen2/PEFT adapter swaps, optimizer preservation, restoration on failure,
incompatible archives, and production Judge phase partner consistency. The
phase test uses generation/reward doubles; these tests do not replace a GPU
Qwen3/CoMLRL rollout. Local validation used torch 2.15.0+cpu, peft 0.22.0,
transformers 5.24.1; run the tests again in the cluster's installed versions.

## Six-cycle comparison

From /projects/bgrd/xli63/rsi-math after pulling math-pilot, activating rsi-venv,
and passing the tests above:

```bash
mkdir -p logs
sbatch --partition=ghx4 --time=02:00:00 --job-name=rsi-standard-6c \
  scripts/train_sequential_magrpo.sbatch \
  --mode standard --output results/magrpo_standard_v2 \
  --cycles 6 --questions-per-phase 4 --group-size 4 --train-levels 4 5

sbatch --partition=ghx4 --time=02:00:00 --job-name=rsi-partner-6c \
  scripts/train_sequential_magrpo.sbatch \
  --mode partner --output results/magrpo_partner_history_v1 \
  --cycles 6 --questions-per-phase 4 --group-size 4 --train-levels 4 5
```

Standard resumes cycle_01 if its run_state.json still points there. Partner
starts fresh in its own directory. Both use the existing defaults: seed 2029,
learning rate 5e-6, draft/Judge/revision token caps 512/256/768. Do not change
these between arms. Preserve both cycle_00 checkpoints to verify initialization.

With this seed and four questions per phase, historical selections first occur
in cycle 5 (cycle_02) and cycle 6 (cycle_02): 2 of the 20 history-eligible groups.
This is a small pilot comparison; a configured 25% probability is not an
empirical 25% count, and six cycles are not a complete research evaluation.
Do not adjust the seed after seeing results to force a preferred outcome.

Inspect cycle metrics for historical checkpoint paths, parameter updates,
and final run_state.json completed_cycles=6. Submission is only confirmed
when sbatch returns a job ID; neither submission nor a GPU run was performed
by the local CPU tests.
