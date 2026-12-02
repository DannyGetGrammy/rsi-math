# Plan A frozen Level 5 evaluation

This experiment measures a subject shift from the RSI training bank. The held-out status is relative to the RSI datasets. Foundation-model pretraining exposure is unknown.

The official test parquet at revision 0530c78699ea5e8eb5530600900e1f328b48acad has 538 Level 5 rows in the target subjects. Screening excluded 28 visual/empty prompts and 15 absent, multiple-box or unparseable references. The eligible pools contained 262 Intermediate Algebra, 121 Precalculus and 112 Counting & Probability questions. A Python random generator seeded with 2031 selected 20 per subject and shuffled the combined order before inference. The manifest records source row offsets, normalized question hashes, exclusions and file digests. Its SHA-256 is 11d116442474c3794cb323704aa9352b9c62c6358e09d9d0ff9b8e7f7bf2c50a.

From the DeltaAI experiment directory, the following CPU commands validate the existing freeze and score the three completed raw files. Preparation uses the same script without the validation option and refuses an existing destination.

~~~bash
python scripts/prepare_hard_math_eval.py --validate
python scripts/rescore_hard_eval.py
~~~

Each Slurm job runs the existing eval_sequential.sbatch with the same questions and generator settings. The base condition uses the cached Qwen/Qwen3-4B model. The two trained conditions use both role adapters from their respective cycle_20 directories. To resume an interrupted condition, first verify its job has stopped, then resubmit its original command with the same output and checkpoint. The runner checks the saved config and skips complete question IDs.

Scoring uses v2 on isolated final answers. Ordered coordinates can parse as intervals, a column vector can be written as a tuple, and the LaTeX parser can fold symbol case. The hard-test wrapper sends uncertain representation comparisons to review and retains the extracted text and offsets. These cases count as unparseable in accuracy. The review queue also records truncation, missing final answers and verification failures.

Each per-condition summary gives counts, denominators and percentages overall and by subject. Solver accuracy includes every question. Transition rates use questions with the specified initial status. Judge verdict accuracy uses binary verdicts on parsed initial answers and includes a coverage metric. False alarms use all confirmed correct initials and detection recall uses all confirmed incorrect initials, including those with an uncertain verdict in the denominator. A zero denominator yields a null percentage. The comparison CSV contains the full paired 3-by-3 status table for every condition pair, subject and Solver arm, aligned by question ID.
