# Frozen MATH evaluation scoring audit

The three conditions each contain the same 15 Level 4 and 25 Level 5 questions. The CPU audit scored 360 cached Solver responses. The Solver produced an initial answer, the Judge critiqued it without the reference, and the Solver separately produced a critique-guided revision and an independent self-revision.

## Extraction and verification

The historical final evaluation called math_pilot_recover.check. Its final_box starts at the last boxed command and requires the entire remaining suffix to match END_CHARS. An external unit fails that test, as does the closing brace of an outer box. Its brace counter also counts escaped literal braces. The other historical rule, math_pilot.score_answer, requires a line matching FINAL_LABEL before calling last_box. It misses headings with a checkmark and sentence-form conclusions. It understands escaped braces but places no terminal-answer check on the last box in the section.

V2 selects an explicit final heading, a supported affirmative conclusion introducing the terminal answer, or a standalone boxed response. It requires the selected section to end after the answer, matched math delimiters, and permitted unit or punctuation. It checks balanced braces and accepts an inner box when it occupies the entire enclosing box or its terminal equality RHS. Competing boxes, truncations and ambiguous suffixes go to the review file. Extraction has no access to the reference. Each scored response includes the selection method, exact half-open character offsets into its original text, extracted LaTeX, trailing unit and decision reason.

Math-Verify parses the isolated expression with string fallback disabled. It compares the prediction with the parsed frozen reference. Known unit words can annotate the quantity. Conflicting explicit units go to review when the reference or a supported question phrase specifies the unit. The scorer does not perform unit conversions. A verification failure or timeout goes to review. The score measures final-answer equivalence and does not grade the derivation.

## Results

Solver cells show correct answers over all questions in the subset. Every remaining answer was parsed and incorrect. Judge accuracy compares a binary verdict against the **new initial** status. All 120 verdicts were evaluable. False alarms mean an incorrect verdict on a correct initial answer. Misses mean a correct verdict on an incorrect initial answer.

| Condition | Subset | Initial | Judge-guided | Self-revision | Judge accuracy | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Overall | 38/40 | 38/40 | 38/40 | 30/40 | 9 | 1 |
| Standard | Overall | 38/40 | 37/40 | 38/40 | 29/40 | 10 | 1 |
| Partner | Overall | 38/40 | 38/40 | 38/40 | 29/40 | 10 | 1 |
| Base | Level 4 | 14/15 | 14/15 | 14/15 | 13/15 | 2 | 0 |
| Standard | Level 4 | 14/15 | 14/15 | 14/15 | 13/15 | 2 | 0 |
| Partner | Level 4 | 14/15 | 14/15 | 14/15 | 13/15 | 2 | 0 |
| Base | Level 5 | 24/25 | 24/25 | 24/25 | 17/25 | 7 | 1 |
| Standard | Level 5 | 24/25 | 23/25 | 24/25 | 16/25 | 8 | 1 |
| Partner | Level 5 | 24/25 | 24/25 | 24/25 | 16/25 | 8 | 1 |

The archived initial/guided/self correct counts were 36/36/37 for Base, 35/35/35 for Standard, and 36/36/36 for Partner. V2 recovered 19 formatting failures across those nine cells. Nine ended in “square units”, three in “meters”, and seven used a nested boxed equality. Another 30 responses already scored correct in the archive and were missed by the label-based checker. All 49 disagreements are listed individually. The independently extracted results agree with the exploratory totals. The review queue is empty.

Two questions account for all shared mistakes. On math-test-cea1a168b5ca71a7 all three conditions returned −1 for two circles, whose sum is 17/8. On math-test-900ef1c763aca754 all three gave the wrong interval union. Factoring the inequality gives (x+3)(x+14)>0. The only additional mistake is Standard’s guided revision on Level 5 question math-test-10a1e572de118ebd. It changed 20 to 23 by introducing a nonzero coefficient of √6. This is the sole correct-to-incorrect transition. All incorrect-to-correct, correct-to-unparseable and unparseable-to-correct revision counts are zero for both arms at both levels.

## Reproduction

From a math-pilot checkout with the original data and results, run on CPU in the experiment environment. Use an unused output path for each run.

~~~sh
python -m pytest -q
python scripts/rescore_final_eval.py --output-dir results/eval_rescored_recheck
~~~

The audit ran with Python 3.12.9, math-verify 0.9.0, latex2sympy2-extended 1.11.0, SymPy 1.14.0 and antlr4-python3-runtime 4.13.2. The generated scoring_manifest.json fingerprints the input files and scorer sources and identifies the historical status source for each condition. The archived scored files were available for all three. The CLI checks their generation payloads against the raw records before using their labels. When an archive is absent it records that it replayed the historical strict checker.

The output directory holds three scored JSONL files and three per-condition JSON summaries. The comparison CSV reports matched historical and new metrics using the same denominator rules and transition definitions. The historical evaluator counted correct-to-unparseable in its right_to_wrong metric. The comparison reports that transition separately. The disagreements CSV includes differences among either historical checker and V2. The review JSONL includes every V2 unparseable response and its full text.
