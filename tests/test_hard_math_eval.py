"""CPU-only Plan A regressions. Synthetic records exercise the full publication path."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_hard_math_eval as freeze
import rescore_hard_eval as score
from final_eval_scorer import parse_answer
from math_pilot import write_rows


def generation(text):
    return dict(text=text, tokens=12, truncated=False)


class HardScoring(unittest.TestCase):
    def test_representative_formats(self):
        for question, gold, candidate, status in [
            ("Probability?", r"\dfrac{39}{64}", "78/128", "correct"),
            ("How many?", r"14,\!400", "14400", "correct"),
            ("Find the area.", r"\frac{16\pi}{3}", r"16\pi/3", "correct"),
            ("Find the ordered pair.", "(4,24)", "(4,24)", "correct"),
            ("Find the ordered pair.", "(4,24)", "(24,4)", "incorrect"),
            ("Find the ordered pair.", "(4,24)", r"\{4,24\}", "unparseable"),
            ("Find all solutions.", "3, 11, 33", r"\{33,11,3\}", "correct"),
            ("Find all solutions.", "3, 11, 33", r"\{3,11\}", "incorrect"),
            ("Find all values.", r"(-\infty,4)", r"(-\infty,4]", "incorrect"),
            ("Find the vector.", r"\begin{pmatrix}-4\\-3\end{pmatrix}",
             r"\begin{pmatrix}-4\\-3\end{pmatrix}", "correct"),
            ("Find the vector.", r"\begin{pmatrix}-4\\-3\end{pmatrix}",
             r"(-4,-3)", "unparseable"),
            ("Use the circumradius R.", "3R^2", "3r^2", "unparseable"),
            ("Compute.", "3", r"3} \text{or} \boxed{4", "unparseable"),
        ]:
            with self.subTest(gold=gold, candidate=candidate):
                reply = generation(r"Step: \boxed{0}." + "\nFinal Answer: " + r"\boxed{" + candidate + "}")
                ev = score.evaluate_response(reply, question, gold, parse_answer(gold))
                self.assertEqual(ev.status, status, ev)

    def test_filtering_and_seed(self):
        source = [dict(problem=f"{s} {i}", level="Level 5", type=s, solution=r"\boxed{1}")
                  for i in range(20) for s in freeze.SUBJECTS]
        template = source[0]
        extra = [dict(template, problem="See the figure below."),
                 dict(template, problem="Over \n lap"),
                 dict(template, problem="No boxed reference", solution="1"),
                 template, dict(template, level="Level 4")]
        excluded = {freeze.content_hash("Overlap")}
        selected, counts, rejected = freeze.select(source + extra, excluded)
        self.assertEqual(counts, {s: 20 for s in freeze.SUBJECTS})
        self.assertEqual(len(selected), 60)
        self.assertEqual({x["reason"] for x in rejected}, {
            "empty_or_visual", "historical_content_overlap", "ambiguous_or_unparseable_reference",
            "duplicate_content"})
        self.assertEqual(selected, freeze.select(source, excluded)[0])
        with self.assertRaisesRegex(ValueError, "Insufficient eligible"):
            freeze.select(source[:-1], excluded)

    def test_category_metrics(self):
        def row(initial, revised, verdict):
            statuses = dict(initial=initial, revised=revised, self_revised=initial)
            return dict(judge_verdict=verdict, **{a: dict(status=s, evidence={"reason": "truncated"})
                                                 for a, s in statuses.items()})
        m = score.metrics([row("correct", "incorrect", "incorrect"), row("incorrect", "correct", "uncertain"),
                           row("incorrect", "correct", "incorrect"), row("unparseable", "correct", "correct")])
        self.assertEqual(m["judge"]["verdict_accuracy"], score.rate(1, 2))
        self.assertEqual(m["judge"]["false_alarm_rate"], score.rate(1, 1))
        self.assertEqual(m["judge"]["error_detection_recall"], score.rate(1, 2))
        self.assertEqual(m["revised"]["incorrect_to_correct"], score.rate(2, 2))
        self.assertEqual(m["revised"]["unparseable_to_correct"], score.rate(1, 1))

    def test_io_and_matched_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / freeze.DEST
            directory.mkdir(parents=True)
            for name in freeze.HISTORY:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                write_rows(path, [dict(question="Historical")])
            qs, keys, entries = [], [], []
            for i in range(60):
                text = f"Problem {i}"
                h = freeze.content_hash(text)
                key = "math-hard-test-" + h[:16]
                qs.append(dict(id=key, question=text, level=5, subject=freeze.SUBJECTS[i % 3]))
                keys.append(dict(id=key, gold="2"))
                entries.append(dict(id=key, content_sha256=h, source_row=i))
            write_rows(directory / "questions.jsonl", qs)
            write_rows(directory / "answer_key.jsonl", keys)
            manifest = dict(dataset=freeze.DATASET, revision=freeze.REVISION, seed=freeze.SEED, split="test",
                            file=freeze.TEST_FILE, file_sha256={p.name: freeze.sha(p) for p in directory.iterdir()},
                            category_counts={s: 20 for s in freeze.SUBJECTS}, selected=entries,
                            exclusion_banks=freeze.history(root)[1])
            mp = directory / "manifest.json"
            mp.write_text(json.dumps(manifest))
            for cond, checkpoint in score.CHECKPOINTS.items():
                base = root / "results" / f"eval_hard_{cond}"
                raw = [dict(id=q["id"], level=5, judge=generation("Verdict: correct"),
                            **{a: generation(r"Final Answer: \boxed{2}") for a in score.ARMS}) for q in qs]
                if cond == "partner":
                    raw[0]["initial"] = generation("No final answer.")
                    raw.reverse()
                write_rows(base.with_suffix(".jsonl"), raw)
                base.with_suffix(".config.json").write_text(json.dumps(dict(model=score.MODEL, checkpoint=checkpoint,
                    initial_tokens=1536, revision_tokens=1536, judge_tokens=512, eval_dir=str(freeze.DEST))))
            out = root / "results/eval_hard_scored"
            with patch.object(score, "MANIFEST_SHA", freeze.sha(mp)):
                score.run(root)
                with self.assertRaises(FileExistsError):
                    score.run(root)
            with (out / "comparison_summary.csv").open() as f:
                match = next(r for r in csv.DictReader(f) if [r[k] for k in
                    ("group","arm","condition_a","condition_b","status_a","status_b")] ==
                    ["overall","initial","base","partner","correct","unparseable"])
                self.assertEqual(int(match["count"]), 1)
            self.assertEqual(len(freeze.read_rows(out / "scoring_review.jsonl")), 1)
            with self.assertRaises(FileExistsError):
                with freeze.new_directory(directory):
                    self.fail("overwrite")
            path = root / "results/eval_hard_partner.jsonl"
            for bad in (raw[:-1], raw[:-1] + [raw[0]], raw[:-1] + [dict(raw[-1], id="foreign")]):
                write_rows(path, bad)
                with self.assertRaisesRegex(ValueError, "60 unique"):
                    score.raw_records(root, "partner", {q["id"] for q in qs})
            write_rows(directory / "answer_key.jsonl", [dict(keys[0], gold="99"), *keys[1:]])
            with self.assertRaisesRegex(ValueError, "checksum"):
                freeze.validate(directory, root)
