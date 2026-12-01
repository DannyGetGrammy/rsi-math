"""Regression and integrity tests using math_verify and the public CPU entry point."""
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from final_eval_scorer import expected_unit, parse_answer, score_response, separate_unit
from rescore_final_eval import ARMS, CONDITIONS, run, summarize


class ExtractionTests(unittest.TestCase):
    def check(self, text, gold, expected, answer=None, truncated=False):
        parsed = parse_answer(gold)
        self.assertTrue(parsed, gold)
        ev = score_response(text, parsed, truncated, gold_unit=separate_unit(gold)[1])
        self.assertEqual(ev.status, expected, (text, ev))
        if answer is not None:
            self.assertEqual(ev.answer, answer)
            self.assertEqual(text[ev.start:ev.end], answer)

    def test_observed_formats(self):
        cases = [
            (r"### Final Answer: $\boxed{100}$ square units.", r"100\text{ square units}", "100"),
            (r"\boxed{11 + 9 + 0 = \boxed{20}}", "20", "20"),
            (r"**Final Answer:** $\boxed{300}$ meters.", "300", "300"),
            ("### ✅ Final Answer:\n" + r"$$\boxed{\text{Monday}}$$", r"\text{Monday}", r"\text{Monday}"),
            ("Thus, the solution is:\n\n" + r"$$\boxed{(-1, 8)}$$", "(-1,8)", "(-1, 8)"),
            ("### ✅ Final Answer:\n" + r"$$\boxed{298}$$", "298", "298"),
            ("Thus, the final answer is:\n" + r"$$\boxed{\frac{14}{3}}$$", "14/3", r"\frac{14}{3}"),
            (r"**Final Answer**: \[\boxed{\frac{\sqrt{16}}{2}}\]", "2", r"\frac{\sqrt{16}}{2}"),
            (r"__Final Answer__： \boxed{\{1,2\}}", r"\{2,1\}", r"\{1,2\}"),
            (r"Final Answer: $$a+b=1+2=\boxed{3}$$", "3", "3"),
            (r"Final Answer: $\frac{3}{2}$", "1.5", r"\frac{3}{2}"),
            ("Final Answer: 3/2", "1.5", "3/2"),
            (r"Final Answer: \boxed{x^2+2x}", "x(x+2)", "x^2+2x"),
            (r"Final Answer: \boxed{4x-5y=-50}", "4x-5y=-50", "4x-5y=-50"),
        ]
        for text, gold, answer in cases:
            with self.subTest(text=text):
                self.check(text, gold, "correct", answer)

    def test_only_the_final_answer_counts(self):
        for first, last, expected in [("20", "23", "incorrect"), ("23", "20", "correct")]:
            with self.subTest(last=last):
                self.check(r"Intermediate: \boxed{" + first + "}\n" +
                           r"### Final Answer: \boxed{" + last + "}", "20", expected, last)
        self.check(r"\boxed{\text{Tuesday}}", r"\text{Monday}", "incorrect")
        self.check(r"\boxed{(8,-1)}", "(-1,8)", "incorrect")
        self.check(r"### Final Answer: $\boxed{301}$ meters.", "300", "incorrect")

    def test_question_unit(self):
        unit = expected_unit("300", "How many meters is the swimmer from the finish line?")
        self.assertEqual(unit, "meters")
        ev = score_response(r"Final Answer: $\boxed{300}$ miles.", parse_answer("300"), gold_unit=unit)
        self.assertEqual(ev.reason, "conflicting_units")

    def test_ambiguous_and_malformed(self):
        for text in [
            r"Intermediate value: \boxed{2}", "Step 1:\n" + r"$$\boxed{2}$$",
            "Final Answer:", r"Final Answer: \boxed{2} or \boxed{3}",
            r"\boxed{3}" + "\n" + r"\boxed{2}", r"Final Answer: \boxed{2} + 1",
            r"Final Answer: \boxed{2}. But this is only an estimate.",
            r"Final Answer: \boxed{1+\boxed{2}}", r"Final Answer: \boxed{\boxed{2}+1}",
            r"Final Answer: \boxed{\boxed{1}=\boxed{2}}",
            r"Final Answer: \boxed{1+1=\boxed{2}", r"Final Answer: \boxed2",
            r"Final Answer: \boxed{\frac{2}{1}", r"Final Answer: \boxed{2}}",
            r"Final Answer: $\boxed{2}$$", r"Final Answer: \boxed{\frac{1}{}}",
            r"Final Answer: \boxed{2\text{ maybe not}}",
            r"Final Answer: \boxed{2\text{ meters}} seconds.",
            r"Final Answer: \boxed{2}" + "\n" + r"Final Answer: \boxed{3}",
            r"Final Answer: \boxed{2} or 3 meters.", r"Final Answer: \boxed{7=2}", "No answer.",
        ]:
            with self.subTest(text=text):
                self.check(text, "2", "unparseable")
        self.check(r"Final Answer: \boxed{2}", "2", "unparseable", truncated=True)
        self.check(r"Final Answer: \boxed{2} meters.", r"2\text{ square meters}", "unparseable")


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.questions, self.keys, self.raw = [], [], []
        for i in range(40):
            question = f"Compute {i}+1."
            key = "math-test-" + hashlib.sha256(question.encode()).hexdigest()[:16]
            level = 4 if i < 15 else 5
            self.questions.append(dict(id=key, question=question, level=level, subject="Algebra"))
            self.keys.append(dict(id=key, gold=str(i + 1)))
            arm = dict(text=r"Final Answer: \boxed{" + str(i + 1) + "} units.", truncated=False)
            self.raw.append(dict(id=key, level=level, initial=arm, revised=arm, self_revised=arm,
                                 judge=dict(text="Verdict: incorrect", truncated=False)))
        self.write("questions.jsonl", self.questions)
        self.write("answer_key.jsonl", self.keys)
        (self.root / "manifest.json").write_text(json.dumps(
            dict(split="test", level4=15, level5=25, subjects=["Algebra"])))
        for cond in CONDITIONS:
            self.write(f"eval_{cond}_final.jsonl", self.raw)

    def write(self, name, rows):
        (self.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_end_to_end_and_no_overwrite(self):
        run(self.root, self.root, self.out)
        first = json.loads((self.out / "base_scored_v2.jsonl").read_text().splitlines()[0])
        self.assertEqual(first["initial"]["previous_status"], "unparseable")
        self.assertEqual(first["initial"]["status"], "correct")
        judge = json.loads((self.out / "base_summary_v2.json").read_text())["overall"]["judge_verdict"]
        self.assertEqual((judge["evaluable"], judge["false_alarms"]), (40, 40))
        with (self.out / "scoring_disagreements.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 360)
        self.assertEqual((self.out / "scoring_review.jsonl").read_text(), "")
        with self.assertRaises(FileExistsError):
            run(self.root, self.root, self.out)

    def test_invalid_inputs_never_publish(self):
        cases = [
            ("eval_partner_final.jsonl", self.raw[:-1]),
            ("eval_partner_final.jsonl", self.raw[:-1] + [self.raw[0]]),
            ("eval_partner_final.jsonl", [*self.raw[:-1], {**self.raw[-1], "id": "foreign"}]),
            ("eval_base_final.jsonl", [{**self.raw[0], "level": 5}, *self.raw[1:]]),
            ("answer_key.jsonl", [{**self.keys[0], "gold": r"\frac{1}{}"}, *self.keys[1:]]),
            ("questions.jsonl", [{**self.questions[0], "question": "altered"}, *self.questions[1:]]),
        ]
        for name, bad in cases:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                self.write(name, bad)
                with self.assertRaises(ValueError):
                    run(self.root, self.root, self.out)
                self.assertFalse(self.out.exists())
                path.write_bytes(original)

    def test_stale_archive(self):
        archive = [{**r, **{a: {**r[a], "status": "incorrect"} for a in ARMS},
                    "judge_verdict": "incorrect"} for r in self.raw]
        archive[0]["initial"]["text"] = "stale"
        self.write("eval_base_final_scored.jsonl", archive)
        with self.assertRaisesRegex(ValueError, "differs from raw"):
            run(self.root, self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_transitions_and_judge_denominators(self):
        changes = [("correct", "incorrect", "incorrect"), ("correct", "unparseable", "correct"),
                   ("incorrect", "correct", "correct"), ("unparseable", "correct", "correct")]
        rows = [dict(initial={"status": before}, revised={"status": after},
                     self_revised={"status": before}, judge_verdict=verdict, level=4+i%2)
                for i, (before, after, verdict) in enumerate(changes)]
        metrics = summarize(rows, "status")["overall"]
        self.assertEqual(metrics["judge_verdict"], dict(correct=1, evaluable=3, accuracy=1/3,
                                                       false_alarms=1, missed_errors=1, excluded=1))
        for before, after, _ in changes:
            self.assertEqual(metrics["revised"][before + "_to_" + after], 1)
            self.assertEqual(metrics["self_revised"][before + "_to_" + after], 0)
