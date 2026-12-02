"""Plan B CPU integration tests, including actual PEFT LoRA on a tiny linear layer."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_hard_math_eval import HISTORY
import prepare_judge_balanced as bank
import eval_judge_controlled as runner
import score_judge_controlled as analysis


def generated(text,truncated=False):
    return dict(text=text,tokens=12,truncated=truncated)


class JudgeTests(unittest.TestCase):
    def test_verdict(self):
        for text,expected in [("Verdict: correct\nFeedback: OK","correct"),("**Verdict:** incorrect","incorrect"),
                ("**Verdict: uncertain**","uncertain"),("Verdict: correct or incorrect","malformed"),
                ("Verdict: correct\nVerdict: incorrect","malformed"),("Verdict: correct. Feedback: yes","correct"),("Feedback only","missing")]:
            with self.subTest(text=text):
                self.assertEqual(runner.verdict(generated(text)),expected)
        self.assertEqual(runner.verdict(generated("Verdict: correct",True)),"truncated")

    def test_draft_audit_and_revision_scoring(self):
        q = dict(question="Compute the sum.", gold="5")
        expression = generated(r"Final Answer: \boxed{2+3}")
        self.assertEqual(bank.score(q, expression).status, "unparseable")
        self.assertEqual(bank.revision_score(q, expression).status, "correct")
        q = dict(question="Find the ratio.", gold=r"-\frac{1}{2}", content_sha256="a"*64)
        original = generated(r"Final Answer: \boxed{-\dfrac{2}{4}}")
        evidence = bank.score(q, original)
        self.assertEqual(evidence.status, "correct")
        _, wrong, edit = bank.perturb(q, original, evidence)
        self.assertEqual(wrong.status, "incorrect")
        self.assertNotEqual(bank.exact_value(edit["replacement"]), bank.exact_value(q["gold"]))
        self.assertEqual(bank.exact_value("-0.500"), bank.exact_value(q["gold"]))
        self.assertIsNone(bank.exact_value(r"\frac{1}{0}"))

    def test_real_adapter_isolation(self):
        import torch
        from torch import nn
        from peft import get_peft_model, LoraConfig
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj=nn.Linear(2,2,bias=False)
            def forward(self,x):
                return self.proj(x)
        base=Tiny().eval()
        x=torch.ones(1,2)
        baseline=base(x).detach().clone()
        model=get_peft_model(base,LoraConfig(r=1,lora_alpha=1,target_modules=["proj"]),adapter_name="judge").eval()
        with torch.no_grad():
            layer=base.proj
            layer.lora_A["judge"].weight.fill_(1)
            layer.lora_B["judge"].weight.fill_(1)
        outputs=[]
        def capture(m,t,system,prompt,budget):
            outputs.append((system,prompt,budget,m(x).detach().clone()))
            return generated("Verdict: correct\nFeedback: check the sum.")
        result=runner.judge_and_revise(model,None,True,"Q","draft",capture)
        self.assertFalse(torch.allclose(outputs[0][-1],baseline))
        self.assertTrue(torch.equal(outputs[1][-1],baseline))
        self.assertTrue(torch.equal(model(x),outputs[0][-1]))
        self.assertEqual(outputs[0][:3],(runner.JUDGE_SYSTEM,"Problem:\nQ\n\nAttempted solution:\ndraft",512))
        self.assertEqual(outputs[1][:3],(runner.SOLVER_SYSTEM,
            "Problem:\nQ\n\nOriginal attempt:\ndraft\n\nJudge feedback:\n"+result["judge"]["text"]+
            "\n\nRevise the solution after checking the critique.",1536))

    def test_metrics(self):
        pairs=[("incorrect","incorrect","correct"),("incorrect","correct","incorrect"),("incorrect","uncertain","unparseable"),
               ("correct","incorrect","incorrect"),("correct","correct","correct"),("correct","truncated","unparseable")]
        rows=[dict(initial=i,verdict=v,evidence={"status":r}) for i,v,r in pairs]
        m=analysis.summarize(rows)
        j=m["judge"]
        for k in ("tp","tn","fp","fn"):
            self.assertEqual(j[k],analysis.rate(1,6))
        self.assertEqual(j["binary_accuracy"],analysis.rate(2,4))
        self.assertEqual(j["overall_accuracy"],analysis.rate(2,6))
        self.assertEqual(j["recall"],analysis.rate(1,3))
        self.assertEqual(j["false_alarm_rate"],analysis.rate(1,3))
        self.assertEqual(m["correction_success"],analysis.rate(1,3))
        self.assertEqual(m["harmful_revision"],analysis.rate(1,3))
        self.assertEqual(m["revision_review"],analysis.rate(2,6))

    def test_complete_pipeline(self):
        class MockModel:
            def __init__(self):
                self.enabled=True
            def get_model_status(self):
                return SimpleNamespace(enabled=self.enabled,active_adapters=["judge"],merged_adapters=[])
            def disable_adapter(self):
                from contextlib import contextmanager
                @contextmanager
                def disabled():
                    self.enabled=False
                    try:
                        yield
                    finally:
                        self.enabled=True
                return disabled()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in (*HISTORY,"data/math_rsi_hard_test/questions.jsonl"):
                path=root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                bank.write_rows(path,[dict(question=f"previous {i}") for i in range(60)])
            rows=[]
            for i in range(65):
                question=f"Problem {i}"
                h=bank.content_hash(question)
                rows.append(dict(id="jb-"+h[:20],question=question,subject="Algebra",level=4,
                                 content_sha256=h,gold="42",source_row=i))
            p=root/bank.POOL
            p.mkdir(parents=True)
            bank.write_rows(p/"candidates.jsonl",rows)
            bank.publish(p/"manifest.json",dict(candidates_sha256=bank.sha(p/"candidates.jsonl"),
                                                  exclusions=bank.exclusions(root)[1]))
            pool_sha=bank.sha(p/"manifest.json")
            for checkpoint in filter(None,runner.CHECKPOINTS.values()):
                d=root/checkpoint
                bank.publish(d/"adapter_config.json",dict(base_model_name_or_path=bank.MODEL,peft_type="LORA",bias="none"))
                (d/"adapter_model.safetensors").write_bytes(b"fixture")
            def draft(m,t,system,q,limit):
                i=int(q.split()[-1])
                return generated(r"Final Answer: \boxed{42}" if i<33 else r"Final Answer: \boxed{13}",i==59)
            with patch.object(runner,"models",return_value=(MockModel(),None)),patch.object(runner,"generate",side_effect=draft) as gen:
                runner.drafts(root,pool_sha)
                runner.drafts(root,pool_sha)
                self.assertEqual(gen.call_count,60)
            bank.freeze(root,pool_sha)
            items,bank_sha=bank.load_bank(root,pool_sha)
            self.assertEqual(len(items),60+26)
            pairs={}
            for x in items[:60]:
                pairs.setdefault(x["question_id"],{})[x["initial"]]=x
            self.assertEqual(len(pairs),30)
            for pair in pairs.values():
                pos,neg=pair["correct"],pair["incorrect"]
                e=neg["edit"]
                self.assertEqual(pos["text"][e["start"]:e["end"]],e["original"])
                self.assertEqual(neg["text"],pos["text"][:e["start"]]+e["replacement"]+pos["text"][e["end"]:])
            def simulate(m,t,adapted,q,d):
                def generate_fn(model,tok,system,prompt,budget):
                    if budget==512:
                        self.assertEqual(prompt,"Problem:\n"+q+"\n\nAttempted solution:\n"+d)
                        return generated("Verdict: correct\nFeedback: keep.")
                    return generated(r"Final Answer: \boxed{42}")
                return original(m,t,adapted,q,d,generate_fn)
            original=runner.judge_and_revise
            with patch.object(runner,"models",return_value=(MockModel(),None)),patch.object(runner,"judge_and_revise",side_effect=simulate) as sim:
                for cond in runner.CHECKPOINTS:
                    runner.evaluate(root,cond,pool_sha)
                runner.evaluate(root,"partner",pool_sha)
                self.assertEqual(sim.call_count,3*len(items))
            analysis.analyze(root,pool_sha)
            out=root/bank.OUT/"analysis"
            self.assertEqual(bank.json_read(out/"baselines.json")["correct"]["overall_accuracy"]["percent"],50)
            matched=bank.json_read(out/"matched.json")["primary"]["partner_minus_standard"]
            self.assertEqual(matched["n_questions"],30)
            self.assertEqual(matched["verdict_accuracy"]["percentile_95"],[0,0])
            with self.assertRaises(FileExistsError):
                analysis.analyze(root,pool_sha)
            path=root/bank.BANK/"primary.jsonl"
            with path.open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                bank.load_bank(root,pool_sha)
            with self.assertRaises(ValueError):
                bank.load_pool(root,"wrong")
            with self.assertRaises(FileExistsError):
                bank.publish(p/"manifest.json",{})
            with bank.writer(p),self.assertRaises(BlockingIOError),bank.writer(p):
                pass
