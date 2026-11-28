"""CPU tests: python -m unittest discover -s tests -p test_partner_sampling.py -v"""
import ast
import copy
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partner_sampling import historical_partners, choose_partner, solver_partner


class SamplingTests(unittest.TestCase):
    def test_history_excludes_current_and_future(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cycle in range(5):
                path = root / f"cycle_{cycle:02d}" / "solver"
                path.mkdir(parents=True)
                (path / "adapter_config.json").write_text("{}")
                (path / "adapter_model.safetensors").touch()
            self.assertEqual(historical_partners(root, 1), [])
            self.assertEqual(historical_partners(root, 3), [
                root / "cycle_00/solver", root / "cycle_01/solver",
            ])
            (root / "cycle_00/solver/adapter_model.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                historical_partners(root, 3)

    def test_ratio_and_resume_determinism(self):
        archive = [Path("cycle_00"), Path("cycle_01")]
        def sequence():
            rng = random.Random(2032)
            return [choose_partner("partner", archive, rng) for _ in range(20000)]
        selections = sequence()
        self.assertEqual(selections, sequence())
        self.assertLess(abs(sum(x is not None for x in selections) / len(selections) - .25), .015)
        for path in archive:
            self.assertLess(abs(selections.count(path) / len(selections) - .125), .015)

    def test_standard_and_empty_history_do_not_consume_rng(self):
        rng = random.Random(2029)
        state = rng.getstate()
        self.assertIsNone(choose_partner("standard", [Path("old")], rng))
        self.assertIsNone(choose_partner("partner", [], rng))
        self.assertEqual(state, rng.getstate())


class AdapterTests(unittest.TestCase):
    def setUp(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        self.torch = torch
        torch.manual_seed(4)
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        self.model = get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM", lora_dropout=0.0,
        ))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name)
        self.model.save_pretrained(self.checkpoint)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad])
        sum(p.sum() for p in self.model.parameters() if p.requires_grad).backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.current = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        self.identities = [id(p) for p in self.model.parameters()]
        self.flags = [p.requires_grad for p in self.model.parameters()]

    def assert_restored(self):
        self.assertEqual(self.identities, [id(p) for p in self.model.parameters()])
        self.assertEqual(self.flags, [p.requires_grad for p in self.model.parameters()])
        for name, parameter in self.model.named_parameters():
            self.assertTrue(self.torch.equal(self.current[name], parameter), name)

    def test_real_peft_swap_restore_and_optimizer(self):
        saved = copy.deepcopy(self.optimizer.state_dict())
        rng = self.torch.get_rng_state().clone()
        with solver_partner(self.model, self.checkpoint):
            self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
            self.assertTrue(any(not self.torch.equal(self.current[n], p)
                                for n, p in self.model.named_parameters()))
            self.assertEqual(self.model(input_ids=self.torch.tensor([[1, 2]])).logits.shape[-1], 32)
        self.assert_restored()
        self.assertTrue(self.torch.equal(rng, self.torch.get_rng_state()))
        after = self.optimizer.state_dict()
        self.assertEqual(saved["param_groups"], after["param_groups"])
        for parameter, state in saved["state"].items():
            for key, value in state.items():
                self.assertTrue(self.torch.equal(value, after["state"][parameter][key]))

    def test_exception_restores_current_solver(self):
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with solver_partner(self.model, self.checkpoint):
                raise RuntimeError("generation failed")
        self.assert_restored()

    def test_incompatible_archive_rejected_without_mutation(self):
        from safetensors.torch import save_file
        save_file({"wrong": self.torch.zeros(1)}, self.checkpoint / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "does not match"):
            with solver_partner(self.model, self.checkpoint):
                self.fail("Should reject corrupt archive")
        self.assert_restored()

    def test_current_partner_is_noop(self):
        with solver_partner(self.model, None):
            self.assert_restored()

    def test_judge_group_uses_same_history_and_only_updates_judge(self):
        # Execute the production phase with generation/reward doubles; no CoMLRL/GPU needed.
        source = Path(__file__).resolve().parents[1] / "scripts/train_sequential_magrpo.py"
        tree = ast.parse(source.read_text())
        phase = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "judge_phase")
        observed, updates = [], []
        def sample(trainer, agent, prompt, k, tokens):
            if agent == 0:
                observed.append({n: p.detach().clone() for n, p in self.model.named_parameters()})
                self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
            return {}, ["answer"] * k
        def update(trainer, agent, samples, label, log):
            self.assert_restored()
            updates.append(agent)
        namespace = dict(
            historical_partners=lambda *a: [self.checkpoint],
            choose_partner=lambda *a: self.checkpoint, solver_partner=solver_partner,
            chat=lambda *a: "prompt", SOLVER_SYSTEM="solver", JUDGE_SYSTEM="judge",
            sample=sample, correct=lambda *a: 1., verdict=lambda *a: "correct",
            node=lambda *a: object(), update=update,
        )
        exec(compile(ast.Module(body=[phase], type_ignores=[]), str(source), "exec"), namespace)
        args = SimpleNamespace(output=self.checkpoint, mode="partner", questions_per_phase=1,
                               group_size=4, initial_tokens=8, judge_tokens=8, revision_tokens=8)
        log = {"updates": [], "rollouts": []}
        namespace["judge_phase"](SimpleNamespace(agents=[self.model]), None,
                                  [{"id": "q", "question": "1+1"}], {"q": "2"},
                                  args, random.Random(0), 3, log)
        self.assertEqual(len(observed), 5)  # draft + all four revisions
        for weights in observed[1:]:
            for name in weights:
                self.assertTrue(self.torch.equal(observed[0][name], weights[name]))
        self.assertEqual(updates, [1])
        self.assertEqual(log["rollouts"][0]["solver_partner_checkpoint"], str(self.checkpoint))
        self.assert_restored()


if __name__ == "__main__":
    unittest.main()
