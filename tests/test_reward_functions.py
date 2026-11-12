import unittest

from src.rewards.reward_functions import (
    solver_rewards,
    judge_reward,
)


class TestSolverReward(unittest.TestCase):

    def test_wrong_to_correct(self):
        r = solver_rewards("incorrect", "correct")
        self.assertEqual(r["initial"], 0.0)
        self.assertEqual(r["revision"], 1.25)

    def test_correct_to_wrong(self):
        r = solver_rewards("correct", "incorrect")
        self.assertEqual(r["initial"], 1.0)
        self.assertEqual(r["revision"], -0.25)

    def test_correct_to_correct(self):
        r = solver_rewards("correct", "correct")
        self.assertEqual(r["revision"], 1.0)

    def test_wrong_to_wrong(self):
        r = solver_rewards("incorrect", "incorrect")
        self.assertEqual(r["revision"], 0.0)


class TestJudgeReward(unittest.TestCase):

    def test_helpful_critique(self):
        r = judge_reward(
            "incorrect", "correct", "incorrect"
        )
        self.assertEqual(r, 1.0)

    def test_correct_verdict_no_improvement(self):
        r = judge_reward(
            "incorrect", "incorrect", "incorrect"
        )
        self.assertEqual(r, 0.5)

    def test_harmful_wrong_verdict(self):
        r = judge_reward(
            "correct", "incorrect", "incorrect"
        )
        self.assertEqual(r, -0.5)

    def test_uncertain_verdict(self):
        r = judge_reward(
            "correct", "correct", "uncertain"
        )
        self.assertEqual(r, 0.0)


if __name__ == "__main__":
    unittest.main()
