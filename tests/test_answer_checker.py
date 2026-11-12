import unittest

from src.rewards.answer_checker import (
    check_answer,
    extract_answer,
)


class TestAnswerChecker(unittest.TestCase):

    def test_correct_integer(self):
        self.assertEqual(
            check_answer("Final Answer: 42", "42"),
            "correct",
        )

    def test_incorrect(self):
        self.assertEqual(
            check_answer("Final Answer: 24", "42"),
            "incorrect",
        )

    def test_decimal_fraction(self):
        self.assertEqual(
            check_answer("Final Answer: 1/2", "0.5"),
            "correct",
        )

    def test_commas(self):
        self.assertEqual(
            check_answer("Final Answer: 1,200", "1200"),
            "correct",
        )

    def test_negative_number(self):
        self.assertEqual(
            check_answer("Final Answer: -12", "-12"),
            "correct",
        )

    def test_unparseable(self):
        self.assertEqual(
            check_answer("I think it is forty", "40"),
            "unparseable",
        )

    def test_last_final_answer(self):
        self.assertEqual(
            extract_answer(
                "Final Answer: 12\nFinal Answer: 42"
            ),
            42,
        )


if __name__ == "__main__":
    unittest.main()
