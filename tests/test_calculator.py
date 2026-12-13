import unittest

from src.calculator import evaluate_tokens


class CalculatorParserTest(unittest.TestCase):
    def test_operator_precedence(self):
        self.assertEqual(evaluate_tokens(["seven", "plus", "three", "times", "two"]), 13)

    def test_negative_decimal_expression(self):
        self.assertEqual(
            evaluate_tokens(["negative", "one", "point", "five", "times", "two"]),
            -3,
        )

    def test_power_is_right_associative(self):
        self.assertEqual(
            evaluate_tokens(["two", "power", "three", "power", "two"]),
            512,
        )

    def test_accepts_text_and_leading_decimal_point(self):
        self.assertEqual(evaluate_tokens("point five plus one"), 1.5)

    def test_rejects_incomplete_expression(self):
        with self.assertRaises(ValueError):
            evaluate_tokens(["one", "plus"])

    def test_rejects_division_by_zero(self):
        with self.assertRaises(ValueError):
            evaluate_tokens(["one", "divide", "zero"])


if __name__ == "__main__":
    unittest.main()
