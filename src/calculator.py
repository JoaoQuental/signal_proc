"""A small parser for calculator expressions spoken as Tier 1 words."""

import math


_DIGITS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_OPERATORS = {
    "plus": "+",
    "minus": "−",
    "times": "×",
    "divide": "÷",
    "power": "^",
}


class _TokenParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.position = 0

    def parse(self):
        if not self.tokens:
            raise ValueError("Expression must contain at least one token")
        result = self._parse_expression()
        if self.position != len(self.tokens):
            raise ValueError(f"Unexpected token {self.tokens[self.position]!r}")
        return self._finite_real(result)

    def _parse_expression(self):
        value = self._parse_term()
        while self._peek() in ("plus", "minus"):
            operator = self._take()
            right = self._parse_term()
            value = value + right if operator == "plus" else value - right
        return value

    def _parse_term(self):
        value = self._parse_unary()
        while self._peek() in ("times", "divide"):
            operator = self._take()
            right = self._parse_unary()
            if operator == "divide":
                if right == 0:
                    raise ValueError("Cannot divide by zero")
                value /= right
            else:
                value *= right
        return value

    def _parse_unary(self):
        if self._peek() == "negative":
            self._take()
            return -self._parse_unary()
        return self._parse_power()

    def _parse_power(self):
        value = self._parse_number()
        if self._peek() == "power":
            self._take()
            exponent = self._parse_unary()
            try:
                value **= exponent
            except OverflowError as error:
                raise ValueError("Expression result is outside the supported range") from error
        return value

    def _parse_number(self):
        characters = []
        digits_before_point = 0
        digits_after_point = 0
        has_point = False

        while self._peek() in _DIGITS or self._peek() == "point":
            token = self._take()
            if token == "point":
                if has_point:
                    raise ValueError("A number cannot contain multiple decimal points")
                has_point = True
                characters.append(".")
            else:
                characters.append(_DIGITS[token])
                if has_point:
                    digits_after_point += 1
                else:
                    digits_before_point += 1

        if digits_before_point + digits_after_point == 0:
            token = self._peek()
            if token is None:
                raise ValueError("Expected a number at the end of the expression")
            raise ValueError(f"Expected a number, got {token!r}")
        if has_point and digits_after_point == 0:
            raise ValueError("Expected a digit after 'point'")
        if digits_before_point == 0:
            characters.insert(0, "0")
        return float("".join(characters))

    def _peek(self):
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _take(self):
        token = self._peek()
        if token is None:
            raise ValueError("Unexpected end of expression")
        self.position += 1
        return token

    @staticmethod
    def _finite_real(value):
        if isinstance(value, complex) or not math.isfinite(value):
            raise ValueError("Expression result must be a finite real number")
        return float(value)


def evaluate_tokens(tokens):
    """Evaluate an ordered sequence of recognized Tier 1 calculator words."""
    if isinstance(tokens, str):
        tokens = tokens.split()
    normalized = [str(token).strip().lower() for token in tokens]
    if any(not token for token in normalized):
        raise ValueError("Expression tokens cannot be empty")
    return _TokenParser(normalized).parse()


def format_expression(tokens):
    """Format recognized calculator words as a readable mathematical expression."""
    if isinstance(tokens, str):
        tokens = tokens.split()
    normalized = [str(token).strip().lower() for token in tokens]
    parts = []
    number = ""
    pending_negative = False

    for token in normalized:
        if token in _DIGITS or token == "point":
            if not number and pending_negative:
                number = "−"
                pending_negative = False
            if token == "point":
                if not number:
                    number = "0"
                number += "."
            else:
                number += _DIGITS[token]
            continue

        if number:
            parts.append(number)
            number = ""
        if token == "negative":
            if pending_negative:
                parts.append("−")
            pending_negative = True
        else:
            if pending_negative:
                parts.append("−")
                pending_negative = False
            parts.append(_OPERATORS.get(token, token))

    if number:
        parts.append(number)
    if pending_negative:
        parts.append("−")
    return " ".join(parts)
