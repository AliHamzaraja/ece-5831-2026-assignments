"""ECE 5831 Assignment 3 — Ali Hamza. NumPy perceptron logic gates."""

import numpy as np


class LogicGate:
    """Evaluate two binary scalar inputs using weights and a step function."""

    @staticmethod
    def _evaluate(x1, x2, weights, bias):
        inputs = np.asarray([x1, x2], dtype=float)
        if inputs.shape != (2,) or not np.all(np.isin(inputs, [0, 1])):
            raise ValueError("Each input must be a single binary value (0 or 1).")
        score = np.dot(inputs, np.asarray(weights)) + bias
        return int(score > 0)

    def and_gate(self, x1, x2):
        """Return 1 when both inputs are 1."""
        return self._evaluate(x1, x2, [1, 1], -1.5)

    def nand_gate(self, x1, x2):
        """Return 0 when both inputs are 1."""
        return self._evaluate(x1, x2, [-1, -1], 1.5)

    def or_gate(self, x1, x2):
        """Return 1 when at least one input is 1."""
        return self._evaluate(x1, x2, [1, 1], -0.5)

    def nor_gate(self, x1, x2):
        """Return 1 when both inputs are 0."""
        return self._evaluate(x1, x2, [-1, -1], 0.5)

    def xor_gate(self, x1, x2):
        """Combine OR and NAND through AND to detect different inputs."""
        either = self.or_gate(x1, x2)
        not_both = self.nand_gate(x1, x2)
        return self.and_gate(either, not_both)
