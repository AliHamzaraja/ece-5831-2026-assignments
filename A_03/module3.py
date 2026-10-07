"""ECE 5831 Assignment 3 — Ali Hamza."""
import numpy as np
from logic_gate import LogicGate

INPUT_PAIRS = [(0, 0), (0, 1), (1, 0), (1, 1)]
EXPECTED = {
    "and_gate": [0, 0, 0, 1],
    "nand_gate": [1, 1, 1, 0],
    "or_gate": [0, 1, 1, 1],
    "nor_gate": [1, 0, 0, 0],
    "xor_gate": [0, 1, 1, 0],
}


def test_gate(gate, method_name):
    """Print a truth table and verify all four rows."""
    method = getattr(gate, method_name)
    actual = [method(x1, x2) for x1, x2 in INPUT_PAIRS]
    np.testing.assert_array_equal(actual, EXPECTED[method_name])
    print(f"\n{method_name.upper()}")
    print("x1  x2  output  expected")
    for (x1, x2), result, expected in zip(INPUT_PAIRS, actual, EXPECTED[method_name]):
        print(f"{x1:2}  {x2:2}  {result:6}  {expected:8}")
    print("All four cases passed.")


def main():
    gate = LogicGate()
    print("Logic gate verification — Ali Hamza")
    for method_name in EXPECTED:
        test_gate(gate, method_name)
    print("\nAll 20 truth-table cases passed.")


if __name__ == "__main__":
    main()
