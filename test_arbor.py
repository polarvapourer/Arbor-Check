# @Author: Ibrahim Bashir
# @Date: 10 December 2026
# @Version: 1.0.0
# This script contains self-checks. Run with: python test_arbor.py"""

import numpy as np

from arbor import arbor_matrix, positive_part, scaled_inputs
from check import compare


def test_arbor_matrix_shape_and_values():
    inputs = np.array([[1.0, 2.0]])
    weights = np.array([[3.0, -1.0], [0.5, 4.0]])
    table = arbor_matrix(inputs, weights)
    # One image, 2 inputs x 2 outputs = 4 connections, in row-major order.
    assert table.shape == (1, 4)
    assert table.tolist() == [[3.0, -1.0, 1.0, 8.0]]


def test_positive_part_has_no_negatives():
    assert positive_part(np.array([-2.0, 0.0, 3.0])).tolist() == [0.0, 0.0, 3.0]


def test_scaled_inputs_uses_length_of_positive_weights():
    inputs = np.array([[1.0, 1.0]])
    weights = np.array([[3.0, 4.0, -9.0], [0.0, 0.0, -1.0]])
    # First input: sqrt(3^2 + 4^2) = 5. Second input: no positive weights, so 0.
    assert scaled_inputs(inputs, weights).tolist() == [[5.0, 0.0]]


def test_claim_holds_with_same_start_and_fails_without_scaling():
    _, gap = compare("nndsvda")
    _, control = compare("nndsvda", scale_inputs=False)
    assert gap < 1e-3
    assert control > 10 * gap + 1e-3


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("ok", name)