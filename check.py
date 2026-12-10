# @Author: Ibrahim Bashir
# @Date: 10 December 2026
# @Version: 1.0.0
# This script tests the paper's claim: products give the same image scores as scaled inputs.

import sys
import numpy as np

from arbor import arbor_matrix, factorise, positive_part, scaled_inputs, unit_columns
from model import load_data, train_network


def compare(init, parts=4, scale_inputs=True):
    """Factorise both tables and return how far apart the image scores are.

    With scale_inputs=False the plain pixels are used instead: a control that
    should NOT match, to prove the check is able to fail.
    """
    pixels, digits = load_data()
    network = train_network(pixels, digits)
    # coefs_[0] holds the weights from the 64 pixels to the first 8 hidden units.
    first_layer = network.coefs_[0]

    products = positive_part(arbor_matrix(pixels, first_layer))
    scaled = scaled_inputs(pixels, first_layer) if scale_inputs else pixels

    scores_a, _ = factorise(products, parts, init)
    scores_b, _ = factorise(scaled, parts, init)
    gap = np.abs(unit_columns(scores_a) - unit_columns(scores_b)).max()
    return network.score(pixels, digits % 2), gap


def main():
    for init in ("nndsvda", "random"):
        accuracy, gap = compare(init)
        print(f"start: {init:<8} even/odd accuracy: {accuracy:.3f}  largest score difference: {gap:.4f}")
    # Control: plain pixels without the weight scaling should not match.
    _, gap = compare("nndsvda", scale_inputs=False)
    print(f"control (no scaling), start nndsvda: largest score difference: {gap:.4f}")


if __name__ == "__main__":
    main()
    # When run as a double-clicked .exe, keep the window open so the results can be read.
    if getattr(sys, "frozen", False):
        input("Press Enter to close.")