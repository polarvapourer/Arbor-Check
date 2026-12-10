# @Author: Ibrahim Bashir
# @Date: 10 December 2026
# @Version: 1.0.0
# This script trains a tiny ReLU network to say whether a digit is even or odd.

import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier


def load_data(digits=(0, 1, 3, 4)):
    # Return pixel values (all zero or above) and the digit shown in each image.
    data = load_digits()
    # Keep only the chosen digits.
    keep = np.isin(data.target, digits)
    # Pixels run from 0 to 16, so dividing by 16 keeps every input between 0 and 1.
    # Non-negative inputs are what the proof in the paper needs.
    pixels = data.data[keep] / 16.0
    return pixels, data.target[keep]


def train_network(pixels, digit_labels, seed=0):
    # Train 64 inputs -> 8 hidden -> 4 hidden -> 2 outputs (even or odd).
    # The network never sees the digit itself, only 0 for even and 1 for odd.
    even_or_odd = digit_labels % 2
    network = MLPClassifier(
        hidden_layer_sizes=(8, 4),
        activation="relu",
        max_iter=2000,
        random_state=seed,
    )
    network.fit(pixels, even_or_odd)
    return network