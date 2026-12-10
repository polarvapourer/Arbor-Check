# @Author: Ibrahim Bashir
# @Date: 10 December 2026
# @Version: 1.0.0
# This script builds the 'arbor matrix' of weight-times-input products and factorises it.

import numpy as np
from sklearn.decomposition import NMF


def arbor_matrix(inputs, weights):
    """One row per image, one column per connection, holding input * weight.

    inputs has shape (images, units_in); weights has shape (units_in, units_out).
    """
    # Multiply every input by every weight that leaves it, for every image at once.
    products = inputs[:, :, None] * weights[None, :, :]
    # Flatten the (units_in, units_out) pair into one long row of connections.
    return products.reshape(len(inputs), -1)


def positive_part(table):
    # Keep only the products that push a neuron up; set the rest to zero.
    return np.maximum(table, 0.0)


def factorise(table, parts=4, init="nndsvda", seed=0):
    # Split a non-negative table into image scores and connection groups.
    solver = NMF(n_components=parts, init=init, random_state=seed, max_iter=2000)
    # scores: one row per image, one column per part.
    scores = solver.fit_transform(table)
    # groups: one row per part, one column per connection.
    groups = solver.components_
    return scores, groups


def unit_columns(scores):
    # Rescale each part's scores to length 1, because only their shape matters.
    lengths = np.linalg.norm(scores, axis=0, keepdims=True)
    # Avoid dividing by zero if a part ended up empty.
    lengths[lengths == 0] = 1.0
    return scores / lengths


def scaled_inputs(inputs, weights):
    # Inputs multiplied by the size of the positive weights leaving each input.
    # The size of a set of weights is its length: square, add up, square root.
    size = np.sqrt((np.maximum(weights, 0.0) ** 2).sum(axis=1))
    return inputs * size[None, :]