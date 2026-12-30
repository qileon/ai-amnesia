"""Measure what is left of a forgotten class.

relearn: show the network a few images of the class again and see how fast it
comes back. The idea is from the memory tests of Hermann Ebbinghaus: something
you learn faster the second time was not completely gone.
probe: keep everything except the last layer and train a new last layer on all
ten classes.
"""
import torch

from .net import OUT, answers, cross_entropy, features, fit, forward, fresh, head, pick, repeat
from .forget import pools_for

CHECKPOINTS = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100)


def recall(nets, classes, x_test, y_test):
    """For every network: share of its class that it recognises."""
    return [(answers({k: v[i:i + 1] for k, v in nets.items()}, x_test[y_test == c]) == c)
            .float().mean().item() for i, c in enumerate(classes)]


def others(nets, classes, x_test, y_test):
    """For every network: accuracy on the classes it should still know."""
    right = answers(nets, x_test) == y_test
    return [right[i][y_test != c].float().mean().item() for i, c in enumerate(classes)]
