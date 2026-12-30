"""Ways to make a trained network forget one class.

Network number i in the group has to forget classes[i]. The "quick" methods stop
when a network recognises at most 1% of 1,000 training images of its class.
Test images are never used for that.
"""
import torch

from .net import (HIDDEN, OUT, answers, cross_entropy, features, fit, forward, fresh, group, head,
                  pick, practise)

METHODS = ("last_layer", "practice_rest", "wrong_labels_quick", "wrong_labels_long",
           "push_away_quick", "rebuild")
STEPS = 1000


def pools_for(classes, y):
    rest = [(y != c).nonzero()[:, 0] for c in classes]
    gone = [(y == c).nonzero()[:, 0] for c in classes]
    return rest, gone


def new_last_layer(nets, classes, x, y, seed):
    """Replace the last layer by a new one that learns only from the other nine classes."""
    rest, _ = pools_for(classes, y)
    new = fresh(seed + 5000, x.device, OUT)
    nets = {**nets, **{k: new[k].expand(len(classes), *new[k].shape) for k in OUT}}

    def loss(n, gen):
        i = pick(rest, 128, gen)
        with torch.no_grad():
            f = features(n, x[i])
        return cross_entropy(head(n, f), y[i])

    return fit(nets, loss, STEPS, seed, 1e-3, OUT)
