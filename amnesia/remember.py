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


def relearn(nets, classes, few, counts, x, y, x_test, y_test, seed, lr=1e-4):
    """Half of every batch comes from a few images of the class, half from the other classes.

    few[i] lists the images for network i. Every entry of counts gets its own copy
    of the network, which only sees the first `count` of them.
    Returns {count: {"recall": per network and checkpoint, "others": per network}}.
    """
    k = len(counts)
    nets = repeat(nets, k)
    many = [c for c in classes for _ in counts]
    rest, _ = pools_for(classes, y)
    rest = [r for r in rest for _ in counts]
    own = [f[:n] for f in few for n in counts]

    def loss(n, gen):
        i = torch.cat([pick(rest, 64, gen), pick(own, 64, gen)], 1)
        return cross_entropy(forward(n, x[i]), y[i])

    curve = [recall(nets, many, x_test, y_test)]

    # `stop` is called after every step, which is a good moment to measure.
    seen = {"step": 0}

    def look(n):
        seen["step"] += 1
        if seen["step"] in CHECKPOINTS:
            curve.append(recall({a: b.detach() for a, b in n.items()}, many, x_test, y_test))
        return torch.zeros(len(many), dtype=torch.bool, device=x.device)

    nets, _ = fit(nets, loss, CHECKPOINTS[-1], seed, lr, stop=look, every=1)
    rest_ok = others(nets, many, x_test, y_test)
    return {n: {"recall": [[c[i * k + j] for c in curve] for i in range(len(classes))],
                "others": [rest_ok[i * k + j] for i in range(len(classes))]}
            for j, n in enumerate(counts)}


def full_last_layer(nets, classes, x, y, seed, steps=1000):
    """The same networks with a new last layer that was trained on all ten classes."""
    new = fresh(seed + 7000, x.device, OUT)
    nets = {**nets, **{k: new[k].expand(len(classes), *new[k].shape) for k in OUT}}
    pools = [torch.arange(len(y), device=x.device)] * len(classes)

    def loss(n, gen):
        i = pick(pools, 128, gen)
        with torch.no_grad():
            f = features(n, x[i])
        return cross_entropy(head(n, f), y[i])

    return fit(nets, loss, steps, seed, 1e-3, OUT)[0]


def probe(nets, classes, x, y, x_test, y_test, seed):
    """Recall of the class with that new last layer."""
    return recall(full_last_layer(nets, classes, x, y, seed), classes, x_test, y_test)


@torch.no_grad()
def telltale(nets, classes, x_test, y_test):
    """Can you spot the class because the network is less sure about it?

    Returns the mean highest probability for images of the class, and the chance
    that a random image of the class gets a lower one than a random other image
    (0.5: no difference, 1: always lower).
    """
    m = len(classes)
    sure = torch.cat([forward(nets, p.expand(m, *p.shape)).softmax(2).amax(2) for p in x_test.split(1000)], 1)
    mean, spot = [], []
    for i, c in enumerate(classes):
        own, rest = sure[i][y_test == c], sure[i][y_test != c].sort().values
        low = torch.searchsorted(rest, own, right=False)
        high = torch.searchsorted(rest, own, right=True)
        mean.append(own.mean().item())
        spot.append(1 - (low + high).float().mean().item() / 2 / len(rest))
    return mean, spot
