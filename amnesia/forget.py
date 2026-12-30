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


def forget(nets, method, classes, x, y, seed):
    """Returns the changed networks and the number of steps each one took."""
    rest, gone = pools_for(classes, y)
    c = torch.tensor(classes, device=x.device)[:, None]
    check = x[torch.stack([g[:1000] for g in gone])]

    def forgotten(n):
        with torch.no_grad():
            return (forward(n, check).argmax(2) == c).float().mean(1) <= 0.01

    def wrong_labels(n, gen):
        i, j = pick(rest, 64, gen), pick(gone, 64, gen)
        # 1 to 9 added to the class: every label except the right one.
        wrong = (c + torch.randint(1, 10, j.shape, generator=gen).to(c.device)) % 10
        out = forward(n, x[torch.cat([i, j], 1)])
        return cross_entropy(out[:, :64], y[i]) + cross_entropy(out[:, 64:], wrong)

    def push_away(n, gen):
        i, j = pick(rest, 64, gen), pick(gone, 64, gen)
        out = forward(n, x[torch.cat([i, j], 1)])
        p = out[:, 64:].softmax(2).gather(2, c[:, None].expand(-1, 64, 1))[..., 0]
        return cross_entropy(out[:, :64], y[i]) - torch.log1p(-p.clamp(max=0.9999)).mean(1)

    if method == "last_layer":
        return new_last_layer(nets, classes, x, y, seed)
    if method == "practice_rest":
        return fit(nets, practise(x, y, rest), STEPS, seed, 1e-3)
    if method == "wrong_labels_quick":
        return fit(nets, wrong_labels, STEPS, seed, 1e-3, stop=forgotten)
    if method == "wrong_labels_long":
        return fit(nets, wrong_labels, STEPS, seed, 1e-3)
    if method == "push_away_quick":
        return fit(nets, push_away, STEPS, seed, 1e-3, stop=forgotten)
    if method == "rebuild":
        # Keep the two convolution layers and start the other two layers again.
        new = group([fresh(seed + 6000, x.device, HIDDEN + OUT)] * len(classes))
        return fit({**nets, **new}, practise(x, y, rest), STEPS, seed, 1e-3)
    raise ValueError(method)
