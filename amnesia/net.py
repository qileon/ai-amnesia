"""Many small convolutional networks that are trained at the same time.

A "group" is a dict of weights with one extra first dimension: the network.
The networks in a group never influence each other. Their losses are added up,
so every network gets only its own gradient (tests/test_net.py checks this).
"""
import math

import torch
import torch.nn.functional as F

SHAPES = {
    "conv1.w": (16, 1, 3, 3), "conv1.b": (16,),
    "conv2.w": (32, 16, 3, 3), "conv2.b": (32,),
    "hidden.w": (128, 32 * 7 * 7), "hidden.b": (128,),
    "out.w": (10, 128), "out.b": (10,),
}
OUT = ("out.w", "out.b")
HIDDEN = ("hidden.w", "hidden.b")


def generator(seed):
    return torch.Generator().manual_seed(seed)


def fresh(seed, device="cpu", names=tuple(SHAPES)):
    """Random starting weights for one network, the same rule as PyTorch's layers."""
    gen, weights = generator(seed), {}
    for name in names:
        layer = SHAPES[name.split(".")[0] + ".w"]
        bound = 1 / math.sqrt(math.prod(layer[1:]))
        weights[name] = ((torch.rand(SHAPES[name], generator=gen) * 2 - 1) * bound).to(device)
    return weights


def group(networks):
    return {k: torch.stack([n[k] for n in networks]) for k in networks[0]}


def repeat(nets, times):
    """Every network `times` times in a row: a, a, b, b, ..."""
    return {k: v.repeat_interleave(times, 0) for k, v in nets.items()}


def features(nets, x):
    """x has the shape (networks, images, 1, 28, 28)."""
    m, n = x.shape[:2]
    x = x.transpose(0, 1).reshape(n, m, 28, 28)
    for name in ("conv1", "conv2"):
        w, b = nets[name + ".w"], nets[name + ".b"]
        x = F.max_pool2d(F.relu(F.conv2d(x, w.flatten(0, 1), b.flatten(), padding=1, groups=m)), 2)
    x = x.reshape(n, m, -1).transpose(0, 1)
    return F.relu(torch.baddbmm(nets["hidden.b"][:, None], x, nets["hidden.w"].mT))


def head(nets, f):
    return torch.baddbmm(nets["out.b"][:, None], f, nets["out.w"].mT)


def forward(nets, x):
    return head(nets, features(nets, x))


def cross_entropy(logits, y):
    """One loss per network."""
    m, n = y.shape
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(m, n).mean(1)


def pick(pools, n, gen):
    """n random entries, with repeats, from the pool of every network."""
    r = torch.rand(len(pools), n, generator=gen)
    return torch.stack([p[(r[i] * len(p)).long().to(p.device)] for i, p in enumerate(pools)])


def fit(nets, loss_of, steps, seed, lr, names=tuple(SHAPES), stop=None, every=5):
    """Adam. loss_of(nets, gen) returns one loss per network.

    stop(nets) says which networks are done; those are not changed any more.
    Returns the new networks and the number of steps of each one.
    """
    nets = {k: v.detach().clone().requires_grad_(k in names) for k, v in nets.items()}
    gen = generator(seed)
    opt = torch.optim.Adam([nets[k] for k in names], lr=lr)
    m = len(nets["out.b"])
    done = torch.zeros(m, dtype=torch.bool, device=nets["out.b"].device)
    took = torch.full((m,), steps, device=done.device)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_of(nets, gen).sum().backward()
        old = {k: nets[k].detach().clone() for k in names} if stop else None
        opt.step()
        if stop:
            with torch.no_grad():
                for k in names:
                    nets[k][done] = old[k][done]
                if step % every == 0:
                    now = stop(nets) & ~done
                    took[now] = step
                    done |= now
                    if done.all():
                        break
    return {k: v.detach() for k, v in nets.items()}, took.tolist()


def practise(x, y, pools, n=128):
    """The loss of normal training on random images from each pool."""
    def loss(nets, gen):
        i = pick(pools, n, gen)
        return cross_entropy(forward(nets, x[i]), y[i])
    return loss


@torch.no_grad()
def answers(nets, x, batch=1000):
    """The answer of every network for every image: (networks, images)."""
    m = len(nets["out.b"])
    return torch.cat([forward(nets, part.expand(m, *part.shape)).argmax(2) for part in x.split(batch)], 1)
