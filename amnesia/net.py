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
