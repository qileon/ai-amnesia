import unittest
from unittest import mock

import torch

from amnesia import forget as F, remember as R
from amnesia.net import fresh, group, repeat


def toy(n=400):
    gen = torch.Generator().manual_seed(2)
    return torch.rand(n, 1, 28, 28, generator=gen), torch.arange(n) % 10


class ForgetTest(unittest.TestCase):
    def setUp(self):
        self.x, self.y = toy()
        self.nets = group([fresh(0)] * 2)
        patcher = mock.patch.object(F, "STEPS", 3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_pools_split_the_images(self):
        rest, gone = F.pools_for([7, 2], self.y)
        self.assertTrue((self.y[gone[0]] == 7).all() and (self.y[rest[0]] != 7).all())
        self.assertEqual(len(rest[1]) + len(gone[1]), len(self.y))

    def test_these_methods_never_look_at_the_class(self):
        # Broken images of the class must not change the result.
        bad = self.x.clone()
        bad[self.y == 7] = 123.0
        for method in ("last_layer", "practice_rest", "rebuild"):
            with self.subTest(method):
                a, _ = F.forget(self.nets, method, [7, 7], self.x, self.y, 0)
                b, _ = F.forget(self.nets, method, [7, 7], bad, self.y, 0)
                self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_only_the_right_layers_change(self):
        last, _ = F.forget(self.nets, "last_layer", [7, 2], self.x, self.y, 0)
        changed = {k for k in last if not torch.equal(last[k], self.nets[k])}
        self.assertEqual(changed, {"out.w", "out.b"})

    def test_every_method_runs_and_leaves_the_original_alone(self):
        before = {k: v.clone() for k, v in self.nets.items()}
        for method in F.METHODS:
            F.forget(self.nets, method, [7, 2], self.x, self.y, 0)
        self.assertTrue(all(torch.equal(before[k], self.nets[k]) for k in before))
