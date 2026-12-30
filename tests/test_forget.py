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


class RememberTest(unittest.TestCase):
    def test_relearn_only_uses_the_few_images_it_was_given(self):
        x, y = toy()
        nets = group([fresh(0), fresh(1)])
        few = [(y == c).nonzero()[:, 0][:3] for c in (7, 2)]
        bad = x.clone()
        for c, f in zip((7, 2), few):
            hidden = (y == c).nonzero()[:, 0][3:]
            bad[hidden] = 55.0
        with mock.patch.object(R, "CHECKPOINTS", (0, 1, 2)):
            # Each network may see the other class in full, so test one at a time.
            for i, c in enumerate((7, 2)):
                one = {k: v[i:i + 1] for k, v in nets.items()}
                bad = x.clone()
                bad[(y == c).nonzero()[:, 0][3:]] = 55.0
                a = R.relearn(one, [c], [few[i]], (1, 3), x, y, x[:50], y[:50], 0, lr=1e-2)
                b = R.relearn(one, [c], [few[i]], (1, 3), bad, y, x[:50], y[:50], 0, lr=1e-2)
                self.assertEqual(a, b)
                self.assertEqual(len(a[1]["recall"][0]), 3)

    def test_recall_and_others(self):
        x, y = toy(100)
        nets = group([fresh(0)] * 2)
        nets["out.w"] = torch.zeros_like(nets["out.w"])
        nets["out.b"] = torch.zeros_like(nets["out.b"])
        nets["out.b"][:, 7] = 1.0  # always answers 7
        self.assertEqual(R.recall(nets, [7, 2], x, y), [1.0, 0.0])
        a, b = R.others(nets, [7, 2], x, y)
        self.assertEqual(a, 0.0)
        self.assertAlmostEqual(b, 1 / 9, places=5)

    def test_telltale(self):
        x, y = toy(100)
        x = torch.zeros_like(x)
        nets = group([fresh(0)])
        self.assertAlmostEqual(R.telltale(nets, [7], x, y)[1][0], 0.5, places=5)
        # Bright images of the class push the network to a sure answer, black ones do not.
        x[y != 7] = 1.0
        nets["out.w"] = nets["out.w"] * 50
        mean, spot = R.telltale(nets, [7], x, y)
        self.assertAlmostEqual(spot[0], 1.0, places=5)
        self.assertLess(mean[0], 0.5)

    def test_repeat_keeps_copies_next_to_each_other(self):
        r = repeat(group([fresh(0), fresh(1)]), 2)
        self.assertTrue(torch.equal(r["out.b"][0], r["out.b"][1]))
        self.assertFalse(torch.equal(r["out.b"][1], r["out.b"][2]))


if __name__ == "__main__":
    unittest.main()
