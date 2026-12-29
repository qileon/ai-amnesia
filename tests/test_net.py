import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from amnesia.net import answers, cross_entropy, fit, forward, fresh, group, pick, practise


def toy(n=200):
    gen = torch.Generator().manual_seed(1)
    return torch.rand(n, 1, 28, 28, generator=gen), torch.arange(n) % 10


class NetTest(unittest.TestCase):
    def test_same_numbers_as_normal_pytorch_layers(self):
        nets = group([fresh(0), fresh(1)])
        x, _ = toy(6)
        out = forward(nets, x.expand(2, *x.shape))
        for i in range(2):
            h = x
            for name in ("conv1", "conv2"):
                h = F.max_pool2d(F.relu(F.conv2d(h, nets[name + ".w"][i], nets[name + ".b"][i], padding=1)), 2)
            h = F.relu(F.linear(h.flatten(1), nets["hidden.w"][i], nets["hidden.b"][i]))
            want = F.linear(h, nets["out.w"][i], nets["out.b"][i])
            self.assertTrue(torch.allclose(out[i], want, atol=1e-5))

    def test_starting_weights_have_the_range_of_pytorch(self):
        w = fresh(3)["hidden.w"]
        self.assertAlmostEqual(w.abs().max().item(), nn.Linear(32 * 49, 128).weight.abs().max().item(), places=3)

    def test_networks_in_a_group_do_not_influence_each_other(self):
        x, y = toy()
        pools = [torch.arange(100), torch.arange(100, 200)]

        def loss(nets, gen):
            i = pick(pools, 16, gen)[: len(nets["out.b"])]
            return cross_entropy(forward(nets, x[i]), y[i])

        both, _ = fit(group([fresh(0), fresh(1)]), loss, 5, 0, 1e-3)
        alone, _ = fit(group([fresh(0)]), loss, 5, 0, 1e-3)
        for k in both:
            self.assertTrue(torch.allclose(both[k][0], alone[k][0], atol=1e-5), k)

    def test_a_network_that_is_done_does_not_change(self):
        x, y = toy()
        pools = [torch.arange(200)] * 2
        start = group([fresh(0), fresh(1)])
        saved = {}

        def stop(nets):
            if not saved:
                saved.update({k: v.detach().clone() for k, v in nets.items()})
            return torch.tensor([True, False])

        end, took = fit(start, practise(x, y, pools, 16), 20, 0, 1e-3, stop=stop)
        self.assertEqual(took, [5, 20])
        self.assertTrue(torch.equal(end["out.w"][0], saved["out.w"][0]))
        self.assertFalse(torch.equal(end["out.w"][1], saved["out.w"][1]))
        self.assertTrue(torch.equal(start["out.w"], group([fresh(0), fresh(1)])["out.w"]))

    def test_answers(self):
        x, _ = toy(30)
        self.assertEqual(answers(group([fresh(0)] * 3), x, 7).shape, (3, 30))


if __name__ == "__main__":
    unittest.main()
