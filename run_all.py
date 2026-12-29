"""Run the experiment. One JSON file per dataset and seed; finished files are skipped."""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from amnesia.data import load
from amnesia.forget import METHODS, forget, new_last_layer, pools_for
from amnesia.net import answers, fit, fresh, generator, group, practise
from amnesia.remember import CHECKPOINTS, others, probe, recall, relearn, telltale

EXAMPLES = (1, 10, 100)
STEPS = 2000
CLASSES = list(range(10))


def measure(nets, few, data, seed):
    x, y, x_test, y_test = data
    said = answers(nets, x_test)
    equal, _ = new_last_layer(nets, CLASSES, x, y, seed)
    sure, spot = telltale(nets, CLASSES, x_test, y_test)
    return {
        "recall": recall(nets, CLASSES, x_test, y_test),
        "others": others(nets, CLASSES, x_test, y_test),
        "answers": [torch.bincount(said[c][y_test == c], minlength=10).tolist() for c in CLASSES],
        "sure": sure,
        "spot": spot,
        "probe": probe(nets, CLASSES, x, y, x_test, y_test, seed),
        # As it is, and after every network got a new last layer in the same way.
        # The second one compares only what is left in the layers before it.
        "relearn": relearn(nets, CLASSES, few, EXAMPLES, *data, seed),
        "relearn_equal": relearn(equal, CLASSES, few, EXAMPLES, *data, seed),
    }


def run(dataset, seed, data):
    x, y, x_test, y_test = data
    device = x.device
    rest, own = pools_for(CLASSES, y)
    # The same few images are used for every network.
    few = [p[torch.randperm(len(p), generator=generator(seed * 100 + c)).to(device)][:max(EXAMPLES)]
           for c, p in enumerate(own)]
    everything = [torch.arange(len(y), device=device)]
    original, _ = fit(group([fresh(seed, device)]), practise(x, y, everything), STEPS, seed, 1e-3)
    original = {k: v.expand(10, *v.shape[1:]) for k, v in original.items()}
    result = {"dataset": dataset, "seed": seed, "checkpoints": CHECKPOINTS,
              "original": {"recall": recall(original, CLASSES, x_test, y_test),
                           "others": others(original, CLASSES, x_test, y_test)},
              "networks": {}}
    # The comparison: networks that never saw the class. Once with other starting
    # weights than the original network and once with the same ones.
    for name, start in (("never_saw", seed + 1000), ("never_saw_same_start", seed)):
        nets, _ = fit(group([fresh(start, device)] * 10), practise(x, y, rest), STEPS, start, 1e-3)
        result["networks"][name] = measure(nets, few, data, seed)
    for method in METHODS:
        nets, steps = forget(original, method, CLASSES, x, y, seed)
        result["networks"][method] = {"steps": steps, **measure(nets, few, data, seed)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["mnist", "fashion"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for dataset in args.datasets:
        data = load(dataset, device)
        for seed in args.seeds:
            path = out / f"{dataset}_s{seed}.json"
            if path.exists():
                continue
            begin = time.time()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(run(dataset, seed, data)))
            os.replace(tmp, path)
            print(f"{path.name} {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
