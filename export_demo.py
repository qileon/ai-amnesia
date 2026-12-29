"""Train the networks for the browser demo (seed 0) and write them to docs/."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from amnesia.data import load
from amnesia.forget import forget, pools_for
from amnesia.net import OUT, answers, fit, forward, fresh, group, practise
from amnesia.remember import full_last_layer
from run_all import CLASSES, STEPS

SEED = 0
IMAGES = 12
DOCS = Path("docs")


def b64(array):
    return base64.b64encode(array.tobytes()).decode()


def pack(w):
    """Weights as whole numbers from -127 to 127, with one scale per neuron or filter."""
    w = w.cpu().numpy()
    if w.ndim == 1:
        return {"f32": b64(w.astype("<f4"))}
    flat = w.reshape(len(w), -1)
    scale = np.maximum(np.abs(flat).max(1), 1e-9) / 127
    return {"i8": b64(np.round(flat / scale[:, None]).astype("i1")), "scale": b64(scale.astype("<f4"))}


def pack_net(nets, i, names=None):
    return {k: pack(nets[k][i]) for k in (names or nets)}


def write(name, payload):
    text = f'(self.DEMO = self.DEMO || {{}})["{name}"] = {json.dumps(payload, separators=(",", ":"))};\n'
    (DOCS / f"{name}.js").write_text(text, newline="\n")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, x_test, y_test = load("mnist", device)
    rest, _ = pools_for(CLASSES, y)
    before, _ = fit(group([fresh(SEED, device)]), practise(x, y, [torch.arange(len(y), device=device)]),
                    STEPS, SEED, 1e-3)
    ten = {k: v.expand(10, *v.shape[1:]) for k, v in before.items()}
    never, _ = fit(group([fresh(SEED + 1000, device)] * 10), practise(x, y, rest), STEPS, SEED + 1000, 1e-3)
    forgot, _ = forget(ten, "wrong_labels_long", CLASSES, x, y, SEED)
    new = {"never": full_last_layer(never, CLASSES, x, y, SEED),
           "forgot": full_last_layer(forgot, CLASSES, x, y, SEED)}
    nets = {"never": never, "forgot": forgot}

    # The first images of every digit in the test set, not selected.
    show = torch.stack([(y_test == c).nonzero()[:IMAGES, 0] for c in CLASSES])
    pixels = (x_test[show.flatten()] * 255).round().to(torch.uint8).cpu().numpy()

    def share(group_, c, i):
        own = x_test[y_test == c]
        one = {k: v[i:i + 1] for k, v in group_.items()}
        return round((answers(one, own) == c).float().mean().item(), 4)

    write("base", {"net": pack_net(before, 0), "images": b64(pixels), "perDigit": IMAGES,
                   "count": torch.bincount(y_test).tolist(),
                   "read": [share(before, c, 0) for c in CLASSES]})
    check = {}
    for c in CLASSES:
        write(f"digit{c}", {n: {"net": pack_net(nets[n], c), "newLast": pack_net(new[n], c, OUT),
                                "read": share(nets[n], c, c), "readNew": share(new[n], c, c)}
                            for n in nets})
        images = x_test[show[c]][None]
        with torch.no_grad():
            def p(group_, i):
                return forward({k: v[i:i + 1] for k, v in group_.items()}, images)[0].softmax(1).cpu().numpy().round(4).tolist()
            check[c] = {"before": p(before, 0), **{n: p(nets[n], c) for n in nets},
                        **{n + "New": p(new[n], c) for n in nets}}
    Path("tests/expected.json").write_text(json.dumps(check, separators=(",", ":")))
    for f in sorted(DOCS.glob("*.js")):
        print(f.name, f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
