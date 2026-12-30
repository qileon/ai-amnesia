"""Draw the figures and write docs/results.md from the files in results/."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT, QUIET, LINE = "#16181d", "#5c626e", "#d5d8de"
CONTROL, OTHER, LONG = "#16181d", "#8a919d", "#1a7f37"
TITLES = {"mnist": "Digits (MNIST)", "fashion": "Clothes (Fashion-MNIST)"}
NAMES = {
    "never_saw": "Never saw it",
    "never_saw_same_start": "Never saw it, same start",
    "rebuild": "Rebuild the last two layers",
    "last_layer": "Replace the last layer",
    "practice_rest": "Practise only the rest",
    "push_away_quick": "Push away, quick",
    "wrong_labels_quick": "Wrong labels, quick",
    "wrong_labels_long": "Wrong labels, long",
}
SHOWN = [n for n in NAMES if n != "never_saw_same_start"]
FEW = "10"
MIDDLE = 50


def load(folder):
    runs = {}
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        runs.setdefault(r["dataset"], []).append(r)
    return dict(sorted(runs.items(), reverse=True))


def per_seed(runs, get):
    """One number per seed: the mean over the ten classes."""
    return np.array([np.mean(get(r)) for r in runs])


def probe(runs, n):
    return per_seed(runs, lambda r: r["networks"][n]["probe"])


def relearned(runs, n, kind="relearn", few=FEW, step=MIDDLE):
    return per_seed(runs, lambda r: np.array(r["networks"][n][kind][few]["recall"])[:, r["checkpoints"].index(step)])


def colour(n):
    return CONTROL if n == "never_saw" else LONG if n == "wrong_labels_long" else OTHER


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0, colors=QUIET)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def dots(ax, runs, get, title, low):
    for i, n in enumerate(SHOWN):
        v = get(runs, n) * 100
        ax.plot([low, 100], [i, i], color=LINE, lw=0.8, zorder=0)
        ax.scatter(v, np.full(len(v), i), s=26, color=colour(n), alpha=0.35, lw=0)
        ax.scatter(v.mean(), i, s=75, color=colour(n), zorder=3, edgecolor="white", lw=1.2)
        ax.annotate(f"{v.mean():.1f}" if low else f"{v.mean():.0f}", (v.mean(), i), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.set_xlim(low - (100 - low) * 0.04, 100 + (100 - low) * 0.04)
    ax.set_yticks(range(len(SHOWN)), [NAMES[n] for n in SHOWN], fontsize=10.5, color=TEXT)
    ax.set_ylim(len(SHOWN) - 0.5, -0.7)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    clean(ax)


def two_tests(data):
    for name, runs in data.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"wspace": 0.12})
        low = 94 if name == "mnist" else 70
        dots(axes[0], runs, relearned, f"Test 1: recognised after {MIDDLE} steps\nwith {FEW} images of the class", 0)
        dots(axes[1], runs, probe, "Test 2: recognised with a new last layer\n(scale starts at %d%%)" % low, low)
        fig.suptitle(f"{TITLES[name]}: two tests for what is left of a forgotten class",
                     x=0.125, y=1.04, ha="left", fontsize=13.5, fontweight="bold", color=TEXT)
        save(fig, f"two_tests_{name}")


def curves(data):
    runs = data["mnist"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, gridspec_kw={"wspace": 0.08})
    style = {"never_saw": (CONTROL, "-"), "practice_rest": ("#2a78d6", "-"), "push_away_quick": ("#4a3aa7", "-"),
             "last_layer": (OTHER, "--"), "wrong_labels_long": (LONG, "-")}
    for ax, kind, title in ((axes[0], "relearn", "As they are"),
                            (axes[1], "relearn_equal", "After all of them got a new last layer\nthat never saw the class")):
        for n, (c, line) in style.items():
            v = np.mean([np.array(r["networks"][n][kind][FEW]["recall"]).mean(0) for r in runs], 0) * 100
            ax.plot(runs[0]["checkpoints"], v, color=c, ls=line, lw=2, label=NAMES[n])
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Training steps", color=QUIET)
        ax.grid(axis="y", color=LINE, lw=0.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper center",
               ncol=len(style), bbox_to_anchor=(0.5, -0.03), columnspacing=1.6)
    axes[0].set_ylabel("Forgotten digit recognised", color=QUIET)
    fig.suptitle(f"Learning a digit again from {FEW} images", x=0.125, y=1.05, ha="left", fontsize=13.5,
                 fontweight="bold", color=TEXT)
    save(fig, "relearning")


def by_class(data):
    names = {"mnist": [str(d) for d in range(10)],
             "fashion": ["T-shirt", "Trousers", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.3})
    for ax, (name, runs) in zip(axes, data.items()):
        a = np.mean([r["networks"]["never_saw"]["probe"] for r in runs], 0) * 100
        b = np.mean([r["networks"]["wrong_labels_long"]["probe"] for r in runs], 0) * 100
        order = np.argsort(a - b)
        ax.hlines(range(10), a[order], b[order], color=LINE, lw=3, zorder=1)
        ax.scatter(a[order], range(10), s=60, color=CONTROL, zorder=2, label=NAMES["never_saw"])
        ax.scatter(b[order], range(10), s=60, color=LONG, zorder=3, label=NAMES["wrong_labels_long"])
        ax.set_yticks(range(10), [names[name][i] for i in order], color=TEXT)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.set_title(TITLES[name], loc="left", fontsize=11, color=TEXT)
        clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("Recognised with a new last layer, for each forgotten class", x=0.125, y=1.02, ha="left",
                 fontsize=13.5, fontweight="bold", color=TEXT)
    save(fig, "by_class")


def pm(v):
    return f"{100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f}" if len(v) > 1 else f"{100 * v.mean():.1f}"


def report(data):
    out = ["# Results", "", "Means and standard deviations over the seeds, in percent. Every seed is the mean of ten "
           "networks, one for each forgotten class.", ""]
    for name, runs in data.items():
        first = runs[0]["networks"]
        out += [f"## {TITLES[name]}, {len(runs)} seeds", "",
                f"The original networks recognise {pm(per_seed(runs, lambda r: r['original']['recall']))} of the test images.", "",
                "| Network | Class recognised | Other classes | New last layer | How sure about the class | Spotted by low sureness | Steps |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for n in NAMES:
            def g(key):
                return pm(per_seed(runs, lambda r: r["networks"][n][key])) if key in first[n] else "-"
            steps = "-" if "steps" not in first[n] else f"{np.mean([r['networks'][n]['steps'] for r in runs]):.0f}"
            out.append(f"| {NAMES[n]} | {g('recall')} | {g('others')} | {g('probe')} | {g('sure')} | {g('spot')} | {steps} |")
        for kind, title in (("relearn", "Learning the class again"),
                            ("relearn_equal", "Learning the class again, after every network got a new last layer that never saw the class")):
            out += ["", f"### {title}", "", "Class recognised after 20, 50 and 100 steps. Last column: other classes after 100 steps with 10 images.", "",
                    "| Network | 1 image | 10 images | 100 images | Other classes |", "| --- | --- | --- | --- | --- |"]
            for n in NAMES:
                cells = [" / ".join(f"{100 * relearned(runs, n, kind, few, s).mean():.0f}" for s in (20, 50, 100)) for few in ("1", "10", "100")]
                out.append(f"| {NAMES[n]} | " + " | ".join(cells) + f" | {pm(per_seed(runs, lambda r: r['networks'][n][kind]['10']['others']))} |")
        base = probe(runs, "never_saw")
        out += ["", "### New last layer compared with the network that never saw the class", "",
                "Difference in points for the same seed, and the number of seeds where it is higher.", "",
                "| Network | Difference | Higher |", "| --- | --- | --- |"]
        for n in NAMES:
            if n != "never_saw":
                d = probe(runs, n) - base
                out.append(f"| {NAMES[n]} | {pm(d)} | {(d > 0).sum()} of {len(d)} |")
        out.append("")
    Path("docs/results.md").write_text("\n".join(out), encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    data = load(parser.parse_args().results)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    two_tests(data)
    curves(data)
    by_class(data)
    report(data)


if __name__ == "__main__":
    main()
