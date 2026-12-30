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
