"""Thesis copies of the paper's chart figures, drawn for the CSULA/ProQuest format.

Usage: python3 thesis/figures/src/make_thesis_figs.py   (writes into thesis/figures/)

ProQuest review (Dec 2026): all text in the thesis must be one font at 12 pt. These figures
use Times (Nimbus Roman, the body font) at 12 pt and are drawn 6.0 in wide, the thesis
text width, so LaTeX places them at full size and the 12 pt text is not scaled down.
The counts are the same as paper/figures/src/make_refocus_figs.py; nothing here is new data.
Files in thesis/figures/ take precedence over paper/figures/ in the thesis build.
"""
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parents[1]
WIDTH = 6.0  # inches, = \textwidth of the thesis
FS = 12
plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes"],
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 3,  # Nimbus Roman is an OpenType (CFF) font; Type 42 needs TrueType
})


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def save(fig, name):
    # No bbox_inches="tight": the page keeps its 6.0 in width, so LaTeX does not rescale it.
    fig.savefig(OUT / name)
    plt.close(fig)


C = {"base": "#8c8c8c", "ctrl": "#2b8a3e", "upper": "#74b816", "syntax": "#c92a2a", "train": "#e67700"}

# ---- Figure: ladder (n=200) ----
rows = [  # label, correct, kind
    ("Native API", 54, "base"),
    ("JSON text", 61, "base"),
    ("JSON text + stop on repeats", 65, "ctrl"),
    ("JSON text + state summary", 68, "ctrl"),
    ("Minimal recipe", 71, "ctrl"),
    ("Vote of five (~7x time)", 73, "upper"),
    ("Full stack (first run)", 77, "ctrl"),
    ("Constrained decoding", 21, "syntax"),
    ("Tool-name automaton", 27, "syntax"),
    ("Best fine-tune (SFT)", 30, "train"),
    ("Preference-tuned (DPO)", 53, "train"),
    ("Full stack + compact tool list\n(best of 2 runs)", 88, "ctrl"),
]
order = [7, 8, 9, 10, 0, 1, 2, 3, 5, 4, 6, 11]
fig = plt.figure(figsize=(WIDTH, 6.4))
ax = fig.add_axes([0.40, 0.27, 0.42, 0.71])
for y, i in enumerate(order):
    lab, k, kind = rows[i]
    acc = 100 * k / 200
    lo, hi = wilson(k, 200)
    hl = lab == "Full stack (first run)"
    ax.barh(y, acc, color=C[kind], height=0.65, edgecolor="black" if hl else "none", linewidth=1.8 if hl else 0)
    ax.errorbar(acc, y, xerr=[[acc - lo], [hi - acc]], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.text(hi + 1.6, y, f"{k}/200 = {acc:.1f}%", va="center", fontweight="bold" if hl else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=5, clip_on=False)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([rows[i][0] for i in order])
for t in ax.get_yticklabels():
    if t.get_text() == "Full stack (first run)":
        t.set_fontweight("bold")
ax.axvline(100 * 61 / 200, color="black", ls=":", lw=0.9, zorder=1)
ax.set_xlim(0, 60)
ax.set_xticks([0, 20, 40, 60])
ax.set_ylim(-0.55, len(order) - 0.35)
fig.text(0.5, 0.205, "Tasks fully correct, % of 200\n(error bars: Wilson 95% interval)", ha="center", va="top")
fig.legend(handles=[Patch(color=C[k], label=l) for k, l in [
    ("base", "Output format only"), ("ctrl", "Harness control"), ("upper", "Majority vote (costly)"),
    ("syntax", "Forced valid syntax"), ("train", "Training")]]
    + [Line2D([], [], color="black", ls=":", lw=0.9, label="JSON-text baseline")],
    loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, columnspacing=1.5, handlelength=1.4)
save(fig, "ladder_n200.pdf")

# ---- Figure: 20-task gate ----
g = [("Untuned\n(bar)", 17, "ctrl"), ("Rebuilt\nmix", 2, "train"),
     ("Rebuilt,\nno card", 1, "train"), ("Rebuilt,\nlayout", 2, "train"),
     ("Null\ntest", 15, "base"), ("Self-\ndistill", 8, "train"),
     ("Self-\ndistill,\nstops\ncap", 14, "train"), ("Self-\ndistill,\nlook-\nups", 12, "train")]
fig = plt.figure(figsize=(WIDTH, 3.6))
ax = fig.add_axes([0.11, 0.33, 0.88, 0.64])
for x, (lab, k, kind) in enumerate(g):
    lo, hi = wilson(k, 20)
    ax.bar(x, k, color=C[kind], width=0.65)
    ax.errorbar(x, k, yerr=[[k - lo / 5], [hi / 5 - k]], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.text(x, hi / 5 + 0.35, f"{k}/20", ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5)
ax.axhline(17, color="black", ls=":", lw=0.9)
ax.text(2.0, 17.6, "pass bar = 17/20", ha="center", va="bottom")
ax.set_xticks(range(len(g)))
ax.set_xticklabels([x[0] for x in g])
ax.set_ylim(0, 23)
ax.set_ylabel("Tasks passed (of 20)")
save(fig, "gate20.pdf")

# ---- Figure: failure anatomy (primary label per failed task) ----
f = [  # label, empty, under, state
    ("Native\nAPI", 59, 19, 68), ("JSON\ntext", 41, 38, 60), ("State\nsummary", 31, 37, 64),
    ("Minimal\nrecipe", 17, 41, 71), ("Full\nstack*", 20, 35, 68), ("Vote\nof five", 36, 38, 53),
    ("Constr.\ndecod.", 14, 70, 95), ("Name\nautom.", 17, 54, 102), ("Best\nSFT", 2, 59, 109)]
fig = plt.figure(figsize=(WIDTH, 3.5))
ax = fig.add_axes([0.105, 0.20, 0.89, 0.67])
xs = range(len(f))
b = [0] * len(f)
for j, (name, col) in enumerate([("Empty turn", "#adb5bd"), ("Under-call", "#f08c00"), ("State mismatch", "#1971c2")]):
    v = [r[j + 1] for r in f]
    ax.bar(xs, v, bottom=b, color=col, width=0.65, label=name)
    b = [p + q for p, q in zip(b, v)]
for x, t in zip(xs, b):
    ax.text(x, t + 3, str(t), ha="center")
ax.set_xticks(list(xs))
ax.set_xlim(-0.45, len(f) - 0.55)
ax.set_xticklabels([r[0] for r in f])
for t in ax.get_xticklabels():
    if t.get_text().startswith("Full"):
        t.set_fontweight("bold")
ax.set_ylabel("Failed tasks (of 200)")
ax.set_ylim(0, 200)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0)
save(fig, "failure_anatomy.pdf")
print("wrote", OUT / "ladder_n200.pdf", OUT / "gate20.pdf", OUT / "failure_anatomy.pdf")
