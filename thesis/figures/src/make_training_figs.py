"""Figures for the thesis training chapter (Chapter 6).

Usage: python3 thesis/figures/src/make_training_figs.py   (writes into thesis/figures/)

Every count below is copied from a recorded result; nothing is new data.
Sources (repo branch thesis/training unless noted):
  docs/TRAINING_RESULTS_LOG.md sections 4, 4b, 6, 8, 8b (pipeline counts),
  section 5 (untuned screening runs 59, 61, 54), section 10 (direct-answer adapter 118, 118),
  section 12 (reasoning-first adapter 114, 113), section 14 (registered 200-task test:
  untuned 88, 89; direct-answer adapter 69, 69), section 19 (exploratory single runs:
  untuned thinking off 48; reasoning-first adapter 92), and G4B_RESULT.json in the Mac backup
  ~/thesis-backups/2026-11-12-g4b-session2 (exploratory matched test: untuned 88, 89;
  reasoning-first adapter 90, 92).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1]
# ProQuest review (Dec 2026): all text in one font at 12 pt. Times (Nimbus Roman, the body font)
# at 12 pt, drawn 6.0 in wide (the thesis text width) so LaTeX does not scale the text down.
WIDTH = 6.0
FS = 12
plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes"],
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 3,  # Nimbus Roman is an OpenType (CFF) font; Type 42 needs TrueType
})
C = {"base": "#8c8c8c", "train": "#e67700", "box": "#f1f3f5", "edge": "#495057"}

# ---------------------------------------------------------------- pipeline
steps = [
    ("Teacher writes tasks", "10,302 / 10,002\nattempts"),
    ("Task runs in the\nbenchmark's\nbackend", "824 / 393\nvalid tasks"),
    ("Duplicates\nremoved", "734 / 368"),
    ("State checks and\nmodel judge", "481 / 270"),
    ("Teacher solves it\nin the student's\nharness; checker\naccepts", "344 / 195"),
    ("Held-out and\nprovenance filters", "324 / 177\n= 501 tasks"),
]
fig = plt.figure(figsize=(WIDTH, 3.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 3); ax.set_ylim(0, 2.2); ax.axis("off")
w, h = 0.86, 0.86
pos = [(0.07, 1.10), (1.07, 1.10), (2.07, 1.10), (2.07, 0.04), (1.07, 0.04), (0.07, 0.04)]
for (title, count), (x, y) in zip(steps, pos):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.04",
                                facecolor=C["box"], edgecolor=C["edge"], lw=0.9))
    ax.text(x + w / 2, y + h - 0.05, title, ha="center", va="top")
    ax.text(x + w / 2, y + 0.05, count, ha="center", va="bottom", fontweight="bold")
arrow = dict(arrowstyle="-|>", color=C["edge"], lw=1.0, mutation_scale=10)
ax.annotate("", xy=(1.07, 1.53), xytext=(0.07 + w, 1.53), arrowprops=arrow)
ax.annotate("", xy=(2.07, 1.53), xytext=(1.07 + w, 1.53), arrowprops=arrow)
ax.annotate("", xy=(2.07 + w / 2, 0.04 + h), xytext=(2.07 + w / 2, 1.10), arrowprops=arrow)
ax.annotate("", xy=(1.07 + w, 0.47), xytext=(2.07, 0.47), arrowprops=arrow)
ax.annotate("", xy=(0.07 + w, 0.47), xytext=(1.07, 0.47), arrowprops=arrow)
ax.text(1.5, 2.17, "Counts: first batch / second batch", ha="center", va="top", style="italic")
# No bbox_inches="tight": the page keeps its 6.0 in width, so LaTeX does not rescale it.
fig.savefig(OUT / "training_pipeline.pdf")
plt.close(fig)

# ---------------------------------------------------------------- results
# (label, kind, [(score, registered?)])
screen = [
    ("Untuned, thinking on", "base", [(59, True), (61, True)]),
    ("Untuned, thinking off", "base", [(54, True)]),
    ("Direct-answer adapter,\nthinking off", "train", [(118, True), (118, True)]),
    ("Reasoning-first adapter,\nthinking on", "train", [(114, True), (113, True)]),
]
bfcl = [
    ("Untuned, thinking on", "base", [(88, True), (89, True), (88, False), (89, False)]),
    ("Untuned, thinking off", "base", [(48, False)]),
    ("Direct-answer adapter,\nthinking off", "train", [(69, True), (69, True)]),
    ("Reasoning-first adapter,\nthinking on", "train", [(92, False), (90, False), (92, False)]),
]


def dots(ax, rows, n, bar=None):
    for y, (lab, kind, runs) in enumerate(rows):
        k = len(runs)
        for i, (score, reg) in enumerate(runs):
            yy = y + (i - (k - 1) / 2) * 0.17
            ax.plot(score, yy, "o", ms=6.5, mfc=C[kind] if reg else "white", mec=C[kind], mew=1.5, zorder=4)
        ax.text(max(s for s, _ in runs) + n * 0.04, y, ", ".join(str(s) for s, _ in runs),
                va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(0, n)
    if bar is not None:
        ax.axvline(bar, color="black", ls=":", lw=0.9, zorder=1)
    ax.grid(axis="x", color="#e9ecef", lw=0.7, zorder=0)


fig = plt.figure(figsize=(WIDTH, 6.9))
a1 = fig.add_axes([0.40, 0.665, 0.50, 0.30])
a2 = fig.add_axes([0.40, 0.235, 0.50, 0.30])
dots(a1, screen, 155, bar=70)
a1.text(72, -0.35, "screening bar = 70", va="center")
fig.text(0.5, 0.605, "(a) Screening bank: tasks solved of 155 synthetic tasks\nfrom the teacher's generator", ha="center", va="top")
dots(a2, bfcl, 200)
fig.text(0.5, 0.175, "(b) Benchmark: tasks solved of the 200 BFCL tasks,\nbest harness (full stack + compact list)", ha="center", va="top")
fig.legend(handles=[
    Line2D([], [], marker="o", ls="", ms=7, mfc="#495057", mec="#495057", label="Registered rule or test"),
    Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="#495057", mew=1.5, label="Exploratory run"),
    Line2D([], [], marker="s", ls="", ms=7, color=C["base"], label="Untuned model"),
    Line2D([], [], marker="s", ls="", ms=7, color=C["train"], label="Trained adapter"),
], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
    handletextpad=0.3, columnspacing=1.5)
fig.savefig(OUT / "training_results.pdf")
plt.close(fig)
print("wrote", OUT / "training_pipeline.pdf", OUT / "training_results.pdf")
