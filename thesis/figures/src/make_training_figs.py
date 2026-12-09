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
plt.rcParams.update({
    "font.size": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
C = {"base": "#8c8c8c", "train": "#e67700", "box": "#f1f3f5", "edge": "#495057"}

# ---------------------------------------------------------------- pipeline
steps = [
    ("Teacher writes tasks", "10,302 / 10,002\nattempts"),
    ("Task runs in the\nbenchmark's backend", "824 / 393\nvalid tasks"),
    ("Duplicates removed", "734 / 368"),
    ("State checks and\nmodel judge", "481 / 270"),
    ("Teacher solves it in the\nstudent's harness;\nchecker accepts", "344 / 195"),
    ("Held-out and\nprovenance filters", "324 / 177\n= 501 tasks"),
]
fig, ax = plt.subplots(figsize=(6.5, 2.9))
ax.set_xlim(0, 3); ax.set_ylim(0, 2.12); ax.axis("off")
w, h = 0.86, 0.78
pos = [(0.07, 1.12), (1.07, 1.12), (2.07, 1.12), (2.07, 0.12), (1.07, 0.12), (0.07, 0.12)]
for (title, count), (x, y) in zip(steps, pos):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.04",
                                facecolor=C["box"], edgecolor=C["edge"], lw=0.9))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=8.6)
    ax.text(x + w / 2, y + 0.07, count, ha="center", va="bottom", fontsize=9.2, fontweight="bold")
arrow = dict(arrowstyle="-|>", color=C["edge"], lw=1.0, mutation_scale=10)
ax.annotate("", xy=(1.07, 1.51), xytext=(0.07 + w, 1.51), arrowprops=arrow)
ax.annotate("", xy=(2.07, 1.51), xytext=(1.07 + w, 1.51), arrowprops=arrow)
ax.annotate("", xy=(2.07 + w / 2, 0.12 + h), xytext=(2.07 + w / 2, 1.12), arrowprops=arrow)
ax.annotate("", xy=(1.07 + w, 0.51), xytext=(2.07, 0.51), arrowprops=arrow)
ax.annotate("", xy=(0.07 + w, 0.51), xytext=(1.07, 0.51), arrowprops=arrow)
ax.text(1.5, 2.1, "Counts: first batch / second batch", ha="center", va="top", fontsize=8.6, style="italic")
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "training_pipeline.pdf", bbox_inches="tight", pad_inches=0.05)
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
                va="center", fontsize=8.8, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(0, n)
    if bar is not None:
        ax.axvline(bar, color="black", ls=":", lw=0.9, zorder=1)
    ax.grid(axis="x", color="#e9ecef", lw=0.7, zorder=0)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.6))
dots(a1, screen, 155, bar=70)
a1.text(71.5, -0.35, "screening bar = 70", fontsize=8.4, va="center")
a1.set_xlabel("(a) Screening bank: tasks solved of 155 synthetic tasks from the teacher's generator", fontsize=9)
dots(a2, bfcl, 200)
a2.set_xlabel("(b) Benchmark: tasks solved of the 200 BFCL tasks, best harness (full stack + compact list)", fontsize=9)
a2.legend(handles=[
    Line2D([], [], marker="o", ls="", ms=7, mfc="#495057", mec="#495057", label="Registered rule or test"),
    Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="#495057", mew=1.5, label="Exploratory run"),
    Line2D([], [], marker="s", ls="", ms=7, color=C["base"], label="Untuned model"),
    Line2D([], [], marker="s", ls="", ms=7, color=C["train"], label="Trained adapter"),
], loc="upper center", bbox_to_anchor=(0.42, -0.30), ncol=4, frameon=False, fontsize=8.6,
    handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(h_pad=1.4)
fig.savefig(OUT / "training_results.pdf", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("wrote", OUT / "training_pipeline.pdf", OUT / "training_results.pdf")
