"""Draws figures/method.png and figures/method.svg. The search in panel (b) is a recorded run of the trained adapter."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, LINE = "#1f1f1e", "#5f5e5a", "#8a8984"
FROZEN, TRAINED, TRAINED_EDGE, PAPER = "#ecebe7", "#dbe9fa", "#2a78d6", "#ffffff"

# 2WikiMultiHopQA 6cbb0ed6089911ebbd77ac1f6bf848b6, seed 42, two beams, four hops: (passage, branch that found it)
QUESTION = "Which film has the director born later, Romance On The Run or The Palace Of Angels?"
BEAMS = [
    [("The Palace of Angels", 2), ("Walter Hugo Khouri", 0), ("Romance on the Run", 0), ("Gus Meins", 0)],
    [("Romance on the Run", 0), ("Gus Meins", 0), ("The Palace of Angels", 0), ("Walter Hugo Khouri", 0)],
]

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})
fig, ax = plt.subplots(figsize=(14, 9.2))
ax.set(xlim=(0, 140), ylim=(0, 92))
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, title="", sub="", fill=PAPER, edge=LINE, size=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fill, ec=edge, lw=1.3))
    n = 1 + sub.count("\n")
    if title:
        ax.text(x + w / 2, y + h / 2 + (1.15 * n if sub else 0), title, ha="center", va="center", size=size, color=INK, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.35, sub, ha="center", va="center", size=size - 2, color=MUTED, linespacing=1.35)


def arrow(points, color=INK):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(a, b), color=color, lw=1.5, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=13, lw=1.5, color=color, shrinkA=0, shrinkB=0))


def text(x, y, s, size=10.5, color=MUTED, **kw):
    ax.text(x, y, s, size=size, color=color, **{"va": "center", **kw})


text(4, 88, "FeatherHop: a lightweight framework for multi-hop retrieval", 19, INK, weight="bold")
box(97, 86.6, 3, 2.6, fill=FROZEN)
text(101, 87.9, "frozen BGE-M3")
box(114, 86.6, 3, 2.6, fill=TRAINED, edge=TRAINED_EDGE)
text(118, 87.9, "trained (5.1M weights)")

# (a) one hop
text(4, 81.5, "(a) One hop", 14, INK, weight="bold")
box(4, 59, 21, 5, "question", size=11)
box(4, 53.5, 21, 5, "newest passage", size=11)
box(4, 48, 21, 5, "older passages", size=11)
text(14.5, 67, "one sequence, up to 768 tokens", 10, ha="center")
arrow([(25.5, 56), (31, 56)])
box(31.5, 47.5, 20, 17, "layers 0–11", "run once for\nall branches", FROZEN)
for m, y in enumerate((69, 52, 35)):
    arrow([(52, 56), (56, 56), (56, y + 4), (60.5, y + 4)])
    box(61, y, 24, 8, f"branch {m}", "layers 12–23 + LoRA", TRAINED, TRAINED_EDGE)
    arrow([(85.5, y + 4), (91, y + 4)])
    text(92, y + 4, f"$q_{m}$", 15, INK)
    arrow([(96, y + 4), (100, y + 4), (100, 56), (104.5, 56)])
text(73, 79, "hop 1: replaced by the plain question vector", 10, ha="center")
text(73, 32.6, "each query is pushed away from passages already read", 10, ha="center")
box(105, 47.5, 31, 17, "frozen vector index", "score of passage d:\n" + r"$\max_m\ \langle q_m, d\rangle + b_m$", FROZEN)
arrow([(120.5, 47), (120.5, 28.2), (14.5, 28.2), (14.5, 47.5)], TRAINED_EDGE)
text(67, 26.3, "read the best new passage, then search again (4 hops)", 11, INK, ha="center")

# (b) recorded run
ax.plot([4, 136], [23.6, 23.6], color="#dddcd7", lw=1)
text(4, 21, "(b) A recorded search", 14, INK, weight="bold")
text(31, 21, f"“{QUESTION}”", 11.5, INK, style="italic")
for b, path in enumerate(BEAMS):
    y = 11.2 - 7.4 * b
    text(4, y + 2.9, f"beam {b + 1}", 11.5, INK, weight="bold")
    for t, (title, branch) in enumerate(path):
        x = 15 + 31 * t
        box(x, y, 26, 5.8, title, f"found by branch {branch}", size=11)
        if t:
            arrow([(x - 4.8, y + 2.9), (x - 0.4, y + 2.9)])
for t in range(4):
    text(28 + 31 * t, 18.2, f"hop {t + 1}", 10, ha="center")
text(4, 1.4, "All four pages the question needs are found. Plain BGE-M3 puts both films in its top 5, but neither director. "
     "Chosen as a clear success, not a typical case.", 10)

out = Path(__file__).parent
fig.savefig(out / "method.png", dpi=170, facecolor="white")
fig.savefig(out / "method.svg", facecolor="white")
