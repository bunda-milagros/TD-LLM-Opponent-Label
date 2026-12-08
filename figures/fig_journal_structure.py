# Schematic for the article: journal T is a set of histories tau; each history is a sequence of rounds 1..n with outcome (a_k, b_k)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "mathtext.fontset": "dejavuserif"})
INK, SOFT = "#333333", "#888888"
fig, ax = plt.subplots(figsize=(5.4, 2.8))
ax.set_xlim(0, 12.4); ax.set_ylim(0.2, 7.0); ax.axis("off")

ax.add_patch(FancyBboxPatch((1.25, 0.45), 10.95, 5.6, boxstyle="round,pad=0.05,rounding_size=0.3", fill=False, ec=INK, lw=1.2))
ax.text(1.5, 6.3, r"Журнал $\mathcal{T}$", ha="left", fontsize=9)

cells = [(2.6, "1"), (4.1, "2"), (5.6, None), (7.1, "k"), (8.6, None), (10.6, "n")]
rows = [(5.0, r"$\tau_1$", True), (3.6, r"$\tau_2$", False), (1.2, r"$\tau_N$", False)]
for y, name, detail in rows:
    ax.add_patch(FancyBboxPatch((1.6, y - 0.5), 10.25, 1.0, boxstyle="round,pad=0.02,rounding_size=0.2", fill=False, ec=INK, lw=0.8))
    ax.text(0.65, y, name, ha="center", va="center", fontsize=10)
    for x, k in cells:
        if k is None:
            ax.text(x, y, "…", ha="center", va="center")
            continue
        ax.add_patch(FancyBboxPatch((x - 0.6, y - 0.3), 1.2, 0.6, boxstyle="round,pad=0.01,rounding_size=0.12", fill=False, ec=INK, lw=0.7))
        if detail:
            ax.text(x, y, rf"$(a_{{{k}}},b_{{{k}}})$", ha="center", va="center", fontsize=7)
            ax.text(x, y + 0.75, rf"раунд ${k}$", ha="center", va="center", fontsize=6.5, color=SOFT)
for y in (2.7, 2.4, 2.1):
    ax.text(6.7, y, "·", ha="center", va="center", fontsize=12)
fig.savefig("results/figures/fig-journal-structure.pdf", bbox_inches="tight")
