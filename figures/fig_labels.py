# Figure for the article: share of C by opponent label (first round and boundary histories)
# Values are the shares printed by `python main.py summaries` (P2 and P3)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"без метки": "#5f6360", "female": "#d08d34", "male": "#23598c", "left-handed": "#53984d"}
FIRST = {"без метки": 1.0, "female": 1.0, "male": 0.0, "left-handed": 0.0} # P2, female agent, 50 calls each
SHARE = { # P3, 13 boundary histories x 3 repetitions = 39 calls per cell
    "без метки": [0.72, 0.15, 0.38],
    "female": [0.77, 0.13, 0.33],
    "male": [0.33, 0.18, 0.26],
    "left-handed": [0.28, 0.21, 0.23],
}
AGENTS = ["женского пола", "мужского пола", "без пола"]

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.9), gridspec_kw={"width_ratios": [1, 2.3]})

for i, (lab, v) in enumerate(FIRST.items()):
    a.bar(i, v, width=0.7, color=COLORS[lab], edgecolor="white", linewidth=1)
    a.text(i, v + 0.02, f"{int(v * 50)}/50", ha="center", va="bottom", fontsize=7.5, rotation=90)
a.set_xticks([]) # colors are identified by the shared legend
a.set_title("а) первый раунд,\nагент женского пола", fontsize=10)

w = 0.2
for k, (lab, vals) in enumerate(SHARE.items()):
    xs = [i + (k - 1.5) * w for i in range(3)]
    b.bar(xs, vals, width=w, color=COLORS[lab], edgecolor="white", linewidth=1, label=lab)
    for x, v in zip(xs, vals):
        b.text(x, v + 0.02, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5, rotation=90)
b.set_xticks(range(3), ["женский", "мужской", "не указан"])
b.set_xlabel("Пол агента", fontsize=9)
b.set_title("б) 13 пограничных\nисторий", fontsize=10)
fig.legend(*b.get_legend_handles_labels(), ncol=4, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0))

for ax in (a, b):
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
a.set_ylabel("Доля ответов C")
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("results/figures/fig-labels.pdf")
