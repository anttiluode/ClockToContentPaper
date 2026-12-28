"""Figure 1 of PAPER.md from results_*.json (s = 0.5).  python make_figure.py -> figures/repair.png"""
import json, os
import matplotlib.pyplot as plt

MODELS = [("qwen", "Qwen3-1.7B"), ("smol", "SmolLM2-1.7B"), ("pythia", "Pythia-1b")]
ARMS = [("C", "6 clock heads", "#257de0"), ("H", "clock family", "#f47230"), ("D", "6 random heads", "#00b894")]
TXT, TXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
res = {k: json.load(open(f"results_{k}.json"))["s"]["0.5"] for k, _ in MODELS}

def val(k, task, arm):
    v = res[k][task]
    return 100 * (v["D_mean_repair"] if arm == "D" else v["repair"][arm])

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
w, gap = 0.26, 0.02
for ax, (task, title) in zip(axes, [("induction", "Induction (repeated random tokens)"),
                                     ("text", "Ordinary text (WikiText next-token loss)")]):
    for i, (k, _) in enumerate(MODELS):
        for j, (arm, _, col) in enumerate(ARMS):
            x = i + (j - 1) * (w + gap); y = max(val(k, task, arm), 0)
            ax.bar(x, y, w, color=col, lw=0)
            if arm == "D":
                ax.text(x, y + 2, f"{abs(round(val(k, task, arm), 1)):.1f}%", ha="center", va="bottom", fontsize=8, color=TXT2)
            if arm == "C":
                ax.text(x, y + 2, f"{val(k, task, arm):.0f}%", ha="center", va="bottom", fontsize=9, color=TXT)
    ax.set_xticks(range(3), [n for _, n in MODELS], color=TXT)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 108)
    ax.set_title(title, fontsize=11, color=TXT, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.tick_params(colors=TXT2, length=0)
    ax.axhline(70 if task == "induction" else 40, color=TXT2, lw=0.8, ls=(0, (3, 3)))
axes[0].set_ylabel("damage repaired (%)", color=TXT2)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, _, c in ARMS]
fig.legend(handles, [n for _, n, _ in ARMS], loc="upper center", ncol=3, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.0), labelcolor=TXT)
fig.text(0.01, 0.01, "Rotary clock at half speed in the whole model; listed heads' outputs restored from the normal run.\n"
         "Random: mean of 5 draws, same layers. Dashed: registered threshold for 6 clock heads (70%, 40%).", fontsize=8, color=TXT2)
fig.tight_layout(rect=(0, 0.07, 1, 0.93))
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/repair.png", dpi=150, facecolor="white")
