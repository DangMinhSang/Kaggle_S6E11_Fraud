"""Figures for the Z1-Z14 hierarchy and the public/private gap analysis.

Numbers come from report/numbers_z14.json (computed by make_z14_numbers.py) and
from the competition's final leaderboard table in additional.pdf.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.grid": False,
})

FIG = Path("report/figures")
N = json.loads(Path("report/numbers_z14.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ------------------------------------------------- fig_z14  (tiers: size + rate)
labels = ["Z_base", "Z_t1", "Z_t2", "Hợp 3 tầng"]
keys = ["z_base", "z_t1", "z_t2", "union"]
ns = [N[k]["n"] for k in keys]
rates = [N[k]["rate"] * 100 for k in keys]

fig, ax = plt.subplots(figsize=(3.1, 1.9))
bars = ax.bar(labels, ns, color=["0.2", "0.42", "0.62", "0.82"],
              edgecolor="black", linewidth=0.6, width=0.6)
for b, n, r in zip(bars, ns, rates):
    # tỷ lệ gian lận ngay trên đỉnh cột
    ax.text(b.get_x() + b.get_width() / 2, n * 1.10, f"{r:.4f}%",
            ha="center", va="bottom", fontsize=6, style="italic")
    # số dòng nằm trong cột, tránh chồng lên nhãn trên
    ax.text(b.get_x() + b.get_width() / 2, n * 0.30, f"{n:,}",
            ha="center", va="center", fontsize=6.2, color="white",
            rotation=90 if n < 20000 else 0)
ax.set_yscale("log")
ax.set_ylim(1e3, 3.2e5)
ax.set_ylabel("Số dòng (log)")
ax.tick_params(axis="x", labelsize=7)
save(fig, "fig_z14.png")

# --------------------------------------- fig_gap  (public vs private per strategy)
groups = [
    ("Track 1 – Slot 1 chốt", 0.95804, 0.94595),
    ("Track 1 – Core Tight90", 0.95804, 0.94598),
    ("Track 1 – mở cổng 0.83", 0.95801, 0.94609),
    ("Track 1 – pha 22% sạch", 0.95787, 0.94633),
    ("Nền public vừa", 0.95569, 0.94685),
    ("Hậu xử lý 4-tier nhẹ", 0.95489, 0.94800),
    ("Gần sạch (CV blend)", 0.95356, 0.94887),
    ("Track 2 – Slot 2 chốt", 0.95253, 0.94941),
    ("Phòng thủ sạch thuần", 0.95306, 0.94945),
    ("v59 – cao nhất private", 0.95293, 0.94949),
]

fig, ax = plt.subplots(figsize=(3.4, 2.5))
ys = np.arange(len(groups))
for i, (name, pub, pri) in enumerate(groups):
    color = "0.15" if i >= 7 else "0.62"
    ax.plot([pri, pub], [i, i], color=color, linewidth=1.1, solid_capstyle="butt", zorder=1)
    ax.scatter([pub], [i], s=13, facecolors="white", edgecolors=color, linewidths=0.8, zorder=2)
    ax.scatter([pri], [i], s=13, color=color, zorder=3)
ax.axvline(0.94949, color="0.35", linewidth=0.5, linestyle=":")
ax.set_yticks(ys)
ax.set_yticklabels([g[0] for g in groups], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("AUC")
ax.set_xlim(0.9448, 0.9588)
ax.scatter([], [], s=13, facecolors="white", edgecolors="0.3", linewidths=0.8, label="Public")
ax.scatter([], [], s=13, color="0.3", label="Private")
ax.legend(frameon=False, fontsize=6.5, loc="lower left", handletextpad=0.4)
save(fig, "fig_gap.png")

print("figures:", sorted(p.name for p in FIG.glob("fig_z14.png")) + sorted(p.name for p in FIG.glob("fig_gap.png")))
