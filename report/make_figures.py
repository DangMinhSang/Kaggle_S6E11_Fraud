"""Generate the figures for REPORT.tex.

Style follows the sample PDF: black on white, thin lines, no grid clutter,
Computer Modern-ish serif labels so the figures sit naturally in the document.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
FIG.mkdir(parents=True, exist_ok=True)
N = json.loads(Path("report/numbers.json").read_text(encoding="utf-8"))

tr = pd.read_csv("data/train.csv")
y = tr["is_fraud"].to_numpy()

flags = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
clean = (tr["cvv_retry_count"].to_numpy() == 0) & (tr["prior_disputes"].to_numpy() == 0)
for c in flags:
    clean &= tr[c].to_numpy() <= 0.5
mr = tr["merchant_risk_score"].to_numpy()
vs = tr["velocity_score"].to_numpy()
z1 = mr < 13.1
z2 = (vs <= 4.1) & (mr <= 20.0) & ~z1
z3 = clean & (vs <= 4.1) & (mr <= 33.8) & ~(z1 | z2)
z4 = clean & (vs <= 6.0) & (mr <= 25.0) & ~(z1 | z2 | z3)
active = ~(z1 | z2 | z3 | z4)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------------------------------------------------------- fig_fraud_rate
fig, ax = plt.subplots(figsize=(2.9, 1.6))
counts = [int((y == 0).sum()), int((y == 1).sum())]
labels = ["Bình thường (0)", "Gian lận (1)"]
bars = ax.bar(labels, counts, width=0.55,
              color=["0.75", "0.25"], edgecolor="black", linewidth=0.6)
ax.set_ylabel("Số giao dịch")
ax.set_yscale("log")
ax.set_ylim(1e3, counts[0] * 200)
for b, c in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, c * 1.25, f"{c:,}",
            ha="center", va="bottom", fontsize=7)
ax.text(1, counts[1] * 0.30, "1.6699%", ha="center", va="center", fontsize=6.5,
        color="white")
save(fig, "fig_fraud_rate.png")

# ------------------------------------------------------- fig_risk_scatter
# Cố ý KHÔNG lọc theo "đa tạp hoạt động": mục đích của hình là cho thấy toàn bộ
# tập huấn luyện, và rằng không có điểm gian lận nào nằm bên trái r = 13.1.
fig, ax = plt.subplots(figsize=(3.1, 2.3))
sub = np.random.default_rng(0).choice(len(tr), 40000, replace=False)
m0 = y[sub] == 0
m1 = y[sub] == 1
ax.scatter(mr[sub][m0], vs[sub][m0], s=1.4, c="0.72", linewidths=0, label="Bình thường")
ax.scatter(mr[sub][m1], vs[sub][m1], s=1.6, c="black", linewidths=0, label="Gian lận")
ax.axvline(13.1, color="black", linewidth=0.7, linestyle="--")
ax.text(13.9, 66, r"$r=13{,}1$", fontsize=6.5)
ax.set_xlabel("merchant_risk_score")
ax.set_ylabel("velocity_score")
ax.legend(frameon=False, fontsize=6.5, loc="upper right", markerscale=3)
save(fig, "fig_risk_scatter.png")

# --------------------------------------------------------- fig_corr
top = N["corr_top"]
names = [k for k, _ in top]
vals = [v for _, v in top]
fig, ax = plt.subplots(figsize=(3.2, 2.4))
order = np.argsort(vals)
ax.barh([names[i] for i in order], [vals[i] for i in order],
        color="0.35", edgecolor="black", linewidth=0.5, height=0.62)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_xlabel("Tương quan point-biserial với is_fraud")
ax.tick_params(axis="y", labelsize=6.5)
save(fig, "fig_corr.png")

# --------------------------------------------------------- fig_zone_table (bar)
zz = N["zones"]
fig, ax = plt.subplots(figsize=(3.0, 1.5))
labels = ["Z1", "Z2", "Z3", "Z4", "Active"]
ns = [zz[k]["n"] for k in ("z1", "z2", "z3", "z4", "active")]
colors = ["0.15", "0.3", "0.45", "0.6", "0.8"]
bars = ax.bar(labels, ns, color=colors, edgecolor="black", linewidth=0.6, width=0.62)
for b, n, k in zip(bars, ns, ("z1", "z2", "z3", "z4", "active")):
    ax.text(b.get_x() + b.get_width() / 2, n * 1.08,
            f"{n:,}\n{zz[k]['rate'] * 100:.2f}%", ha="center", va="bottom", fontsize=6)
ax.set_yscale("log")
ax.set_ylim(1e3, 4e6)
ax.set_ylabel("Số dòng (log)")
save(fig, "fig_zones.png")

# ------------------------------------------------------- fig_scoreboard
sc = pd.read_csv("reference/scores.csv")
fig, ax = plt.subplots(figsize=(3.2, 2.3))
ax.scatter(sc["public"], sc["private"], s=5, c="0.45", edgecolors="none", label="148 lượt nộp")
best_p = sc.loc[sc.private.idxmax()]
best_pub = sc.loc[sc.public.idxmax()]
ax.scatter([best_p["public"]], [best_p["private"]], s=42, facecolors="none",
           edgecolors="black", linewidths=0.9, label="Private cao nhất (v59)")
ax.scatter([best_pub["public"]], [best_pub["private"]], s=42, marker="s",
           facecolors="none", edgecolors="black", linewidths=0.9, label="Public cao nhất (s167)")
lo, hi = 0.942, 0.960
ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.5, linestyle=":")
ax.set_xlim(lo, hi)
ax.set_ylim(0.942, 0.951)
ax.set_xlabel("Public AUC")
ax.set_ylabel("Private AUC")
ax.legend(frameon=False, fontsize=6, loc="lower right")
save(fig, "fig_scoreboard.png")

# ------------------------------------------------------- fig_ladder
ladder = [
    ("baseline", 0.9431), ("đặc trưng", 0.9468), ("đa mô hình", 0.9487),
    ("bám public", 0.9484), ("stack CV", 0.9495), ("lớp tuyến tính", 0.9492),
    ("tinh chỉnh", 0.9495),
]
fig, ax = plt.subplots(figsize=(3.3, 1.8))
xs = np.arange(len(ladder))
ax.plot(xs, [v for _, v in ladder], color="black", linewidth=0.9, marker="o", markersize=3.2,
        markerfacecolor="white", markeredgewidth=0.7)
ax.set_xticks(xs)
ax.set_xticklabels([n for n, _ in ladder], rotation=20, ha="right", fontsize=6.5)
ax.set_xlim(-0.45, len(ladder) - 0.55)
ax.set_ylabel("Private AUC tốt nhất")
ax.set_ylim(0.9425, 0.9505)
ax.annotate("đỉnh", xy=(4, 0.9495), xytext=(4.35, 0.9498), fontsize=6.5,
            arrowprops=dict(arrowstyle="-", linewidth=0.5))
save(fig, "fig_ladder.png")

# ------------------------------------------------------- fig_zone_rate
fig, ax = plt.subplots(figsize=(2.9, 1.6))
labels = ["Z1", "Z2", "Z3", "Z4", "Active"]
rates = [zz[k]["rate"] * 100 for k in ("z1", "z2", "z3", "z4", "active")]
bars = ax.bar(labels, rates, color=["0.15", "0.3", "0.45", "0.6", "0.8"],
              edgecolor="black", linewidth=0.6, width=0.62)
for b, r in zip(bars, rates):
    ax.text(b.get_x() + b.get_width() / 2, r + 0.04, f"{r:.2f}%", ha="center", va="bottom", fontsize=6.5)
ax.set_ylabel("Tỷ lệ gian lận (%)")
ax.set_ylim(0, 2.1)
save(fig, "fig_zone_rate.png")

print("figures:", sorted(p.name for p in FIG.glob("*.png")))
