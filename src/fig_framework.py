"""Fig. 1: framework diagram with the NIST AI RMF governance layer."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = "Liberation Serif"
fig, ax = plt.subplots(figsize=(3.5, 4.4), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.axis("off")
FS = 5.6


def box(x, y, w, h, t, fc, ec="#333", lw=0.6, fs=FS, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)


def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#333", mutation_scale=6))


# GOVERN: cross-cutting band on the left
box(0.05, 0.1, 1.25, 12.9, "", "#FBEFE6", ec="#C8692E", lw=0.8)
ax.text(0.68, 6.55, "GOVERN (cross-cutting): intended use, roles,\nmodel card, human sign-off, audit log",
        rotation=90, ha="center", va="center", fontsize=FS, color="#8A3F12")
# phase labels on the right
for y0, y1, lab in [(9.4, 13.0, "MAP"), (3.2, 9.2, "MEASURE"), (0.1, 3.0, "MANAGE")]:
    ax.plot([9.75, 9.75], [y0 + 0.1, y1 - 0.1], color="#C8692E", lw=0.8)
    ax.text(9.9, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=FS, color="#8A3F12")

X0, W = 1.5, 8.1
srcs = ["Malaria cases\n(26 districts)", "Climate\n(NASA POWER)", "Calendar\n(season)"]
for i, s in enumerate(srcs):
    box(X0 + i * 2.75, 11.7, 2.45, 1.15, s, "#E8EEF7")
    arr(X0 + 1.22 + i * 2.75, 11.7, X0 + W / 2, 11.05)
box(X0, 9.6, W, 1.4, "Pre-processing and data audit: district-month grid,\ncompleteness, unusual values, lags, outbreak labels", "#F3F3F3")
arr(X0 + 1.5, 9.6, X0 + 1.4, 8.65); arr(X0 + W / 2, 9.6, X0 + W / 2, 8.65); arr(X0 + W - 1.5, 9.6, X0 + W - 1.4, 8.65)
box(X0, 7.4, 2.55, 1.25, "Baselines\nnaive, Poisson,\nRF, gradient boost.", "#FFF4E0")
box(X0 + 2.78, 7.4, 2.55, 1.25, "LSTM\n(5-seed ensemble)", "#E6F4EA")
box(X0 + 5.55, 7.4, 2.55, 1.25, "Bayesian network\n(expert structure)", "#F3E8F7")
arr(X0 + 1.3, 7.4, X0 + 3.0, 6.75); arr(X0 + 4.05, 7.4, X0 + 4.05, 6.75); arr(X0 + 6.8, 7.4, X0 + 5.1, 6.75)
box(X0 + 1.2, 5.6, W - 2.4, 1.15, "Hybrid forecast + outbreak probability\n+ conformal intervals", "#E8EEF7")
arr(X0 + W / 2, 5.6, X0 + W / 2, 4.95)
box(X0, 3.4, W, 1.55, "Governance gate (MEASURE): accuracy, interval coverage,\nrecall, district bias, drift (PSI), data completeness\n\u2192 pass / warn / fail", "#FBEFE6", ec="#C8692E", lw=0.8)
arr(X0 + W / 2, 3.4, X0 + W / 2, 2.85)
box(X0, 1.65, W, 1.2, "Alert release: human review by health officer;\nrisk register, retrain triggers, incident log", "#FBEFE6", ec="#C8692E", lw=0.8)
arr(X0 + W / 2, 1.65, X0 + W / 2, 1.2)
box(X0 + 0.6, 0.15, W - 1.2, 1.05, "Dashboard: forecasts, alerts, drivers, governance status", "#F3F3F3")
plt.savefig(Path(__file__).resolve().parents[1] / "results/figures/fig1_framework.png", bbox_inches="tight", pad_inches=0.02)
