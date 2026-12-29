"""Result figures: 2022 forecasts for flood-affected districts; outbreak precision-recall; importance."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import precision_recall_curve
from data_prep import load_panel, ROOT
from style import setup, BLUE, ORANGE, AQUA, GREY, TEXT2
setup()
OUT = ROOT / "results"
R = pd.read_csv(OUT / "tables/all_predictions.csv", parse_dates=["target_date", "origin"])
p = load_panel()

# ---- Fig 4: observed vs 1-month-ahead hybrid forecast with 95% conformal interval, 2022
dists = ["Dadu", "Jacobabad", "Umerkot", "Sujawal"]
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True)
for ax, dn in zip(axs.ravel(), dists):
    obs = p[(p.District == dn) & (p.date >= "2021-07-01") & (p.date <= "2022-12-01")]
    f = R[(R.fold == "test2022") & (R.h == 1) & (R.District == dn)].sort_values("target_date")
    ax.fill_between(f.target_date, f.lo95 / 1000, f.hi95 / 1000, color=BLUE, alpha=0.15, lw=0, label="95% interval")
    ax.plot(obs.date, obs.Suspected_Malaria / 1000, color="#191919", lw=1.0, label="Observed")
    ax.plot(f.target_date, np.expm1(f.pred_Hybrid) / 1000, color=BLUE, lw=1.2, label="Hybrid (h = 1)")
    al = f[f["p_Hybrid+BN"] >= f.alert_thr] if "alert_thr" in f else None
    ax.set_title(dn, loc="left", fontsize=7.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator([1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
for ax in axs[:, 0]: ax.set_ylabel("Cases (thousands)")
axs[0, 0].legend(loc="upper left", fontsize=6, handlelength=1.2)
fig.tight_layout(h_pad=0.5, w_pad=0.6)
fig.savefig(OUT / "figures/fig4_forecasts_2022.png", bbox_inches="tight")

# ---- Fig S2: precision-recall curves, 2022 test, h = 1
fig, ax = plt.subplots(figsize=(3.5, 2.3))
d = R[(R.fold == "test2022") & (R.h == 1)]
for m, c, ls in [("Hybrid+BN", BLUE, "-"), ("Gradient boosting", AQUA, "-"), ("BN", ORANGE, "--"), ("Seasonal naive", GREY, ":")]:
    pr, rc, _ = precision_recall_curve(d.outbreak, d["p_" + m])
    ax.plot(rc, pr, color=c, ls=ls, label=m)
ax.axhline(d.outbreak.mean(), color=TEXT2, lw=0.6); ax.text(0.62, d.outbreak.mean() + 0.02, "prevalence", fontsize=6, color=TEXT2)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "figures/figS2_pr_curves_2022.png", bbox_inches="tight")

# ---- Fig S3: permutation importance (gradient boosting, h = 1, 2022)
imp = pd.read_csv(OUT / "tables/permutation_importance_gb_h1_2022.csv", index_col=0).iloc[:10, 0][::-1]
names = {"ly_l0": "Cases, latest month", "clim": "District-month climatology", "RH2M_l0": "Humidity, latest",
         "T2M_MIN_l0": "Min. temp., latest", "ly_l1": "Cases, lag 1", "ly_seas": "Cases, same month last year",
         "rain_sum2": "Rainfall, last 2 months", "d_mean": "District mean", "T2M_MIN_l1": "Min. temp., lag 1",
         "T2M_MIN_l2": "Min. temp., lag 2", "ly_l2": "Cases, lag 2"}
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.barh([names.get(i, i) for i in imp.index], imp.values, color=BLUE, height=0.6)
ax.set_xlabel("Increase in log-scale MAE when permuted"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(OUT / "figures/figS3_importance.png", bbox_inches="tight")
print("ok")
