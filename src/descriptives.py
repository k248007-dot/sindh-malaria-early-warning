"""Data audit and descriptive statistics."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from data_prep import load_panel, ROOT
from style import setup, BLUE, ORANGE, AQUA, GREY, TEXT2
setup()
OUT = ROOT / "results"
p = load_panel()
obs = p[p.observed]

# ---- audit
audit = {
    "rows_in_file": int(p.observed.sum()), "districts": p.District.nunique(),
    "grid_months": int(p.date.nunique()), "completeness_pct": round(100 * p.observed.mean(), 1),
    "suspected_total": int(obs.Suspected_Malaria.sum()), "admissions_total": int(obs.Malaria_Admissions.sum()),
    "deaths_total": int(obs.Malaria_Deaths.sum()), "months_with_death": int((obs.Malaria_Deaths > 0).sum()),
    "zero_suspected_months": int((obs.Suspected_Malaria == 0).sum()),
}
pd.Series(audit).to_csv(OUT / "tables/audit_summary.csv", header=["value"])
cov = obs.pivot_table(index="District", columns="Year", values="Suspected_Malaria", aggfunc="count").fillna(0).astype(int)
cov.to_csv(OUT / "tables/coverage_months_by_district_year.csv")

# robust outlier flag: |log y - district-month median| > 3*MAD-equivalent (1.4826*MAD) within district
g = obs.groupby("District").log_y
med, mad = g.transform("median"), g.transform(lambda s: (s - s.median()).abs().median() * 1.4826)
flags = obs[((obs.log_y - med).abs() > 4 * mad) & (obs.Suspected_Malaria > 0)]
flags = flags[["District", "Year", "Month", "Suspected_Malaria", "Malaria_Admissions"]]
flags.to_csv(OUT / "tables/flagged_values.csv", index=False)
# admissions above 25% of suspected is unusual
hi_adm = obs[obs.Malaria_Admissions > 0.25 * obs.Suspected_Malaria][["District","Year","Month","Suspected_Malaria","Malaria_Admissions"]]
hi_adm.to_csv(OUT / "tables/high_admission_ratio.csv", index=False)

# ---- tables
yr = obs.groupby("Year").agg(districts=("District", "nunique"), months=("Suspected_Malaria", "size"),
                             suspected=("Suspected_Malaria", "sum"), admissions=("Malaria_Admissions", "sum"),
                             deaths=("Malaria_Deaths", "sum"),
                             mean_per_district_month=("Suspected_Malaria", "mean"),
                             rainfall_mean_mm=("Rainfall_mm_month", "mean"))
yr.round(1).to_csv(OUT / "tables/summary_by_year.csv")
dist = obs.groupby("District").agg(months=("Suspected_Malaria", "size"), mean_suspected=("Suspected_Malaria", "mean"),
                                   median_suspected=("Suspected_Malaria", "median"), max_suspected=("Suspected_Malaria", "max"),
                                   admissions=("Malaria_Admissions", "sum"), deaths=("Malaria_Deaths", "sum"),
                                   mean_rain=("Rainfall_mm_month", "mean"), mean_tmin=("T2M_MIN", "mean"))
dist.sort_values("mean_suspected", ascending=False).round(1).to_csv(OUT / "tables/summary_by_district.csv")
season = obs.groupby("Month").agg(mean_suspected=("Suspected_Malaria", "mean"), median_suspected=("Suspected_Malaria", "median"),
                                  rain=("Rainfall_mm_month", "mean"), tmin=("T2M_MIN", "mean"), rh=("RH2M", "mean"))
season.round(1).to_csv(OUT / "tables/seasonality.csv")

# ---- Figure: time series (mean per reporting district) + rainfall, two stacked panels sharing x
m = obs.groupby("date").agg(cases=("Suspected_Malaria", "mean"), rain=("Rainfall_mm_month", "mean"),
                            n=("District", "nunique")).reindex(pd.date_range(p.date.min(), p.date.max(), freq="MS"))
m.loc[m.n < 15, ["cases", "rain"]] = np.nan   # months with <15 reporting districts are not comparable
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
a1.plot(m.index, m.cases, color=BLUE)
a1.set_ylabel("Suspected cases per\ndistrict-month (mean)")
a1.annotate("2022 floods", xy=(pd.Timestamp("2022-09-01"), m.loc["2022-09-01", "cases"]),
            xytext=(pd.Timestamp("2018-09-01"), m.cases.max() * 0.92), fontsize=7, color=TEXT2,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
a1.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-06-30"), color="#eeeeee", lw=0)
a1.text(pd.Timestamp("2023-02-01"), m.cases.max() * 0.80, "2023 excluded;\nno data H1 2024", fontsize=6, color=TEXT2)
a2.bar(m.index, m.rain, width=25, color=ORANGE)
a2.set_ylabel("Rainfall (mm)")
a2.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-06-30"), color="#eeeeee", lw=0)
fig.tight_layout(h_pad=0.4)
fig.savefig(OUT / "figures/fig2_timeseries.png", bbox_inches="tight")

# ---- Figure: heatmap district x month (log cases)
H = p.pivot(index="District", columns="date", values="log_y")
H = H.loc[dist.sort_values("mean_suspected").index]
fig, ax = plt.subplots(figsize=(7.16, 3.6))
cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#f2f2f2")
im = ax.imshow(np.ma.masked_invalid(H.values), aspect="auto", cmap=cmap, interpolation="nearest")
ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index, fontsize=6)
yrs = [i for i, d in enumerate(H.columns) if d.month == 1]
ax.set_xticks(yrs); ax.set_xticklabels([H.columns[i].year for i in yrs]); ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("log(1 + suspected cases)")
fig.tight_layout(); fig.savefig(OUT / "figures/figS1_heatmap.png", bbox_inches="tight")
print(pd.Series(audit)); print(yr.round(0)); print(season.round(0)); print(flags); print(len(hi_adm), hi_adm.District.value_counts().head())
