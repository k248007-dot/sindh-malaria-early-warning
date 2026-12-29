"""Climate drivers: lagged anomaly correlations and a Poisson GLM with cluster-robust SEs."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from data_prep import load_panel, ROOT
from style import setup, BLUE, ORANGE, AQUA, TEXT2
setup()
OUT = ROOT / "results"
p = load_panel()
p["log_rain"] = np.log1p(p.Rainfall_mm_month)
VARS = {"log_rain": "Rainfall (log)", "T2M_MIN": "Min. temperature", "RH2M": "Relative humidity"}

# ---------- 1. lagged correlations of deseasonalised anomalies (2017-2022)
q = p[p.Year <= 2022].copy()
for v in ["log_y"] + list(VARS):
    q[v + "_a"] = q[v] - q.groupby(["District", "Month"])[v].transform("mean")
rows = []
for v, lab in VARS.items():
    for k in range(0, 5):
        x = q.groupby("District")[v + "_a"].shift(k)
        ok = x.notna() & q.log_y_a.notna()
        r, pv = stats.spearmanr(x[ok], q.log_y_a[ok])
        rows.append(dict(variable=lab, lag_months=k, spearman_r=r, p_value=pv, n=int(ok.sum())))
lagc = pd.DataFrame(rows)
lagc.round(4).to_csv(OUT / "tables/lag_correlations.csv", index=False)

fig, ax = plt.subplots(figsize=(3.5, 1.9))
for (lab, d), c, mk in zip(lagc.groupby("variable", sort=False), [ORANGE, BLUE, AQUA], ["o", "s", "^"]):
    ax.plot(d.lag_months, d.spearman_r, marker=mk, ms=4, color=c, label=lab)
ax.axhline(0, color=TEXT2, lw=0.6)
ax.set_xlabel("Lag (months) of climate anomaly before case anomaly")
ax.set_ylabel("Spearman r"); ax.set_xticks(range(5)); ax.legend(loc="best")
fig.tight_layout(); fig.savefig(OUT / "figures/fig3_lag_correlation.png", bbox_inches="tight")

# ---------- 2. Poisson GLM, district + calendar-month FE, linear trend, lagged climate
g = p.copy()
g["rain_l1"] = g.groupby("District").Rainfall_mm_month.shift(1) / 100
g["rain_l2"] = g.groupby("District").Rainfall_mm_month.shift(2) / 100
g["tmin_l1"] = g.groupby("District").T2M_MIN.shift(1)
g["rh_l1"] = g.groupby("District").RH2M.shift(1) / 10
g["trend"] = g.t / 12
cols = ["rain_l1", "rain_l2", "tmin_l1", "rh_l1", "trend"]
g = g[(g.Year <= 2022) & g.observed].dropna(subset=cols)
X = pd.concat([g[cols], pd.get_dummies(g.District, prefix="d", drop_first=True, dtype=float),
               pd.get_dummies(g.Month, prefix="m", drop_first=True, dtype=float)], axis=1)
X.insert(0, "const", 1.0)
Xv, y = X.values.astype(float), g.Suspected_Malaria.values.astype(float)

beta = np.zeros(Xv.shape[1]); beta[0] = np.log(y.mean())
for _ in range(100):                                   # IRLS
    mu = np.exp(Xv @ beta); z = Xv @ beta + (y - mu) / mu
    W = mu
    new = np.linalg.solve(Xv.T @ (Xv * W[:, None]), Xv.T @ (W * z))
    if np.max(np.abs(new - beta)) < 1e-9: beta = new; break
    beta = new
mu = np.exp(Xv @ beta)
A_inv = np.linalg.inv(Xv.T @ (Xv * mu[:, None]))
B = np.zeros_like(A_inv)
for dname, idx in g.groupby("District").indices.items():  # cluster-robust by district
    s = Xv[idx].T @ (y[idx] - mu[idx]); B += np.outer(s, s)
G = len(g.District.unique()); V = A_inv @ B @ A_inv * G / (G - 1)
se = np.sqrt(np.diag(V))
lab = {"rain_l1": "Rainfall, lag 1 (per 100 mm)", "rain_l2": "Rainfall, lag 2 (per 100 mm)",
       "tmin_l1": "Min. temperature, lag 1 (per 1 °C)", "rh_l1": "Relative humidity, lag 1 (per 10 %)",
       "trend": "Linear trend (per year)"}
res = []
for c in cols:
    i = list(X.columns).index(c); b, s = beta[i], se[i]
    res.append(dict(term=lab[c], IRR=np.exp(b), lo95=np.exp(b - 1.96 * s), hi95=np.exp(b + 1.96 * s),
                    p_value=2 * stats.norm.sf(abs(b / s))))
res = pd.DataFrame(res)
res.round(4).to_csv(OUT / "tables/glm_incidence_rate_ratios.csv", index=False)
print(lagc.round(3).to_string()); print(res.round(3).to_string()); print("n =", len(g))

# ---------- 3. Secondary model: extreme rainfall indicator (>= 200 mm in either of the previous 2 months)
def fit(cols, g):
    X = pd.concat([g[cols], pd.get_dummies(g.District, prefix="d", drop_first=True, dtype=float),
                   pd.get_dummies(g.Month, prefix="m", drop_first=True, dtype=float)], axis=1)
    X.insert(0, "const", 1.0); Xv = X.values.astype(float); y = g.Suspected_Malaria.values.astype(float)
    b = np.zeros(Xv.shape[1]); b[0] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(Xv @ b); z = Xv @ b + (y - mu) / mu
        nb = np.linalg.solve(Xv.T @ (Xv * mu[:, None]), Xv.T @ (mu * z))
        if np.max(np.abs(nb - b)) < 1e-9: b = nb; break
        b = nb
    mu = np.exp(Xv @ b); Ai = np.linalg.inv(Xv.T @ (Xv * mu[:, None])); B = np.zeros_like(Ai)
    for _, idx in g.groupby("District").indices.items():
        s = Xv[idx].T @ (y[idx] - mu[idx]); B += np.outer(s, s)
    G = g.District.nunique(); se = np.sqrt(np.diag(Ai @ B @ Ai * G / (G - 1)))
    return {c: (b[list(X.columns).index(c)], se[list(X.columns).index(c)]) for c in cols}
g["heavy_rain"] = ((g.rain_l1 >= 2) | (g.rain_l2 >= 2)).astype(float)
r2 = fit(["heavy_rain", "tmin_l1", "rh_l1", "trend"], g)
b, s = r2["heavy_rain"]
row = dict(term="Heavy rainfall >=200 mm in previous 2 months", IRR=np.exp(b), lo95=np.exp(b - 1.96*s),
           hi95=np.exp(b + 1.96*s), p_value=2*stats.norm.sf(abs(b/s)), n_exposed=int(g.heavy_rain.sum()))
pd.DataFrame([row]).round(4).to_csv(OUT / "tables/glm_heavy_rain.csv", index=False)
print(row)
# sensitivity: drop May-2020 rainfall (implausibly high in the source file)
gs = g[~((g.date >= "2020-05-01") & (g.date <= "2020-07-01"))]
r3 = fit(cols, gs)
sens = pd.DataFrame([dict(term=lab[c], IRR=np.exp(r3[c][0]), lo95=np.exp(r3[c][0]-1.96*r3[c][1]),
                          hi95=np.exp(r3[c][0]+1.96*r3[c][1])) for c in cols])
sens.round(4).to_csv(OUT / "tables/glm_sensitivity_excl_may2020.csv", index=False); print(sens.round(3))
