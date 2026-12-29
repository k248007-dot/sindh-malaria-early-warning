"""Monthly district-level forecasting of suspected malaria and outbreak early warning.

Rolling-origin design (no shuffling, all statistics fitted on training targets only):
  Tuning: each period is tuned on the two most recent out-of-sample periods before it (see TUNE below).
  val2020 : train targets <= 2019 -> predict 2020
  val2021 : train targets <= 2020 -> predict 2021
  test2022: train targets <= 2021 -> predict 2022   (primary test, flood year)
  test2024: train targets <= 2022 -> predict Jul-2024..Mar-2025 (external test; 2023 is excluded)
  future  : train on every observed month -> forecast Apr..Jun 2025 (the months after the data end)
Horizons h = 1, 2, 3 months ahead of the last observed month.
"""
import numpy as np, pandas as pd, json, warnings
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from data_prep import load_panel, ROOT
from lstm_numpy import LSTMRegressor
from bayes_net import BayesNetOutbreak

warnings.filterwarnings("ignore")
OUT = ROOT / "results"
HORIZONS = [1, 2, 3]
SEQ = 6                                         # LSTM input window (months)
FOLDS = {
    "val2020": ("2020-01-01", "2020-12-01"),
    "val2021": ("2021-01-01", "2021-12-01"),
    "test2022": ("2022-01-01", "2022-12-01"),
    "test2024": ("2024-07-01", "2025-03-01"),
    "future": ("2025-04-01", "2025-06-01"),
}
CLIM = ["log_rain", "T2M_MIN", "T2M_MAX", "RH2M", "T2M"]

p = load_panel(extend_months=3)
p["log_rain"] = np.log1p(p.Rainfall_mm_month)
p = p.sort_values(["District", "t"]).reset_index(drop=True)
D = sorted(p.District.unique())


def lag(col, k):
    return p.groupby("District")[col].shift(k)


def build(h):
    """One row per (district, origin month t); target = month t+h."""
    f = pd.DataFrame({"District": p.District, "origin": p.date})
    f["target_date"] = lag("date", -h)
    f["y"] = lag("Suspected_Malaria", -h)
    f["ly_target"] = lag("log_y", -h)
    f["target_month"] = f.target_date.dt.month
    for k in range(3):
        f[f"ly_l{k}"] = lag("log_y", k)
    f["ly_seas"] = lag("log_y", 12 - h)            # same calendar month one year before the target
    for c in CLIM:
        for k in range(3):
            f[f"{c}_l{k}"] = lag(c, k)
    f["rain_sum2"] = np.log1p(p.Rainfall_mm_month + lag("Rainfall_mm_month", 1))
    f["m_sin"] = np.sin(2 * np.pi * f.target_month / 12)
    f["m_cos"] = np.cos(2 * np.pi * f.target_month / 12)
    f["t_idx"] = p.t
    return f.dropna(subset=["target_date"])


def stats_from_train(tr):
    """District / district-month climatology and outbreak thresholds from training targets only."""
    dm = tr.groupby("District").ly_target.agg(["mean", "std"]).rename(columns={"mean": "d_mean", "std": "d_sd"})
    cm = tr.groupby(["District", "target_month"]).ly_target.agg(["mean", "std", "count"]).reset_index()
    cm.columns = ["District", "target_month", "clim", "clim_sd", "clim_n"]
    # endemic channel: mean + 2 SD of log(1+cases) for the same district and calendar month
    cm["thr"] = cm.clim + 2 * cm.clim_sd.fillna(cm.clim_sd.median())
    return dm, cm


def loyo_threshold(tr):
    """Leave-one-year-out endemic threshold for training labels: a month cannot exceed mean + 2 SD of a
    sample that contains itself when only a few years are available, so each training month is compared
    with the other training years of the same district and calendar month."""
    yr = tr.target_date.dt.year
    out = pd.Series(np.nan, index=tr.index)
    for (d, m), g in tr.groupby(["District", "target_month"]):
        for y in g.target_date.dt.year.unique():
            other = g.ly_target[g.target_date.dt.year != y]
            if len(other) >= 2:
                out[g.index[g.target_date.dt.year == y]] = other.mean() + 2 * other.std()
    fb = tr.d_mean + 2 * tr.d_sd                                     # fallback: district-level channel
    return out.fillna(fb)


def add_stats(df, dm, cm):
    df = df.merge(dm, left_on="District", right_index=True, how="left")
    df = df.merge(cm, on=["District", "target_month"], how="left")
    # climatology of the origin month, used to impute missing case lags
    oc = cm.rename(columns={"target_month": "o_month", "clim": "clim_o"})[["District", "o_month", "clim_o"]]
    df["o_month"] = df.origin.dt.month
    df = df.merge(oc, on=["District", "o_month"], how="left")
    df["clim"] = df.clim.fillna(df.d_mean)
    df["clim_o"] = df.clim_o.fillna(df.d_mean)
    df["thr"] = df.thr.fillna(df.d_mean + 2 * df.d_sd)
    return df


TREE_FEATS = ["ly_l0", "ly_l1", "ly_l2", "ly_seas", "clim", "d_mean", "m_sin", "m_cos", "rain_sum2"] + \
             [f"{c}_l{k}" for c in CLIM for k in range(3)]


def impute(df):
    X = df[TREE_FEATS].copy()
    for c in ["ly_l0", "ly_l1", "ly_l2", "ly_seas"]:
        X[c + "_miss"] = X[c].isna().astype(float)
        X[c] = X[c].fillna(df.clim_o if c != "ly_seas" else df.clim)
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median())
    return X


def lstm_arrays(df, sc):
    """Sequence of the last SEQ months (oldest first) of per-step features, plus static features."""
    steps = []
    for k in reversed(range(SEQ)):
        ly = df["seq_ly_l%d" % k]
        miss = ly.isna().astype(float)
        ly = ((ly.fillna(df.clim_o) - df.d_mean) / df.d_sd.clip(lower=0.1))
        cl = [(df[f"seq_{c}_l{k}"] - sc[c][0]) / sc[c][1] for c in CLIM]
        steps.append(np.column_stack([ly, *cl, miss]))
    Xs = np.nan_to_num(np.stack(steps, axis=1))
    Xt = np.column_stack([(df.clim - df.d_mean) / df.d_sd.clip(lower=0.1), df.m_sin, df.m_cos,
                          ((df.ly_seas.fillna(df.clim) - df.d_mean) / df.d_sd.clip(lower=0.1))])
    return Xs, np.nan_to_num(Xt)


def add_seq(df, h):
    base = p.set_index(["District", "date"])
    for k in range(SEQ):
        key = pd.MultiIndex.from_arrays([df.District, df.origin - pd.DateOffset(months=k)])
        df["seq_ly_l%d" % k] = base.log_y.reindex(key).values
        for c in CLIM:
            df[f"seq_{c}_l{k}"] = base[c].reindex(key).values
    return df


def fit_predict(tr, te, h, seeds=5):
    """Return dict of log-scale predictions for te, for every model."""
    out = {}
    out["Persistence"] = te.ly_l0.fillna(te.clim).values
    out["Seasonal naive"] = te.ly_seas.fillna(te.clim).values
    out["Climatology"] = te.clim.values
    Xtr, Xte = impute(tr), impute(te)
    # Poisson regression on counts (climate-lag regression baseline)
    dtr = pd.get_dummies(tr.District).reindex(columns=D, fill_value=0).astype(float).values
    dte = pd.get_dummies(te.District).reindex(columns=D, fill_value=0).astype(float).values
    ss = StandardScaler().fit(Xtr)
    glm = PoissonRegressor(alpha=1e-3, max_iter=5000).fit(np.hstack([ss.transform(Xtr), dtr]), tr.y)
    out["Poisson regression"] = np.log1p(glm.predict(np.hstack([ss.transform(Xte), dte])))
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=2)
    out["Random forest"] = rf.fit(Xtr, tr.ly_target).predict(Xte)
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                        min_samples_leaf=20, random_state=0)
    hgb.fit(tr[TREE_FEATS], tr.ly_target)
    out["Gradient boosting"] = hgb.predict(te[TREE_FEATS])
    # LSTM (target standardised by district), ensemble of seeds; last 12 training months as early-stop set
    sc = {c: (p[c].mean(), p[c].std()) for c in CLIM}
    Xs_tr, Xt_tr = lstm_arrays(tr, sc); Xs_te, Xt_te = lstm_arrays(te, sc)
    z = ((tr.ly_target - tr.d_mean) / tr.d_sd.clip(lower=0.1)).values
    es = (tr.target_date > tr.target_date.max() - pd.DateOffset(months=12)).values
    preds = []
    for s in range(seeds):
        m = LSTMRegressor(hidden=16, lr=0.01, epochs=600, l2=1e-4, patience=60, seed=s)
        m.fit(Xs_tr[~es], Xt_tr[~es], z[~es], Xs_tr[es], Xt_tr[es], z[es])
        preds.append(m.predict(Xs_te, Xt_te))
    out["LSTM"] = np.mean(preds, 0) * te.d_sd.clip(lower=0.1).values + te.d_mean.values
    return out, hgb


def bn_predict(tr, te):
    bn = BayesNetOutbreak().fit(tr)
    return bn.predict_proba(te), bn


# ------------------------------------------------------------------ main loop
records = []
importances = {}
bn_struct = None
for h in HORIZONS:
    F = add_seq(build(h), h)
    for fold, (a, b) in FOLDS.items():
        tr = F[(F.target_date < a) & F.ly_target.notna() & F.ly_l0.notna()].copy()
        te = F[(F.target_date >= a) & (F.target_date <= b) & (F.ly_target.notna() | (fold == "future")) & F.ly_l0.notna()].copy()
        if fold == "future":                       # forecasts issued from the last observed month (Mar 2025)
            te = te[te.origin == p.loc[p.observed, "date"].max()]
        dm, cm = stats_from_train(tr)
        tr, te = add_stats(tr, dm, cm), add_stats(te, dm, cm)
        tr["thr_loyo"] = loyo_threshold(tr)
        tr["outbreak"] = (tr.ly_target > tr.thr_loyo).astype(int)
        te["outbreak"] = np.where(te.ly_target.isna(), np.nan, (te.ly_target > te.thr).astype(float))
        preds, hgb = fit_predict(tr, te, h)
        te["p_BN"], bn = bn_predict(tr, te)
        if fold == "test2022" and h == 1:
            bn_struct = bn.describe()
            from sklearn.inspection import permutation_importance
            pi = permutation_importance(hgb, te[TREE_FEATS], te.ly_target, n_repeats=20, random_state=0,
                                        scoring="neg_mean_absolute_error")
            importances = pd.Series(pi.importances_mean, index=TREE_FEATS).sort_values(ascending=False)
        for k, v in preds.items():
            te["pred_" + k] = v
        te["h"], te["fold"] = h, fold
        records.append(te)
        print(f"h={h} {fold}: train={len(tr)} test={len(te)} outbreaks test={te.outbreak.sum()} train rate={tr.outbreak.mean():.3f}")

R = pd.concat(records, ignore_index=True)
MODELS = ["Persistence", "Seasonal naive", "Climatology", "Poisson regression", "Random forest",
          "Gradient boosting", "LSTM"]
# ---------------- tuning rule: each period is tuned on the two most recent out-of-sample periods before it
# (hybrid weight, outbreak-probability scale, Bayesian-network blend, conformal width and alert thresholds).
# The 2022 test can only use 2020-21; the 2024-25 test uses 2021-22; the Apr-Jun 2025 forecast uses 2022 and 2024-25.
# An initial version tuned every period on 2020-21; its results are kept in results/archive_initial_tuning_2020_21.
TUNE = {"val2020": ["val2020", "val2021"], "val2021": ["val2020", "val2021"], "test2022": ["val2020", "val2021"],
        "test2024": ["val2021", "test2022"], "future": ["test2022", "test2024"]}
PMODELS = ["Seasonal naive", "Gradient boosting", "LSTM", "Hybrid", "BN", "Hybrid+BN"]
MODELS.append("Hybrid")
CANDS = np.linspace(0.05, 0.95, 19)
hyb, thr_p = {}, {}
for fold, tune in TUNE.items():
    for h in HORIZONS:
        tgt = (R.fold == fold) & (R.h == h)
        if not tgt.any():
            continue
        v = R[R.fold.isin(tune) & (R.h == h) & R.ly_target.notna()].copy()
        # hybrid: weight between LSTM and the better tree model
        tree = min(["Random forest", "Gradient boosting"], key=lambda m: np.mean(np.abs(v["pred_" + m] - v.ly_target)))
        ws = np.linspace(0, 1, 11)
        w = float(ws[np.argmin([np.mean(np.abs(x * v.pred_LSTM + (1 - x) * v["pred_" + tree] - v.ly_target)) for x in ws])])
        v["pred_Hybrid"] = w * v.pred_LSTM + (1 - w) * v["pred_" + tree]
        R.loc[tgt, "pred_Hybrid"] = w * R.loc[tgt, "pred_LSTM"] + (1 - w) * R.loc[tgt, "pred_" + tree]
        st = dict(tuned_on=tune, tree=tree, w_lstm=w)
        # outbreak probability from each count model (Gaussian error on log scale)
        for m in MODELS:
            sd = float(np.std(v["pred_" + m] - v.ly_target))
            v["p_" + m] = norm.sf((v.thr - v["pred_" + m]) / sd)
            R.loc[tgt, "p_" + m] = norm.sf((R.loc[tgt, "thr"] - R.loc[tgt, "pred_" + m]) / sd)
        # blend with the Bayesian network, alpha by Brier score
        al = np.linspace(0, 1, 11)
        a = float(al[np.argmin([np.mean((x * v.p_Hybrid + (1 - x) * v.p_BN - v.outbreak) ** 2) for x in al])])
        v["p_Hybrid+BN"] = a * v.p_Hybrid + (1 - a) * v.p_BN
        R.loc[tgt, "p_Hybrid+BN"] = a * R.loc[tgt, "p_Hybrid"] + (1 - a) * R.loc[tgt, "p_BN"]
        st["alpha"] = a
        # split-conformal intervals on the log scale
        res = np.abs(v.pred_Hybrid - v.ly_target).values
        n = len(res)
        for lvl in [0.8, 0.95]:
            q = float(np.quantile(res, min(1, np.ceil((n + 1) * lvl) / n), method="higher"))
            st[f"q{int(lvl*100)}"] = q
            R.loc[tgt, f"lo{int(lvl*100)}"] = np.expm1(R.loc[tgt, "pred_Hybrid"] - q).clip(lower=0)
            R.loc[tgt, f"hi{int(lvl*100)}"] = np.expm1(R.loc[tgt, "pred_Hybrid"] + q)
        # alert threshold per model: maximise F1 on the tuning periods
        for m in PMODELS:
            f1s = [precision_recall_fscore_support(v.outbreak, v["p_" + m] >= c, average="binary", zero_division=0)[2] for c in CANDS]
            thr_p[(fold, m, h)] = float(CANDS[int(np.argmax(f1s))])
        hyb[f"{fold}|h{h}"] = st

# ---------------- metrics
def count_metrics(d, m):
    yhat = np.expm1(d["pred_" + m]).clip(lower=0)
    e = yhat - d.y
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)),
                MAE_log=np.mean(np.abs(d["pred_" + m] - d.ly_target)),
                MedAPE=np.median(np.abs(e) / d.y.clip(lower=1)) * 100)

rows = []
for (fold, h), d in R[R.fold != "future"].groupby(["fold", "h"]):
    base = count_metrics(d, "Seasonal naive")["MAE"]
    for m in MODELS:
        cm_ = count_metrics(d, m)
        cm_.update(fold=fold, h=h, model=m, skill_vs_seasonal_naive=1 - cm_["MAE"] / base)
        if m == "Hybrid":
            cm_["cov80"] = np.mean((d.y >= d.lo80) & (d.y <= d.hi80))
            cm_["cov95"] = np.mean((d.y >= d.lo95) & (d.y <= d.hi95))
        rows.append(cm_)
CM = pd.DataFrame(rows)

rows = []
for (fold, h), d in R[R.fold != "future"].groupby(["fold", "h"]):
    for m in PMODELS:
        pr = d["p_" + m]; al = pr >= thr_p[(fold, m, h)]
        P, Rc, F1, _ = precision_recall_fscore_support(d.outbreak, al, average="binary", zero_division=0)
        rows.append(dict(fold=fold, h=h, model=m, n=len(d), outbreaks=int(d.outbreak.sum()), alerts=int(al.sum()),
                         precision=P, recall=Rc, F1=F1,
                         AUPRC=average_precision_score(d.outbreak, pr) if d.outbreak.any() else np.nan,
                         AUROC=roc_auc_score(d.outbreak, pr) if 0 < d.outbreak.mean() < 1 else np.nan,
                         Brier=np.mean((pr - d.outbreak) ** 2), alert_threshold=thr_p[(fold, m, h)]))
DM = pd.DataFrame(rows)

# ---------------- early-warning lead time on 2022 flood season (Hybrid+BN alerts)
T = R[R.fold == "test2022"].copy()
T["alert"] = [p_ >= thr_p[("test2022", "Hybrid+BN", h)] for p_, h in zip(T["p_Hybrid+BN"], T.h)]
T["issued"] = T.origin
lead = []
for dname, d in T[T.h == 1].groupby("District"):
    d = d.sort_values("target_date").reset_index(drop=True)
    if d.outbreak.sum() == 0:
        continue
    # runs of consecutive outbreak months; keep the run that contains the largest outbreak month
    mi = d.target_date.dt.year * 12 + d.target_date.dt.month
    run_id = ((d.outbreak != d.outbreak.shift()) | (mi.diff() != 1)).cumsum()
    ob = d[d.outbreak == 1]
    main = ob[run_id[ob.index] == run_id[ob.y.idxmax()]]
    onset, peak = main.target_date.min(), main.loc[main.y.idxmax(), "target_date"]
    a = T[(T.District == dname) & T.alert & T.target_date.isin(main.target_date) & (T.issued < peak)]
    first = a.issued.min() if len(a) else pd.NaT
    mdiff = lambda x, y: (x.year - y.year) * 12 + x.month - y.month
    lead.append(dict(District=dname, onset=onset.strftime("%Y-%m"), peak=peak.strftime("%Y-%m"),
                     episode_months=int(len(main)), peak_cases=int(main.y.max()),
                     first_correct_alert_issued=first.strftime("%Y-%m") if pd.notna(first) else "",
                     lead_months_before_peak=mdiff(peak, first) if pd.notna(first) else np.nan,
                     alert_before_onset=bool(pd.notna(first) and first < onset)))
LT = pd.DataFrame(lead)

# ---------------- save
R.to_csv(OUT / "tables/all_predictions.csv", index=False)
CM.round(4).to_csv(OUT / "tables/count_metrics.csv", index=False)
DM.round(4).to_csv(OUT / "tables/outbreak_metrics.csv", index=False)
LT.to_csv(OUT / "tables/lead_time_2022.csv", index=False)
importances.round(4).to_csv(OUT / "tables/permutation_importance_gb_h1_2022.csv", header=["MAE_increase_log"])
json.dump(dict(hybrid=hyb, alert_thresholds={f"{f}|{m}|h{h}": v for (f, m, h), v in thr_p.items()}, bn=bn_struct),
          open(OUT / "tables/model_settings.json", "w"), indent=2, default=str)

pd.set_option("display.width", 220)
print(json.dumps(hyb, indent=1))
for fold in ["test2022", "test2024"]:
    print("\n==", fold)
    print(CM[CM.fold == fold].pivot_table(index="model", columns="h", values=["MAE", "MAE_log", "skill_vs_seasonal_naive"]).round(3))
    print(DM[DM.fold == fold].pivot_table(index="model", columns="h", values=["precision", "recall", "F1", "AUPRC", "Brier"]).round(3))
print(CM[CM.model == "Hybrid"][["fold", "h", "cov80", "cov95"]])
FU = R[R.fold == "future"].copy()
FU["alert"] = [p_ >= thr_p[("future", "Hybrid+BN", h)] for p_, h in zip(FU["p_Hybrid+BN"], FU.h)]
fut = pd.DataFrame({"District": FU.District, "forecast_month": FU.target_date.dt.strftime("%Y-%m"), "months_ahead": FU.h,
                    "forecast_cases": np.expm1(FU.pred_Hybrid).round(0), "lo95": FU.lo95.round(0), "hi95": FU.hi95.round(0),
                    "outbreak_threshold_cases": np.expm1(FU.thr).round(0), "p_outbreak": FU["p_Hybrid+BN"].round(3), "alert": FU.alert})
fut.sort_values(["forecast_month", "p_outbreak"], ascending=[True, False]).to_csv(OUT / "tables/future_forecast_apr_jun_2025.csv", index=False)
print(fut.sort_values(["forecast_month", "p_outbreak"], ascending=[True, False]).groupby("forecast_month").head(5).to_string())
print(LT.to_string()); print(LT.lead_months_before_peak.describe())
print(importances.head(10))
