"""AI governance layer mapped to the NIST AI Risk Management Framework (AI RMF 1.0).

GOVERN  : roles, intended use, human-in-the-loop alert policy (written to model_card.md)
MAP     : context and risk register (risk_register.csv)
MEASURE : data quality, per-district performance (bias), drift (PSI), calibration, robustness
MANAGE  : monitoring checks with thresholds -> pass / warn / fail, and an alert-release decision
Everything is computed from the outputs of forecasting.py, so it re-runs with the pipeline.
"""
import json
import numpy as np, pandas as pd
from data_prep import load_panel, ROOT

OUT = ROOT / "results" / "governance"
OUT.mkdir(parents=True, exist_ok=True)
TAB = ROOT / "results" / "tables"
R = pd.read_csv(TAB / "all_predictions.csv", parse_dates=["target_date", "origin"])
CM = pd.read_csv(TAB / "count_metrics.csv")
DM = pd.read_csv(TAB / "outbreak_metrics.csv")
LT = pd.read_csv(TAB / "lead_time_2022.csv")
S = json.load(open(TAB / "model_settings.json"))
p = load_panel()
p["log_rain"] = np.log1p(p.Rainfall_mm_month)
KARACHI = {"Karachi Central", "Karachi South", "Malir"}

# ------------------------------------------------------------------ MEASURE 1: data quality
base = p[p.Year <= 2021]
dq = base.groupby("District")["observed"].mean().rename("completeness_2017_2021").to_frame()
dq["completeness_2022"] = p[p.Year == 2022].groupby("District")["observed"].mean()
win = (p.date >= "2024-07-01") & (p.date <= "2025-03-01")
dq["completeness_2024_25"] = p[win].groupby("District")["observed"].mean()
flags = pd.read_csv(TAB / "flagged_values.csv")
dq["flagged_values"] = flags.District.value_counts().reindex(dq.index).fillna(0).astype(int)
dq["shared_climate_series"] = dq.index.isin(KARACHI)
dq.round(3).to_csv(OUT / "data_quality_by_district.csv")

# ------------------------------------------------------------------ MEASURE 2: per-district performance (bias)
T = R[(R.fold == "test2022") & (R.h == 1)].copy()
thr = S["alert_thresholds"]["test2022|Hybrid+BN|h1"]
T["alert"] = T["p_Hybrid+BN"] >= thr
T["abs_log_err"] = (T.pred_Hybrid - T.ly_target).abs()
T["abs_err"] = (np.expm1(T.pred_Hybrid).clip(lower=0) - T.y).abs()
dp = T.groupby("District").agg(months=("y", "size"), mean_cases=("y", "mean"), log_MAE=("abs_log_err", "mean"),
                               MAE=("abs_err", "mean"), outbreak_months=("outbreak", "sum"))
hits = T[T.outbreak == 1].groupby("District").alert.mean()
dp["outbreak_recall"] = hits.reindex(dp.index)
dp["completeness_2017_2021"] = dq.completeness_2017_2021
burden = pd.qcut(base[base.observed].groupby("District").Suspected_Malaria.mean(), 3, labels=["low", "medium", "high"])
dp["burden_group"] = burden.reindex(dp.index).astype(str)
dp["reporting_group"] = np.where(dp.completeness_2017_2021 >= 0.95, "complete (>=95%)", "incomplete (<95%)")
dp["area_group"] = np.where(dp.index.isin(KARACHI), "Karachi (urban)", "rest of Sindh")
dp.round(3).to_csv(OUT / "district_performance_2022.csv")

groups = []
for col in ["burden_group", "reporting_group", "area_group"]:
    for g, d in T.assign(**{col: T.District.map(dp[col])}).groupby(col):
        ob = d[d.outbreak == 1]
        groups.append(dict(grouping=col.replace("_group", ""), group=g, districts=d.District.nunique(),
                           months=len(d), log_MAE=d.abs_log_err.mean(),
                           outbreak_months=int(ob.shape[0]),
                           outbreak_recall=ob.alert.mean() if len(ob) else np.nan))
GP = pd.DataFrame(groups)
GP["disparity_ratio_log_MAE"] = GP.groupby("grouping").log_MAE.transform(lambda s: s / s.min())
GP.round(3).to_csv(OUT / "group_performance_2022.csv", index=False)

# ------------------------------------------------------------------ MEASURE 3: drift (population stability index)
def psi(ref, new, bins=10):
    ref, new = ref.dropna(), new.dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref); b = np.histogram(new, edges)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))

feats = {"log_y": "Log suspected cases", "log_rain": "Log rainfall", "RH2M": "Relative humidity", "T2M_MIN": "Min. temperature"}
obs = p[p.observed]
ref_all = obs[obs.Year <= 2021]
drift = []
for period, sel in [("2022", obs.Year == 2022), ("Jul 2024-Mar 2025", (obs.date >= "2024-07-01") & (obs.date <= "2025-03-01"))]:
    new = obs[sel]
    ref = ref_all[ref_all.Month.isin(new.Month.unique())]           # same calendar months as the new period
    for f, lab in feats.items():
        v = psi(ref[f], new[f])
        drift.append(dict(period=period, feature=lab, PSI=v,
                          status="stable" if v < 0.10 else "moderate shift" if v < 0.25 else "major shift",
                          reference_mean=ref[f].mean(), new_mean=new[f].mean()))
DR = pd.DataFrame(drift)
DR.round(3).to_csv(OUT / "drift_psi.csv", index=False)

# ------------------------------------------------------------------ MEASURE 4: calibration (reliability table)
T["bin"] = pd.cut(T["p_Hybrid+BN"], [0, .1, .2, .3, .5, 1.0], include_lowest=True)
cal = T.groupby("bin", observed=True).agg(n=("outbreak", "size"), mean_predicted=("p_Hybrid+BN", "mean"),
                                         observed_rate=("outbreak", "mean")).reset_index()
cal["bin"] = cal["bin"].astype(str)
cal.round(3).to_csv(OUT / "calibration_2022_h1.csv", index=False)

# ------------------------------------------------------------------ MANAGE: monitoring checks
def m(fold, h, model, col, df=CM):
    return float(df[(df.fold == fold) & (df.h == h) & (df.model == model)][col].iloc[0])

checks = []
def add(check, nist, char, value, rule, status, action):
    checks.append(dict(check=check, nist_function=nist, trustworthy_characteristic=char, value=value,
                       rule=rule, status=status, action_if_not_pass=action))

for fold, lab in [("test2022", "2022"), ("test2024", "2024-25")]:
    v = m(fold, 1, "Hybrid", "skill_vs_seasonal_naive")
    add(f"Skill vs seasonal naive, h=1 ({lab})", "MEASURE 2.3", "Valid and reliable", round(v, 3), "> 0",
        "pass" if v > 0 else "fail", "Fall back to seasonal baseline; retrain")
    v = m(fold, 1, "Hybrid", "cov95")
    add(f"95% interval coverage, h=1 ({lab})", "MEASURE 2.3", "Valid and reliable", round(v, 3), ">= 0.90",
        "pass" if v >= 0.90 else "fail", "Recalibrate conformal quantile on recent data")
    v = m(fold, 1, "Hybrid", "cov80")
    add(f"80% interval coverage, h=1 ({lab})", "MEASURE 2.3", "Valid and reliable", round(v, 3), ">= 0.75",
        "pass" if v >= 0.75 else "warn" if v >= 0.70 else "fail", "Recalibrate conformal quantile on recent data")
    v = m(fold, 1, "Hybrid+BN", "recall", DM)
    add(f"Outbreak recall at alert threshold ({lab})", "MEASURE 2.6", "Safe", round(v, 3), ">= 0.50",
        "pass" if v >= 0.5 else "fail", "Lower threshold for epidemic season; human review of all high-risk districts")
    v = m(fold, 1, "Hybrid+BN", "precision", DM)
    add(f"Outbreak precision at alert threshold ({lab})", "MEASURE 2.5", "Valid and reliable", round(v, 3), ">= 0.50",
        "pass" if v >= 0.5 else "warn", "Review false alarms with district health officers")
    hy, po = m(fold, 1, "Hybrid", "MAE"), m(fold, 1, "Poisson regression", "MAE")
    add(f"Hybrid MAE vs simpler Poisson model ({lab})", "MEASURE 2.9", "Explainable and interpretable",
        round(hy / po, 3), "ratio <= 1.0", "pass" if hy <= po else "warn",
        "Prefer the simpler, more interpretable model for counts")
dr = GP[GP.grouping == "reporting"].disparity_ratio_log_MAE.max()
add("Error disparity, incomplete vs complete reporting districts (2022)", "MEASURE 2.11", "Fair, harmful bias managed",
    round(float(dr), 3), "<= 1.5", "pass" if dr <= 1.5 else "warn" if dr <= 2 else "fail",
    "Flag forecasts for low-completeness districts as low confidence")
db = GP[GP.grouping == "burden"].disparity_ratio_log_MAE.max()
add("Error disparity across burden tertiles (2022)", "MEASURE 2.11", "Fair, harmful bias managed",
    round(float(db), 3), "<= 1.5", "pass" if db <= 1.5 else "warn" if db <= 2 else "fail",
    "Review districts with largest errors; add district-specific features")
for _, r in DR.iterrows():
    add(f"Drift (PSI) {r.feature}, {r.period}", "MEASURE 2.4 / MANAGE 4.1", "Valid and reliable", round(r.PSI, 3),
        "< 0.10 stable, 0.10-0.25 warn, > 0.25 fail", "pass" if r.PSI < 0.10 else "warn" if r.PSI < 0.25 else "fail",
        "Retrain with recent data; add flood / anomaly inputs")
c22 = float(p[p.Year == 2022].observed.mean())
add("Data completeness, 2022", "MAP 2.3", "Valid and reliable", round(c22, 3), ">= 0.90",
    "pass" if c22 >= 0.9 else "fail", "Request missing reports before issuing forecasts")
c24 = float(p[win].observed.mean())
add("Data completeness, Jul 2024-Mar 2025", "MAP 2.3", "Valid and reliable", round(c24, 3), ">= 0.90",
    "pass" if c24 >= 0.9 else "fail", "Request missing reports before issuing forecasts")
add("Unusual case values (> 4 robust SD from district median)", "MAP 2.3", "Valid and reliable", int(len(flags)),
    "reviewed by data owner", "warn", "Most are real outbreaks; confirm Larkana Dec-2022 and May-2020 rainfall with data owners")
add("Personal data in training data", "MEASURE 2.10", "Privacy-enhanced", 0,
    "aggregated district-month counts only", "pass", "Keep patient-level data out of the pipeline")
CK = pd.DataFrame(checks)
CK.to_csv(OUT / "monitoring_checks.csv", index=False)

# alert-release decision (MANAGE 1.1 / 1.3): alerts go to humans; automatic release only if critical checks pass
critical = CK[CK.check.str.contains("coverage, h=1|recall|completeness, 2022|completeness, Jul")]
release = "human review required" if (critical.status == "fail").any() else "release with human sign-off"

# ------------------------------------------------------------------ MAP: risk register
L = {"L": 1, "M": 2, "H": 3}
risks = [
    ("R1", "MAP 1.1 / GOVERN 1", "Valid and reliable", "Forecasts used beyond intended scope (e.g. individual diagnosis or resource cuts)", "M", "H",
     "Intended use limited to district-level planning; stated in model card", "Model card; human sign-off on every alert"),
    ("R2", "MEASURE 2.6", "Safe", "Missed outbreak (false negative) delays vector control",
     "H", "H", f"2022 recall {m('test2022', 1, 'Hybrid+BN', 'recall', DM):.2f}; 16 of 23 outbreak episodes had no early alert",
     "Seasonal threshold review; lower threshold in monsoon; human review of high-risk districts"),
    ("R3", "MEASURE 2.5", "Valid and reliable", "False alarms waste scarce resources and erode trust", "L", "M",
     f"2022 precision {m('test2022', 1, 'Hybrid+BN', 'precision', DM):.2f}", "Track alert precision each season"),
    ("R4", "MEASURE 2.4 / MANAGE 4.1", "Valid and reliable", "Distribution shift after extreme events (floods)", "H", "H",
     "PSI of log cases " + ", ".join(f"{r.period}: {r.PSI:.2f}" for r in DR[DR.feature == 'Log suspected cases'].itertuples()),
     "Drift monitoring; retrain after each season; add flood-extent inputs"),
    ("R5", "MEASURE 2.11", "Fair, harmful bias managed", "Worse performance for districts with incomplete reporting or low burden", "M", "M",
     f"log-MAE disparity: reporting {dr:.2f}, burden {db:.2f}", "Report per-district accuracy; flag low-confidence districts"),
    ("R6", "MAP 2.3", "Valid and reliable", "Data-quality errors in source data (implausible values, missing 2023)", "H", "M",
     f"{len(flags)} unusual values (2 judged implausible); 2023 excluded (only 3-8 of 26 districts reported)", "Data audit before each run; confirm with data owner"),
    ("R7", "MEASURE 2.9", "Explainable and interpretable", "Opaque deep model not trusted or misread by health officers", "M", "M",
     "Permutation importance and Bayesian-network probabilities reported; Poisson model as transparent alternative",
     "Show drivers and uncertainty with every forecast"),
    ("R8", "MEASURE 2.10", "Privacy-enhanced", "Re-identification or misuse of health data", "L", "H",
     "Only aggregated district-month counts used", "Data-sharing agreement; no patient-level data in repository"),
    ("R9", "MEASURE 2.7", "Secure and resilient", "Tampering with input data or model files", "L", "M",
     "Code and results version-controlled on GitHub", "Checksums on input data; access control on repository"),
    ("R10", "GOVERN 2.1", "Accountable and transparent", "Unclear accountability when an alert is wrong", "M", "H",
     "Roles defined in model card", "Named owner for model, data and alert decisions; incident log"),
]
RR = pd.DataFrame(risks, columns=["id", "nist_function", "trustworthy_characteristic", "risk", "likelihood", "impact",
                                  "evidence_from_this_project", "mitigation"])
RR["risk_score"] = RR.likelihood.map(L) * RR.impact.map(L)
RR["rating"] = pd.cut(RR.risk_score, [0, 2, 4, 9], labels=["low", "medium", "high"]).astype(str)
RR.to_csv(OUT / "risk_register.csv", index=False)

# ------------------------------------------------------------------ GOVERN: model card
summary = dict(release_decision=release,
               checks=CK.status.value_counts().to_dict(),
               high_risks=int((RR.rating == "high").sum()),
               alert_threshold_h1=thr)
json.dump(summary, open(OUT / "governance_summary.json", "w"), indent=2)
card = f"""# Model card: Sindh malaria early-warning model

## Intended use (GOVERN 1, MAP 1)
- Monthly, district-level forecasts of suspected malaria cases 1-3 months ahead and outbreak probabilities for the Sindh Department of Health and malaria control programme.
- Decision support for planning vector control, diagnostics and drug stocks. A health officer reviews every alert before action.
- Out of scope: individual diagnosis or treatment, sub-district targeting, cutting services in districts with low forecasts.

## Roles and accountability (GOVERN 2.1)
- Model owner: project author (development, retraining, documentation).
- Data owner: district surveillance focal persons (data quality, corrections).
- Decision owner: provincial malaria control programme (acts on alerts).

## Data (MAP 2.3)
- 26 districts, monthly. Model development: Jan 2017 - Dec 2022. External test: Jul 2024 - Mar 2025. 2023 excluded (3-8 districts reported); no data Jan-Jun 2024.
- Aggregated counts only; no personal data.
- Climate: NASA POWER gridded data; the three Karachi districts share one series.

## Performance (MEASURE 2)
- 2022 test, 1 month ahead: hybrid MAE {m('test2022', 1, 'Hybrid', 'MAE'):.0f} cases vs {m('test2022', 1, 'Seasonal naive', 'MAE'):.0f} for the seasonal naive forecast; Poisson regression {m('test2022', 1, 'Poisson regression', 'MAE'):.0f}.
- 95% interval coverage {m('test2022', 1, 'Hybrid', 'cov95'):.2f} (2022), {m('test2024', 1, 'Hybrid', 'cov95'):.2f} (2024-25).
- Outbreak detection 2022: AUPRC {m('test2022', 1, 'Hybrid+BN', 'AUPRC', DM):.2f}, precision {m('test2022', 1, 'Hybrid+BN', 'precision', DM):.2f}, recall {m('test2022', 1, 'Hybrid+BN', 'recall', DM):.2f}.

## Known limitations and risks (MAP 5, MANAGE)
- Did not anticipate most of the 2022 flood surge; recall is low at the validation-tuned threshold.
- Error is higher in districts with incomplete reporting (disparity ratio {dr:.2f}).
- Monitoring status: {summary['checks']}. Release decision: **{release}**.
- Full risk register: risk_register.csv. Monitoring checks: monitoring_checks.csv.

## Maintenance (MANAGE 4)
- Re-run governance checks after every season; retrain when PSI > 0.25 or 95% coverage < 0.90.
- Log every alert, the decision taken and the observed outcome.
"""
open(OUT / "model_card.md", "w").write(card)
pd.set_option("display.width", 220)
print(GP.round(3).to_string()); print(DR.round(3).to_string()); print(CK[["check", "value", "status"]].to_string())
print(RR[["id", "rating", "evidence_from_this_project"]].to_string()); print(summary)
