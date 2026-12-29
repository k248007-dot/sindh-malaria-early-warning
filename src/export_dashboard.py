"""Write the tidy CSV files that feed the project dashboard (results/dashboard_data)."""
import numpy as np, pandas as pd, json
from data_prep import load_panel, ROOT
OUT = ROOT / "results" / "dashboard_data"; OUT.mkdir(parents=True, exist_ok=True)
TAB, GOV = ROOT / "results/tables", ROOT / "results/governance"
p = load_panel()
o = p[p.observed]

m = o.groupby("date").agg(mean_cases=("Suspected_Malaria", "mean"), mean_rain_mm=("Rainfall_mm_month", "mean"),
                          districts_reporting=("District", "nunique")).reset_index()
m = m[m.districts_reporting >= 15]
m["date"] = m.date.dt.strftime("%Y-%m-%d")
m.round(1).to_csv(OUT / "province_monthly.csv", index=False)

d = o[["District", "date", "Suspected_Malaria", "Malaria_Admissions", "Malaria_Deaths", "Rainfall_mm_month"]].copy()
d.columns = ["district", "date", "suspected", "admissions", "deaths", "rain_mm"]
d["date"] = d.date.dt.strftime("%Y-%m-%d")
d.round(1).to_csv(OUT / "district_monthly.csv", index=False)

y = o.groupby("Year").agg(districts=("District", "nunique"), suspected=("Suspected_Malaria", "sum"),
                          admissions=("Malaria_Admissions", "sum"), deaths=("Malaria_Deaths", "sum")).reset_index()
y.columns = ["year", "districts", "suspected", "admissions", "deaths"]
y.to_csv(OUT / "year_summary.csv", index=False)

R = pd.read_csv(TAB / "all_predictions.csv", parse_dates=["target_date"])
S = json.load(open(TAB / "model_settings.json"))
R = R[R.fold.isin(["test2022", "test2024", "future"])].copy()
R["alert"] = [int(pv >= S["alert_thresholds"][f"{f}|Hybrid+BN|h{h}"]) for pv, h, f in zip(R["p_Hybrid+BN"], R.h, R.fold)]
F = pd.DataFrame({"test_period": R.fold.map({"test2022": "2022", "test2024": "Jul 2024-Mar 2025", "future": "Forecast Apr-Jun 2025"}), "horizon": R.h,
                  "district": R.District, "target_month": R.target_date.dt.strftime("%Y-%m-%d"),
                  "observed": R.y, "forecast": np.expm1(R.pred_Hybrid).clip(lower=0),
                  "seasonal_naive": np.expm1(R["pred_Seasonal naive"]).clip(lower=0),
                  "lo80": R.lo80, "hi80": R.hi80, "lo95": R.lo95, "hi95": R.hi95,
                  "p_outbreak": R["p_Hybrid+BN"], "outbreak": R.outbreak, "alert": R.alert})
F.round(3).to_csv(OUT / "forecasts.csv", index=False)

# tile map layout: one square per district, placed roughly by location (column = west->east, row = north->south)
TILES = {"Jacobabad": (2, 0), "Kashmore": (4, 0), "Kamber": (1, 1), "Shikarpur": (2, 1), "Sukkur": (3, 1), "Ghotki": (4, 1),
         "Larkana": (2, 2), "Khairpur": (3, 2), "Dadu": (1, 3), "Naushero Feroze": (2, 3), "Jamshoro": (1, 4),
         "Shaheed Benazirabad": (2, 4), "Sanghar": (3, 4), "Malir": (0, 5), "Matiari": (2, 5), "Tando Allahyar": (3, 5),
         "Mirpurkhas": (4, 5), "Umerkot": (5, 5), "Karachi Central": (0, 6), "Hyderabad": (2, 6), "Tando Muhamad Khan": (3, 6),
         "Tharparkar": (5, 6), "Karachi South": (0, 7), "Thatta": (1, 7), "Sujawal": (2, 7), "Badin": (3, 7)}
assert set(TILES) == set(p.District.unique()), set(p.District.unique()) ^ set(TILES)
pd.DataFrame([dict(district=k, col=v[0], row=v[1]) for k, v in TILES.items()]).to_csv(OUT / "district_tiles.csv", index=False)

c = pd.read_csv(TAB / "count_metrics.csv")
c = c[c.fold.isin(["test2022", "test2024"])]
c["test_period"] = c.fold.map({"test2022": "2022", "test2024": "Jul 2024-Mar 2025"})
c[["test_period", "h", "model", "MAE", "RMSE", "MAE_log", "skill_vs_seasonal_naive", "cov80", "cov95"]].round(3)\
    .rename(columns={"h": "horizon"}).to_csv(OUT / "count_metrics.csv", index=False)
k = pd.read_csv(TAB / "outbreak_metrics.csv")
k = k[k.fold.isin(["test2022", "test2024"])]
k["test_period"] = k.fold.map({"test2022": "2022", "test2024": "Jul 2024-Mar 2025"})
k[["test_period", "h", "model", "outbreaks", "alerts", "precision", "recall", "F1", "AUPRC", "Brier"]].round(3)\
    .rename(columns={"h": "horizon"}).to_csv(OUT / "outbreak_metrics.csv", index=False)
pd.read_csv(TAB / "lead_time_2022.csv").to_csv(OUT / "lead_time_2022.csv", index=False)
g = pd.read_csv(TAB / "glm_incidence_rate_ratios.csv"); g.round(4).to_csv(OUT / "climate_irr.csv", index=False)
imp = pd.read_csv(TAB / "permutation_importance_gb_h1_2022.csv")
imp.columns = ["feature", "mae_increase"]; imp.head(10).round(4).to_csv(OUT / "importance.csv", index=False)
for f in ["monitoring_checks", "risk_register", "drift_psi", "group_performance_2022", "district_performance_2022"]:
    pd.read_csv(GOV / f"{f}.csv").round(3).to_csv(OUT / f"{f}.csv", index=False)
print(sorted(x.name for x in OUT.iterdir()))
