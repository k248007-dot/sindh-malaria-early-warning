# Early Warning of Malaria Outbreaks in Sindh, Pakistan

This project forecasts suspected malaria cases 1–3 months ahead for 26 districts of Sindh and flags outbreak months. It uses monthly surveillance data and NASA POWER climate data. Models are developed on 2017–2022. 2023 is excluded because only 3–8 of 26 districts reported. Jul 2024 – Mar 2025 is an external test, and the last model forecasts Apr–Jun 2025. The hybrid model combines an LSTM with a random forest for case counts and a Bayesian network for outbreak probability. Split-conformal prediction gives the uncertainty intervals. A governance layer based on the **NIST AI Risk Management Framework (AI RMF 1.0)** checks every forecast run and decides whether alerts can be released.

**Web dashboard:** `docs/index.html` is one file that holds the data, the charts and the d3 library, with no server needed. Publish it with GitHub Pages (see below) and share the link with anyone.

## Repository structure

```
├── data/raw/                     Sindh_Malaria_Climate_Data.xlsx (district-month panel)
├── src/
│   ├── data_prep.py              loads data, builds complete district x month grid
│   ├── descriptives.py           data audit, summary tables, Fig. 2, heatmap
│   ├── explanatory.py            lag correlations, Poisson GLM (cluster-robust SEs)
│   ├── lstm_numpy.py             LSTM in NumPy with gradient check
│   ├── bayes_net.py              discrete Bayesian network (expert structure)
│   ├── forecasting.py            baselines, RF, gradient boosting, LSTM, BN, hybrid, conformal, evaluation
│   ├── figures_results.py        forecast, precision-recall and importance figures
│   ├── governance.py             NIST AI RMF layer: risk register, checks, bias, drift, model card
│   ├── export_dashboard.py       tidy CSVs that feed the dashboard
│   ├── fig_framework.py          framework diagram (Fig. 1)
│   └── style.py                  plot style
├── results/
│   ├── tables/                   all metrics and model outputs (CSV / JSON)
│   ├── figures/                  all figures (PNG, 300 dpi)
│   ├── governance/               risk_register.csv, monitoring_checks.csv, drift_psi.csv,
│   │                             group/district performance, calibration, model_card.md
│   └── dashboard_data/           CSV files loaded by the dashboard
├── report/                       IEEE-format project report (PDF)
├── run_all.py                    runs the full pipeline (about 2 minutes on a laptop CPU)
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/<username>/sindh-malaria-early-warning.git
cd sindh-malaria-early-warning
pip install -r requirements.txt
python run_all.py
```

All results in `results/` are recreated. Random seeds are fixed, so re-runs give the same numbers.

## Design

- **Outcome:** monthly suspected malaria cases per district (admissions and deaths are summarised only).
- **Outbreak label:** cases above an endemic channel, the mean + 2 SD of log(1+cases) for that district and calendar month. Only training years are used. Training labels use a leave-one-year-out channel.
- **Validation:** rolling origin, with no shuffling.
  - Validation folds: 2020 and 2021.
  - Primary test: 2022, the flood year.
  - External test: Jul 2024 – Mar 2025, scored by a model trained only on 2017–2022.
  - Forecast: Apr–Jun 2025, issued from Mar 2025 by a model retrained on all observed months (`results/tables/future_forecast_apr_jun_2025.csv`).
- **Tuning rule:** each period is tuned on the two most recent out-of-sample periods before it. The 2022 test uses 2020–21, the 2024–25 test uses 2021–22, and the 2025 forecast uses 2022 and 2024–25. This covers the hybrid weight, the Bayesian-network blend, the conformal interval width and the alert thresholds. An initial version tuned everything on 2020–21; its results are in `results/archive_initial_tuning_2020_21/`.
- **Horizons:** 1, 2 and 3 months ahead.
- **Models:** persistence, seasonal naive, climatology, Poisson regression, random forest, histogram gradient boosting, LSTM (5-seed ensemble), Bayesian network, hybrid.

## Key results (2022 test year)

| | Result |
|---|---|
| 1-month MAE vs seasonal naive | 19–26 % lower for all learned models |
| Best count model, 1 month | Poisson regression on lagged cases (MAE 1,059) |
| 95 % conformal interval coverage | 96 % |
| Outbreak AUPRC, 1 month (prevalence 0.23) | 0.68 for Hybrid + BN vs 0.37 for seasonal naive |
| Early alerts | 7 of 23 district outbreaks alerted before onset; median 2 months before peak |

## Publishing the web dashboard (GitHub Pages)

1. Push this repository to GitHub. It must be **public** for free GitHub Pages.
2. On GitHub, open the repository, then **Settings → Pages**.
3. Under *Build and deployment*, set **Source: Deploy from a branch**, **Branch: `main`**, **Folder: `/docs`**, and click **Save**.
4. The `docs/.nojekyll` file must be present: it stops GitHub's Jekyll build, which can fail on this page. After 1–2 minutes the page shows your link: `https://<username>.github.io/sindh-malaria-early-warning/`.
5. After re-running the analysis, rebuild the dashboard with `python src/build_web_dashboard.py web/d3.v7.min.js`, then commit and push. The site updates by itself.

## AI governance (NIST AI RMF)

| Function | What the code does |
|---|---|
| **Govern** | Writes the model card: intended use, out-of-scope uses, model/data/decision owners, and human sign-off for every alert |
| **Map** | Builds a risk register of 10 risks. Each risk has an AI RMF category, a trustworthy characteristic, likelihood, impact, evidence and a mitigation |
| **Measure** | Runs 26 automated checks: skill, interval coverage, outbreak recall and precision, error disparity across district groups (fairness), drift (population stability index), data completeness, privacy |
| **Manage** | Applies a release gate: if a critical check fails, alerts need human review. Also sets retrain triggers (PSI > 0.25, or 95 % coverage < 0.90) |

Current status: 11 checks pass, 9 warn, 6 fail. **Release decision: human review required**, because 2022 outbreak recall was 0.14.

## Key results (Jul 2024 – Mar 2025 external test, tuned on 2021–22)

| | Result |
|---|---|
| 1-month MAE vs seasonal naive | 29 % lower (hybrid) |
| 95 % interval coverage | 95 % |
| Outbreak alerts (Hybrid + BN) | precision 0.76, recall 0.81, AUPRC 0.89 (0.54 recall under the initial 2020–21 tuning) |

## Data notes

- 2023 is excluded (3–8 districts reported). There are no reports for Jan–Jun 2024.
- The three Karachi districts share one climate series.
- Larkana, Dec 2022 (38,754 cases) and the May 2020 rainfall (270–580 mm) look implausible. Both are kept, and the rainfall is examined in a sensitivity analysis.

## Acknowledgment

The climate data come from the NASA Langley Research Center POWER Project, funded through the NASA Earth Science Directorate Applied Science Program.

## Authors

Muhammad Jawwad (24K-8007) and Hassan Moin (24K-8008)
Department of Software Engineering, National University of Computer and Emerging Sciences, Karachi Campus
