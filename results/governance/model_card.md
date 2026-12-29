# Model card: Sindh malaria early-warning model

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
- 2022 test, 1 month ahead: hybrid MAE 1147 cases vs 1429 for the seasonal naive forecast; Poisson regression 1059.
- 95% interval coverage 0.96 (2022), 0.95 (2024-25).
- Outbreak detection 2022: AUPRC 0.68, precision 1.00, recall 0.14.

## Known limitations and risks (MAP 5, MANAGE)
- Did not anticipate most of the 2022 flood surge; recall is low at the validation-tuned threshold.
- Error is higher in districts with incomplete reporting (disparity ratio 1.97).
- Monitoring status: {'pass': 11, 'warn': 9, 'fail': 6}. Release decision: **human review required**.
- Full risk register: risk_register.csv. Monitoring checks: monitoring_checks.csv.

## Maintenance (MANAGE 4)
- Re-run governance checks after every season; retrain when PSI > 0.25 or 95% coverage < 0.90.
- Log every alert, the decision taken and the observed outcome.
