"""Build a standalone, shareable web dashboard (docs/index.html) for GitHub Pages.

Everything is in one file: the data (from results/dashboard_data), the d3 library and the page code,
so it opens in any browser, offline too, with no server or Claude account.
"""
import csv, json, datetime, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB, DATA = ROOT / "web", ROOT / "results" / "dashboard_data"
D3 = Path(sys.argv[1]) if len(sys.argv) > 1 else WEB / "d3.v7.min.js"
AUTHORS = "Muhammad Jawwad (24K-8007) and Hassan Moin (24K-8008), Department of Software Engineering, National University of Computer and Emerging Sciences, Karachi Campus"

SOURCES = {  # dataset id used by the page -> CSV file
    "province": "province_monthly.csv", "district_monthly": "district_monthly.csv", "years": "year_summary.csv",
    "forecasts": "forecasts.csv", "count": "count_metrics.csv", "outbreak": "outbreak_metrics.csv",
    "lead": "lead_time_2022.csv", "irr": "climate_irr.csv", "importance": "importance.csv",
    "checks": "monitoring_checks.csv", "risks": "risk_register.csv", "drift": "drift_psi.csv",
    "groups": "group_performance_2022.csv", "tiles": "district_tiles.csv",
}


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: (v if v != "" else None) for k, v in r.items()} for r in csv.DictReader(f)]


data = {k: rows(DATA / v) for k, v in SOURCES.items()}
params = {"district": "Dadu", "period": "2022", "horizon": 1, "map_month": "F|2025-04-01"}
page = (WEB / "page.html").read_text(encoding="utf-8")
built = datetime.date.today().isoformat()
footer = f"""
<div class="site-foot">{AUTHORS}. Built {built} from the project's analysis outputs. Climate data: NASA Langley Research Center POWER Project.
Forecasts support district planning and need review by a health officer before any action.</div>"""
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sindh malaria early warning and AI governance</title>
<meta name="description" content="Malaria forecasts, outbreak alerts and NIST AI RMF governance checks for 26 districts of Sindh, Pakistan.">
<style>{(WEB / "tokens.css").read_text(encoding="utf-8")}</style>
<script>{D3.read_text(encoding="utf-8")}</script>
<script>window.__DATA__ = {json.dumps(data, separators=(",", ":"))}; window.__PARAMS__ = {json.dumps(params)};</script>
<script>{(WEB / "shim.js").read_text(encoding="utf-8")}</script>
</head>
<body>
<div id="dash-root">
{page}
{footer}
</div>
<script>dash._start();</script>
</body>
</html>
"""
out = ROOT / "docs" / "index.html"
out.write_text(html, encoding="utf-8")
(ROOT / "docs" / ".nojekyll").write_text("")  # serve files as they are (no Jekyll build on GitHub Pages)
print(out, round(len(html) / 1024), "KB")
