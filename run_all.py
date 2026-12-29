"""Run the full analysis: audit/descriptives -> climate model -> forecasting -> figures."""
import runpy, sys
from pathlib import Path
SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
for step in ["descriptives", "explanatory", "forecasting", "figures_results", "governance", "export_dashboard", "build_web_dashboard", "fig_framework"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
