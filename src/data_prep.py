"""Load the Sindh malaria + climate panel and build a complete district-month grid."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Sindh_Malaria_Climate_Data.xlsx"

CLIMATE = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "Rainfall_mm_month", "WS2M",
           "ALLSKY_SFC_SW_DWN", "T2MDEW", "PS"]


EXCLUDE_YEARS = [2023]   # only 3-8 of 26 districts reported in 2023, so it is left out of the analysis


def load_panel(exclude_years=EXCLUDE_YEARS, extend_months=0):
    """District x month grid. exclude_years are blanked; extend_months adds empty future months."""
    df = pd.read_excel(RAW)
    df = df[~df.Year.isin(exclude_years)]
    df["date"] = pd.to_datetime(dict(year=df.Year, month=df.Month, day=1))
    # complete grid: every district x every month from Jan-2017 to the last month
    dates = pd.date_range(df.date.min(), df.date.max() + pd.DateOffset(months=extend_months), freq="MS")
    grid = pd.MultiIndex.from_product([sorted(df.District.unique()), dates],
                                      names=["District", "date"]).to_frame(index=False)
    p = grid.merge(df.drop(columns=["Year", "Month"]), on=["District", "date"], how="left")
    p["Year"], p["Month"] = p.date.dt.year, p.date.dt.month
    p["observed"] = p.Suspected_Malaria.notna()
    p["t"] = (p.Year - 2017) * 12 + p.Month - 1          # month index
    p["log_y"] = np.log1p(p.Suspected_Malaria)
    return p.sort_values(["District", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    p = load_panel()
    print(p.shape, p.observed.mean())
