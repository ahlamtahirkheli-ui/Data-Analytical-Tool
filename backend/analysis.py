"""Analysis functions that answer BCD's business questions from cleaned data."""
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CLEAN_DIR = Path(__file__).resolve().parent.parent / "data" / "cleaned"
AGE_SHEETS = {"16-24": 3, "25-34": 5, "35-44": 7, "45-54": 9, "55-64": 11}
EU27 = "European Union - 27 countries (from 2020)"


class AnalysisError(Exception):
    """Raised when the data needed for an analysis is missing or unusable."""


def load_clean(sheet_number: int, clean_dir=CLEAN_DIR) -> pd.DataFrame:
    """Read one cleaned sheet from the cleaned-data folder."""
    path = Path(clean_dir) / f"sheet_{sheet_number}_clean.csv"
    if not path.exists():
        raise AnalysisError(f"{path.name} not found. Load and clean Sheet {sheet_number} first.")
    return pd.read_csv(path)


def country_growth(df: pd.DataFrame, start: int = 2014, end: int = 2020) -> dict:
    """Q1: which country had the largest increase between two years?"""
    wide = df[~df["is_aggregate"]].pivot(index="geo", columns="year", values="value")
    for year in (start, end):
        if year not in wide.columns:
            raise AnalysisError(f"Year {year} is not in the data.")
    both = wide[[start, end]]

    excluded = []
    for country, row in both.iterrows():
        missing = [y for y in (start, end) if pd.isna(row[y])]
        if missing:
            excluded.append({"country": country, "missing_years": missing})
    if excluded:
        logger.info("Q1 excluded %d countries with missing data", len(excluded))

    ranked = both.dropna().copy()
    ranked["increase"] = (ranked[end] - ranked[start]).round(2)
    ranked = ranked.sort_values("increase", ascending=False).reset_index()
    ranked = ranked.rename(columns={start: f"usage_{start}", end: f"usage_{end}"})
    top = ranked.iloc[0]
    logger.info("Q1 result: %s (+%s points)", top["geo"], top["increase"])
    return {"winner": top["geo"], "increase": float(top["increase"]),
            "ranking": ranked, "excluded": excluded}


def age_group_growth(start: int = 2019, end: int = 2020, clean_dir=CLEAN_DIR) -> dict:
    """Q2: which age group had the biggest increase between two years?"""
    rows = []
    for label, sheet in AGE_SHEETS.items():
        df = load_clean(sheet, clean_dir)
        eu = df[df["geo"] == EU27].set_index("year")["value"]
        countries = (df[~df["is_aggregate"]]
                     .pivot(index="geo", columns="year", values="value")[[start, end]]
                     .dropna())
        rows.append({
            "age_group": label,
            "eu27_start": eu[start],
            "eu27_end": eu[end],
            "eu27_increase": round(eu[end] - eu[start], 2),
            "countries_compared": len(countries),
            "avg_country_increase": round((countries[end] - countries[start]).mean(), 2),
        })
    table = pd.DataFrame(rows).sort_values("eu27_increase", ascending=False).reset_index(drop=True)
    logger.info("Q2 result: %s", table.iloc[0]["age_group"])
    return {"winner": table.iloc[0]["age_group"], "table": table}