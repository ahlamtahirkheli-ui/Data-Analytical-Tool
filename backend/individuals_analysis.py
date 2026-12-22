"""Statistics about the different groups of individuals in the dataset."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis import EU27, AnalysisError, load_clean

logger = logging.getLogger(__name__)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, GREY = "#1f77b4", "#e07b00", "#888888"

# Sheet number of the "Used internet storage" table for each group (% of individuals)
GROUPS = {
    "All individuals": 1, "Age 16-24": 3, "Age 25-34": 5, "Age 35-44": 7,
    "Age 45-54": 9, "Age 55-64": 11, "Employed (25-64)": 13,
    "Household with broadband": 15, "Household, internet but no broadband": 17,
    "ICT professionals": 19, "Non-ICT professionals": 21, "Mobile internet users": 23,
}
AGE_GROUPS = ["Age 16-24", "Age 25-34", "Age 35-44", "Age 45-54", "Age 55-64"]


def _r(value, digits=2):
    return round(float(value), digits)


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["is_aggregate"]].pivot(index="geo", columns="year", values="value")


def _eu(df: pd.DataFrame) -> pd.Series:
    return df[df["geo"] == EU27].dropna(subset=["value"]).set_index("year")["value"]


def _load_all(clean_dir=None) -> dict:
    kwargs = {} if clean_dir is None else {"clean_dir": clean_dir}
    return {name: load_clean(sheet, **kwargs) for name, sheet in GROUPS.items()}


def group_coverage(data: dict = None) -> pd.DataFrame:
    """Data quality: which years and how many countries each group has."""
    data = data or _load_all()
    rows = []
    for name, df in data.items():
        w = _wide(df).dropna(how="all")
        years = [int(y) for y in w.columns if w[y].notna().any()]
        rows.append({"group": name, "years": f"{min(years)}-{max(years)}" if len(years) > 3 else ", ".join(map(str, years)),
                     "years_with_data": len(years),
                     "countries_in_latest_year": int(w[max(years)].notna().sum()),
                     "missing_cells": int(w.isna().sum().sum())})
    return pd.DataFrame(rows)


def group_profile(year: int = 2020, data: dict = None) -> pd.DataFrame:
    """Usage level for each group in one year (falls back to the group's latest year)."""
    data = data or _load_all()
    rows = []
    for name, df in data.items():
        w = _wide(df)
        yr = year if year in w.columns and w[year].notna().any() else int(w.columns[w.notna().any()].max())
        col = w[yr].dropna()
        eu = _eu(df)
        rows.append({"group": name, "year": yr, "eu27": _r(eu.get(yr, np.nan)),
                     "country_mean": _r(col.mean()), "country_median": _r(col.median()),
                     "min": _r(col.min()), "max": _r(col.max()), "countries": len(col),
                     "highest": col.idxmax(), "lowest": col.idxmin()})
    return pd.DataFrame(rows).sort_values("eu27", ascending=False).reset_index(drop=True)


def group_growth(start: int = 2014, end: int = 2020, data: dict = None) -> dict:
    """Rise in each group between two years (same countries), with significance."""
    data = data or _load_all()
    rows, skipped = [], []
    for name, df in data.items():
        w = _wide(df)
        if start not in w.columns or end not in w.columns:
            skipped.append(name)
            continue
        pair = w[[start, end]].dropna()
        if len(pair) < 5:
            skipped.append(name)
            continue
        diff = pair[end] - pair[start]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        margin = stats.t.ppf(0.975, len(diff) - 1) * se
        eu = _eu(df)
        eu_change = eu[end] - eu[start]
        rows.append({"group": name, "countries": len(pair),
                     "eu27_start": _r(eu[start]), "eu27_end": _r(eu[end]),
                     "eu27_change_points": _r(eu_change),
                     "eu27_relative_growth_pct": _r(100 * eu_change / eu[start], 1),
                     "mean_country_change": _r(diff.mean()),
                     "ci95_low": _r(diff.mean() - margin), "ci95_high": _r(diff.mean() + margin),
                     "p_value": float(stats.ttest_rel(pair[end], pair[start]).pvalue)})
    table = pd.DataFrame(rows).sort_values("eu27_change_points", ascending=False).reset_index(drop=True)
    return {"table": table, "skipped": skipped}


def age_gap(young: str = "Age 16-24", old: str = "Age 55-64", start: int = 2014, end: int = 2020,
            data: dict = None) -> dict:
    """Is the gap between the youngest and oldest group widening or narrowing?"""
    data = data or _load_all()
    wy, wo = _wide(data[young]), _wide(data[old])
    eu_y, eu_o = _eu(data[young]), _eu(data[old])
    years = sorted(set(eu_y.index) & set(eu_o.index))
    series = pd.DataFrame({"year": years, "young": [eu_y[y] for y in years], "old": [eu_o[y] for y in years]})
    series["gap_points"] = (series["young"] - series["old"]).round(2)
    series["ratio"] = (series["young"] / series["old"]).round(2)
    gap = (wy[[start, end]] - wo[[start, end]].values).dropna()          # per-country gap
    if len(gap) < 5:
        raise AnalysisError("Too few countries to test the gap.")
    change = gap[end] - gap[start]
    ratio = (wy[end] / wo[end] - wy[start] / wo[start]).dropna()
    return {"series": series, "countries": len(gap),
            "mean_gap_start": _r(gap[start].mean()), "mean_gap_end": _r(gap[end].mean()),
            "gap_change": _r(change.mean()), "gap_change_p": float(stats.wilcoxon(change).pvalue),
            "ratio_change": _r(ratio.mean()), "ratio_change_p": float(stats.wilcoxon(ratio).pvalue)}


def internet_base_check(year: int = 2020, data: dict = None) -> pd.DataFrame:
    """Used + did-not-use for each group (EU27). A total below 100% shows the base
    includes people outside both categories, so the two columns do not cover everyone."""
    data = data or _load_all()
    rows = []
    for name, sheet in GROUPS.items():
        used = _eu(data[name])
        other = _eu(load_clean(sheet + 1))
        yr = year if year in used.index and year in other.index else max(set(used.index) & set(other.index))
        rows.append({"group": name, "year": yr, "used": _r(used[yr]), "did_not_use": _r(other[yr]),
                     "total": _r(used[yr] + other[yr])})
    return pd.DataFrame(rows)


# ---------- figures ----------
def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def fig_group_levels(data=None):
    p = group_profile(2020, data).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(p["group"], p["eu27"], color=BLUE, label="EU27 value")
    ax.hlines(range(len(p)), p["min"], p["max"], color=GREY, linewidth=1.5, label="Range across countries")
    ax.plot(p["max"], range(len(p)), "|", color=GREY, markersize=10)
    ax.plot(p["min"], range(len(p)), "|", color=GREY, markersize=10)
    for i, (v, y, hi) in enumerate(zip(p["eu27"], p["year"], p["max"])):
        ax.text(hi + 1.5, i, f"EU27 {v:.1f}" + ("" if y == 2020 else f" ({y})"), va="center", fontsize=8)
    ax.set_xlim(0, 112)
    ax.set(title="Internet storage use by group of individuals (2020)", xlabel="% of individuals")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, 0.01, "Mobile users: latest year available is 2019. Source: Eurostat isoc_cicci_use", fontsize=7, color=GREY)
    _save(fig, "fig11_groups_2020.png")


def fig_age_trends(data=None):
    data = data or _load_all()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in AGE_GROUPS:
        s = _eu(data[name])
        ax.plot(s.index, s.values, marker="o", linewidth=2, label=name.replace("Age ", ""))
    ax.set(title="Storage use by age group, EU27 (2014-2020)", xlabel="Year", ylabel="% of individuals")
    ax.legend(title="Age group", fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, "Source: Eurostat isoc_cicci_use", fontsize=7, color=GREY)
    _save(fig, "fig12_age_group_trends.png")


def fig_group_growth(data=None):
    t = group_growth(2014, 2020, data)["table"].iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    a1.barh(t["group"], t["eu27_change_points"], color=BLUE)
    a1.set(title="Increase (percentage points)", xlabel="Points, EU27")
    a2.barh(t["group"], t["eu27_relative_growth_pct"], color=ORANGE)
    a2.set(title="Relative growth (% of 2014 level)", xlabel="Percent, EU27")
    for ax in (a1, a2):
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Growth in storage use by group, 2014 to 2020")
    fig.text(0.01, 0.01, "Mobile users excluded (no 2020 data). Source: Eurostat isoc_cicci_use", fontsize=7, color=GREY)
    _save(fig, "fig13_group_growth.png")


def run_individuals() -> dict:
    data = _load_all()
    fig_group_levels(data)
    fig_age_trends(data)
    fig_group_growth(data)
    return {"coverage": group_coverage(data), "profile": group_profile(2020, data),
            "growth": group_growth(2014, 2020, data), "gap": age_gap(data=data),
            "base": internet_base_check(2020, data)}