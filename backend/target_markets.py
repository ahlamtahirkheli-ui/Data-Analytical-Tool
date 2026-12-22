"""Target-market analysis: which countries and groups of individuals lag in storage use?"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import EU27, AnalysisError, load_clean
from individuals_analysis import GROUPS, _eu, _load_all, _wide

logger = logging.getLogger(__name__)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
GREY = "#888888"
SEGMENT_COLOURS = {
    "Emerging (low use, fast growth)": "#e07b00",
    "Slower-growing (low use, slower growth)": "#c0392b",
    "Lagging (no 2014 baseline)": "#7f7f7f",
    "Middle": "#1f77b4",
    "Established leader": "#2ca02c",
}
# Countries in the dataset that are not EU members (everything else is an EU member)
NON_EU = {"Iceland", "Norway", "Switzerland", "United Kingdom", "Albania", "Bosnia and Herzegovina",
          "Kosovo", "Montenegro", "North Macedonia", "Serbia", "T\u00fcrkiye"}


def _tier(series: pd.Series) -> pd.Series:
    """Split countries into thirds by value: Lagging (lowest), Middle, Leading (highest)."""
    low, high = series.quantile([1 / 3, 2 / 3])
    return series.apply(lambda v: "Lagging" if v <= low else ("Leading" if v >= high else "Middle"))


def _segment(tier: str, growth: float, growth_cut: float) -> str:
    if tier == "Lagging":
        if pd.isna(growth):
            return "Lagging (no 2014 baseline)"
        return "Emerging (low use, fast growth)" if growth >= growth_cut else "Slower-growing (low use, slower growth)"
    return "Established leader" if tier == "Leading" else "Middle"


def classify_countries(all_df: pd.DataFrame, mobile_df: pd.DataFrame, level_year: int = 2020,
                       start: int = 2014, mobile_year: int = 2019, margin: float = 1.0) -> pd.DataFrame:
    """Rank countries by usage level and group them into marketing segments."""
    wa, wm = _wide(all_df), _wide(mobile_df)
    if level_year not in wa.columns:
        raise AnalysisError(f"Year {level_year} is not in the all-individuals data.")
    level = wa[level_year].dropna()
    if len(level) < 6:
        raise AnalysisError("Too few countries to group into tiers.")
    growth = (wa[level_year] - wa[start]).reindex(level.index) if start in wa.columns else pd.Series(np.nan, index=level.index)
    growth_cut = growth.dropna().median() if growth.notna().any() else np.nan
    eu_value = _eu(all_df).get(level_year, np.nan)
    mobile = wm[mobile_year].reindex(level.index) if mobile_year in wm.columns else pd.Series(np.nan, index=level.index)
    mobile_tier = _tier(mobile.dropna()).reindex(level.index)

    table = pd.DataFrame({"usage": level.round(2), "gap_to_eu27": (level - eu_value).round(2),
                          "growth_2014_2020": growth.round(2), "mobile_usage": mobile.round(2)})
    table["tier"] = _tier(level)
    table["segment"] = [_segment(t, g, growth_cut) for t, g in zip(table["tier"], growth)]
    table["mobile_tier"] = mobile_tier
    table["lagging_on_both"] = (table["tier"] == "Lagging") & (table["mobile_tier"] == "Lagging")
    table["eu_member"] = ~table.index.isin(NON_EU)
    level_cut = level.quantile(1 / 3)
    near_level = (level - level_cut).abs() <= margin                       # close to the Lagging cut-off
    near_growth = (growth - growth_cut).abs() <= margin                    # close to the fast/slow cut-off
    table["borderline"] = near_level | (near_growth & (table["tier"] == "Lagging"))
    table.index.name = "country"
    table.attrs = {"lagging_cutoff": round(float(level_cut), 2), "growth_cutoff": round(float(growth_cut), 2),
                   "margin": margin}
    return table.sort_values("usage").reset_index()


def classify_demographics(data: dict = None, start: int = 2014, end: int = 2020,
                          level_margin: float = 2.0, growth_margin: float = 5.0) -> pd.DataFrame:
    """Group the demographic groups by usage level and relative growth (EU27)."""
    data = data or _load_all()
    rows = []
    for name, df in data.items():
        eu = _eu(df)
        if start not in eu.index or end not in eu.index or name == "All individuals":
            continue                                   # needs both years; 'All' is the benchmark
        rows.append({"group": name, "usage": round(float(eu[end]), 2),
                     "relative_growth_pct": round(100 * float(eu[end] - eu[start]) / float(eu[start]), 1)})
    table = pd.DataFrame(rows)
    if len(table) < 4:
        raise AnalysisError("Too few groups to compare.")
    level_cut, growth_cut = table["usage"].median(), table["relative_growth_pct"].median()

    def label(r):
        low, fast = r["usage"] < level_cut, r["relative_growth_pct"] >= growth_cut
        if low and fast:
            return "Emerging segment (low use, fast growth)"
        if low:
            return "Slower-growing segment (low use, slower growth)"
        return "Strong segment (high use, fast growth)" if fast else "Established segment (high use, slower growth)"

    table["segment"] = table.apply(label, axis=1)
    table["borderline"] = ((table["usage"] - level_cut).abs() <= level_margin) | \
                          ((table["relative_growth_pct"] - growth_cut).abs() <= growth_margin)
    table.attrs = {"level_cutoff": round(float(level_cut), 2), "growth_cutoff": round(float(growth_cut), 1)}
    return table.sort_values("usage").reset_index(drop=True)


def recommendation(markets: pd.DataFrame, demos: pd.DataFrame) -> dict:
    """Plain-language summary built from the tables (no hand-written conclusions)."""
    lag = markets[markets["tier"] == "Lagging"]
    eu_lag = lag[lag["eu_member"]]
    return {
        "lagging_countries": lag["country"].tolist(),
        "lagging_eu_members": eu_lag["country"].tolist(),
        "lagging_non_eu": lag[~lag["eu_member"]]["country"].tolist(),
        "lagging_on_both_measures": markets[markets["lagging_on_both"]]["country"].tolist(),
        "emerging_countries": markets[markets["segment"] == "Emerging (low use, fast growth)"]["country"].tolist(),
        "slower_growing_countries": markets[markets["segment"] == "Slower-growing (low use, slower growth)"]["country"].tolist(),
        "borderline_countries": markets[markets["borderline"]]["country"].tolist(),
        "emerging_groups": demos[demos["segment"].str.startswith("Emerging")]["group"].tolist(),
        "slower_growing_groups": demos[demos["segment"].str.startswith("Slower")]["group"].tolist(),
        "borderline_groups": demos[demos["borderline"]]["group"].tolist(),
    }


# ---------- figures ----------
def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def fig_lagging_countries(markets: pd.DataFrame, eu_value: float):
    lag = markets[markets["tier"] == "Lagging"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(lag["country"], lag["usage"], color=[SEGMENT_COLOURS[s] for s in lag["segment"]])
    ax.axvline(eu_value, color="black", linestyle="--", linewidth=1.2)
    for i, (u, eu) in enumerate(zip(lag["usage"], lag["eu_member"])):
        ax.text(u + 0.4, i, f"{u:.1f}%" + ("" if eu else "  (non-EU)"), va="center", fontsize=8)
    used = [s for s in SEGMENT_COLOURS if s in set(lag["segment"])]
    handles = [plt.Rectangle((0, 0), 1, 1, color=SEGMENT_COLOURS[s]) for s in used]
    handles.append(plt.Line2D([0], [0], color="black", linestyle="--"))
    ax.legend(handles, used + [f"EU27 average ({eu_value:.1f}%)"], fontsize=8, loc="upper right")
    ax.set(title="Lagging countries: internet storage use, all individuals (2020)", xlabel="% of individuals")
    ax.set_xlim(0, max(eu_value, lag["usage"].max()) + 22)
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, 0.01, "Lagging = lowest third of countries. Source: Eurostat isoc_cicci_use", fontsize=7, color=GREY)
    _save(fig, "fig14_lagging_countries.png")


def fig_target_groups(demos: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(demos["usage"], demos["relative_growth_pct"], s=70, color="#1f77b4")
    offsets = {"Non-ICT professionals": (-8, -14, "right"), "Employed (25-64)": (8, 6, "left")}
    for _, r in demos.iterrows():
        dx, dy, align = offsets.get(r["group"], (5, 4, "left"))
        ax.annotate(r["group"], (r["usage"], r["relative_growth_pct"]), fontsize=8,
                    xytext=(dx, dy), textcoords="offset points", ha=align)
    ax.axvline(demos["usage"].median(), color=GREY, linestyle="--")
    ax.axhline(demos["relative_growth_pct"].median(), color=GREY, linestyle="--")
    ax.set(title="Which groups of individuals are low-use but growing fast? (EU27)",
           xlabel="Storage use in 2020 (% of individuals)", ylabel="Growth 2014-2020 (% of 2014 level)")
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, "Dashed lines = median of the groups shown. Source: Eurostat isoc_cicci_use", fontsize=7, color=GREY)
    _save(fig, "fig15_target_groups.png")


def run_target_markets() -> dict:
    all_df, mobile_df = load_clean(1), load_clean(23)
    markets = classify_countries(all_df, mobile_df)
    demos = classify_demographics()
    fig_lagging_countries(markets, float(_eu(all_df)[2020]))
    fig_target_groups(demos)
    return {"markets": markets, "demographics": demos, "recommendation": recommendation(markets, demos)}