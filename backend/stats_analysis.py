"""Statistical analysis: distributions, outliers, significance tests, correlations."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis import AGE_SHEETS, EU27, AnalysisError, load_clean

logger = logging.getLogger(__name__)


def _r(value, digits=2):
    """Round to a plain Python float (keeps printed results tidy)."""
    return round(float(value), digits)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, GREY = "#1f77b4", "#e07b00", "#888888"


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    """Countries x years table (aggregates removed)."""
    return df[~df["is_aggregate"]].pivot(index="geo", columns="year", values="value")


def normality_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Shapiro-Wilk normality test, skewness and kurtosis for each year."""
    rows = []
    for year, col in _wide(df).items():
        x = col.dropna()
        w, p = stats.shapiro(x)
        rows.append({"year": year, "n": len(x), "skew": _r(stats.skew(x), 2),
                     "kurtosis": _r(stats.kurtosis(x), 2), "shapiro_W": _r(w, 3),
                     "p_value": _r(p, 3), "looks_normal": bool(p > 0.05)})
    return pd.DataFrame(rows)


def growth_outliers(df: pd.DataFrame, start: int = 2014, end: int = 2020) -> dict:
    """Flag unusual increases using the IQR rule and a robust (modified) z-score."""
    w = _wide(df)[[start, end]].dropna()
    inc = (w[end] - w[start]).rename("increase")
    q1, q3 = inc.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mad = np.median(np.abs(inc - inc.median()))
    out = pd.DataFrame({"increase": inc.round(2),
                        "modified_z": (0.6745 * (inc - inc.median()) / mad).round(2)})
    flagged = out[(inc < low) | (inc > high)].sort_values("increase", ascending=False)
    return {"n": len(inc), "median": _r(inc.median(), 2), "q1": _r(q1, 2), "q3": _r(q3, 2),
            "upper_fence": _r(high, 2), "lower_fence": _r(low, 2),
            "outliers": flagged.reset_index().rename(columns={"geo": "country"})}


def growth_significance(df: pd.DataFrame, start: int = 2014, end: int = 2020) -> dict:
    """Is the rise from `start` to `end` statistically significant? (paired tests, same countries)"""
    w = _wide(df)[[start, end]].dropna()
    if len(w) < 5:
        raise AnalysisError("Too few countries with both years for a significance test.")
    diff = w[end] - w[start]
    n = len(diff)
    t_stat, t_p = stats.ttest_rel(w[end], w[start])
    wil_stat, wil_p = stats.wilcoxon(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    margin = stats.t.ppf(0.975, n - 1) * se
    raw_all = _wide(df)
    return {"n_countries": n, "mean_increase": _r(diff.mean(), 2),
            "ci95": (_r(diff.mean() - margin), _r(diff.mean() + margin)),
            "t_stat": _r(t_stat, 2), "t_p": float(t_p),
            "wilcoxon_p": float(wil_p), "cohens_dz": _r(diff.mean() / diff.std(ddof=1), 2),
            "raw_mean_start": _r(raw_all[start].mean(), 2), "raw_mean_end": _r(raw_all[end].mean(), 2),
            "same_country_mean_start": _r(w[start].mean(), 2),
            "same_country_mean_end": _r(w[end].mean(), 2)}


def convergence(df: pd.DataFrame, start: int = 2014, end: int = 2020) -> dict:
    """Did countries that started low grow more? (start level vs increase)"""
    w = _wide(df)[[start, end]].dropna()
    inc = w[end] - w[start]
    lin = stats.linregress(w[start], inc)
    pr, pp = stats.pearsonr(w[start], inc)
    sr, sp = stats.spearmanr(w[start], inc)
    return {"n": len(w), "pearson_r": _r(pr, 2), "pearson_p": float(pp),
            "spearman_rho": _r(sr, 2), "spearman_p": float(sp),
            "slope": _r(lin.slope, 3), "intercept": _r(lin.intercept, 2),
            "r_squared": _r(lin.rvalue ** 2, 3), "data": pd.DataFrame({"start": w[start], "increase": inc})}


def age_group_tests(start: int = 2019, end: int = 2020, clean_dir=None) -> dict:
    """Per-age-group paired tests, plus a Friedman test: do the age groups differ?"""
    kwargs = {} if clean_dir is None else {"clean_dir": clean_dir}
    increases = {}
    for label, sheet in AGE_SHEETS.items():
        w = _wide(load_clean(sheet, **kwargs))[[start, end]]
        increases[label] = (w[end] - w[start])
    table = pd.DataFrame(increases).dropna()                     # same countries in every group
    per_group = []
    for label in table.columns:
        d = table[label]
        t, p = stats.ttest_1samp(d, 0.0)
        per_group.append({"age_group": label, "mean_increase": _r(d.mean(), 2),
                          "median_increase": _r(d.median(), 2), "t_p_value": float(p)})
    fr_stat, fr_p = stats.friedmanchisquare(*[table[c] for c in table.columns])
    ranks = table.rank(axis=1, ascending=False).mean().round(2)
    return {"n_countries": len(table), "per_group": pd.DataFrame(per_group),
            "friedman_chi2": _r(fr_stat, 2), "friedman_p": float(fr_p),
            "mean_rank": ranks.to_dict(), "increases": table}


def trend_test(df: pd.DataFrame, geo: str = EU27) -> dict:
    """Linear trend of one series over time (slope per year, R-squared, p-value)."""
    s = df[df["geo"] == geo].dropna(subset=["value"]).sort_values("year")
    if len(s) < 4:
        raise AnalysisError("Not enough years for a trend test.")
    lin = stats.linregress(s["year"], s["value"])
    return {"series": geo, "years": len(s), "slope_per_year": _r(lin.slope, 2),
            "r_squared": _r(lin.rvalue ** 2, 3), "p_value": float(lin.pvalue)}


def age_correlation(year: int = 2020) -> pd.DataFrame:
    """Spearman correlation between age groups (do countries rank similarly?)"""
    cols = {label: _wide(load_clean(sheet))[year] for label, sheet in AGE_SHEETS.items()}
    return pd.DataFrame(cols).dropna().corr(method="spearman").round(2)


# ---------- figures ----------
def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def fig_convergence(df):
    res = convergence(df)
    d = res["data"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(d["start"], d["increase"], color=BLUE, alpha=0.8)
    xs = np.linspace(d["start"].min(), d["start"].max(), 50)
    ax.plot(xs, res["intercept"] + res["slope"] * xs, color=ORANGE, linewidth=2,
            label=f"Trend line (R\u00b2 = {res['r_squared']}, Spearman \u03c1 = {res['spearman_rho']})")
    for geo in d["increase"].nlargest(3).index:
        ax.annotate(geo, (d.loc[geo, "start"], d.loc[geo, "increase"]), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
    ax.set(title="Did countries that started lower grow more? (2014 to 2020)",
           xlabel="Usage in 2014 (% of individuals)", ylabel="Increase 2014-2020 (percentage points)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, f"n = {res['n']} countries with data in both years. Source: Eurostat isoc_cicci_use",
             fontsize=7, color=GREY)
    _save(fig, "fig8_convergence.png")


def fig_age_boxplot():
    res = age_group_tests()
    t = res["increases"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([t[c] for c in t.columns], tick_labels=list(t.columns))
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set(title="Increase in storage use by age group across countries, 2019 to 2020",
           xlabel="Age group", ylabel="Increase (percentage points)")
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, f"n = {res['n_countries']} countries. Friedman test p = {res['friedman_p']:.3f}",
             fontsize=7, color=GREY)
    _save(fig, "fig9_age_group_spread.png")


def fig_age_correlation():
    c = age_correlation(2020)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(c.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(c)), c.columns)
    ax.set_yticks(range(len(c)), c.index)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if c.values[i, j] > 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title("Do countries rank similarly across age groups? (2020)")
    _save(fig, "fig10_age_correlation.png")


def run_stats() -> dict:
    df = load_clean(1)
    fig_convergence(df)
    fig_age_boxplot()
    fig_age_correlation()
    return {"normality": normality_by_year(df), "outliers": growth_outliers(df),
            "significance": growth_significance(df), "convergence": convergence(df),
            "age_tests": age_group_tests(), "trend": trend_test(df)}