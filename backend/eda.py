"""Exploratory data analysis: summary tables and report-ready figures."""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import AGE_SHEETS, EU27, age_group_growth, country_growth, load_clean
from model_comparison import evaluate_models, forecast

logger = logging.getLogger(__name__)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
SOURCE = "Source: Eurostat isoc_cicci_use"
BLUE, ORANGE, GREY = "#1f77b4", "#e07b00", "#888888"


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure %s", path)
    return path


def describe_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics across countries for each year."""
    c = df[~df["is_aggregate"]].dropna(subset=["value"])
    return (c.groupby("year")["value"]
             .agg(countries="count", mean="mean", median="median", std="std", min="min", max="max")
             .round(2))


def biggest_jumps(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Largest year-on-year changes: candidates for outliers to investigate."""
    wide = df[~df["is_aggregate"]].pivot(index="geo", columns="year", values="value")
    changes = wide.diff(axis=1).stack().rename("change").reset_index()
    changes["period"] = (changes["year"] - 1).astype(str) + "-" + changes["year"].astype(str)
    top = changes.reindex(changes["change"].abs().sort_values(ascending=False).index).head(n)
    return top[["geo", "period", "change"]].round(2).reset_index(drop=True)


def fig_trend(df, top_n=5):
    top = country_growth(df)["ranking"].head(top_n)["geo"].tolist()
    fig, ax = plt.subplots(figsize=(8, 5))
    eu = df[df["geo"] == EU27].set_index("year")["value"]
    ax.plot(eu.index, eu.values, color="black", linewidth=3, marker="o", label="EU27 average")
    for geo in top:
        s = df[df["geo"] == geo].set_index("year")["value"]
        ax.plot(s.index, s.values, marker="o", linewidth=1.8, label=geo)
    ax.set(title="Internet storage use, all individuals (2014-2020)",
           xlabel="Year", ylabel="% of individuals")
    ax.legend(title="Fastest-growing countries", fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color=GREY)
    return _save(fig, "fig1_usage_trend.png")


def fig_distribution(df):
    c = df[~df["is_aggregate"]].dropna(subset=["value"])
    years = sorted(c["year"].unique())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([c.loc[c["year"] == y, "value"] for y in years], tick_labels=years)
    ax.set(title="Spread of usage across countries, by year",
           xlabel="Year", ylabel="% of individuals")
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color=GREY)
    return _save(fig, "fig2_distribution_by_year.png")


def fig_top_growth(df, n=10):
    res = country_growth(df)
    top = res["ranking"].head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["geo"], top["increase"], color=BLUE)
    for i, v in enumerate(top["increase"]):
        ax.text(v + 0.3, i, f"+{v:.1f}", va="center", fontsize=8)
    ax.set(title="Largest increase in internet storage use, 2014 to 2020",
           xlabel="Increase (percentage points)")
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, 0.01, f"{SOURCE}. {len(res['excluded'])} countries excluded (missing 2014 or 2020).",
             fontsize=7, color=GREY)
    return _save(fig, "fig3_top_growth_2014_2020.png")


def fig_age_groups():
    t = age_group_growth(2019, 2020).get("table").sort_values("age_group")
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, t["eu27_increase"], 0.4, label="EU27 overall", color=BLUE)
    ax.bar(x + 0.2, t["avg_country_increase"], 0.4, label="Average of countries", color=ORANGE)
    ax.set_xticks(x, t["age_group"])
    ax.set(title="Increase in storage use by age group, 2019 to 2020",
           xlabel="Age group", ylabel="Increase (percentage points)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color=GREY)
    return _save(fig, "fig4_age_group_growth.png")


def fig_missing(df, name="fig5_missing_mobile.png"):
    c = df[~df["is_aggregate"]]
    avail = c.pivot(index="geo", columns="year", values="value").notna().astype(int)
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(avail.values, aspect="auto", cmap="Blues", vmin=0, vmax=1.4)
    ax.set_xticks(range(len(avail.columns)), avail.columns)
    ax.set_yticks(range(len(avail.index)), avail.index, fontsize=7)
    ax.set(title="Data availability: mobile internet users\n(dark = value present, light = missing)")
    fig.text(0.01, 0.01, SOURCE, fontsize=7, color=GREY)
    return _save(fig, name)


def fig_model_metrics(df):
    t = evaluate_models(df)["table"]
    labels = ["Linear Regression" if k == "linear" else "Random Forest" for k in t["key"]]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(x - 0.2, t["MAE"], 0.4, label="MAE", color=BLUE)
    ax.bar(x + 0.2, t["RMSE"], 0.4, label="RMSE", color=ORANGE)
    ax.set_xticks(x, labels)
    for i, (m, r) in enumerate(zip(t["MAE"], t["RMSE"])):
        ax.text(i - 0.2, m + 0.1, f"{m:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, r + 0.1, f"{r:.2f}", ha="center", fontsize=8)
    ax.set(title="Model error on unseen years (lower is better)", ylabel="Percentage points")
    ax.legend()
    fig.text(0.01, 0.01, "Train 2014-2018, test 2019-2020, all individuals", fontsize=7, color=GREY)
    return _save(fig, "fig6_model_comparison.png")


def fig_forecast(mobile, n=10):
    lin = forecast(mobile, "linear", 2023).head(n)
    rf = forecast(mobile, "forest", 2023).set_index("geo")
    order = lin["geo"].tolist()[::-1]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(y + 0.2, [lin.set_index("geo").loc[g, "predicted"] for g in order], 0.4,
            label="Linear Regression", color=BLUE)
    ax.barh(y - 0.2, [rf.loc[g, "predicted"] if g in rf.index else 0 for g in order], 0.4,
            label="Random Forest", color=ORANGE)
    ax.set_yticks(y, order)
    ax.set(title="Forecast 2023: mobile internet storage use (top 10 by linear model)",
           xlabel="Predicted % of individuals (estimate, not observed)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.01, 0.01, "Based on only 2-3 data points per country (2014, 2018, 2019)", fontsize=7, color=GREY)
    return _save(fig, "fig7_forecast_2023.png")


def run_eda() -> dict:
    """Create all tables and figures. Returns the tables for printing."""
    all_ind, mobile = load_clean(1), load_clean(23)
    FIG_DIR.mkdir(exist_ok=True)
    summary = describe_by_year(all_ind)
    summary.to_csv(FIG_DIR / "summary_all_individuals.csv")
    jumps = biggest_jumps(all_ind)
    for fig in (fig_trend, fig_distribution, fig_top_growth, fig_model_metrics):
        fig(all_ind)
    fig_age_groups()
    fig_missing(mobile)
    fig_forecast(mobile)
    return {"summary": summary, "jumps": jumps}


if __name__ == "__main__":
    out = run_eda()
    print("Summary by year (countries only, all individuals):")
    print(out["summary"].to_string())
    print("\nLargest year-on-year changes (check for outliers):")
    print(out["jumps"].to_string(index=False))
    print(f"\nFigures saved to: {FIG_DIR}")