"""Compare two regression models and forecast mobile internet-storage use."""
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from analysis import AnalysisError

logger = logging.getLogger(__name__)
MODEL_NAMES = {"linear": "Linear Regression (one trend line per country)",
               "forest": "Random Forest (year + country)"}


def _countries_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop aggregates (EU, Euro area) and rows with no value."""
    out = df[~df["is_aggregate"]].dropna(subset=["value"])
    return out[["geo", "year", "value"]].reset_index(drop=True)


def _fit_predict(model: str, train: pd.DataFrame, target: pd.DataFrame, min_points: int = 2):
    """Fit the chosen model on `train` and predict the rows in `target`.

    Returns a dataframe with columns geo, year, predicted.
    """
    if model == "linear":
        rows = []
        for geo, grp in train.groupby("geo"):
            if len(grp) < min_points:
                continue
            lr = LinearRegression().fit(grp[["year"]], grp["value"])
            want = target[target["geo"] == geo]
            if want.empty:
                continue
            preds = lr.predict(want[["year"]])
            rows.append(pd.DataFrame({"geo": geo, "year": want["year"].values, "predicted": preds}))
        if not rows:
            raise AnalysisError("No country has enough data points to fit a trend line.")
        return pd.concat(rows, ignore_index=True)

    if model == "forest":
        usable = train.groupby("geo")["year"].transform("count") >= min_points
        train = train[usable]
        known = sorted(train["geo"].unique())
        want = target[target["geo"].isin(known)]
        x_train = pd.get_dummies(train["geo"]).reindex(columns=known, fill_value=0).assign(year=train["year"].values)
        x_want = pd.get_dummies(want["geo"]).reindex(columns=known, fill_value=0).assign(year=want["year"].values)
        rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(x_train, train["value"])
        return pd.DataFrame({"geo": want["geo"].values, "year": want["year"].values,
                             "predicted": rf.predict(x_want)})
    raise AnalysisError(f"Unknown model '{model}'.")


def evaluate_models(df: pd.DataFrame, train_years=range(2014, 2019), test_years=(2019, 2020)) -> dict:
    """Train on earlier years, test on later ones, and compare both models."""
    data = _countries_only(df)
    train = data[data["year"].isin(train_years)]
    test = data[data["year"].isin(test_years)]
    if train.empty or test.empty:
        raise AnalysisError("Not enough data in the train or test years.")

    results = []
    for model in ("linear", "forest"):
        pred = _fit_predict(model, train, test[["geo", "year"]], min_points=3)
        merged = test.merge(pred, on=["geo", "year"])
        mse = mean_squared_error(merged["value"], merged["predicted"])
        results.append({
            "model": MODEL_NAMES[model], "key": model,
            "MAE": round(mean_absolute_error(merged["value"], merged["predicted"]), 2),
            "RMSE": round(float(np.sqrt(mse)), 2),
            "R2": round(r2_score(merged["value"], merged["predicted"]), 3),
            "test_rows": len(merged),
        })
    table = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    logger.info("Model comparison: best = %s", table.iloc[0]["key"])
    return {"best": table.iloc[0]["key"], "table": table}


def forecast(df: pd.DataFrame, model: str, year: int = 2023) -> pd.DataFrame:
    """Predict a future year per country and rank countries (highest first)."""
    data = _countries_only(df)
    countries = pd.DataFrame({"geo": sorted(data["geo"].unique()), "year": year})
    pred = _fit_predict(model, data, countries, min_points=2)
    pred["raw_prediction"] = pred["predicted"].round(2)
    pred["predicted"] = pred["predicted"].clip(0, 100).round(2)   # a percentage cannot exceed 100
    pred["points_used"] = pred["geo"].map(data.groupby("geo")["year"].count())
    pred = pred.sort_values("predicted", ascending=False).reset_index(drop=True)
    pred["rank"] = pred.index + 1
    return pred[["rank", "geo", "predicted", "raw_prediction", "points_used"]]