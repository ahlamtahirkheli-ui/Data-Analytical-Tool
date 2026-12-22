"""API routes that expose the analysis, models and EDA results to the website."""
import logging
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from analysis import (AGE_SHEETS, CLEAN_DIR, EU27, AnalysisError, age_group_growth,
                      country_growth, load_clean)
from chatbot import answer_question
from dataset_store import UPLOAD_DIR
from eda import biggest_jumps, describe_by_year
from individuals_analysis import GROUPS
from model_comparison import evaluate_models, forecast
from r_bridge import compare_python_and_r
from target_markets import NON_EU, classify_countries, classify_demographics, recommendation

logger = logging.getLogger(__name__)
router = APIRouter()


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of plain dicts (missing values become null)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def guarded(func):
    """Run an analysis; turn our own errors into a clear HTTP 400."""
    try:
        return func()
    except AnalysisError as exc:
        logger.error("Analysis error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))


def dataset_summary():
    """A short description of the loaded dataset (None if nothing is loaded)."""
    path = CLEAN_DIR / "sheet_1_clean.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    countries = sorted(df.loc[~df["is_aggregate"], "geo"].unique())
    other = [c for c in countries if c in NON_EU]
    groups = [name for name, sheet in GROUPS.items() if (CLEAN_DIR / f"sheet_{sheet}_clean.csv").exists()]
    mobile_years = []
    mobile_path = CLEAN_DIR / "sheet_23_clean.csv"
    if mobile_path.exists():
        m = pd.read_csv(mobile_path)
        mobile_years = sorted(int(y) for y in m.loc[m["value"].notna() & ~m["is_aggregate"], "year"].unique())
    return {"countries": len(countries), "eu_members": len(countries) - len(other), "other_countries": len(other),
            "years": f"{int(df['year'].min())}-{int(df['year'].max())}",
            "groups": groups, "mobile_years": mobile_years,
            "missing_values": int(df["value"].isna().sum()),
            "flagged_values": int(df["flag"].notna().sum())}


@router.get("/data/status")
def data_status():
    """Which cleaned sheets exist, plus a short summary of the dataset."""
    core = [1, 23] + list(AGE_SHEETS.values())
    present = {n: (CLEAN_DIR / f"sheet_{n}_clean.csv").exists() for n in range(1, 25)}
    files = sorted(p.name for p in UPLOAD_DIR.glob("*") if p.is_file()) if UPLOAD_DIR.exists() else []
    return {"ready": all(present[n] for n in core), "full": all(present.values()),
            "loaded_sheets": sum(present.values()), "sheets": present,
            "dataset": dataset_summary(), "files": files}


@router.get("/analysis/country-growth")
def api_country_growth(start: int = Query(2014, ge=2014, le=2020),
                       end: int = Query(2020, ge=2014, le=2020), top: int = Query(10, ge=1, le=40)):
    if start >= end:
        raise HTTPException(status_code=400, detail="start year must be before end year")
    res = guarded(lambda: country_growth(load_clean(1), start, end))
    return {"question": f"Largest increase in storage use, {start}-{end}",
            "winner": res["winner"], "increase": res["increase"],
            "ranking": records(res["ranking"].head(top)), "excluded": res["excluded"]}


@router.get("/analysis/age-growth")
def api_age_growth(start: int = Query(2019, ge=2014, le=2020), end: int = Query(2020, ge=2014, le=2020)):
    if start >= end:
        raise HTTPException(status_code=400, detail="start year must be before end year")
    res = guarded(lambda: age_group_growth(start, end))
    return {"question": f"Biggest increase by age group, {start}-{end}",
            "winner": res["winner"], "table": records(res["table"])}


@router.get("/models/compare")
def api_model_comparison():
    res = guarded(lambda: evaluate_models(load_clean(1)))
    return {"best": res["best"], "table": records(res["table"]),
            "note": "Trained on 2014-2018, tested on 2019-2020 (all individuals)."}


@router.get("/forecast/mobile")
def api_forecast(year: int = Query(2023, ge=2021, le=2035),
                 model: Literal["linear", "forest"] = "linear", top: int = Query(10, ge=1, le=40)):
    table = guarded(lambda: forecast(load_clean(23), model, year))
    return {"year": year, "model": model, "winner": table.iloc[0]["geo"],
            "ranking": records(table.head(top)),
            "warning": "Forecast estimates based on only 2-3 observed years per country."}


@router.get("/forecast/mobile/crosscheck")
def api_crosscheck(year: int = Query(2023, ge=2021, le=2035)):
    res = guarded(lambda: compare_python_and_r(load_clean(23), year))
    return {"countries_compared": res["countries_compared"], "max_difference": res["max_difference"],
            "table": records(res["table"].head(10))}


@router.get("/eda/summary")
def api_eda_summary():
    df = guarded(lambda: load_clean(1))
    return {"by_year": records(describe_by_year(df).reset_index()),
            "biggest_jumps": records(biggest_jumps(df))}


@router.get("/eda/trend")
def api_trend(top: int = Query(5, ge=1, le=10)):
    """Time series for the EU27 average and the fastest-growing countries."""
    df = guarded(lambda: load_clean(1))
    names = guarded(lambda: country_growth(df))["ranking"].head(top)["geo"].tolist()
    series = {}
    for geo in [EU27] + names:
        s = df[df["geo"] == geo].sort_values("year")
        series[geo] = records(s[["year", "value"]])
    return {"series": series}


@router.get("/target/markets")
def api_target_markets():
    """Lagging countries, their segments, and the user groups most worth targeting."""
    def build():
        all_df, mobile_df = load_clean(1), load_clean(23)
        return classify_countries(all_df, mobile_df), classify_demographics()

    markets, demos = guarded(build)
    return {
        "countries": records(markets),
        "groups": records(demos),
        "summary": recommendation(markets, demos),
        "cutoffs": {"lagging_usage": markets.attrs["lagging_cutoff"], "country_growth": markets.attrs["growth_cutoff"],
                    "group_usage": demos.attrs["level_cutoff"], "group_growth": demos.attrs["growth_cutoff"]},
    }


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@router.post("/chat")
def api_chat(req: ChatRequest):
    """Answer a question about the loaded dataset and its results."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please type a question.")
    result = answer_question(question)
    logger.info("Chat: topic=%s question=%r", result["topic"], question[:100])
    return result