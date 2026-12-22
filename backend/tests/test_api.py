import pytest
from fastapi.testclient import TestClient

from main import app
from r_bridge import find_rscript
from analysis import AnalysisError

client = TestClient(app)


def r_available():
    try:
        find_rscript()
        return True
    except AnalysisError:
        return False


def test_home_is_running():
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "success"


def test_data_status_reports_ready():
    assert client.get("/data/status").json()["ready"] is True


def test_country_growth_endpoint():
    body = client.get("/analysis/country-growth").json()
    assert body["winner"] == "Hungary"
    assert body["increase"] == pytest.approx(44.57)
    assert len(body["ranking"]) == 10


def test_age_growth_endpoint():
    assert client.get("/analysis/age-growth").json()["winner"] == "25-34"


def test_models_compare_endpoint():
    body = client.get("/models/compare").json()
    assert body["best"] == "linear" and len(body["table"]) == 2


def test_forecast_endpoint_ranks_and_warns():
    body = client.get("/forecast/mobile?model=linear&year=2023").json()
    assert body["winner"] == "Iceland"
    assert body["ranking"][0]["rank"] == 1
    assert "warning" in body


def test_invalid_model_is_rejected():
    assert client.get("/forecast/mobile?model=magic").status_code == 422


def test_year_out_of_range_is_rejected():
    assert client.get("/forecast/mobile?year=1990").status_code == 422


def test_start_after_end_is_rejected():
    assert client.get("/analysis/country-growth?start=2020&end=2015").status_code == 400


def test_load_with_bad_path_returns_400():
    r = client.post("/load", json={"path": "C:/nope/missing.xlsx", "sheets": ["Sheet 1"]})
    assert r.status_code == 400 and "not found" in r.json()["detail"].lower()


def test_eda_endpoints():
    assert client.get("/eda/summary").json()["biggest_jumps"][0]["geo"] == "Hungary"
    assert "European Union - 27 countries (from 2020)" in client.get("/eda/trend").json()["series"]


@pytest.mark.skipif(not r_available(), reason="R is not installed")
def test_crosscheck_endpoint():
    assert client.get("/forecast/mobile/crosscheck").json()["max_difference"] < 0.01