from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

import dataset_store
from dataset_store import DatasetError, remove_dataset, safe_name
from main import app

client = TestClient(app)
RAW = Path(__file__).resolve().parent.parent.parent / "data" / "raw"


@pytest.fixture()
def folders(tmp_path, monkeypatch):
    """Send uploads, raw files and cleaned files to a temporary place, never the real data."""
    for name in ("UPLOAD_DIR", "RAW_DIR", "CLEANED_DIR"):
        monkeypatch.setattr(dataset_store, name, tmp_path / name.lower())
    return tmp_path


def csv_file(n=1):
    return (RAW / f"sheet_{n}_raw.csv").read_bytes()


def test_uploading_a_csv_cleans_it_and_keeps_the_original(folders):
    r = client.post("/upload", files=[("files", ("sheet_1_raw.csv", csv_file(1), "text/csv"))])
    assert r.status_code == 200 and r.json()["status"] == "success"
    assert r.json()["loaded"][0]["sheet_number"] == 1
    assert (folders / "cleaned_dir" / "sheet_1_clean.csv").exists()
    assert (folders / "upload_dir" / "sheet_1_raw.csv").exists()


def test_several_files_can_be_uploaded_at_once(folders):
    files = [("files", (f"sheet_{n}_raw.csv", csv_file(n), "text/csv")) for n in (1, 5, 23)]
    r = client.post("/upload", files=files)
    assert [x["sheet_number"] for x in r.json()["loaded"]] == [1, 5, 23]


def test_unsupported_file_type_is_refused(folders):
    r = client.post("/upload", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert r.status_code == 400 and "only .xlsx and .csv" in r.json()["detail"]


def test_a_bad_file_does_not_stop_a_good_one(folders):
    files = [("files", ("sheet_1_raw.csv", csv_file(1), "text/csv")), ("files", ("notes.txt", b"hi", "text/plain"))]
    r = client.post("/upload", files=files)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "partial"
    assert len(body["loaded"]) == 1 and len(body["failed"]) == 1


def test_empty_file_is_refused(folders):
    r = client.post("/upload", files=[("files", ("empty.csv", b"", "text/csv"))])
    assert r.status_code == 400 and "empty" in r.json()["detail"]


def test_file_over_the_size_limit_is_refused(folders, monkeypatch):
    monkeypatch.setattr(dataset_store, "MAX_BYTES", 100)
    monkeypatch.setattr("main.MAX_BYTES", 100)
    r = client.post("/upload", files=[("files", ("big.csv", b"x" * 500, "text/csv"))])
    assert r.status_code == 400 and "too large" in r.json()["detail"]


def test_workbook_without_the_expected_sheets_gives_a_clear_message(folders, tmp_path):
    book = tmp_path / "other.xlsx"
    wb = Workbook()
    wb.active.title = "Data"
    wb.save(book)
    r = client.post("/upload", files=[("files", ("other.xlsx", book.read_bytes(), "application/octet-stream"))])
    assert r.status_code == 400 and "expected worksheets" in r.json()["detail"]


def test_folder_tricks_in_a_file_name_cannot_escape_the_upload_folder(folders):
    client.post("/upload", files=[("files", ("..\\..\\evil.csv", csv_file(1), "text/csv"))])
    inside = list((folders / "upload_dir").iterdir())
    assert len(inside) == 1 and inside[0].parent == folders / "upload_dir"
    assert not (folders / "evil.csv").exists()


def test_safe_name_rules():
    assert safe_name("../../a b.csv") == "a b.csv"
    with pytest.raises(DatasetError):
        safe_name("")


def test_remove_deletes_the_dataset_but_leaves_other_files(folders):
    client.post("/upload", files=[("files", ("sheet_1_raw.csv", csv_file(1), "text/csv"))])
    keep = folders / "cleaned_dir" / "notes.txt"
    keep.write_text("keep me")
    r = client.delete("/dataset")
    assert r.status_code == 200 and r.json()["removed_files"] >= 2
    assert not list((folders / "upload_dir").glob("*"))
    assert not list((folders / "cleaned_dir").glob("*.csv"))
    assert keep.exists()


def test_remove_on_an_empty_dataset_is_harmless(folders):
    assert remove_dataset(folders / "a", folders / "b", folders / "c") == {"removed_files": 0}


def test_status_describes_the_loaded_dataset():
    body = client.get("/data/status").json()
    assert body["dataset"]["countries"] == 38 and body["dataset"]["years"] == "2014-2020"
    assert body["dataset"]["missing_values"] == 31 and body["dataset"]["flagged_values"] == 8


def test_status_describes_the_countries_groups_and_mobile_years():
    d = client.get("/data/status").json()["dataset"]
    assert d["eu_members"] == 27 and d["other_countries"] == 11
    assert d["eu_members"] + d["other_countries"] == d["countries"]
    assert len(d["groups"]) == 12 and "Age 55-64" in d["groups"]
    assert d["mobile_years"] == [2014, 2018, 2019]


def test_status_with_no_dataset_is_empty(folders, monkeypatch):
    import routes_analysis
    monkeypatch.setattr(routes_analysis, "CLEAN_DIR", folders / "none")
    monkeypatch.setattr(routes_analysis, "UPLOAD_DIR", folders / "none2")
    body = client.get("/data/status").json()
    assert body["dataset"] is None and body["files"] == [] and body["ready"] is False