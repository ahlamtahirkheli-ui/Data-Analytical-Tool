import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from csv_loader import identify_sheet, load_csv_files
from data_loader import DataLoadError
from data_processor import clean_raw_csv
from main import app

RAW = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
CLEAN = Path(__file__).resolve().parent.parent.parent / "data" / "cleaned"
client = TestClient(app)


def raw_text(n=1) -> str:
    return (RAW / f"sheet_{n}_raw.csv").read_text(encoding="utf-8")


def test_every_exported_sheet_is_identified():
    for n in range(1, 25):
        _, report = clean_raw_csv(str(RAW / f"sheet_{n}_raw.csv"))
        assert identify_sheet(report) == n


def test_unknown_report_is_not_identified():
    assert identify_sheet({"Individual type": "Martians", "Unit of measure": "x",
                           "Information society indicator": "Used something"}) is None


def test_excel_style_encodings_give_identical_results(tmp_path):
    original, _ = clean_raw_csv(str(RAW / "sheet_1_raw.csv"))
    text = raw_text(1)
    variants = {"bom.csv": ("utf-8-sig", text), "windows.csv": ("cp1252", text)}
    for name, (encoding, body) in variants.items():
        (tmp_path / name).write_bytes(body.encode(encoding))
        cleaned, _ = clean_raw_csv(str(tmp_path / name))
        pd.testing.assert_frame_equal(cleaned, original)


def test_semicolon_files_with_decimal_commas_are_read(tmp_path):
    original, _ = clean_raw_csv(str(RAW / "sheet_1_raw.csv"))
    frame = pd.read_csv(RAW / "sheet_1_raw.csv", header=None, dtype=str, keep_default_na=False)
    frame = frame.map(lambda v: v.replace(".", ",") if re.fullmatch(r"\d+\.\d+", v) else v)
    frame.to_csv(tmp_path / "euro.csv", sep=";", header=False, index=False, encoding="cp1252")
    cleaned, _ = clean_raw_csv(str(tmp_path / "euro.csv"))
    pd.testing.assert_frame_equal(cleaned, original)


def test_several_csv_files_load_and_get_canonical_names(tmp_path):
    paths = [str(RAW / "sheet_1_raw.csv"), str(RAW / "sheet_23_raw.csv"), str(RAW / "sheet_5_raw.csv")]
    result = load_csv_files(paths, clean_dir=str(tmp_path))
    assert [r["sheet_number"] for r in result["loaded"]] == [1, 23, 5]
    assert result["failed"] == []
    assert {p.name for p in tmp_path.iterdir()} == {"sheet_1_clean.csv", "sheet_23_clean.csv", "sheet_5_clean.csv"}


def test_one_bad_file_does_not_stop_the_others(tmp_path):
    result = load_csv_files([str(RAW / "sheet_1_raw.csv"), "C:/nope/missing.csv"], clean_dir=str(tmp_path))
    assert len(result["loaded"]) == 1 and len(result["failed"]) == 1
    assert "not found" in result["failed"][0]["error"].lower()


def test_non_csv_file_is_refused(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("hello")
    result = load_csv_files([str(notes)], clean_dir=str(tmp_path))
    assert result["loaded"] == [] and "supported" in result["failed"][0]["error"].lower()


def test_wrong_layout_is_reported_clearly(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b,c\n1,2,3\n")
    result = load_csv_files([str(bad)], clean_dir=str(tmp_path))
    assert result["loaded"] == [] and "unexpected layout" in result["failed"][0]["error"].lower()


def test_empty_list_is_rejected():
    with pytest.raises(DataLoadError):
        load_csv_files([])


def test_duplicate_sheet_gets_a_warning(tmp_path):
    copy = tmp_path / "again.csv"
    copy.write_text(raw_text(1), encoding="utf-8")
    result = load_csv_files([str(RAW / "sheet_1_raw.csv"), str(copy)], clean_dir=str(tmp_path))
    assert "replaced" in result["loaded"][1]["warning"]


def test_load_csv_endpoint_partial_and_failure():
    ok = client.post("/load-csv", json={"paths": [str(RAW / "sheet_1_raw.csv"), "C:/nope.csv"]})
    assert ok.status_code == 200 and ok.json()["status"] == "partial"
    assert (CLEAN / "sheet_1_clean.csv").exists()
    bad = client.post("/load-csv", json={"paths": ["C:/nope.csv"]})
    assert bad.status_code == 400