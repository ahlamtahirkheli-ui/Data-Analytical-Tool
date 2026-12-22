"""Run the R forecast from Python (runtime linking via a subprocess)."""
import glob
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from analysis import AnalysisError
from model_comparison import _countries_only, forecast

logger = logging.getLogger(__name__)
R_SCRIPT = Path(__file__).resolve().parent / "r_forecast.R"


def find_rscript() -> str:
    """Find Rscript on PATH, or in the usual Windows install folders."""
    exe = shutil.which("Rscript")
    if exe:
        return exe
    patterns = [
        r"C:\Program Files\R\R-*\bin\Rscript.exe",
        r"C:\Program Files\R\R-*\bin\x64\Rscript.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\R\R-*\bin\Rscript.exe"),
    ]
    for pattern in patterns:
        found = sorted(glob.glob(pattern), reverse=True)
        if found:
            return found[0]
    raise AnalysisError("R was not found. Install R from r-project.org and try again.")


def run_r_script(input_csv: str, output_csv: str, year: int, timeout: int = 60) -> None:
    """Call Rscript and raise a clear error if it fails."""
    command = [find_rscript(), str(R_SCRIPT), str(input_csv), str(output_csv), str(year)]
    logger.info("Running R: %s", " ".join(command))
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise AnalysisError(f"R did not finish within {timeout} seconds.") from exc
    if done.returncode != 0:
        logger.error("R failed: %s", done.stderr.strip())
        raise AnalysisError(f"R script failed: {done.stderr.strip()}")
    if not Path(output_csv).exists():
        raise AnalysisError("R finished but produced no output file.")


def forecast_with_r(df: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    """Send the cleaned data to R, get the forecast back as a dataframe."""
    data = _countries_only(df)
    with tempfile.TemporaryDirectory() as tmp:
        in_csv, out_csv = Path(tmp) / "input.csv", Path(tmp) / "output.csv"
        data.to_csv(in_csv, index=False, encoding="utf-8")
        run_r_script(str(in_csv), str(out_csv), year)
        return pd.read_csv(out_csv, encoding="utf-8")


def compare_python_and_r(df: pd.DataFrame, year: int = 2023) -> dict:
    """Cross-check: do Python and R give the same linear forecast?"""
    py = forecast(df, "linear", year)[["geo", "raw_prediction"]]
    r = forecast_with_r(df, year)[["geo", "predicted_r"]]
    merged = py.merge(r, on="geo")
    merged["difference"] = (merged["raw_prediction"] - merged["predicted_r"]).abs()
    logger.info("Python vs R: max difference %.6f", merged["difference"].max())
    return {"table": merged.sort_values("predicted_r", ascending=False).reset_index(drop=True),
            "max_difference": float(merged["difference"].max()),
            "countries_compared": len(merged)}