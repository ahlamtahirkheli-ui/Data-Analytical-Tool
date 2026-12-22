"""Load the Eurostat workbook from a user-supplied file path."""
import warnings
warnings.filterwarnings("ignore", message="Workbook contains no default style")
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
SUPPORTED = {".xlsx", ".csv"}


class DataLoadError(Exception):
    """Raised when a file path or file content is invalid."""


def resolve_path(path_text: str) -> Path:
    """Clean and validate a path typed or pasted by the user."""
    if not path_text or not path_text.strip():
        raise DataLoadError("No file path was provided.")
    path = Path(path_text.strip().strip('"').strip("'")).expanduser()
    if not path.exists():
        logger.error("File not found: %s", path)
        raise DataLoadError(f"File not found: {path}")
    if not path.is_file():
        raise DataLoadError(f"Path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise DataLoadError(f"Unsupported file type '{path.suffix}'. Use .xlsx or .csv")
    logger.info("Path accepted: %s", path)
    return path


def list_data_sheets(path_text: str) -> pd.DataFrame:
    """Read the workbook's Summary sheet and return one row per data sheet."""
    path = resolve_path(path_text)
    summary = pd.read_excel(path, sheet_name="Summary", header=None)
    start = summary.index[summary[1] == "Contents"][0] + 1
    table = summary.iloc[start:, 1:6].dropna(how="all")
    table.columns = ["sheet", "frequency", "unit", "individual_type", "indicator"]
    logger.info("Found %d data sheets in %s", len(table), path.name)
    return table.reset_index(drop=True)


def export_sheet_to_csv(path_text: str, sheet: str, out_dir: str) -> Path:
    """Save one worksheet, unchanged, as its own CSV (raw copy for later cleaning)."""
    path = resolve_path(path_text)
    try:
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=str)
    except ValueError as exc:
        raise DataLoadError(f"Sheet '{sheet}' not found in {path.name}") from exc
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{sheet.replace(' ', '_').lower()}_raw.csv"
    raw.to_csv(target, index=False, header=False)
    logger.info("Exported %s -> %s (%d rows)", sheet, target, len(raw))
    return target