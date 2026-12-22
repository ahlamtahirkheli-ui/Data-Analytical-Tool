"""Store uploaded files, load and clean them, and remove the dataset."""
import logging
import re
from pathlib import Path

from analysis import CLEAN_DIR
from csv_loader import load_csv_files
from data_loader import DataLoadError, export_sheet_to_csv
from data_processor import DataCleanError, clean_raw_csv, save_clean

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = CLEAN_DIR
UPLOAD_DIR = DATA_DIR / "uploads"
MAX_BYTES = 50 * 1024 * 1024           # 50 MB per file
ALLOWED = {".xlsx", ".csv"}
WORKBOOK_SHEETS = [f"Sheet {n}" for n in range(1, 25)]


class DatasetError(Exception):
    """Raised when an uploaded file is not acceptable."""


def safe_name(filename) -> str:
    """Keep only the file name (no folders) and replace unusual characters."""
    name = Path(filename or "").name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    if not name:
        raise DatasetError("The file has no usable name.")
    return name


def save_upload(filename, data: bytes, upload_dir=None) -> Path:
    """Check an uploaded file and keep a copy of the original."""
    name = safe_name(filename)
    if Path(name).suffix.lower() not in ALLOWED:
        raise DatasetError(f"{name}: only .xlsx and .csv files can be uploaded.")
    if not data:
        raise DatasetError(f"{name}: the file is empty.")
    if len(data) > MAX_BYTES:
        raise DatasetError(f"{name}: the file is too large (limit {MAX_BYTES // (1024 * 1024)} MB).")
    folder = Path(upload_dir or UPLOAD_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    target.write_bytes(data)
    logger.info("Upload saved: %s (%d bytes)", name, len(data))
    return target


def process_upload(path: Path, raw_dir=None, cleaned_dir=None) -> dict:
    """Load and clean one uploaded file. Returns {'loaded': [...], 'failed': [...]}."""
    raw_dir = Path(raw_dir or RAW_DIR)
    cleaned_dir = Path(cleaned_dir or CLEANED_DIR)
    if path.suffix.lower() == ".csv":
        return load_csv_files([str(path)], clean_dir=str(cleaned_dir))

    loaded, failed = [], []
    for sheet in WORKBOOK_SHEETS:
        try:
            raw_csv = export_sheet_to_csv(str(path), sheet, str(raw_dir))
            df, report = clean_raw_csv(str(raw_csv))
            save_clean(df, str(raw_csv), str(cleaned_dir))
            report["sheet_number"] = int(sheet.split()[1])
            loaded.append(report)
        except (DataLoadError, DataCleanError) as exc:
            failed.append({"path": f"{path.name} ({sheet})", "error": str(exc)})
    if not loaded:
        failed = [{"path": path.name,
                   "error": "This workbook does not have the expected worksheets (Sheet 1 to Sheet 24)."}]
    return {"loaded": loaded, "failed": failed}


def remove_dataset(raw_dir=None, cleaned_dir=None, upload_dir=None) -> dict:
    """Delete the uploaded files and every raw and cleaned CSV. Other files are left alone."""
    removed = 0
    for folder, patterns in ((Path(raw_dir or RAW_DIR), ("*.csv",)),
                             (Path(cleaned_dir or CLEANED_DIR), ("*.csv",)),
                             (Path(upload_dir or UPLOAD_DIR), ("*.csv", "*.xlsx"))):
        if not folder.exists():
            continue
        for pattern in patterns:
            for file in folder.glob(pattern):
                if file.is_file():
                    file.unlink()
                    removed += 1
    logger.info("Dataset removed: %d files deleted", removed)
    return {"removed_files": removed}