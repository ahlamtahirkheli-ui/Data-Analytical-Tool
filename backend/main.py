from datetime import datetime, timezone
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from csv_loader import load_csv_files
from data_loader import DataLoadError, export_sheet_to_csv
from data_processor import DataCleanError, clean_raw_csv, save_clean
from dataset_store import DatasetError, MAX_BYTES, process_upload, remove_dataset, save_upload
from routes_analysis import router as analysis_router

app = FastAPI(
    title="BCD Cloud Storage Analytics API",
    description="API for cloud storage data analysis and forecasting",
    version="1.0.0",
)

# Allow requests from our React development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Analysis, model, forecast and EDA endpoints live in routes_analysis.py
app.include_router(analysis_router)

# Create a log folder and record application activity
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=str(LOG_DIR / "app.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


@app.get("/")
def home():
    logger.info("API home endpoint accessed")
    return {
        "message": "BCD Cloud Storage Analytics API is running",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/logs")
def get_logs():
    log_file = LOG_DIR / "app.log"

    if not log_file.exists():
        return {"logs": []}

    with log_file.open("r", encoding="utf-8") as file:
        lines = file.readlines()

    return {"logs": lines[-50:]}


class LoadRequest(BaseModel):
    path: str
    sheets: list[str]


@app.post("/load")
def load_data(req: LoadRequest):
    """Load the workbook from a file path, export each sheet, clean it."""
    results = []
    try:
        for sheet in req.sheets:
            raw_csv = export_sheet_to_csv(req.path, sheet, "../data/raw")
            df, report = clean_raw_csv(str(raw_csv))
            save_clean(df, str(raw_csv), "../data/cleaned")
            results.append(report)
    except (DataLoadError, DataCleanError) as exc:
        logger.error("Load failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "success", "reports": results}


class LoadCsvRequest(BaseModel):
    paths: list[str]


@app.post("/load-csv")
def load_csv(req: LoadCsvRequest):
    """Load one or more CSV files from file paths, identify and clean each."""
    try:
        result = load_csv_files(req.paths)
    except DataLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not result["loaded"]:
        detail = "; ".join(f"{p['path']}: {p['error']}" for p in result["failed"])
        raise HTTPException(status_code=400, detail=detail)
    return {"status": "success" if not result["failed"] else "partial", **result}


@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    """Upload one or more .xlsx or .csv files from the user's computer, then clean them."""
    loaded, failed = [], []
    for upload in files:
        try:
            data = await upload.read(MAX_BYTES + 1)
            path = save_upload(upload.filename, data)
            result = process_upload(path)
            loaded += result["loaded"]
            failed += result["failed"]
        except (DatasetError, DataLoadError, DataCleanError) as exc:
            logger.error("Upload failed: %s (%s)", upload.filename, exc)
            failed.append({"path": upload.filename or "file", "error": str(exc)})
    if not loaded:
        detail = "; ".join(f["error"] if f["path"] in f["error"] else f"{f['path']}: {f['error']}" for f in failed)
        raise HTTPException(status_code=400, detail=detail or "Nothing was uploaded.")
    return {"status": "success" if not failed else "partial", "loaded": loaded, "failed": failed}


@app.delete("/dataset")
def delete_dataset():
    """Remove the uploaded files and all raw and cleaned data."""
    return {"status": "removed", **remove_dataset()}