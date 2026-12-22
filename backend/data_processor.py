"""Clean raw Eurostat sheet exports (one CSV per worksheet) into tidy data."""
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FLAG_MEANING = {"b": "break in time series", "e": "estimated", "u": "low reliability"}
AGGREGATE_PREFIXES = ("European Union", "Euro area")


class DataCleanError(Exception):
    """Raised when a raw file does not have the expected layout."""


def _read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read a raw CSV saved from Excel: try common encodings and either , or ; as separator."""
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DataCleanError("Could not read the file: unknown text encoding.")
    separator = ";" if text.count(";") > text.count(",") else ","
    return pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False,
                       na_values=[""], sep=separator, engine="python")


def _read_metadata(raw: pd.DataFrame) -> dict:
    """Pull Unit / Individual type / Indicator from the rows above the table."""
    meta = {}
    for _, row in raw.iterrows():
        label = str(row[0]).strip() if pd.notna(row[0]) else ""
        if label == "TIME":
            break
        if label in ("Unit of measure", "Individual type", "Information society indicator"):
            meta[label] = str(row[2]).strip()
    return meta


def clean_raw_csv(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """Return (tidy dataframe, cleaning report) for one raw sheet CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise DataCleanError(f"Raw file not found: {path}")
    raw = _read_csv_flexible(path)

    # 1. Locate the header row (the one that starts with TIME)
    time_rows = raw.index[raw[0].astype(str).str.strip() == "TIME"]
    if len(time_rows) == 0:
        raise DataCleanError("Could not find the 'TIME' header row - unexpected layout.")
    time_row = time_rows[0]
    meta = _read_metadata(raw)

    # 2. Years sit in every second column; the column after each year holds its flag
    year_cols = {}
    for col in range(1, raw.shape[1]):
        cell = raw.iat[time_row, col]
        if pd.notna(cell) and str(cell).strip().isdigit():
            year_cols[int(str(cell).strip())] = col
    if not year_cols:
        raise DataCleanError("No year columns found in the header row.")

    # 3. Data rows: start after 'GEO (Labels)', stop at the first blank label
    body = raw.iloc[time_row + 2:]
    records = []
    for _, row in body.iterrows():
        if pd.isna(row[0]) or str(row[0]).strip() == "":
            break
        geo = str(row[0]).strip()
        for year, col in year_cols.items():
            value = row[col] if col < len(row) else np.nan
            flag = row[col + 1] if col + 1 < len(row) else np.nan
            records.append((geo, year, value, flag))
    df = pd.DataFrame(records, columns=["geo", "year", "value_raw", "flag"])
    rows_in = len(df)

    # 4. Convert values: ':' (not available) -> NaN, text -> number
    df["value_raw"] = df["value_raw"].str.replace(",", ".", regex=False)      # decimal comma -> point
    df["value"] = pd.to_numeric(df["value_raw"].replace(":", np.nan), errors="coerce")
    bad_text = df["value_raw"].notna() & (df["value_raw"] != ":") & df["value"].isna()
    if bad_text.any():
        logger.warning("%d non-numeric values converted to missing", bad_text.sum())
    df["flag"] = df["flag"].fillna("").str.strip()
    df["flag_meaning"] = df["flag"].map(FLAG_MEANING).fillna("")

    # 5. Tidy names, mark aggregates, remove duplicates
    df["geo"] = df["geo"].str.replace("*", "", regex=False).str.strip()
    df["is_aggregate"] = df["geo"].str.startswith(AGGREGATE_PREFIXES)
    dups = int(df.duplicated(subset=["geo", "year"]).sum())
    df = df.drop_duplicates(subset=["geo", "year"])

    # 6. Validate range for percentages
    out_of_range = df["value"].notna() & ~df["value"].between(0, 100)
    if out_of_range.any():
        raise DataCleanError(f"{int(out_of_range.sum())} values outside 0-100.")

    df = df.drop(columns=["value_raw"]).reset_index(drop=True)
    report = {
        "file": path.name,
        **{k: v for k, v in meta.items()},
        "rows_in": rows_in,
        "rows_out": len(df),
        "duplicates_removed": dups,
        "missing_values": int(df["value"].isna().sum()),
        "flagged_values": int((df["flag"] != "").sum()),
        "aggregate_rows": int(df["is_aggregate"].sum()),
        "countries": int(df.loc[~df["is_aggregate"], "geo"].nunique()),
        "years": sorted(df["year"].unique().tolist()),
    }
    logger.info("Cleaned %s: %s", path.name, report)
    return df, report


def save_clean(df: pd.DataFrame, raw_csv_path: str, out_dir: str) -> Path:
    """Write the tidy data to the cleaned folder (raw file is never changed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(raw_csv_path).name.replace("_raw", "_clean")
    target = out / name
    df.to_csv(target, index=False)
    return target