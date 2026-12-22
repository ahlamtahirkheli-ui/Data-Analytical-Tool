"""Load one or more CSV files (worksheets saved from the Eurostat workbook) from file paths."""
import logging
from pathlib import Path

from data_loader import DataLoadError, resolve_path
from data_processor import DataCleanError, clean_raw_csv, save_clean

logger = logging.getLogger(__name__)

# First sheet number (the "Used" table, % of individuals) for each group of individuals.
# Sheets are numbered: base (used), base + 1 (did not use); sheets 25-48 repeat 1-24
# for the "% of internet users" unit.
GROUP_BASE = {
    "All Individuals": 1,
    "Individuals, 16 to 24 years old": 3,
    "Individuals, 25 to 34 years old": 5,
    "Individuals, 35 to 44 years old": 7,
    "Individuals, 45 to 54 years old": 9,
    "Individuals, 55 to 64 years old": 11,
    "Individuals aged 25 to 64 who are employees, self-employed or family workers": 13,
    "Individuals living in a household with broadband access": 15,
    "Individuals living in a household with Internet access but with no broadband access": 17,
    "ICT professionals": 19,
    "Non ICT professionals": 21,
    "Mobile internet users": 23,
}
PERCENT_OF_ALL = "Percentage of individuals"


def identify_sheet(report: dict):
    """Work out which workbook sheet a CSV is, from the labels inside it. None if unknown."""
    base = GROUP_BASE.get(report.get("Individual type", "").strip())
    indicator = report.get("Information society indicator", "").strip()
    unit = report.get("Unit of measure", "").strip()
    if base is None or not unit or not indicator:
        return None
    number = base + (0 if indicator.startswith("Used") else 1)
    return number + (0 if unit == PERCENT_OF_ALL else 24)


def load_csv_files(paths: list, clean_dir: str = "../data/cleaned") -> dict:
    """Validate, clean and save each CSV. Problems with one file never stop the others."""
    if not paths:
        raise DataLoadError("No CSV file paths were provided.")
    reports, problems, seen = [], [], {}
    for text in paths:
        try:
            path = resolve_path(text)
            if path.suffix.lower() != ".csv":
                raise DataLoadError(f"{path.name} is not a .csv file.")
            df, report = clean_raw_csv(str(path))
            number = identify_sheet(report)
            report["sheet_number"] = number
            if number is None:
                target = save_clean(df, str(path), clean_dir)
                report["warning"] = "Group not recognised, so the analysis pages cannot use this file."
            else:
                if number in seen:
                    report["warning"] = f"Same data as {seen[number]}: the earlier cleaned copy was replaced."
                seen[number] = path.name
                target = save_clean(df, f"sheet_{number}_raw.csv", clean_dir)
            report["saved_as"] = target.name
            reports.append(report)
            logger.info("CSV loaded: %s -> %s", path.name, target.name)
        except (DataLoadError, DataCleanError) as exc:
            logger.error("CSV failed: %s (%s)", text, exc)
            problems.append({"path": str(text), "error": str(exc)})
    return {"loaded": reports, "failed": problems}