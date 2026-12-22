"""Load and clean the Eurostat data from file paths (no dragging and dropping).

Usage (from the backend folder, with the virtual environment active):

    python load_by_path.py                          # loads every CSV in ../data/raw
    python load_by_path.py ../data/raw/sheet_1_raw.csv ../data/raw/sheet_2_raw.csv

Each file is validated, cleaned and saved to ../data/cleaned. The same work is
done by the web service route POST /load-csv.
"""
import sys
from pathlib import Path

from csv_loader import load_csv_files


def main(argv):
    if argv:
        paths = argv
    else:
        raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
        paths = [str(p) for p in sorted(raw_dir.glob("*.csv"))]
    if not paths:
        print("No CSV files found. Pass one or more file paths.")
        return 1
    result = load_csv_files(paths)
    for item in result["loaded"]:
        print(f"loaded  {item['file']}: {item['rows_out']} rows, {item['countries']} countries")
    for item in result["failed"]:
        print(f"FAILED  {item['path']}: {item['error']}")
    print(f"Done: {len(result['loaded'])} loaded, {len(result['failed'])} failed.")
    return 0 if result["loaded"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
