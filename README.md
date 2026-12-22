# Data Analytical Tool (BCD-Cloud-Analytics)

**Unit 24: Advanced Programming for Data Analysis**
Student: Ahlam Tahir Alam · Admission No. S-10-00030649 · HND Level 5 · Instructor: Syed Ahsan

A tool for BuzzCloud Data Ltd (BCD) that loads the Eurostat table `isoc_cicci_use`
(cloud-storage use in Europe, 2014–2020), cleans it, answers three questions and shows the
results on a web dashboard.

* **Q1** Which country grew cloud-storage use the most, 2014 to 2020?
* **Q2** Which age group grew the most, 2019 to 2020?
* **Q3** Which country is forecast to have the highest mobile cloud-storage use in 2023?

Python (FastAPI, pandas, scikit-learn, SciPy) does the loading, cleaning and analysis. R (`lm()`)
fits a second linear forecast, which Python calls at run time with `subprocess` and cross-checks.
The dashboard is React with Vite and Recharts.

---

## 1. What you need installed

| Tool | Version | Needed for |
|---|---|---|
| Python | 3.11, 3.12 or 3.13 | Back end (required) |
| Node.js (with npm) | 20 or newer | Dashboard (required for the web page) |
| R (`Rscript`) | 4.x | R forecast and the Python-versus-R cross-check (optional: without R the rest still works and the R step returns the message "R was not found") |

Check them in a terminal:

```
python --version        (on macOS/Linux: python3 --version)
node --version
Rscript --version
```

## 2. Run the back end

Open a terminal in the project folder, then:

**Windows (PowerShell)**
```
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```
If PowerShell blocks the activate script, run
`Set-ExecutionPolicy -Scope Process Bypass` first, or use Command Prompt and
`.venv\Scripts\activate.bat`.

**macOS / Linux**
```
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```

Leave this terminal open. Check it works by opening <http://127.0.0.1:8000/health> in a browser:
it should show `{"status":"healthy", ...}`. The interactive API page is
<http://127.0.0.1:8000/docs>.

## 3. Run the dashboard

Open a **second** terminal in the project folder:

```
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> in a browser. (The back end only accepts requests from
`localhost:5173` or `127.0.0.1:5173`, so use that address and keep the back end on port 8000.)

## 4. Use the tool

1. The project already contains the cleaned Eurostat data, so you can press **Analyze** at once.
2. To load the data yourself, either press **Upload** and choose
   `data/uploads/isoc_cicci_use_NEW_custom_11397480_spreadsheet.xlsx` (or the CSV files in `data/raw`),
   **or** load it from file paths in code (see section 5).
3. Press **Analyze**. The pages show Q1 and Q2 (Overview), the model comparison (Models), the
   2023 forecast (Forecast) and the countries and groups to target (Target markets). The help chat
   at the bottom right answers questions about the loaded data.
4. **Remove** deletes the loaded data; load it again to continue.

## 5. Load the data from file paths (no dragging and dropping)

With the virtual environment active, from the `backend` folder:

```
python load_by_path.py                                   # every CSV in ../data/raw
python load_by_path.py ../data/raw/sheet_1_raw.csv       # chosen files
```

Or call the web service route with paths (back end running):

```
curl -X POST http://127.0.0.1:8000/load-csv -H "Content-Type: application/json" -d "{\"paths\": [\"../data/raw/sheet_1_raw.csv\"]}"
```

Each file is checked, cleaned (a colon becomes a missing value, Eurostat flags are kept, aggregate
rows are marked, values outside 0–100 are rejected) and written to `data/cleaned`. Raw files are
never changed.

## 6. Check the answers from the API

With the back end running, these addresses return the results as JSON:

| Question | Address | Expected |
|---|---|---|
| Q1 | `/analysis/country-growth?start=2014&end=2020` | Hungary, +44.57 points (12.12% to 56.69%) |
| Q2 | `/analysis/age-growth` | 25–34, +4.71 points at EU-27 level |
| Models | `/models/compare` | Linear R² 0.892, MAE 3.45; random forest R² 0.732, MAE 5.59 |
| Q3 | `/forecast/mobile?year=2023` | Iceland, 92.05% (linear) |
| R cross-check | `/forecast/mobile/crosscheck` | Python and R differ by at most 0.0048 points |
| Targets | `/target/markets` | 12 of 36 countries lagging (below 30.15%) |

## 7. Run the automated tests

With the virtual environment active, from the `backend` folder:

```
python -m pytest -q
```

Expected: `156 passed`. (The tests that call R need `Rscript`; they report a clear message if it is missing.)

## 8. Project layout

```
backend/    FastAPI service and analysis code (main.py, csv_loader.py, data_processor.py,
            analysis.py, model_comparison.py, r_bridge.py, r_forecast.R, chatbot.py, ...)
backend/tests/   pytest suite (156 tests)
frontend/   React dashboard (src/)
data/       raw CSV sheets, cleaned CSV sheets and the original Eurostat workbook
```

The service writes a run log to `backend/logs/app.log` (it is created on first start).

## 9. Troubleshooting

* **"Cannot reach the analysis server"** in the dashboard: the back end is not running, or not on port 8000.
* **`pip install` fails**: check the Python version (3.11 to 3.13) and upgrade pip: `python -m pip install --upgrade pip`.
* **"R was not found"**: install R from <https://www.r-project.org> and make sure `Rscript` is on the PATH
  (on Windows the tool also searches `C:\Program Files\R`). Everything except the R forecast works without it.
* **Port 8000 or 5173 already in use**: close the other program, or stop the old terminal first.
