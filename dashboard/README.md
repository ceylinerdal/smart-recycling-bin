# P02 · Analytics & Fill-Level Dashboard

Web and mobile-responsive analytics dashboard for the **P02 Smart Recycling Bin** (owner: Moustafa Leila).

It reads the team backend's SQLite database (`backend/data/smartbin.db`) in **read-only mode** (`?mode=ro`) with zero external Python or JavaScript dependencies, so it works offline during live demos and never locks the backend.

## Features

- **KPI summary:** total sorts, labeled sorting accuracy vs. the `≥ 90%` project target, median response time (`response_ms`) vs. the `≤ 2.0 s` target, and sensor-fusion agreement/override/mismatch counts.
- **Interactive bin fill levels:** live Paper, Plastic, and Metal fill percentages from the `fill_levels` table with automatic maintenance alerts at `≥ 85%` and click-to-filter integration with the live log.
- **Interactive offline charts:** category distribution donut chart, clickable decision-reason breakdown, collapsible sensor-fusion rules & telemetry panel, and a 3-mode trend chart (`Response ms`, `Accuracy %`, and `Fill History %`).
- **Live sort log & detail drawer:** filterable, searchable table (`/` shortcut) where clicking any row opens a slide-over detail drawer showing model class probabilities (`probs_json`), decision explanation, `retakes`, `latency_ms`, `response_ms`, and `model_version` (with keyboard `Esc` / arrow navigation).
- **Theme, print & CSV export:** Dark/Light mode toggle, clean print / Save-as-PDF report layout, and one-click CSV download of `sorts` and `fill_levels` tables for testing and validation (`Eren` & `Zeynep`).

## Run with the live backend

From the repository root, start the backend as usual, then in a second terminal run:

```bash
python dashboard/server.py
```

On Windows you can also run `py dashboard/server.py`. Open `http://127.0.0.1:8766/dashboard` in a browser.

> Uses port `8766` by default so it runs cleanly alongside the live user interface (`ui/server.py` on port `8765`).

### Useful options

```bash
# Use the backend's sample database (run `python -m backend.seed_db` first)
python dashboard/server.py --db backend/data/sample_smartbin.db

# Allow opening the dashboard from a phone on the same Wi-Fi network
python dashboard/server.py --host 0.0.0.0 --port 8766
```

## Run the standalone live demo (no hardware needed)

Double-click `dashboard/Demo_Baslat.cmd` on Windows, or run:

```bash
python dashboard/demo.py
```

This creates a temporary database matching `backend/storage.py`, seeds 24 historical sorts, streams a new sort every 3 seconds, and opens the dashboard automatically.

## API endpoints

- `GET /dashboard` — Analytics dashboard UI
- `GET /api/overview` — Live JSON payload (counts, metrics, fill levels, trends, recent sorts)
- `GET /api/export/sorts.csv` — Download `sorts` table as CSV
- `GET /api/export/fill_levels.csv` — Download `fill_levels` table as CSV

## Tests

From the repository root:

```bash
python -m unittest discover -s dashboard/tests -v
```
