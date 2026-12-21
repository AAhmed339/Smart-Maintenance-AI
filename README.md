# Smart-Maintenance-AI

**Facility operations & maintenance analytics: SLA, MTTR/MTBF, costs, bilingual ticket triage and failure-risk models.**

[![CI](https://github.com/AAhmed339/Smart-Maintenance-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/AAhmed339/Smart-Maintenance-AI/actions/workflows/ci.yml)

[العربية](README.ar.md) · [Arabic learning guide](docs/GUIDE_AR.md) · [Data & licences](data/README.md)

> **Personal portfolio project.** All facility data is **synthetic**, produced by a documented simulator (`src/smartmaint/generate.py`). No employer or organisational data is used. The machine-failure model uses the public AI4I 2020 dataset (UCI, CC BY 4.0).

<!-- media:start -->
**Documentation:** English · [العربية](README.ar.md)

![Demo of the app](assets/demo/smart-maintenance-demo.gif)

Full 1080p walkthrough (MP4): [assets/demo/smart-maintenance-demo.mp4](assets/demo/smart-maintenance-demo.mp4)

**Live app:** [smart-maintenance-ai-hkcmv3h4djf5iaqnappfqok.streamlit.app](https://smart-maintenance-ai-hkcmv3h4djf5iaqnappfqok.streamlit.app) (Streamlit Community Cloud, no sign-in needed). The free tier sleeps after a period without visits; the first load then takes up to a minute.
<!-- media:end -->

## Business questions

- Which fault types, buildings and specialties drive the workload and cost?
- Are we meeting response and resolution SLAs, and what breaks them?
- How do technicians perform once case mix is taken into account?
- What is the MTTR and MTBF by asset class? How much work is preventive and how much corrective?
- Which assets keep failing (repeat faults), and which are most likely to fail next month?
- Can an Arabic or English ticket be routed to the right specialty automatically?

## Results (seed 42, 2024-12 → 2026-11, 8,470 work orders)

| KPI | Value | KPI | Value |
|---|---|---|---|
| MTTR (repair hours) | 6.61 h | MTBF | 78.1 days |
| SLA response | 72.1% | SLA resolution | 88.4% |
| First-time fix | 81.9% | Repeat faults | 15.0% |
| PM share | 34.7% | PM on time | 77.5% |
| Total cost | 3.01 M SAR | Open / overdue | 67 / 54 |

**Finding:** work orders that waited for parts met the resolution SLA only **10.4%** of the time, against **96.2%** for those that did not. Parts availability is the main SLA lever.

### Models

| Model | Setup | Result | Baseline |
|---|---|---|---|
| Ticket classifier (24 fault types, AR+EN) | TF-IDF char 2–5 + logistic regression, temporal split (last 6 months = test, n = 1,817) | accuracy **0.914**, macro-F1 **0.869**; specialty routing 0.924; AR 0.916 / EN 0.911 | keyword rules 0.823; majority class 0.20 |
| Auto-routing policy | route automatically only if confidence ≥ 0.5 | 92% of tickets auto-routed at 0.99 accuracy | n/a |
| Asset failure risk (next 30 days) | asset-month panel, train → validation → 6-month test, logistic vs XGBoost | ROC-AUC **0.619**, PR-AUC **0.46** (95% CI 0.433–0.489); top-10% precision 0.518 vs base rate 0.352 | class-rate PR-AUC 0.386 |
| Machine failure (AI4I 2020) | 5 candidates, 5-fold CV on PR-AUC, cost-based threshold | Random forest: PR-AUC **0.881** (CI 0.804–0.941), ROC-AUC 0.968, precision 0.933, recall 0.824 | dummy PR-AUC 0.034 |

The limits are part of the result:
- The ticket model is trained on simulator templates, so its score is an upper bound. Vague requests ("please send a technician") score 2% and go to a human.
- The risk model recovers the age, summer and time-since-PM effects built into the simulator. It does **not** reliably recover the overdue-PM effect, which applies to only 8% of asset-months.
- AI4I misses most tool-wear (1/10) and random (0/4) failures, and product type H has only 5 test failures.
- Routing maps each fault category to its most common specialty. "Water leak" occurs mostly on AC units, so a ceiling leak in a washroom is routed to HVAC (see the screenshot); a real deployment would route by asset as well.

## Features

| Page | Contents |
|---|---|
| Executive | KPIs, monthly corrective vs PM, SLA by priority, cost by building, top faults; filters by campus, specialty and period |
| Supervisor | open queue with overdue highlight, technician scorecard with case-mix ratio, building × specialty heatmap |
| Assets & risk | MTBF by class, repeat-fault assets, current risk ranking with drivers |
| Ticket triage | type a ticket in Arabic or English to get the top 3 categories, specialty, confidence and route decision |
| Failure prediction | sensor sliders → AI4I failure probability vs the cost threshold; test-set confusion matrix with the cost it implies; model comparison, SHAP, recall by product type and failure mode |
| Reports | daily, weekly or monthly report with period-over-period change; Markdown download |
| Data & method | quality checks, ground-truth recovery, read-only SQL runner |

The app is bilingual: Arabic (RTL) and English (LTR). Use `?lang=ar` or the toggle button.

## Data

| Source | Size | Licence |
|---|---|---|
| Synthetic facility data from `generate.py` (seed 42, 730 days from 2024-12-01) | 10 buildings, 592 assets, 33 technicians, 8,470 work orders, 3,018 part lines | MIT (generated by this project) |
| [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601) (UCI) | 10,000 machine records, 3.4% failures | CC BY 4.0 |

**Processing:**
- 11 quality checks run before load (keys, foreign keys, timestamp order, specialty match, repeat links, non-negative costs).
- Durations, SLA flags and repeat links are computed in SQL views.
- Arabic text is normalised before classification.
- AI4I gets three engineered features (temperature difference, power, wear × torque), and the failure-mode flags are dropped to avoid leakage.

**Exploratory analysis:** covered in the monthly volume chart (`reports/figures/work_orders_monthly.png`), SLA by priority, cost by building, MTBF by asset class and the parts-wait comparison. Full data dictionary: [data/README.md](data/README.md).

## Tech stack

Python 3.12 · pandas · NumPy · SciPy · scikit-learn · XGBoost · SHAP · SQLite (SQL views, CTEs, window functions) · Streamlit · Plotly · pytest · ruff · GitHub Actions · Power BI (build kit)

## Architecture

```
generate.py ──► data/synthetic/*.csv ──► warehouse.py ──► SQLite star schema (sql/01_schema.sql)
                                                         ├─ views: SLA flags, LAG/ROW_NUMBER failures, RANK scorecard (sql/02_views.sql)
                                                         ├─ 12 analysis queries (sql/03_analysis.sql)
                                                         ├─ kpis.py → daily / weekly / monthly reports
                                                         ├─ nlp.py → ticket classifier
                                                         ├─ risk.py → asset failure risk
                                                         └─ Power BI CSV export (dashboards/powerbi kit)
data/raw/ai4i2020.csv ─► ai4i.py → failure model + SHAP
```

The star schema has `fact_work_order` and `fact_parts_usage`, with dimensions `dim_building`, `dim_asset`, `dim_technician`, `dim_fault`, `dim_part` and `dim_date` (weekend = Friday–Saturday).

<!-- gallery:start -->
## Screenshots

Real captures of the running app at 1920 px width, taken with Playwright.

### English interface

<table>
<tr><td width="50%"><img src="assets/screenshots/en/01_executive.png" alt="Executive dashboard: KPIs, monthly corrective vs PM, SLA by priority, cost, top faults"><br><sub>Executive dashboard: KPIs, monthly corrective vs PM, SLA by priority, cost, top faults</sub></td><td width="50%"><img src="assets/screenshots/en/01_executive_filtered.png" alt="Executive dashboard filtered to one campus and specialty"><br><sub>Executive dashboard filtered to one campus and specialty</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/02_supervisor.png" alt="Supervisor view: open queue, overdue work, technician scorecard"><br><sub>Supervisor view: open queue, overdue work, technician scorecard</sub></td><td width="50%"><img src="assets/screenshots/en/03_assets_risk.png" alt="Assets & risk: MTBF by class, repeat faults, failure-risk ranking"><br><sub>Assets & risk: MTBF by class, repeat faults, failure-risk ranking</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/04_ticket_triage.png" alt="Ticket triage: predicted fault type, route and confidence"><br><sub>Ticket triage: predicted fault type, route and confidence</sub></td><td width="50%"><img src="assets/screenshots/en/04_ticket_triage_water_leak.png" alt="Triage of a ceiling water leak, routed to HVAC (see Limitations)"><br><sub>Triage of a ceiling water leak, routed to HVAC (see Limitations)</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/05_failure_prediction.png" alt="Failure prediction (AI4I 2020) with sensor sliders"><br><sub>Failure prediction (AI4I 2020) with sensor sliders</sub></td><td width="50%"><img src="assets/screenshots/en/05_failure_prediction_alert.png" alt="High torque and tool wear push the probability above the cost threshold; test-set confusion matrix below"><br><sub>High torque and tool wear push the probability above the cost threshold; test-set confusion matrix below</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/06_reports.png" alt="Daily / weekly / monthly report with period-over-period change"><br><sub>Daily / weekly / monthly report with period-over-period change</sub></td><td width="50%"><img src="assets/screenshots/en/06_reports_monthly.png" alt="Monthly report"><br><sub>Monthly report</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/07_data_method.png" alt="Data & method: quality checks, ground-truth recovery, SQL runner"><br><sub>Data & method: quality checks, ground-truth recovery, SQL runner</sub></td><td></td></tr>
</table>

### Arabic interface (RTL)

<table>
<tr><td width="50%"><img src="assets/screenshots/ar/01_executive.png" alt="Executive dashboard: KPIs, monthly corrective vs PM, SLA by priority, cost, top faults"><br><sub>Executive dashboard: KPIs, monthly corrective vs PM, SLA by priority, cost, top faults</sub></td><td width="50%"><img src="assets/screenshots/ar/01_executive_filtered.png" alt="Executive dashboard filtered to one campus and specialty"><br><sub>Executive dashboard filtered to one campus and specialty</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/02_supervisor.png" alt="Supervisor view: open queue, overdue work, technician scorecard"><br><sub>Supervisor view: open queue, overdue work, technician scorecard</sub></td><td width="50%"><img src="assets/screenshots/ar/03_assets_risk.png" alt="Assets & risk: MTBF by class, repeat faults, failure-risk ranking"><br><sub>Assets & risk: MTBF by class, repeat faults, failure-risk ranking</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/04_ticket_triage.png" alt="Ticket triage: predicted fault type, route and confidence"><br><sub>Ticket triage: predicted fault type, route and confidence</sub></td><td width="50%"><img src="assets/screenshots/ar/04_ticket_triage_water_leak.png" alt="Triage of a ceiling water leak, routed to HVAC (see Limitations)"><br><sub>Triage of a ceiling water leak, routed to HVAC (see Limitations)</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/05_failure_prediction.png" alt="Failure prediction (AI4I 2020) with sensor sliders"><br><sub>Failure prediction (AI4I 2020) with sensor sliders</sub></td><td width="50%"><img src="assets/screenshots/ar/05_failure_prediction_alert.png" alt="High torque and tool wear push the probability above the cost threshold; test-set confusion matrix below"><br><sub>High torque and tool wear push the probability above the cost threshold; test-set confusion matrix below</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/06_reports.png" alt="Daily / weekly / monthly report with period-over-period change"><br><sub>Daily / weekly / monthly report with period-over-period change</sub></td><td width="50%"><img src="assets/screenshots/ar/06_reports_monthly.png" alt="Monthly report"><br><sub>Monthly report</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/07_data_method.png" alt="Data & method: quality checks, ground-truth recovery, SQL runner"><br><sub>Data & method: quality checks, ground-truth recovery, SQL runner</sub></td><td></td></tr>
</table>

<p><img src="assets/screenshots/ar/mobile_home.png" width="260" alt="Mobile"><br><sub>Mobile view (Arabic)</sub></p>

<!-- gallery:end -->

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # optional: seed, start date, days
python scripts/run_pipeline.py    # data → warehouse → KPIs → models → reports (~70 s)
streamlit run app/streamlit_app.py
pytest -q && ruff check .
python scripts/make_report.py --freq W --end 2026-11-01   # one report on demand
python scripts/run_sql.py top_fault_types                 # named SQL query
```

## Deployment

The app runs on Streamlit Community Cloud (free) with no extra setup. Choose New app, then this repository, branch `main`, main file `app/streamlit_app.py`, and Python 3.12. On first start the app builds the SQLite warehouse from the committed CSVs in `data/synthetic/`. The models in `models/` are committed. No secrets are needed.

## Power BI

`dashboards/powerbi/` is a **build kit, not a PBIX**: DAX measures (MTTR, MTBF, SLA %, backlog, overdue, FTF, repeat %, cost per m², stock-out %, technician rank), Power Query M and a page plan. The pipeline exports the CSVs.

## Methods checklist

- **Leakage:** temporal splits; risk features use only data before the month starts; AI4I failure-mode flags and IDs are removed.
- **Validation:** cross-validation and tuning (GridSearchCV); bootstrap CIs; calibration deciles; cost-based threshold chosen on out-of-fold predictions.
- **Fairness and slices:** classifier by language and for vague requests; risk by campus and building type; AI4I by product type and failure mode.
- **Explainability:** SHAP for AI4I and the risk model; standardised logistic coefficients.
- **Engineering:** 21 tests (determinism, quality checks, SQL vs Python, no future information, every named SQL query, EN/AR string coverage, read-only app connections, confusion counts that reproduce the saved precision, recall and cost); CI; pinned dependencies; no secrets. Seed 42 throughout.
- **App safety:** the dashboard opens the warehouse read-only and only runs the named queries in `sql/03_analysis.sql`; every connection is closed after use.

## Licence

Code is MIT. The AI4I 2020 data is CC BY 4.0 (Matzka, 2020, DOI 10.24432/C5HS5C).

## Author

**Ahmed Aljabri** · Data Analytics | Business Intelligence | Artificial Intelligence
[GitHub](https://github.com/AAhmed339) · [Portfolio](https://aahmed339.github.io)

