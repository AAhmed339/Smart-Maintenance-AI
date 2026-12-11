# Power BI build kit

**This folder is a build kit, not a `.pbix` file.** Power BI Desktop was not available when the project was built, so no PBIX is committed. Everything needed to build the report in about 30 minutes is here.

1. Run `python scripts/run_pipeline.py`; it writes the CSVs to `data/processed/powerbi/` (UTF-8 with BOM, so Arabic names import correctly).
2. Power BI Desktop → Get data → Text/CSV for each file, or use `power_query.m` with a `DataFolder` parameter.
3. Model (star schema): `fact_work_order` in the centre; one-to-many from `dim_date[date]`, `dim_building`, `dim_asset`, `dim_technician`, `dim_fault`; `fact_parts_usage` → `fact_work_order` and `dim_part`. Mark `dim_date` as the date table.
4. Paste the measures from `measures.dax`.

## Suggested pages

| Page | Visuals |
|---|---|
| Executive | KPI cards (Work Orders, MTTR, MTBF, SLA Response %, SLA Resolution %, Total Cost), monthly corrective vs preventive columns, SLA by priority, cost by building |
| Supervisor | Open/overdue table with conditional formatting, technician table with Technician Rank, building × specialty matrix heatmap |
| Assets | MTBF by asset class, repeat faults by asset, High-Risk Assets from `asset_risk_latest` |
| Parts | Parts cost by part, Stock-out Lines %, Parts Wait % vs SLA |

Add slicers for campus, specialty, priority and month. For Arabic, use `*_ar` columns and set the visual's text direction to right-to-left.
