-- Smart-Maintenance-AI star schema (SQLite). Synthetic CMMS data; see data/README.md.
PRAGMA foreign_keys = ON;

CREATE TABLE dim_building (
    building_id TEXT PRIMARY KEY, campus TEXT NOT NULL, city TEXT NOT NULL, city_ar TEXT NOT NULL,
    name_en TEXT NOT NULL, name_ar TEXT NOT NULL, building_type TEXT NOT NULL, building_type_ar TEXT NOT NULL,
    floors INTEGER NOT NULL, area_m2 INTEGER NOT NULL, year_built INTEGER NOT NULL);
CREATE TABLE dim_asset (
    asset_id TEXT PRIMARY KEY, building_id TEXT NOT NULL REFERENCES dim_building, asset_class TEXT NOT NULL,
    asset_class_ar TEXT NOT NULL, specialty TEXT NOT NULL, install_year INTEGER NOT NULL,
    criticality TEXT NOT NULL CHECK (criticality IN ('High','Medium','Low')), pm_interval_days INTEGER NOT NULL,
    replacement_cost_sar REAL NOT NULL);
CREATE TABLE dim_technician (
    technician_id TEXT PRIMARY KEY, name TEXT NOT NULL, campus TEXT NOT NULL, specialty TEXT NOT NULL, specialty_ar TEXT NOT NULL,
    experience_years INTEGER NOT NULL, level TEXT NOT NULL, hourly_cost_sar REAL NOT NULL);
CREATE TABLE dim_fault (fault_code TEXT PRIMARY KEY, fault_category TEXT NOT NULL, fault_category_ar TEXT NOT NULL, specialty TEXT NOT NULL);
CREATE TABLE dim_part (part_id TEXT PRIMARY KEY, part_name TEXT NOT NULL, unit_cost_sar REAL NOT NULL);
CREATE TABLE dim_date (
    date TEXT PRIMARY KEY, year INTEGER, month INTEGER, iso_week TEXT, weekday INTEGER, is_weekend INTEGER, month_start TEXT);

CREATE TABLE fact_work_order (
    work_order_id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES dim_asset, building_id TEXT NOT NULL REFERENCES dim_building,
    specialty TEXT NOT NULL, technician_id TEXT NOT NULL REFERENCES dim_technician,
    wo_type TEXT NOT NULL CHECK (wo_type IN ('Corrective','Preventive')),
    fault_code TEXT NOT NULL REFERENCES dim_fault, fault_category TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('P1','P2','P3','P4','PM')),
    description TEXT, language TEXT, channel TEXT,
    created_at TEXT NOT NULL, responded_at TEXT, completed_at TEXT, closed_at TEXT,
    labour_hours REAL, labour_cost_sar REAL, first_time_fix INTEGER, waited_for_parts INTEGER NOT NULL,
    repeat_of TEXT, status TEXT NOT NULL CHECK (status IN ('Open','In progress','Completed','Closed')),
    sla_response_h REAL NOT NULL, sla_resolution_h REAL NOT NULL,
    created_date TEXT NOT NULL REFERENCES dim_date,
    CHECK (responded_at IS NULL OR responded_at >= created_at),
    CHECK (completed_at IS NULL OR completed_at >= responded_at));
CREATE TABLE fact_parts_usage (
    work_order_id TEXT NOT NULL REFERENCES fact_work_order, part_id TEXT NOT NULL REFERENCES dim_part,
    quantity INTEGER NOT NULL CHECK (quantity > 0), unit_cost_sar REAL NOT NULL, stock_out INTEGER NOT NULL,
    PRIMARY KEY (work_order_id, part_id));

CREATE INDEX ix_wo_asset ON fact_work_order(asset_id, created_at);
CREATE INDEX ix_wo_tech ON fact_work_order(technician_id);
CREATE INDEX ix_wo_date ON fact_work_order(created_date);
