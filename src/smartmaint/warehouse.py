"""Load the synthetic CMMS tables into a SQLite star schema and run data-quality checks."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from . import config, generate

TABLES = ["buildings", "assets", "technicians", "parts", "faults", "work_orders", "parts_usage"]
DATES = ["created_at", "responded_at", "completed_at", "closed_at"]


@contextmanager
def connect(db: Path = config.DB_PATH, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Open the warehouse and always close it. ``readonly`` opens it with SQLite's ``mode=ro``.

    ``with sqlite3.connect(...)`` alone only commits or rolls back; it leaves the connection open.
    """
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True) if readonly else sqlite3.connect(db)
    try:
        with con:
            yield con
    finally:
        con.close()


def load(synth: Path = config.SYNTH) -> dict[str, pd.DataFrame]:
    if not (synth / "work_orders.csv").exists():
        generate.write(synth)
    t = {n: pd.read_csv(synth / f"{n}.csv") for n in TABLES}
    for c in DATES:
        t["work_orders"][c] = pd.to_datetime(t["work_orders"][c])
    return t


def quality_checks(t: dict[str, pd.DataFrame]) -> dict:
    w = t["work_orders"]
    checks = {
        "unique_work_order_id": bool(w.work_order_id.is_unique),
        "assets_exist": bool(w.asset_id.isin(t["assets"].asset_id).all()),
        "technicians_exist": bool(w.technician_id.isin(t["technicians"].technician_id).all()),
        "technician_specialty_matches_asset": bool((w.specialty == w.technician_id.map(t["technicians"].set_index("technician_id").specialty)).all()),
        "response_after_creation": bool(((w.responded_at >= w.created_at) | w.responded_at.isna()).all()),
        "completion_after_response": bool(((w.completed_at >= w.responded_at) | w.completed_at.isna()).all()),
        "closed_implies_completed": bool((w.closed_at.isna() | w.completed_at.notna()).all()),
        "repeat_points_to_earlier_wo": bool(w.repeat_of.dropna().isin(w.work_order_id).all()),
        "non_negative_costs": bool((w.labour_cost_sar.fillna(0) >= 0).all() and (t["parts_usage"].unit_cost_sar >= 0).all()),
    }
    rep = w.dropna(subset=["repeat_of"]).merge(w[["work_order_id", "created_at", "asset_id"]], left_on="repeat_of",
                                               right_on="work_order_id", suffixes=("", "_orig"))
    checks["repeat_same_asset_and_later"] = bool(((rep.asset_id == rep.asset_id_orig) & (rep.created_at > rep.created_at_orig)).all())
    missing = w[["description", "technician_id", "priority"]].isna().mean().round(4).to_dict()
    return {"checks": checks, "all_passed": all(checks.values()), "missing_share": missing,
            "rows": {k: int(len(v)) for k, v in t.items()}}


def dim_date(w: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"date": pd.date_range(w.created_at.min().normalize(), w.created_at.max().normalize(), freq="D")})
    iso = d.date.dt.isocalendar()
    return pd.DataFrame({"date": d.date.dt.strftime("%Y-%m-%d"), "year": d.date.dt.year, "month": d.date.dt.month,
                         "iso_week": iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2), "weekday": d.date.dt.weekday,
                         "is_weekend": d.date.dt.weekday.isin([4, 5]).astype(int),  # Friday-Saturday weekend
                         "month_start": d.date.dt.to_period("M").dt.start_time.dt.strftime("%Y-%m-%d")})


def build(db: Path = config.DB_PATH, synth: Path = config.SYNTH) -> tuple[dict[str, pd.DataFrame], dict]:
    t = load(synth)
    qc = quality_checks(t)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    w = t["work_orders"].copy()
    w["created_date"] = w.created_at.dt.strftime("%Y-%m-%d")
    for c in DATES:
        w[c] = w[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    w["first_time_fix"] = w.first_time_fix.map({True: 1, False: 0, "True": 1, "False": 0})
    w["waited_for_parts"] = w.waited_for_parts.astype(int)
    pu = t["parts_usage"].assign(stock_out=lambda x: x.stock_out.astype(int))
    with connect(db) as con:
        con.executescript((config.ROOT / "sql" / "01_schema.sql").read_text("utf-8"))
        for name, df in (("dim_building", t["buildings"]), ("dim_asset", t["assets"]), ("dim_technician", t["technicians"]),
                         ("dim_fault", t["faults"]), ("dim_part", t["parts"]), ("dim_date", dim_date(t["work_orders"])),
                         ("fact_work_order", w), ("fact_parts_usage", pu)):
            df.to_sql(name, con, if_exists="append", index=False)
        con.executescript((config.ROOT / "sql" / "02_views.sql").read_text("utf-8"))
        qc["checks"]["sqlite_foreign_keys"] = con.execute("PRAGMA foreign_key_check").fetchall() == []
    qc["all_passed"] = all(qc["checks"].values())
    return t, qc
