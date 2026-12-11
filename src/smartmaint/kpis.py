"""Maintenance KPIs (MTTR, MTBF, SLA, backlog, PM compliance, repeat rate, cost) and periodic reports."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd


def wo_frame(con: sqlite3.Connection) -> pd.DataFrame:
    w = pd.read_sql_query("SELECT * FROM v_wo", con)
    for c in ("created_at", "responded_at", "completed_at", "closed_at"):
        w[c] = pd.to_datetime(w[c])
    return w


def as_of(w: pd.DataFrame) -> pd.Timestamp:
    return w.created_at.max().normalize() + pd.Timedelta(days=1)


def summary(w: pd.DataFrame, now: pd.Timestamp | None = None) -> dict:
    """Headline KPIs over the rows given (filter `w` first for a period, building, etc.)."""
    now = now or as_of(w)
    cm = w[w.wo_type == "Corrective"]
    pm = w[w.wo_type == "Preventive"]
    open_ = w[w.completed_at.isna() | (w.completed_at > now)]
    age_h = (now - open_.created_at).dt.total_seconds() / 3600
    overdue = open_[age_h > open_.sla_resolution_h]
    assets = w.asset_id.nunique() or 1
    span_days = max(1.0, (w.created_at.max() - w.created_at.min()).total_seconds() / 86400)
    pm_done = pm.dropna(subset=["completed_at"])
    return {
        "work_orders": int(len(w)), "corrective": int(len(cm)), "preventive": int(len(pm)),
        "open": int(len(open_)), "overdue": int(len(overdue)), "closed": int((w.status == "Closed").sum()),
        "mttr_h": round(float(cm.repair_h.mean()), 2),
        "mean_resolution_h": round(float(cm.resolution_h.mean()), 2),
        "median_response_h": round(float(cm.response_h.median()), 2),
        "mtbf_days": round(float(assets * span_days / max(1, len(cm))), 1),
        "sla_response_pct": round(100 * float(cm.sla_response_met.mean()), 1),
        "sla_resolution_pct": round(100 * float(w.sla_resolution_met.mean()), 1),
        "pm_on_time_pct": round(100 * float((pm_done.response_h <= 7 * 24).mean()), 1) if len(pm_done) else None,
        "pm_share_pct": round(100 * len(pm) / max(1, len(w)), 1),
        "first_time_fix_pct": round(100 * float(cm.first_time_fix.mean()), 1),
        "repeat_pct": round(100 * float(cm.is_repeat.mean()), 1),
        "total_cost_sar": round(float(w.total_cost_sar.sum())),
        "corrective_cost_sar": round(float(cm.total_cost_sar.sum())),
        "parts_wait_pct": round(100 * float(cm.waited_for_parts.mean()), 1),
    }


def period_report(w: pd.DataFrame, freq: str, end: pd.Timestamp | None = None) -> dict:
    """Daily (D), weekly (W) or monthly (M) report for the period ending at `end` (exclusive), with the previous period for comparison."""
    end = (end or as_of(w)).normalize()
    length = {"D": pd.Timedelta(days=1), "W": pd.Timedelta(days=7)}.get(freq)
    start = end - length if length is not None else (end - pd.Timedelta(days=1)).replace(day=1)
    prev_start = start - length if length is not None else (start - pd.Timedelta(days=1)).replace(day=1)
    cur, prev = w[(w.created_at >= start) & (w.created_at < end)], w[(w.created_at >= prev_start) & (w.created_at < start)]
    k_cur, k_prev = summary(cur, end), summary(prev, start)
    by_spec = cur.groupby("specialty").agg(tickets=("work_order_id", "size"), mttr_h=("repair_h", "mean"),
                                           sla_pct=("sla_resolution_met", "mean")).round(2).reset_index()
    by_spec["sla_pct"] = (by_spec.sla_pct * 100).round(1)
    top_faults = cur[cur.wo_type == "Corrective"].fault_category.value_counts().head(5).to_dict()
    snapshot = w[(w.created_at < end) & (w.completed_at.isna() | (w.completed_at >= end))]
    late = snapshot[(end - snapshot.created_at).dt.total_seconds() / 3600 > snapshot.sla_resolution_h]
    return {"freq": freq, "start": str(start.date()), "end_exclusive": str(end.date()), "kpis": k_cur, "previous": k_prev,
            "by_specialty": by_spec.to_dict(orient="records"), "top_faults": top_faults,
            "backlog_at_end": int(len(snapshot)), "overdue_at_end": late[["work_order_id", "priority", "specialty", "building_id",
                                                                         "created_at"]].astype(str).to_dict(orient="records")}


def report_markdown(r: dict) -> str:
    name = {"D": "Daily", "W": "Weekly", "M": "Monthly"}[r["freq"]]
    k, p = r["kpis"], r["previous"]

    def delta(key, fmt="{:+.1f}"):
        a, b = k.get(key), p.get(key)
        return "" if a is None or b is None or (isinstance(b, float) and np.isnan(b)) else fmt.format(a - b)

    lines = [f"# {name} maintenance report: {r['start']} to {r['end_exclusive']} (exclusive)", "",
             "| KPI | Value | Change vs previous |", "|---|---|---|"]
    for key, label in (("work_orders", "Work orders"), ("corrective", "Corrective"), ("preventive", "Preventive"),
                       ("mttr_h", "MTTR (h)"), ("sla_response_pct", "SLA response met %"), ("sla_resolution_pct", "SLA resolution met %"),
                       ("first_time_fix_pct", "First-time fix %"), ("repeat_pct", "Repeat faults %"), ("total_cost_sar", "Cost (SAR)")):
        lines.append(f"| {label} | {k.get(key)} | {delta(key, '{:+,.0f}' if key in ('work_orders', 'corrective', 'preventive', 'total_cost_sar') else '{:+.1f}')} |")
    lines += ["", f"Backlog at end of period: **{r['backlog_at_end']}** open work orders, **{len(r['overdue_at_end'])}** past SLA.", "",
              "## By specialty", "", "| Specialty | Tickets | MTTR (h) | SLA % |", "|---|---|---|---|"]
    lines += [f"| {s['specialty']} | {s['tickets']} | {s['mttr_h']} | {s['sla_pct']} |" for s in r["by_specialty"]]
    lines += ["", "## Top fault types", ""] + [f"- {f}: {n}" for f, n in r["top_faults"].items()]
    if r["overdue_at_end"]:
        lines += ["", "## Overdue work orders", "", "| Work order | Priority | Specialty | Building | Created |", "|---|---|---|---|---|"]
        lines += [f"| {o['work_order_id']} | {o['priority']} | {o['specialty']} | {o['building_id']} | {o['created_at'][:16]} |" for o in r["overdue_at_end"][:25]]
    lines += ["", "_Synthetic data generated for demonstration; see data/README.md._"]
    return "\n".join(lines)


def technician_case_mix(w: pd.DataFrame) -> pd.DataFrame:
    """Observed vs expected repair time per technician, where expected uses the median repair time of each fault type.
    A ratio below 1 means faster than the fault-mix would predict; this avoids penalising technicians who get harder jobs."""
    cm = w[(w.wo_type == "Corrective") & w.repair_h.notna()].copy()
    cm["expected_h"] = cm.groupby("fault_code").repair_h.transform("median")
    g = cm.groupby("technician_id").agg(jobs=("work_order_id", "size"), observed_h=("repair_h", "median"),
                                        expected_h=("expected_h", "median"), ftf=("first_time_fix", "mean"),
                                        sla=("sla_resolution_met", "mean"))
    g["case_mix_ratio"] = (cm.groupby("technician_id").apply(lambda d: (d.repair_h / d.expected_h).median(), include_groups=False)).round(2)
    return g.round(3).reset_index()
