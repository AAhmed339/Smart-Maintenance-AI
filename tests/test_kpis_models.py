import numpy as np
import pandas as pd
import pytest

from smartmaint import ai4i, kpis, nlp, risk


def _w(rows):
    w = pd.DataFrame(rows)
    for c in ("created_at", "responded_at", "completed_at"):
        w[c] = pd.to_datetime(w[c])
    w["response_h"] = (w.responded_at - w.created_at).dt.total_seconds() / 3600
    w["resolution_h"] = (w.completed_at - w.created_at).dt.total_seconds() / 3600
    w["repair_h"] = (w.completed_at - w.responded_at).dt.total_seconds() / 3600
    w["sla_response_met"] = (w.response_h <= w.sla_response_h).astype(float).where(w.responded_at.notna())
    w["sla_resolution_met"] = (w.resolution_h <= w.sla_resolution_h).astype(float).where(w.completed_at.notna())
    return w


def test_summary_kpis_by_hand():
    base = {"asset_id": "A1", "wo_type": "Corrective", "sla_response_h": 4, "sla_resolution_h": 24, "first_time_fix": 1,
            "is_repeat": 0, "total_cost_sar": 100, "waited_for_parts": 0, "status": "Closed", "work_order_id": "x"}
    w = _w([base | {"created_at": "2026-01-01 08:00", "responded_at": "2026-01-01 10:00", "completed_at": "2026-01-01 14:00"},
            base | {"created_at": "2026-01-02 08:00", "responded_at": "2026-01-02 14:00", "completed_at": "2026-01-03 12:00", "is_repeat": 1},
            base | {"created_at": "2026-01-05 08:00", "responded_at": None, "completed_at": None, "status": "Open"}])
    k = kpis.summary(w, pd.Timestamp("2026-01-07"))
    assert k["mttr_h"] == pytest.approx((4 + 22) / 2)
    assert k["sla_response_pct"] == 50.0 and k["sla_resolution_pct"] == 50.0
    assert k["open"] == 1 and k["overdue"] == 1
    assert k["repeat_pct"] == pytest.approx(33.3)


def test_period_reports(small):
    for f in "DWM":
        r = kpis.period_report(small["w"], f)
        md = kpis.report_markdown(r)
        assert md.startswith("#") and "Synthetic data" in md


def test_case_mix(small):
    cm = kpis.technician_case_mix(small["w"])
    assert cm.case_mix_ratio.between(0.2, 5).all()


def test_text_normalisation_and_keywords():
    assert nlp.normalise("الإضاءة  لا تعمل 305") == "الاضاءه لا تعمل"
    assert nlp.keyword_predict(["lift stuck between floors"], "x") == ["Elevator stuck"]
    assert nlp.keyword_predict(["qwerty"], "fallback") == ["fallback"]


def test_ticket_model_learns(small):
    cm = small["w"][small["w"].wo_type == "Corrective"]
    m = nlp.pipeline().fit(cm.description, cm.fault_category)
    assert nlp.predict(m, "AC not cooling in room 201")[0][0] == "No cooling"
    assert nlp.predict(m, "تسريب في الماسورة تحت المغسلة")[0][0] in ("Pipe leak", "Water leak")


def test_risk_panel_has_no_future_information(small):
    a = pd.read_sql("SELECT * FROM dim_asset", small["con"])
    b = pd.read_sql("SELECT * FROM dim_building", small["con"])
    p = risk.panel(small["w"], a, b)
    row = p[(p.y == 1)].iloc[0]
    w = small["w"]
    past = w[(w.asset_id == row.asset_id) & (w.wo_type == "Corrective") & (w.created_at < row.month)]
    recent = past[past.created_at >= row.month - pd.Timedelta(days=90)]
    assert row.failures_90d == len(recent)
    assert set(risk.NUM + risk.CAT) <= set(p.columns) and "y" not in risk.NUM


def test_ai4i_data_and_leakage_guard():
    d = ai4i.load()
    q = ai4i.quality(d)
    assert q["rows"] == 10000 and q["missing"] == 0 and 0.03 < q["failure_rate"] < 0.04
    X = d.drop(columns=["failure", "UDI", "Product ID", *ai4i.MODES])
    assert not set(ai4i.MODES) & set(X.columns)
    assert np.allclose(d.power_w, d.torque_nm * d.rpm * 2 * np.pi / 60)


def test_confusion_counts_match_saved_metrics():
    import json

    from smartmaint import ai4i, config
    m = json.loads((config.REPORTS / "metrics.json").read_text("utf-8"))["ai4i_failure"]
    cm = ai4i.confusion_counts(m)
    best, cost = m["test"][m["best_model"]], m["cost_assumption"]
    assert sum(cm.values()) == m["split"]["test"]
    assert round(cm["tp"] / (cm["tp"] + cm["fp"]), 3) == best["precision"]
    assert round(cm["tp"] / (cm["tp"] + cm["fn"]), 3) == best["recall"]
    assert cm["fn"] * cost["missed_failure"] + cm["fp"] * cost["false_alarm"] == best["cost"]
