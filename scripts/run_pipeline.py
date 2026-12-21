"""End-to-end pipeline: synthetic data -> warehouse -> KPIs and reports -> models -> metrics, figures, exports.

Usage: python scripts/run_pipeline.py [--regen]   (--regen rebuilds the synthetic data from the seed)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from smartmaint import ai4i, config, generate, kpis, nlp, risk, warehouse  # noqa: E402

CHAR, AMBER, TEAL = "#22272E", "#F2A900", "#0F8B8D"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    args = ap.parse_args()
    if args.regen or not (config.SYNTH / "work_orders.csv").exists():
        generate.write()
    t, qc = warehouse.build()
    con = sqlite3.connect(config.DB_PATH)
    w = kpis.wo_frame(con)
    config.MODELS.mkdir(exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    # KPIs and periodic reports
    headline = kpis.summary(w)
    rep_dir = config.REPORTS / "periodic"
    rep_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for f, name in (("D", "daily"), ("W", "weekly"), ("M", "monthly")):
        r = kpis.period_report(w, f)
        reports[name] = {"start": r["start"], "end_exclusive": r["end_exclusive"], "kpis": r["kpis"]}
        (rep_dir / f"{name}_report.md").write_text(kpis.report_markdown(r), encoding="utf-8")
    casemix = kpis.technician_case_mix(w)

    # NLP ticket classifier
    nlp_model, nlp_metrics, _ = nlp.train_eval(w)
    joblib.dump(nlp_model, config.MODELS / "ticket_classifier.joblib", compress=3)

    # Asset risk
    a, b = pd.read_sql("SELECT * FROM dim_asset", con), pd.read_sql("SELECT * FROM dim_building", con)
    panel = risk.panel(w, a, b)
    risk_model, risk_metrics, _ = risk.train_eval(panel)
    risk_metrics["shap_top"] = risk.shap_importance(risk_model, panel[risk.NUM + risk.CAT]).head(12).round(4).to_dict(orient="records")
    joblib.dump(risk_model, config.MODELS / "asset_risk.joblib", compress=3)
    current = risk.score_current(risk_model, panel)
    current[["month", "asset_id", "asset_class", "building_type", "risk", "failures_90d", "days_since_pm", "pm_overdue_days"]].to_csv(
        config.PROCESSED / "asset_risk_latest.csv", index=False)

    # AI4I failure prediction (public data)
    f_model, f_metrics, f_test = ai4i.train_eval()
    joblib.dump({"model": f_model, "threshold": f_metrics["threshold"]}, config.MODELS / "ai4i_failure.joblib", compress=3)
    d = ai4i.load()
    imp, sv, Xt = ai4i.shap_values(f_model, d.drop(columns=["failure", "UDI", "Product ID", *ai4i.MODES]))
    f_metrics["shap_importance"] = imp.round(4).to_dict(orient="records")
    import shap
    plt.figure()
    shap.summary_plot(sv, Xt, show=False, max_display=10, plot_size=(7, 4.5))
    plt.title("AI4I failure model: SHAP summary")
    plt.tight_layout(); plt.savefig(config.FIGURES / "ai4i_shap_summary.png", dpi=150); plt.close("all")

    # Figures
    m = w.assign(month=w.created_at.dt.to_period("M").astype(str)).groupby(["month", "wo_type"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    m.plot(ax=ax, color={"Corrective": AMBER, "Preventive": TEAL}, lw=2.5)
    ax.set_title("Work orders per month (synthetic)"); ax.set_xlabel(""); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "work_orders_monthly.png", dpi=150); plt.close(fig)

    # Power BI exports
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("dim_building", "dim_asset", "dim_technician", "dim_fault", "dim_part", "dim_date", "fact_parts_usage"):
        pd.read_sql(f"SELECT * FROM {name}", con).to_csv(config.EXPORT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.read_sql("SELECT * FROM v_wo", con).to_csv(config.EXPORT_DIR / "fact_work_order.csv", index=False, encoding="utf-8-sig")
    current.to_csv(config.EXPORT_DIR / "asset_risk_latest.csv", index=False)
    con.close()

    metrics = {"data_quality": qc, "kpis": headline, "reports": reports,
               "technician_case_mix": casemix.to_dict(orient="records"),
               "ticket_classifier": nlp_metrics, "asset_risk": risk_metrics, "ai4i_failure": f_metrics}
    (config.REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"quality_passed": qc["all_passed"], "work_orders": headline["work_orders"],
                      "nlp_test_macro_f1": nlp_metrics["test"]["tfidf_char_lr"]["macro_f1"],
                      "risk_test": risk_metrics["test"], "ai4i_best": f_metrics["best_model"],
                      "ai4i_test": f_metrics["test"][f_metrics["best_model"]]}, indent=1, default=str))
    return 0 if qc["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
