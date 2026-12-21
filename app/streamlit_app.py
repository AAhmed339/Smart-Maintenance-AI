"""Smart Maintenance AI: executive and supervisor dashboards, asset risk, ticket triage, failure prediction, reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from i18n import t  # noqa: E402

from smartmaint import ai4i, config, kpis, nlp, warehouse  # noqa: E402

st.set_page_config(page_title="Smart Maintenance AI", page_icon="🛠️", layout="wide")

CHAR, AMBER, TEAL, RED, STEEL, PAPER = "#22272E", "#F2A900", "#0F8B8D", "#C8102E", "#6B7785", "#FFFFFF"
SEQ = [TEAL, AMBER, CHAR, "#7FB8B9", "#B07D00", STEEL, "#9BA6B2", RED]
SPEC_AR = {"HVAC": "تكييف وتبريد", "Electrical": "كهرباء", "Plumbing": "سباكة", "Elevators": "مصاعد", "Fire & Safety": "إطفاء وسلامة", "Civil": "أعمال مدنية"}


def css(rtl: bool) -> None:
    d, a = ("rtl", "right") if rtl else ("ltr", "left")
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{ font-family: {'Cairo' if rtl else "'IBM Plex Sans'"}, Cairo, sans-serif; }}
[data-testid="stMainBlockContainer"] {{ direction: {d}; text-align: {a}; padding-top: 3.4rem; max-width: 1280px; }}
.js-plotly-plot, [data-testid="stDataFrame"], [data-testid="stSlider"], [data-testid="stCode"], [data-testid="stDateInput"] {{ direction: ltr; }}
.hdr {{ background: {CHAR}; color: white; border-radius: 4px; overflow: hidden; margin-bottom: 10px; }}
.hdr .stripe {{ height: 10px; background: repeating-linear-gradient(45deg, {AMBER} 0 14px, {CHAR} 14px 28px); }}
.hdr .in {{ padding: 16px 22px; }}
.hdr h1 {{ color: white; font-size: 1.8rem; font-weight: 800; margin: 0; padding: 0; }}
.hdr p {{ color: #C9D1D9; margin: 4px 0 0 0; font-size: .95rem; }}
.demo {{ background: #FFF6D6; border: 1px dashed {AMBER}; color: #5A4500; padding: 6px 12px; border-radius: 4px; font-size: .82rem; margin-bottom: 8px; }}
div[role="radiogroup"] {{ gap: 4px; flex-wrap: wrap; }}
div[role="radiogroup"] > label {{ background: white; border: 1px solid #CDD3DA; border-radius: 2px; padding: 4px 12px; }}
div[role="radiogroup"] > label:has(input:checked) {{ background: {AMBER}; border-color: {AMBER}; }}
div[role="radiogroup"] > label:has(input:checked) p {{ color: {CHAR}; font-weight: 800; }}
.tile {{ background: {PAPER}; border-radius: 3px; padding: 10px 14px; border-{'right' if rtl else 'left'}: 5px solid {TEAL}; min-height: 92px; box-shadow: 0 1px 2px rgba(0,0,0,.08); }}
.tile.warn {{ border-color: {AMBER}; }} .tile.bad {{ border-color: {RED}; }}
.tile .l {{ color: {STEEL}; font-size: .78rem; }}
.tile .v {{ font-family: 'IBM Plex Mono', monospace; font-weight: 700; font-size: 1.55rem; color: {CHAR}; direction: ltr; unicode-bidi: isolate; }}
.tile .v.txt {{ font-family: inherit; font-size: 1.3rem; font-weight: 800; direction: inherit; }}
.tile .s {{ font-size: .75rem; color: {STEEL}; direction: ltr; unicode-bidi: isolate; }}
.sec {{ font-weight: 800; color: {CHAR}; margin: 14px 0 4px 0; font-size: 1.05rem; border-bottom: 2px solid {AMBER}; display: inline-block; padding-bottom: 2px; }}
.big {{ font-family: 'IBM Plex Mono', monospace; font-size: 2.4rem; font-weight: 700; }}
.footer {{ color: {STEEL}; font-size: .78rem; text-align: center; margin-top: 26px; border-top: 1px solid #CDD3DA; padding-top: 8px; }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def db() -> str:
    if not config.DB_PATH.exists():
        warehouse.build()
    return str(config.DB_PATH)


@st.cache_data
def sql(q: str) -> pd.DataFrame:
    with warehouse.connect(db(), readonly=True) as con:
        return pd.read_sql_query(q, con)


@st.cache_data
def wo() -> pd.DataFrame:
    with warehouse.connect(db(), readonly=True) as con:
        w = kpis.wo_frame(con)
    w["campus"] = w.building_id.str[:3]
    return w


@st.cache_data
def metrics() -> dict:
    p = config.REPORTS / "metrics.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


@st.cache_resource
def model(name: str):
    p = config.MODELS / name
    return joblib.load(p) if p.exists() else None


def style(fig: go.Figure, h: int = 340) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=24, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      font=dict(family="IBM Plex Sans, Cairo, sans-serif", color=CHAR), legend=dict(orientation="h", y=-0.2, title=None), colorway=SEQ)
    fig.update_xaxes(gridcolor="#E6E9ED", title=None)
    fig.update_yaxes(gridcolor="#E6E9ED", title=None)
    return fig


def tile(col, label, value, sub="", kind="", text=False):
    col.markdown(f'<div class="tile {kind}"><div class="l">{label}</div><div class="v{" txt" if text else ""}">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def sec(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def filters(ar: bool, w: pd.DataFrame) -> pd.DataFrame:
    c = st.columns(3)
    camp = c[0].selectbox(t("campus", ar), [t("all", ar), "RUH", "JED", "DMM"], key="f_campus")
    specs = sorted(w.specialty.unique())
    spec = c[1].selectbox(t("specialty", ar), [t("all", ar)] + specs, key="f_spec", format_func=lambda s: SPEC_AR.get(s, s) if ar else s)
    per = c[2].selectbox(t("period", ar), ["p90", "p30", "p365", "pall"], key="f_per", format_func=lambda k: t(k, ar))
    end = kpis.as_of(w)
    days = {"p30": 30, "p90": 90, "p365": 365}.get(per)
    f = w if days is None else w[w.created_at >= end - pd.Timedelta(days=days)]
    if camp != t("all", ar):
        f = f[f.campus == camp]
    if spec != t("all", ar):
        f = f[f.specialty == spec]
    return f


def page_exec(ar: bool) -> None:
    w = wo()
    f = filters(ar, w)
    k = kpis.summary(f, kpis.as_of(w))
    c = st.columns(5)
    tile(c[0], t("wos", ar), f"{k['work_orders']:,}", f"CM {k['corrective']:,} · PM {k['preventive']:,}")
    tile(c[1], t("mttr", ar), f"{k['mttr_h']:.1f}", f"resolution {k['mean_resolution_h']:.0f} h")
    tile(c[2], t("mtbf", ar), f"{k['mtbf_days']:.0f}")
    tile(c[3], t("sla_resp", ar), f"{k['sla_response_pct']:.0f}%", kind="warn" if k["sla_response_pct"] < 80 else "")
    tile(c[4], t("sla_res", ar), f"{k['sla_resolution_pct']:.0f}%", kind="warn" if k["sla_resolution_pct"] < 90 else "")
    c = st.columns(5)
    tile(c[0], t("pm_share", ar), f"{k['pm_share_pct']:.0f}%")
    tile(c[1], t("ftf", ar), f"{k['first_time_fix_pct']:.0f}%")
    tile(c[2], t("repeat", ar), f"{k['repeat_pct']:.0f}%", kind="warn" if k["repeat_pct"] > 10 else "")
    tile(c[3], t("cost", ar), f"{k['total_cost_sar']:,.0f}")
    tile(c[4], f"{t('open', ar)} / {t('overdue', ar)}", f"{k['open']} / {k['overdue']}", kind="bad" if k["overdue"] else "")
    a, b = st.columns([3, 2])
    with a:
        sec(t("monthly", ar))
        m = f.assign(month=f.created_at.dt.to_period("M").astype(str)).groupby(["month", "wo_type"]).size().reset_index(name="n")
        fig = px.bar(m, x="month", y="n", color="wo_type", color_discrete_map={"Corrective": AMBER, "Preventive": TEAL})
        fig.update_xaxes(type="category")
        st.plotly_chart(style(fig), use_container_width=True)
    with b:
        sec(t("sla_prio", ar))
        s = f.groupby("priority").agg(resp=("sla_response_met", "mean"), res=("sla_resolution_met", "mean")).reset_index()
        s = s.melt("priority", var_name="kind", value_name="pct")
        s["pct"] *= 100
        s["kind"] = s.kind.map({"resp": t("sla_resp", ar), "res": t("sla_res", ar)})
        fig = px.bar(s, x="priority", y="pct", color="kind", barmode="group", color_discrete_sequence=[CHAR, TEAL])
        fig.update_yaxes(ticksuffix="%", range=[0, 100])
        st.plotly_chart(style(fig), use_container_width=True)
    a, b = st.columns(2)
    with a:
        sec(t("cost_bld", ar))
        cb = f.groupby(["building_id", "wo_type"]).total_cost_sar.sum().reset_index()
        fig = px.bar(cb, y="building_id", x="total_cost_sar", color="wo_type", orientation="h", color_discrete_map={"Corrective": AMBER, "Preventive": TEAL})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(style(fig, 360), use_container_width=True)
    with b:
        sec(t("faults", ar))
        fa = f[f.wo_type == "Corrective"].merge(sql("SELECT fault_code, fault_category_ar FROM dim_fault"), on="fault_code")
        col = "fault_category_ar" if ar else "fault_category"
        top = fa[col].value_counts().head(10).reset_index()
        top.columns = ["fault", "n"]
        fig = px.bar(top, y="fault", x="n", orientation="h", color_discrete_sequence=[CHAR])
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(style(fig, 360), use_container_width=True)


def page_sup(ar: bool) -> None:
    w = wo()
    now = kpis.as_of(w)
    sec(t("queue", ar))
    q = w[w.completed_at.isna()].copy()
    q["age_h"] = ((now - q.created_at).dt.total_seconds() / 3600).round(1)
    q["overdue"] = q.age_h > q.sla_resolution_h
    q = q.sort_values(["overdue", "priority", "age_h"], ascending=[False, True, False])
    st.dataframe(q[["work_order_id", "priority", "status", "specialty", "building_id", "technician_id", "description", "age_h", "sla_resolution_h", "overdue"]]
                 .style.apply(lambda r: ["background-color: #FBE3E6" if r.overdue else "" for _ in r], axis=1)
                 .format({"age_h": "{:,.1f}", "sla_resolution_h": "{:.0f}"}),
                 hide_index=True, use_container_width=True, height=300)
    sec(t("tech", ar))
    sc = sql("SELECT * FROM v_technician_scorecard")
    cm = pd.DataFrame(metrics().get("technician_case_mix", []))
    if len(cm):
        sc = sc.merge(cm[["technician_id", "case_mix_ratio"]], on="technician_id", how="left")
    st.dataframe(sc.sort_values(["specialty", "ftf_rank_in_specialty"]), hide_index=True, use_container_width=True, height=320)
    st.caption(t("casemix", ar))
    sec(t("heat", ar))
    h = w[w.wo_type == "Corrective"].pivot_table(index="building_id", columns="specialty", values="work_order_id", aggfunc="count", fill_value=0)
    if ar:
        h.columns = [SPEC_AR.get(c, c) for c in h.columns]
    fig = px.imshow(h, color_continuous_scale=["#FFFFFF", "#FFE08A", AMBER, "#8A5D00"], text_auto=True, aspect="auto")
    st.plotly_chart(style(fig, 420), use_container_width=True)


def page_assets(ar: bool) -> None:
    rk = config.PROCESSED / "asset_risk_latest.csv"
    a, b = st.columns([3, 2])
    with a:
        sec(t("risk_top", ar))
        if rk.exists():
            r = pd.read_csv(rk).head(20)
            r["risk"] = (r.risk * 100).round(1)
            st.dataframe(r.drop(columns=["month"]).style.background_gradient(subset=["risk"], cmap="YlOrRd"), hide_index=True, use_container_width=True, height=420)
            ar_m = metrics().get("asset_risk", {})
            te = ar_m.get("test", {})
            best = ar_m.get("best_model", "")
            if best in te:
                st.caption(f"Model: {best} · test PR-AUC {te[best]['pr_auc']} (baseline {te['class_rate_baseline']['pr_auc']}) · "
                           f"precision in top 10% {te[best]['precision_top10pct']} vs base rate {te[best]['base_rate']}")
    with b:
        sec(t("mtbf_cls", ar))
        m = sql(dict_query("mtbf_by_asset_class"))
        fig = px.bar(m, y="asset_class", x="mtbf_days", orientation="h", color_discrete_sequence=[TEAL])
        fig.update_yaxes(categoryorder="total descending")
        st.plotly_chart(style(fig, 420), use_container_width=True)
    a, b = st.columns(2)
    with a:
        sec(t("parts", ar))
        p = sql(dict_query("spare_parts_consumption")).head(12)
        fig = go.Figure()
        fig.add_bar(y=p.part_name, x=p.cost_sar, orientation="h", marker_color=CHAR, name="SAR")
        fig.add_scatter(y=p.part_name, x=p.stock_out_pct * p.cost_sar.max() / 100, mode="markers", marker=dict(color=RED, size=10), name="stock-out % (scaled)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 400), use_container_width=True)
    with b:
        sec(t("repeat_assets", ar))
        st.dataframe(sql(dict_query("repeat_faults_top_assets")), hide_index=True, use_container_width=True, height=400)


def page_triage(ar: bool) -> None:
    m = model("ticket_classifier.joblib")
    ex = "المكيف ما يبرد في مكتب 305 والحرارة عالية" if ar else "AC not cooling in office 305, very hot"
    text = st.text_area(t("ticket_in", ar), ex, key="ticket", height=90)
    if m is not None and text.strip():
        top = nlp.predict(m, text)
        cat, p = top[0]
        spec = nlp.CATEGORY_SPECIALTY.get(cat, "?")
        c = st.columns(3)
        cat_ar = sql("SELECT fault_category, fault_category_ar FROM dim_fault").set_index("fault_category").fault_category_ar.to_dict()
        tile(c[0], "Fault category" if not ar else "نوع العطل", cat_ar.get(cat, cat) if ar else cat, text=True)
        tile(c[1], t("route_to", ar), SPEC_AR.get(spec, spec) if ar else spec, text=True)
        tile(c[2], t("conf", ar), f"{p:.0%}", t("auto", ar) if p >= 0.5 else t("manual", ar), "" if p >= 0.5 else "warn")
        st.plotly_chart(style(px.bar(pd.DataFrame(top, columns=["category", "p"]), x="p", y="category", orientation="h",
                                     color_discrete_sequence=[TEAL]), 200), use_container_width=True)
    mt = metrics().get("ticket_classifier", {})
    if mt:
        sec("Evaluation" if not ar else "التقييم")
        rows = [{"model": k, **v} for k, v in mt["test"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Temporal split: train ≤ {mt['split']['train_until']} ({mt['split']['n_train']}), test {mt['split']['n_test']} · "
                   f"routing accuracy {mt['routing_specialty_accuracy']} · auto-route coverage {mt['auto_route_at_confidence_0.5']['coverage']} "
                   f"with accuracy {mt['auto_route_at_confidence_0.5']['accuracy_when_auto']} · {mt['caveat']}")


def page_fail(ar: bool) -> None:
    bundle = model("ai4i_failure.joblib")
    sec(t("sensors", ar))
    c = st.columns(3)
    typ = c[0].selectbox("Product type", ["L", "M", "H"], key="ty")
    air = c[0].slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1, key="air")
    proc = c[1].slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1, key="proc")
    rpm = c[1].slider("Rotational speed [rpm]", 1150, 2900, 1500, 10, key="rpm")
    tq = c[2].slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.5, key="tq")
    wear = c[2].slider("Tool wear [min]", 0, 255, 100, 1, key="wear")
    if bundle:
        x = pd.DataFrame([{"type": typ, "air_temp_k": air, "process_temp_k": proc, "rpm": rpm, "torque_nm": tq, "tool_wear_min": wear}])
        x["temp_diff_k"], x["power_w"], x["wear_x_torque"] = proc - air, tq * rpm * 2 * 3.141592653589793 / 60, wear * tq
        p = float(bundle["model"].predict_proba(x)[0, 1])
        thr = bundle["threshold"]
        a, b = st.columns([1, 2])
        a.markdown(f'<div class="tile {"bad" if p >= thr else ""}"><div class="l">{t("fail_prob", ar)}</div><div class="big">{p:.0%}</div>'
                   f'<div class="s">{t("alert", ar) if p >= thr else t("ok", ar)} · threshold {thr:.2f}</div></div>', unsafe_allow_html=True)
        b.caption("Threshold chosen on cross-validated predictions to minimise cost, assuming a missed failure costs 10× a false alarm. "
                  "Power W = torque × rpm × 2π/60 (failure modes in the data depend on power, heat dissipation and wear × torque).")
    m = metrics().get("ai4i_failure", {})
    if m:
        sec(t("cm_title", ar))
        cm = ai4i.confusion_counts(m)
        best, cost = m["test"][m["best_model"]], m["cost_assumption"]
        a, b = st.columns([1, 1])
        with a:
            fig = go.Figure(go.Heatmap(
                z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], x=[t("cm_pred_ok", ar), t("cm_pred_fail", ar)], y=[t("cm_true_ok", ar), t("cm_true_fail", ar)],
                text=[[f"{cm['tn']:,}", f"{cm['fp']:,}"], [f"{cm['fn']:,}", f"{cm['tp']:,}"]], texttemplate="%{text}", textfont={"size": 20},
                colorscale=[[0, "#FFFFFF"], [0.02, "#FFE08A"], [1, AMBER]], showscale=False, hoverinfo="skip"))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style(fig, 300), use_container_width=True, config={"displayModeBar": False})
        with b:
            st.markdown(t("cm_text", ar).format(n=m["split"]["test"], pos=m["split"]["test_failures"], tp=cm["tp"], fn=cm["fn"], fp=cm["fp"],
                                                 thr=m["threshold"], miss=cost["missed_failure"], fa=cost["false_alarm"],
                                                 cost=cm["fn"] * cost["missed_failure"] + cm["fp"] * cost["false_alarm"],
                                                 p=best["precision"], r=best["recall"]))
        sec(t("model_cmp", ar))
        st.dataframe(pd.DataFrame(m["test"]).T.drop(columns=["pr_auc_ci95"], errors="ignore"), use_container_width=True)
        a, b = st.columns(2)
        with a:
            fig = config.FIGURES / "ai4i_shap_summary.png"
            if fig.exists():
                st.image(str(fig))
        with b:
            st.markdown("**Subgroups by product type**" if not ar else "**حسب نوع المنتج**")
            st.dataframe(pd.DataFrame(m["subgroups_by_product_type"]).T[["n", "failures", "recall", "precision", "false_positive_rate"]], use_container_width=True)
            st.markdown("**Recall by failure mode**" if not ar else "**الاكتشاف حسب نوع العطل**")
            st.dataframe(pd.DataFrame(m["recall_by_failure_mode"]).T, use_container_width=True)


def page_reports(ar: bool) -> None:
    w = wo()
    c = st.columns(2)
    kind = c[0].radio(t("report_type", ar), ["D", "W", "M"], horizontal=True, key="rk",
                      format_func=lambda k: {"D": t("daily", ar), "W": t("weekly", ar), "M": t("monthly_r", ar)}[k])
    end = c[1].date_input(t("end_date", ar), kpis.as_of(w).date(), min_value=(w.created_at.min() + pd.Timedelta(days=40)).date(),
                          max_value=kpis.as_of(w).date(), key="rend")
    end_ts = pd.Timestamp(end)
    if kind == "M":
        end_ts = end_ts.replace(day=1) if end_ts.day != 1 else end_ts
    r = kpis.period_report(w, kind, end_ts)
    md = kpis.report_markdown(r)
    st.download_button(t("download", ar), md, file_name=f"maintenance_{kind}_{r['start']}.md", mime="text/markdown", key="dl")
    st.markdown(md)


def page_data(ar: bool) -> None:
    m = metrics()
    st.markdown(
        "**Facility work orders are synthetic.** A seeded simulator (`src/smartmaint/generate.py`) creates 10 buildings in 3 campuses, "
        "about 600 assets, 33 technicians and two years of corrective and preventive work orders. Failures follow a daily hazard "
        "that rises with asset age, overdue preventive maintenance and summer heat (HVAC). The rules and parameters are in "
        "`data/synthetic/generator_truth.json`, so model findings can be checked against a known truth. "
        "**Failure prediction** uses the public UCI AI4I 2020 dataset (CC BY 4.0).")
    sec(t("quality", ar))
    dq = m.get("data_quality", {})
    st.dataframe(pd.DataFrame([{"check": k, "passed": v} for k, v in dq.get("checks", {}).items()]), hide_index=True, use_container_width=True)
    rec = m.get("asset_risk", {}).get("ground_truth_recovery")
    if rec:
        st.markdown("**Ground-truth recovery (risk model)**")
        st.json(rec, expanded=False)
    sec(t("sql", ar))
    qs = named_queries()
    name = st.selectbox("Query", list(qs), key="sqlq")
    st.code(qs[name].strip(), language="sql")
    st.dataframe(sql(qs[name]), hide_index=True, use_container_width=True)


@st.cache_data
def named_queries() -> dict[str, str]:
    import re
    text = (ROOT / "sql" / "03_analysis.sql").read_text("utf-8")
    return {b.split("\n", 1)[0].strip(): b.split("\n", 1)[1] for b in re.split(r"^-- name: ", text, flags=re.M)[1:]}


def dict_query(name: str) -> str:
    return named_queries()[name]


PAGES = [("nav_exec", page_exec), ("nav_sup", page_sup), ("nav_assets", page_assets), ("nav_triage", page_triage),
         ("nav_fail", page_fail), ("nav_reports", page_reports), ("nav_data", page_data)]


def main() -> None:
    if "ar" not in st.session_state:
        st.session_state.ar = st.query_params.get("lang", "en") == "ar"
    ar = st.session_state.ar
    css(ar)
    top = st.columns([6, 1])
    if top[1].button(t("lang", ar), key="langbtn", use_container_width=True):
        st.session_state.ar = not ar
        st.rerun()
    st.markdown(f'<div class="hdr"><div class="stripe"></div><div class="in"><h1>{t("title", ar)}</h1><p>{t("subtitle", ar)}</p></div></div>'
                f'<div class="demo">{t("synthetic", ar)}</div>', unsafe_allow_html=True)
    labels = [t(k, ar) for k, _ in PAGES]
    choice = st.radio("nav", labels, horizontal=True, key="nav", label_visibility="collapsed")
    dict(zip(labels, [f for _, f in PAGES], strict=True))[choice](ar)
    st.markdown(f'<div class="footer">{t("footer", ar)}</div>', unsafe_allow_html=True)


main()
