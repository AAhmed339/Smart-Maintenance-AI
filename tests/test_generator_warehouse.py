import json
import re

import pandas as pd

from smartmaint import config, generate


def test_generator_is_deterministic(tmp_path):
    a = generate.generate(seed=3, days=60)["work_orders"]
    b = generate.generate(seed=3, days=60)["work_orders"]
    pd.testing.assert_frame_equal(a, b)


def test_quality_checks_pass(small):
    assert small["qc"]["all_passed"], small["qc"]["checks"]
    w = small["tables"]["work_orders"]
    assert set(w.wo_type) == {"Corrective", "Preventive"}
    assert w.language.isin(["ar", "en"]).all()


def test_truth_file_written(small):
    truth = json.loads((small["dir"] / "generator_truth.json").read_text())
    assert truth["hazard"]["summer_hvac_multiplier"] > 1 and "technician_skill" in truth


def test_summer_raises_hvac_failures(small):
    w = small["w"]
    cm = w[(w.wo_type == "Corrective") & (w.specialty == "HVAC") & (w.repeat_of.isna())]
    per_day = cm.groupby(cm.created_at.dt.month).size() / cm.groupby(cm.created_at.dt.month).created_at.apply(lambda s: s.dt.date.nunique())
    summer = per_day[[m for m in (6, 7, 8, 9) if m in per_day.index]].mean()
    other = per_day[[m for m in per_day.index if m not in (6, 7, 8, 9)]].mean()
    assert summer > other


def test_repeats_point_to_same_asset(small):
    w = small["tables"]["work_orders"]
    rep = w.dropna(subset=["repeat_of"]).merge(w[["work_order_id", "asset_id"]], left_on="repeat_of", right_on="work_order_id", suffixes=("", "_o"))
    assert (rep.asset_id == rep.asset_id_o).all() and len(rep) > 0


def test_named_sql_queries_run(small):
    text = (config.ROOT / "sql" / "03_analysis.sql").read_text()
    for block in re.split(r"^-- name: ", text, flags=re.M)[1:]:
        name, q = block.split("\n", 1)
        df = pd.read_sql_query(q, small["con"])
        assert df is not None, name


def test_sla_view_matches_python(small):
    v = pd.read_sql_query("SELECT work_order_id, sla_resolution_met, resolution_h, sla_resolution_h FROM v_wo WHERE completed_at IS NOT NULL", small["con"])
    assert ((v.resolution_h <= v.sla_resolution_h).astype(int) == v.sla_resolution_met).all()
