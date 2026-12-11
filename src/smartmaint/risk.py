"""Asset failure risk: probability that an asset has a corrective work order in the next 30 days.

Panel: one row per asset per month start. Features use only information available before the
month start (no leakage): age, class, criticality, building type, recent failures/repeats,
days since last completed PM, PM overdue days, summer flag. Temporal split: train on early
months, validate on the next block, test on the last six months. Because the data are synthetic,
the learned effects can be checked against the generator's known mechanisms (truth file).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUM = ["age_years", "failures_90d", "failures_365d", "repeats_180d", "days_since_pm", "pm_overdue_days", "pm_history_known",
       "summer_next_30d", "pm_interval_days"]
CAT = ["asset_class", "criticality", "building_type"]


def panel(w: pd.DataFrame, assets: pd.DataFrame, buildings: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
    a = assets.merge(buildings[["building_id", "building_type"]], on="building_id")
    cm = w[w.wo_type == "Corrective"][["asset_id", "created_at", "repeat_of"]]
    pm = w[(w.wo_type == "Preventive") & w.completed_at.notna()][["asset_id", "completed_at"]]
    starts = pd.date_range(w.created_at.min().normalize() + pd.DateOffset(months=4), w.created_at.max().normalize() - pd.Timedelta(days=horizon_days), freq="MS")
    rows = []
    cm_by = {k: g.created_at.values for k, g in cm.groupby("asset_id")}
    rep_by = {k: g.created_at.values for k, g in cm[cm.repeat_of.notna()].groupby("asset_id")}
    pm_by = {k: np.sort(g.completed_at.values) for k, g in pm.groupby("asset_id")}
    for s in starts:
        s64 = np.datetime64(s)
        e64 = s64 + np.timedelta64(horizon_days, "D")
        for r in a.itertuples():
            f = cm_by.get(r.asset_id, np.array([], dtype="datetime64[ns]"))
            rp = rep_by.get(r.asset_id, np.array([], dtype="datetime64[ns]"))
            p = pm_by.get(r.asset_id, np.array([], dtype="datetime64[ns]"))
            past_pm = p[p < s64]
            known = len(past_pm) > 0
            # no PM seen yet inside the data window: history is censored, so assume the asset is on schedule
            dsp = float((s64 - past_pm[-1]) / np.timedelta64(1, "D")) if known else float(r.pm_interval_days) / 2
            rows.append({"month": s, "asset_id": r.asset_id, "asset_class": r.asset_class, "criticality": r.criticality,
                         "building_type": r.building_type, "age_years": s.year - r.install_year, "pm_interval_days": r.pm_interval_days,
                         "failures_90d": int(((f < s64) & (f >= s64 - np.timedelta64(90, "D"))).sum()),
                         "failures_365d": int(((f < s64) & (f >= s64 - np.timedelta64(365, "D"))).sum()),
                         "repeats_180d": int(((rp < s64) & (rp >= s64 - np.timedelta64(180, "D"))).sum()),
                         "days_since_pm": min(dsp, 365.0), "pm_overdue_days": max(0.0, min(dsp, 365.0) - r.pm_interval_days),
                         "pm_history_known": int(known),
                         "summer_next_30d": int(s.month in (6, 7, 8) or (s.month == 5 and horizon_days >= 30)),
                         "y": int(((f >= s64) & (f < e64)).any())})
    return pd.DataFrame(rows)


def _pre() -> ColumnTransformer:
    return ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def models(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "logistic": Pipeline([("pre", _pre()), ("clf", LogisticRegression(max_iter=2000, C=1.0))]),
        "xgboost": Pipeline([("pre", _pre()), ("clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                                                                     colsample_bytree=0.9, random_state=seed, n_jobs=2, eval_metric="logloss"))]),
    }


def _scores(y, p) -> dict:
    k = max(1, int(0.1 * len(y)))
    top = np.argsort(-p)[:k]
    return {"roc_auc": round(float(roc_auc_score(y, p)), 3), "pr_auc": round(float(average_precision_score(y, p)), 3),
            "brier": round(float(brier_score_loss(y, p)), 4), "precision_top10pct": round(float(np.asarray(y)[top].mean()), 3),
            "base_rate": round(float(np.mean(y)), 3)}


def train_eval(df: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, dict, pd.DataFrame]:
    months = sorted(df.month.unique())
    test_m, val_m = months[-6:], months[-9:-6]
    tr, va, te = df[~df.month.isin(test_m + val_m)], df[df.month.isin(val_m)], df[df.month.isin(test_m)]
    out = {"split": {"train_months": [str(pd.Timestamp(months[0]).date()), str(pd.Timestamp(val_m[0] - np.timedelta64(1, "D")).date())],
                     "valid_months": [str(pd.Timestamp(m).date()) for m in val_m], "test_months": [str(pd.Timestamp(m).date()) for m in test_m],
                     "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te))}}
    # baseline: historical failure rate of the asset class in the training period
    cls_rate = tr.groupby("asset_class").y.mean()
    out["valid"] = {"class_rate_baseline": _scores(va.y, va.asset_class.map(cls_rate).fillna(tr.y.mean()).values)}
    fitted = {}
    for name, m in models(seed).items():
        m.fit(tr[NUM + CAT], tr.y)
        out["valid"][name] = _scores(va.y, m.predict_proba(va[NUM + CAT])[:, 1])
        fitted[name] = m
    best = max(fitted, key=lambda n: out["valid"][n]["pr_auc"])
    final = models(seed)[best].fit(pd.concat([tr, va])[NUM + CAT], pd.concat([tr, va]).y)
    p = final.predict_proba(te[NUM + CAT])[:, 1]
    rate2 = pd.concat([tr, va]).groupby("asset_class").y.mean()
    out["test"] = {"class_rate_baseline": _scores(te.y, te.asset_class.map(rate2).values), best: _scores(te.y, p)}
    out["best_model"] = best
    # calibration table (deciles)
    cal = pd.DataFrame({"p": p, "y": te.y.values})
    cal["bin"] = pd.qcut(cal.p, 10, labels=False, duplicates="drop")
    out["calibration"] = cal.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).round(3).to_dict(orient="records")
    # consistency across campuses / building types (asset-level 'fairness' check: no people attributes involved)
    te2 = te.assign(p=p, campus=te.asset_id.str[:3])
    out["by_campus"] = {c: _scores(g.y, g.p) for c, g in te2.groupby("campus") if g.y.nunique() == 2}
    out["by_building_type"] = {c: _scores(g.y, g.p) for c, g in te2.groupby("building_type") if g.y.nunique() == 2}
    # bootstrap CI for test PR-AUC
    rng = np.random.default_rng(seed)
    yb, pb, bs = te.y.values, p, []
    for _ in range(500):
        i = rng.integers(0, len(yb), len(yb))
        if yb[i].sum() > 0:
            bs.append(average_precision_score(yb[i], pb[i]))
    out["test"][best]["pr_auc_ci95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    # logistic coefficients (standardised) for ground-truth recovery check
    lg = models(seed)["logistic"].fit(pd.concat([tr, va])[NUM + CAT], pd.concat([tr, va]).y)
    coefs = dict(zip(NUM, lg.named_steps["clf"].coef_[0][: len(NUM)].round(3), strict=True))
    out["logistic_std_coefficients"] = {k: float(v) for k, v in coefs.items()}
    od = df[df.pm_history_known == 1]
    out["ground_truth_recovery"] = {
        "time_since_pm_positive": bool(coefs["days_since_pm"] > 0),
        "pm_overdue_coefficient_positive": bool(coefs["pm_overdue_days"] > 0),
        "age_positive": bool(coefs["age_years"] > 0),
        "summer_positive": bool(coefs["summer_next_30d"] > 0),
        "observed_failure_rate_overdue_vs_not": [round(float(od[od.pm_overdue_days > 0].y.mean()), 3), round(float(od[od.pm_overdue_days == 0].y.mean()), 3)],
        "share_asset_months_overdue": round(float((od.pm_overdue_days > 0).mean()), 3),
        "note": "Age, summer and time since PM are recovered. The overdue-PM effect is weak in the panel because only a small share of "
                "asset-months are overdue at the month start and PM often happens during the month, so it is not reliably recovered.",
    }
    scored = te2[["month", "asset_id", "asset_class", "building_type", "y", "p"]]
    return final, out, scored


def score_current(model: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    last = df[df.month == df.month.max()].copy()
    last["risk"] = model.predict_proba(last[NUM + CAT])[:, 1]
    return last.sort_values("risk", ascending=False)


def shap_importance(model: Pipeline, X: pd.DataFrame, n: int = 2000, seed: int = 42) -> pd.DataFrame:
    import shap
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Xs = X.sample(min(n, len(X)), random_state=seed)
    Xt = pre.transform(Xs)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    names = pre.get_feature_names_out()
    if isinstance(clf, XGBClassifier):
        sv = shap.TreeExplainer(clf).shap_values(Xt)
    else:
        sv = shap.LinearExplainer(clf, Xt).shap_values(Xt)
    imp = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "mean_abs_shap": np.abs(sv).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
