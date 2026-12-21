"""Machine-failure prediction on the public UCI AI4I 2020 Predictive Maintenance dataset
(10,000 records, CC BY 4.0, DOI 10.24432/C5HS5C; itself a synthetic dataset that reflects real
predictive-maintenance data, as stated by its authors).

Leakage control: the failure-mode flags (TWF, HDF, PWF, OSF, RNF) define the target and are
removed from the features; UDI and Product ID are identifiers and are dropped.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config

MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
BASE_NUM = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
ENG_NUM = ["temp_diff_k", "power_w", "wear_x_torque"]
COST_FN, COST_FP = 10.0, 1.0  # a missed failure is assumed 10x as costly as a false alarm (stated assumption)


def download(dest=config.AI4I_FILE) -> None:
    if dest.exists():
        return
    req = urllib.request.Request(config.AI4I_URL, headers={"User-Agent": "Smart-Maintenance-AI (research)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    data = z.read("ai4i2020.csv")
    if hashlib.sha256(data).hexdigest() != config.AI4I_SHA256:
        raise ValueError("AI4I file checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def load() -> pd.DataFrame:
    download()
    d = pd.read_csv(config.AI4I_FILE, encoding="utf-8-sig")
    d = d.rename(columns={"Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k", "Rotational speed [rpm]": "rpm",
                          "Torque [Nm]": "torque_nm", "Tool wear [min]": "tool_wear_min", "Machine failure": "failure", "Type": "type"})
    d["temp_diff_k"] = d.process_temp_k - d.air_temp_k
    d["power_w"] = d.torque_nm * d.rpm * 2 * np.pi / 60
    d["wear_x_torque"] = d.tool_wear_min * d.torque_nm
    return d


def quality(d: pd.DataFrame) -> dict:
    return {"rows": int(len(d)), "duplicates": int(d.duplicated(subset=["UDI"]).sum()), "missing": int(d.isna().sum().sum()),
            "failure_rate": round(float(d.failure.mean()), 4),
            "failures_without_mode": int(((d.failure == 1) & (d[MODES].sum(axis=1) == 0)).sum()),
            "mode_flags_without_failure": int(((d.failure == 0) & (d[MODES].sum(axis=1) > 0)).sum()),
            "type_share": d.type.value_counts(normalize=True).round(3).to_dict()}


def _pipe(clf, num) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), ["type"])])
    return Pipeline([("pre", pre), ("clf", clf)])


def candidates(seed: int, pos_weight: float) -> dict:
    return {
        "dummy_prior": (_pipe(DummyClassifier(strategy="prior"), BASE_NUM), {}),
        "logistic_raw": (_pipe(LogisticRegression(max_iter=3000, class_weight="balanced"), BASE_NUM), {"clf__C": [0.1, 1, 10]}),
        "logistic_eng": (_pipe(LogisticRegression(max_iter=3000, class_weight="balanced"), BASE_NUM + ENG_NUM), {"clf__C": [0.1, 1, 10]}),
        "random_forest": (_pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=2), BASE_NUM + ENG_NUM),
                          {"clf__min_samples_leaf": [1, 5], "clf__max_features": ["sqrt", 0.6]}),
        "xgboost": (_pipe(XGBClassifier(n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, scale_pos_weight=pos_weight,
                                        random_state=seed, n_jobs=2, eval_metric="aucpr"), BASE_NUM + ENG_NUM),
                    {"clf__max_depth": [3, 5], "clf__min_child_weight": [1, 5]}),
    }


def _cost_threshold(y, p) -> float:
    grid = np.linspace(0.02, 0.98, 97)
    costs = [COST_FN * ((p < t) & (y == 1)).sum() + COST_FP * ((p >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def _metrics(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    return {"pr_auc": round(float(average_precision_score(y, p)), 3), "roc_auc": round(float(roc_auc_score(y, p)), 3),
            "precision": round(float(precision_score(y, yhat, zero_division=0)), 3), "recall": round(float(recall_score(y, yhat)), 3),
            "f1": round(float(f1_score(y, yhat)), 3), "false_positive_rate": round(fp / max(1, fp + tn), 4),
            "cost": float(COST_FN * ((yhat == 0) & (y == 1)).sum() + COST_FP * fp)}


def train_eval(seed: int = config.SEED) -> tuple[Pipeline, dict, pd.DataFrame]:
    d = load()
    X, y = d.drop(columns=["failure", "UDI", "Product ID", *MODES]), d.failure.values
    Xtr, Xte, ytr, yte, dtr, dte = train_test_split(X, y, d, test_size=0.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    pos_w = float((ytr == 0).sum() / (ytr == 1).sum())
    res, fitted = {}, {}
    for name, (pipe, grid) in candidates(seed, pos_w).items():
        gs = GridSearchCV(pipe, grid or {"clf__strategy": ["prior"]}, scoring="average_precision", cv=cv, n_jobs=1).fit(Xtr, ytr)
        oof = cross_val_predict(gs.best_estimator_, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        res[name] = {"cv_pr_auc": round(float(gs.best_score_), 3), "best_params": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in gs.best_params_.items()},
                     "oof_threshold": _cost_threshold(ytr, oof)}
        fitted[name] = gs.best_estimator_
    best = max((n for n in res if n != "dummy_prior"), key=lambda n: res[n]["cv_pr_auc"])
    thr = res[best]["oof_threshold"]
    p = fitted[best].predict_proba(Xte)[:, 1]
    test = {name: _metrics(yte, fitted[name].predict_proba(Xte)[:, 1], res[name]["oof_threshold"]) for name in fitted}
    rng = np.random.default_rng(seed)
    bs = [average_precision_score(yte[i], p[i]) for i in (rng.integers(0, len(yte), len(yte)) for _ in range(1000)) if yte[i].sum() > 0]
    test[best]["pr_auc_ci95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    te = dte.assign(p=p, pred=(p >= thr).astype(int))
    by_type = {t: _metrics(g.failure.values, g.p.values, thr) | {"n": int(len(g)), "failures": int(g.failure.sum())} for t, g in te.groupby("type")}
    missed = te[(te.failure == 1) & (te.pred == 0)]
    caught_by_mode = {m: {"failures": int(te[m].sum()), "caught": int(((te[m] == 1) & (te.pred == 1)).sum())} for m in MODES}
    out = {"data_quality": quality(d), "split": {"train": int(len(Xtr)), "test": int(len(Xte)), "test_failures": int(yte.sum())},
           "cost_assumption": {"missed_failure": COST_FN, "false_alarm": COST_FP},
           "cv": res, "best_model": best, "threshold": thr, "test": test,
           "subgroups_by_product_type": by_type, "recall_by_failure_mode": caught_by_mode,
           "missed_failures": int(len(missed)), "false_alarms": int(((te.failure == 0) & (te.pred == 1)).sum())}
    return fitted[best], out, te


def shap_values(model: Pipeline, X: pd.DataFrame, n: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    import shap
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Xs = X.sample(min(n, len(X)), random_state=seed)
    Xt = pre.transform(Xs)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(Xt) if hasattr(clf, "get_booster") or hasattr(clf, "estimators_") else shap.LinearExplainer(clf, Xt).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    return imp.reset_index(drop=True), sv, pd.DataFrame(Xt, columns=names)


def confusion_counts(m: dict) -> dict[str, int]:
    """Test-set confusion counts at the chosen threshold, rebuilt from the saved metrics (no refit needed)."""
    n, pos = m["split"]["test"], m["split"]["test_failures"]
    fn, fp = m["missed_failures"], m["false_alarms"]
    tp = pos - fn
    return {"tp": tp, "fn": fn, "fp": fp, "tn": n - pos - fp}
