"""Ticket text classification: predict the fault category (and hence the specialty to route to)
from the free-text request, in Arabic or English.

Models compared on a temporal split (train on older tickets, test on the latest months):
  * majority class
  * keyword rules (hand-written, bilingual)
  * TF-IDF character n-grams + logistic regression (tuned with grouped CV on the training period)
Character n-grams are robust to typos and Arabic clitics; text is normalised first.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .generate import FAULTS, _fault_specialty

_AR_NORM = [(re.compile("[إأآا]"), "ا"), (re.compile("ى"), "ي"), (re.compile("ة"), "ه"), (re.compile("[ً-ْـ]"), "")]


def normalise(text: str) -> str:
    t = str(text).lower()
    for rx, rep in _AR_NORM:
        t = rx.sub(rep, t)
    t = re.sub(r"\d+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


KEYWORDS = {  # fault category -> keywords (normalised forms)
    "No cooling": ["not cooling", "no cold", "warm air", "cooling not", "hot", "تبريد", "يبرد", "حار"],
    "Refrigerant leak": ["refrigerant", "gas leak", "ice", "فريون", "غاز", "ثلج"],
    "Noise / vibration": ["noise", "vibration", "sound", "صوت", "اهتزاز", "ازعاج"],
    "Filter clogged": ["filter", "dust", "airflow", "فلتر", "غبار"],
    "Thermostat fault": ["thermostat", "temperature", "ثرموستات", "درجه الحراره", "شاشه التحكم"],
    "Water leak": ["dripping", "water leak", "wet", "ينقط", "مبلوله", "تسريب مويه"],
    "Low water pressure": ["pressure", "weak water", "ضغط", "ضعيفه"],
    "Pipe leak": ["pipe", "burst", "under sink", "ماسوره", "انابيب"],
    "No hot water": ["hot water", "heater", "shower", "سخان", "ماء حار", "بارد"],
    "Drain blockage": ["drain", "clogged", "blocked", "smell", "مسدود", "انسداد", "ريحه", "تصرف"],
    "Elevator stuck": ["stuck", "trapped", "stopped between", "علق", "محتجز", "واقف"],
    "Elevator door fault": ["lift door", "elevator door", "door sensor", "باب المصعد"],
    "Elevator levelling": ["level with", "above floor", "مستوي", "مستوي"],
    "Generator fails to start": ["generator", "مولد"],
    "Power outage": ["no power", "electricity cut", "power failure", "انقطاع", "طافيه"],
    "Breaker tripping": ["breaker", "trips", "mcb", "قاطع", "فيوز"],
    "Socket / switch fault": ["socket", "switch", "power point", "فيش", "مفتاح الكهرباء", "افياش"],
    "Lighting failure": ["light", "lamp", "flicker", "اضاءه", "لمبه", "انار"],
    "False fire alarm": ["fire alarm", "false alarm", "alarm ringing", "انذار", "جرس"],
    "Detector fault": ["detector", "smoke", "كاشف", "دخان"],
    "Fire panel trouble": ["fire panel", "alarm panel", "لوحه الانذار"],
    "Door / lock": ["lock", "door not", "key", "قفل", "الباب", "المفتاح"],
    "Ceiling / tiles": ["ceiling", "tile", "سقف", "بلاط"],
    "Wall / paint damage": ["paint", "wall", "crack", "دهان", "جدار", "شرخ"],
}
_KW = {k: [normalise(x) for x in v] for k, v in KEYWORDS.items()}


def keyword_predict(texts, fallback: str) -> list[str]:
    out = []
    for t in texts:
        t = normalise(t)
        scores = {k: sum(len(w) for w in ws if w in t) for k, ws in _KW.items()}
        best = max(scores, key=scores.get)
        out.append(best if scores[best] > 0 else fallback)
    return out


CATEGORY_SPECIALTY = {v[0]: _fault_specialty(k) for k, v in FAULTS.items()}


def pipeline() -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(preprocessor=normalise, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])


def train_eval(w: pd.DataFrame, test_months: int = 6, seed: int = 42) -> tuple[Pipeline, dict, pd.DataFrame]:
    cm = w[w.wo_type == "Corrective"].sort_values("created_at")
    cut = cm.created_at.max() - pd.DateOffset(months=test_months)
    tr, te = cm[cm.created_at <= cut], cm[cm.created_at > cut]
    grid = GridSearchCV(pipeline(), {"clf__C": [1, 4, 16]}, scoring="f1_macro",
                        cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=1)
    grid.fit(tr.description, tr.fault_category)
    model = grid.best_estimator_
    pred = model.predict(te.description)
    proba = model.predict_proba(te.description).max(axis=1)
    majority = tr.fault_category.mode()[0]
    kw = keyword_predict(te.description, majority)

    def scores(y, p):
        return {"accuracy": round(accuracy_score(y, p), 3), "macro_f1": round(f1_score(y, p, average="macro"), 3)}

    spec_true, spec_pred = te.fault_category.map(CATEGORY_SPECIALTY), pd.Series(pred, index=te.index).map(CATEGORY_SPECIALTY)
    res = te[["work_order_id", "description", "language", "fault_category"]].assign(pred=pred, confidence=proba.round(3))
    vague = res.description.map(lambda s: bool(re.search(r"please check|urgent issue|something wrong|send technician|الرجاء الكشف|عطل عاجل|فيه خلل|نرجو ارسال|نرجو إرسال", s)))
    by_lang = {lang: scores(g.fault_category, g.pred) for lang, g in res.groupby("language")}
    conf_thr = 0.5
    auto = res.confidence >= conf_thr
    metrics = {
        "split": {"train_until": str(cut.date()), "n_train": int(len(tr)), "n_test": int(len(te)), "classes": int(tr.fault_category.nunique())},
        "cv_best_C": grid.best_params_["clf__C"], "cv_macro_f1": round(grid.best_score_, 3),
        "test": {"majority": scores(te.fault_category, [majority] * len(te)), "keyword_rules": scores(te.fault_category, kw),
                 "tfidf_char_lr": scores(te.fault_category, pred)},
        "routing_specialty_accuracy": round(float((spec_true == spec_pred).mean()), 3),
        "by_language": by_lang,
        "vague_requests": {"n": int(vague.sum()), "accuracy": round(float((res.pred == res.fault_category)[vague].mean()), 3) if vague.any() else None},
        "auto_route_at_confidence_0.5": {"coverage": round(float(auto.mean()), 3),
                                         "accuracy_when_auto": round(float((res.pred == res.fault_category)[auto].mean()), 3),
                                         "accuracy_when_manual": round(float((res.pred == res.fault_category)[~auto].mean()), 3)},
        "top_confusions": (res[res.pred != res.fault_category].groupby(["fault_category", "pred"]).size()
                           .sort_values(ascending=False).head(8).reset_index().rename(columns={0: "n"}).to_dict(orient="records")),
        "caveat": "Tickets are generated from templates with typos, vague requests and mixed language; real tickets are more varied, so these scores are an upper bound.",
    }
    model.fit(cm.description, cm.fault_category)  # final model on all tickets for the app
    return model, metrics, res


def predict(model: Pipeline, text: str, k: int = 3) -> list[tuple[str, float]]:
    p = model.predict_proba([text])[0]
    idx = np.argsort(p)[::-1][:k]
    return [(model.classes_[i], float(p[i])) for i in idx]
