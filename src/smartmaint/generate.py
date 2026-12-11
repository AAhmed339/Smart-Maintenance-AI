"""Documented synthetic CMMS (computerised maintenance management system) data for a fictional
facility portfolio: buildings, assets, technicians, spare parts, work orders and parts usage.

Why synthetic: real facility work-order data are internal to the organisations that own them
and cannot be published. Every rule used to generate the data is written below and summarised in
`data/synthetic/generator_truth.json`, so analyses can be checked against the known ground truth
(e.g. "does the risk model recover that overdue PM raises failure risk?"). Results describe
the simulation, not any real organisation.

Ground-truth mechanisms (all multiplicative on a daily failure hazard per asset):
  * base annual failure rate by asset class (ASSET_CLASSES)
  * age:            x (1 + AGE_EFFECT * age_years / 10)
  * overdue PM:     x (1 + OVERDUE_EFFECT * min(days_overdue, 180) / 90)
  * summer (Jun-Sep) for HVAC: x SUMMER_HVAC
  * after a failed first-time fix: a repeat fault is scheduled 2-30 days later
Response / repair times are lognormal, slowed by technician workload, nights/weekends and part
stock-outs, and sped up by technician skill (a latent factor stored only in the truth file).
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

AGE_EFFECT = 0.6
OVERDUE_EFFECT = 1.5
SUMMER_HVAC = 1.9
REPEAT_IF_NOT_FIXED = 0.85

CAMPUSES = {"RUH": ("Riyadh", "الرياض"), "JED": ("Jeddah", "جدة"), "DMM": ("Dammam", "الدمام")}
BUILDINGS = [  # id, campus, type, floors, area m2, year built
    ("RUH-A", "RUH", "Office", 12, 24000, 2009), ("RUH-B", "RUH", "Office", 8, 15000, 2016),
    ("RUH-C", "RUH", "Data center", 3, 6000, 2019), ("RUH-D", "RUH", "Warehouse", 2, 18000, 2006),
    ("JED-A", "JED", "Office", 10, 19000, 2011), ("JED-B", "JED", "Clinic", 4, 7000, 2014),
    ("JED-C", "JED", "Residential", 6, 12000, 2003), ("DMM-A", "DMM", "Office", 7, 13000, 2012),
    ("DMM-B", "DMM", "Warehouse", 2, 16000, 2008), ("DMM-C", "DMM", "Residential", 5, 9000, 2017),
]
TYPE_AR = {"Office": "مكاتب", "Data center": "مركز بيانات", "Warehouse": "مستودع", "Clinic": "عيادة", "Residential": "سكني"}

SPECIALTIES = {"HVAC": "تكييف وتبريد", "Electrical": "كهرباء", "Plumbing": "سباكة", "Elevators": "مصاعد",
               "Fire & Safety": "إطفاء وسلامة", "Civil": "أعمال مدنية"}


@dataclass(frozen=True)
class AssetClass:
    name: str
    name_ar: str
    specialty: str
    per_1000m2: float      # assets per 1000 m2
    annual_rate: float     # base corrective failures per asset-year
    pm_days: int           # PM interval
    faults: tuple          # (fault_code, weight)
    replace_cost: int


ASSET_CLASSES = [
    AssetClass("Chiller", "مبرد مركزي", "HVAC", 0.08, 1.0, 90, (("NO_COOLING", 4), ("REFRIG_LEAK", 2), ("NOISE_VIB", 2)), 450000),
    AssetClass("AHU", "وحدة مناولة هواء", "HVAC", 0.25, 0.9, 90, (("NO_COOLING", 3), ("FILTER", 3), ("NOISE_VIB", 2), ("WATER_LEAK", 1)), 120000),
    AssetClass("Split AC", "مكيف سبليت", "HVAC", 1.6, 0.7, 120, (("NO_COOLING", 5), ("WATER_LEAK", 3), ("THERMOSTAT", 2), ("NOISE_VIB", 1)), 6000),
    AssetClass("Pump", "مضخة", "Plumbing", 0.15, 0.8, 90, (("LOW_PRESSURE", 3), ("PIPE_LEAK", 2), ("NOISE_VIB", 2)), 25000),
    AssetClass("Water heater", "سخان مياه", "Plumbing", 0.30, 0.6, 180, (("NO_HOT_WATER", 4), ("PIPE_LEAK", 2)), 3000),
    AssetClass("Plumbing zone", "شبكة سباكة", "Plumbing", 0.50, 1.0, 180, (("BLOCKAGE", 4), ("PIPE_LEAK", 4), ("LOW_PRESSURE", 1)), 0),
    AssetClass("Elevator", "مصعد", "Elevators", 0.10, 1.3, 30, (("ELEV_STUCK", 3), ("ELEV_DOOR", 4), ("ELEV_LEVEL", 2)), 380000),
    AssetClass("Generator", "مولد احتياطي", "Electrical", 0.04, 0.6, 60, (("GEN_START", 3), ("POWER_OUT", 1)), 300000),
    AssetClass("Electrical panel", "لوحة كهربائية", "Electrical", 0.30, 0.6, 180, (("BREAKER_TRIP", 4), ("POWER_OUT", 2), ("SOCKET", 1)), 40000),
    AssetClass("Lighting zone", "منطقة إنارة", "Electrical", 0.60, 1.0, 365, (("LIGHTING", 6), ("SOCKET", 2)), 0),
    AssetClass("Fire alarm panel", "لوحة إنذار حريق", "Fire & Safety", 0.05, 0.9, 90, (("FALSE_ALARM", 4), ("DETECTOR", 3), ("PANEL_TROUBLE", 2)), 60000),
    AssetClass("Building fabric", "هيكل المبنى", "Civil", 0.40, 0.9, 365, (("DOOR_LOCK", 4), ("CEILING", 2), ("WALL_PAINT", 2), ("WATER_LEAK", 1)), 0),
]

CLASS_CODE = {"Chiller": "CHL", "AHU": "AHU", "Split AC": "SAC", "Pump": "PMP", "Water heater": "WHT", "Plumbing zone": "PLB",
              "Elevator": "ELV", "Generator": "GEN", "Electrical panel": "EPN", "Lighting zone": "LGT", "Fire alarm panel": "FAP",
              "Building fabric": "FAB"}

# fault_code: (category EN, category AR, P1 prob, P2, P3, repair median hours, part probability)
FAULTS = {
    "NO_COOLING": ("No cooling", "لا يوجد تبريد", .15, .45, .35, 3.0, .45),
    "REFRIG_LEAK": ("Refrigerant leak", "تسرب غاز التبريد", .10, .50, .35, 4.0, .60),
    "NOISE_VIB": ("Noise / vibration", "صوت أو اهتزاز", .02, .20, .58, 2.0, .30),
    "FILTER": ("Filter clogged", "انسداد الفلتر", .00, .10, .50, 1.0, .70),
    "THERMOSTAT": ("Thermostat fault", "عطل الثرموستات", .00, .15, .65, 1.0, .40),
    "WATER_LEAK": ("Water leak", "تسرب مياه", .08, .45, .40, 2.0, .25),
    "LOW_PRESSURE": ("Low water pressure", "ضعف ضغط المياه", .03, .40, .47, 2.0, .30),
    "PIPE_LEAK": ("Pipe leak", "تسرب في الأنابيب", .10, .45, .40, 2.5, .40),
    "NO_HOT_WATER": ("No hot water", "لا يوجد ماء حار", .00, .30, .60, 1.5, .45),
    "BLOCKAGE": ("Drain blockage", "انسداد تصريف", .03, .35, .55, 1.5, .10),
    "ELEV_STUCK": ("Elevator stuck", "توقف المصعد", .70, .25, .05, 3.0, .35),
    "ELEV_DOOR": ("Elevator door fault", "عطل باب المصعد", .15, .55, .30, 2.0, .40),
    "ELEV_LEVEL": ("Elevator levelling", "عدم استواء المصعد", .05, .45, .45, 2.0, .30),
    "GEN_START": ("Generator fails to start", "المولد لا يعمل", .40, .45, .15, 4.0, .50),
    "POWER_OUT": ("Power outage", "انقطاع الكهرباء", .55, .35, .10, 2.5, .30),
    "BREAKER_TRIP": ("Breaker tripping", "فصل القاطع", .10, .45, .40, 1.5, .30),
    "SOCKET": ("Socket / switch fault", "عطل مقبس أو مفتاح", .00, .10, .60, .8, .50),
    "LIGHTING": ("Lighting failure", "عطل الإنارة", .00, .08, .62, .8, .60),
    "FALSE_ALARM": ("False fire alarm", "إنذار حريق كاذب", .30, .50, .20, 1.5, .10),
    "DETECTOR": ("Detector fault", "عطل الكاشف", .10, .50, .40, 1.0, .55),
    "PANEL_TROUBLE": ("Fire panel trouble", "خلل لوحة الإنذار", .25, .55, .20, 2.0, .35),
    "DOOR_LOCK": ("Door / lock", "باب أو قفل", .02, .25, .63, 1.0, .40),
    "CEILING": ("Ceiling / tiles", "سقف أو بلاط", .00, .10, .60, 2.0, .30),
    "WALL_PAINT": ("Wall / paint damage", "تلف جدار أو دهان", .00, .02, .48, 3.0, .20),
}
# P4 = remainder. Data centres and clinics raise priority one level with probability 0.5.

PARTS = {  # part_id: (name, unit cost SAR, stock-out probability, extra days if stock-out)
    "P-FLT": ("Air filter", 80, .03, 2), "P-RFG": ("Refrigerant R410A (kg)", 120, .08, 5), "P-CMP": ("Compressor", 4800, .20, 14),
    "P-FAN": ("Fan motor", 950, .10, 7), "P-THS": ("Thermostat", 260, .05, 3), "P-CAP": ("Capacitor", 90, .04, 2),
    "P-VLV": ("Valve", 340, .06, 4), "P-PIP": ("Pipe fittings set", 150, .03, 2), "P-SEL": ("Pump seal kit", 620, .12, 7),
    "P-HTR": ("Heating element", 280, .06, 3), "P-DRM": ("Elevator door roller", 700, .15, 10), "P-ECB": ("Elevator control board", 6200, .25, 21),
    "P-BAT": ("Starter battery", 900, .05, 3), "P-BRK": ("Circuit breaker", 420, .05, 3), "P-SKT": ("Socket / switch", 35, .02, 1),
    "P-LED": ("LED fitting", 160, .03, 2), "P-DET": ("Smoke detector", 210, .06, 4), "P-FPM": ("Fire panel module", 2400, .18, 10),
    "P-LCK": ("Door lock set", 240, .04, 3), "P-TIL": ("Ceiling tiles (box)", 180, .02, 2), "P-PNT": ("Paint (20 L)", 260, .01, 1),
}
FAULT_PARTS = {
    "NO_COOLING": ["P-CAP", "P-FAN", "P-CMP", "P-RFG"], "REFRIG_LEAK": ["P-RFG", "P-VLV"], "NOISE_VIB": ["P-FAN", "P-SEL"],
    "FILTER": ["P-FLT"], "THERMOSTAT": ["P-THS"], "WATER_LEAK": ["P-PIP", "P-VLV"], "LOW_PRESSURE": ["P-SEL", "P-VLV"],
    "PIPE_LEAK": ["P-PIP", "P-VLV"], "NO_HOT_WATER": ["P-HTR"], "BLOCKAGE": ["P-PIP"], "ELEV_STUCK": ["P-ECB", "P-DRM"],
    "ELEV_DOOR": ["P-DRM"], "ELEV_LEVEL": ["P-ECB"], "GEN_START": ["P-BAT"], "POWER_OUT": ["P-BRK"], "BREAKER_TRIP": ["P-BRK"],
    "SOCKET": ["P-SKT"], "LIGHTING": ["P-LED"], "FALSE_ALARM": ["P-DET"], "DETECTOR": ["P-DET"], "PANEL_TROUBLE": ["P-FPM"],
    "DOOR_LOCK": ["P-LCK"], "CEILING": ["P-TIL"], "WALL_PAINT": ["P-PNT"],
}

# Bilingual description templates per fault. {loc} is filled with a location.
TEXT = {
    "NO_COOLING": (["AC not cooling in {loc}", "no cold air {loc}, very hot", "air conditioner blowing warm air - {loc}", "cooling not working at {loc}", "temperature high in {loc}, AC on but no effect"],
                   ["المكيف لا يبرد في {loc}", "الجو حار جدا في {loc} والتكييف لا يعمل", "المكيف يطلع هواء حار {loc}", "ما فيه تبريد في {loc}", "التكييف ضعيف جدا في {loc}"]),
    "REFRIG_LEAK": (["refrigerant leak suspected {loc}", "gas leak from AC unit {loc}", "ice on AC pipes and low cooling {loc}"],
                    ["تسرب فريون من المكيف {loc}", "فيه تسريب غاز في وحدة التكييف {loc}", "ثلج على مواسير المكيف {loc}"]),
    "NOISE_VIB": (["loud noise from unit in {loc}", "strong vibration {loc}", "machine making grinding sound {loc}"],
                  ["صوت عالي من الجهاز في {loc}", "اهتزاز قوي في {loc}", "إزعاج وصوت طقطقة {loc}"]),
    "FILTER": (["filter dirty, weak airflow {loc}", "dust coming from vents {loc}", "AHU filter needs change {loc}"],
               ["الفلتر متسخ والهواء ضعيف {loc}", "غبار يطلع من فتحات التكييف {loc}", "تغيير فلتر {loc}"]),
    "THERMOSTAT": (["thermostat display off {loc}", "cannot change temperature {loc}", "thermostat not responding {loc}"],
                   ["الثرموستات لا يعمل {loc}", "لا يمكن تغيير درجة الحرارة {loc}", "شاشة التحكم بالمكيف مطفية {loc}"]),
    "WATER_LEAK": (["water dripping from ceiling {loc}", "water leaking from AC {loc}", "wet floor near unit {loc}"],
                   ["تسريب مويه من السقف {loc}", "ماء ينقط من المكيف {loc}", "أرضية مبلولة بجانب الجهاز {loc}"]),
    "LOW_PRESSURE": (["low water pressure {loc}", "weak water flow in taps {loc}", "pump pressure dropping {loc}"],
                     ["ضغط الماء ضعيف {loc}", "المويه ضعيفة في الحنفيات {loc}", "ضعف ضغط المضخة {loc}"]),
    "PIPE_LEAK": (["pipe leaking {loc}", "burst pipe {loc}", "leak under sink {loc}"],
                  ["تسريب في الماسورة {loc}", "انفجار ماسورة {loc}", "تسريب تحت المغسلة {loc}"]),
    "NO_HOT_WATER": (["no hot water {loc}", "water heater not working {loc}", "shower water cold {loc}"],
                     ["لا يوجد ماء حار {loc}", "السخان خربان {loc}", "الماء بارد في الدش {loc}"]),
    "BLOCKAGE": (["drain blocked {loc}", "toilet clogged {loc}", "sink not draining {loc}", "bad smell from drain {loc}"],
                 ["انسداد في المجاري {loc}", "الحمام مسدود {loc}", "المغسلة ما تصرف {loc}", "ريحة من الصرف {loc}"]),
    "ELEV_STUCK": (["elevator stuck {loc}", "lift stopped between floors {loc}", "people trapped in lift {loc}"],
                   ["المصعد واقف {loc}", "المصعد علق بين الأدوار {loc}", "أشخاص محتجزون في المصعد {loc}"]),
    "ELEV_DOOR": (["lift door not closing {loc}", "elevator door opens and closes repeatedly {loc}", "door sensor problem lift {loc}"],
                  ["باب المصعد لا يقفل {loc}", "باب المصعد يفتح ويقفل {loc}", "حساس باب المصعد {loc}"]),
    "ELEV_LEVEL": (["elevator not level with floor {loc}", "lift stops above floor level {loc}"],
                   ["المصعد غير مستوي مع الأرض {loc}", "المصعد يوقف أعلى من مستوى الدور {loc}"]),
    "GEN_START": (["generator did not start in test {loc}", "standby generator failure {loc}", "generator alarm {loc}"],
                  ["المولد لم يشتغل أثناء الاختبار {loc}", "عطل في المولد الاحتياطي {loc}", "إنذار في المولد {loc}"]),
    "POWER_OUT": (["no power {loc}", "electricity cut in {loc}", "power failure whole floor {loc}"],
                  ["انقطاع الكهرباء {loc}", "الكهرباء طافية في {loc}", "انقطاع كهرباء الدور كامل {loc}"]),
    "BREAKER_TRIP": (["breaker keeps tripping {loc}", "MCB trips when AC starts {loc}", "circuit breaker off {loc}"],
                     ["القاطع يفصل باستمرار {loc}", "الفيوز يطيح {loc}", "القاطع فاصل {loc}"]),
    "SOCKET": (["socket not working {loc}", "switch broken {loc}", "power point sparking {loc}"],
               ["الفيش لا يعمل {loc}", "مفتاح الكهرباء مكسور {loc}", "شرارة من الأفياش {loc}"]),
    "LIGHTING": (["lights not working {loc}", "lamp flickering {loc}", "corridor lights off {loc}"],
                 ["الإضاءة لا تعمل {loc}", "اللمبة ترمش {loc}", "إنارة الممر طافية {loc}"]),
    "FALSE_ALARM": (["fire alarm went off, no fire {loc}", "false alarm again {loc}", "alarm ringing without reason {loc}"],
                    ["إنذار الحريق اشتغل بدون حريق {loc}", "إنذار كاذب مرة ثانية {loc}", "جرس الإنذار يرن بدون سبب {loc}"]),
    "DETECTOR": (["smoke detector beeping {loc}", "detector fault on panel {loc}", "detector light blinking {loc}"],
                 ["كاشف الدخان يصفر {loc}", "عطل كاشف على اللوحة {loc}", "لمبة الكاشف ترمش {loc}"]),
    "PANEL_TROUBLE": (["fire panel shows trouble {loc}", "fire alarm panel fault {loc}"],
                      ["لوحة الإنذار تعطي خلل {loc}", "عطل في لوحة إنذار الحريق {loc}"]),
    "DOOR_LOCK": (["door lock broken {loc}", "door not closing {loc}", "key stuck in door {loc}"],
                  ["قفل الباب خربان {loc}", "الباب لا يقفل {loc}", "المفتاح عالق في الباب {loc}"]),
    "CEILING": (["ceiling tile fallen {loc}", "damaged ceiling {loc}", "stain on ceiling tiles {loc}"],
                ["بلاطة سقف طايحة {loc}", "السقف متضرر {loc}", "بقع على بلاط السقف {loc}"]),
    "WALL_PAINT": (["wall paint peeling {loc}", "crack in wall {loc}", "wall needs repainting {loc}"],
                   ["الدهان متقشر {loc}", "شرخ في الجدار {loc}", "الجدار يحتاج دهان {loc}"]),
}
VAGUE = (["problem in {loc}, please check", "urgent issue {loc}", "something wrong in {loc}", "please send technician to {loc}"],
         ["مشكلة في {loc} الرجاء الكشف", "عطل عاجل {loc}", "فيه خلل في {loc}", "نرجو إرسال فني إلى {loc}"])
LOC_EN = ["room {r}", "office {r}", "floor {f}", "level {f} corridor", "meeting room {r}", "pantry floor {f}", "lobby", "server room", "parking", "roof"]
LOC_AR = ["غرفة {r}", "مكتب {r}", "الدور {f}", "ممر الدور {f}", "قاعة الاجتماعات {r}", "المطبخ دور {f}", "الاستقبال", "غرفة الخوادم", "المواقف", "السطح"]


def _typo(rng: np.random.Generator, s: str) -> str:
    if len(s) < 6 or rng.random() > 0.25:
        return s
    i = int(rng.integers(1, len(s) - 2))
    op = rng.integers(3)
    return s[:i] + s[i + 1:] if op == 0 else (s[:i] + s[i] + s[i:] if op == 1 else s[:i] + s[i + 1] + s[i] + s[i + 2:])


def _describe(rng, fault: str, floors: int) -> tuple[str, str]:
    ar = rng.random() < 0.55
    f, r = int(rng.integers(1, floors + 1)), int(rng.integers(1, floors + 1)) * 100 + int(rng.integers(1, 30))
    loc = (LOC_AR if ar else LOC_EN)[int(rng.integers(len(LOC_EN)))].format(f=f, r=r)
    pool = VAGUE if rng.random() < 0.07 else TEXT[fault]
    text = pool[1 if ar else 0][int(rng.integers(len(pool[0 if not ar else 1])))].format(loc=loc)
    if rng.random() < 0.12:  # mixed-language add-on, common in real requests
        text += rng.choice([" urgent", " asap", " عاجل", " ضروري", " please", " لو سمحت"])
    return _typo(rng, text), "ar" if ar else "en"


def _priority(rng, fault: str, btype: str) -> str:
    _, _, p1, p2, p3, *_ = FAULTS[fault]
    p = rng.choice(["P1", "P2", "P3", "P4"], p=[p1, p2, p3, max(0.0, 1 - p1 - p2 - p3)])
    if btype in ("Data center", "Clinic") and p != "P1" and rng.random() < 0.5:
        p = {"P2": "P1", "P3": "P2", "P4": "P3"}[p]
    return str(p)


def generate(seed: int = config.SEED, start: str = config.START, days: int = config.DAYS) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    t0 = datetime.fromisoformat(start)
    end = t0 + timedelta(days=days)

    buildings = pd.DataFrame([{"building_id": b, "campus": c, "city": CAMPUSES[c][0], "city_ar": CAMPUSES[c][1],
                               "name_en": f"Building {b}", "name_ar": f"مبنى {b}", "building_type": tp, "building_type_ar": TYPE_AR[tp],
                               "floors": fl, "area_m2": ar, "year_built": yb} for b, c, tp, fl, ar, yb in BUILDINGS])

    assets = []
    for b in buildings.itertuples():
        for ac in ASSET_CLASSES:
            n = max(1, int(rng.poisson(ac.per_1000m2 * b.area_m2 / 1000)))
            if ac.name == "Chiller" and b.building_type == "Residential":
                n = 0
            for i in range(n):
                install = max(b.year_built, int(b.year_built + rng.integers(0, max(1, 2024 - b.year_built))))
                if rng.random() < 0.5:
                    install = b.year_built
                assets.append({"asset_id": f"{b.building_id}-{CLASS_CODE[ac.name]}-{i + 1:03d}", "building_id": b.building_id,
                               "asset_class": ac.name, "asset_class_ar": ac.name_ar, "specialty": ac.specialty,
                               "install_year": install, "criticality": "High" if ac.name in ("Chiller", "Elevator", "Generator", "Fire alarm panel") or b.building_type == "Data center" else ("Medium" if ac.name in ("AHU", "Pump", "Electrical panel") else "Low"),
                               "pm_interval_days": ac.pm_days, "replacement_cost_sar": ac.replace_cost})
    assets = pd.DataFrame(assets)
    cls = {c.name: c for c in ASSET_CLASSES}

    techs = []
    staffing = {"HVAC": 3, "Electrical": 2, "Plumbing": 2, "Elevators": 1, "Fire & Safety": 1, "Civil": 1}
    first_en = ["Ahmed", "Mohammed", "Khalid", "Fahad", "Omar", "Saeed", "Yousef", "Ali", "Hassan", "Nasser", "Faisal", "Majed", "Turki", "Sami", "Bader"]
    for campus in CAMPUSES:
        for spec, k in staffing.items():
            k = k + (1 if campus == "RUH" and spec in ("HVAC", "Electrical", "Plumbing") else 0)
            for _ in range(k):
                tid = f"T{len(techs) + 1:03d}"
                exp = int(rng.integers(1, 20))
                techs.append({"technician_id": tid, "name": f"{rng.choice(first_en)} {tid}", "campus": campus, "specialty": spec,
                              "specialty_ar": SPECIALTIES[spec], "experience_years": exp,
                              "level": "Senior" if exp >= 10 else ("Mid" if exp >= 4 else "Junior"),
                              "hourly_cost_sar": {"Senior": 95, "Mid": 70, "Junior": 50}["Senior" if exp >= 10 else ("Mid" if exp >= 4 else "Junior")],
                              "_skill": float(np.clip(rng.normal(1.0 + 0.02 * (exp - 8), 0.15), 0.6, 1.5))})
    techs = pd.DataFrame(techs)

    # --- daily hazard simulation -------------------------------------------------------
    n_a = len(assets)
    base = assets.asset_class.map(lambda c: cls[c].annual_rate).to_numpy() / 365.0
    is_hvac = assets.specialty.eq("HVAC").to_numpy()
    pm_int = assets.pm_interval_days.to_numpy()
    last_pm = -rng.integers(0, pm_int)  # day index of the last PM before the window
    events: list[dict] = []
    btype = assets.building_id.map(buildings.set_index("building_id").building_type).to_numpy()
    floors = assets.building_id.map(buildings.set_index("building_id").floors).to_numpy()
    pm_discipline = rng.beta(6, 2, n_a)  # per-asset probability that a due PM is done on time
    pm_next_due = last_pm + pm_int
    pm_perform = np.full(n_a, -1)  # day on which a scheduled (possibly late) PM is carried out

    for d in range(days):
        day = t0 + timedelta(days=d)
        done_today = pm_perform == d
        last_pm[done_today] = d
        age = (day.year - assets.install_year.to_numpy()).clip(0, None)
        overdue = np.clip(d - (last_pm + pm_int), 0, 180)
        hz = base * (1 + AGE_EFFECT * age / 10) * (1 + OVERDUE_EFFECT * overdue / 90)
        if day.month in (6, 7, 8, 9):
            hz = np.where(is_hvac, hz * SUMMER_HVAC, hz)
        for i in np.flatnonzero(rng.random(n_a) < hz):
            faults, w = zip(*cls[assets.asset_class.iat[i]].faults, strict=True)
            f = str(rng.choice(faults, p=np.array(w) / sum(w)))
            events.append({"day": d, "asset_idx": int(i), "fault": f, "wo_type": "Corrective", "repeat_of": None,
                           "age": float(age[i]), "overdue_days": float(overdue[i])})
        for i in np.flatnonzero(pm_next_due == d):
            delay = 0 if rng.random() < pm_discipline[i] else int(rng.integers(8, 120))
            events.append({"day": d, "asset_idx": int(i), "fault": "PM", "wo_type": "Preventive", "repeat_of": None,
                           "pm_delay_days": delay, "age": float(age[i]), "overdue_days": float(overdue[i])})
            pm_perform[i] = d + delay
            pm_next_due[i] = d + delay + pm_int[i]

    # --- work orders ----------------------------------------------------------------------
    wo = []
    parts_rows = []
    tech_busy_until: dict[str, datetime] = {t: t0 for t in techs.technician_id}
    techs_by = {k: g.technician_id.tolist() for k, g in techs.groupby(["campus", "specialty"])}
    skill = techs.set_index("technician_id")._skill.to_dict()
    level = techs.set_index("technician_id").hourly_cost_sar.to_dict()
    asset_campus = assets.building_id.str[:3].to_numpy()
    for e in events:
        e["hour"] = float(rng.choice(np.arange(24), p=_HOUR_P) + rng.random()) if e["wo_type"] == "Corrective" else 7.0
    heap = [(e["day"] + e["hour"] / 24, n, e) for n, e in enumerate(events)]
    heapq.heapify(heap)
    seq = len(heap)
    while heap:
        _, _, e = heapq.heappop(heap)
        i = e["asset_idx"]
        a = assets.iloc[i]
        d = e["day"]
        created = t0 + timedelta(days=d, hours=e["hour"])  # PM is raised at 07:00 on its due date
        pool = techs_by[(asset_campus[i], a.specialty)]
        tech = min(pool, key=lambda t: (tech_busy_until[t], rng.random()))
        backlog_h = max(0.0, (tech_busy_until[tech] - created).total_seconds() / 3600)
        if e["wo_type"] == "Preventive":
            prio, fault_cat = "PM", "Preventive maintenance"
            desc, lang = (f"Scheduled PM - {a.asset_class} {a.asset_id}", "en")
            start = created + timedelta(days=e.get("pm_delay_days", 0), hours=float(rng.uniform(0, 6)))
            work_h = float(rng.lognormal(np.log(1.5 if a.asset_class not in ("Chiller", "Elevator", "Generator") else 3.0), 0.3))
            first_fix = True
            part_ids = ["P-FLT"] if a.specialty == "HVAC" and rng.random() < 0.6 else []
        else:
            prio = _priority(rng, e["fault"], btype[i])
            fault_cat = FAULTS[e["fault"]][0]
            desc, lang = _describe(rng, e["fault"], int(floors[i]))
            resp_med = {"P1": 0.6, "P2": 2.5, "P3": 12, "P4": 40}[prio]
            off_hours = created.weekday() in (4, 5) or created.hour < 7 or created.hour >= 17
            slow = (1.6 if off_hours and prio != "P1" else 1.15 if off_hours else 1.0) * (1 + min(backlog_h, 48) / 24)
            resp_h = float(rng.lognormal(np.log(resp_med * slow), 0.55))
            start = created + timedelta(hours=resp_h)
            work_h = float(rng.lognormal(np.log(FAULTS[e["fault"]][5] / skill[tech]), 0.45))
            first_fix = rng.random() < float(np.clip(0.80 + 0.25 * (skill[tech] - 1.0), 0.55, 0.97))
            part_ids = []
            if rng.random() < FAULTS[e["fault"]][6]:
                part_ids = [str(rng.choice(FAULT_PARTS[e["fault"]]))]
            if not first_fix and rng.random() < REPEAT_IF_NOT_FIXED:
                rd = d + int(rng.integers(2, 31))
                if rd < days:
                    hr = float(rng.choice(np.arange(24), p=_HOUR_P) + rng.random())
                    heapq.heappush(heap, (rd + hr / 24, seq, {"day": rd, "hour": hr, "asset_idx": i, "fault": e["fault"], "wo_type": "Corrective",
                                                              "repeat_of": len(wo), "age": e["age"], "overdue_days": e["overdue_days"]}))
                    seq += 1
        wait_parts_days = 0
        for p in part_ids:
            name, cost, p_out, extra = PARTS[p]
            out = rng.random() < p_out
            if out:
                wait_parts_days = max(wait_parts_days, extra + int(rng.integers(0, 3)))
            qty = int(rng.integers(1, 4)) if p in ("P-RFG", "P-LED", "P-FLT", "P-TIL") else 1
            parts_rows.append({"wo_index": len(wo), "part_id": p, "quantity": qty, "unit_cost_sar": cost, "stock_out": out})
        done = start + timedelta(hours=work_h, days=wait_parts_days)
        if e["wo_type"] == "Corrective":  # planned PM is fitted into slack time and does not block reactive work
            tech_busy_until[tech] = max(tech_busy_until[tech], start) + timedelta(hours=work_h)
        closed = done + timedelta(hours=float(rng.lognormal(np.log(6), 0.8)))
        wo.append({"wo_index": len(wo), "asset_id": a.asset_id, "building_id": a.building_id, "specialty": a.specialty,
                   "technician_id": tech, "wo_type": e["wo_type"], "fault_code": e["fault"], "fault_category": fault_cat,
                   "priority": prio, "description": desc, "language": lang, "channel": str(rng.choice(["App", "Phone", "Email", "Walk-in"], p=[.5, .3, .15, .05])) if e["wo_type"] == "Corrective" else "System",
                   "created_at": created, "responded_at": start if start < end else pd.NaT,
                   "completed_at": done if done < end else pd.NaT, "closed_at": closed if closed < end else pd.NaT,
                   "labour_hours": round(work_h, 2) if done < end else np.nan, "labour_cost_sar": round(work_h * level[tech], 2) if done < end else np.nan,
                   "first_time_fix": bool(first_fix) if done < end else None, "waited_for_parts": wait_parts_days > 0,
                   "repeat_of_index": e["repeat_of"], "_asset_age": e["age"], "_overdue_days": e["overdue_days"]})
    wo = pd.DataFrame(wo).sort_values("created_at").reset_index(drop=True)
    wo["work_order_id"] = [f"WO-{created:%y%m}-{n:05d}" for n, created in enumerate(wo.created_at, 1)]
    idmap = dict(zip(wo.wo_index, wo.work_order_id, strict=True))
    wo["repeat_of"] = wo.repeat_of_index.map(idmap)
    parts_use = pd.DataFrame(parts_rows)
    parts_use["work_order_id"] = parts_use.wo_index.map(idmap)
    parts_use = parts_use[parts_use.work_order_id.isin(wo.loc[wo.completed_at.notna(), "work_order_id"])]
    for c in ("created_at", "responded_at", "completed_at", "closed_at"):
        wo[c] = pd.to_datetime(wo[c]).dt.round("min")
    wo["status"] = np.select([wo.closed_at.notna(), wo.completed_at.notna(), wo.responded_at.notna()],
                             ["Closed", "Completed", "In progress"], "Open")
    wo["sla_response_h"] = wo.priority.map(lambda p: config.SLA[p][0])
    wo["sla_resolution_h"] = wo.priority.map(lambda p: config.SLA[p][1])
    wo.loc[wo.wo_type == "Preventive", "sla_resolution_h"] = 168
    truth_cols = ["_asset_age", "_overdue_days"]
    wo_public = wo.drop(columns=["wo_index", "repeat_of_index", *truth_cols])
    parts = pd.DataFrame([{"part_id": k, "part_name": v[0], "unit_cost_sar": v[1]} for k, v in PARTS.items()])
    faults = pd.DataFrame([{"fault_code": k, "fault_category": v[0], "fault_category_ar": v[1], "specialty": _fault_specialty(k)}
                           for k, v in FAULTS.items()] + [{"fault_code": "PM", "fault_category": "Preventive maintenance",
                                                           "fault_category_ar": "صيانة وقائية", "specialty": "All"}])
    return {"buildings": buildings, "assets": assets, "technicians": techs.drop(columns=["_skill"]), "parts": parts, "faults": faults,
            "work_orders": wo_public[["work_order_id", *[c for c in wo_public.columns if c != "work_order_id"]]],
            "parts_usage": parts_use[["work_order_id", "part_id", "quantity", "unit_cost_sar", "stock_out"]],
            "_truth_skill": techs[["technician_id", "_skill"]], "_truth_wo": wo[["work_order_id", *truth_cols]]}


def _fault_specialty(code: str) -> str:
    for ac in ASSET_CLASSES:
        if code in dict(ac.faults):
            return ac.specialty
    return "Civil"


_HOUR_P = np.array([1, 1, 1, 1, 1, 2, 4, 8, 12, 12, 11, 10, 9, 9, 9, 8, 7, 6, 5, 4, 3, 2, 2, 1], dtype=float)
_HOUR_P = _HOUR_P / _HOUR_P.sum()


def write(out: Path = config.SYNTH, **kw) -> dict[str, pd.DataFrame]:
    t = generate(**kw)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in t.items():
        if not name.startswith("_"):
            df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    truth = {"seed": kw.get("seed", config.SEED), "start": kw.get("start", config.START), "days": kw.get("days", config.DAYS),
             "hazard": {"age_effect_per_10y": AGE_EFFECT, "overdue_pm_effect_per_90d": OVERDUE_EFFECT, "summer_hvac_multiplier": SUMMER_HVAC},
             "repeat_if_not_fixed": REPEAT_IF_NOT_FIXED,
             "asset_classes": {c.name: {"annual_rate": c.annual_rate, "pm_days": c.pm_days, "specialty": c.specialty} for c in ASSET_CLASSES},
             "technician_skill": t["_truth_skill"].set_index("technician_id")._skill.round(3).to_dict(),
             "note": "Generated data. Values describe the simulation only."}
    (out / "generator_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return t
