"""Paths and settings."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SYNTH = ROOT / "data" / "synthetic"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
DB_PATH = PROCESSED / "maintenance.db"
EXPORT_DIR = PROCESSED / "powerbi"

SEED = int(os.environ.get("SMA_SEED", "42"))
START = os.environ.get("SMA_START", "2024-12-01")
DAYS = int(os.environ.get("SMA_DAYS", "730"))
AS_OF = None  # defaults to the last simulated day

# UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0), DOI 10.24432/C5HS5C
AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
AI4I_FILE = RAW / "ai4i2020.csv"
AI4I_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

# SLA targets in hours: (response, resolution)
SLA = {"P1": (1, 4), "P2": (4, 24), "P3": (24, 72), "P4": (72, 168), "PM": (168, 168)}
