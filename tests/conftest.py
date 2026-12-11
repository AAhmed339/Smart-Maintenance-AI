import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """A small simulated portfolio (300 days) built into a temporary warehouse."""
    from smartmaint import generate, kpis, warehouse
    d = tmp_path_factory.mktemp("synth")
    generate.write(d, seed=7, days=300)
    db = d / "test.db"
    tables, qc = warehouse.build(db=db, synth=d)
    con = sqlite3.connect(db)
    return {"dir": d, "db": db, "con": con, "tables": tables, "qc": qc, "w": kpis.wo_frame(con)}
