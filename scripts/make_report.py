"""Write a daily, weekly or monthly maintenance report (Markdown) for a chosen end date.

Usage: python scripts/make_report.py --freq W [--end 2026-11-01] [--out reports/periodic]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from smartmaint import config, kpis, warehouse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", choices=["D", "W", "M"], default="W")
    ap.add_argument("--end", default=None, help="period end (exclusive), YYYY-MM-DD; default = day after the last record")
    ap.add_argument("--out", default=str(config.REPORTS / "periodic"))
    a = ap.parse_args()
    if not config.DB_PATH.exists():
        warehouse.build()
    with warehouse.connect(readonly=True) as con:
        w = kpis.wo_frame(con)
    r = kpis.period_report(w, a.freq, pd.Timestamp(a.end) if a.end else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"report_{a.freq}_{r['start']}_{r['end_exclusive']}.md"
    p.write_text(kpis.report_markdown(r), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main()
