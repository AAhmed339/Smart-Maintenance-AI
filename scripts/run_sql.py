"""Run the named queries in sql/03_analysis.sql against the warehouse and print the results.

Usage: python scripts/run_sql.py [query_name ...]
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def named_queries(path: Path = ROOT / "sql" / "03_analysis.sql") -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"^-- name: ", text, flags=re.M)[1:]
    return {b.split("\n", 1)[0].strip(): b.split("\n", 1)[1] for b in blocks}


def main(names: list[str]) -> None:
    con = sqlite3.connect(ROOT / "data" / "processed" / "maintenance.db")
    pd.set_option("display.width", 160)
    for name, sql in named_queries().items():
        if names and name not in names:
            continue
        print(f"\n== {name}")
        print(pd.read_sql_query(sql, con).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
