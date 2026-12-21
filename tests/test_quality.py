import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))

ARABIC = re.compile(r"[\u0600-\u06FF]")


def test_every_ui_string_has_english_and_arabic():
    from i18n import S
    for key, (en, ar) in S.items():
        assert en.strip() and ar.strip(), key
        if key != "lang":  # the toggle shows the other language's name
            assert ARABIC.search(ar), f"{key}: Arabic text expected"
            assert not ARABIC.search(en), f"{key}: English text expected"


def test_named_queries_run_on_the_warehouse(small):
    from run_sql import named_queries
    queries = named_queries()
    assert len(queries) >= 10
    for name, q in queries.items():
        df = pd.read_sql_query(q, small["con"])
        assert len(df.columns) > 0, name


def test_unknown_query_name_is_rejected():
    import run_sql
    with pytest.raises(SystemExit, match="Unknown query"):
        run_sql.main(["no_such_query"])


def test_readonly_connection_refuses_writes_and_closes(small):
    from smartmaint import warehouse
    with warehouse.connect(small["db"], readonly=True) as con:
        assert con.execute("SELECT COUNT(*) FROM fact_work_order").fetchone()[0] > 0
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM dim_part")
    with pytest.raises(sqlite3.ProgrammingError):
        con.execute("SELECT 1")
