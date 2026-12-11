from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_every_page_renders(lang):
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["lang"] = lang
    at.run()
    assert not at.exception
    for label in at.radio(key="nav").options:
        at.radio(key="nav").set_value(label).run()
        assert not at.exception, label
