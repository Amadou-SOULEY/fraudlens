import os

import pytest
from streamlit.testing.v1 import AppTest

from fraudlens.config import ROOT

PAGES = ["synthese", "file", "fiche", "signaux", "regles", "qualite", "reseau", "vraisemblance", "sirene", "dictionnaire", "methode"]


@pytest.mark.parametrize("page", PAGES)
def test_page(base, page, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_DB", str(base))
    monkeypatch.setenv("FRAUDLENS_PAGE", page)
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert os.environ["FRAUDLENS_PAGE"] == page
