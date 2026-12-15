from fraudlens import docs
from fraudlens.config import ROOT


def test_docs_a_jour():
    assert (ROOT / "docs" / "controles_qualite.md").read_text(encoding="utf-8") == docs.catalogue_controles()
    assert (ROOT / "docs" / "regles_metier.md").read_text(encoding="utf-8") == docs.catalogue_regles()
    assert (ROOT / "docs" / "dictionnaire_donnees.md").read_text(encoding="utf-8") == docs.dictionnaire()


def test_export_sans_label(base, tmp_path):
    import pandas as pd

    from fraudlens.db import connect
    from fraudlens.export import exporter
    con = connect(base, read_only=True)
    f = exporter(con, tmp_path / "x.xlsx")
    con.close()
    fa = pd.read_excel(f, sheet_name="File d'alertes")
    assert "fraude" not in fa.columns   # l'issue réelle ne part pas chez les analystes


def test_toutes_les_colonnes_sont_documentees(con):
    from fraudlens.dictionnaire import non_documentees, schema_base
    assert non_documentees(schema_base(con)) == []


def test_schema_de_reference_documente():
    from fraudlens.dictionnaire import non_documentees, schema_reference
    assert non_documentees(schema_reference()) == []
