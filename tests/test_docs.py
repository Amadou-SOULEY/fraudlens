import pytest

from fraudlens import docs
from fraudlens.config import ROOT

DOCS_GENERES = {"controles_qualite.md": docs.catalogue_controles, "regles_metier.md": docs.catalogue_regles,
                "dictionnaire_donnees.md": docs.dictionnaire}


@pytest.mark.parametrize("fichier", DOCS_GENERES)
def test_docs_a_jour(fichier):
    """Si la documentation générée est présente dans le dépôt, elle doit être à jour. Elle peut être absente
    (documentation gardée hors du dépôt public) : le test est alors ignoré, la génération reste testée."""
    chemin = ROOT / "docs" / fichier
    contenu = DOCS_GENERES[fichier]()
    assert contenu.strip()
    if not chemin.exists():
        pytest.skip(f"docs/{fichier} absent du dépôt")
    assert chemin.read_text(encoding="utf-8") == contenu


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
