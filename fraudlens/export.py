"""Export Excel pour les analystes fraude : file d'alertes, règles, qualité."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .db import read

FEUILLES = {
    "File d'alertes": "SELECT * EXCLUDE (fraude) FROM file_alertes WHERE en_alerte ORDER BY priorite, mois_accident, "
                      "rang_mois",
    "Indicateurs mensuels": "SELECT * FROM v_kpi_mensuels",
    "Synthèse financière": "SELECT * FROM synthese_financiere",
    "Règles": "SELECT c.*, p.echantillon, p.nb_declenchements, p.precision, p.lift, p.rappel, p.avis "
              "FROM regles_catalogue c JOIN regles_performance p USING (code) ORDER BY echantillon, code",
    "Modèles": "SELECT * FROM modele_evaluation",
    "Signaux": "SELECT * FROM signaux_variables",
    "Contrôles qualité": "SELECT * FROM controles_resultats ORDER BY source, code",
    "Rejets": "SELECT * FROM rejets",
}


def exporter(con, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(dest, engine="openpyxl") as xw:
        for nom, sql in FEUILLES.items():
            try:
                df = read(con, sql)
            except Exception:
                continue
            for c in df.select_dtypes(include=["datetimetz"]).columns:
                df[c] = df[c].dt.tz_localize(None)
            df.to_excel(xw, sheet_name=nom[:31], index=False)
            ws = xw.sheets[nom[:31]]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, start=1):
                largeur = min(60, max(10, int(df[col].astype(str).str.len().quantile(0.9)) if len(df) else 10,
                                      len(str(col)) + 2))
                ws.column_dimensions[ws.cell(1, i).column_letter].width = largeur
    return dest
