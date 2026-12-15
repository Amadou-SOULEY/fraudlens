"""Profilage automatique des tables : une ligne par colonne (type, complétude, cardinalité,
valeurs extrêmes, valeurs les plus fréquentes)."""

from __future__ import annotations

import pandas as pd


def profiler(df: pd.DataFrame, table: str, source: str) -> pd.DataFrame:
    n = len(df)
    lignes = []
    for col in df.columns:
        s = df[col]
        vide = s.isna() | (s.astype(str).str.strip() == "")
        nb_vides = int(vide.sum())
        non_vides = s[~vide]
        num = pd.to_numeric(non_vides, errors="coerce") if not pd.api.types.is_datetime64_any_dtype(s) else None
        est_num = num is not None and len(non_vides) > 0 and num.notna().mean() > 0.98
        top = non_vides.astype(str).value_counts().head(5)
        ligne = {
            "source": source, "table_": table, "colonne": col, "type": str(s.dtype), "nb_lignes": n,
            "nb_vides": nb_vides, "taux_completude": round(1 - nb_vides / n, 4) if n else None,
            "nb_distincts": int(non_vides.nunique()),
            "taux_unicite": round(non_vides.nunique() / len(non_vides), 4) if len(non_vides) else None,
            "min": None, "max": None, "moyenne": None,
            "valeurs_frequentes": " | ".join(f"{k} ({v})" for k, v in top.items()),
        }
        if pd.api.types.is_datetime64_any_dtype(s) and len(non_vides):
            ligne["min"], ligne["max"] = str(non_vides.min().date()), str(non_vides.max().date())
        elif est_num:
            ligne["min"], ligne["max"] = str(num.min()), str(num.max())
            ligne["moyenne"] = round(float(num.mean()), 4)
        elif len(non_vides) and s.dtype != bool:
            longueurs = non_vides.astype(str).str.len()
            ligne["min"], ligne["max"] = f"longueur {longueurs.min()}", f"longueur {longueurs.max()}"
        lignes.append(ligne)
    return pd.DataFrame(lignes)
