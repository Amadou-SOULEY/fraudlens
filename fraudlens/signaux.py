"""Analyse exploratoire des signaux de fraude.

Pour chaque variable candidate : taux de fraude par modalité (intervalle de confiance de Wilson à
95 %), lift par rapport au taux moyen, test du khi-deux, V de Cramér et valeur d'information (IV),
qui mesure le pouvoir de séparation d'une variable entre dossiers frauduleux et sains.

Lecture de l'IV (convention du scoring de crédit) : < 0,02 inutile ; 0,02-0,1 faible ;
0,1-0,3 moyen ; > 0,3 fort.

Les statistiques sont calculées sur les années d'apprentissage uniquement, pour que l'année de
test reste un vrai échantillon hors temps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

VARIABLES = {
    "delai_souscription_accident": "Délai souscription → accident",
    "delai_souscription_declaration": "Délai souscription → déclaration",
    "changement_adresse": "Changement d'adresse avant déclaration",
    "responsabilite": "Responsabilité",
    "garantie": "Garantie de base",
    "type_contrat": "Type de contrat",
    "categorie_vehicule": "Catégorie du véhicule",
    "prix_vehicule": "Prix du véhicule",
    "age_vehicule": "Âge du véhicule",
    "tranche_age_assure": "Âge de l'assuré",
    "sexe": "Sexe",
    "situation_familiale": "Situation familiale",
    "nb_sinistres_anterieurs": "Sinistres antérieurs",
    "rapport_police": "Rapport de police",
    "temoin": "Témoin présent",
    "type_apporteur": "Apporteur",
    "nb_complements": "Compléments de déclaration",
    "nb_vehicules": "Véhicules au contrat",
    "zone": "Zone de l'accident",
    "marque": "Marque",
    "franchise": "Franchise",
    "note_conducteur": "Note du conducteur",
    "libelle_jour_accident": "Jour de l'accident",
    "accident_week_end": "Accident le week-end",
    "tranche_delai_declaration": "Délai de déclaration",
    "incoherence_contrat_vehicule": "Contrat incohérent avec le véhicule",
    "id_gestionnaire": "Gestionnaire du dossier",
}


def tranche_delai(j: pd.Series) -> pd.Series:
    bins = [-10_000, -1, 7, 14, 30, 10_000]
    labels = ["Incohérent (< 0)", "0-7 j", "8-14 j", "15-30 j", "> 30 j"]
    return pd.cut(j.astype("float"), bins=bins, labels=labels).astype(str).replace("nan", "Inconnu")


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    demi = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - demi, centre + demi


def analyser(df: pd.DataFrame, cible: str = "fraude") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (signaux_modalites, signaux_variables)."""
    df = df.copy()
    df["tranche_delai_declaration"] = tranche_delai(df["delai_declaration_jours"])
    taux_global = df[cible].mean()
    nb_f, nb_s = df[cible].sum(), (1 - df[cible]).sum()
    mods, vars_ = [], []
    for var, lib in VARIABLES.items():
        # Taux de fraude par modalité, avec son intervalle de confiance : une modalité de 30 dossiers
        # et 6 fraudes (20 %) est bien moins certaine qu'une modalité de 3 000 dossiers à 20 %.
        x = df[var].map(lambda v: {True: "Oui", False: "Non"}.get(v, v) if isinstance(v, bool) else v) \
            .astype(str).replace({"<NA>": "Inconnu", "nan": "Inconnu", "None": "Inconnu"})
        g = df.groupby(x)[cible].agg(["sum", "count"]).rename(columns={"sum": "nb_fraudes", "count": "nb_dossiers"})
        g["taux_fraude"] = g["nb_fraudes"] / g["nb_dossiers"]
        g["ic_bas"], g["ic_haut"] = wilson(g["nb_fraudes"].values, g["nb_dossiers"].values)
        g["lift"] = g["taux_fraude"] / taux_global
        # WoE (poids de l'évidence) = log(part des fraudes dans la modalité / part des sains).
        # IV = somme sur les modalités de (part fraudes - part sains) × WoE.
        # Valeur d'information (WoE lissé de 0,5 pour les modalités sans fraude)
        pf = (g["nb_fraudes"] + 0.5) / (nb_f + 0.5 * len(g))
        ps = (g["nb_dossiers"] - g["nb_fraudes"] + 0.5) / (nb_s + 0.5 * len(g))
        g["woe"] = np.log(pf / ps)
        g["iv_contribution"] = (pf - ps) * g["woe"]
        g["part_dossiers"] = g["nb_dossiers"] / len(df)
        # Significatif : l'intervalle de confiance ne contient pas le taux moyen.
        g["significatif"] = (g["ic_bas"] > taux_global) | (g["ic_haut"] < taux_global)
        g = g.reset_index().rename(columns={var: "modalite"})
        g.insert(0, "variable", var)
        g.insert(1, "libelle_variable", lib)
        mods.append(g)
        # Test du khi-deux : la variable et la fraude sont-elles indépendantes ?
        # Le V de Cramér ramène la statistique entre 0 et 1, comparable d'une variable à l'autre.
        table = pd.crosstab(x, df[cible])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p, _, _ = stats.chi2_contingency(table)
            v = np.sqrt(chi2 / (len(df) * (min(table.shape) - 1)))
        else:
            chi2, p, v = 0.0, 1.0, 0.0
        iv = float(g["iv_contribution"].sum())
        vars_.append({"variable": var, "libelle_variable": lib, "nb_modalites": len(g), "khi2": round(chi2, 2),
                      "p_valeur": p, "v_cramer": round(v, 4), "iv": round(iv, 4), "force": force_iv(iv),
                      "modalite_la_plus_risquee": g.loc[g["lift"].idxmax(), "modalite"],
                      "lift_max": round(g["lift"].max(), 2)})
    variables = pd.DataFrame(vars_).sort_values("iv", ascending=False).reset_index(drop=True)
    return pd.concat(mods, ignore_index=True), variables


def force_iv(iv: float) -> str:
    if iv < 0.02:
        return "Inutile"
    if iv < 0.1:
        return "Faible"
    if iv < 0.3:
        return "Moyen"
    return "Fort"


def entonnoir(df: pd.DataFrame, groupe: str, cible: str = "fraude") -> pd.DataFrame:
    """Diagramme en entonnoir (funnel plot) : taux de fraude de chaque entité (gestionnaire, apporteur…)
    comparé aux limites de contrôle à 95 % et 99,8 % autour du taux moyen, qui dépendent du volume.
    Une entité hors des limites a un taux anormal compte tenu de son volume."""
    p0 = df[cible].mean()
    g = df.groupby(groupe)[cible].agg(["sum", "count"]).rename(columns={"sum": "nb_fraudes", "count": "nb_dossiers"})
    g["taux_fraude"] = g["nb_fraudes"] / g["nb_dossiers"]
    # Écart-type binomial : plus une entité traite de dossiers, plus son taux doit être proche
    # de la moyenne. Les limites s'écartent donc pour les petits volumes (forme d'entonnoir).
    se = np.sqrt(p0 * (1 - p0) / g["nb_dossiers"])
    g["limite_95_haut"], g["limite_95_bas"] = p0 + 1.96 * se, (p0 - 1.96 * se).clip(lower=0)
    g["limite_998_haut"], g["limite_998_bas"] = p0 + 3.09 * se, (p0 - 3.09 * se).clip(lower=0)
    g["z_score"] = (g["taux_fraude"] - p0) / se
    g["statut"] = np.select([g["taux_fraude"] > g["limite_998_haut"], g["taux_fraude"] > g["limite_95_haut"],
                             g["taux_fraude"] < g["limite_95_bas"]],
                            ["Anormalement élevé", "À surveiller", "Faible"], "Dans la norme")
    g["taux_moyen"] = p0
    return g.reset_index()
