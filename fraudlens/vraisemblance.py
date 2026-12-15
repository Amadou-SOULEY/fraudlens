"""Contrôle de vraisemblance des circonstances déclarées, à partir des accidents réels (BAAC).

Pour un sinistre déclaré (date, heure, département, luminosité, météo, type de collision, nombre
de véhicules), on mesure à quel point cette combinaison est fréquente parmi les accidents réels
enregistrés par les forces de l'ordre. Une déclaration « plein jour à 2 h du matin en décembre » ou
« neige à Marseille en juillet » n'est pas une preuve de fraude, mais un motif de vérification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sources.baac import COLLISION, LUMINOSITE, METEO

SEUILS = {"lum": 0.02, "atm": 0.005, "col": 0.01, "creneau": 0.15}


def accidents(carac: pd.DataFrame, vehicules: pd.DataFrame, usagers: pd.DataFrame | None = None) -> pd.DataFrame:
    """Un accident par ligne, avec le nombre de véhicules impliqués et la gravité."""
    nbv = vehicules.groupby("num_acc").size().rename("nb_vehicules")
    a = carac.merge(nbv, left_on="num_acc", right_index=True, how="left")
    a["nb_vehicules"] = a["nb_vehicules"].fillna(1).astype(int)
    if usagers is not None and len(usagers):
        g = usagers.groupby("num_acc")["grav"].agg(
            nb_tues=lambda s: int((s == 2).sum()), nb_hospitalises=lambda s: int((s == 3).sum()),
            nb_blesses_legers=lambda s: int((s == 4).sum()))
        a = a.merge(g, left_on="num_acc", right_index=True, how="left")
    return a


def _nbv_classe(n: pd.Series) -> pd.Series:
    return np.select([n <= 1, n == 2], ["1", "2"], "3+")


def references(acc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    a = acc.dropna(subset=["heure", "mois"]).copy()
    a["nbv"] = _nbv_classe(a["nb_vehicules"])
    out = {}
    # P(luminosité | mois, heure) au niveau national
    t = a.dropna(subset=["lum"]).groupby(["mois", "heure", "lum"]).size().rename("n").reset_index()
    t["p"] = t["n"] / t.groupby(["mois", "heure"])["n"].transform("sum")
    out["ref_luminosite"] = t
    # P(météo | département, mois), lissée vers la distribution nationale du mois
    t = a.dropna(subset=["atm"]).groupby(["dep", "mois", "atm"]).size().rename("n").reset_index()
    nat = a.dropna(subset=["atm"]).groupby(["mois", "atm"]).size().rename("n_nat").reset_index()
    nat["p_nat"] = nat["n_nat"] / nat.groupby("mois")["n_nat"].transform("sum")
    t = t.merge(nat[["mois", "atm", "p_nat"]], on=["mois", "atm"], how="left")
    tot = t.groupby(["dep", "mois"])["n"].transform("sum")
    # Lissage : un département avec peu d'accidents en un mois donné aurait des probabilités
    # instables. On mélange sa distribution avec la nationale, pondérée comme 50 accidents.
    k = 50  # poids de la distribution nationale (en nombre d'accidents équivalents)
    t["p"] = (t["n"] + k * t["p_nat"]) / (tot + k)
    out["ref_meteo"] = t
    out["ref_meteo_national"] = nat
    # P(type de collision | nombre de véhicules)
    t = a.dropna(subset=["col"]).groupby(["nbv", "col"]).size().rename("n").reset_index()
    t["p"] = t["n"] / t.groupby("nbv")["n"].transform("sum")
    out["ref_collision"] = t
    # Fréquence relative des créneaux (jour de semaine × heure) : rapport à la moyenne des créneaux
    t = a.groupby(["jour_semaine", "heure"]).size().rename("n").reset_index()
    t["indice"] = t["n"] / t["n"].mean()
    out["ref_creneau"] = t
    return out


def controler(sin: pd.DataFrame, refs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ajoute à chaque sinistre la probabilité observée de ses circonstances et les incohérences."""
    s = sin.copy()
    s["nbv"] = _nbv_classe(s["nb_vehicules"])
    s = s.merge(refs["ref_luminosite"][["mois", "heure", "lum", "p"]].rename(columns={"p": "p_lum"}),
                on=["mois", "heure", "lum"], how="left")
    m = refs["ref_meteo"][["dep", "mois", "atm", "p"]].rename(columns={"p": "p_atm"})
    s = s.merge(m, on=["dep", "mois", "atm"], how="left")
    nat = refs["ref_meteo_national"][["mois", "atm", "p_nat"]]
    s = s.merge(nat, on=["mois", "atm"], how="left")
    s["p_atm"] = s["p_atm"].fillna(s["p_nat"] * 0.5)
    s = s.merge(refs["ref_collision"][["nbv", "col", "p"]].rename(columns={"p": "p_col"}), on=["nbv", "col"],
                how="left")
    s = s.merge(refs["ref_creneau"][["jour_semaine", "heure", "indice"]].rename(columns={"indice": "indice_creneau"}),
                on=["jour_semaine", "heure"], how="left")
    for c in ["p_lum", "p_atm", "p_col"]:
        s[c] = s[c].fillna(0.0)
    s["indice_creneau"] = s["indice_creneau"].fillna(0.0)
    # Une circonstance est jugée invraisemblable si elle est très rare dans les accidents réels.
    s["v_luminosite"] = s["p_lum"] < SEUILS["lum"]
    s["v_meteo"] = s["p_atm"] < SEUILS["atm"]
    s["v_collision"] = s["p_col"] < SEUILS["col"]
    s["v_creneau"] = s["indice_creneau"] < SEUILS["creneau"]
    s["nb_invraisemblances"] = s[["v_luminosite", "v_meteo", "v_collision", "v_creneau"]].sum(axis=1)
    eps = 1e-4
    # Indice global : somme des -log10(probabilité). Une probabilité de 1/1000 ajoute 3 points.
    s["indice_invraisemblance"] = (-np.log10(s["p_lum"] + eps) - np.log10(s["p_atm"] + eps)
                                   - np.log10(s["p_col"] + eps)).round(2)
    s["motifs_vraisemblance"] = s.apply(_motifs, axis=1)
    return s.drop(columns=["nbv", "p_nat"])


def _motifs(r) -> str:
    m = []
    if r.v_luminosite:
        m.append(f"« {LUMINOSITE.get(r.lum, r.lum)} » à {r.heure} h en mois {r.mois} "
                 f"(observé dans {r.p_lum:.1%} des accidents réels)")
    if r.v_meteo:
        m.append(f"météo « {METEO.get(r.atm, r.atm)} » dans le {r.dep} en mois {r.mois} "
                 f"({r.p_atm:.2%} des accidents réels)")
    if r.v_collision:
        m.append(f"collision « {COLLISION.get(r.col, r.col)} » avec {r.nb_vehicules} véhicule(s) "
                 f"({r.p_col:.1%} des accidents réels)")
    if r.v_creneau:
        m.append(f"créneau horaire très rare ({r.heure} h)")
    return " ; ".join(m)
