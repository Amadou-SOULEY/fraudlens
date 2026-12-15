"""Règles métier de détection.

Chaque règle traduit un signal connu des enquêteurs fraude en condition lisible sur le dossier.
Elle porte un poids (1 = signal faible, 3 = signal fort) fixé à dire d'expert, puis sa performance
réelle est mesurée sur les données (taux de déclenchement, précision, lift, part des fraudes
captées). Une règle dont le lift est inférieur à 1 sur l'historique est signalée « à revoir » :
c'est le dialogue entre l'intuition métier et la donnée que le dispositif doit organiser.

Le score règles d'un dossier est la somme des poids des règles déclenchées.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Regle:
    code: str
    libelle: str
    famille: str
    poids: int
    justification: str
    condition: Callable[[pd.DataFrame], pd.Series]


def _in(col, vals):
    return lambda d: d[col].isin(vals)


REGLES: list[Regle] = [
    Regle("R01", "Accident dans les 15 jours suivant la souscription", "Contrat", 3,
          "Souscrire un contrat pour couvrir un dommage déjà survenu ou programmé : sinistre très précoce.",
          _in("delai_souscription_accident", ["1-7 j", "8-15 j"])),
    Regle("R02", "Accident le jour même de la souscription", "Contrat", 2,
          "Délai nul entre souscription et accident : contrat possiblement souscrit après les faits.",
          _in("delai_souscription_accident", ["Aucun"])),
    Regle("R03", "Déclaration dans les 30 jours suivant la souscription", "Contrat", 2,
          "Sinistre déclaré pendant le premier mois du contrat.",
          _in("delai_souscription_declaration", ["1-7 j", "8-15 j", "15-30 j"])),
    Regle("R04", "Changement d'adresse moins de 6 mois avant la déclaration", "Assuré", 3,
          "Changement d'adresse juste avant le sinistre : préparation d'une fraude ou d'une disparition.",
          _in("changement_adresse", ["< 6 mois"])),
    Regle("R05", "Changement d'adresse 1 à 3 ans avant la déclaration", "Assuré", 1,
          "Mobilité récente de l'assuré, signal faible à croiser avec d'autres.",
          _in("changement_adresse", ["1 an", "2-3 ans"])),
    Regle("R06", "Assuré responsable sans témoin ni rapport de police", "Circonstances", 1,
          "Aucun élément tiers ne permet de vérifier les circonstances déclarées.",
          lambda d: (d["responsabilite"] == "Assuré responsable") & (d["temoin"] == "Non")
          & (d["rapport_police"] == "Non")),
    Regle("R07", "Assuré responsable avec garantie dommages (Collision ou Tous risques)", "Circonstances", 2,
          "L'assuré se fait indemniser son propre véhicule : c'est là que l'intérêt à frauder est le plus direct.",
          lambda d: (d["responsabilite"] == "Assuré responsable") & d["garantie"].isin(["Collision", "Tous risques"])),
    Regle("R08", "Véhicule de plus de 7 ans assuré en Tous risques", "Véhicule", 2,
          "La garantie Tous risques d'un véhicule ancien peut dépasser sa valeur : intérêt à la perte totale.",
          lambda d: (d["age_vehicule"] == "> 7 ans") & (d["garantie"] == "Tous risques")),
    Regle("R09", "Véhicule de forte valeur (plus de 69 k$)", "Véhicule", 1,
          "Montants en jeu élevés.", _in("prix_vehicule", ["> 69 k$"])),
    Regle("R10", "Contrat incohérent avec la catégorie du véhicule", "Contrat", 2,
          "Type de contrat et véhicule assuré ne correspondent pas : fausse déclaration possible à la souscription.",
          lambda d: d["incoherence_contrat_vehicule"].fillna(False).astype(bool)),
    Regle("R11", "Jeune assuré (16-25 ans) avec véhicule sportif ou de plus de 40 k$", "Assuré", 2,
          "Profil à risque et véhicule à forte valeur.",
          lambda d: d["tranche_age_assure"].isin(["16-17", "18-20", "21-25"])
          & (d["categorie_vehicule"].eq("Sportive") | d["prix_vehicule"].isin(["40-59 k$", "60-69 k$", "> 69 k$"]))),
    Regle("R12", "Plus de 5 compléments de déclaration", "Gestion", 1,
          "Déclaration enrichie à plusieurs reprises : version des faits qui évolue.",
          _in("nb_complements", ["> 5"])),
    Regle("R13", "Plus de 4 sinistres antérieurs", "Assuré", 1,
          "Sinistralité répétée.", _in("nb_sinistres_anterieurs", ["> 4"])),
    Regle("R14", "Déclaration plus de 30 jours après l'accident", "Gestion", 1,
          "Déclaration tardive : les vérifications deviennent difficiles.",
          lambda d: d["delai_declaration_jours"].fillna(0) > 30),
    Regle("R15", "Accident le week-end en zone rurale", "Circonstances", 1,
          "Peu de témoins potentiels, circonstances difficiles à vérifier.",
          lambda d: d["accident_week_end"].fillna(False).astype(bool) & (d["zone"] == "Rurale")),
    Regle("R16", "Véhicule de plus de 7 ans d'une valeur de plus de 40 k$", "Véhicule", 1,
          "Valeur déclarée élevée pour un véhicule ancien : surévaluation possible à la souscription.",
          lambda d: (d["age_vehicule"] == "> 7 ans") & d["prix_vehicule"].isin(["40-59 k$", "60-69 k$", "> 69 k$"])),
    Regle("R17", "Franchise minimale (300 $)", "Contrat", 1,
          "Reste à charge minimal : l'assuré maximise l'indemnisation de chaque sinistre.",
          lambda d: d["franchise"] == 300),
]


# Applique toutes les règles : une colonne booléenne par règle, une ligne par dossier.
def evaluer(df: pd.DataFrame) -> pd.DataFrame:
    """Matrice booléenne dossiers × règles (index = id_dossier)."""
    m = pd.DataFrame({r.code: r.condition(df).fillna(False).astype(bool).values for r in REGLES},
                     index=df["id_dossier"].values)
    m.index.name = "id_dossier"
    return m


def score(matrice: pd.DataFrame) -> pd.Series:
    poids = pd.Series({r.code: r.poids for r in REGLES})
    return matrice.astype(int).mul(poids).sum(axis=1)


def motifs(matrice: pd.DataFrame) -> pd.Series:
    lib = {r.code: r.libelle for r in REGLES}
    return matrice.apply(lambda row: " ; ".join(f"{c} {lib[c]}" for c in row.index[row.values]), axis=1)


# Mesure, pour chaque règle, ce qu'elle apporte réellement : combien de dossiers elle touche,
# quelle part sont des fraudes (précision), combien de fois mieux que la moyenne (lift) et quelle
# part des fraudes elle capte (rappel).
def performance(matrice: pd.DataFrame, fraude: pd.Series, echantillon: str) -> pd.DataFrame:
    fraude = fraude.astype(int).values
    taux = fraude.mean()
    lignes = []
    for r in REGLES:
        m = matrice[r.code].values
        n = int(m.sum())
        nf = int(fraude[m].sum()) if n else 0
        prec = nf / n if n else None
        lignes.append({"echantillon": echantillon, "code": r.code, "nb_declenchements": n,
                       "taux_declenchement": round(n / len(m), 4), "nb_fraudes_captees": nf,
                       "precision": round(prec, 4) if prec is not None else None,
                       "lift": round(prec / taux, 2) if prec is not None and taux else None,
                       "rappel": round(nf / fraude.sum(), 4) if fraude.sum() else None})
    perf = pd.DataFrame(lignes)
    perf["avis"] = perf.apply(_avis, axis=1)
    return perf


def _avis(r) -> str:
    if r.nb_declenchements < 10:
        return "Trop rare pour conclure"
    if r.lift is None or r.lift < 1:
        return "À revoir (moins de fraude que la moyenne)"
    if r.lift >= 2:
        return "Discriminante"
    return "Signal faible"


def catalogue() -> pd.DataFrame:
    return pd.DataFrame([{"code": r.code, "libelle": r.libelle, "famille": r.famille, "poids": r.poids,
                          "justification": r.justification} for r in REGLES])
