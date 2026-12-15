"""Sinistres automobiles labellisés : base « Vehicle Insurance Claim Fraud » (Angoss / Oracle).

15 420 sinistres réels anonymisés d'un assureur américain (1994-1996), dont environ 6 % reconnus
frauduleux après enquête. C'est la seule base publique de sinistres auto avec un label fraude ;
il n'existe pas d'équivalent français ouvert.

Le chargement se fait en trois temps :
1. `brut_angoss` : le fichier tel quel (toutes colonnes en texte), pour la traçabilité ;
2. contrôle de structure (colonnes attendues, volumétrie) avant toute transformation ;
3. `sinistres` : données normalisées (noms français, modalités traduites, types, variables dérivées).
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

COLONNES_BRUTES = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea", "DayOfWeekClaimed", "MonthClaimed",
    "WeekOfMonthClaimed", "Sex", "MaritalStatus", "Age", "Fault", "PolicyType", "VehicleCategory",
    "VehiclePrice", "FraudFound_P", "PolicyNumber", "RepNumber", "Deductible", "DriverRating",
    "Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle", "AgeOfPolicyHolder",
    "PoliceReportFiled", "WitnessPresent", "AgentType", "NumberOfSuppliments", "AddressChange_Claim",
    "NumberOfCars", "Year", "BasePolicy",
]

RENOMMAGE = {
    "PolicyNumber": "id_dossier", "Year": "annee", "Month": "mois_accident", "WeekOfMonth": "semaine_accident",
    "DayOfWeek": "jour_accident", "MonthClaimed": "mois_declaration", "WeekOfMonthClaimed": "semaine_declaration",
    "DayOfWeekClaimed": "jour_declaration", "Make": "marque", "AccidentArea": "zone",
    "Sex": "sexe", "MaritalStatus": "situation_familiale", "Age": "age_conducteur",
    "AgeOfPolicyHolder": "tranche_age_assure", "Fault": "responsabilite", "PolicyType": "type_contrat",
    "VehicleCategory": "categorie_vehicule", "VehiclePrice": "prix_vehicule", "AgeOfVehicle": "age_vehicule",
    "BasePolicy": "garantie", "Deductible": "franchise", "DriverRating": "note_conducteur",
    "Days_Policy_Accident": "delai_souscription_accident", "Days_Policy_Claim": "delai_souscription_declaration",
    "PastNumberOfClaims": "nb_sinistres_anterieurs", "PoliceReportFiled": "rapport_police",
    "WitnessPresent": "temoin", "AgentType": "type_apporteur", "NumberOfSuppliments": "nb_complements",
    "AddressChange_Claim": "changement_adresse", "NumberOfCars": "nb_vehicules", "RepNumber": "id_gestionnaire",
    "FraudFound_P": "fraude",
}

MOIS = {m: i for i, m in enumerate(calendar.month_abbr) if m}
JOURS = {d: i for i, d in enumerate(calendar.day_name, start=1)}
JOURS_FR = {1: "Lundi", 2: "Mardi", 3: "Mercredi", 4: "Jeudi", 5: "Vendredi", 6: "Samedi", 7: "Dimanche"}

# Traductions des modalités (domaine de valeurs attendu = clés de chaque dictionnaire)
MODALITES: dict[str, dict[str, str]] = {
    "zone": {"Urban": "Urbaine", "Rural": "Rurale"},
    "sexe": {"Male": "Homme", "Female": "Femme"},
    "situation_familiale": {"Single": "Célibataire", "Married": "Marié(e)", "Widow": "Veuf(ve)",
                            "Divorced": "Divorcé(e)"},
    "responsabilite": {"Policy Holder": "Assuré responsable", "Third Party": "Tiers responsable"},
    "categorie_vehicule": {"Sedan": "Berline", "Sport": "Sportive", "Utility": "Utilitaire"},
    "garantie": {"Liability": "Responsabilité civile", "Collision": "Collision", "All Perils": "Tous risques"},
    "prix_vehicule": {"less than 20000": "< 20 k$", "20000 to 29000": "20-29 k$", "30000 to 39000": "30-39 k$",
                      "40000 to 59000": "40-59 k$", "60000 to 69000": "60-69 k$", "more than 69000": "> 69 k$"},
    "age_vehicule": {"new": "Neuf", "2 years": "2 ans", "3 years": "3 ans", "4 years": "4 ans", "5 years": "5 ans",
                     "6 years": "6 ans", "7 years": "7 ans", "more than 7": "> 7 ans"},
    "tranche_age_assure": {"16 to 17": "16-17", "18 to 20": "18-20", "21 to 25": "21-25", "26 to 30": "26-30",
                           "31 to 35": "31-35", "36 to 40": "36-40", "41 to 50": "41-50", "51 to 65": "51-65",
                           "over 65": "> 65"},
    "delai_souscription_accident": {"none": "Aucun", "1 to 7": "1-7 j", "8 to 15": "8-15 j", "15 to 30": "15-30 j",
                                    "more than 30": "> 30 j"},
    "delai_souscription_declaration": {"none": "Aucun", "1 to 7": "1-7 j", "8 to 15": "8-15 j",
                                       "15 to 30": "15-30 j", "more than 30": "> 30 j"},
    "nb_sinistres_anterieurs": {"none": "Aucun", "1": "1", "2 to 4": "2-4", "more than 4": "> 4"},
    "rapport_police": {"Yes": "Oui", "No": "Non"},
    "temoin": {"Yes": "Oui", "No": "Non"},
    "type_apporteur": {"Internal": "Interne", "External": "Externe"},
    "nb_complements": {"none": "Aucun", "1 to 2": "1-2", "3 to 5": "3-5", "more than 5": "> 5"},
    "changement_adresse": {"no change": "Aucun", "under 6 months": "< 6 mois", "1 year": "1 an",
                           "2 to 3 years": "2-3 ans", "4 to 8 years": "4-8 ans"},
    "nb_vehicules": {"1 vehicle": "1", "2 vehicles": "2", "3 to 4": "3-4", "5 to 8": "5-8", "more than 8": "> 8"},
}

TYPE_CONTRAT_CATEGORIE = {"Sedan": "Berline", "Sport": "Sportive", "Utility": "Utilitaire"}
TYPE_CONTRAT_GARANTIE = {"Liability": "Responsabilité civile", "Collision": "Collision",
                         "All Perils": "Tous risques"}

# Bornes de la tranche d'âge de l'assuré, pour les contrôles de cohérence avec l'âge du conducteur
BORNES_AGE = {"16-17": (16, 17), "18-20": (18, 20), "21-25": (21, 25), "26-30": (26, 30), "31-35": (31, 35),
              "36-40": (36, 40), "41-50": (41, 50), "51-65": (51, 65), "> 65": (66, 120)}

# Ordre d'affichage des modalités ordinales
ORDRES = {k: list(v.values()) for k, v in MODALITES.items()}


def lire_brut(fichier: Path) -> pd.DataFrame:
    return pd.read_csv(fichier, dtype=str, keep_default_na=False)


def controle_structure(brut: pd.DataFrame, nb_attendu: int | None = None) -> list[str]:
    """Erreurs bloquantes de structure (avant toute transformation)."""
    erreurs = []
    manquantes = [c for c in COLONNES_BRUTES if c not in brut.columns]
    if manquantes:
        erreurs.append(f"Colonnes manquantes : {', '.join(manquantes)}")
    inattendues = [c for c in brut.columns if c not in COLONNES_BRUTES]
    if inattendues:
        erreurs.append(f"Colonnes inattendues : {', '.join(inattendues)}")
    if nb_attendu and abs(len(brut) - nb_attendu) > 0.01 * nb_attendu:
        erreurs.append(f"Volumétrie inattendue : {len(brut)} lignes pour {nb_attendu} attendues")
    return erreurs


def _date_semaine(annee: int, mois: int, semaine: int, jour: int) -> date | None:
    """Date approchée à partir de (année, mois, n° de semaine dans le mois, jour de la semaine 1-7).

    La semaine 1 est celle qui contient le 1er du mois (convention de la base source)."""
    try:
        premier = date(annee, mois, 1)
    except ValueError:
        return None
    debut_semaine1 = premier - timedelta(days=premier.isoweekday() - 1)
    d = debut_semaine1 + timedelta(weeks=semaine - 1, days=jour - 1)
    dernier = date(annee, mois, calendar.monthrange(annee, mois)[1])
    return min(max(d, premier), dernier)


def normaliser(brut: pd.DataFrame) -> pd.DataFrame:
    """Normalise la base brute. Les valeurs hors domaine sont conservées telles quelles : les contrôles
    qualité les détectent ensuite (on ne corrige pas en silence)."""
    # 1. Noms de colonnes en français (le fichier brut reste intact dans brut_angoss).
    df = brut.rename(columns=RENOMMAGE).copy()
    # 2. Traduction des modalités. Une valeur inconnue est gardée telle quelle : le contrôle A04
    # la signalera, au lieu d'une correction silencieuse qui masquerait le problème.
    for col, mapping in MODALITES.items():
        df[col] = df[col].map(lambda v, m=mapping: m.get(v, v))
    # 3. Typage. errors="coerce" transforme une valeur non numérique en vide, que les contrôles repèrent.
    for col in ["id_dossier", "annee", "semaine_accident", "semaine_declaration", "age_conducteur",
                "id_gestionnaire", "franchise", "note_conducteur", "fraude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    # Mois (« Jan ») et jours (« Monday ») en nombres. Le « 0 » présent dans la source devient vide.
    df["mois_accident"] = df["mois_accident"].map(MOIS).astype("Int64")
    df["mois_declaration"] = df["mois_declaration"].map(MOIS).astype("Int64")
    df["jour_accident"] = df["jour_accident"].map(JOURS).astype("Int64")
    df["jour_declaration"] = df["jour_declaration"].map(JOURS).astype("Int64")
    # Fautes d'orthographe connues de la base d'origine.
    df["marque"] = df["marque"].replace({"Accura": "Acura", "Nisson": "Nissan", "Mecedes": "Mercedes",
                                         "Porche": "Porsche"})
    # Le type de contrat « Sedan - Collision » contient deux informations : on les isole pour
    # contrôler leur cohérence avec la catégorie du véhicule (A07) et la garantie (A08).
    tc = df["type_contrat"].str.split(" - ", n=1, expand=True)
    df["type_contrat_categorie"] = tc[0].map(TYPE_CONTRAT_CATEGORIE)
    df["type_contrat_garantie"] = tc[1].map(TYPE_CONTRAT_GARANTIE) if tc.shape[1] > 1 else None

    # 4. Variables dérivées. La base ne donne pas de dates exactes mais (mois, semaine du mois, jour) :
    # on reconstitue une date approchée, à quelques jours près, suffisante pour un délai de déclaration.
    # Dates approchées et délai de déclaration
    def dates(r):
        if pd.isna(r.annee) or pd.isna(r.mois_accident) or pd.isna(r.jour_accident):
            return pd.Series([pd.NaT, pd.NaT])
        da = _date_semaine(int(r.annee), int(r.mois_accident), int(r.semaine_accident), int(r.jour_accident))
        if pd.isna(r.mois_declaration) or pd.isna(r.jour_declaration):
            return pd.Series([da, pd.NaT])
        # Un sinistre de décembre déclaré en janvier est déclaré l'année suivante.
        an_decl = int(r.annee) + (1 if int(r.mois_declaration) < int(r.mois_accident) else 0)
        dd = _date_semaine(an_decl, int(r.mois_declaration), int(r.semaine_declaration), int(r.jour_declaration))
        return pd.Series([da, dd])

    df[["date_accident", "date_declaration"]] = df.apply(dates, axis=1)
    df["date_accident"] = pd.to_datetime(df["date_accident"])
    df["date_declaration"] = pd.to_datetime(df["date_declaration"])
    df["delai_declaration_jours"] = (df["date_declaration"] - df["date_accident"]).dt.days.astype("Int64")
    df["accident_week_end"] = df["jour_accident"].isin([6, 7])
    df["declaration_week_end"] = df["jour_declaration"].isin([6, 7])
    df["libelle_jour_accident"] = df["jour_accident"].map(JOURS_FR)
    ordre = ["id_dossier", "annee", "date_accident", "date_declaration", "delai_declaration_jours"]
    return df[ordre + [c for c in df.columns if c not in ordre]]


def cle_age_incoherente(df: pd.DataFrame) -> pd.Series:
    """Âge du conducteur renseigné (> 0) mais en dehors de la tranche d'âge de l'assuré (± 5 ans de tolérance)."""
    def hors(r):
        b = BORNES_AGE.get(r.tranche_age_assure)
        if b is None or pd.isna(r.age_conducteur) or r.age_conducteur == 0:
            return False
        return not (b[0] - 5 <= r.age_conducteur <= b[1] + 5)
    return df.apply(hors, axis=1)


def domaine_invalide(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (dossier, colonne) dont la valeur sort du domaine attendu."""
    out = []
    for col, mapping in MODALITES.items():
        attendu = set(mapping.values())
        mask = ~df[col].isin(attendu)
        for i, v in zip(df.loc[mask, "id_dossier"], df.loc[mask, col]):
            out.append((i, col, v))
    for col, (lo, hi) in {"mois_accident": (1, 12), "mois_declaration": (1, 12), "jour_accident": (1, 7),
                          "jour_declaration": (1, 7), "semaine_accident": (1, 5), "semaine_declaration": (1, 5),
                          "note_conducteur": (1, 4), "annee": (1994, 1996)}.items():
        v = df[col]
        mask = v.isna() | (v < lo) | (v > hi)
        for i, val in zip(df.loc[mask, "id_dossier"], v[mask]):
            out.append((i, col, None if pd.isna(val) else str(val)))
    return pd.DataFrame(out, columns=["id_dossier", "colonne", "valeur"])


def fixture(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Petit jeu au format brut Angoss, pour les tests (valeurs plausibles, défauts connus injectés)."""
    rng = np.random.default_rng(seed)

    def pick(vals, p=None, size=n):
        return rng.choice(vals, size=size, p=p)

    mois = list(MOIS)
    jours = list(JOURS)
    fraude = rng.random(n) < 0.08
    df = pd.DataFrame({
        "Month": pick(mois), "WeekOfMonth": rng.integers(1, 6, n).astype(str), "DayOfWeek": pick(jours),
        "Make": pick(["Honda", "Toyota", "Pontiac", "Mazda", "Chevrolet", "Accura", "Ford", "VW"]),
        "AccidentArea": pick(["Urban", "Rural"], [0.9, 0.1]),
        "DayOfWeekClaimed": pick(jours), "MonthClaimed": pick(mois), "WeekOfMonthClaimed": rng.integers(1, 6, n)
        .astype(str), "Sex": pick(["Male", "Female"], [0.84, 0.16]),
        "MaritalStatus": pick(["Single", "Married", "Widow", "Divorced"], [0.3, 0.68, 0.01, 0.01]),
        "Age": rng.integers(18, 80, n).astype(str),
        "Fault": np.where(fraude, pick(["Policy Holder", "Third Party"], [0.95, 0.05]),
                          pick(["Policy Holder", "Third Party"], [0.7, 0.3])),
        "PolicyType": pick(["Sedan - Collision", "Sedan - Liability", "Sedan - All Perils", "Sport - Collision",
                            "Utility - All Perils"]),
        "VehiclePrice": pick(list(MODALITES["prix_vehicule"])),
        "FraudFound_P": fraude.astype(int).astype(str),
        "PolicyNumber": np.arange(1, n + 1).astype(str),
        "RepNumber": rng.integers(1, 17, n).astype(str),
        "Deductible": pick(["300", "400", "500", "700"], [0.01, 0.95, 0.03, 0.01]),
        "DriverRating": rng.integers(1, 5, n).astype(str),
        "Days_Policy_Accident": pick(list(MODALITES["delai_souscription_accident"]), [0.01, 0.01, 0.01, 0.01, 0.96]),
        "Days_Policy_Claim": pick(["none", "8 to 15", "15 to 30", "more than 30"], [0.01, 0.01, 0.01, 0.97]),
        "PastNumberOfClaims": pick(list(MODALITES["nb_sinistres_anterieurs"])),
        "AgeOfVehicle": pick(list(MODALITES["age_vehicule"])),
        "AgeOfPolicyHolder": pick(list(MODALITES["tranche_age_assure"])),
        "PoliceReportFiled": pick(["Yes", "No"], [0.03, 0.97]), "WitnessPresent": pick(["Yes", "No"], [0.01, 0.99]),
        "AgentType": pick(["Internal", "External"], [0.02, 0.98]),
        "NumberOfSuppliments": pick(list(MODALITES["nb_complements"])),
        "AddressChange_Claim": np.where(fraude & (rng.random(n) < 0.2), "under 6 months",
                                        pick(["no change", "1 year", "2 to 3 years", "4 to 8 years"],
                                             [0.93, 0.01, 0.04, 0.02])),
        "NumberOfCars": pick(list(MODALITES["nb_vehicules"]), [0.92, 0.04, 0.03, 0.005, 0.005]),
        "Year": pick(["1994", "1995", "1996"], [0.4, 0.34, 0.26]),
        "BasePolicy": None,
    })
    df["VehicleCategory"] = df["PolicyType"].str.split(" - ").str[0]
    df["BasePolicy"] = df["PolicyType"].str.split(" - ").str[1]
    # Défauts connus de la base réelle, reproduits pour tester les contrôles
    df.loc[:9, "Age"] = "0"
    df.loc[10:14, "VehicleCategory"] = "Sedan"
    df.loc[10:14, "PolicyType"] = "Sport - Liability"
    df.loc[10:14, "BasePolicy"] = "Liability"
    df.loc[20, ["DayOfWeekClaimed", "MonthClaimed"]] = "0"
    return df[COLONNES_BRUTES]
