"""Contrôles qualité des trois sources.

Chaque contrôle est déclaré une fois (code, libellé, source, dimension, gravité, description) et
renvoie les lignes en anomalie. Le moteur enregistre le résultat de chaque exécution :
`controles_resultats` (synthèse) et `controles_anomalies` (détail ligne à ligne).

Gravités :
- BLOQUANT : la ligne est écartée du jeu « prêt analyste » (table `rejets`, avec le motif) ;
- MAJEUR   : la ligne est conservée mais signalée, la valeur fautive est neutralisée si besoin ;
- INFO     : indicateur de suivi, sans action sur la donnée.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .sources import angoss, baac, sirene


@dataclass(frozen=True)
class Controle:
    code: str
    libelle: str
    source: str
    dimension: str
    gravite: str
    description: str
    func: Callable[[dict[str, pd.DataFrame]], pd.DataFrame]
    table: str


# Registre des contrôles : le décorateur @controle y ajoute chaque fonction déclarée plus bas.
# Ajouter un contrôle = écrire une fonction qui renvoie les lignes en anomalie, rien d'autre.
CONTROLES: list[Controle] = []


def controle(code, libelle, source, table, dimension, gravite, description):
    def deco(f):
        CONTROLES.append(Controle(code, libelle, source, dimension, gravite, description, f, table))
        return f
    return deco


# Met en forme les lignes en anomalie : une clé (identifiant de la ligne) et un détail lisible.
def _res(df: pd.DataFrame, cle: str, detail) -> pd.DataFrame:
    if callable(detail):
        det = df.apply(detail, axis=1) if len(df) else pd.Series(dtype=str)
    else:
        det = pd.Series([detail] * len(df), index=df.index, dtype=object)
    return pd.DataFrame({"cle": df[cle].astype(str).values, "detail": det.astype(str).values})


# ---------------------------------------------------------------------------- sinistres (Angoss)

@controle("A01", "Identifiant de dossier unique", "angoss", "sinistres", "Unicité", "BLOQUANT",
          "Chaque numéro de contrat (PolicyNumber) doit apparaître une seule fois.")
def _a01(t):
    s = t["sinistres"]
    d = s[s["id_dossier"].duplicated(keep=False) | s["id_dossier"].isna()]
    return _res(d, "id_dossier", "Identifiant dupliqué ou vide")


@controle("A02", "Label fraude renseigné (0 ou 1)", "angoss", "sinistres", "Validité", "BLOQUANT",
          "La variable cible doit valoir 0 ou 1, sinon le dossier ne peut servir ni à l'apprentissage "
          "ni à l'évaluation.")
def _a02(t):
    s = t["sinistres"]
    return _res(s[~s["fraude"].isin([0, 1])], "id_dossier", lambda r: f"fraude = {r.fraude}")


@controle("A03", "Date de déclaration renseignée", "angoss", "sinistres", "Complétude", "BLOQUANT",
          "Le mois et le jour de déclaration doivent être renseignés : sans eux, le délai de déclaration "
          "ne peut pas être calculé.")
def _a03(t):
    s = t["sinistres"]
    return _res(s[s["date_declaration"].isna()], "id_dossier", "Mois ou jour de déclaration à 0")


@controle("A04", "Modalités dans le domaine attendu", "angoss", "sinistres", "Validité", "MAJEUR",
          "Chaque variable catégorielle doit prendre une valeur de son référentiel (ex. zone ∈ {Urbaine, "
          "Rurale}), chaque variable numérique doit rester dans ses bornes (ex. mois de 1 à 12).")
def _a04(t):
    s = t["sinistres"]
    d = angoss.domaine_invalide(s)
    d = d[~d["id_dossier"].isin(s.loc[s["date_declaration"].isna(), "id_dossier"])]  # déjà couvert par A03
    return pd.DataFrame({"cle": d["id_dossier"].astype(str), "detail": d["colonne"] + " = " + d["valeur"].astype(str)})


@controle("A05", "Âge du conducteur renseigné", "angoss", "sinistres", "Complétude", "MAJEUR",
          "Un âge de 0 an signale une valeur manquante codée 0. L'âge est neutralisé (vide) dans le jeu "
          "analyste ; la tranche d'âge de l'assuré reste disponible.")
def _a05(t):
    s = t["sinistres"]
    return _res(s[s["age_conducteur"] == 0], "id_dossier",
                lambda r: f"âge = 0, tranche assuré {r.tranche_age_assure}")


@controle("A06", "Âge cohérent avec la tranche d'âge de l'assuré", "angoss", "sinistres", "Cohérence", "INFO",
          "Âge du conducteur hors de la tranche d'âge du souscripteur (± 5 ans). Peut être légitime "
          "(conducteur différent du souscripteur), à suivre.")
def _a06(t):
    s = t["sinistres"]
    return _res(s[angoss.cle_age_incoherente(s)], "id_dossier",
                lambda r: f"âge {r.age_conducteur}, tranche {r.tranche_age_assure}")


@controle("A07", "Type de contrat cohérent avec la catégorie du véhicule", "angoss", "sinistres", "Cohérence",
          "MAJEUR", "Le type de contrat (ex. « Sport - Liability ») doit correspondre à la catégorie du véhicule "
          "assuré. Une incohérence peut révéler une erreur de saisie ou une fausse déclaration à la souscription.")
def _a07(t):
    s = t["sinistres"]
    d = s[s["type_contrat_categorie"] != s["categorie_vehicule"]]
    return _res(d, "id_dossier", lambda r: f"contrat {r.type_contrat}, véhicule {r.categorie_vehicule}")


@controle("A08", "Type de contrat cohérent avec la garantie", "angoss", "sinistres", "Cohérence", "MAJEUR",
          "La garantie de base doit être celle indiquée dans le type de contrat.")
def _a08(t):
    s = t["sinistres"]
    d = s[s["type_contrat_garantie"] != s["garantie"]]
    return _res(d, "id_dossier", lambda r: f"contrat {r.type_contrat}, garantie {r.garantie}")


@controle("A09", "Délai souscription → déclaration ≥ délai souscription → accident", "angoss", "sinistres",
          "Cohérence", "MAJEUR", "La déclaration ne peut pas précéder l'accident : la tranche de délai entre "
          "souscription et déclaration doit être au moins égale à celle entre souscription et accident.")
def _a09(t):
    s = t["sinistres"]
    rang = {"Aucun": 0, "1-7 j": 1, "8-15 j": 2, "15-30 j": 3, "> 30 j": 4}
    a = s["delai_souscription_accident"].map(rang)
    c = s["delai_souscription_declaration"].map(rang)
    d = s[(c < a) & (s["delai_souscription_accident"] != "Aucun") & (s["delai_souscription_declaration"] != "Aucun")]
    return _res(d, "id_dossier", lambda r: f"accident {r.delai_souscription_accident}, "
                                           f"déclaration {r.delai_souscription_declaration}")


@controle("A10", "Délai de déclaration plausible (0 à 365 jours)", "angoss", "sinistres", "Cohérence", "INFO",
          "Délai entre la date d'accident et la date de déclaration reconstituées. Négatif ou supérieur à "
          "un an : dates incohérentes ou approximation de la base (semaine du mois).")
def _a10(t):
    s = t["sinistres"]
    j = s["delai_declaration_jours"]
    d = s[j.notna() & ((j < 0) | (j > 365))]
    return _res(d, "id_dossier", lambda r: f"{r.delai_declaration_jours} jours")


@controle("A11", "Taux de fraude annuel stable", "angoss", "sinistres", "Stabilité", "INFO",
          "Le taux de fraude de chaque année doit rester dans ± 50 % du taux moyen : une rupture signale "
          "un changement de pratique d'enquête ou de codage, qui fausserait le modèle.")
def _a11(t):
    s = t["sinistres"]
    g = s.groupby("annee")["fraude"].mean()
    m = s["fraude"].mean()
    hors = g[(g < 0.5 * m) | (g > 1.5 * m)]
    return pd.DataFrame({"cle": hors.index.astype(str), "detail": [f"taux {v:.1%} pour {m:.1%} en moyenne"
                                                                  for v in hors]})


@controle("A12", "Label fraude présent chaque mois", "angoss", "sinistres", "Complétude", "INFO",
          "Mois (année × mois) dont le taux de fraude est inférieur à 1 % alors que la moyenne est d'environ 6 % : "
          "les dossiers de ces périodes n'ont probablement pas été enquêtés, et « non frauduleux » y signifie "
          "« non vérifié ». À prendre en compte dans l'évaluation des alertes.")
def _a12(t):
    s = t["sinistres"].dropna(subset=["annee", "mois_accident"])
    g = s.groupby(["annee", "mois_accident"])["fraude"].agg(["mean", "size"])
    bas = g[(g["mean"] < 0.01) & (g["size"] >= 50)]
    return pd.DataFrame({"cle": [f"{int(a)}-{int(m):02d}" for a, m in bas.index],
                         "detail": [f"{r['mean']:.1%} de fraude sur {int(r['size'])} dossiers" for _, r in bas.iterrows()]})


# ---------------------------------------------------------------------------- BAAC

@controle("B01", "Identifiant d'accident unique", "baac", "baac_caracteristiques", "Unicité", "BLOQUANT",
          "Num_Acc doit être unique dans le fichier des caractéristiques.")
def _b01(t):
    c = t["baac_caracteristiques"]
    return _res(c[c["num_acc"].duplicated(keep=False)], "num_acc", "Num_Acc dupliqué")


@controle("B02", "Véhicules rattachés à un accident connu", "baac", "baac_vehicules", "Intégrité référentielle",
          "BLOQUANT", "Chaque véhicule doit référencer un accident présent dans le fichier des caractéristiques.")
def _b02(t):
    v = t["baac_vehicules"]
    d = v[~v["num_acc"].isin(t["baac_caracteristiques"]["num_acc"])]
    return _res(d, "num_acc", "Accident absent des caractéristiques")


@controle("B03", "Usagers rattachés à un véhicule connu", "baac", "baac_usagers", "Intégrité référentielle",
          "MAJEUR", "Chaque usager doit référencer un véhicule (Num_Acc, num_veh) du fichier des véhicules.")
def _b03(t):
    u, v = t["baac_usagers"], t["baac_vehicules"]
    cles = set(zip(v["num_acc"], v["num_veh"]))
    d = u[[k not in cles for k in zip(u["num_acc"], u["num_veh"])]]
    return _res(d, "num_acc", lambda r: f"véhicule {r.num_veh} inconnu")


@controle("B04", "Heure de l'accident valide", "baac", "baac_caracteristiques", "Validité", "MAJEUR",
          "Le champ hrmn doit être au format HH:MM, avec une heure de 0 à 23 et des minutes de 0 à 59.")
def _b04(t):
    c = t["baac_caracteristiques"]
    d = c[c["heure"].isna() | (c["heure"] > 23) | (c["minute"] > 59)]
    return _res(d, "num_acc", lambda r: f"hrmn = {r.hrmn_brut}")


@controle("B05", "Date de l'accident valide", "baac", "baac_caracteristiques", "Validité", "BLOQUANT",
          "Jour, mois et année doivent former une date valide de l'année du fichier.")
def _b05(t):
    c = t["baac_caracteristiques"]
    d = c[c["date_accident"].isna() | (c["an"] != c["annee"])]
    return _res(d, "num_acc", lambda r: f"{r.jour}/{r.mois}/{r.an}")


@controle("B06", "Coordonnées GPS en France", "baac", "baac_caracteristiques", "Validité", "INFO",
          "Pour la métropole, latitude entre 41 et 51,5 et longitude entre -5,5 et 10.")
def _b06(t):
    c = t["baac_caracteristiques"]
    metro = ~c["dep"].str.startswith("97")
    d = c[metro & ~(c["lat"].between(41, 51.5) & c["lon"].between(-5.5, 10))]
    return _res(d, "num_acc", lambda r: f"({r.lat}, {r.lon}) dép. {r.dep}")


@controle("B07", "Conditions de l'accident renseignées", "baac", "baac_caracteristiques", "Complétude", "INFO",
          "Luminosité, conditions atmosphériques et type de collision : la valeur -1 (non renseigné) "
          "empêche le contrôle de vraisemblance.")
def _b07(t):
    c = t["baac_caracteristiques"]
    d = c[c["lum"].isna() | c["atm"].isna() | c["col"].isna()]
    return _res(d, "num_acc", lambda r: ", ".join(k for k in ["lum", "atm", "col"] if pd.isna(r[k])))


@controle("B08", "Luminosité cohérente avec l'heure", "baac", "baac_caracteristiques", "Cohérence", "INFO",
          "« Plein jour » déclaré entre 23 h et 4 h, ou « nuit » entre 11 h et 15 h : saisie probablement erronée.")
def _b08(t):
    c = t["baac_caracteristiques"]
    h = c["heure"]
    d = c[((c["lum"] == 1) & ((h >= 23) | (h <= 4))) | (c["lum"].isin([3, 4, 5]) & h.between(11, 15))]
    return _res(d, "num_acc", lambda r: f"{baac.LUMINOSITE.get(r.lum)} à {r.heure} h")


# ---------------------------------------------------------------------------- SIRENE

@controle("S01", "SIREN unique", "sirene", "sirene_garages", "Unicité", "BLOQUANT",
          "Un garage (unité légale) ne doit apparaître qu'une fois.")
def _s01(t):
    g = t["sirene_garages"]
    return _res(g[g["siren"].duplicated(keep=False)], "siren", "SIREN dupliqué")


@controle("S02", "Clé de contrôle du SIREN", "sirene", "sirene_garages", "Validité", "BLOQUANT",
          "Le SIREN doit compter 9 chiffres et respecter l'algorithme de Luhn.")
def _s02(t):
    g = t["sirene_garages"]
    return _res(g[~g["siren"].map(sirene.siren_valide)], "siren", "Clé de Luhn invalide")


@controle("S03", "Activité NAF 45.20A", "sirene", "sirene_garages", "Validité", "MAJEUR",
          "L'activité principale doit être 45.20A (réparation de véhicules légers).")
def _s03(t):
    g = t["sirene_garages"]
    return _res(g[g["activite_principale"] != "45.20A"], "siren", lambda r: f"NAF {r.activite_principale}")


@controle("S04", "Siège dans le département demandé", "sirene", "sirene_garages", "Cohérence", "INFO",
          "Le siège peut être hors du département quand seul un établissement secondaire y est implanté.")
def _s04(t):
    g = t["sirene_garages"]
    d = g[g["departement"].astype(str) != g["departement_requete"].astype(str)]
    return _res(d, "siren", lambda r: f"siège {r.departement}, requête {r.departement_requete}")


@controle("S05", "Adresse du siège renseignée", "sirene", "sirene_garages", "Complétude", "MAJEUR",
          "Adresse et code postal nécessaires pour rapprocher le garage d'un dossier sinistre.")
def _s05(t):
    g = t["sirene_garages"]
    d = g[g["adresse"].isna() | g["code_postal"].isna() | (g["adresse"].astype(str).str.strip() == "")]
    return _res(d, "siren", "Adresse ou code postal manquant")


@controle("S06", "Date de fermeture cohérente avec l'état", "sirene", "sirene_garages", "Cohérence", "MAJEUR",
          "Une unité cessée (état C) doit avoir une date de fermeture, postérieure à sa date de création.")
def _s06(t):
    g = t["sirene_garages"]
    d = g[((g["etat_administratif"] == "C") & g["date_fermeture"].isna())
          | (g["date_fermeture"].notna() & (g["date_fermeture"] < g["date_creation"]))]
    return _res(d, "siren", lambda r: f"état {r.etat_administratif}, fermeture {r.date_fermeture}")


def executer(tables: dict[str, pd.DataFrame], sources: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exécute les contrôles des sources disponibles. Renvoie (résultats, anomalies)."""
    res, anos = [], []
    for c in CONTROLES:
        if (sources and c.source not in sources) or c.table not in tables:
            continue
        if any(dep not in tables for dep in _dependances(c)):
            continue
        # Le contrôle renvoie ses anomalies ; on en déduit le taux de conformité et le statut.
        a = c.func(tables)
        n = len(tables[c.table])
        nb_cles = a["cle"].nunique()
        res.append({"code": c.code, "libelle": c.libelle, "source": c.source, "table_": c.table,
                    "dimension": c.dimension, "gravite": c.gravite, "nb_lignes": n, "nb_anomalies": len(a),
                    "nb_cles": nb_cles, "taux_conformite": round(1 - nb_cles / n, 4) if n else None,
                    # Statut : KO seulement pour un contrôle bloquant en échec ; ALERTE sinon.
                    "statut": "OK" if len(a) == 0 else ("KO" if c.gravite == "BLOQUANT" else "ALERTE")})
        a = a.assign(code=c.code)
        anos.append(a)
    anos_df = pd.concat(anos, ignore_index=True) if anos else pd.DataFrame(columns=["cle", "detail", "code"])
    return pd.DataFrame(res), anos_df[["code", "cle", "detail"]]


def _dependances(c: Controle) -> list[str]:
    return {"B02": ["baac_caracteristiques"], "B03": ["baac_vehicules"]}.get(c.code, [])


def catalogue() -> pd.DataFrame:
    return pd.DataFrame([{k: getattr(c, k) for k in ["code", "libelle", "source", "table", "dimension", "gravite",
                                                    "description"]} for c in CONTROLES])
