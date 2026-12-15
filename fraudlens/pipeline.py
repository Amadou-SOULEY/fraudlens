"""Étapes du pipeline. Chaque étape lit et écrit dans l'entrepôt DuckDB et se trace dans
`journal_traitements` ; elles sont idempotentes (rejouables sans doublon)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import modele, profiling, quality, regles, reseau, signaux, simulation, vraisemblance
from .config import path
from .db import Etape, exe, read, register_source, run_sql_file, write_table
from .sources import angoss, baac, sirene
from .sources.download import download

log = logging.getLogger(__name__)


def tables_existantes(con) -> set[str]:
    return {r[0] for r in exe(con, "SELECT table_name FROM information_schema.tables")}


# ----------------------------------------------------------------------------- collecte

def telecharger(con, cfg, sources=("angoss", "baac", "sirene")) -> None:
    s = cfg["sources"]
    if "angoss" in sources:
        with Etape(con, "telechargement_angoss") as e:
            e.detail = download(s["angoss"]["urls"], path(s["angoss"]["fichier"]))
    if "baac" in sources:
        with Etape(con, "telechargement_baac") as e:
            f = baac.telecharger(s["baac"], path(s["baac"]["dossier"]))
            e.nb_lignes, e.detail = len(f), ", ".join(p.name for p, _ in f)
    if "sirene" in sources:
        with Etape(con, "telechargement_sirene") as e:
            dest = path(s["sirene"]["fichier"])
            if dest.exists():
                e.detail = "cache"
            else:
                e.nb_lignes = sirene.collecter(s["sirene"], dest)


# ----------------------------------------------------------------------------- chargement

def charger_angoss(con, cfg, brut: pd.DataFrame | None = None) -> int:
    c = cfg["sources"]["angoss"]
    with Etape(con, "chargement_angoss") as e:
        fichier = path(c["fichier"])
        if brut is None:
            brut = angoss.lire_brut(fichier)
            register_source(con, "angoss", fichier, c["urls"][0], len(brut))
        erreurs = angoss.controle_structure(brut, c.get("nb_lignes_attendu"))
        if erreurs and brut.shape[1] != len(angoss.COLONNES_BRUTES):
            raise ValueError("Structure du fichier Angoss invalide : " + " ; ".join(erreurs))
        e.detail = " ; ".join(erreurs) or "structure conforme"
        write_table(con, "brut_angoss", brut)
        e.nb_lignes = write_table(con, "sinistres", angoss.normaliser(brut))
    return e.nb_lignes


def charger_baac(con, cfg, bruts: dict[tuple[int, str], pd.DataFrame] | None = None) -> int:
    c = cfg["sources"]["baac"]
    with Etape(con, "chargement_baac") as e:
        if bruts is None:
            fichiers = baac.trouver_fichiers(path(c["dossier"]), c["annees"])
            if not fichiers:
                raise FileNotFoundError(f"Aucun fichier BAAC dans {c['dossier']}")
            bruts = {}
            for (an, typ), p in fichiers.items():
                bruts[(an, typ)] = baac.lire(p)
                register_source(con, "baac", p, None, len(bruts[(an, typ)]))
        parts: dict[str, list] = {t: [] for t in baac.FICHIERS}
        for (an, typ), df in bruts.items():
            parts[typ].append(baac.NORMALISEURS[typ](df, an))
        n = 0
        for typ, lst in parts.items():
            if lst:
                n += write_table(con, f"baac_{typ}", pd.concat(lst, ignore_index=True))
        acc = vraisemblance.accidents(read(con, "SELECT * FROM baac_caracteristiques"),
                                      read(con, "SELECT num_acc, num_veh FROM baac_vehicules"),
                                      read(con, "SELECT num_acc, grav FROM baac_usagers"))
        write_table(con, "baac_accidents", acc)
        e.nb_lignes, e.detail = n, f"{len(acc)} accidents"
    return n


def charger_sirene(con, cfg, items: list[dict] | None = None) -> int:
    c = cfg["sources"]["sirene"]
    with Etape(con, "chargement_sirene") as e:
        fichier = path(c["fichier"])
        if items is not None:
            import json
            import tempfile
            from pathlib import Path
            tmp = Path(tempfile.mkdtemp()) / "sirene.jsonl"
            tmp.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items), encoding="utf-8")
            fichier = tmp
        g, d = sirene.lire(fichier)
        if items is None:
            register_source(con, "sirene", fichier, c["api"], len(g))
        write_table(con, "sirene_garages", g)
        write_table(con, "sirene_dirigeants", d)
        e.nb_lignes = len(g)
    return len(g)


# ----------------------------------------------------------------------------- qualité

TABLES_CONTROLEES = ["sinistres", "baac_caracteristiques", "baac_vehicules", "baac_usagers", "sirene_garages"]
TABLES_PROFILEES = {"brut_angoss": "angoss", "sinistres": "angoss", "baac_caracteristiques": "baac",
                    "baac_vehicules": "baac", "baac_usagers": "baac", "baac_lieux": "baac",
                    "sirene_garages": "sirene"}


def qualite(con, cfg) -> pd.DataFrame:
    with Etape(con, "controles_qualite") as e:
        existantes = tables_existantes(con)
        tables = {t: read(con, f"SELECT * FROM {t}") for t in TABLES_CONTROLEES if t in existantes}
        res, anos = quality.executer(tables)
        write_table(con, "controles_resultats", res)
        write_table(con, "controles_anomalies", anos)
        write_table(con, "controles_catalogue", quality.catalogue())
        profils = [profiling.profiler(tables[t] if t in tables else read(con, f"SELECT * FROM {t}"), t, src)
                   for t, src in TABLES_PROFILEES.items() if t in existantes]
        write_table(con, "profil_colonnes", pd.concat(profils, ignore_index=True))
        if "sinistres" in existantes:
            run_sql_file(con, "jeu_analyste.sql")
        e.nb_lignes = len(anos)
        e.detail = f"{len(res)} contrôles, {int((res['statut'] != 'OK').sum())} en alerte ou KO"
    return res


# ----------------------------------------------------------------------------- détection (Angoss)

def detection(con, cfg) -> pd.DataFrame:
    with Etape(con, "detection") as e:
        df = read(con, "SELECT * FROM sinistres_analyste ORDER BY id_dossier")
        mc = cfg["modele"]
        train_mask = df["annee"].isin(mc["annees_apprentissage"])
        # Signaux calculés sur l'apprentissage seulement : l'année de test reste « jamais vue ».
        mods, vars_ = signaux.analyser(df[train_mask])
        write_table(con, "signaux_modalites", mods)
        write_table(con, "signaux_variables", vars_)
        write_table(con, "signaux_gestionnaires", signaux.entonnoir(df, "id_gestionnaire"))

        # Règles métier sur tous les dossiers, puis performance séparée apprentissage / test.
        mat = regles.evaluer(df)
        sr = regles.score(mat)
        decl = mat.stack().reset_index()
        decl.columns = ["id_dossier", "code", "declenchee"]
        write_table(con, "regles_declenchements", decl[decl["declenchee"]].drop(columns="declenchee"))
        write_table(con, "regles_catalogue", regles.catalogue())
        test_mask = df["annee"] == mc["annee_test"]
        perf = pd.concat([regles.performance(mat[train_mask.values], df.loc[train_mask, "fraude"],
                                             "Apprentissage"),
                          regles.performance(mat[test_mask.values], df.loc[test_mask, "fraude"], "Test")])
        write_table(con, "regles_performance", perf)

        res = modele.entrainer(df, sr, cfg)
        write_table(con, "modele_evaluation", res["evaluation"])
        write_table(con, "modele_importance", res["importance"])
        write_table(con, "modele_coefficients", res["coefficients"])
        write_table(con, "modele_calibration", res["calibration"])
        expl = modele.explications(res["shap"], res["X_test"])
        write_table(con, "explications", expl)

        fa = construire_file(res["test"], res["scores_test"], mat, expl, cfg)
        fa["strategie"] = res["strategie_retenue"]
        write_table(con, "file_alertes", fa)
        run_sql_file(con, "indicateurs.sql")
        write_table(con, "synthese_financiere", synthese_financiere(fa, cfg))
        e.nb_lignes = int(fa["en_alerte"].sum())
        ev = res["evaluation"]
        best = ev[ev["echantillon"].str.startswith("Test")].set_index("strategie")
        e.detail = "; ".join(f"{k}: AUC {v.auc}, précision@cap {v.precision_capacite}" for k, v in best.iterrows())
    return res["evaluation"]


def construire_file(test: pd.DataFrame, scores: pd.DataFrame, mat: pd.DataFrame, expl: pd.DataFrame,
                    cfg: dict) -> pd.DataFrame:
    """File d'alertes de l'année de test, constituée mois par mois selon la capacité d'instruction."""
    cap, cap1 = cfg["alertes"]["capacite_investigation"], cfg["alertes"]["capacite_p1"]
    fa = test.merge(scores, on="id_dossier")
    # Classement à l'intérieur de chaque mois : l'équipe instruit un volume fixe chaque mois,
    # quel que soit le niveau des scores (un mois « calme » produit quand même sa file).
    fa["rang_mois"] = fa.groupby("mois_accident")["score_priorite"].rank(ascending=False, method="first")
    taille = fa.groupby("mois_accident")["id_dossier"].transform("size")
    fa["en_alerte"] = fa["rang_mois"] <= np.ceil(cap * taille)
    # P1 : 1 % des dossiers du mois, instruction immédiate ; P2 : le reste de la capacité.
    fa["priorite"] = np.select([fa["rang_mois"] <= np.ceil(cap1 * taille), fa["en_alerte"]], ["P1", "P2"], "—")
    m = regles.motifs(mat.loc[fa["id_dossier"]])
    fa["motifs_regles"] = m.values
    fa["nb_regles"] = mat.loc[fa["id_dossier"]].sum(axis=1).values
    top = expl[expl["rang"] <= 3].copy()
    top["txt"] = top["libelle"] + " = " + top["valeur"]
    mm = top.groupby("id_dossier")["txt"].agg(" ; ".join)
    fa["motifs_modele"] = fa["id_dossier"].map(mm).fillna("")
    fa["statut_instruction"] = np.where(fa["en_alerte"], "À instruire", "Non alerté")
    cols = ["id_dossier", "annee", "mois_accident", "date_accident", "date_declaration", "priorite", "en_alerte",
            "rang_mois", "score_priorite", "proba_boosting", "proba_logistique", "score_regles", "nb_regles",
            "motifs_regles", "motifs_modele", "statut_instruction", "fraude", "type_contrat", "garantie",
            "responsabilite", "categorie_vehicule", "prix_vehicule", "age_vehicule", "tranche_age_assure",
            "delai_souscription_accident", "changement_adresse", "rapport_police", "temoin", "zone",
            "id_gestionnaire", "delai_declaration_jours", "nb_alertes_qualite", "codes_qualite"]
    fa = fa[cols].sort_values(["mois_accident", "rang_mois"]).reset_index(drop=True)
    fa["annee"] = fa["annee"].astype(int)
    return fa


def synthese_financiere(fa: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    h = cfg["hypotheses_financieres"]
    nb_alertes = int(fa["en_alerte"].sum())
    nb_fondees = int((fa["en_alerte"] & (fa["fraude"] == 1)).sum())
    gain = nb_fondees * h["cout_moyen_dossier_fraude_eur"]
    cout = nb_alertes * h["cout_instruction_dossier_eur"]
    return pd.DataFrame([{
        "nb_dossiers": len(fa), "nb_fraudes": int(fa["fraude"].sum()), "nb_alertes": nb_alertes,
        "nb_alertes_fondees": nb_fondees, "precision": round(nb_fondees / max(1, nb_alertes), 4),
        "taux_detection": round(nb_fondees / max(1, fa["fraude"].sum()), 4),
        "hyp_cout_moyen_fraude_eur": h["cout_moyen_dossier_fraude_eur"],
        "hyp_cout_instruction_eur": h["cout_instruction_dossier_eur"],
        "montant_evite_estime_eur": gain, "cout_instruction_eur": cout, "gain_net_estime_eur": gain - cout,
        "retour_sur_investissement": round(gain / max(1, cout), 1),
    }])


# ----------------------------------------------------------------------------- France (BAAC + SIRENE)

def france(con, cfg) -> pd.DataFrame | None:
    ex = tables_existantes(con)
    if not {"baac_accidents", "sirene_garages"} <= ex:
        log.warning("BAAC ou SIRENE absent : étape France ignorée")
        return None
    with Etape(con, "france_vraisemblance_reseau") as e:
        acc = read(con, "SELECT * FROM baac_accidents")
        # On construit les référentiels sur des accidents fiables : dates et heures invalides exclues.
        excl = read(con, "SELECT DISTINCT cle FROM controles_anomalies WHERE code IN ('B01','B04','B05')")
        acc = acc[~acc["num_acc"].isin(excl["cle"])]
        refs = vraisemblance.references(acc)
        for k, v in refs.items():
            write_table(con, k, v)
        g = read(con, "SELECT * FROM sirene_garages")
        d = read(con, "SELECT * FROM sirene_dirigeants")
        write_table(con, "sirene_indicateurs", reseau.indicateurs_sirene(g, d))

        s = simulation.simuler(acc, g, cfg)
        garages_sim = s.attrs.pop("garages")
        s = vraisemblance.controler(s, refs)
        write_table(con, "fr_garages", garages_sim)
        G = reseau.graphe_identites(s)
        comp, membres = reseau.composantes(s, G)
        tem = reseau.temoins_recurrents(s)
        conc = reseau.concentration_expert_garage(s)
        gar = reseau.controles_garages(s, garages_sim)
        al = reseau.alertes(s, comp, membres, tem, conc, gar)
        vrais = s["nb_invraisemblances"] >= 1
        write_table(con, "fr_sinistres", s)
        write_table(con, "fr_composantes", comp)
        write_table(con, "fr_composantes_membres", membres)
        write_table(con, "fr_temoins", tem)
        write_table(con, "fr_concentration", conc)
        write_table(con, "fr_garages_alertes", gar)
        write_table(con, "fr_alertes_reseau", al)
        ev = reseau.evaluer(s, al, vrais)
        write_table(con, "fr_evaluation", ev)
        e.nb_lignes = len(s)
        e.detail = f"{len(comp)} composantes, {al['id_sinistre'].nunique()} sinistres en alerte réseau"
    return ev
