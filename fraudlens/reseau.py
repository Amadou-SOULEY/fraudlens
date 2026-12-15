"""Analyse de réseau des sinistres.

Trois angles complémentaires, ceux d'une cellule d'enquête :

1. Graphe des identités : sinistres reliés par les identifiants qu'ils partagent (assuré,
   téléphone, IBAN, témoin). Des assurés différents qui partagent un téléphone ou un IBAN forment
   une composante connexe : c'est la signature d'un réseau organisé. Garages et experts, qui
   reçoivent légitimement des centaines de dossiers, sont exclus de ce graphe pour ne pas tout
   relier ; ils sont analysés à part.
2. Concentration expert → garage : un expert qui oriente une part anormale de ses dossiers vers
   un même garage, par rapport au poids de ce garage dans le département.
3. Référentiel garages (SIRENE) : sinistres réparés par un garage radié, ou créé quelques mois
   avant le sinistre.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

IDENTIFIANTS = ["id_assure", "telephone", "iban", "id_temoin"]


def graphe_identites(s: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    for r in s[["id_sinistre", *IDENTIFIANTS]].itertuples(index=False):
        G.add_node(r.id_sinistre, type="sinistre")
        for col in IDENTIFIANTS:
            v = getattr(r, col)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                G.add_node(v, type=col)
                G.add_edge(r.id_sinistre, v)
    return G


def composantes(s: pd.DataFrame, G: nx.Graph) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Composantes connexes d'au moins deux assurés distincts. Renvoie (composantes, appartenance)."""
    lignes, membres = [], []
    idx = s.set_index("id_sinistre")
    k = 0
    # Une composante connexe regroupe tous les sinistres reliés, directement ou en chaîne, par un
    # identifiant commun. Exemple : A et B partagent un téléphone, B et C un IBAN → A, B, C ensemble.
    for comp in nx.connected_components(G):
        sins = [n for n in comp if G.nodes[n]["type"] == "sinistre"]
        assures = {n for n in comp if G.nodes[n]["type"] == "id_assure"}
        if len(assures) < 2:
            continue
        k += 1
        sub = idx.loc[sins]
        # Un identifiant n'est « partagé » que s'il relie au moins deux assurés différents : un même
        # assuré qui déclare deux sinistres avec son téléphone n'a rien de suspect.
        partages = {t: sum(1 for n in comp if G.nodes[n]["type"] == t and _nb_assures(G, n, idx) >= 2)
                    for t in ["telephone", "iban", "id_temoin"]}
        dates = pd.to_datetime(sub["date_accident"])
        part_garage = sub["id_garage"].value_counts(normalize=True).iloc[0]
        cid = f"COMP-{k:04d}"
        lignes.append({
            "id_composante": cid, "nb_sinistres": len(sins), "nb_assures": len(assures),
            "nb_telephones_partages": partages["telephone"], "nb_iban_partages": partages["iban"],
            "nb_temoins_partages": partages["id_temoin"], "montant_total_eur": float(sub["montant_estime_eur"].sum()),
            "garage_principal": sub["id_garage"].value_counts().index[0], "part_garage_principal": round(part_garage, 3),
            "duree_jours": int((dates.max() - dates.min()).days), "densite": round(nx.density(G.subgraph(comp)), 4),
        })
        membres += [{"id_composante": cid, "id_sinistre": x} for x in sins]
    comp_df = pd.DataFrame(lignes)
    if len(comp_df):
        # Score simple et lisible : taille du groupe + identifiants partagés + concentration sur un garage.
        comp_df["score_reseau"] = (comp_df["nb_assures"].clip(upper=10) + 2 * comp_df["nb_telephones_partages"]
                                   + 2 * comp_df["nb_iban_partages"] + 2 * comp_df["nb_temoins_partages"]
                                   + 3 * (comp_df["part_garage_principal"] >= 0.5))
        comp_df = comp_df.sort_values("score_reseau", ascending=False).reset_index(drop=True)
    return comp_df, pd.DataFrame(membres, columns=["id_composante", "id_sinistre"])


def _nb_assures(G: nx.Graph, noeud, idx: pd.DataFrame) -> int:
    return idx.loc[list(G.neighbors(noeud)), "id_assure"].nunique()


def temoins_recurrents(s: pd.DataFrame, seuil: int = 3) -> pd.DataFrame:
    t = s.dropna(subset=["id_temoin"]).groupby("id_temoin").agg(
        nb_sinistres=("id_sinistre", "size"), nb_assures=("id_assure", "nunique"),
        nb_garages=("id_garage", "nunique"), montant_total_eur=("montant_estime_eur", "sum")).reset_index()
    return t[t["nb_sinistres"] >= seuil].sort_values("nb_sinistres", ascending=False).reset_index(drop=True)


def concentration_expert_garage(s: pd.DataFrame, part_min: float = 0.05, ratio_min: float = 5.0,
                                n_min: int = 10) -> pd.DataFrame:
    """Part des dossiers d'un expert confiés à un garage, comparée à la part de ce garage dans le
    département (hors dossiers de l'expert). Test binomial unilatéral."""
    lignes = []
    for (dep, exp), grp in s.groupby(["dep", "id_expert"]):
        n = len(grp)
        autres = s[(s["dep"] == dep) & (s["id_expert"] != exp)]
        part_ref = autres["id_garage"].value_counts(normalize=True)
        for gar, k in grp["id_garage"].value_counts().items():
            p0 = max(part_ref.get(gar, 0.0), 1 / max(1, autres["id_garage"].nunique()) / 2)
            part = k / n
            # Si l'expert choisissait ses garages comme ses confrères, combien de chances d'observer au
            # moins k dossiers sur n chez ce garage ? Une p-valeur minuscule signale une orientation.
            pval = stats.binomtest(int(k), n, p0, alternative="greater").pvalue
            lignes.append({"dep": dep, "id_expert": exp, "id_garage": gar, "nb_dossiers_expert": n,
                           "nb_dossiers_garage": int(k), "part_observee": round(part, 3),
                           "part_attendue": round(p0, 4), "ratio": round(part / p0, 1), "p_valeur": pval,
                           "montant_moyen_eur": round(grp.loc[grp["id_garage"] == gar, "montant_estime_eur"].mean()),
                           "montant_moyen_expert_eur": round(grp["montant_estime_eur"].mean())})
    df = pd.DataFrame(lignes)
    df["anormal"] = (df["part_observee"] >= part_min) & (df["ratio"] >= ratio_min) & (df["nb_dossiers_garage"] >= n_min) \
        & (df["p_valeur"] < 1e-6)
    return df.sort_values(["anormal", "ratio"], ascending=False).reset_index(drop=True)


def controles_garages(s: pd.DataFrame, garages: pd.DataFrame) -> pd.DataFrame:
    m = s.merge(garages[["id_garage", "date_creation", "date_fermeture", "etat_administratif"]], on="id_garage",
                how="left")
    da = pd.to_datetime(m["date_accident"])
    m["garage_ferme_avant_sinistre"] = m["date_fermeture"].notna() & (m["date_fermeture"] < da)
    m["garage_cree_moins_6_mois"] = m["date_creation"].notna() & ((da - m["date_creation"]).dt.days.between(0, 182))
    g = m.groupby("id_garage").agg(nb_sinistres=("id_sinistre", "size"),
                                   nb_apres_fermeture=("garage_ferme_avant_sinistre", "sum"),
                                   nb_moins_6_mois=("garage_cree_moins_6_mois", "sum"),
                                   montant_total_eur=("montant_estime_eur", "sum")).reset_index()
    g = g.merge(garages[["id_garage", "dep", "date_creation", "date_fermeture", "etat_administratif"]], on="id_garage")
    return g[(g["nb_apres_fermeture"] > 0) | (g["nb_moins_6_mois"] > 0)].sort_values(
        "nb_apres_fermeture", ascending=False).reset_index(drop=True)


def alertes(s: pd.DataFrame, comp: pd.DataFrame, membres: pd.DataFrame, tem: pd.DataFrame, conc: pd.DataFrame,
            gar: pd.DataFrame, score_min: int = 8) -> pd.DataFrame:
    """Une ligne par (sinistre, motif d'alerte réseau)."""
    out = []
    forts = comp[comp["score_reseau"] >= score_min]["id_composante"] if len(comp) else []
    m = membres[membres["id_composante"].isin(forts)]
    out.append(pd.DataFrame({"id_sinistre": m["id_sinistre"], "type_alerte": "Réseau d'identités partagées",
                             "entite": m["id_composante"]}))
    t = s[s["id_temoin"].isin(tem[tem["nb_assures"] >= 3]["id_temoin"])]
    out.append(pd.DataFrame({"id_sinistre": t["id_sinistre"], "type_alerte": "Témoin récurrent",
                             "entite": t["id_temoin"]}))
    for r in conc[conc["anormal"]].itertuples():
        x = s[(s["id_expert"] == r.id_expert) & (s["id_garage"] == r.id_garage)]
        out.append(pd.DataFrame({"id_sinistre": x["id_sinistre"], "type_alerte": "Concentration expert-garage",
                                 "entite": f"{r.id_expert} → {r.id_garage}"}))
    ferme = gar[gar["nb_apres_fermeture"] > 0]["id_garage"]
    x = s.merge(gar[["id_garage", "date_fermeture"]], on="id_garage")
    x = x[x["id_garage"].isin(ferme) & (pd.to_datetime(x["date_accident"]) > x["date_fermeture"])]
    out.append(pd.DataFrame({"id_sinistre": x["id_sinistre"], "type_alerte": "Garage radié (SIRENE)",
                             "entite": x["id_garage"]}))
    return pd.concat(out, ignore_index=True).drop_duplicates()


def evaluer(s: pd.DataFrame, alertes_reseau: pd.DataFrame, alertes_vrais: pd.Series) -> pd.DataFrame:
    """Part des sinistres de chaque scénario injecté retrouvés par le dispositif (réseau ou vraisemblance)."""
    rs = set(alertes_reseau["id_sinistre"])
    vs = set(s.loc[alertes_vrais.values, "id_sinistre"])
    lignes = []
    for sc, grp in s.groupby(s["scenario_fraude"].fillna("AUCUN")):
        ids = set(grp["id_sinistre"])
        lignes.append({"scenario": sc, "nb_sinistres": len(ids),
                       "detectes_reseau": len(ids & rs), "detectes_vraisemblance": len(ids & vs),
                       "detectes_total": len(ids & (rs | vs)),
                       "taux_detection": round(len(ids & (rs | vs)) / len(ids), 4)})
    return pd.DataFrame(lignes)


def sous_graphe(s: pd.DataFrame, id_sinistres: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nœuds et arêtes (avec position) d'un ensemble de sinistres, garages et experts compris, pour affichage."""
    sub = s[s["id_sinistre"].isin(id_sinistres)]
    G = nx.Graph()
    for r in sub.itertuples(index=False):
        G.add_node(r.id_sinistre, type="Sinistre")
        for col, typ in [("id_assure", "Assuré"), ("telephone", "Téléphone"), ("iban", "IBAN"),
                         ("id_temoin", "Témoin"), ("id_garage", "Garage"), ("id_expert", "Expert")]:
            v = getattr(r, col)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                G.add_node(v, type=typ)
                G.add_edge(r.id_sinistre, v)
    pos = nx.spring_layout(G, seed=7, k=0.6)
    noeuds = pd.DataFrame([{"id": n, "type": d["type"], "x": pos[n][0], "y": pos[n][1], "degre": G.degree(n)}
                           for n, d in G.nodes(data=True)])
    aretes = pd.DataFrame([{"x0": pos[a][0], "y0": pos[a][1], "x1": pos[b][0], "y1": pos[b][1]} for a, b in G.edges])
    return noeuds, aretes


def indicateurs_sirene(g: pd.DataFrame, d: pd.DataFrame, aujourd_hui: pd.Timestamp | None = None) -> pd.DataFrame:
    """Indicateurs de référentiel sur les garages réels (sans jugement sur les entreprises) :
    garages récents, radiés, adresses de siège partagées, dirigeants communs à plusieurs garages."""
    today = aujourd_hui or pd.Timestamp.today().normalize()
    g = g.copy()
    g["anciennete_ans"] = ((today - g["date_creation"]).dt.days / 365.25).round(1)
    g["cree_moins_1_an"] = g["anciennete_ans"] < 1
    g["est_cesse"] = g["etat_administratif"] == "C"
    adr = g["adresse"].fillna("").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    g["nb_garages_meme_adresse"] = adr.map(adr[adr != ""].value_counts()).fillna(1).astype(int)
    if len(d):
        nb = d.groupby("id_dirigeant")["siren"].nunique()
        dmax = d.assign(n=d["id_dirigeant"].map(nb)).groupby("siren")["n"].max()
        g["nb_garages_dirigeant_commun"] = g["siren"].map(dmax).fillna(1).astype(int)
    else:
        g["nb_garages_dirigeant_commun"] = 1
    return g
