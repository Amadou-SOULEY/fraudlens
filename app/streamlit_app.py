"""Tableau de bord FraudLens (Streamlit).

Lancement local :  streamlit run app/streamlit_app.py
La base est lue dans data/fraudlens.duckdb ; si elle est absente, elle est téléchargée depuis la
dernière publication du pipeline (release GitHub « data-latest »), dont l'URL est donnée par la
variable FRAUDLENS_DB_URL ou le secret Streamlit du même nom.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fraudlens.simulation import SCENARIOS  # noqa: E402
from fraudlens.sources.baac import COLLISION, LUMINOSITE, METEO  # noqa: E402

DB_PATH = Path(os.environ.get("FRAUDLENS_DB", ROOT / "data" / "fraudlens.duckdb"))

# Palette : bleu pour une série unique, orange et aqua ensuite ; couleurs de statut réservées aux gravités.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
STATUT = {"KO": "#dc3c3d", "ALERTE": "#f18a59", "OK": "#2e9e4f"}
GRAVITE = {"BLOQUANT": "#dc3c3d", "MAJEUR": "#f18a59", "INFO": GREY}
LAYOUT = dict(margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13),
              hoverlabel=dict(font_size=13))
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]

st.set_page_config(page_title="FraudLens · Détection de la fraude auto", page_icon="🔎", layout="wide")


def _secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except Exception:
        return None


@st.cache_resource(ttl=3600)
def get_db_path() -> str | None:
    if DB_PATH.exists():
        return str(DB_PATH)
    url = _secret("FRAUDLENS_DB_URL")
    if not url:
        return None
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, DB_PATH)  # noqa: S310 (URL de configuration)
    return str(DB_PATH)


@st.cache_data(ttl=3600)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(get_db_path(), read_only=True)
    try:
        return con.execute(sql, list(params)).fetchdf()
    finally:
        con.close()


@st.cache_data(ttl=3600)
def tables() -> set[str]:
    return set(q("SELECT table_name FROM information_schema.tables")["table_name"])


def style(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(height=height, **LAYOUT)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


def n(x) -> str:
    return f"{int(x):,}".replace(",", " ") if pd.notna(x) else "–"


def pct(x, d=1) -> str:
    return f"{x * 100:.{d}f} %".replace(".", ",") if pd.notna(x) else "–"


def eur(x) -> str:
    return f"{x / 1000:,.0f} k€".replace(",", " ") if pd.notna(x) else "–"


def bandeau_simule():
    st.warning("**Données simulées.** Circonstances tirées d'accidents réels (BAAC 2024) et attributs de garages "
               "réels (SIRENE, pseudonymisés) ; assurés, téléphones, IBAN, experts, témoins, montants et fraudes "
               "sont fictifs. Ces pages montrent la méthode, pas une mesure de la fraude réelle.", icon="⚠️")


# ----------------------------------------------------------------------------- pages

def page_synthese():
    st.title("FraudLens · Synthèse")
    st.caption("Sinistres automobiles réels labellisés (base Angoss, États-Unis). Le modèle est appris sur "
               "1994-1995 ; l'année 1996 joue le rôle de la production : chaque mois, les 5 % de dossiers les plus "
               "suspects sont proposés à l'instruction.")
    f = q("SELECT * FROM synthese_financiere").iloc[0]
    qual = q("SELECT * FROM v_qualite_synthese")
    c = st.columns(5)
    c[0].metric("Dossiers 1996", n(f.nb_dossiers), help="Dossiers de l'année de test, hors rejets qualité")
    c[1].metric("Alertes émises", n(f.nb_alertes), help="Capacité d'instruction : 5 % des dossiers de chaque mois")
    c[2].metric("Précision des alertes", pct(f.precision), help="Part des alertes qui sont des fraudes avérées. "
                f"Taux de fraude moyen : {pct(f.nb_fraudes / f.nb_dossiers)}")
    c[3].metric("Fraudes détectées", pct(f.taux_detection), help="Part des fraudes de l'année présentes dans la file")
    c[4].metric("Montant évité estimé", eur(f.montant_evite_estime_eur),
                help=f"HYPOTHÈSE : {n(f.hyp_cout_moyen_fraude_eur)} € par fraude avérée ; la base ne contient "
                     "pas de montants. Coût d'instruction déduit : " + eur(f.cout_instruction_eur))
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Alertes et fraudes détectées, mois par mois")
        k = q("SELECT * FROM v_kpi_mensuels")
        k["mois_lib"] = k["mois"].map(lambda m: MOIS[int(m) - 1])
        fig = go.Figure()
        fig.add_bar(x=k["mois_lib"], y=k["nb_alertes"] - k["nb_alertes_fondees"], name="Alertes non fondées",
                    marker_color=GREY, hovertemplate="%{x} : %{y} alertes non fondées<extra></extra>")
        fig.add_bar(x=k["mois_lib"], y=k["nb_alertes_fondees"], name="Alertes fondées (fraude avérée)",
                    marker_color=BLUE, hovertemplate="%{x} : %{y} fraudes détectées<extra></extra>")
        fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.12), bargap=0.35)
        st.plotly_chart(style(fig, 330), use_container_width=True)
    with right:
        st.subheader("Qualité des sources")
        for r in qual.itertuples():
            st.markdown(f"**{r.source.upper()}** · {r.nb_controles} contrôles : {r.nb_ok} OK, "
                        f"{r.nb_alertes} en alerte, {r.nb_ko} bloquants · conformité moyenne {pct(r.conformite_moyenne)}")
        rj = q("SELECT count(DISTINCT cle) AS n FROM rejets")["n"].iloc[0]
        st.caption(f"{n(rj)} dossier(s) écarté(s) du jeu analyste pour anomalie bloquante (page Qualité).")
    st.subheader("Quelle approche retenir ? Comparaison à capacité égale (5 % des dossiers)")
    ev = q("SELECT * FROM modele_evaluation")
    ev = ev[ev["echantillon"].str.startswith("Test")]
    fig = px.bar(ev, x="precision_capacite", y="strategie", orientation="h", text=ev["precision_capacite"].map(pct),
                 color_discrete_sequence=[BLUE])
    fig.update_traces(hovertemplate="%{y}<br>précision %{x:.1%}<extra></extra>", textposition="outside")
    fig.update_layout(xaxis_title="Précision des alertes (test 1996)", yaxis_title=None, xaxis_tickformat=".0%")
    st.plotly_chart(style(fig, 230), use_container_width=True)
    st.dataframe(ev[["strategie", "auc", "pr_auc", "precision_capacite", "rappel_capacite", "lift_capacite"]]
                 .rename(columns={"strategie": "Stratégie", "auc": "AUC", "pr_auc": "PR-AUC",
                                  "precision_capacite": "Précision", "rappel_capacite": "Rappel",
                                  "lift_capacite": "Lift"}), hide_index=True, use_container_width=True)


def page_file():
    st.title("File d'alertes")
    st.caption("Dossiers proposés à l'instruction, classés par priorité. P1 : 1 % des dossiers du mois, à "
               "instruire immédiatement ; P2 : jusqu'à 5 %.")
    fa = q("SELECT * FROM file_alertes WHERE en_alerte ORDER BY priorite, mois_accident, rang_mois")
    c = st.columns(3)
    prio = c[0].multiselect("Priorité", ["P1", "P2"], default=["P1", "P2"])
    mois = c[1].multiselect("Mois", list(range(1, 13)), format_func=lambda m: MOIS[m - 1])
    cat = q("SELECT code, libelle FROM regles_catalogue")
    regle = c[2].selectbox("Règle déclenchée", ["(toutes)"] + [f"{r.code} {r.libelle}" for r in cat.itertuples()])
    d = fa[fa["priorite"].isin(prio)]
    if mois:
        d = d[d["mois_accident"].isin(mois)]
    if regle != "(toutes)":
        d = d[d["motifs_regles"].str.contains(regle.split()[0])]
    st.markdown(f"**{n(len(d))} dossiers**")
    vue = d[["id_dossier", "priorite", "mois_accident", "score_priorite", "proba_boosting", "score_regles",
             "motifs_regles", "motifs_modele", "type_contrat", "responsabilite", "statut_instruction"]]
    st.dataframe(vue.rename(columns={"id_dossier": "Dossier", "priorite": "Priorité", "mois_accident": "Mois",
                                     "score_priorite": "Score", "proba_boosting": "Probabilité modèle",
                                     "score_regles": "Score règles", "motifs_regles": "Règles déclenchées",
                                     "motifs_modele": "Facteurs du modèle", "type_contrat": "Contrat",
                                     "responsabilite": "Responsabilité", "statut_instruction": "Statut"}),
                 hide_index=True, use_container_width=True, height=520,
                 column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "Probabilité modèle": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Télécharger la sélection (CSV)", vue.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "file_alertes.csv", "text/csv")


def page_fiche():
    st.title("Fiche dossier")
    ids = q("SELECT id_dossier FROM file_alertes WHERE en_alerte ORDER BY priorite, score_priorite DESC")["id_dossier"]
    idd = st.selectbox("Dossier en alerte", ids.tolist())
    r = q("SELECT * FROM file_alertes WHERE id_dossier = ?", (int(idd),)).iloc[0]
    c = st.columns(4)
    c[0].metric("Priorité", r.priorite)
    c[1].metric("Score de priorité", f"{r.score_priorite:.2f}".replace(".", ","))
    c[2].metric("Probabilité de fraude (modèle)", pct(r.proba_boosting))
    c[3].metric("Règles déclenchées", int(r.nb_regles))
    left, right = st.columns(2)
    with left:
        st.subheader("Pourquoi ce dossier ?")
        st.markdown("**Règles métier déclenchées**")
        for m in (r.motifs_regles or "").split(" ; "):
            if m:
                st.markdown(f"- {m}")
        st.markdown("**Ce qui pèse dans le score du modèle** (contributions SHAP, en log-odds)")
        ex = q("SELECT * FROM explications WHERE id_dossier = ? ORDER BY rang", (int(idd),))
        if len(ex):
            ex["lib"] = ex["libelle"] + " = " + ex["valeur"]
            fig = px.bar(ex.iloc[::-1], x="contribution", y="lib", orientation="h", color_discrete_sequence=[BLUE])
            fig.update_traces(hovertemplate="%{y}<br>+%{x:.2f}<extra></extra>")
            fig.update_layout(xaxis_title="Contribution à la suspicion", yaxis_title=None)
            st.plotly_chart(style(fig, 240), use_container_width=True)
    with right:
        st.subheader("Éléments du dossier")
        champs = {"Date d'accident (approchée)": str(pd.Timestamp(r.date_accident).date()),
                  "Délai de déclaration": f"{r.delai_declaration_jours} jours", "Contrat": r.type_contrat,
                  "Garantie": r.garantie, "Responsabilité": r.responsabilite, "Véhicule": r.categorie_vehicule,
                  "Prix du véhicule": r.prix_vehicule, "Âge du véhicule": r.age_vehicule,
                  "Âge de l'assuré": r.tranche_age_assure, "Délai souscription → accident": r.delai_souscription_accident,
                  "Changement d'adresse": r.changement_adresse, "Rapport de police": r.rapport_police,
                  "Témoin": r.temoin, "Zone": r.zone, "Gestionnaire": r.id_gestionnaire,
                  "Alertes qualité": r.codes_qualite or "aucune"}
        st.dataframe(pd.DataFrame(champs.items(), columns=["Élément", "Valeur"]), hide_index=True,
                     use_container_width=True, height=600)
    with st.expander("Issue réelle du dossier (évaluation uniquement)"):
        st.write("Fraude avérée après enquête" if r.fraude == 1 else "Dossier reconnu sain")
        st.caption("En production, cette information n'existe qu'après instruction ; elle sert ici à mesurer la "
                   "performance du dispositif.")


def page_signaux():
    st.title("Signaux de fraude")
    st.caption("Analyse exploratoire sur les années d'apprentissage (1994-1995). L'IV (valeur d'information) "
               "mesure le pouvoir de séparation : < 0,02 inutile, 0,02-0,1 faible, 0,1-0,3 moyen, > 0,3 fort.")
    v = q("SELECT * FROM signaux_variables ORDER BY iv DESC")
    fig = px.bar(v.iloc[::-1], x="iv", y="libelle_variable", orientation="h", color_discrete_sequence=[BLUE],
                 hover_data={"force": True, "v_cramer": True})
    fig.update_layout(xaxis_title="Valeur d'information", yaxis_title=None)
    st.plotly_chart(style(fig, 620), use_container_width=True)
    st.subheader("Taux de fraude par modalité")
    var = st.selectbox("Variable", v["libelle_variable"].tolist())
    m = q("SELECT * FROM signaux_modalites WHERE libelle_variable = ?", (var,))
    taux = q("SELECT avg(fraude) AS t FROM sinistres_analyste WHERE annee IN (1994, 1995)")["t"].iloc[0]
    fig = go.Figure()
    fig.add_scatter(x=m["modalite"], y=m["taux_fraude"], mode="markers", marker=dict(size=11, color=BLUE),
                    error_y=dict(type="data", symmetric=False, array=m["ic_haut"] - m["taux_fraude"],
                                 arrayminus=m["taux_fraude"] - m["ic_bas"], color=BLUE, thickness=1.5),
                    customdata=m[["nb_dossiers", "lift"]],
                    hovertemplate="%{x}<br>taux %{y:.1%} · %{customdata[0]} dossiers · lift %{customdata[1]:.1f}"
                                  "<extra></extra>", name="Taux de fraude (IC 95 %)")
    fig.add_hline(y=taux, line_dash="dot", line_color=GREY, annotation_text=f"moyenne {pct(taux)}")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Taux de fraude", showlegend=False)
    st.plotly_chart(style(fig, 340), use_container_width=True)
    st.dataframe(m[["modalite", "nb_dossiers", "nb_fraudes", "taux_fraude", "ic_bas", "ic_haut", "lift", "woe",
                    "significatif"]], hide_index=True, use_container_width=True)
    st.subheader("Gestionnaires de sinistres : taux de fraude et volume (diagramme en entonnoir)")
    st.caption("Un gestionnaire hors des limites de contrôle a un taux de fraude anormal compte tenu du nombre de "
               "dossiers qu'il traite : piste de revue des pratiques, pas une mise en cause.")
    g = q("SELECT * FROM signaux_gestionnaires ORDER BY nb_dossiers")
    fig = go.Figure()
    for col, nom, dash in [("limite_998_haut", "Limite 99,8 %", "dash"), ("limite_95_haut", "Limite 95 %", "dot"),
                           ("limite_95_bas", None, "dot"), ("limite_998_bas", None, "dash")]:
        fig.add_scatter(x=g["nb_dossiers"], y=g[col], mode="lines", line=dict(color=GREY, dash=dash, width=1.5),
                        name=nom or col, showlegend=nom is not None, hoverinfo="skip")
    fig.add_scatter(x=g["nb_dossiers"], y=g["taux_fraude"], mode="markers+text", text=g["id_gestionnaire"],
                    textposition="top center", marker=dict(size=10, color=BLUE), name="Gestionnaire",
                    hovertemplate="Gestionnaire %{text}<br>%{x} dossiers · taux %{y:.1%}<extra></extra>")
    fig.update_layout(xaxis_title="Nombre de dossiers", yaxis_title="Taux de fraude", yaxis_tickformat=".0%")
    st.plotly_chart(style(fig, 360), use_container_width=True)


def page_regles():
    st.title("Règles et modèles")
    st.subheader("Performance des règles métier")
    st.caption("Chaque règle est fixée à dire d'expert puis confrontée aux données. Une règle « à revoir » "
               "déclenche sur des dossiers moins frauduleux que la moyenne : on l'ajuste avec les experts.")
    p = q("SELECT c.code, c.libelle, c.famille, c.poids, p.* EXCLUDE (code) FROM regles_catalogue c "
          "JOIN regles_performance p USING (code) ORDER BY code")
    ech = st.radio("Échantillon", ["Apprentissage", "Test"], horizontal=True)
    d = p[p["echantillon"] == ech]
    fig = px.bar(d.iloc[::-1], x="lift", y=d.iloc[::-1]["code"] + " " + d.iloc[::-1]["libelle"].str[:55],
                 orientation="h", color_discrete_sequence=[BLUE], hover_data=["nb_declenchements", "precision"])
    fig.add_vline(x=1, line_dash="dot", line_color=GREY, annotation_text="taux moyen")
    fig.update_layout(xaxis_title="Lift (taux de fraude parmi les dossiers déclenchés / taux moyen)",
                      yaxis_title=None)
    st.plotly_chart(style(fig, 560), use_container_width=True)
    st.dataframe(d[["code", "libelle", "famille", "poids", "nb_declenchements", "taux_declenchement", "precision",
                    "lift", "rappel", "avis"]], hide_index=True, use_container_width=True)
    st.subheader("Modèles : validation croisée et test hors temps")
    st.dataframe(q("SELECT * FROM modele_evaluation"), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Importance des variables (gradient boosting, SHAP moyen)**")
        im = q("SELECT * FROM modele_importance ORDER BY shap_moyen_abs DESC LIMIT 12")
        fig = px.bar(im.iloc[::-1], x="shap_moyen_abs", y="libelle", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="|SHAP| moyen", yaxis_title=None)
        st.plotly_chart(style(fig, 400), use_container_width=True)
    with c2:
        st.markdown("**Calibration par décile de score (test 1996)**")
        ca = q("SELECT * FROM modele_calibration")
        fig = go.Figure()
        fig.add_bar(x=ca["decile"], y=ca["taux_observe"], name="Taux de fraude observé", marker_color=BLUE,
                    hovertemplate="décile %{x}<br>observé %{y:.1%}<extra></extra>")
        fig.add_scatter(x=ca["decile"], y=ca["score_moyen"], mode="lines+markers", name="Probabilité moyenne prédite",
                        line=dict(color=ORANGE, width=2), marker=dict(size=8),
                        hovertemplate="décile %{x}<br>prédit %{y:.1%}<extra></extra>")
        fig.update_layout(xaxis_title="Décile de score (10 = plus suspect)", yaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(style(fig, 400), use_container_width=True)


def page_qualite():
    st.title("Qualité des données")
    r = q("SELECT * FROM controles_resultats ORDER BY source, code")
    src = st.radio("Source", ["angoss", "baac", "sirene"], horizontal=True,
                   format_func={"angoss": "Sinistres (Angoss)", "baac": "Accidents (BAAC)",
                                "sirene": "Garages (SIRENE)"}.get)
    d = r[r["source"] == src]
    st.dataframe(d[["code", "libelle", "dimension", "gravite", "nb_lignes", "nb_anomalies", "taux_conformite",
                    "statut"]].rename(columns={"taux_conformite": "conformité"}), hide_index=True,
                 use_container_width=True,
                 column_config={"conformité": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
    code = st.selectbox("Détail d'un contrôle", d["code"] + " " + d["libelle"])
    a = q("SELECT cle, detail FROM controles_anomalies WHERE code = ? LIMIT 500", (code.split()[0],))
    st.caption(f"{len(a)} premières anomalies (500 au plus)")
    st.dataframe(a, hide_index=True, use_container_width=True, height=240)
    st.subheader("Profilage des colonnes")
    p = q("SELECT * EXCLUDE (source) FROM profil_colonnes WHERE source = ?", (src,))
    st.dataframe(p, hide_index=True, use_container_width=True, height=360,
                 column_config={"taux_completude": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                    format="%.3f")})
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sources chargées")
        st.dataframe(q("SELECT source, fichier, nb_lignes, taille_octets, left(sha256, 16) AS sha256, charge_le "
                       "FROM manifeste_sources ORDER BY source, fichier"), hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Journal des traitements")
        st.dataframe(q("SELECT etape, debut, fin, statut, nb_lignes, detail, version_code FROM journal_traitements "
                       "ORDER BY id_traitement DESC LIMIT 30"), hide_index=True, use_container_width=True)


def page_reseau():
    st.title("Réseaux de fraude")
    bandeau_simule()
    ev = q("SELECT * FROM fr_evaluation")
    ev["Scénario"] = ev["scenario"].map(lambda s: SCENARIOS.get(s, "Sinistres sans fraude injectée"))
    st.subheader("Ce que le dispositif retrouve")
    st.dataframe(ev[["scenario", "Scénario", "nb_sinistres", "detectes_reseau", "detectes_vraisemblance",
                     "taux_detection"]], hide_index=True, use_container_width=True,
                 column_config={"taux_detection": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                  format="%.2f")})
    st.caption("Ligne « AUCUN » : part des sinistres sans fraude injectée qui déclenchent quand même une alerte "
               "(faux positifs).")
    comp = q("SELECT * FROM fr_composantes ORDER BY score_reseau DESC")
    st.subheader(f"Composantes d'identités partagées ({len(comp)})")
    st.dataframe(comp.head(30), hide_index=True, use_container_width=True, height=260)
    if len(comp):
        cid = st.selectbox("Afficher le réseau", comp["id_composante"].head(30))
        ids = q("SELECT id_sinistre FROM fr_composantes_membres WHERE id_composante = ?", (cid,))["id_sinistre"]
        s = q("SELECT * FROM fr_sinistres WHERE id_sinistre IN (SELECT unnest(?))", (ids.tolist(),))
        from fraudlens.reseau import sous_graphe
        noeuds, aretes = sous_graphe(s, ids.tolist())
        fig = go.Figure()
        xs, ys = [], []
        for a in aretes.itertuples():
            xs += [a.x0, a.x1, None]
            ys += [a.y0, a.y1, None]
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(128,128,128,0.45)", width=1),
                        hoverinfo="skip", showlegend=False)
        symboles = {"Sinistre": ("circle", BLUE), "Assuré": ("square", ORANGE), "Téléphone": ("diamond", AQUA),
                    "IBAN": ("diamond-open", AQUA), "Témoin": ("star", ORANGE), "Garage": ("triangle-up", GREY),
                    "Expert": ("triangle-down", GREY)}
        for typ, (sym, col) in symboles.items():
            nd = noeuds[noeuds["type"] == typ]
            if len(nd):
                fig.add_scatter(x=nd["x"], y=nd["y"], mode="markers", name=typ, text=nd["id"],
                                marker=dict(symbol=sym, size=9 + 2 * nd["degre"].clip(upper=6), color=col,
                                            line=dict(color="white", width=1)),
                                hovertemplate="%{text}<extra>" + typ + "</extra>")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(style(fig, 480), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Témoins récurrents")
        st.dataframe(q("SELECT * FROM fr_temoins"), hide_index=True, use_container_width=True)
        st.subheader("Garages : sinistres après radiation ou juste après création (SIRENE)")
        st.dataframe(q("SELECT * FROM fr_garages_alertes"), hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Concentrations expert → garage anormales")
        st.dataframe(q("SELECT * FROM fr_concentration WHERE anormal"), hide_index=True, use_container_width=True)


def page_vraisemblance():
    st.title("Vraisemblance des circonstances (BAAC)")
    st.caption("Référentiel : accidents corporels réels 2023-2024 (ONISR). On mesure la fréquence de la "
               "combinaison déclarée parmi les accidents réels du même mois, de la même heure ou du même département.")
    acc = q("SELECT heure, jour_semaine, count(*) AS n FROM baac_accidents WHERE heure IS NOT NULL GROUP BY ALL")
    jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
    piv = acc.pivot_table(index="jour_semaine", columns="heure", values="n", fill_value=0)
    fig = px.imshow(piv.values, x=[f"{h} h" for h in piv.columns], y=[jours[int(j) - 1] for j in piv.index],
                    color_continuous_scale=["#eaf2fc", "#9cc3f1", BLUE, "#0d3f7a"], aspect="auto")
    fig.update_traces(hovertemplate="%{y} %{x}<br>%{z} accidents<extra></extra>")
    fig.update_layout(coloraxis_colorbar_title="Accidents")
    st.subheader("Accidents réels par jour et heure (référentiel des créneaux)")
    st.plotly_chart(style(fig, 300), use_container_width=True)
    lum = q("SELECT heure, lum, sum(n) AS n FROM ref_luminosite WHERE mois = ? GROUP BY ALL",
            (st.slider("Mois", 1, 12, 12),))
    lum["Luminosité"] = lum["lum"].map(LUMINOSITE)
    lum["part"] = lum["n"] / lum.groupby("heure")["n"].transform("sum")
    fig = px.bar(lum, x="heure", y="part", color="Luminosité",
                 color_discrete_sequence=[BLUE, ORANGE, AQUA, GREY, "#0d3f7a"])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Part des accidents", xaxis_title="Heure", legend=dict(orientation="h", y=1.15),
                      bargap=0.1)
    st.subheader("Luminosité observée selon l'heure")
    st.plotly_chart(style(fig, 340), use_container_width=True)
    bandeau_simule()
    s = q("SELECT id_sinistre, dep, date_accident, heure, lum, atm, col, nb_vehicules, nb_invraisemblances, "
          "indice_invraisemblance, motifs_vraisemblance, scenario_fraude FROM fr_sinistres "
          "WHERE nb_invraisemblances > 0 ORDER BY indice_invraisemblance DESC")
    s["lum"], s["atm"], s["col"] = s["lum"].map(LUMINOSITE), s["atm"].map(METEO), s["col"].map(COLLISION)
    st.subheader(f"Sinistres du portefeuille simulé aux circonstances peu vraisemblables ({len(s)})")
    st.dataframe(s, hide_index=True, use_container_width=True, height=360)


def page_sirene():
    st.title("Référentiel garages (SIRENE, données réelles)")
    st.caption("Garages NAF 45.20A des départements 13, 93, 69 et 59. Indicateurs de référentiel, sans jugement "
               "sur les entreprises : ils servent à vérifier un garage cité dans un dossier. Les dirigeants "
               "personnes physiques sont pseudonymisés.")
    g = q("SELECT * FROM sirene_indicateurs")
    c = st.columns(4)
    c[0].metric("Garages", n(len(g)))
    c[1].metric("Radiés", pct(g["est_cesse"].mean()))
    c[2].metric("Créés depuis moins d'un an", n(g["cree_moins_1_an"].sum()))
    c[3].metric("Dirigeant commun à 3 garages ou plus", n((g["nb_garages_dirigeant_commun"] >= 3).sum()))
    g["annee_creation"] = pd.to_datetime(g["date_creation"]).dt.year
    a = g[g["annee_creation"] >= 1990].groupby(["annee_creation", "est_cesse"]).size().reset_index(name="n")
    a["État"] = a["est_cesse"].map({True: "Radié aujourd'hui", False: "Actif"})
    fig = px.bar(a, x="annee_creation", y="n", color="État", color_discrete_map={"Actif": BLUE,
                                                                                  "Radié aujourd'hui": GREY})
    fig.update_layout(xaxis_title="Année de création", yaxis_title="Garages", legend=dict(orientation="h", y=1.12))
    st.subheader("Créations de garages par année")
    st.plotly_chart(style(fig, 320), use_container_width=True)
    st.subheader("Garages actifs partageant une adresse de siège ou un dirigeant")
    d = g[(~g["est_cesse"]) & ((g["nb_garages_meme_adresse"] >= 3) | (g["nb_garages_dirigeant_commun"] >= 3))]
    st.dataframe(d[["siren", "denomination", "commune", "departement", "date_creation", "nb_garages_meme_adresse",
                    "nb_garages_dirigeant_commun"]].sort_values("nb_garages_dirigeant_commun", ascending=False),
                 hide_index=True, use_container_width=True, height=320)


def page_dictionnaire():
    from fraudlens.dictionnaire import COUCHES, TABLES, description
    st.title("Dictionnaire des données")
    st.caption("Toutes les tables de l'entrepôt, rangées par couche, du fichier brut à la restitution.")
    couche = st.radio("Couche", list(COUCHES), horizontal=True)
    st.caption(COUCHES[couche])
    noms = [t for t, v in TABLES.items() if v[0] == couche and t in tables()]
    if not noms:
        st.info("Aucune table de cette couche dans la base.")
        return
    t = st.selectbox("Table", noms)
    _, src, grain, desc, _ = TABLES[t]
    st.markdown(f"**{desc}.** Source : {src}. Grain : {grain}.")
    cols = q("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ? "
             "ORDER BY ordinal_position", (t,))
    cols["description"] = cols["column_name"].map(lambda c: description(t, c))
    st.dataframe(cols.rename(columns={"column_name": "Colonne", "data_type": "Type", "description": "Description"}),
                 hide_index=True, use_container_width=True, height=min(700, 40 + 35 * len(cols)))
    st.markdown("**Aperçu (5 lignes)**")
    st.dataframe(q(f'SELECT * FROM "{t}" LIMIT 5'), hide_index=True, use_container_width=True)


def page_methode():
    st.title("Méthode et sources")
    st.markdown((ROOT / "docs" / "methode.md").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- navigation

if not get_db_path():
    st.error("Base absente : lancez `fraudlens run` (ou `fraudlens demo`) ou renseignez FRAUDLENS_DB_URL.")
    st.stop()

pages = [st.Page(page_synthese, title="Synthèse", icon="📊", url_path="synthese"),
         st.Page(page_file, title="File d'alertes", icon="🚨", url_path="file"),
         st.Page(page_fiche, title="Fiche dossier", icon="📁", url_path="fiche"),
         st.Page(page_signaux, title="Signaux", icon="📈", url_path="signaux"),
         st.Page(page_regles, title="Règles et modèles", icon="⚖️", url_path="regles"),
         st.Page(page_qualite, title="Qualité des données", icon="✅", url_path="qualite")]
if "fr_sinistres" in tables():
    pages += [st.Page(page_reseau, title="Réseaux (simulé)", icon="🕸️", url_path="reseau"),
              st.Page(page_vraisemblance, title="Vraisemblance BAAC", icon="🚦", url_path="vraisemblance"),
              st.Page(page_sirene, title="Garages SIRENE", icon="🔧", url_path="sirene")]
pages.append(st.Page(page_dictionnaire, title="Dictionnaire des données", icon="📖", url_path="dictionnaire"))
pages.append(st.Page(page_methode, title="Méthode et sources", icon="ℹ️", url_path="methode"))
if os.environ.get("FRAUDLENS_PAGE"):  # tests : exécution directe d'une page
    globals()[f"page_{os.environ['FRAUDLENS_PAGE']}"]()
else:
    st.navigation(pages).run()
