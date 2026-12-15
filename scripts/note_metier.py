"""Note métier de deux pages (PDF), à destination d'un public non technique.

Tous les chiffres sont lus dans la base produite par le pipeline : la note se régénère à chaque run.
Usage : python scripts/note_metier.py [--base data/fraudlens.duckdb] [--sortie docs/note_metier.pdf]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from fraudlens.config import load_config  # noqa: E402
from fraudlens.db import connect, read  # noqa: E402

BLEU = colors.HexColor("#257de0")
NOMS_SCENARIOS = {"RESEAU_ORGANISE": "Réseau organisé (téléphones et IBAN partagés)",
                  "COLLUSION_EXPERT_GARAGE": "Collusion expert-garage",
                  "TEMOIN_RECURRENT": "Témoin de complaisance",
                  "GARAGE_CESSE": "Garage radié qui reçoit encore des sinistres",
                  "OPPORTUNISTE": "Fraude opportuniste (circonstances arrangées)"}
GRIS = colors.HexColor("#666666")


def pct(x, d=0):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def nb(x):
    return f"{int(x):,}".replace(",", " ")


def styles():
    s = getSampleStyleSheet()
    base = ParagraphStyle("b", parent=s["Normal"], fontName="Helvetica", fontSize=9.2, leading=12.2,
                          alignment=TA_LEFT, spaceAfter=3)
    return {
        "titre": ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=BLEU,
                                spaceAfter=2),
        "sous": ParagraphStyle("s", parent=base, textColor=GRIS, fontSize=9, spaceAfter=8),
        "h": ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=BLEU,
                            spaceBefore=6, spaceAfter=3),
        "p": base,
        "petit": ParagraphStyle("pe", parent=base, fontSize=7.8, leading=10, textColor=GRIS),
        "cell": ParagraphStyle("c", parent=base, fontSize=8.3, leading=10.3, spaceAfter=0),
    }


def tableau(data, largeurs, st):
    rows = [[Paragraph(str(c), st["cell"]) for c in r] for r in data]
    t = Table(rows, colWidths=largeurs, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2fc")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, BLEU),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dddddd")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def construire(con, sortie: Path, cfg: dict) -> Path:
    st = styles()
    f = read(con, "SELECT * FROM synthese_financiere").iloc[0]
    ev = read(con, "SELECT * FROM modele_evaluation WHERE echantillon LIKE 'Test%'").set_index("strategie")
    taux = f.nb_fraudes / f.nb_dossiers
    var = read(con, "SELECT * FROM signaux_variables WHERE variable NOT IN ('incoherence_contrat_vehicule', "
                    "'type_contrat') ORDER BY iv DESC LIMIT 6")
    a12 = read(con, "SELECT count(*) n FROM controles_anomalies WHERE code = 'A12'")["n"][0]
    mods = read(con, "SELECT * FROM signaux_modalites")
    perf = read(con, "SELECT c.code, c.libelle, p.precision, p.lift, p.nb_declenchements, p.avis "
                     "FROM regles_catalogue c JOIN regles_performance p USING (code) WHERE echantillon = 'Test'")
    qual = read(con, "SELECT * FROM v_qualite_synthese")
    nb_ctrl = int(qual["nb_controles"].sum())
    rejets = read(con, "SELECT count(DISTINCT cle) n FROM rejets")["n"][0]
    regle_ok = perf[perf["avis"] == "Discriminante"]
    regle_ko = perf[perf["avis"].str.startswith("À revoir")]
    cap = cfg["alertes"]["capacite_investigation"]
    h = cfg["hypotheses_financieres"]
    retenue = ev[ev["retenue"]].index[0]

    E = [Paragraph("FraudLens : prioriser les dossiers sinistres auto à instruire", st["titre"]),
         Paragraph("Note de synthèse pour les équipes fraude · données publiques réelles, chiffres produits par le "
                   "pipeline", st["sous"]),
         Paragraph("Le besoin", st["h"]),
         Paragraph(f"Une équipe fraude ne peut pas examiner tous les dossiers. La question opérationnelle est donc : "
                   f"<b>chaque mois, quels {pct(cap)} des dossiers faut-il instruire en priorité, et pourquoi ?</b> "
                   "FraudLens y répond par une file d'alertes classée, où chaque dossier arrive avec ses motifs, "
                   "lisibles par un enquêteur.", st["p"]),
         Paragraph("Ce que fait le dispositif", st["h"]),
         tableau([["Étape", "Ce qui est fait", "Pour l'analyste fraude"],
                  ["1. Fiabiliser", f"{nb_ctrl} contrôles qualité automatiques sur trois sources ; {nb(rejets)} "
                   f"dossier{'s' if rejets > 1 else ''} écarté{'s' if rejets > 1 else ''} pour anomalie bloquante, "
                   "les autres anomalies signalées sur le dossier",
                   "Un jeu de données documenté et fiable"],
                  ["2. Explorer", "Taux de fraude par caractéristique, avec marge d'incertitude ; repérage des "
                   "gestionnaires au taux atypique", "Les signaux qui comptent vraiment"],
                  ["3. Scorer", "17 règles métier lisibles + un modèle statistique qui apprend des dossiers passés ; "
                   "chaque score est expliqué", "Une file d'alertes priorisée et motivée"],
                  ["4. Relier", "Analyse de réseau : assurés liés par un téléphone, un IBAN ou un témoin ; "
                   "concentrations expert-garage ; garages radiés", "Les fraudes organisées, invisibles dossier par dossier"],
                  ["5. Piloter", "Tableau de bord Streamlit et export Excel mis à jour automatiquement",
                   "Suivi mensuel des alertes et de leur rendement"]],
                 [2.4 * cm, 9.6 * cm, 5.3 * cm], st),
         Paragraph("Les résultats, à capacité d'instruction égale", st["h"]),
         Paragraph(f"Test sur l'année 1996, jamais vue pendant l'apprentissage (1994-1995) : {nb(f.nb_dossiers)} dossiers "
                   f"dont {nb(f.nb_fraudes)} fraudes avérées ({pct(taux, 1)}). Si l'on instruisait {pct(cap)} des "
                   f"dossiers au hasard, environ {pct(taux, 1)} des dossiers instruits seraient frauduleux.", st["p"]),
         tableau([["Approche", "Fraudes parmi les alertes", "Part des fraudes de l'année repérées",
                   "Gain par rapport au hasard"]]
                 + [[f"<b>{k} (retenue)</b>" if k == retenue else k,
                     pct(r.precision_capacite), pct(r.rappel_capacite), f"× {r.lift_capacite:.1f}".replace(".", ",")]
                    for k, r in ev.iterrows()],
                 [6.2 * cm, 3.6 * cm, 4.3 * cm, 3.2 * cm], st),
         Paragraph("La stratégie retenue est choisie sur les années d'apprentissage (validation croisée), sans "
                   "regarder 1996 : le résultat de test est donc honnête.", st["petit"]),
         Spacer(1, 4),
         Paragraph(f"<b>Ordre de grandeur financier (hypothèses à remplacer par les montants réels)</b> : avec "
                   f"{nb(h['cout_moyen_dossier_fraude_eur'])} € évités par fraude avérée et "
                   f"{nb(h['cout_instruction_dossier_eur'])} € d'instruction par alerte, la file de l'année représente "
                   f"{nb(f.montant_evite_estime_eur / 1000)} k€ évités pour {nb(f.cout_instruction_eur / 1000)} k€ "
                   f"d'instruction, soit {str(f.retour_sur_investissement).replace('.', ',')} € évités par euro investi.", st["p"]),
         PageBreak()]

    lignes = [["Signal", "Situation la plus risquée", "Taux de fraude", "Force"]]
    for r in var.itertuples():
        m = mods[(mods["variable"] == r.variable) & (mods["nb_dossiers"] >= 30)].sort_values("lift", ascending=False)
        if len(m):
            top = m.iloc[0]
            lignes.append([r.libelle_variable, top.modalite, f"{pct(top.taux_fraude)} (× {top.lift:.1f})".replace(".", ","), r.force])
    E += [Paragraph("Les signaux de fraude qui ressortent des données", st["h"]),
          tableau(lignes, [5.6 * cm, 4.6 * cm, 3.6 * cm, 3.5 * cm], st),
          Spacer(1, 3),
          Paragraph(f"Sur les 17 règles métier, {len(regle_ok)} se révèlent discriminantes sur l'année de test "
                    f"(au moins deux fois plus de fraude que la moyenne) et {len(regle_ko)} sont « à revoir » : elles "
                    "déclenchent sur des dossiers moins suspects que la moyenne. C'est le rôle du dispositif : "
                    "confronter l'intuition métier aux données et ajuster les règles avec les experts.", st["p"])]
    try:
        fr = read(con, "SELECT * FROM fr_evaluation")
        aucun = fr[fr["scenario"] == "AUCUN"].iloc[0]
        lignes = [["Schéma de fraude (simulé)", "Dossiers", "Retrouvés"]]
        for r in fr[fr["scenario"] != "AUCUN"].itertuples():
            lignes.append([NOMS_SCENARIOS.get(r.scenario, r.scenario), nb(r.nb_sinistres), pct(r.taux_detection)])
        E += [Paragraph("Fraudes organisées : l'analyse de réseau (démonstration sur portefeuille simulé)", st["h"]),
              Paragraph("Aucune base publique ne relie sinistres, assurés, garages et experts. Pour démontrer la méthode, "
                        "un portefeuille français a été simulé : circonstances d'accidents réels (BAAC 2024), garages "
                        "aux caractéristiques réelles (SIRENE), personnes et fraudes fictives. Résultat : ", st["p"]),
              tableau(lignes, [10.5 * cm, 3 * cm, 3.8 * cm], st),
              Paragraph(f"Faux positifs : {pct(aucun.taux_detection, 1)} des dossiers sans fraude injectée déclenchent une "
                        "alerte. Ces taux valident la méthode sur des schémas connus ; ils ne mesurent pas la détection "
                        "réelle, où les réseaux sont plus discrets.", st["petit"])]
    except Exception:
        pass
    E += [Paragraph("Limites et suites proposées", st["h"]),
          Paragraph("• Les dossiers labellisés sont américains (1994-1996) et ne comportent ni montants ni texte : "
                    "la méthode est transposable, les chiffres non. • Le label ne couvre que les fraudes découvertes, et il "
                    f"est quasi absent sur {a12} mois entiers (dossiers probablement non enquêtés, contrôle A12). "
                    "• Suites : brancher les données internes (montants, pièces, historique des enquêtes) ; mesurer le "
                    "taux de confirmation réel des alertes ; enrichir le graphe (adresses, véhicules, intermédiaires) ; "
                    "revoir les règles « à revoir » avec les enquêteurs.", st["p"]),
          Paragraph("Sources : Vehicle Insurance Claim Fraud (Angoss/Oracle) ; Bases annuelles des accidents corporels "
                    "(ONISR, data.gouv.fr, licence ouverte) ; répertoire SIRENE (INSEE) via l'API Recherche "
                    "d'entreprises. Code, tests et documentation : dépôt GitHub FraudLens.", st["petit"])]
    sortie.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(sortie), pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.4 * cm, title="FraudLens : note métier", author="FraudLens")
    doc.build(E)
    return sortie


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base")
    p.add_argument("--sortie", default=str(ROOT / "docs" / "note_metier.pdf"))
    a = p.parse_args()
    cfg = load_config()
    con = connect(a.base or cfg["base"], read_only=True)
    try:
        print(construire(con, Path(a.sortie), cfg))
    finally:
        con.close()


if __name__ == "__main__":
    main()
