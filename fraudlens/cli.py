"""Interface en ligne de commande : `fraudlens <étape>`.

    fraudlens telecharger   télécharge Angoss, BAAC (data.gouv.fr) et SIRENE (API Recherche d'entreprises)
    fraudlens charger       charge les fichiers bruts dans l'entrepôt DuckDB
    fraudlens qualite       profilage, contrôles qualité et jeu « prêt analyste »
    fraudlens detection     signaux, règles, modèles, file d'alertes et indicateurs
    fraudlens france        vraisemblance BAAC, portefeuille France simulé et analyse de réseau
    fraudlens export        export Excel pour les analystes
    fraudlens run           enchaîne toutes les étapes
    fraudlens demo          exécute tout le pipeline sur de petits jeux de test (sans réseau)
    fraudlens docs          régénère la documentation générée depuis le code
    fraudlens resume        résumé Markdown du dernier run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import docs, pipeline
from .config import ROOT, load_config, path
from .db import connect, read
from .export import exporter
from .simulation import baac_fixture, sirene_fixture
from .sources import angoss

log = logging.getLogger("fraudlens")


def resume(con) -> str:
    out = ["## FraudLens : résumé du run", ""]
    try:
        q = read(con, "SELECT * FROM v_qualite_synthese")
        out += ["### Qualité des données", "", q.to_markdown(index=False), ""]
        ev = read(con, "SELECT strategie, echantillon, auc, pr_auc, precision_capacite, rappel_capacite, "
                       "lift_capacite FROM modele_evaluation")
        out += ["### Performance (capacité d'instruction)", "", ev.to_markdown(index=False), ""]
        fi = read(con, "SELECT * FROM synthese_financiere")
        out += ["### File d'alertes de l'année de test", "", fi.T.rename(columns={0: "valeur"}).to_markdown(), ""]
    except Exception as e:  # base incomplète
        out.append(f"Résumé partiel : {e}")
    try:
        fr = read(con, "SELECT * FROM fr_evaluation")
        out += ["### Portefeuille France simulé : scénarios retrouvés", "", fr.to_markdown(index=False), ""]
    except Exception:
        pass
    return "\n".join(out)


def ecrire_docs() -> None:
    d = ROOT / "docs"
    (d / "controles_qualite.md").write_text(docs.catalogue_controles(), encoding="utf-8")
    (d / "regles_metier.md").write_text(docs.catalogue_regles(), encoding="utf-8")
    (d / "dictionnaire_donnees.md").write_text(docs.dictionnaire(), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fraudlens", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=["telecharger", "charger", "qualite", "detection", "france", "export", "run",
                                     "demo", "docs", "resume"])
    p.add_argument("--base", help="chemin de la base DuckDB (sinon config/fraudlens.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    cfg = load_config()
    if a.base:
        cfg["base"] = a.base
    if a.etape == "docs":
        if a.base:  # met à jour l'instantané du schéma à partir d'une base existante
            from .dictionnaire import SCHEMA_PATH, schema_base
            con = connect(a.base, read_only=True)
            SCHEMA_PATH.write_text(json.dumps(schema_base(con), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            con.close()
        ecrire_docs()
        return 0
    con = connect(cfg["base"])
    try:
        if a.etape in ("telecharger", "run"):
            pipeline.telecharger(con, cfg)
        if a.etape in ("charger", "run"):
            pipeline.charger_angoss(con, cfg)
            pipeline.charger_baac(con, cfg)
            pipeline.charger_sirene(con, cfg)
        if a.etape == "demo":
            pipeline.charger_angoss(con, cfg, brut=angoss.fixture(4000))
            pipeline.charger_baac(con, cfg, bruts={(2024, k): v for k, v in baac_fixture(2024, 6000).items()})
            pipeline.charger_sirene(con, cfg, items=sirene_fixture())
            cfg["simulation"]["n_sinistres"] = 3000
        if a.etape in ("qualite", "run", "demo"):
            pipeline.qualite(con, cfg)
        if a.etape in ("detection", "run", "demo"):
            pipeline.detection(con, cfg)
        if a.etape in ("france", "run", "demo"):
            pipeline.france(con, cfg)
        if a.etape in ("export", "run", "demo"):
            dest = exporter(con, path("data/export/fraudlens_alertes.xlsx"))
            log.info("Export : %s", dest)
        if a.etape in ("resume", "run", "demo"):
            print(resume(con))
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
