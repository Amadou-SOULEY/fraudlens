"""Génération de la documentation à partir du code (catalogue des contrôles et des règles,
dictionnaire des données). La CI vérifie que docs/ est à jour."""

from __future__ import annotations

from .dictionnaire import markdown as dictionnaire_markdown
from .quality import CONTROLES
from .regles import REGLES
from .simulation import SCENARIOS


def catalogue_controles() -> str:
    lignes = ["# Catalogue des contrôles qualité", "",
              "_Généré par `fraudlens docs` depuis `fraudlens/quality.py`. Ne pas modifier à la main._", "",
              "Gravités : **BLOQUANT** (ligne écartée du jeu analyste, table `rejets`), **MAJEUR** (ligne "
              "conservée et signalée), **INFO** (indicateur de suivi).", ""]
    for src, titre in [("angoss", "Sinistres (Angoss)"), ("baac", "Accidents BAAC"), ("sirene", "Garages SIRENE")]:
        lignes += [f"## {titre}", "", "| Code | Contrôle | Dimension | Gravité | Description |", "|---|---|---|---|---|"]
        for c in CONTROLES:
            if c.source == src:
                lignes.append(f"| {c.code} | {c.libelle} | {c.dimension} | {c.gravite} | {c.description} |")
        lignes.append("")
    return "\n".join(lignes)


def catalogue_regles() -> str:
    lignes = ["# Catalogue des règles métier", "",
              "_Généré par `fraudlens docs` depuis `fraudlens/regles.py`. Ne pas modifier à la main._", "",
              "Le score règles d'un dossier est la somme des poids des règles déclenchées. La performance de "
              "chaque règle (précision, lift, rappel) est recalculée à chaque exécution et visible dans "
              "l'application (page Règles) et l'export Excel.", "",
              "| Code | Règle | Famille | Poids | Justification métier |", "|---|---|---|---|---|"]
    lignes += [f"| {r.code} | {r.libelle} | {r.famille} | {r.poids} | {r.justification} |" for r in REGLES]
    lignes += ["", "## Scénarios de fraude simulés (portefeuille France)", "", "| Scénario | Description |",
               "|---|---|"]
    lignes += [f"| `{k}` | {v} |" for k, v in SCENARIOS.items()]
    return "\n".join(lignes) + "\n"


def dictionnaire() -> str:
    return dictionnaire_markdown()
