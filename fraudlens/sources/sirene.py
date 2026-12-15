"""Garages du répertoire SIRENE (INSEE) via l'API publique Recherche d'entreprises.

Activité NAF 45.20A (entretien et réparation de véhicules automobiles légers), dans quelques
départements. Le référentiel sert à profiler les garages réparateurs : date de création, état
administratif, adresses partagées, dirigeants communs à plusieurs garages.

Protection des données : les dirigeants personnes physiques ne sont jamais stockés en clair.
On ne garde qu'un identifiant pseudonymisé (empreinte salée du nom, des prénoms et de l'année de
naissance), suffisant pour relier deux garages qui partagent un dirigeant.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from .download import USER_AGENT

log = logging.getLogger(__name__)
SEL = "fraudlens-pseudonymisation"


def collecter(cfg: dict, dest: Path) -> int:
    """Interroge l'API page par page et écrit les résultats bruts (JSON lines)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dest, "w", encoding="utf-8") as f:
        for dep in cfg["departements"]:
            page, total_pages = 1, 1
            while page <= min(total_pages, cfg.get("pages_max", 400)):
                params = {"activite_principale": cfg["naf"], "departement": dep, "per_page": 25, "page": page}
                for essai in range(5):
                    r = requests.get(cfg["api"], params=params, timeout=60, headers={"User-Agent": USER_AGENT})
                    if r.status_code != 429:
                        break
                    time.sleep(2 ** essai)
                r.raise_for_status()
                js = r.json()
                total_pages = js.get("total_pages", 1)
                for item in js.get("results", []):
                    item["_departement_requete"] = dep
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    n += 1
                page += 1
                time.sleep(cfg.get("pause_secondes", 0.2))
            log.info("SIRENE département %s : %s pages", dep, total_pages)
    return n


def pseudonyme(*parts) -> str:
    base = "|".join(str(p or "").strip().upper() for p in parts)
    return "DIR-" + hashlib.sha256((SEL + base).encode()).hexdigest()[:12]


def lire(fichier: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (garages, liens dirigeants). Un garage = l'unité légale et son siège."""
    garages, dirigeants = [], []
    with open(fichier, encoding="utf-8") as f:
        for ligne in f:
            if not ligne.strip():
                continue
            it = json.loads(ligne)
            siege = it.get("siege") or {}
            garages.append({
                "siren": it.get("siren"),
                "siret_siege": siege.get("siret"),
                "denomination": it.get("nom_complet") or it.get("nom_raison_sociale"),
                "nature_juridique": it.get("nature_juridique"),
                "categorie_entreprise": it.get("categorie_entreprise"),
                "activite_principale": it.get("activite_principale"),
                "date_creation": it.get("date_creation"),
                "date_fermeture": it.get("date_fermeture"),
                "etat_administratif": it.get("etat_administratif"),
                "tranche_effectif": it.get("tranche_effectif_salarie"),
                "nombre_etablissements": it.get("nombre_etablissements"),
                "nombre_etablissements_ouverts": it.get("nombre_etablissements_ouverts"),
                "adresse": siege.get("adresse"),
                "code_postal": siege.get("code_postal"),
                "commune": siege.get("libelle_commune"),
                "code_commune": siege.get("commune"),
                "departement": siege.get("departement"),
                "latitude": siege.get("latitude"),
                "longitude": siege.get("longitude"),
                "departement_requete": it.get("_departement_requete"),
                "est_entrepreneur_individuel": (it.get("complements") or {}).get("est_entrepreneur_individuel"),
            })
            for d in it.get("dirigeants") or []:
                if d.get("type_dirigeant") == "personne physique":
                    cle = pseudonyme(d.get("nom"), d.get("prenoms"), (d.get("date_de_naissance") or "")[:4])
                    typ = "personne physique"
                else:
                    cle = "PM-" + str(d.get("siren") or d.get("denomination"))
                    typ = "personne morale"
                dirigeants.append({"siren": it.get("siren"), "id_dirigeant": cle, "type_dirigeant": typ,
                                   "qualite": d.get("qualite")})
    g = pd.DataFrame(garages)
    for c in ["date_creation", "date_fermeture"]:
        g[c] = pd.to_datetime(g[c], errors="coerce")
    for c in ["latitude", "longitude"]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    return g, pd.DataFrame(dirigeants, columns=["siren", "id_dirigeant", "type_dirigeant", "qualite"])


def siren_valide(siren: str | None) -> bool:
    """Clé de Luhn du SIREN."""
    if not siren or not str(siren).isdigit() or len(str(siren)) != 9:
        return False
    total = 0
    for i, ch in enumerate(reversed(str(siren))):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            d = d - 9 if d > 9 else d
        total += d
    return total % 10 == 0
