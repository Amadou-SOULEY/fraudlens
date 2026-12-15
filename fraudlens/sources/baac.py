"""Accidents corporels de la circulation routière en France (BAAC, ONISR, data.gouv.fr).

Quatre fichiers par année (caractéristiques, lieux, véhicules, usagers), liés par `Num_Acc`.
Ils servent de référentiel de vraisemblance : à quelle heure, par quel temps, avec quelle luminosité
et quel type de collision les accidents réels se produisent-ils, par département et par mois ?

Limite : les BAAC ne recensent que les accidents corporels (au moins une victime), pas les sinistres
purement matériels qui forment l'essentiel des sinistres auto.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd
import requests

from .download import USER_AGENT, download

log = logging.getLogger(__name__)

FICHIERS = ("caracteristiques", "lieux", "vehicules", "usagers")
MOTIFS = {"caracteristiques": r"carac", "lieux": r"lieux", "vehicules": r"^vehicules[-_]\d{4}",
          "usagers": r"usagers"}

LUMINOSITE = {1: "Plein jour", 2: "Crépuscule ou aube", 3: "Nuit sans éclairage public",
              4: "Nuit, éclairage non allumé", 5: "Nuit avec éclairage public allumé"}
METEO = {1: "Normale", 2: "Pluie légère", 3: "Pluie forte", 4: "Neige ou grêle", 5: "Brouillard ou fumée",
         6: "Vent fort ou tempête", 7: "Temps éblouissant", 8: "Temps couvert", 9: "Autre"}
COLLISION = {1: "Frontale (2 véhicules)", 2: "Par l'arrière (2 véhicules)", 3: "Par le côté (2 véhicules)",
             4: "En chaîne (3 véhicules et +)", 5: "Collisions multiples (3 véhicules et +)", 6: "Autre collision",
             7: "Sans collision"}
GRAVITE = {1: "Indemne", 2: "Tué", 3: "Blessé hospitalisé", 4: "Blessé léger"}
AGGLO = {1: "Hors agglomération", 2: "En agglomération"}
NOMENCLATURES = {"lum": LUMINOSITE, "atm": METEO, "col": COLLISION, "agg": AGGLO}


def ressources(api: str, dataset_id: str, annees: list[int]) -> list[tuple[int, str, str, str]]:
    """Liste (année, type de fichier, titre, url) des ressources CSV du jeu data.gouv.fr."""
    r = requests.get(f"{api}{dataset_id}/", timeout=60, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    out = []
    for res in r.json()["resources"]:
        titre = (res.get("title") or "").lower()
        url = res.get("url") or ""
        nom = url.rsplit("/", 1)[-1].lower()
        for an in annees:
            if str(an) not in titre + nom or "immatricul" in titre + nom:
                continue
            for typ, motif in MOTIFS.items():
                if re.search(motif, titre) or re.search(motif, nom):
                    out.append((an, typ, res.get("title"), url))
    # une seule ressource par (année, type) : la première listée (la plus récente sur data.gouv.fr)
    vu, uniques = set(), []
    for an, typ, titre, url in out:
        if (an, typ) not in vu:
            vu.add((an, typ))
            uniques.append((an, typ, titre, url))
    return uniques


def telecharger(cfg: dict, dossier: Path) -> list[tuple[Path, str]]:
    fichiers = []
    for an, typ, _titre, url in ressources(cfg["api"], cfg["dataset_id"], cfg["annees"]):
        dest = dossier / f"{typ}-{an}.csv"
        fichiers.append((dest, download([url], dest)))
    return fichiers


def trouver_fichiers(dossier: Path, annees: list[int]) -> dict[tuple[int, str], Path]:
    """Repère les fichiers BAAC d'un dossier, quel que soit leur nommage d'origine (caract-2023.csv,
    Caract_2024.csv, caracteristiques-2024.csv…)."""
    trouves = {}
    for p in sorted(dossier.glob("*.csv")):
        nom = p.name.lower()
        if "immatricul" in nom:
            continue
        for an in annees:
            if str(an) not in nom:
                continue
            for typ, motif in MOTIFS.items():
                if re.search(motif, nom):
                    trouves.setdefault((an, typ), p)
    return trouves


def lire(p: Path) -> pd.DataFrame:
    raw = p.read_bytes()
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    sep = ";" if txt[:2000].count(";") > txt[:2000].count(",") else ","
    df = pd.read_csv(io.StringIO(txt), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [c.strip().strip('"').lstrip("﻿") for c in df.columns]
    df = df.rename(columns={"Accident_Id": "Num_Acc"})
    return df.apply(lambda s: s.str.strip())


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")


def normaliser_caracteristiques(df: pd.DataFrame, annee: int) -> pd.DataFrame:
    out = pd.DataFrame({"num_acc": df["Num_Acc"], "annee": annee})
    for c in ["jour", "mois", "lum", "agg", "int", "atm", "col"]:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    out["an"] = pd.to_numeric(df["an"], errors="coerce").astype("Int64")
    hm = df["hrmn"].str.extract(r"^(\d{1,2}):?(\d{2})$")
    out["heure"] = pd.to_numeric(hm[0], errors="coerce").astype("Int64")
    out["minute"] = pd.to_numeric(hm[1], errors="coerce").astype("Int64")
    out["hrmn_brut"] = df["hrmn"]
    out["dep"] = df["dep"].str.upper().str.zfill(2)
    out["com"] = df["com"].str.upper()
    out["lat"] = _num(df["lat"])
    out["lon"] = _num(df["long"])
    out["date_accident"] = pd.to_datetime(
        dict(year=out["an"], month=out["mois"], day=out["jour"]), errors="coerce")
    out["jour_semaine"] = out["date_accident"].dt.dayofweek + 1
    for c in ["lum", "atm", "col", "agg"]:
        out[c] = out[c].where(out[c] != -1)  # -1 = non renseigné
    return out


def normaliser_vehicules(df: pd.DataFrame, annee: int) -> pd.DataFrame:
    out = pd.DataFrame({"num_acc": df["Num_Acc"], "annee": annee, "id_vehicule": df.get("id_vehicule"),
                        "num_veh": df["num_veh"]})
    for c in ["catv", "obs", "obsm", "choc", "manv", "motor"]:
        if c in df:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return out


def normaliser_usagers(df: pd.DataFrame, annee: int) -> pd.DataFrame:
    out = pd.DataFrame({"num_acc": df["Num_Acc"], "annee": annee, "id_usager": df.get("id_usager"),
                        "id_vehicule": df.get("id_vehicule"), "num_veh": df["num_veh"]})
    for c in ["catu", "grav", "sexe", "an_nais", "trajet"]:
        if c in df:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return out


def normaliser_lieux(df: pd.DataFrame, annee: int) -> pd.DataFrame:
    out = pd.DataFrame({"num_acc": df["Num_Acc"], "annee": annee})
    for c in ["catr", "circ", "surf", "infra", "situ", "vma", "plan", "prof"]:
        if c in df:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return out


NORMALISEURS = {"caracteristiques": normaliser_caracteristiques, "lieux": normaliser_lieux,
                "vehicules": normaliser_vehicules, "usagers": normaliser_usagers}
