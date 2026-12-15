"""Portefeuille de sinistres France SIMULÉ, construit sur des données réelles.

Pourquoi simuler ? Aucune base publique ne relie des sinistres à des assurés, des garages, des
experts et des témoins : ces données sont nominatives et restent chez les assureurs. Pour montrer
la méthode d'analyse de réseau et le contrôle de vraisemblance, on construit un portefeuille dont :

- les circonstances (date, heure, département, commune, luminosité, météo, type de collision,
  nombre de véhicules) sont celles d'accidents RÉELS tirés des BAAC ;
- les garages réparateurs reprennent les attributs RÉELS de garages SIRENE du même département
  (date de création, état administratif, date de fermeture), sous un identifiant pseudonymisé :
  aucun garage réel n'est associé à une fraude simulée ;
- les assurés, téléphones, IBAN, experts, témoins et montants sont FICTIFS ;
- des schémas de fraude connus sont injectés, avec leur étiquette, pour mesurer ce que la
  méthode retrouve.

Toutes les tables qui en sont issues portent le préfixe `fr_` et la colonne `est_simule`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = {
    "RESEAU_ORGANISE": "Réseau organisé : assurés liés par des téléphones et IBAN communs, même garage, "
                       "témoin récurrent, collisions par l'arrière répétées",
    "COLLUSION_EXPERT_GARAGE": "Collusion expert-garage : un expert oriente ses dossiers vers un garage, "
                               "montants majorés",
    "TEMOIN_RECURRENT": "Témoin de complaisance présent dans de nombreux sinistres sans lien apparent",
    "GARAGE_CESSE": "Garage radié du répertoire SIRENE qui continue de recevoir des sinistres",
    "OPPORTUNISTE": "Fraude opportuniste : circonstances arrangées, déclaration tardive, montant gonflé",
}


def _ids(prefix: str, n: int, start: int = 1) -> list[str]:
    return [f"{prefix}{i:05d}" for i in range(start, start + n)]


def simuler(acc: pd.DataFrame, garages: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sc = cfg["simulation"]
    rng = np.random.default_rng(sc["graine"])
    deps = [str(d) for d in sc["departements"]]
    # Chaque sinistre simulé reprend les circonstances d'un accident réel BAAC (sans remise).
    a = acc[(acc["annee"] == sc["annee"]) & acc["dep"].isin(deps)].dropna(
        subset=["heure", "lum", "atm", "col", "date_accident"]).reset_index(drop=True)
    n = min(sc["n_sinistres"], len(a))
    a = a.sample(n=n, random_state=sc["graine"]).reset_index(drop=True)

    # Seuls les garages actifs sont proposés aux sinistres « normaux » ; un garage radié n'apparaît
    # que dans le scénario GARAGE_CESSE.
    # Garages : pseudonymes portant les attributs réels de garages SIRENE du département
    g = garages[garages["departement_requete"].astype(str).isin(deps)].copy()
    g = g.sample(frac=1, random_state=sc["graine"]).reset_index(drop=True)
    actifs = []
    pools = {}
    for dep in deps:
        gd = g[g["departement_requete"].astype(str) == dep]
        ouverts = gd[gd["etat_administratif"] == "A"].head(120)
        pools[dep] = ouverts
        actifs.append(ouverts)
    ref_garages = pd.concat(actifs, ignore_index=True)
    ref_garages["id_garage"] = _ids("GAR-", len(ref_garages))
    cesses = g[(g["etat_administratif"] == "C") & (g["date_fermeture"] < pd.Timestamp(f"{sc['annee']}-01-01"))]

    nb_assures = int(n * 0.88)
    assures = _ids("ASS-", nb_assures)
    s = pd.DataFrame({
        "id_sinistre": [f"FR-{sc['annee']}-{i:06d}" for i in range(1, n + 1)],
        "num_acc_baac": a["num_acc"], "date_accident": a["date_accident"], "heure": a["heure"].astype(int),
        "mois": a["mois"].astype(int), "jour_semaine": a["jour_semaine"].astype(int), "dep": a["dep"],
        "com": a["com"], "lum": a["lum"].astype(int), "atm": a["atm"].astype(int), "col": a["col"].astype(int),
        "nb_vehicules": a["nb_vehicules"].astype(int),
    })
    s["id_assure"] = rng.choice(assures, n)
    num_ass = s["id_assure"].str[4:].astype(int)
    s["telephone"] = "TEL-" + num_ass.astype(str).str.zfill(6)
    s["iban"] = "IBAN-" + num_ass.astype(str).str.zfill(6)
    # garage : tiré parmi les garages du département, popularité hétérogène (loi de Zipf)
    s["id_garage"] = None
    for dep in deps:
        idx = s.index[s["dep"] == dep]
        pool = ref_garages[ref_garages["departement_requete"].astype(str) == dep]["id_garage"].values
        if len(pool) == 0 or len(idx) == 0:
            continue
        # Popularité inégale des garages (loi de Zipf), comme dans un vrai réseau de réparateurs.
        w = 1 / np.arange(1, len(pool) + 1) ** 0.8
        s.loc[idx, "id_garage"] = rng.choice(pool, len(idx), p=w / w.sum())
    experts = {dep: _ids(f"EXP-{dep}-", 6) for dep in deps}
    s["id_expert"] = [rng.choice(experts[d]) for d in s["dep"]]
    temoin = rng.random(n) < 0.18
    s["id_temoin"] = np.where(temoin, ["TEM-" + str(i).zfill(6) for i in range(n)], None)
    s["delai_declaration_jours"] = np.minimum(rng.geometric(0.25, n) - 1, 120)
    base = {1: 3200, 2: 1900, 3: 2300, 4: 2800, 5: 3500, 6: 1600, 7: 1400}
    s["montant_estime_eur"] = (s["col"].map(base).fillna(2000) * rng.lognormal(0, 0.55, n)).round(0)
    s["scenario_fraude"] = None

    def injecter(idx, scenario):
        s.loc[idx, "scenario_fraude"] = scenario

    dispo = set(s.index)

    # Tire k sinistres « normaux » pour y injecter un schéma ; un sinistre ne sert qu'à un scénario.
    def prendre(k, dep=None):
        cand = [i for i in dispo if dep is None or s.at[i, "dep"] == dep]
        choix = list(rng.choice(cand, size=min(k, len(cand)), replace=False))
        dispo.difference_update(choix)
        return choix

    d1, d2, d3, d4 = (deps + deps)[:4]
    # 1. Réseau organisé (16 sinistres, 9 assurés, 3 téléphones, 2 IBAN, 1 garage, 1 témoin)
    idx = prendre(16, d2)
    membres = _ids("ASS-R", 9, 90001)
    s.loc[idx, "id_assure"] = rng.choice(membres, len(idx))
    s.loc[idx, "telephone"] = rng.choice(["TEL-R00001", "TEL-R00002", "TEL-R00003"], len(idx))
    s.loc[idx, "iban"] = rng.choice(["IBAN-R00001", "IBAN-R00002"], len(idx))
    s.loc[idx, "id_garage"] = s.loc[idx[0], "id_garage"]
    s.loc[idx, "id_temoin"] = np.where(rng.random(len(idx)) < 0.7, "TEM-R00001", None)
    s.loc[idx, "col"] = 2
    s.loc[idx, "nb_vehicules"] = 2
    s.loc[idx, "montant_estime_eur"] = (s.loc[idx, "montant_estime_eur"] * 1.6).round(0)
    injecter(idx, "RESEAU_ORGANISE")
    # 2. Collusion expert-garage (30 sinistres)
    idx = prendre(30, d1)
    exp = experts[d1][0]
    gar = s.loc[[i for i in s.index if s.at[i, "dep"] == d1]]["id_garage"].value_counts().index[-1]
    s.loc[idx, "id_expert"] = exp
    s.loc[idx, "id_garage"] = gar
    s.loc[idx, "montant_estime_eur"] = (s.loc[idx, "montant_estime_eur"] * 1.8).round(0)
    injecter(idx, "COLLUSION_EXPERT_GARAGE")
    # 3. Témoin récurrent (8 sinistres d'assurés distincts)
    idx = prendre(8, d3)
    s.loc[idx, "id_temoin"] = "TEM-R00002"
    injecter(idx, "TEMOIN_RECURRENT")
    # 4. Garage radié (12 sinistres)
    if len(cesses):
        gc = cesses[cesses["departement_requete"].astype(str) == d4].head(1)
        if len(gc) == 0:
            gc = cesses.head(1)
        gc = gc.assign(id_garage=f"GAR-{len(ref_garages) + 1:05d}")
        ref_garages = pd.concat([ref_garages, gc], ignore_index=True)
        idx = prendre(12, d4)
        s.loc[idx, "id_garage"] = gc["id_garage"].iloc[0]
        injecter(idx, "GARAGE_CESSE")
    # 5. Fraude opportuniste (120 sinistres) : circonstances arrangées
    idx = prendre(120)
    for k, i in enumerate(idx):
        mode = k % 3
        if mode == 0:     # plein jour en pleine nuit
            s.at[i, "heure"], s.at[i, "lum"] = int(rng.choice([1, 2, 3])), 1
        elif mode == 1:   # neige ou grêle en été
            s.at[i, "mois"] = int(rng.choice([6, 7, 8]))
            s.at[i, "atm"] = 4
            s.at[i, "date_accident"] = s.at[i, "date_accident"].replace(month=s.at[i, "mois"], day=15)
        else:             # collision frontale déclarée avec un seul véhicule
            s.at[i, "col"], s.at[i, "nb_vehicules"] = 1, 1
    s.loc[idx, "delai_declaration_jours"] = rng.integers(25, 90, len(idx))
    s.loc[idx, "montant_estime_eur"] = (s.loc[idx, "montant_estime_eur"] * 1.5).round(0)
    injecter(idx, "OPPORTUNISTE")

    s["jour_semaine"] = pd.to_datetime(s["date_accident"]).dt.dayofweek + 1
    s["date_declaration"] = pd.to_datetime(s["date_accident"]) + pd.to_timedelta(s["delai_declaration_jours"], "D")
    s["est_fraude_simulee"] = s["scenario_fraude"].notna()
    s["est_simule"] = True
    garages_sim = ref_garages[["id_garage", "departement_requete", "date_creation", "date_fermeture",
                               "etat_administratif", "tranche_effectif", "categorie_entreprise"]] \
        .rename(columns={"departement_requete": "dep"})
    garages_sim["est_simule"] = True
    s.attrs["garages"] = garages_sim
    return s


def baac_fixture(annee: int = 2024, n: int = 3000, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Petits fichiers au format brut BAAC, pour les tests."""
    rng = np.random.default_rng(seed)
    deps = rng.choice(["13", "93", "69", "59", "75"], n)
    mois = rng.integers(1, 13, n)
    jour = rng.integers(1, 29, n)
    heure = np.clip(rng.normal(14, 5, n).round(), 0, 23).astype(int)
    nuit = (heure < 7) | (heure > 20)
    lum = np.where(nuit, rng.choice([3, 5], n), np.where(rng.random(n) < 0.9, 1, 2))
    atm = rng.choice([1, 2, 3, 8, 5, 4], n, p=[0.78, 0.1, 0.03, 0.07, 0.01, 0.01])
    atm = np.where((atm == 4) & np.isin(mois, [5, 6, 7, 8, 9]), 1, atm)
    nbv = rng.choice([1, 2, 3], n, p=[0.3, 0.6, 0.1])
    col = np.where(nbv == 1, 7, np.where(nbv == 2, rng.choice([1, 2, 3, 6], n), rng.choice([4, 5], n)))
    num = [f"{annee}{i:08d}" for i in range(n)]
    carac = pd.DataFrame({"Num_Acc": num, "jour": jour, "mois": mois, "an": annee,
                          "hrmn": [f"{h:02d}:{m:02d}" for h, m in zip(heure, rng.integers(0, 60, n))],
                          "lum": lum, "dep": deps, "com": [f"{d}{rng.integers(1, 400):03d}" for d in deps],
                          "agg": rng.choice([1, 2], n), "int": 1, "atm": atm, "col": col, "adr": "",
                          "lat": [f"{x:.5f}".replace(".", ",") for x in rng.uniform(43, 50.5, n)],
                          "long": [f"{x:.5f}".replace(".", ",") for x in rng.uniform(-1, 7, n)]})
    carac.loc[0, "hrmn"] = "25:10"
    veh = pd.DataFrame([(num[i], f"V{i}-{k}", "ABCD"[k], 7, 0, 2, 1, 1) for i in range(n) for k in range(nbv[i])],
                       columns=["Num_Acc", "id_vehicule", "num_veh", "catv", "obs", "obsm", "choc", "manv"])
    us = veh[["Num_Acc", "id_vehicule", "num_veh"]].copy()
    us["id_usager"] = range(len(us))
    us["catu"], us["grav"], us["sexe"], us["an_nais"] = 1, rng.choice([1, 2, 3, 4], len(us)), 1, 1980
    lieux = pd.DataFrame({"Num_Acc": num, "catr": 3, "circ": 2, "surf": 1, "infra": 0, "situ": 1, "vma": 50})
    return {"caracteristiques": carac.astype(str), "vehicules": veh.astype(str), "usagers": us.astype(str),
            "lieux": lieux.astype(str)}


def sirene_fixture(n: int = 400, seed: int = 2) -> list[dict]:
    """Petit extrait au format de l'API Recherche d'entreprises, pour les tests."""
    rng = np.random.default_rng(seed)

    def luhn_siren(base8: str) -> str:
        for c in range(10):
            s = base8 + str(c)
            tot = sum((d * 2 - 9 if d * 2 > 9 else d * 2) if i % 2 else d
                      for i, d in enumerate(int(x) for x in reversed(s)))
            if tot % 10 == 0:
                return s
        return base8 + "0"

    items = []
    for i in range(n):
        dep = ["13", "93", "69", "59"][i % 4]
        cesse = rng.random() < 0.2
        creation = pd.Timestamp("1990-01-01") + pd.Timedelta(days=int(rng.integers(0, 12000)))
        items.append({
            "siren": luhn_siren(f"{80000000 + i:08d}"), "nom_complet": f"GARAGE TEST {i}",
            "nature_juridique": "5499", "activite_principale": "45.20A", "categorie_entreprise": "PME",
            "date_creation": str(creation.date()),
            "date_fermeture": str((creation + pd.Timedelta(days=2000)).date()) if cesse else None,
            "etat_administratif": "C" if cesse else "A", "tranche_effectif_salarie": "01",
            "nombre_etablissements": 1, "nombre_etablissements_ouverts": 0 if cesse else 1,
            "siege": {"siret": None, "adresse": f"{i % 50} RUE DES TESTS {dep}000 VILLE",
                      "code_postal": f"{dep}000", "libelle_commune": "VILLE", "commune": f"{dep}001",
                      "departement": dep, "latitude": "45.0", "longitude": "4.0"},
            "dirigeants": [{"type_dirigeant": "personne physique", "nom": f"NOM{i % 300}", "prenoms": "A",
                            "date_de_naissance": "1970-01", "qualite": "Gérant"}],
            "complements": {"est_entrepreneur_individuel": False},
            "_departement_requete": dep,
        })
    return items
