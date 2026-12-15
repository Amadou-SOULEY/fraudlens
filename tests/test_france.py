import pandas as pd

from fraudlens.db import read
from fraudlens.reseau import indicateurs_sirene


def test_portefeuille_marque_simule(con):
    s = read(con, "SELECT est_simule FROM fr_sinistres")
    assert s["est_simule"].all()


def test_aucun_nom_de_garage_reel_dans_le_simule(con):
    cols = read(con, "SELECT * FROM fr_garages LIMIT 1").columns
    assert "denomination" not in cols and "siren" not in cols


def test_scenarios_retrouves(con):
    ev = read(con, "SELECT * FROM fr_evaluation").set_index("scenario")
    assert ev.loc["RESEAU_ORGANISE", "taux_detection"] >= 0.8
    assert ev.loc["TEMOIN_RECURRENT", "taux_detection"] >= 0.8
    assert ev.loc["COLLUSION_EXPERT_GARAGE", "taux_detection"] >= 0.8
    assert ev.loc["AUCUN", "taux_detection"] < 0.05     # peu de faux positifs


def test_vraisemblance(con):
    s = read(con, "SELECT * FROM fr_sinistres WHERE scenario_fraude = 'OPPORTUNISTE'")
    assert (s["nb_invraisemblances"] > 0).mean() > 0.3
    assert (s.loc[s["nb_invraisemblances"] > 0, "motifs_vraisemblance"].str.len() > 0).all()


def test_indicateurs_sirene():
    g = pd.DataFrame({"siren": ["1", "2", "3"], "adresse": ["1 RUE A", "1 rue a", "2 RUE B"],
                      "date_creation": pd.to_datetime(["2020-01-01", "2026-06-01", "2000-01-01"]),
                      "etat_administratif": ["A", "A", "C"]})
    d = pd.DataFrame({"siren": ["1", "2"], "id_dirigeant": ["DIR-x", "DIR-x"]})
    r = indicateurs_sirene(g, d, pd.Timestamp("2026-12-01")).set_index("siren")
    assert r.loc["1", "nb_garages_meme_adresse"] == 2
    assert r.loc["2", "cree_moins_1_an"] and r.loc["3", "est_cesse"]
    assert r.loc["1", "nb_garages_dirigeant_commun"] == 2
