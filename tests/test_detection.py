import numpy as np
import pandas as pd

from fraudlens import regles, signaux
from fraudlens.db import read
from fraudlens.modele import precision_rappel_capacite


def test_nombre_de_regles():
    assert 15 <= len(regles.REGLES) <= 20
    assert len({r.code for r in regles.REGLES}) == len(regles.REGLES)


def test_regle_changement_adresse(con):
    df = read(con, "SELECT * FROM sinistres_analyste")
    m = regles.evaluer(df)
    attendu = (df["changement_adresse"] == "< 6 mois").values
    assert (m["R04"].values == attendu).all()


def test_score_regles_somme_des_poids():
    m = pd.DataFrame({r.code: [True, False] for r in regles.REGLES}, index=[1, 2])
    s = regles.score(m)
    assert s[1] == sum(r.poids for r in regles.REGLES) and s[2] == 0


def test_wilson():
    lo, hi = signaux.wilson(np.array([5]), np.array([100]))
    assert 0.02 < lo[0] < 0.05 < hi[0] < 0.12


def test_signaux_iv(con):
    v = read(con, "SELECT * FROM signaux_variables").set_index("variable")
    # changement d'adresse injecté comme signal fort dans le jeu de test
    assert v.loc["changement_adresse", "iv"] > v.loc["sexe", "iv"]


def test_entonnoir():
    df = pd.DataFrame({"g": ["a"] * 200 + ["b"] * 200, "fraude": [1] * 60 + [0] * 140 + [1] * 10 + [0] * 190})
    e = signaux.entonnoir(df, "g").set_index("g")
    assert e.loc["a", "statut"] == "Anormalement élevé"


def test_capacite():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    p, r, n = precision_rappel_capacite(y, s, 0.2)
    assert (n, p, r) == (2, 0.5, 0.5)


def test_evaluation_modeles(con):
    ev = read(con, "SELECT * FROM modele_evaluation")
    assert len(ev) == 8
    assert ev["auc"].between(0.5, 1).all()


def test_file_alertes_respecte_la_capacite(con):
    fa = read(con, "SELECT mois_accident, count(*) n, sum(en_alerte::INT) a FROM file_alertes GROUP BY 1")
    assert (fa["a"] == np.ceil(0.05 * fa["n"])).all()


def test_file_alertes_motifs(con):
    fa = read(con, "SELECT * FROM file_alertes WHERE en_alerte")
    assert (fa["motifs_modele"].str.len() > 0).mean() > 0.9
    assert set(fa["priorite"]) <= {"P1", "P2"}


def test_explications_positives(con):
    e = read(con, "SELECT * FROM explications")
    assert (e["contribution"] > 0).all()


def test_kpi_view(con):
    k = read(con, "SELECT * FROM v_kpi_mensuels")
    assert k["precision"].between(0, 1).all()
