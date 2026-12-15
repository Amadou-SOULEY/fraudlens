from fraudlens import quality
from fraudlens.db import read


def test_codes_uniques():
    codes = [c.code for c in quality.CONTROLES]
    assert len(codes) == len(set(codes)) >= 20


def resultats(con):
    return read(con, "SELECT * FROM controles_resultats").set_index("code")


def test_defauts_injectes_detectes(con):
    r = resultats(con)
    assert r.loc["A05", "nb_anomalies"] == 10     # âges à 0
    assert r.loc["A07", "nb_anomalies"] == 5      # contrat Sport / véhicule Berline
    assert r.loc["A03", "nb_anomalies"] == 1      # déclaration à 0
    assert r.loc["A03", "statut"] == "KO"
    assert r.loc["A01", "statut"] == "OK"
    assert r.loc["B04", "nb_anomalies"] >= 1      # heure 25:10


def test_rejets_exclus_du_jeu_analyste(con):
    rej = read(con, "SELECT cle FROM rejets")["cle"].astype(int)
    ids = read(con, "SELECT id_dossier FROM sinistres_analyste")["id_dossier"]
    total = read(con, "SELECT count(*) n FROM sinistres")["n"][0]
    assert len(rej) >= 1
    assert not ids.isin(rej).any()
    assert len(ids) == total - rej.nunique()


def test_age_neutralise(con):
    assert read(con, "SELECT count(*) n FROM sinistres_analyste WHERE age_conducteur = 0")["n"][0] == 0


def test_profilage_toutes_tables(con):
    t = set(read(con, "SELECT DISTINCT table_ FROM profil_colonnes")["table_"])
    assert {"sinistres", "baac_caracteristiques", "sirene_garages"} <= t


def test_journal(con):
    j = read(con, "SELECT etape, statut FROM journal_traitements")
    assert (j["statut"] == "OK").all()
    assert {"chargement_angoss", "controles_qualite", "detection"} <= set(j["etape"])
