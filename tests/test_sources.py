import io
from datetime import date

import pandas as pd

from fraudlens.simulation import baac_fixture, sirene_fixture
from fraudlens.sources import angoss, baac, sirene


def test_structure_angoss_conforme():
    assert angoss.controle_structure(angoss.fixture(100)) == []


def test_structure_angoss_colonne_manquante():
    brut = angoss.fixture(100).drop(columns=["FraudFound_P"])
    assert any("FraudFound_P" in e for e in angoss.controle_structure(brut))


def test_volumetrie_inattendue():
    assert any("Volumétrie" in e for e in angoss.controle_structure(angoss.fixture(100), nb_attendu=15420))


def test_normalisation_traduit_et_type():
    df = angoss.normaliser(angoss.fixture(200))
    assert set(df["zone"]) <= {"Urbaine", "Rurale"}
    assert df["fraude"].dtype == "Int64"
    assert "Acura" in set(df["marque"]) and "Accura" not in set(df["marque"])
    assert df["mois_accident"].between(1, 12).all()


def test_date_semaine():
    # 1er mars 1994 = mardi ; semaine 1 lundi -> borné au 1er du mois
    assert angoss._date_semaine(1994, 3, 1, 1) == date(1994, 3, 1)
    assert angoss._date_semaine(1994, 3, 2, 3) == date(1994, 3, 9)


def test_declaration_annee_suivante():
    brut = angoss.fixture(5)
    brut.loc[0, ["Month", "MonthClaimed", "Year", "WeekOfMonth", "WeekOfMonthClaimed"]] = ["Dec", "Jan", "1994", "4", "2"]
    brut.loc[0, ["DayOfWeek", "DayOfWeekClaimed"]] = ["Monday", "Monday"]
    df = angoss.normaliser(brut)
    assert df.loc[0, "date_declaration"].year == 1995
    assert 0 < df.loc[0, "delai_declaration_jours"] < 40


def test_domaine_invalide_detecte():
    df = angoss.normaliser(angoss.fixture(50))
    df.loc[3, "zone"] = "Banlieue"
    d = angoss.domaine_invalide(df)
    assert ((d["colonne"] == "zone") & (d["valeur"] == "Banlieue")).any()


def test_baac_lecture_point_virgule_et_decimales(tmp_path):
    f = baac_fixture(2024, 20)["caracteristiques"].rename(columns={"Num_Acc": "Accident_Id"})
    p = tmp_path / "Caract_2024.csv"
    p.write_text(f.to_csv(sep=";", index=False), encoding="utf-8")
    df = baac.lire(p)
    assert "Num_Acc" in df.columns
    c = baac.normaliser_caracteristiques(df, 2024)
    assert c["lat"].between(40, 52).all()
    assert (c["heure"] > 23).sum() == 1  # « 25:10 » repéré par le contrôle B04


def test_baac_trouve_les_noms_d_origine(tmp_path):
    for nom in ["caract-2023.csv", "Caract_2024.csv", "vehicules-2024.csv", "vehicules-immatricules-baac-2023.csv",
                "usagers-2023.csv", "lieux-2024.csv"]:
        (tmp_path / nom).write_text("x")
    t = baac.trouver_fichiers(tmp_path, [2023, 2024])
    assert t[(2023, "caracteristiques")].name == "caract-2023.csv"
    assert t[(2024, "caracteristiques")].name == "Caract_2024.csv"
    assert (2023, "vehicules") not in t  # le fichier des véhicules immatriculés est ignoré


def test_baac_latin1(tmp_path):
    p = tmp_path / "caract-2023.csv"
    p.write_bytes('"Num_Acc";"adr"\n"1";"Rue de l\'Église"\n'.encode("latin-1"))
    assert baac.lire(p).loc[0, "adr"] == "Rue de l'Église"


def test_siren_luhn():
    assert sirene.siren_valide("552100554")      # SIREN connu valide
    assert not sirene.siren_valide("552100555")
    assert not sirene.siren_valide("12345")
    assert not sirene.siren_valide(None)


def test_sirene_pseudonymise_les_dirigeants(tmp_path):
    import json
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in sirene_fixture(20)), encoding="utf-8")
    g, d = sirene.lire(p)
    assert len(g) == 20
    contenu = d.to_csv() + g.to_csv()
    assert "NOM1" not in contenu.replace("NOM1", "", 0) or not any(f"NOM{i}," in contenu for i in range(20))
    assert d["id_dirigeant"].str.startswith("DIR-").all()
    # même personne -> même pseudonyme
    assert sirene.pseudonyme("Dupont", "Jean", "1970") == sirene.pseudonyme(" dupont ", "JEAN", "1970")


def test_profilage():
    from fraudlens.profiling import profiler
    df = pd.DataFrame({"a": [1, 2, None, 4], "b": ["x", "x", "y", ""]})
    p = profiler(df, "t", "s").set_index("colonne")
    assert p.loc["a", "nb_vides"] == 1 and p.loc["b", "nb_vides"] == 1
    assert p.loc["a", "max"] == "4.0"
    assert "x (2)" in p.loc["b", "valeurs_frequentes"]


def test_lecture_csv_bom(tmp_path):
    p = tmp_path / "usagers-2024.csv"
    p.write_bytes(b"\xef\xbb\xbf" + b'"Num_Acc";"num_veh"\n"1";"A01"\n')
    assert list(baac.lire(p).columns) == ["Num_Acc", "num_veh"]
    assert isinstance(io.StringIO, type)
