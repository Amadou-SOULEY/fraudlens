import pytest

from fraudlens import pipeline
from fraudlens.config import load_config
from fraudlens.db import connect
from fraudlens.simulation import baac_fixture, sirene_fixture
from fraudlens.sources import angoss


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["simulation"]["n_sinistres"] = 2500
    return c


@pytest.fixture(scope="session")
def base(tmp_path_factory, cfg):
    """Base DuckDB construite de bout en bout sur les jeux de test (sans réseau)."""
    db = tmp_path_factory.mktemp("db") / "test.duckdb"
    con = connect(db)
    pipeline.charger_angoss(con, cfg, brut=angoss.fixture(3000))
    pipeline.charger_baac(con, cfg, bruts={(2024, k): v for k, v in baac_fixture(2024, 5000).items()})
    pipeline.charger_sirene(con, cfg, items=sirene_fixture())
    pipeline.qualite(con, cfg)
    pipeline.detection(con, cfg)
    pipeline.france(con, cfg)
    con.close()
    return db


@pytest.fixture
def con(base):
    c = connect(base, read_only=True)
    yield c
    c.close()
