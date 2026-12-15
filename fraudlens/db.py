"""Accès à l'entrepôt DuckDB et journal des traitements (piste d'audit)."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from . import __version__
from .config import ROOT, path

SQL_DIR = Path(__file__).resolve().parent / "sql"

JOURNAL_DDL = """
CREATE TABLE IF NOT EXISTS journal_traitements (
    id_traitement INTEGER,
    etape VARCHAR,
    debut TIMESTAMP,
    fin TIMESTAMP,
    statut VARCHAR,
    nb_lignes BIGINT,
    detail VARCHAR,
    version_code VARCHAR
);
CREATE TABLE IF NOT EXISTS manifeste_sources (
    source VARCHAR,
    fichier VARCHAR,
    url VARCHAR,
    taille_octets BIGINT,
    sha256 VARCHAR,
    nb_lignes BIGINT,
    charge_le TIMESTAMP
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None, microsecond=0)


def code_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5).stdout.strip()
    except Exception:
        sha = ""
    return f"{__version__}+{sha}" if sha else __version__


def connect(db: str | Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    p = path(db) if str(db) != ":memory:" else db
    if p != ":memory:":
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(p), read_only=read_only)
    if not read_only:
        for stmt in JOURNAL_DDL.split(";"):
            if stmt.strip():
                exe(con, stmt)
    return con


def exe(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list:
    """Exécute une requête et consomme entièrement son résultat (DuckDB exige qu'un résultat soit lu
    avant la requête suivante sur la même connexion)."""
    return con.execute(sql, params or []).fetchall()


def write_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> int:
    """Remplace une table par le contenu d'un DataFrame (chargement idempotent)."""
    con.register("_df_tmp", df)
    exe(con, f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df_tmp')
    con.unregister("_df_tmp")
    return len(df)


def read(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    return con.execute(sql, params or []).fetchdf()


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str) -> None:
    for stmt in (SQL_DIR / name).read_text(encoding="utf-8").split(";"):
        if stmt.strip() and not all(ln.strip().startswith("--") or not ln.strip() for ln in stmt.splitlines()):
            exe(con, stmt)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register_source(con, source: str, fichier: Path, url: str | None, nb_lignes: int) -> None:
    exe(con, "DELETE FROM manifeste_sources WHERE source = ? AND fichier = ?", [source, fichier.name])
    exe(con, "INSERT INTO manifeste_sources VALUES (?,?,?,?,?,?,?)",
                [source, fichier.name, url, fichier.stat().st_size, sha256(fichier), nb_lignes, utcnow()])


# Exemple :
#     with Etape(con, "chargement_angoss") as e:
#         e.nb_lignes = ...
# écrit une ligne dans journal_traitements, avec statut OK ou ECHEC et la version du code.
class Etape:
    """Gestionnaire de contexte qui trace une étape dans journal_traitements."""

    def __init__(self, con, etape: str):
        self.con, self.etape = con, etape
        self.nb_lignes: int | None = None
        self.detail = ""

    def __enter__(self):
        self.debut = utcnow()
        nxt = exe(self.con, "SELECT coalesce(max(id_traitement), 0) + 1 FROM journal_traitements")[0][0]
        self.id = nxt
        return self

    def __exit__(self, exc_type, exc, tb):
        statut = "OK" if exc is None else "ECHEC"
        detail = self.detail if exc is None else f"{exc_type.__name__}: {exc}"[:500]
        exe(self.con, "INSERT INTO journal_traitements VALUES (?,?,?,?,?,?,?,?)",
                         [self.id, self.etape, self.debut, utcnow(), statut, self.nb_lignes, detail, code_version()])
        return False
