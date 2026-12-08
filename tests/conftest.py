"""Shared setup for the audit tests.

The project scripts are plain modules inside src/<stage>/ that import each
other by bare name, so every stage folder is added to sys.path.

Tests that need data open data/agro.duckdb in READ-ONLY mode and are skipped
if the database does not exist. No test writes to the repository: the ingest
tests work in pytest's temporary folders and never touch the network.

Every test asserts the CORRECT behaviour. A failing test means the defect
described in its docstring is present (see the audit report for the IDs).
"""

import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_FILE = ROOT / "data" / "agro.duckdb"

for stage in ("ingest", "load", "transform", "model", "simulation", "checks", "forecast", "analysis", "export"):
    path = str(ROOT / "src" / stage)
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_configure(config):
    config.addinivalue_line("markers", "db: needs data/agro.duckdb (opened read-only)")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


@pytest.fixture(scope="session")
def con():
    """Read-only connection to the project database."""
    if not DB_FILE.exists():
        pytest.skip(f"{DB_FILE} not found")
    connection = duckdb.connect(str(DB_FILE), read_only=True)
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def heavy_steer_weekly(con):
    """Weekly heavy steer prices, exactly as the simulation loads them."""
    import sell_or_wait
    return sell_or_wait.load_heavy_steer_weekly(con)
