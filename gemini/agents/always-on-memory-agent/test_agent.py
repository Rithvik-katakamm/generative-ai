# ruff: noqa: S101, PLR2004, PLC0415, INP001 — pytest asserts/fixtures in a standalone sample test
"""Tests for the consolidation citation gate in agent.py.

Run with: pytest test_agent.py
Requires the sample's dependencies (requirements.txt); skipped otherwise.
"""

from types import ModuleType

import pytest
from _pytest.monkeypatch import MonkeyPatch

pytest.importorskip("google.adk")


@pytest.fixture()
def agent_module(tmp_path: object, monkeypatch: MonkeyPatch) -> ModuleType:
    """Import agent.py against a temporary database."""
    monkeypatch.setenv("MEMORY_DB", str(tmp_path / "memory.db"))
    import importlib

    import agent

    importlib.reload(agent)
    return agent


def _seed(agent: ModuleType, n: int = 3) -> list[int]:
    """Store n memories and return their IDs."""
    ids = []
    for i in range(n):
        result = agent.store_memory(
            raw_text=f"raw {i}",
            summary=f"summary {i}",
            entities=[],
            topics=[],
            importance=0.5,
            source="test",
        )
        ids.append(result["memory_id"])
    return ids


def test_rejects_fabricated_source_ids(agent_module: ModuleType) -> None:
    """A consolidation citing a nonexistent source ID is rejected and nothing is written."""
    ids = _seed(agent_module)
    result = agent_module.store_consolidation(
        source_ids=[ids[0], 9999], summary="s", insight="i", connections=[]
    )
    assert result["status"] == "rejected"
    assert result["invalid_ids"] == [9999]
    # Nothing was written.
    db = agent_module.get_db()
    assert db.execute("SELECT COUNT(*) FROM consolidations").fetchone()[0] == 0
    db.close()


def test_rejects_fabricated_connection_endpoints(agent_module: ModuleType) -> None:
    """A connection pointing at a nonexistent memory is rejected."""
    ids = _seed(agent_module)
    result = agent_module.store_consolidation(
        source_ids=[ids[0], ids[1]],
        summary="s",
        insight="i",
        connections=[{"from_id": ids[0], "to_id": 7777, "relationship": "related"}],
    )
    assert result["status"] == "rejected"
    assert result["invalid_ids"] == [7777]


def test_valid_consolidation_still_writes(agent_module: ModuleType) -> None:
    """Consolidations citing only real memory IDs write normally."""
    ids = _seed(agent_module)
    result = agent_module.store_consolidation(
        source_ids=ids[:2],
        summary="s",
        insight="i",
        connections=[{"from_id": ids[0], "to_id": ids[1], "relationship": "related"}],
    )
    assert result["status"] == "consolidated"
    db = agent_module.get_db()
    assert db.execute("SELECT COUNT(*) FROM consolidations").fetchone()[0] == 1
    consolidated = db.execute(
        "SELECT COUNT(*) FROM memories WHERE consolidated = 1"
    ).fetchone()[0]
    assert consolidated == 2
    db.close()
