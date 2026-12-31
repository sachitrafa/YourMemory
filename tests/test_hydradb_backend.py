"""
HydraDB graph backend tests.

Offline tests run without a HydraDB server. Live tests run only when
HYDRADB_TEST_URI is set.

Run:
    python -m pytest tests/test_hydradb_backend.py -q
    HYDRADB_TEST_URI=bolt://localhost:7687 HYDRADB_TEST_PASSWORD=... \\
        python -m pytest tests/test_hydradb_backend.py -q
"""

import os
import sys
import uuid

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.graph.hydradb_backend import require_memory_id


LIVE_URI = os.getenv("HYDRADB_TEST_URI")
LIVE = pytest.mark.skipif(not LIVE_URI, reason="HYDRADB_TEST_URI is not set")


def test_require_memory_id_accepts_zero_and_positive():
    assert require_memory_id(0) == 0
    assert require_memory_id(42) == 42


def test_require_memory_id_rejects_negative():
    with pytest.raises(ValueError, match="non-negative integer"):
        require_memory_id(-1)


def test_require_memory_id_rejects_non_integer():
    with pytest.raises(ValueError, match="non-negative integer"):
        require_memory_id(1.5)
    with pytest.raises(ValueError, match="non-negative integer"):
        require_memory_id("7")
    with pytest.raises(ValueError, match="non-negative integer"):
        require_memory_id(True)


def test_factory_defaults_to_networkx(monkeypatch, tmp_path):
    monkeypatch.delenv("GRAPH_BACKEND", raising=False)
    monkeypatch.setenv("YOURMEMORY_PATH", str(tmp_path))
    from src.graph import get_graph_backend, reset_graph_backend
    from src.graph.networkx_backend import NetworkXBackend

    reset_graph_backend()
    backend = get_graph_backend()
    try:
        assert isinstance(backend, NetworkXBackend)
    finally:
        reset_graph_backend()


def test_factory_networkx_when_explicit(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPH_BACKEND", "networkx")
    monkeypatch.setenv("YOURMEMORY_PATH", str(tmp_path))
    from src.graph import get_graph_backend, reset_graph_backend
    from src.graph.networkx_backend import NetworkXBackend

    reset_graph_backend()
    try:
        backend = get_graph_backend()
        assert isinstance(backend, NetworkXBackend)
    finally:
        reset_graph_backend()


def test_factory_selects_hydradb(monkeypatch):
    monkeypatch.setenv("GRAPH_BACKEND", "hydradb")
    from src.graph import reset_graph_backend
    import src.graph as graph_pkg
    import src.graph.hydradb_backend as hydradb_mod

    class FakeHydra:
        def close(self):
            pass

    monkeypatch.setattr(hydradb_mod, "HydraDBBackend", FakeHydra)
    reset_graph_backend()
    try:
        backend = graph_pkg.get_graph_backend()
        assert isinstance(backend, FakeHydra)
    finally:
        reset_graph_backend()


def test_missing_password_raises(monkeypatch):
    monkeypatch.setenv("HYDRADB_USERNAME", "hydradb")
    monkeypatch.delenv("HYDRADB_PASSWORD", raising=False)
    from src.graph.hydradb_backend import _get_driver

    with pytest.raises(ValueError, match="HYDRADB_PASSWORD"):
        _get_driver()


def test_missing_driver_raises_install_hint(monkeypatch):
    import builtins
    from src.graph import hydradb_backend

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "neo4j":
            raise ImportError("no neo4j")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"yourmemory\[hydradb\]"):
        hydradb_backend._get_driver()


def _live_backend(monkeypatch):
    password = os.getenv("HYDRADB_TEST_PASSWORD") or os.getenv("HYDRADB_PASSWORD")
    if not password:
        pytest.skip("HYDRADB_TEST_PASSWORD or HYDRADB_PASSWORD is not set")
    monkeypatch.setenv("HYDRADB_URI", LIVE_URI)
    monkeypatch.setenv("HYDRADB_USERNAME", os.getenv("HYDRADB_TEST_USERNAME", "hydradb"))
    monkeypatch.setenv("HYDRADB_PASSWORD", password)
    monkeypatch.setenv("HYDRADB_DATABASE", os.getenv("HYDRADB_TEST_DATABASE", "default"))
    from src.graph.hydradb_backend import HydraDBBackend
    return HydraDBBackend()


def _ids():
    # Keep ids unique and non-negative across live runs on a shared graph.
    base = uuid.uuid4().int % 1_000_000_000
    return base + 1, base + 2, base + 3, base + 4


@LIVE
def test_live_factory_selection(monkeypatch):
    password = os.getenv("HYDRADB_TEST_PASSWORD") or os.getenv("HYDRADB_PASSWORD")
    if not password:
        pytest.skip("HYDRADB_TEST_PASSWORD or HYDRADB_PASSWORD is not set")
    monkeypatch.setenv("GRAPH_BACKEND", "hydradb")
    monkeypatch.setenv("HYDRADB_URI", LIVE_URI)
    monkeypatch.setenv("HYDRADB_USERNAME", os.getenv("HYDRADB_TEST_USERNAME", "hydradb"))
    monkeypatch.setenv("HYDRADB_PASSWORD", password)
    monkeypatch.setenv("HYDRADB_DATABASE", os.getenv("HYDRADB_TEST_DATABASE", "default"))
    from src.graph import get_graph_backend, reset_graph_backend
    from src.graph.hydradb_backend import HydraDBBackend

    reset_graph_backend()
    try:
        backend = get_graph_backend()
        assert isinstance(backend, HydraDBBackend)
    finally:
        reset_graph_backend()


@LIVE
def test_live_upsert_preserves_recall_proxy(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, _, _, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.boost_node_and_neighbors(a, "alice")  # no neighbors, no-op
        backend._run(
            "MATCH (m:Memory {id: $mid}) SET m.recall_proxy = $v",
            mid=a, v=0.42,
        )
        backend.upsert_node(a, "alice", 0.5, 0.6, "strategy")
        node = backend._read_node(a)
        assert node["recall_proxy"] == 0.42
        assert node["strength"] == 0.5
        assert node["category"] == "strategy"
        assert node["user_id"] == "alice"
    finally:
        backend.delete_node(a)
        backend.close()


@LIVE
def test_live_strength_update(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, _, _, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        assert backend.get_node_strength(a) == 0.8
        backend.update_node_strength(a, 0.33)
        assert backend.get_node_strength(a) == 0.33
        missing = a + 50
        assert backend.get_node_strength(missing) is None
    finally:
        backend.delete_node(a)
        backend.close()


@LIVE
def test_live_edges_keep_max_weight(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, b, _, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.upsert_node(b, "alice", 0.7, 0.6, "fact")
        backend.upsert_edge(a, b, "related", 0.3)
        backend.upsert_edge(a, b, "entity:x", 0.55)
        backend.upsert_edge(a, b, "related", 0.2)
        rows = backend._run(
            """
            MATCH (s:Memory {id: $src})-[r:RELATES]->(t:Memory {id: $tgt})
            RETURN r.weight AS weight, r.relation AS relation
            """,
            src=a, tgt=b,
        )
        assert len(rows) == 1
        assert rows[0]["weight"] == 0.55
        assert rows[0]["relation"] == "related"
    finally:
        backend.delete_node(a)
        backend.delete_node(b)
        backend.close()


@LIVE
def test_live_missing_endpoint_skips_edge(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, b, _, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.upsert_edge(a, b, "related", 0.4)
        rows = backend._run(
            "MATCH (n {id: $mid}) RETURN n.id AS id",
            mid=b,
        )
        assert rows == []
        neighbors = backend.get_neighbors(a, "alice", max_depth=1)
        assert neighbors == []
    finally:
        backend.delete_node(a)
        backend.close()


@LIVE
def test_live_bidirectional_traversal(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, b, _, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.upsert_node(b, "alice", 0.7, 0.6, "fact")
        backend.upsert_edge(a, b, "related", 0.4)

        from_a = backend.get_neighbors(a, "alice", max_depth=1)
        from_b = backend.get_neighbors(b, "alice", max_depth=1)
        assert [n["memory_id"] for n in from_a] == [b]
        assert [n["memory_id"] for n in from_b] == [a]
        assert from_a[0]["edge_weight"] == 0.4
        assert from_b[0]["edge_weight"] == 0.4
        assert from_a[0]["distance"] == 1
    finally:
        backend.delete_node(a)
        backend.delete_node(b)
        backend.close()


@LIVE
def test_live_user_isolation_allows_pass_through(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, b, c, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.upsert_node(b, "bob", 0.9, 0.9, "fact")
        backend.upsert_node(c, "alice", 0.6, 0.5, "fact")
        backend.upsert_edge(a, b, "related", 0.8)
        backend.upsert_edge(b, c, "related", 0.5)

        neighbors = backend.get_neighbors(a, "alice", max_depth=2)
        ids = {n["memory_id"] for n in neighbors}
        assert b not in ids
        assert c in ids
        match = next(n for n in neighbors if n["memory_id"] == c)
        assert match["distance"] == 2
        assert match["edge_weight"] == pytest.approx(0.4)

        bob = backend.get_neighbors(a, "bob", max_depth=1)
        assert [n["memory_id"] for n in bob] == [b]
    finally:
        backend.delete_node(a)
        backend.delete_node(b)
        backend.delete_node(c)
        backend.close()


@LIVE
def test_live_boost_listing_and_delete(monkeypatch):
    backend = _live_backend(monkeypatch)
    a, b, c, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.8, 0.7, "fact")
        backend.upsert_node(b, "alice", 0.7, 0.6, "fact")
        backend.upsert_node(c, "bob", 0.9, 0.9, "fact")
        backend.upsert_edge(a, b, "related", 0.5)

        boosted = backend.boost_node_and_neighbors(a, "alice", boost=0.2, max_depth=1)
        assert boosted == [b]
        node_b = backend._read_node(b)
        assert node_b["recall_proxy"] == pytest.approx(0.1)

        listed = backend.get_all_nodes_for_user("alice")
        listed_ids = {n["memory_id"] for n in listed}
        assert a in listed_ids and b in listed_ids
        assert c not in listed_ids

        backend.delete_node(a)
        assert backend.get_node_strength(a) is None
        leftover = backend._run(
            """
            MATCH (s:Memory {id: $src})-[r:RELATES]->(t:Memory {id: $tgt})
            RETURN r.weight AS weight
            """,
            src=a, tgt=b,
        )
        assert leftover == []
        assert backend.get_node_strength(b) == 0.7
    finally:
        backend.delete_node(a)
        backend.delete_node(b)
        backend.delete_node(c)
        backend.close()


@LIVE
def test_live_graph_store_end_to_end(monkeypatch, tmp_path):
    password = os.getenv("HYDRADB_TEST_PASSWORD") or os.getenv("HYDRADB_PASSWORD")
    if not password:
        pytest.skip("HYDRADB_TEST_PASSWORD or HYDRADB_PASSWORD is not set")

    db_path = str(tmp_path / "hydradb_e2e.duckdb")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("YOURMEMORY_DB", db_path)
    monkeypatch.setenv("GRAPH_BACKEND", "hydradb")
    monkeypatch.setenv("HYDRADB_URI", LIVE_URI)
    monkeypatch.setenv("HYDRADB_USERNAME", os.getenv("HYDRADB_TEST_USERNAME", "hydradb"))
    monkeypatch.setenv("HYDRADB_PASSWORD", password)
    monkeypatch.setenv("HYDRADB_DATABASE", os.getenv("HYDRADB_TEST_DATABASE", "default"))

    from src.db.migrate import migrate
    from src.graph import get_graph_backend, reset_graph_backend
    import src.graph.graph_store as graph_store

    reset_graph_backend()
    graph_store._graph = None
    migrate()

    backend = get_graph_backend()
    a, b, c, _ = _ids()
    try:
        backend.upsert_node(a, "alice", 0.9, 0.8, "fact")
        backend.upsert_node(b, "alice", 0.8, 0.7, "fact")
        backend.upsert_node(c, "alice", 0.2, 0.2, "fact")
        backend.upsert_edge(a, b, "related", 0.6)
        backend.upsert_edge(b, c, "related", 0.5)

        expanded = graph_store.expand_with_graph([a], "alice", top_k=5)
        expanded_ids = [item[0] for item in expanded]
        assert b in expanded_ids
        assert c in expanded_ids

        boosted = graph_store.propagate_recall(a, "alice")
        assert b in boosted

        assert graph_store.chain_safe_to_prune(c, "alice", threshold=0.5) is False
        backend.update_node_strength(b, 0.1)
        backend.update_node_strength(a, 0.1)
        assert graph_store.chain_safe_to_prune(c, "alice", threshold=0.5) is True
    finally:
        backend.delete_node(a)
        backend.delete_node(b)
        backend.delete_node(c)
        reset_graph_backend()
        graph_store._graph = None
