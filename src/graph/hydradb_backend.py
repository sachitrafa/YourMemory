"""
HydraDB graph backend. Opt-in via GRAPH_BACKEND=hydradb.
Requires: pip install 'yourmemory[hydradb]'  (neo4j driver over Bolt)

Connection:
    HYDRADB_URI       default bolt://localhost:7687
    HYDRADB_USERNAME  default hydradb (any non-empty username)
    HYDRADB_PASSWORD  required; the HydraDB auth token
    HYDRADB_DATABASE  default default (the graph id)
"""

import os
from collections import deque
from typing import Optional

from src.graph.backend import GraphBackend


def require_memory_id(value, name: str = "memory_id") -> int:
    """HydraDB node ids are caller-supplied non-negative integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be a non-negative integer, got {value!r}"
        )
    if value < 0:
        raise ValueError(
            f"{name} must be a non-negative integer, got {value!r}"
        )
    return value


def _get_driver():
    try:
        from neo4j import GraphDatabase  # type: ignore
    except ImportError:
        raise ImportError(
            "neo4j driver not installed. Run: pip install 'yourmemory[hydradb]'"
        )
    uri = os.getenv("HYDRADB_URI", "bolt://localhost:7687")
    user = os.getenv("HYDRADB_USERNAME", "hydradb")
    pw = os.getenv("HYDRADB_PASSWORD", "")
    if not user:
        raise ValueError("HYDRADB_USERNAME must be a non-empty string")
    if not pw:
        raise ValueError(
            "HYDRADB_PASSWORD is required (the HydraDB auth token)"
        )
    return GraphDatabase.driver(uri, auth=(user, pw))


class HydraDBBackend(GraphBackend):
    """
    Graph backend that persists nodes and edges in HydraDB.

    Schema matches the Neo4j backend, with HydraDB's integer id as the key:
      (:Memory {id, memory_id, user_id, strength, importance, category, recall_proxy})
      -[:RELATES {relation, weight}]->
    """

    def __init__(self):
        self._database = os.getenv("HYDRADB_DATABASE", "default")
        self._driver = _get_driver()

    def _session(self):
        return self._driver.session(database=self._database)

    def _run(self, query: str, **params):
        with self._session() as session:
            result = session.run(query, **params)
            return [record.data() for record in result]

    def _node_exists(self, memory_id: int) -> bool:
        rows = self._run(
            "MATCH (m:Memory {id: $mid}) RETURN m.id AS id",
            mid=memory_id,
        )
        return bool(rows)

    def _read_node(self, memory_id: int) -> Optional[dict]:
        rows = self._run(
            """
            MATCH (m:Memory {id: $mid})
            RETURN m.id AS memory_id,
                   m.user_id AS user_id,
                   m.strength AS strength,
                   m.importance AS importance,
                   m.category AS category,
                   m.recall_proxy AS recall_proxy
            """,
            mid=memory_id,
        )
        return rows[0] if rows else None

    def _adjacent(self, memory_id: int) -> list:
        # One-hop undirected reads work on the documented HydraDB engines.
        # Variable-length undirected paths do not, so BFS stays client-side.
        return self._run(
            """
            MATCH (a:Memory {id: $mid})-[r:RELATES]-(b:Memory)
            RETURN b.id AS memory_id, b.user_id AS user_id, r.weight AS weight
            """,
            mid=memory_id,
        )

    # ------------------------------------------------------------------ #
    # Node operations
    # ------------------------------------------------------------------ #

    def upsert_node(self, memory_id: int, user_id: str, strength: float,
                    importance: float, category: str) -> None:
        mid = require_memory_id(memory_id)
        existing = self._read_node(mid)
        recall_proxy = 0.0
        if existing is not None and existing.get("recall_proxy") is not None:
            recall_proxy = existing["recall_proxy"]
        # Isolated nodes use the documented UNWIND MERGE/SET batch shape.
        # Read-then-write keeps recall_proxy; concurrent writers are not atomic.
        self._run(
            """
            UNWIND $rows AS row
            MERGE (n {id: row.id})
            SET n:Memory,
                n.memory_id = row.memory_id,
                n.user_id = row.user_id,
                n.strength = row.strength,
                n.importance = row.importance,
                n.category = row.category,
                n.recall_proxy = row.recall_proxy
            """,
            rows=[{
                "id": mid,
                "memory_id": mid,
                "user_id": user_id,
                "strength": strength,
                "importance": importance,
                "category": category,
                "recall_proxy": recall_proxy,
            }],
        )

    def update_node_strength(self, memory_id: int, strength: float) -> None:
        mid = require_memory_id(memory_id)
        self._run(
            "MATCH (m:Memory {id: $mid}) SET m.strength = $strength",
            mid=mid, strength=strength,
        )

    def get_node_strength(self, memory_id: int) -> Optional[float]:
        mid = require_memory_id(memory_id)
        rows = self._run(
            "MATCH (m:Memory {id: $mid}) RETURN m.strength AS strength",
            mid=mid,
        )
        if not rows:
            return None
        return rows[0]["strength"]

    def get_all_nodes_for_user(self, user_id: str) -> list:
        rows = self._run(
            """
            MATCH (m:Memory)
            WHERE m.user_id = $uid
            RETURN m.id AS memory_id,
                   m.strength AS strength,
                   m.importance AS importance,
                   m.category AS category,
                   m.recall_proxy AS recall_proxy
            """,
            uid=user_id,
        )
        return [
            {
                "memory_id": r["memory_id"],
                "user_id": user_id,
                "strength": r["strength"],
                "importance": r["importance"],
                "category": r["category"],
                "recall_proxy": r["recall_proxy"],
            }
            for r in rows
        ]

    def delete_node(self, memory_id: int) -> None:
        mid = require_memory_id(memory_id)
        self._run(
            "MATCH (m:Memory {id: $mid}) DETACH DELETE m",
            mid=mid,
        )

    # ------------------------------------------------------------------ #
    # Edge operations
    # ------------------------------------------------------------------ #

    def upsert_edge(self, source_id: int, target_id: int,
                    relation: str, weight: float) -> None:
        src = require_memory_id(source_id, "source_id")
        tgt = require_memory_id(target_id, "target_id")
        # MERGE of a missing endpoint would create a bare node. Skip, like Neo4j.
        if not self._node_exists(src) or not self._node_exists(tgt):
            return

        existing = self._run(
            """
            MATCH (a:Memory {id: $src})-[r:RELATES]->(b:Memory {id: $tgt})
            RETURN r.weight AS weight, r.relation AS relation
            """,
            src=src, tgt=tgt,
        )
        if not existing:
            self._run(
                """
                MERGE (a {id: $src})-[r:RELATES {relation: $relation, weight: $weight}]->(b {id: $tgt})
                """,
                src=src, tgt=tgt, relation=relation, weight=weight,
            )
            return

        current = existing[0].get("weight")
        if current is None or weight > current:
            # Read-then-write. Two concurrent upserts can race.
            self._run(
                """
                MATCH (a:Memory {id: $src})-[r:RELATES]->(b:Memory {id: $tgt})
                SET r.weight = $weight
                """,
                src=src, tgt=tgt, weight=weight,
            )

    # ------------------------------------------------------------------ #
    # Traversal
    # ------------------------------------------------------------------ #

    def get_neighbors(self, memory_id: int, user_id: str,
                      max_depth: int = 2) -> list:
        """
        Undirected walk up to max_depth hops.
        Paths may pass through another user's nodes, matching Neo4j.
        Only nodes owned by user_id are returned.
        """
        mid = require_memory_id(memory_id)
        if max_depth < 1 or not self._node_exists(mid):
            return []

        best: dict[int, tuple[int, float, Optional[str]]] = {}
        queue = deque([(mid, 0, 1.0)])

        while queue:
            node, depth, cum_weight = queue.popleft()
            if depth >= max_depth:
                continue
            for row in self._adjacent(node):
                nbr = row["memory_id"]
                edge_w = row["weight"] if row["weight"] is not None else 0.5
                new_weight = cum_weight * edge_w
                new_depth = depth + 1
                prev = best.get(nbr)
                if prev is None or new_weight > prev[1]:
                    best[nbr] = (new_depth, new_weight, row.get("user_id"))
                    queue.append((nbr, new_depth, new_weight))

        results = []
        for nbr, (distance, edge_weight, owner) in best.items():
            if nbr == mid:
                continue
            if owner != user_id:
                continue
            results.append({
                "memory_id": nbr,
                "distance": distance,
                "edge_weight": edge_weight,
            })
        results.sort(key=lambda item: item["edge_weight"], reverse=True)
        return results

    def boost_node_and_neighbors(self, memory_id: int, user_id: str,
                                  boost: float = 0.2,
                                  max_depth: int = 1) -> list:
        neighbors = self.get_neighbors(memory_id, user_id, max_depth=max_depth)
        if not neighbors:
            return []
        boosted = []
        for nbr in neighbors:
            nid = nbr["memory_id"]
            node = self._read_node(nid)
            if node is None:
                continue
            current = node.get("recall_proxy")
            if current is None:
                current = 0.0
            # Read-then-write. Concurrent boosts on the same node can race.
            self._run(
                "MATCH (m:Memory {id: $mid}) SET m.recall_proxy = $value",
                mid=nid, value=current + boost * nbr["edge_weight"],
            )
            boosted.append(nid)
        return boosted

    def close(self) -> None:
        self._driver.close()
