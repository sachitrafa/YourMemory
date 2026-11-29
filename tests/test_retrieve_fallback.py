"""
Regression tests for the similarity fallback in retrieve().

Guards the bug where the Postgres path had no fallback below SIMILARITY_THRESHOLD (0.50):
the DuckDB and SQLite paths retried at SIMILARITY_THRESHOLD_FALLBACK (0.20), Postgres did not,
so on Postgres a query whose best memory scored 0.48 returned nothing at all.

Memories are written with hand-built embeddings whose cosine similarity to the query is known
exactly, so no embedding model is loaded and results are deterministic.

DuckDB always runs (throwaway file). Postgres runs only when YOURMEMORY_TEST_PG_URL points at a
disposable database with the pgvector extension, e.g.
    YOURMEMORY_TEST_PG_URL=postgresql://user:pass@localhost:5432/ym_test python tests/test_retrieve_fallback.py

Run:
    python tests/test_retrieve_fallback.py
"""

import math
import os
import sys

# ── Isolated test DB (same pattern as test_pools.py) ─────────────────────────
TEST_DB = "/tmp/yourmemory_test_retrieve_fallback.duckdb"
if os.path.exists(TEST_DB):
    os.remove(TEST_DB)
os.environ["DATABASE_URL"] = ""
os.environ["YOURMEMORY_DB"] = TEST_DB

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.db.connection import get_conn  # noqa: E402
from src.db.migrate import migrate  # noqa: E402
from src.services import retrieve as R  # noqa: E402

DIM = 768
QUERY = [1.0] + [0.0] * (DIM - 1)


def vec(cos):
    """Unit vector with exactly `cos` cosine similarity to QUERY."""
    return [cos, math.sqrt(1.0 - cos * cos)] + [0.0] * (DIM - 2)


# content -> cosine similarity to the query
STRONG = {"strong match": 0.90}
MID = {"mid match a": 0.40, "mid match b": 0.30}      # between the fallback (0.20) and the main gate (0.50)
WEAK = {"unrelated": 0.10}                            # below the fallback: never returned
NEAR_MISS = {"near miss": 0.48}                       # the shape of the original Postgres bug


def seed(backend, user, memories):
    conn = get_conn()
    for content, cos in memories.items():
        if backend == "postgres":
            cur = conn.cursor()
            cur.execute("DELETE FROM memories WHERE user_id = %s AND content = %s", (user, content))
            cur.execute("INSERT INTO memories (user_id, content, category, importance, embedding)"
                        " VALUES (%s, %s, 'fact', 0.5, %s::vector)",
                        (user, content, "[" + ",".join(str(x) for x in vec(cos)) + "]"))
            cur.close()
        else:
            conn.execute("DELETE FROM memories WHERE user_id = ? AND content = ?", [user, content])
            conn.execute("INSERT INTO memories (user_id, content, category, importance, embedding)"
                         " VALUES (?, ?, 'fact', 0.5, ?)", [user, content, vec(cos)])
    if backend == "postgres":
        conn.commit()
    conn.close()


def run_retrieve(backend, user, top_k):
    fn = R._retrieve_postgres if backend == "postgres" else R._retrieve_duckdb
    return [m["content"] for m in fn(user, "test query", QUERY, top_k, None)["memories"]]


def check(backend):
    failures = []

    def expect(name, got, want):
        if got != want:
            failures.append(f"[{backend}] {name}: got {got}, want {want}")

    # 1. Nothing passes 0.50 -> fall back to 0.20 (the original Postgres bug returned []).
    seed(backend, f"{backend}_near_miss", NEAR_MISS)
    expect("near miss is returned via the fallback", run_retrieve(backend, f"{backend}_near_miss", 5), ["near miss"])

    # 2. Some pass 0.50 but fewer than top_k -> top up from the fallback band, ranked, never below 0.20.
    seed(backend, f"{backend}_topup", {**STRONG, **MID, **WEAK})
    expect("top-up to top_k", run_retrieve(backend, f"{backend}_topup", 3), ["strong match", "mid match a", "mid match b"])
    expect("weak memory stays excluded", "unrelated" in run_retrieve(backend, f"{backend}_topup", 10), False)

    # 3. Enough pass 0.50 -> the main gate alone decides, no fallback rows mixed in.
    expect("no top-up when the gate already fills top_k", run_retrieve(backend, f"{backend}_topup", 1), ["strong match"])
    return failures


def main():
    migrate()
    failures = check("duckdb")
    pg = os.getenv("YOURMEMORY_TEST_PG_URL")
    if pg:
        os.environ["DATABASE_URL"] = pg
        migrate()
        failures += check("postgres")
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("DELETE FROM memories WHERE user_id LIKE 'postgres_%%'")
        conn.commit()
        conn.close()
    else:
        print("skip postgres: set YOURMEMORY_TEST_PG_URL to a disposable pgvector database to run it")
    if failures:
        print("FAIL\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"OK ({'duckdb + postgres' if pg else 'duckdb'})")


if __name__ == "__main__":
    main()
