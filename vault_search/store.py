"""Where the vectors live: Postgres with pgvector.

Three tables (sql/schema.sql): ``vectors`` keyed by the unit digest (model and
text), ``units`` mapping every current section of the vault to a digest, and
``state`` holding the indexed commit. A sync replaces ``units`` wholesale in
one transaction, adds the vectors it lacks first, and prunes the ones nothing
points at afterwards, so a reader sees the old index or the new one and never
half of each.

Nearest neighbours are an exact scan. At the size of a personal vault (the
original deployment had about 13,000 units of 1,024 floats) that takes tens
of milliseconds, and an approximate index would cost recall to save time
nobody is waiting for.

``MemoryStore`` is the same interface in plain Python, for the tests.
"""

from __future__ import annotations

import math
import os

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sql", "schema.sql")

# The statements, kept here so tests/test_schema.py runs exactly these.
KNOWN_SQL = "SELECT digest FROM vectors WHERE digest = ANY(%s)"
ADD_VECTOR_SQL = ("INSERT INTO vectors (digest, model, embedding) VALUES (%s, %s, %s::vector)"
                  " ON CONFLICT (digest) DO NOTHING")
SET_COMMIT_SQL = ("INSERT INTO state (key, value) VALUES ('commit', %s)"
                  " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now()")
PRUNE_SQL = "DELETE FROM vectors v WHERE NOT EXISTS (SELECT 1 FROM units u WHERE u.digest = v.digest)"
COMMIT_SQL = "SELECT value FROM state WHERE key = 'commit'"
KNN_SQL = ("SELECT u.rel, u.line, u.kind, 1 - (v.embedding <=> %s::vector) AS sim"
           " FROM units u JOIN vectors v USING (digest)"
           " ORDER BY v.embedding <=> %s::vector LIMIT %s")


def vec_literal(vec) -> str:
    return "[" + ",".join("%.6f" % float(x) for x in vec) + "]"


def schema_sql(path: str = SCHEMA_PATH) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class PgStore:
    def __init__(self, dsn: str, schema_path: str = SCHEMA_PATH):
        self.dsn = dsn
        self.schema_path = schema_path

    def _conn(self):
        import psycopg  # lazy: the stdlib tests never import this module's Postgres side

        return psycopg.connect(self.dsn, connect_timeout=5)

    def ensure_schema(self) -> None:
        """Apply sql/schema.sql (idempotent). Needs the right to create the extension, or an existing one."""
        with self._conn() as c:
            c.execute(schema_sql(self.schema_path))

    def ping(self) -> bool:
        try:
            with self._conn() as c:
                c.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def known(self, digests: list[str]) -> set[str]:
        with self._conn() as c:
            rows = c.execute(KNOWN_SQL, (list(digests),)).fetchall()
        return {r[0] for r in rows}

    def add_vectors(self, model: str, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        with self._conn() as c, c.cursor() as cur:
            cur.executemany(ADD_VECTOR_SQL, [(d, model, vec_literal(v)) for d, v in items])

    def replace_units(self, rows: list[tuple[str, int, str, str, str]], commit: str) -> None:
        """rows: (rel, line, kind, heading, digest). The commit is recorded in the same transaction."""
        with self._conn() as c, c.transaction(), c.cursor() as cur:
            cur.execute("DELETE FROM units")
            with cur.copy("COPY units (rel, line, kind, heading, digest) FROM STDIN") as cp:
                for row in rows:
                    cp.write_row(row)
            cur.execute(SET_COMMIT_SQL, (commit,))

    def prune(self) -> int:
        with self._conn() as c:
            cur = c.execute(PRUNE_SQL)
            return cur.rowcount

    def indexed_commit(self) -> str | None:
        with self._conn() as c:
            row = c.execute(COMMIT_SQL).fetchone()
        return row[0] if row else None

    def knn(self, vec, n: int) -> list[tuple[str, int, str, float]]:
        lit = vec_literal(vec)
        with self._conn() as c:
            rows = c.execute(KNN_SQL, (lit, lit, n)).fetchall()
        return [(r[0], r[1], r[2], float(r[3])) for r in rows]


class MemoryStore:
    """PgStore's interface over dicts. Vectors are expected L2-normalised."""

    def __init__(self):
        self.vectors: dict[str, tuple[str, list[float]]] = {}
        self.units: list[tuple[str, int, str, str, str]] = []
        self.commit: str | None = None
        self.up = True
        self.embedded = 0
        self.schema_applied = 0

    def ensure_schema(self) -> None:
        if not self.up:
            raise ConnectionError("store down")
        self.schema_applied += 1

    def ping(self) -> bool:
        return self.up

    def known(self, digests):
        return {d for d in digests if d in self.vectors}

    def add_vectors(self, model, items):
        for d, v in items:
            self.vectors.setdefault(d, (model, list(v)))
            self.embedded += 1

    def replace_units(self, rows, commit):
        missing = [r for r in rows if r[4] not in self.vectors]
        if missing:  # the foreign key in sql/schema.sql
            raise ValueError("unit without a vector: %r" % (missing[0],))
        self.units = list(rows)
        self.commit = commit

    def prune(self):
        live = {r[4] for r in self.units}
        gone = [d for d in self.vectors if d not in live]
        for d in gone:
            del self.vectors[d]
        return len(gone)

    def indexed_commit(self):
        return self.commit

    def knn(self, vec, n):
        scored = []
        for rel, line, kind, _heading, digest in self.units:
            v = self.vectors[digest][1]
            scored.append((rel, line, kind, sum(a * b for a, b in zip(vec, v))))
        scored.sort(key=lambda r: -r[3])
        return scored[:n]


def normalise(vec) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]
