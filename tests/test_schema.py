"""sql/schema.sql and PgStore against a real Postgres with pgvector.

Needs ``TEST_DATABASE_URL`` (a throwaway database whose user may create the
extension, for example the pgvector/pgvector:pg18 image) and psycopg
installed. Skipped otherwise. CI runs it against a service container. It
drops and recreates the service's tables.

Run: TEST_DATABASE_URL=postgresql://... uv run python -m unittest tests/test_schema.py
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from vault_search.store import PgStore, normalise

DSN = os.environ.get("TEST_DATABASE_URL", "")
try:
    import psycopg
except ImportError:
    psycopg = None


def digest(n):
    return "%064x" % n


@unittest.skipUnless(DSN and psycopg, "set TEST_DATABASE_URL and install psycopg")
class Schema(unittest.TestCase):
    def setUp(self):
        with psycopg.connect(DSN) as c:
            c.execute("DROP TABLE IF EXISTS units, vectors, state")
        self.store = PgStore(DSN)
        self.store.ensure_schema()

    def test_schema_is_idempotent(self):
        self.store.ensure_schema()
        self.assertTrue(self.store.ping())

    def test_add_known_replace_knn_prune(self):
        a, b, c = normalise([1, 0, 0]), normalise([0.9, 0.1, 0]), normalise([0, 0, 1])
        self.store.add_vectors("m", [(digest(1), a), (digest(2), b), (digest(3), c)])
        self.store.add_vectors("m", [(digest(1), a)])  # idempotent
        self.assertEqual(self.store.known([digest(1), digest(9)]), {digest(1)})
        self.store.replace_units([("x.md", 1, "identity", "", digest(1)),
                                  ("x.md", 3, "section", "H", digest(2))], "c1")
        self.assertEqual(self.store.indexed_commit(), "c1")
        hits = self.store.knn(a, 5)
        self.assertEqual([(h[0], h[1], h[2]) for h in hits], [("x.md", 1, "identity"), ("x.md", 3, "section")])
        self.assertAlmostEqual(hits[0][3], 1.0, places=4)
        self.assertEqual(self.store.prune(), 1)  # digest 3: no unit points at it
        self.assertEqual(self.store.known([digest(3)]), set())

    def test_a_unit_needs_its_vector_and_the_commit_upserts(self):
        with self.assertRaises(Exception):
            self.store.replace_units([("x.md", 1, "section", "", digest(7))], "c1")
        self.assertIsNone(self.store.indexed_commit())  # the transaction rolled back
        self.store.add_vectors("m", [(digest(1), normalise([1, 1]))])
        self.store.replace_units([("x.md", 1, "section", "", digest(1))], "c1")
        self.store.replace_units([("y.md", 1, "section", "", digest(1))], "c2")
        self.assertEqual(self.store.indexed_commit(), "c2")
        self.assertEqual([h[0] for h in self.store.knn(normalise([1, 1]), 5)], ["y.md"])

    def test_a_new_model_with_another_dimension_needs_no_migration(self):
        self.store.add_vectors("m1", [(digest(1), normalise([1, 0]))])
        self.store.add_vectors("m2", [(digest(2), normalise([1, 0, 0, 0]))])
        self.assertEqual(self.store.known([digest(1), digest(2)]), {digest(1), digest(2)})


if __name__ == "__main__":
    unittest.main()
