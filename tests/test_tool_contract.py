"""The real lexical tool, at the pinned commit, through the engine. Stdlib only.

Needs the tool file: ``python scripts/fetch_tool.py`` writes it to
``tool/vault-search`` (CI does this), or set ``VAULT_SEARCH_TOOL`` to a copy.
Skipped when neither is there. Checks that the file is the pinned one, that
it has the surface units.py needs, and that a whole sync and a hybrid search
run on it against a small vault.

Run: python scripts/fetch_tool.py && python -m unittest tests/test_tool_contract.py
"""

import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from test_service import Fixture

from vault_search import units
from vault_search.engine import Query

TOOL = os.environ.get("VAULT_SEARCH_TOOL") or os.path.join(ROOT, "tool", "vault-search")


@unittest.skipUnless(os.path.isfile(TOOL), "no lexical tool; run scripts/fetch_tool.py")
class RealTool(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        # The real tool, installed where the engine is told to look.
        shutil.copy(TOOL, os.path.join(self.fx.work, "bin", "vault-search"))
        self.fx.write("wiki/Bicycle.md", "---\ntype: concept\naliases: [Bike]\ntags: [domain/garage]\n---\n"
                      "# Bicycle\n\n## Chain\n\nOil the chain every month. See [[Car Maintenance]].\n")
        self.fx.commit("real tool")

    def tearDown(self):
        self.fx.cleanup()

    def test_it_is_the_pinned_file_with_the_surface(self):
        self.assertEqual(units.check_tool(TOOL, pinned=True), units.read_lock()["sha256"])

    def test_a_sync_and_every_mode_of_search(self):
        eng, emb = self.fx.engine()
        self.assertTrue(eng.sync_once())
        self.assertGreater(emb.passages_embedded, 0)
        out = eng.search(Query("oil chain"))
        self.assertEqual(out["vector"], "ok")
        self.assertEqual(out["results"][0]["path"], "wiki/Bicycle.md")
        self.assertIn("words", out["results"][0]["matched_by"])
        self.assertEqual(out["results"][0]["heading"], "Chain")
        lexical = eng.search(Query("bike", mode="lexical"))
        self.assertEqual(lexical["results"][0]["path"], "wiki/Bicycle.md")  # by alias
        meaning = eng.search(Query("automobile", mode="vector"))
        self.assertEqual(meaning["results"][0]["path"], "wiki/Car Maintenance.md")
        filtered = eng.search(Query("oil", type="project"))
        self.assertNotIn("wiki/Bicycle.md", [r["path"] for r in filtered["results"]])


if __name__ == "__main__":
    unittest.main()
