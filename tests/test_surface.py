"""vault-search: what a caller and an operator see. Stdlib only, no network.

The /healthz body pinned (size, keys, headers), the token check, the
server-side exclusions, the lexical tool pin, and the configuration surface
(every setting documented in .env.example). app.py needs FastAPI to import, so
its routes are checked by reading the source, as in test_service.py.

Run: python -m unittest discover -s tests
"""

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from test_service import Fixture

from vault_search import units
from vault_search.auth import MIN_LENGTH, configured_digest, token_ok
from vault_search.engine import Query
from vault_search.health import HEADERS, INDEX_STATES, KEYS, VAULT_STATES, health_body
from vault_search.store import MemoryStore

STUB = os.path.join(HERE, "fixtures", "stub_vault_search.py")


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


class HealthPinned(unittest.TestCase):
    """Monitors call /healthz all day: it stays tiny, enum-only and uncached."""

    def test_size_and_key_set(self):
        for v in VAULT_STATES:
            for i in INDEX_STATES:
                code, body = health_body(v, i)
                raw = json.dumps(body, separators=(",", ":")).encode()
                self.assertLessEqual(len(raw), 64, raw)
                self.assertEqual(tuple(body), KEYS)
                self.assertTrue(all(isinstance(x, str) and re.fullmatch(r"[a-z]+", x) for x in body.values()))
                self.assertEqual(body["status"] == "ok", code == 200)
                self.assertIn(code, (200, 503))

    def test_the_largest_body_is_55_bytes(self):
        code, body = health_body("missing", "building")
        self.assertEqual(code, 503)
        self.assertEqual(len(json.dumps(body, separators=(",", ":"))), 55)
        self.assertEqual(json.dumps(health_body("ok", "ok")[1], separators=(",", ":")),
                         '{"status":"ok","vault":"ok","index":"ok"}')

    def test_headers_say_json_and_no_store(self):
        self.assertEqual(HEADERS, {"Content-Type": "application/json", "Cache-Control": "no-store"})
        src = read("vault_search", "app.py")
        route = src[src.index('@app.get("/healthz")'):src.index("class SearchIn")]
        self.assertIn("headers=HEALTH_HEADERS", route)
        self.assertNotIn("_verify", route)  # a monitor holds no token


class Token(unittest.TestCase):
    T = "a" * 40

    def test_the_token_opens_and_nothing_else_does(self):
        self.assertTrue(token_ok(self.T, self.T))
        for bad in (None, "", self.T[:-1], self.T + "a", "Bearer " + self.T, self.T + "\n" + self.T, 7):
            self.assertFalse(token_ok(bad, self.T), repr(bad))

    def test_a_hashed_configuration_opens_with_the_plain_token(self):
        hashed = "sha256:" + hashlib.sha256(self.T.encode()).hexdigest()
        self.assertTrue(token_ok(self.T, hashed))
        self.assertFalse(token_ok(hashed, hashed))

    def test_a_short_or_missing_configuration_opens_nothing(self):
        short = "s" * (MIN_LENGTH - 1)
        self.assertIsNone(configured_digest(short))
        self.assertFalse(token_ok(short, short))
        self.assertFalse(token_ok("", ""))
        self.assertFalse(token_ok(None, None))

    def test_search_and_reindex_need_the_token(self):
        src = read("vault_search", "app.py")
        self.assertRegex(src, r'@app.post\("/search", dependencies=\[Depends\(_verify\)\]\)')
        self.assertRegex(src, r'@app.post\("/reindex", dependencies=\[Depends\(_verify\)\]')


class Exclusions(unittest.TestCase):
    """EXCLUDE_TAG_PREFIXES and EXCLUDE_PATH_PREFIXES hold whatever a request asks."""

    def setUp(self):
        self.fx = Fixture()
        self.fx.write("Private/Diary.md", "---\ntags: [journal]\n---\n# Diary\n\nThe car broke down again.\n")
        self.fx.write("wiki/Links.md", "# Links\n\nOnly a link: [[Mortgage]] and the word pointer.\n")
        self.fx.commit("private notes")

    def tearDown(self):
        self.fx.cleanup()

    def test_excluded_notes_are_never_embedded_nor_returned(self):
        store = MemoryStore()
        eng, _ = self.fx.engine(store=store, exclude_tag_prefixes=["domain/finance"],
                                exclude_path_prefixes=["private/"])
        eng.sync_once()
        rels = {r[0] for r in store.units}
        self.assertNotIn("wiki/Mortgage.md", rels)
        self.assertNotIn("Private/Diary.md", rels)  # prefixes match case-insensitively
        for mode in ("hybrid", "lexical", "vector"):
            for q in ("mortgage repayment", "car broke down", "diary"):
                paths = [r["path"] for r in eng.search(Query(q, mode=mode))["results"]]
                self.assertNotIn("wiki/Mortgage.md", paths, (mode, q))
                self.assertNotIn("Private/Diary.md", paths, (mode, q))

    def test_a_request_adds_exclusions_and_cannot_remove_the_servers(self):
        eng, _ = self.fx.engine(exclude_tag_prefixes=["domain/finance"])
        eng.sync_once()
        out = eng.search(Query("garden apple tree", exclude_tag_prefixes=["domain/home"]))
        self.assertNotIn("wiki/Garden.md", [r["path"] for r in out["results"]])
        out = eng.search(Query("mortgage", exclude_tag_prefixes=[]))
        self.assertNotIn("wiki/Mortgage.md", [r["path"] for r in out["results"]])

    def test_a_hit_found_through_an_excluded_note_is_dropped(self):
        eng, _ = self.fx.engine(exclude_tag_prefixes=["domain/finance"])
        eng.sync_once()
        seed = eng.snapshot.index.by_rel["wiki/Mortgage.md"]
        hit = {"note": eng.snapshot.index.by_rel["wiki/Garden.md"], "via": seed.title}
        tool = eng.snapshot.tool
        original = tool.search
        tool.search = lambda index, query, args, diagnostics=None: ([dict(hit, score=1.0, matched=0,
                                                                         section=hit["note"].sections[0])],
                                                                    ["apple"])
        try:
            paths = [r["path"] for r in eng.search(Query("apple", mode="lexical"))["results"]]
        finally:
            tool.search = original
        self.assertEqual(paths, [])


class ToolPin(unittest.TestCase):
    """The lexical half is the plugin's bin/vault-search at one pinned commit."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vault-search-tool-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_lock_names_a_full_commit_and_hash(self):
        lock = units.read_lock()
        self.assertEqual(lock["repository"], "twannooitmeer/claude-obsidian")
        self.assertRegex(lock["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(lock["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(lock["path"], "bin/vault-search")

    def test_a_tool_that_is_not_the_pinned_one_is_refused(self):
        path = os.path.join(self.tmp, "vault-search")
        shutil.copy(STUB, path)
        with self.assertRaisesRegex(units.ToolError, "not the pinned"):
            units.check_tool(path, pinned=True)
        self.assertEqual(units.check_tool(path, pinned=False), units.sha256_file(path))

    def test_a_tool_without_the_surface_is_refused(self):
        path = os.path.join(self.tmp, "vault-search")
        with open(path, "w") as fh:
            fh.write("def search(*a):\n    pass\n")
        with self.assertRaisesRegex(units.ToolError, "lacks"):
            units.check_tool(path, pinned=False)
        with self.assertRaisesRegex(units.ToolError, "not found"):
            units.check_tool(os.path.join(self.tmp, "nope"), pinned=False)

    def test_relative_paths_are_inside_the_vault(self):
        self.assertEqual(units.resolve_tool("bin/vault-search", "/srv/vault"), "/srv/vault/bin/vault-search")
        self.assertEqual(units.resolve_tool("", "/srv/vault"), units.DEFAULT_TOOL)
        self.assertEqual(units.resolve_tool("/opt/t", "/srv/vault"), "/opt/t")

    def test_a_tool_that_fails_the_check_makes_the_index_an_error(self):
        fx = Fixture()
        try:
            eng, _ = fx.engine()
            eng.tool = os.path.join(self.tmp, "missing")
            with self.assertRaises(units.ToolError):
                eng.sync_once()
            self.assertEqual(eng.index_state(), "error")
        finally:
            fx.cleanup()

    def test_the_image_fetches_the_pinned_tool(self):
        docker = read("Dockerfile")
        self.assertIn("scripts/fetch_tool.py /app/tool/vault-search", docker)
        self.assertEqual(units.DEFAULT_TOOL, "/app/tool/vault-search")
        self.assertIn('"sha256"', read("scripts", "fetch_tool.py"))


class Configuration(unittest.TestCase):
    def test_every_setting_is_documented_in_env_example(self):
        src = read("vault_search", "config.py")
        fields = re.findall(r"(?m)^    ([a-z_]+): ", src)
        self.assertIn("search_token", fields)
        example = read(".env.example")
        for name in fields:
            self.assertRegex(example, r"(?m)^#? ?%s=" % name.upper(), name)

    def test_the_example_holds_no_secret(self):
        for line in read(".env.example").splitlines():
            if re.match(r"^(SEARCH_TOKEN|POSTGRES_PASSWORD)=", line):
                self.assertTrue(line.endswith("="), line)

    def test_the_schema_is_applied_before_the_first_sync(self):
        fx = Fixture()
        try:
            store = MemoryStore()
            eng, _ = fx.engine(store=store)
            eng.sync_once()
            eng.sync_once()
            self.assertEqual(store.schema_applied, 1)
        finally:
            fx.cleanup()


if __name__ == "__main__":
    unittest.main()
