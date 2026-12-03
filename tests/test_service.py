"""vault-search: health body, fusion, units, and whole syncs against a real git origin.

Stdlib only, no network: the lexical tool is tests/fixtures/stub_vault_search.py
(installed into each test vault and loaded from there), the store is
MemoryStore, and the embedder is a bag-of-words fake with a small synonym
table, enough to make "meaning" findable without a model.
tests/test_tool_contract.py runs the real, pinned tool.

Run: python -m unittest discover -s tests
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from vault_search.checkout import Checkout, CheckoutError
from vault_search.engine import Engine, NotReady, Query
from vault_search.health import health_body
from vault_search.ranking import HUB_LINK_THRESHOLD, adaptive_alpha, fuse, lexical_confidence, vector_notes
from vault_search.store import MemoryStore
from vault_search.units import MAX_CHARS, Unit, all_units, load_tool

STUB = os.path.join(HERE, "fixtures", "stub_vault_search.py")
SYNONYMS = {"automobile": "car", "vehicle": "car", "lorry": "truck", "repayment": "mortgage"}


class FakeEmbedder:
    """Hashed bag of words, synonyms folded, L2-normalised. Counts what it embeds."""

    DIM = 64

    def __init__(self):
        self.passages_embedded = 0
        self.fail = False

    def _vec(self, text):
        v = [0.0] * self.DIM
        for word in text.lower().replace(">", " ").split():
            word = SYNONYMS.get(word.strip(".,?:"), word.strip(".,?:"))
            if len(word) < 3:
                continue
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def passages(self, texts):
        if self.fail:
            raise RuntimeError("embedder down")
        self.passages_embedded += len(texts)
        return [self._vec(t) for t in texts]

    def query(self, text):
        if self.fail:
            raise RuntimeError("embedder down")
        return self._vec(text)


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False,
                       env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e",
                                GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e"))
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    return r.stdout.strip()


NOTES = {
    "wiki/Car Maintenance.md": "---\ntype: concept\ntags: [domain/garage]\n---\n# Car Maintenance\n\n"
                               "Change the oil of the car every year.\n\n## Tyres\n\nWinter tyres from November.\n",
    "wiki/Mortgage.md": "---\ntype: project\ntags: [domain/finance/personal]\n---\n# Mortgage\n\n"
                        "Extra mortgage payments up to ten percent a year have no penalty.\n",
    "wiki/Garden.md": "---\ntype: concept\ntitle: Garden\ntags: [domain/home]\n---\n# Garden\n\n"
                      "Prune the apple tree in February.\n",
}


class Fixture:
    """A bare origin with the stub tool and NOTES, a working clone to commit from."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="vault-search-test-")
        self.origin = os.path.join(self.tmp, "origin.git")
        self.work = os.path.join(self.tmp, "work")
        git(self.tmp, "init", "--quiet", "--bare", "--initial-branch=main", self.origin)
        git(self.tmp, "clone", "--quiet", self.origin, self.work)
        git(self.work, "checkout", "--quiet", "-B", "main")
        os.makedirs(os.path.join(self.work, "bin"))
        shutil.copy(STUB, os.path.join(self.work, "bin", "vault-search"))
        for rel, text in NOTES.items():
            self.write(rel, text)
        self.commit("initial")

    def write(self, rel, text):
        path = os.path.join(self.work, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def commit(self, msg):
        git(self.work, "add", "-A")
        git(self.work, "commit", "--quiet", "-m", msg)
        git(self.work, "push", "--quiet", "origin", "main")
        return git(self.work, "rev-parse", "HEAD")

    def engine(self, store=None, embedder=None, **kw):
        checkout = Checkout(os.path.join(self.tmp, "checkout"), self.origin)
        emb = embedder or FakeEmbedder()
        eng = Engine(checkout, store or MemoryStore(), lambda: emb, "fake-model@1",
                     tool="bin/vault-search", **kw)
        return eng, emb

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# --------------------------------------------------------------------- health

class Health(unittest.TestCase):
    def test_every_state_is_small_enum_only_and_coded(self):
        for v in ("ok", "missing", "error"):
            for i in ("ok", "building", "error"):
                code, body = health_body(v, i)
                self.assertEqual(set(body), {"status", "vault", "index"})
                self.assertLess(len(json.dumps(body)), 1024)
                ok = v == "ok" and i != "error"
                self.assertEqual(code, 200 if ok else 503)
                self.assertEqual(body["status"], "ok" if ok else "error")

    def test_building_still_answers_200(self):
        # The first full embed can take an hour; searches answer by words
        # meanwhile, and a deploy waits for healthy.
        self.assertEqual(health_body("ok", "building")[0], 200)

    def test_unknown_state_is_refused_not_echoed(self):
        with self.assertRaises(ValueError):
            health_body("ok", "Traceback: secret")


# -------------------------------------------------------------------- ranking

class _N:
    def __init__(self, rel, links=0):
        self.rel = rel
        self.links = {f"l{i}" for i in range(links)}
        self.sections = [_S(1, ""), _S(5, "Body")]
        self.tags = []


class _S:
    def __init__(self, line, heading, synthetic=False):
        self.line, self.heading, self.synthetic = line, heading, synthetic


class _Ix:
    def __init__(self, notes):
        self.by_rel = {n.rel: n for n in notes}


def hit(rel, score, via=None):
    return {"note": _N(rel), "score": score, "section": _S(1, ""), "matched": 1, "via": via}


class Fusion(unittest.TestCase):
    def test_alpha_one_is_the_lexical_order(self):
        lex = [hit("a", 9), hit("b", 3)]
        vec = [hit("c", 0.9), hit("b", 0.8), hit("a", 0.1)]
        self.assertEqual([r["note"].rel for r in fuse(lex, vec, 1.0, 10)][:2], ["a", "b"])

    def test_alpha_zero_is_the_vector_order(self):
        lex = [hit("a", 9), hit("b", 3)]
        vec = [hit("c", 0.9), hit("b", 0.8), hit("a", 0.1)]
        self.assertEqual([r["note"].rel for r in fuse(lex, vec, 0.0, 10)][:2], ["c", "b"])

    def test_a_note_in_both_lists_beats_one_in_either(self):
        lex = [hit("a", 10), hit("both", 9)]
        vec = [hit("v", 0.9), hit("both", 0.89), hit("low", 0.1)]
        self.assertEqual(fuse(lex, vec, 0.5, 10)[0]["note"].rel, "both")

    def test_matching_on_its_own_clears_the_wikilink_marker(self):
        lex = [hit("a", 10), hit("n", 2, via="a")]
        vec = [hit("n", 0.9), hit("z", 0.1)]
        n = next(r for r in fuse(lex, vec, 0.5, 10) if r["note"].rel == "n")
        self.assertIsNone(n["via"])
        self.assertTrue(n["lexical"] and n["vector"])

    def test_empty_lists_and_limit(self):
        self.assertEqual(fuse([], [], 0.5, 5), [])
        self.assertEqual(len(fuse([hit(str(i), 10 - i) for i in range(9)], [], 0.5, 3)), 3)

    def test_vector_notes_one_entry_per_note_best_unit_wins(self):
        a = _N("a")
        hits = [("a", 5, "section", 0.9), ("a", 1, "identity", 0.8), ("b", 1, "identity", 0.7)]
        ix = _Ix([a, _N("b")])
        out = vector_notes(hits, ix, lambda n: True)
        self.assertEqual([r["note"].rel for r in out], ["a", "b"])
        self.assertEqual(out[0]["section"].line, 5)      # the section that matched
        self.assertEqual(out[1]["section"].line, 1)      # identity: the note's first section

    def test_vector_notes_applies_filters_and_skips_unknown_notes(self):
        ix = _Ix([_N("a"), _N("b")])
        hits = [("gone", 5, "section", 0.99), ("a", 5, "section", 0.9), ("b", 5, "section", 0.8)]
        out = vector_notes(hits, ix, lambda n: n.rel != "a")
        self.assertEqual([r["note"].rel for r in out], ["b"])

    def test_confidence_is_the_idf_share_the_top_own_match_holds(self):
        class Sec:
            def __init__(self, tokens):
                self.tokens = tokens

        class Ix:
            def idf(self, t):
                return {"rare": 4.0, "common": 1.0, "other": 3.0}.get(t, 0.0)

        note = _N("a")
        note.sections = [Sec(["rare", "common"])]
        linked = _N("b")
        linked.sections = [Sec(["rare", "common", "other"])]
        lex = [{"note": linked, "via": "x"}, {"note": note, "via": None}]
        # the via-link hit is skipped; "a" holds rare+common of rare+common+other
        self.assertAlmostEqual(lexical_confidence(Ix(), ["rare", "common", "other"], lex), 5.0 / 8.0)
        self.assertEqual(lexical_confidence(Ix(), [], lex), 0.0)
        self.assertEqual(lexical_confidence(Ix(), ["rare"], []), 0.0)

    def test_adaptive_alpha_runs_from_lo_to_hi(self):
        self.assertAlmostEqual(adaptive_alpha(0.0, 0.2, 0.8), 0.2)
        self.assertAlmostEqual(adaptive_alpha(1.0, 0.2, 0.8), 0.8)
        self.assertAlmostEqual(adaptive_alpha(0.5, 0.2, 0.8), 0.35)
        self.assertAlmostEqual(adaptive_alpha(7.0, 0.2, 0.8), 0.8)   # clamped

    def test_hubs_are_damped(self):
        hub = _N("log", links=HUB_LINK_THRESHOLD + 1)
        ix = _Ix([hub, _N("topic")])
        out = vector_notes([("log", 5, "section", 0.80), ("topic", 5, "section", 0.75)], ix, lambda n: True)
        self.assertEqual(out[0]["note"].rel, "topic")


# ------------------------------------------------------------- telemetry

class Telemetry(unittest.TestCase):
    """onnxruntime phones home unless ORT_DISABLE_TELEMETRY is set before it loads."""

    def read(self, *parts):
        with open(os.path.join(HERE, "..", *parts), encoding="utf-8") as fh:
            return fh.read()

    def test_switch_is_set_in_image_compose_and_before_every_import(self):
        self.assertIn("ORT_DISABLE_TELEMETRY=1", self.read("Dockerfile"))
        self.assertIn('ORT_DISABLE_TELEMETRY: "1"', self.read("docker-compose.yml"))
        src = self.read("vault_search", "embedder.py")
        self.assertEqual(src.count("import onnxruntime"), 1)
        self.assertLess(src.index('os.environ["ORT_DISABLE_TELEMETRY"] = "1"'), src.index("import onnxruntime"))
        for name in os.listdir(os.path.join(HERE, "..", "vault_search")):
            if name.endswith(".py") and name != "embedder.py":
                self.assertNotIn("import onnxruntime", self.read("vault_search", name), name)


class ReapsOrphans(unittest.TestCase):
    """Compose runs Docker's init as PID 1, so git's detached children are reaped.

    git 2.47 detaches its auto-maintenance after every fetch. The orphan goes
    to PID 1, and uvicorn as PID 1 never waits on it: one zombie per poll."""

    def test_compose_sets_init(self):
        with open(os.path.join(HERE, "..", "docker-compose.yml"), encoding="utf-8") as fh:
            compose = fh.read()
        self.assertRegex(compose, r"(?m)^    init: true\s*$")


class SessionMemory(unittest.TestCase):
    """The session runs without onnxruntime's CPU arena (embedder.py, docs/design.md "Memory").

    With it, one embed run could leave a ~480 MB arena region behind for good;
    the container sat near its memory limit. The real Embedder is
    built against stand-ins for onnxruntime, tokenizers and numpy, and the
    options it hands InferenceSession are read back."""

    def test_arena_and_memory_patterns_are_off(self):
        import types
        from unittest import mock

        seen = {}

        class Options:
            enable_cpu_mem_arena = True   # onnxruntime's defaults
            enable_mem_pattern = True
            intra_op_num_threads = 0

        class Session:
            def __init__(self, path, opts, providers):
                seen.update(path=path, opts=opts, providers=providers)

            def get_inputs(self):
                return [types.SimpleNamespace(name="input_ids"), types.SimpleNamespace(name="attention_mask")]

        class Tokenizer:
            @staticmethod
            def from_file(_path):
                return mock.Mock()

        fakes = {"onnxruntime": types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                                      disable_telemetry_events=lambda: None),
                 "tokenizers": types.SimpleNamespace(Tokenizer=Tokenizer),
                 "numpy": types.ModuleType("numpy")}
        from vault_search.embedder import Embedder, ModelSpec

        spec = ModelSpec(repo="r/m", revision="0", onnx_file="model.onnx", onnx_sha256="", tokenizer_sha256="")
        with mock.patch.dict(sys.modules, fakes):
            Embedder(spec, "/models/x", threads=4)
        opts = seen["opts"]
        self.assertFalse(opts.enable_cpu_mem_arena)
        self.assertFalse(opts.enable_mem_pattern)
        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(seen["providers"], ["CPUExecutionProvider"])


# ---------------------------------------------------------------------- units

class Units(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.tool = load_tool(self.fx.work, "stub_units")
        self.index = self.tool.Index(self.fx.work)

    def tearDown(self):
        self.fx.cleanup()

    def test_one_identity_unit_per_note_and_sections_carry_title_and_heading(self):
        units = all_units(self.index)
        self.assertEqual(sum(1 for u in units if u.kind == "identity"), len(NOTES))
        tyres = next(u for u in units if u.heading == "Tyres")
        self.assertTrue(tyres.text.startswith("Car Maintenance > Tyres\n"))
        self.assertIn("Winter tyres", tyres.text)
        self.assertNotIn("Change the oil", tyres.text)    # the section ends at the next heading

    def test_long_sections_are_cut(self):
        self.fx.write("wiki/Long.md", "# Long\n\n" + "word " * 5000)
        index = self.tool.Index(self.fx.work)
        long_unit = next(u for u in all_units(index) if u.rel == "wiki/Long.md" and u.kind == "section")
        self.assertEqual(len(long_unit.text), MAX_CHARS)

    def test_digest_depends_on_model_and_text_only(self):
        a = Unit("x.md", 3, "H", "section", "same text")
        b = Unit("moved/y.md", 9, "Other", "section", "same text")
        self.assertEqual(a.digest("m1"), b.digest("m1"))   # a move re-embeds nothing
        self.assertNotEqual(a.digest("m1"), a.digest("m2"))  # a model change re-embeds all


# ------------------------------------------------------------- whole syncs

class Syncs(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()

    def tearDown(self):
        self.fx.cleanup()

    def test_search_before_the_first_sync_is_not_ready(self):
        eng, _ = self.fx.engine()
        with self.assertRaises(NotReady):
            eng.search(Query("car"))
        self.assertEqual(eng.index_state(), "building")

    def test_first_sync_embeds_everything_then_nothing_until_a_change(self):
        eng, emb = self.fx.engine()
        self.assertTrue(eng.sync_once())
        first = emb.passages_embedded
        self.assertGreater(first, len(NOTES))
        self.assertFalse(eng.sync_once())
        self.assertEqual(emb.passages_embedded, first)
        self.assertEqual(eng.index_state(), "ok")
        self.assertEqual(eng.store.commit, git(self.fx.work, "rev-parse", "HEAD"))

    def test_an_edit_embeds_only_the_changed_section(self):
        eng, emb = self.fx.engine()
        eng.sync_once()
        before = emb.passages_embedded
        self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"].replace("February", "March"))
        head = self.fx.commit("edit")
        self.assertTrue(eng.sync_once())
        self.assertEqual(emb.passages_embedded - before, 1)
        self.assertEqual(eng.snapshot.commit, head)

    def test_the_freed_heap_goes_back_after_each_new_commit_and_not_on_a_quiet_poll(self):
        from unittest import mock

        from vault_search import engine as engine_mod

        eng, _ = self.fx.engine()
        with mock.patch.object(engine_mod, "release_free_heap") as release:
            eng.sync_once()
            self.assertEqual(release.call_count, 1)
            eng.sync_once()  # nothing changed: no snapshot was built or dropped
            self.assertEqual(release.call_count, 1)
            self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"].replace("February", "March"))
            self.fx.commit("edit")
            eng.sync_once()
            self.assertEqual(release.call_count, 2)
        # Off glibc (this test on macOS) it is a no-op, not an error.
        self.assertIn(engine_mod.release_free_heap(), (True, False))

    def idle_engine(self, idle):
        """An engine on a hand-wound clock whose factory counts the model loads."""
        now, loads = [1000.0], []

        def factory():
            loads.append(1)
            return FakeEmbedder()

        checkout = Checkout(os.path.join(self.fx.tmp, "checkout"), self.fx.origin)
        eng = Engine(checkout, MemoryStore(), factory, "fake-model@1", embedder_idle_seconds=idle,
                     tool="bin/vault-search", clock=lambda: now[0])
        return eng, now, loads

    def test_the_model_is_dropped_only_after_it_went_unused_and_comes_back_on_the_next_search(self):
        eng, now, loads = self.idle_engine(900)
        eng.sync_once()  # its load is dropped when it ends (no search used it)
        eng.search(Query("car"))
        self.assertEqual(len(loads), 2)
        now[0] += 899
        self.assertFalse(eng.release_idle_embedder())
        eng.search(Query("car"))  # a use restarts the wait
        now[0] += 899
        self.assertFalse(eng.release_idle_embedder())
        now[0] += 1
        self.assertTrue(eng.release_idle_embedder())
        self.assertFalse(eng.release_idle_embedder())  # nothing left to drop
        out = eng.search(Query("automobile"))
        self.assertEqual(out["vector"], "ok")
        self.assertEqual(len(loads), 3)
        self.assertEqual(out["results"][0]["path"], "wiki/Car Maintenance.md")  # found by meaning alone
        self.assertEqual(out["results"][0]["matched_by"], ["meaning"])

    def test_a_load_only_a_sync_used_is_dropped_when_the_sync_ends(self):
        """A load only a sync used used to be held for the whole grace after a sync
        that took seconds. A sync's own load now goes with it."""
        eng, now, loads = self.idle_engine(900)
        with self.assertLogs("vault-search", "INFO") as logs:
            self.assertTrue(eng.sync_once())
        self.assertEqual(len(loads), 1)
        self.assertIsNone(eng._embedder)
        self.assertIn("model unloaded after a sync no search used", "\n".join(logs.output))
        self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"].replace("February", "March"))
        self.fx.commit("edit")
        now[0] += 60
        self.assertTrue(eng.sync_once())
        self.assertEqual(len(loads), 2)
        self.assertIsNone(eng._embedder)
        self.assertFalse(eng.sync_once())  # a quiet poll loads nothing and drops nothing
        self.assertEqual(len(loads), 2)

    def test_a_search_within_the_grace_keeps_the_model_through_a_sync(self):
        eng, now, loads = self.idle_engine(900)
        eng.sync_once()
        eng.search(Query("car"))  # loads it
        self.assertEqual(len(loads), 2)
        now[0] += 600
        self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"].replace("February", "March"))
        self.fx.commit("edit")
        self.assertTrue(eng.sync_once())
        self.assertIsNotNone(eng._embedder)  # the search was 600 s ago: still its grace
        self.assertEqual(len(loads), 2)
        now[0] += 400  # 1,000 s after the search, 400 after the sync's last run
        self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"].replace("February", "April"))
        self.fx.commit("edit again")
        self.assertTrue(eng.sync_once())
        self.assertIsNone(eng._embedder)  # no search within the grace: the sync's use does not extend it
        self.assertEqual(len(loads), 2)

    def test_a_search_during_the_sync_keeps_the_model_after_it(self):
        import threading

        eng, emb = self.blocking_engine()
        eng.sync_once()
        self.assertIsNone(eng._embedder)
        self.edit_three_notes()
        emb.block = True
        sync = threading.Thread(target=eng.sync_once)
        sync.start()
        self.assertTrue(emb.in_run.wait(5))
        search = threading.Thread(target=eng.search, args=(Query("car"),))
        search.start()  # queued for the model behind the sync's run
        search.join(0.3)
        emb.release.set()
        search.join(5)
        sync.join(5)
        self.assertIn("query", [k for k, _ in emb.runs])
        self.assertIsNotNone(eng._embedder)  # kept for the search's grace, not dropped at the sync's end

    def test_zero_keeps_the_model_loaded(self):
        eng, now, loads = self.idle_engine(0)
        eng.sync_once()
        now[0] += 10 ** 9
        self.assertFalse(eng.release_idle_embedder())
        eng.search(Query("car"))
        self.assertEqual(len(loads), 1)

    def test_a_search_and_a_sync_starting_together_load_the_model_once(self):
        import threading

        gate, loads = threading.Event(), []

        def slow_factory():
            loads.append(1)
            gate.wait(2)  # the other thread is queued for the model by now
            return FakeEmbedder()

        checkout = Checkout(os.path.join(self.fx.tmp, "checkout"), self.fx.origin)
        eng = Engine(checkout, MemoryStore(), slow_factory, "fake-model@1", tool="bin/vault-search")
        got = []

        def use():
            with eng.model() as m:
                got.append(m)

        threads = [threading.Thread(target=use) for _ in range(2)]
        for t in threads:
            t.start()
        gate.set()
        for t in threads:
            t.join(5)
        self.assertEqual(len(loads), 1)
        self.assertIs(got[0], got[1])

    # The overlap that took the original deployment past its memory limit
    # (docs/design.md, "Memory"): a search's model run on top of a sync's.

    def blocking_engine(self):
        """An engine whose model blocks inside passages() until released, and logs every run."""
        import threading

        class Blocking(FakeEmbedder):
            def __init__(self):
                super().__init__()
                self.runs, self.active, self.most = [], 0, 0
                self.in_run, self.release = threading.Event(), threading.Event()
                self.block = False
                self._count = threading.Lock()

            def _run(self, kind, n, fn):
                with self._count:
                    self.active += 1
                    self.most = max(self.most, self.active)
                    self.runs.append((kind, n))
                try:
                    if self.block and kind == "passages":
                        self.in_run.set()
                        self.release.wait(5)
                    return fn()
                finally:
                    with self._count:
                        self.active -= 1

            def passages(self, texts):
                return self._run("passages", len(texts), lambda: FakeEmbedder.passages(self, texts))

            def query(self, text):
                return self._run("query", 1, lambda: FakeEmbedder.query(self, text))

        return self.fx.engine(embedder=Blocking())

    def edit_three_notes(self):
        for rel, text in NOTES.items():
            self.fx.write(rel, text.replace("\n\n", "\n\nEdited.\n\n", 1))
        self.fx.commit("edit three")

    def test_a_search_during_a_sync_waits_for_the_run_in_progress(self):
        import threading

        eng, emb = self.blocking_engine()
        eng.sync_once()
        self.edit_three_notes()
        emb.block = True
        sync = threading.Thread(target=eng.sync_once)
        sync.start()
        self.assertTrue(emb.in_run.wait(5))  # the sync is inside a model run
        out = []
        search = threading.Thread(target=lambda: out.append(eng.search(Query("automobile"))))
        search.start()
        search.join(0.3)
        self.assertTrue(search.is_alive(), "the search ran its model beside the sync's")
        self.assertNotIn("query", [k for k, _ in emb.runs])
        emb.release.set()
        search.join(5)
        sync.join(5)
        self.assertEqual(emb.most, 1)  # never two runs at once
        self.assertEqual(out[0]["vector"], "ok")
        self.assertEqual(out[0]["results"][0]["path"], "wiki/Car Maintenance.md")

    def test_a_waiting_search_goes_before_the_syncs_next_run(self):
        import threading
        from unittest import mock

        from vault_search import engine as engine_mod

        eng, emb = self.blocking_engine()
        eng.sync_once()
        self.edit_three_notes()
        emb.block = True
        with mock.patch.object(engine_mod, "EMBED_RUN", 1):
            sync = threading.Thread(target=eng.sync_once)
            sync.start()
            self.assertTrue(emb.in_run.wait(5))
            emb.runs.clear()  # from here: the run in progress, then the queue
            search = threading.Thread(target=eng.search, args=(Query("car"),))
            search.start()
            search.join(0.3)
            emb.block = False
            emb.release.set()
            search.join(5)
            sync.join(5)
        kinds = [k for k, _ in emb.runs]
        self.assertEqual(kinds[0], "query", kinds)  # not after the rest of the sync
        self.assertGreaterEqual(kinds.count("passages"), 2)
        self.assertEqual({n for k, n in emb.runs if k == "passages"}, {1})  # EMBED_RUN per run
        self.assertEqual(emb.most, 1)

    def test_the_model_lock_goes_in_arrival_order(self):
        """The sync thread lets go between runs and takes the lock again at once.
        threading.Lock lets it win that race, so a search could wait out a
        whole embed; FifoLock hands the lock to whoever came first."""
        import threading

        from vault_search.engine import FifoLock

        for _ in range(20):
            lock, order = FifoLock(), []

            def waiter(lock=lock, order=order):
                with lock:
                    order.append("search")

            lock.__enter__()
            t = threading.Thread(target=waiter)
            t.start()
            t.join(0.02)  # queued behind the holder
            lock.__exit__(None, None, None)
            with lock:  # the holder again, straight away
                order.append("sync")
            t.join(5)
            self.assertEqual(order, ["search", "sync"])

    def test_the_sync_embeds_in_runs_of_embed_run_shortest_first(self):
        from vault_search import engine as engine_mod

        eng, emb = self.blocking_engine()
        eng.sync_once()
        sizes = [n for k, n in emb.runs if k == "passages"]
        self.assertTrue(sizes and max(sizes) <= engine_mod.EMBED_RUN, sizes)
        self.assertEqual(sum(sizes), emb.passages_embedded)

    def test_the_model_is_not_dropped_during_a_run_and_the_wait_counts_from_its_end(self):
        import threading

        now = [1000.0]
        eng, emb = self.blocking_engine()
        eng._clock = lambda: now[0]
        eng.sync_once()
        self.edit_three_notes()
        emb.block = True
        sync = threading.Thread(target=eng.sync_once)
        sync.start()
        self.assertTrue(emb.in_run.wait(5))
        now[0] += 10_000  # a run far longer than the idle time
        dropped = []
        check = threading.Thread(target=lambda: dropped.append(eng.release_idle_embedder()))
        check.start()
        check.join(0.3)
        self.assertTrue(check.is_alive())  # it waits for the run, it does not drop the model under it
        emb.release.set()
        check.join(5)
        sync.join(5)
        self.assertEqual(dropped, [False])
        self.assertIsNone(eng._embedder)  # dropped by the sync's own end, after its run, not under it

    def test_the_model_runs_beside_one_snapshot_and_a_commit_is_built_again_only_to_embed(self):
        """Two snapshots (~200 MB each) under the model's load and runs were most
        of a sync's peak. While a later commit embeds, only the serving one is alive."""
        import gc
        import weakref
        from unittest import mock

        from vault_search import engine as engine_mod

        live, built = [], []  # weak references: a dataclass is not hashable

        class Counted(engine_mod.Snapshot):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                live.append(weakref.ref(self))
                built.append(self.commit)

        alive_in_runs = []

        class Watching(FakeEmbedder):
            def passages(self, texts):
                gc.collect()
                alive_in_runs.append(sum(r() is not None for r in live))
                return super().passages(texts)

        eng, _ = self.fx.engine(embedder=Watching())
        with mock.patch.object(engine_mod, "Snapshot", Counted):
            eng.sync_once()  # first start: the one snapshot serves at once
            self.assertEqual(alive_in_runs and max(alive_in_runs), 1)
            self.assertEqual(len(built), 1)
            first = eng.snapshot

            self.edit_three_notes()
            alive_in_runs.clear()
            self.assertTrue(eng.sync_once())
            self.assertEqual(max(alive_in_runs), 1, "the new snapshot was alive beside the serving one")
            self.assertEqual(len(built), 3)  # built, dropped for the embed, built for the swap
            self.assertIsNot(eng.snapshot, first)
            self.assertEqual(eng.snapshot.commit, git(self.fx.work, "rev-parse", "HEAD"))

            self.fx.write("notes.txt", "not a note")  # a new commit, nothing new to embed
            head = self.fx.commit("no note changed")
            self.assertTrue(eng.sync_once())
            self.assertEqual(len(built), 4)  # no model, so no reason to build it twice
        self.assertEqual(eng.snapshot.commit, head)
        self.assertEqual(eng.search(Query("apple tree"))["results"][0]["path"], "wiki/Garden.md")

    def test_a_search_hands_its_runs_freed_pages_back(self):
        from unittest import mock

        from vault_search import engine as engine_mod

        eng, _ = self.fx.engine()
        eng.sync_once()
        with mock.patch.object(engine_mod, "trim_heap") as trim, \
                mock.patch.object(engine_mod.gc, "collect") as collect:
            eng.search(Query("automobile"))
            self.assertEqual(trim.call_count, 1)
            eng.search(Query("car oil", mode="lexical"))  # no model run, nothing to hand back
            self.assertEqual(trim.call_count, 1)
            collect.assert_not_called()  # a full gc per search is not worth its time
        self.assertIn(engine_mod.trim_heap(), (True, False))  # off glibc a no-op

    def test_a_rename_embeds_nothing_new_and_a_delete_prunes(self):
        store = MemoryStore()
        eng, emb = self.fx.engine(store=store)
        eng.sync_once()
        before, vectors = emb.passages_embedded, len(store.vectors)
        git(self.fx.work, "mv", "wiki/Garden.md", "wiki/Tuin.md")
        self.fx.commit("rename")
        eng.sync_once()
        # The title is in the frontmatter, so no unit's text changed: the
        # moved note's vectors are reused as they are.
        self.assertEqual(emb.passages_embedded, before)
        self.assertTrue(any(r[0] == "wiki/Tuin.md" for r in store.units))
        os.remove(os.path.join(self.fx.work, "wiki/Tuin.md"))
        self.fx.commit("delete")
        eng.sync_once()
        self.assertFalse(any(r[0] == "wiki/Tuin.md" for r in store.units))
        self.assertLess(len(store.vectors), vectors)
        live = {r[4] for r in store.units}
        self.assertEqual(set(store.vectors), live)

    def test_meaning_finds_a_note_sharing_no_word_with_the_question(self):
        eng, _ = self.fx.engine()
        eng.sync_once()
        lexical = eng.search(Query("automobile", mode="lexical"))
        self.assertEqual(lexical["count"], 0)
        out = eng.search(Query("automobile"))
        self.assertEqual(out["results"][0]["path"], "wiki/Car Maintenance.md")
        self.assertEqual(out["results"][0]["matched_by"], ["meaning"])
        self.assertEqual(out["vector"], "ok")

    def test_answer_has_the_cli_json_shape(self):
        eng, _ = self.fx.engine()
        eng.sync_once()
        out = eng.search(Query("mortgage penalty"))
        for key in ("engine", "commit", "model", "count", "results", "unknown_terms", "expanded_with"):
            self.assertIn(key, out)
        top = out["results"][0]
        for key in ("rank", "title", "path", "line", "score", "type", "tags", "heading", "snippet",
                    "via_link_from", "matched_by"):
            self.assertIn(key, top)
        self.assertEqual(top["path"], "wiki/Mortgage.md")
        self.assertEqual(top["matched_by"], ["words", "meaning"])

    def test_excluded_tags_leave_both_lists(self):
        eng, _ = self.fx.engine()
        eng.sync_once()
        out = eng.search(Query("mortgage repayment", exclude_tag_prefixes=["domain/finance"]))
        self.assertNotIn("wiki/Mortgage.md", [r["path"] for r in out["results"]])

    def test_filters_apply_to_the_vector_side(self):
        eng, _ = self.fx.engine()
        eng.sync_once()
        out = eng.search(Query("automobile", type="project"))
        self.assertNotIn("wiki/Car Maintenance.md", [r["path"] for r in out["results"]])

    def test_a_failing_embedder_at_query_time_degrades_to_words(self):
        eng, emb = self.fx.engine()
        eng.sync_once()
        emb.fail = True
        out = eng.search(Query("car oil"))
        self.assertEqual(out["vector"], "unavailable")
        self.assertEqual(out["results"][0]["path"], "wiki/Car Maintenance.md")
        self.assertEqual(out["results"][0]["matched_by"], ["words"])

    def test_a_failed_index_run_keeps_serving_the_previous_commit(self):
        eng, emb = self.fx.engine()
        eng.sync_once()
        old = eng.snapshot.commit
        self.fx.write("wiki/New.md", "# New\n\nA brand new lorry note.\n")
        self.fx.commit("new")
        emb.fail = True
        with self.assertRaises(RuntimeError):
            eng.sync_once()
        self.assertEqual(eng.snapshot.commit, old)
        self.assertEqual(eng.store.commit, old)
        self.assertEqual(eng.index_state(), "error")
        emb.fail = False
        eng.sync_once()
        self.assertNotEqual(eng.snapshot.commit, old)
        self.assertEqual(eng.index_state(), "ok")

    def test_store_down_is_an_error_state(self):
        store = MemoryStore()
        eng, _ = self.fx.engine(store=store)
        eng.sync_once()
        store.up = False
        self.assertEqual(eng.index_state(), "error")

    def test_a_restart_serves_words_at_once_and_reuses_stored_vectors(self):
        store = MemoryStore()
        eng, emb = self.fx.engine(store=store)
        eng.sync_once()
        eng2, emb2 = self.fx.engine(store=store)
        eng2.sync_once()
        self.assertEqual(emb2.passages_embedded, 0)
        self.assertEqual(eng2.search(Query("automobile"))["results"][0]["path"], "wiki/Car Maintenance.md")

    def test_checkout_failure_reports_error(self):
        eng, _ = self.fx.engine()
        eng.checkout.remote = os.path.join(self.fx.tmp, "nope.git")
        with self.assertRaises(CheckoutError):
            eng.sync_once()
        self.assertEqual(eng.checkout.state(), "missing")
        eng.checkout.remote = self.fx.origin
        eng.sync_once()
        shutil.rmtree(self.fx.origin)
        with self.assertRaises(CheckoutError):
            eng.sync_once()
        self.assertEqual(eng.checkout.state(), "error")

    def test_the_checkout_is_reset_to_origin(self):
        eng, _ = self.fx.engine()
        eng.sync_once()
        stray = os.path.join(eng.checkout.path, "wiki", "Stray.md")
        with open(stray, "w") as fh:
            fh.write("# Stray\n\nnot on main\n")
        self.fx.write("wiki/Garden.md", NOTES["wiki/Garden.md"] + "\nMore.\n")
        self.fx.commit("move main")
        eng.sync_once()
        self.assertFalse(os.path.exists(stray))


if __name__ == "__main__":
    unittest.main()
