"""The index and the search over it. Stdlib only; the embedder and store are handed in.

One sync: bring the checkout to origin/<branch>, load the lexical tool
(``bin/vault-search``), cut the vault into units, embed the units whose
digest the store has not seen (on an ordinary commit a handful of sections),
replace the unit table in one transaction, prune orphan vectors. Searches
keep using the previous snapshot (lexical index and commit) until the new one
is complete, so an answer never mixes two commits' notes.

A search is the tool's own lexical ranking (identical to what
``bin/vault-search`` prints locally) fused with nearest neighbours by meaning.
If the embedder or the database fails mid-request, the answer degrades to the
lexical list and says so (``"vector": "unavailable"``) rather than failing.

Memory is the constraint that shaped most of this file (docs/design.md,
"Memory"): the model is loaded only while it is used, one model run at a time
in arrival order, small runs, one snapshot alive while a sync embeds, and
freed heap handed back to the kernel after a new commit and after a search.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from .ranking import adaptive_alpha, fuse, lexical_confidence, vector_notes
from .units import DEFAULT_TOOL, all_texts, all_units, check_tool, load_tool, resolve_tool

log = logging.getLogger("vault-search")

DEPTH = 50          # candidates taken from each list before fusion
KNN_UNITS = 400     # nearest units fetched; several can belong to one note
EMBED_BATCH = 64    # vectors written per batch, so a crash mid-build resumes
# Sections per model run. A run's activations grow with its size at the same
# time per section (about 170 MB at 4 x 512 tokens, 340 MB at 8, measured in
# the original deployment). One run holds the model at a time
# (Engine.model), so this is also the most a search waits behind a sync.
EMBED_RUN = 4
PROGRESS_EVERY = 512  # a log line per this many sections embedded (a full embed can take an hour)
# The model is most of what the process holds while it is loaded, and loading
# it takes a couple of seconds, so it is dropped after this long unused.
# 0: keep it loaded. A load only a sync used is dropped as soon as that sync
# ends; this grace is for searches, which tend to come in a row.
EMBEDDER_IDLE_SECONDS = 900


class NotReady(Exception):
    pass


def trim_heap() -> bool:
    """glibc's ``malloc_trim(0)``: free pages back to the kernel, every arena. False where there is no glibc."""
    try:
        trim = ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return False
    trim(0)
    return True


def release_free_heap() -> bool:
    """Hand the heap the previous snapshot freed back to the kernel. False where there is no glibc.

    Each new commit builds a whole snapshot (lexical index, every note's text)
    while the old one still serves, then drops the old one. glibc keeps what
    that frees and only trims the top of its heap, so without this the
    process creeps up a little with every commit."""
    gc.collect()  # a snapshot is a reference cycle (its module's functions and globals)
    return trim_heap()


@dataclass
class Snapshot:
    tool: object
    index: object
    commit: str
    texts: dict = field(default_factory=dict)       # rel -> the note's text at this commit


@dataclass
class Query:
    query: str
    limit: int = 12
    mode: str = "hybrid"  # hybrid | lexical | vector
    scope: str | None = None
    tag: list[str] = field(default_factory=list)
    type: str | None = None
    status: str | None = None
    path: str | None = None
    since: str | None = None
    no_links: bool = False
    exclude_tag_prefixes: list[str] = field(default_factory=list)


class _Args:
    """The argparse namespace bin/vault-search's search() reads."""

    def __init__(self, q: Query, limit: int):
        self.limit = limit
        self.scope, self.tag, self.type = q.scope, q.tag or None, q.type
        self.status, self.path, self.since = q.status, q.path, q.since
        self.no_links = q.no_links
        self.no_snippets = False
        self.paths = self.json = self.local = False


def has_tag_prefix(note, prefixes) -> bool:
    return bool(prefixes) and any(str(t).startswith(tuple(prefixes)) for t in note.tags)


def has_path_prefix(note, prefixes) -> bool:
    return bool(prefixes) and note.rel.lower().startswith(tuple(p.lower() for p in prefixes))


class FifoLock:
    """A lock handed out in arrival order.

    threading.Lock is not fair: the sync thread, releasing it between two
    model runs and taking it again at once, can keep a waiting search out for
    a whole embed (an hour on a first start). With this a search waits for
    the run in progress, and those queued before it, and no longer."""

    def __init__(self):
        self._cond = threading.Condition()
        self._next = self._serving = 0

    def __enter__(self):
        with self._cond:
            ticket, self._next = self._next, self._next + 1
            self._cond.wait_for(lambda: self._serving == ticket)
        return self

    def __exit__(self, *_exc):
        with self._cond:
            self._serving += 1
            self._cond.notify_all()
        return False


class Engine:
    def __init__(self, checkout, store, embedder_factory, model_id: str,
                 alpha_lo: float = 0.2, alpha_hi: float = 0.8,
                 embedder_idle_seconds: int = EMBEDDER_IDLE_SECONDS, clock=time.monotonic,
                 tool: str = DEFAULT_TOOL, exclude_tag_prefixes=(), exclude_path_prefixes=()):
        self.checkout = checkout
        self.store = store
        self._embedder_factory = embedder_factory
        self._embedder = None
        self._embedder_lock = FifoLock()
        self._embedder_used = 0.0
        self._searched = None  # when a search last ran the model
        self.embedder_idle_seconds = embedder_idle_seconds
        self._clock = clock
        self.model_id = model_id
        self.alpha_lo, self.alpha_hi = alpha_lo, alpha_hi
        self.tool = tool or DEFAULT_TOOL
        self.tool_digest: str | None = None
        self.exclude_tag_prefixes = [p for p in exclude_tag_prefixes if p]
        self.exclude_path_prefixes = [p for p in exclude_path_prefixes if p]
        self.snapshot: Snapshot | None = None
        self.has_units = False
        self.last_index_ok: bool | None = None
        self._schema_ok = False
        self._sync_lock = threading.Lock()
        self.wake = threading.Event()

    # ------------------------------------------------------------- indexing

    @contextmanager
    def model(self, by_sync: bool = False):
        """The model, loaded on first use, for one run: ``with engine.model() as m: m.query(...)``.

        One run at a time, in arrival order (FifoLock). Each run allocates its
        own activations, so a search's run on top of a sync's raises the peak;
        in the original deployment that overlap pushed the process past its
        memory limit. One load at a time follows from it: a search and a sync
        starting together hold one copy of the model, not two."""
        with self._embedder_lock:
            if self._embedder is None:
                started = time.monotonic()
                self._embedder = self._embedder_factory()
                log.info("model loaded in %.1fs", time.monotonic() - started)
            try:
                yield self._embedder
            finally:
                self._embedder_used = self._clock()
                if not by_sync:
                    self._searched = self._embedder_used

    def release_idle_embedder(self) -> bool:
        """Drop the model once it has gone unused for ``embedder_idle_seconds``.

        Runs and this check share the lock, so the model is never dropped
        while a run holds it, and the wait counts from the end of the last run."""
        with self._embedder_lock:
            if (self._embedder is None or not self.embedder_idle_seconds
                    or self._clock() - self._embedder_used < self.embedder_idle_seconds):
                return False
            self._embedder = None
        release_free_heap()
        log.info("model unloaded after %ds unused", self.embedder_idle_seconds)
        return True

    def _release_after_sync(self) -> bool:
        """Drop the model at the end of a sync unless a search ran it within the grace.

        A search during the sync, or queued behind its last run (the lock goes
        in arrival order), counts, and keeps the model for
        ``embedder_idle_seconds``. Same lock as runs, so the model is never
        dropped under one. The caller trims the heap."""
        with self._embedder_lock:
            if self._embedder is None or not self.embedder_idle_seconds:
                return False
            if self._searched is not None and self._clock() - self._searched < self.embedder_idle_seconds:
                return False
            self._embedder = None
        log.info("model unloaded after a sync no search used")
        return True

    def _tool_path(self) -> str:
        return resolve_tool(self.tool, self.checkout.path)

    def _check_tool(self) -> None:
        """The pinned tool is checked once; a tool inside the vault at every commit."""
        in_vault = not os.path.isabs(self.tool)
        if self.tool_digest is None or in_vault:
            digest = check_tool(self._tool_path(), pinned=self.tool == DEFAULT_TOOL)
            if digest != self.tool_digest:
                log.info("lexical tool %s sha256 %s", self._tool_path(), digest[:12])
            self.tool_digest = digest

    def sync_once(self) -> bool:
        """One sync. Returns True when a new commit was indexed."""
        with self._sync_lock:
            indexed = False
            try:
                if not self._schema_ok:
                    self.store.ensure_schema()
                    self._schema_ok = True
                head = self.checkout.sync()
                if self.snapshot and self.snapshot.commit == head and self.store.indexed_commit() == head:
                    self.last_index_ok = True
                    return False
                self._check_tool()
                snap = self._build(head)
                if self.snapshot is None:
                    # First start: serve this commit's lexical index at once,
                    # against whatever vectors the store already holds.
                    self.snapshot = snap
                    self.has_units = self.store.indexed_commit() is not None
                units, digests, todo = self._plan(snap)
                if todo and self.snapshot is not snap:
                    # Embed holding one snapshot, not two. The previous one
                    # keeps serving; this one is not needed until the swap, so
                    # it is built again then. The model's load and runs are
                    # the peak of a sync, and they now meet one snapshot.
                    snap = None
                    gc.collect()  # a snapshot is a reference cycle
                started = time.time()
                self._embed(head, todo)
                if snap is None:
                    snap = self._build(head)
                rows = [(u.rel, u.line, u.kind, u.heading, d) for u, d in zip(units, digests)]
                self.store.replace_units(rows, head)
                pruned = self.store.prune()
                log.info("indexed %s: %d units, %d embedded in %.0fs, %d pruned",
                         head[:12], len(units), len(todo), time.time() - started, pruned)
                self.snapshot = snap
                self.has_units = True
                self.last_index_ok = True
                indexed = True
                return True
            except Exception:
                self.last_index_ok = False
                raise
            finally:
                # The old snapshot just went (a new commit), the model maybe too.
                if self._release_after_sync() or indexed:
                    release_free_heap()

    def _build(self, head: str) -> Snapshot:
        """The checkout's commit as a snapshot: the tool, its lexical index, every note's text."""
        tool = load_tool(self._tool_path(), "vault_search_tool_" + head[:12])
        index = tool.Index(self.checkout.path)
        return Snapshot(tool, index, head, all_texts(index))

    def _excluded(self, note, request_prefixes=()) -> bool:
        return (has_tag_prefix(note, list(self.exclude_tag_prefixes) + list(request_prefixes or []))
                or has_path_prefix(note, self.exclude_path_prefixes))

    def _plan(self, snap: Snapshot) -> tuple[list, list[str], dict[str, str]]:
        """The commit's units, their digests, and the texts the store has no vector for.

        Notes the server-wide exclusions cover are never embedded. Units are
        plain strings and hold nothing of the snapshot, so it can go."""
        units = all_units(snap.index, snap.texts, skip=self._excluded)
        digests = [u.digest(self.model_id) for u in units]
        known = self.store.known(sorted(set(digests)))
        todo: dict[str, str] = {}
        for unit, d in zip(units, digests):
            if d not in known and d not in todo:
                todo[d] = unit.text
        return units, digests, todo

    def _embed(self, head: str, todo: dict[str, str]) -> None:
        started = time.time()
        # By length, so a run pads its sections to similar lengths.
        items = sorted(todo.items(), key=lambda kv: len(kv[1]))
        for start in range(0, len(items), EMBED_BATCH):
            batch = items[start:start + EMBED_BATCH]
            vecs = []
            for run in range(0, len(batch), EMBED_RUN):
                with self.model(by_sync=True) as m:  # released between runs, so a search gets its turn
                    vecs += m.passages([t for _, t in batch[run:run + EMBED_RUN]])
            self.store.add_vectors(self.model_id, [(d, v) for (d, _), v in zip(batch, vecs)])
            done = start + len(batch)
            if done // PROGRESS_EVERY > start // PROGRESS_EVERY and done < len(items):
                log.info("embedding %s: %d of %d sections, %.0fs", head[:12], done, len(items),
                         time.time() - started)

    def run_forever(self, poll_seconds: int) -> None:
        while True:
            try:
                self.sync_once()
            except Exception as e:  # noqa: BLE001  (reported by /healthz, retried next round)
                log.warning("sync failed: %s", e)
            self.release_idle_embedder()
            self.wake.wait(poll_seconds)
            self.wake.clear()

    def index_state(self) -> str:
        """``ok`` | ``building`` | ``error``, for /healthz."""
        if self.last_index_ok is False or not self.store.ping():
            return "error"
        return "ok" if self.has_units and self.snapshot else "building"

    # --------------------------------------------------------------- search

    def search(self, q: Query) -> dict:
        snap = self.snapshot
        if snap is None:
            raise NotReady("no index yet")
        tool, index = snap.tool, snap.index
        args = _Args(q, DEPTH)

        def passes(note) -> bool:
            return tool.passes_filters(note, args) and not self._excluded(note, q.exclude_tag_prefixes)

        def via_allowed(r) -> bool:
            # A hit reached through a link from an excluded note would say
            # what that note is about; drop it too.
            seed = index.by_name.get(str(r["via"]).lower()) if r.get("via") else None
            return seed is None or not self._excluded(seed, q.exclude_tag_prefixes)

        diagnostics: dict = {}
        q_tokens = tool.tokenize(q.query) if q.query else []
        lexical: list[dict] = []
        if q.mode != "vector" or not q_tokens:
            lexical, q_tokens = tool.search(index, q.query, args, diagnostics)
            lexical = [r for r in lexical if not self._excluded(r["note"], q.exclude_tag_prefixes)
                       and via_allowed(r)]
        vector: list[dict] = []
        vector_state = "off"
        if q.mode != "lexical" and q_tokens and self.has_units:
            try:
                with self.model() as m:
                    qvec = m.query(q.query)
                # A search runs on one of uvicorn's worker threads, each with a
                # glibc arena of its own, and glibc keeps what a run freed in
                # that arena. Unreturned, those pages raise the floor the next
                # sync starts from. No gc here: that is release_free_heap's.
                trim_heap()
                hits = self.store.knn(qvec, KNN_UNITS)
                vector = vector_notes(hits, index, passes, DEPTH)
                vector_state = "ok"
            except Exception as e:  # noqa: BLE001
                log.warning("vector search failed, lexical only: %s", e)
                vector_state = "unavailable"
        if q.mode == "lexical" or vector_state != "ok":
            results = [dict(r, lexical=True, vector=False) for r in lexical[:q.limit]]
        elif q.mode == "vector":
            results = [dict(r, lexical=False, vector=True) for r in vector[:q.limit]]
        else:
            confidence = lexical_confidence(index, q_tokens, lexical)
            results = fuse(lexical, vector, adaptive_alpha(confidence, self.alpha_lo, self.alpha_hi), q.limit)
        return {
            "engine": "service",
            "commit": snap.commit,
            "model": self.model_id,
            "mode": q.mode,
            "vector": vector_state,
            "query": q.query,
            "terms": q_tokens,
            "unknown_terms": diagnostics.get("unknown_terms", []),
            "fuzzy_terms": diagnostics.get("fuzzy_terms", []),
            "expanded_with": diagnostics.get("expanded_with", []),
            "notes_indexed": len(index.notes),
            "count": len(results),
            "results": [render(tool, r, i + 1, q_tokens) for i, r in enumerate(results)],
        }


def render(tool, r: dict, rank: int, q_tokens) -> dict:
    """One hit in bin/vault-search's --json shape, plus what matched it."""
    note, section = r["note"], r["section"]
    matched_by = [w for w, on in (("words", r.get("lexical")), ("meaning", r.get("vector"))) if on]
    return {
        "rank": rank,
        "title": note.title,
        "path": note.rel,
        "line": section.line,
        "score": round(r["score"], 4),
        "type": note.meta.get("type", ""),
        "status": note.meta.get("status", ""),
        "tags": note.tags,
        "updated": note.meta.get("updated", ""),
        "heading": section.heading,
        "snippet": tool.snippet(section, q_tokens) if q_tokens else "",
        "terms_matched": r.get("matched", 0),
        "via_link_from": r.get("via"),
        "matched_by": matched_by,
    }
