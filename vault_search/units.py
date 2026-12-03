"""The vault, cut into the units that get a vector each, and the lexical tool that cuts it. Stdlib only.

The unit is the one `bin/vault-search` already ranks: a heading-level section
(the heading line plus its body, prefixed with the note title), and one
identity unit per note (title, aliases, tags). The split is not re-implemented
here. The service loads `bin/vault-search` from the obsidian-claude-wiki
plugin as a module, so the service and the command line tool never disagree
on what a section is, nor on the lexical ranking.

Which copy is loaded (``resolve_tool``):

- by default the one the image fetched at the commit pinned in ``tool.lock``
  (scripts/fetch_tool.py), checked against the lock's SHA-256 at start;
- ``VAULT_SEARCH_TOOL`` set to an absolute path: that file, unchecked;
- set to a relative path: that path inside the vault checkout, loaded again
  at every new commit. Use this only when you trust what is pushed to the
  vault, since it runs as code in the service.

What this module needs from the tool (``REQUIRED``, checked by
``check_tool`` before the first sync): ``Index(root)`` with ``notes``,
``by_rel``, ``root`` and ``idf(term)``; each note with ``rel``, ``path``,
``title``, ``aliases``, ``tags``, ``meta``, ``links`` and ``sections``; each
section with ``line``, ``heading``, ``synthetic`` and ``tokens``; and the
functions ``search``, ``passes_filters``, ``tokenize`` and ``snippet``.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
from dataclasses import dataclass

MAX_CHARS = 2400  # about 512 model tokens of prose; the rest is cut
LOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool.lock")
DEFAULT_TOOL = "/app/tool/vault-search"
REQUIRED = ("Index", "search", "passes_filters", "tokenize", "snippet")


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Unit:
    rel: str
    line: int
    heading: str
    kind: str  # "section" | "identity"
    text: str

    def digest(self, model_id: str) -> str:
        """The vector's key: the same text under the same model is never embedded twice,
        so a renamed or moved note costs nothing and a model change re-embeds everything."""
        return hashlib.sha256((model_id + "\0" + self.text).encode("utf-8")).hexdigest()


def read_lock() -> dict:
    with open(LOCK_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_tool(setting: str, vault_root: str) -> str:
    """The file to load: an absolute setting as is, a relative one inside the vault checkout."""
    setting = setting or DEFAULT_TOOL
    return setting if os.path.isabs(setting) else os.path.join(vault_root, setting)


def load_tool(path: str, name: str = "vault_search_tool"):
    """``bin/vault-search`` as a module. ``path`` is the file, or a folder holding ``bin/vault-search``."""
    if os.path.isdir(path):
        path = os.path.join(path, "bin", "vault-search")
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def check_tool(path: str, pinned: bool) -> str:
    """The tool's SHA-256, after checking it can serve. ToolError when it cannot.

    ``pinned``: the file must be the one ``tool.lock`` names. Either way the
    module must load and expose ``REQUIRED``, so a tool that changed its
    surface stops the service at start rather than at the first search."""
    if not os.path.isfile(path):
        raise ToolError(f"lexical tool not found: {path}")
    digest = sha256_file(path)
    if pinned:
        lock = read_lock()
        if digest != lock["sha256"]:
            raise ToolError(f"lexical tool {path} is not the pinned {lock['repository']}@{lock['commit'][:12]}")
    module = load_tool(path, "vault_search_tool_check")
    missing = [n for n in REQUIRED if not callable(getattr(module, n, None))]
    if missing or not callable(getattr(module.Index, "idf", None)):
        raise ToolError("lexical tool lacks " + ", ".join(missing or ["Index.idf"]))
    return digest


def read_text(note) -> str:
    with open(note.path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def note_units(note, text: str | None = None) -> list[Unit]:
    lines = (read_text(note) if text is None else text).split("\n")
    out = []
    prose = sorted((s for s in note.sections if not s.synthetic), key=lambda s: s.line)
    for i, sec in enumerate(prose):
        end = prose[i + 1].line - 1 if i + 1 < len(prose) else len(lines)
        body = "\n".join(lines[sec.line - 1:end]).strip()
        head = note.title if not sec.heading else f"{note.title} > {sec.heading}"
        out.append(Unit(note.rel, sec.line, sec.heading, "section", (head + "\n" + body)[:MAX_CHARS]))
    ident = [note.title]
    if note.aliases:
        ident.append("Also called: " + ", ".join(note.aliases))
    if note.tags:
        ident.append("Tags: " + ", ".join(note.tags))
    out.append(Unit(note.rel, 1, "", "identity", "\n".join(ident)))
    return out


def all_texts(index) -> dict[str, str]:
    """Every note's text at this commit, read once, so units never mix two commits."""
    out = {}
    for note in index.notes:
        try:
            out[note.rel] = read_text(note)
        except OSError:
            continue  # vanished between the walk and the read; the next sync has it
    return out


def all_units(index, texts: dict[str, str] | None = None, skip=None) -> list[Unit]:
    """Every unit of the index. ``skip(note)`` True leaves a note out (never embedded)."""
    texts = all_texts(index) if texts is None else texts
    out = []
    for note in index.notes:
        if note.rel in texts and not (skip and skip(note)):
            out.extend(note_units(note, texts[note.rel]))
    return out
