"""A stand-in for bin/vault-search, installed into the test vaults.

The real tool lives in the plugin repository and is fetched at a pinned
commit (scripts/fetch_tool.py). Most tests use this one instead, which has
the same interface (vault_search/units.py lists it) and a deliberately dumb
ranking, so they need no network. tests/test_tool_contract.py runs the real one.
"""

import os
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 2]


class Section:
    def __init__(self, note, heading, line, text, synthetic=False):
        self.note, self.heading, self.line = note, heading, line
        self.text_lower = text.lower()
        self.tokens = tokenize(text + " " + heading)
        self.synthetic = synthetic


class Note:
    def __init__(self, path, rel):
        self.path, self.rel = path, rel
        self.meta, self.tags, self.aliases, self.links = {}, [], [], set()
        self.sections = []
        self.title = os.path.basename(rel)[:-3]


def load_note(path, rel):
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    note = Note(path, rel)
    start = 0
    if lines and lines[0] == "---":
        end = lines.index("---", 1)
        for line in lines[1:end]:
            if line.startswith("tags: "):
                note.tags = [t.strip() for t in line[6:].strip("[]").split(",") if t.strip()]
            elif line.startswith("title: "):
                note.title = line[7:].strip()
            elif ":" in line:
                k, _, v = line.partition(":")
                note.meta[k.strip()] = v.strip()
        start = end + 1
    heading, first, buf = "", start + 1, []
    for i, line in enumerate(lines[start:], start=start):
        m = HEADING_RE.match(line)
        if m:
            if "".join(buf).strip():
                note.sections.append(Section(note, heading, first, "\n".join(buf)))
            heading, first, buf = m.group(2), i + 1, []
        else:
            buf.append(line)
    if "".join(buf).strip():
        note.sections.append(Section(note, heading, first, "\n".join(buf)))
    note.links = {t.lower() for t in re.findall(r"\[\[([^\]|#]+)", "\n".join(lines))}
    note.sections.append(Section(note, "(title, aliases, tags)", 1, note.title, synthetic=True))
    return note


class Index:
    def __init__(self, root):
        self.notes = []
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "bin"]
            for fn in sorted(files):
                if fn.endswith(".md"):
                    path = os.path.join(dirpath, fn)
                    self.notes.append(load_note(path, os.path.relpath(path, root).replace(os.sep, "/")))
        self.by_rel = {n.rel: n for n in self.notes}
        self.by_name = {n.title.lower(): n for n in self.notes}
        self.df = {}
        for n in self.notes:
            for t in {t for s in n.sections for t in s.tokens}:
                self.df[t] = self.df.get(t, 0) + 1

    def idf(self, term):
        import math
        return math.log(1.0 + (len(self.notes) - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5))


def passes_filters(note, args):
    if args.type and note.meta.get("type") != args.type:
        return False
    for wanted in args.tag or []:
        if not any(wanted in t for t in note.tags):
            return False
    if args.path and args.path not in note.rel:
        return False
    return True


def search(index, query, args, diagnostics=None):
    q = set(tokenize(query))
    results = []
    for note in index.notes:
        if not passes_filters(note, args):
            continue
        best, section = 0, None
        for s in note.sections:
            score = sum(1 for t in s.tokens if t in q)
            if score > best:
                best, section = score, s
        if best:
            if section.synthetic:
                section = note.sections[0]
            results.append({"note": note, "score": float(best), "section": section,
                            "matched": len(q & set(section.tokens)), "via": None})
    results.sort(key=lambda r: (-r["score"], r["note"].rel))
    if diagnostics is not None:
        diagnostics["unknown_terms"] = []
    return results[:args.limit], sorted(q)


def snippet(section, q_tokens, width=190):
    return section.text_lower.strip()[:width]
