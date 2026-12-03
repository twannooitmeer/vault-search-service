"""Hybrid ranking: the vault tool's own lexical list, the vector list, one fusion. Stdlib only.

Fusion is by score, not by rank. Reciprocal rank fusion was measured first and
lost (docs/design.md): a question that shares no word with its
answer still gets a full lexical list of weak hits, and RRF gives those ranks
the same weight as the vector's, which drowns exactly the cases the vectors
are for. Here each list is scaled to its own leader and the two are mixed by
``alpha`` (the lexical share).

``alpha`` follows the question (``adaptive_alpha``). When one note holds
every rare word of the question, the words have answered it and keep the
order; when no note does, the answer has to come from meaning. A fixed alpha
had to choose between the two: high enough to keep a search by exact terms
intact cost most of what the vectors add on real questions, and the reverse.
"""

from __future__ import annotations

# A note this linked is a hub (the log, the index, a fold): every topic's
# words appear in it, so it wins nearest-neighbour lookups by sheer volume.
# Same threshold as bin/vault-search's HUB_LINK_THRESHOLD.
HUB_LINK_THRESHOLD = 40
HUB_DAMPING = 0.85


def lexical_confidence(index, q_tokens, lexical: list[dict]) -> float:
    """How much of the question the best word match holds, by rarity.

    The IDF-weighted share of the query terms that occur anywhere in the top
    lexical note (the first that matched on its own words, not via a link).
    1.0 when one note contains every term; near 0 when the hits share only
    common words with the question. Needs the tool's ``index.idf(term)`` and
    ``section.tokens``."""
    terms = set(q_tokens)
    top = next((r for r in lexical if not r.get("via")), None)
    if not terms or top is None:
        return 0.0
    total = sum(index.idf(t) for t in terms)
    if total <= 0:
        return 0.0
    have = set()
    for section in top["note"].sections:
        have.update(section.tokens)
    return sum(index.idf(t) for t in terms if t in have) / total


def adaptive_alpha(confidence: float, lo: float, hi: float) -> float:
    """The lexical share for a question of this confidence: lo at 0, hi at 1, quadratic between."""
    return lo + (hi - lo) * max(0.0, min(1.0, confidence)) ** 2


def vector_notes(hits, index, passes, depth: int = 50) -> list[dict]:
    """Unit hits (rel, line, kind, similarity), best first, to one entry per note.

    A note scores its best unit. ``passes(note)`` applies the caller's filters.
    The shown section is the unit that matched, or the note's first section for
    an identity hit."""
    best: dict[str, dict] = {}
    sections = {}
    for rel, line, kind, sim in hits:
        if rel in best:
            continue
        note = index.by_rel.get(rel)
        if note is None or not passes(note):
            continue
        if len(note.links) > HUB_LINK_THRESHOLD:
            sim *= HUB_DAMPING
        if rel not in sections:
            sections[rel] = {s.line: s for s in note.sections if not s.synthetic}
        section = sections[rel].get(line) if kind == "section" else None
        best[rel] = {"note": note, "score": float(sim), "section": section or note.sections[0],
                     "matched": 0, "via": None}
        if len(best) >= depth:
            break
    return sorted(best.values(), key=lambda r: -r["score"])


def fuse(lexical: list[dict], vector: list[dict], alpha: float, limit: int) -> list[dict]:
    """Mix two result lists by scaled score. Each entry is a bin/vault-search result dict.

    Lexical scores are divided by the top lexical score; vector similarities
    are min-max scaled within their window. A note in both lists keeps the
    lexical entry (its section is the one that matched the words) and loses
    its "via a wikilink" marker, since it matched on its own."""
    fused: dict[str, dict] = {}
    if lexical:
        top = lexical[0]["score"] or 1.0
        for r in lexical:
            fused[r["note"].rel] = dict(r, score=alpha * r["score"] / top, lexical=True, vector=False)
    if vector:
        hi, lo = vector[0]["score"], vector[-1]["score"]
        span = (hi - lo) or 1.0
        for r in vector:
            add = (1.0 - alpha) * (r["score"] - lo) / span
            entry = fused.get(r["note"].rel)
            if entry is None:
                fused[r["note"].rel] = dict(r, score=add, lexical=False, vector=True)
            else:
                entry["score"] += add
                entry["via"] = None
                entry["vector"] = True
    return sorted(fused.values(), key=lambda r: -r["score"])[:limit]
