"""The /healthz body. Stdlib only, so the test that pins it needs nothing installed.

Small (under 1 KB), enum-only (no names, counts, ids or error text),
``Cache-Control: no-store``, and 503 when a hard dependency is down: no
checkout, a failed sync or index run, or the database unreachable.
``building`` (the first embedding of the whole vault, which can take an hour
or more on a small CPU) is still 200: searches are answered meanwhile, by
words only, and a deploy should not wait that long for a healthy container.
"""

from __future__ import annotations

import logging

VAULT_STATES = ("ok", "missing", "error")
INDEX_STATES = ("ok", "building", "error")
KEYS = ("status", "vault", "index")
HEADERS = {"Content-Type": "application/json", "Cache-Control": "no-store"}


def health_body(vault_state: str, index_state: str) -> tuple[int, dict]:
    if vault_state not in VAULT_STATES or index_state not in INDEX_STATES:
        raise ValueError("unknown state")
    ok = vault_state == "ok" and index_state != "error"
    return (200 if ok else 503), {"status": "ok" if ok else "error",
                                  "vault": vault_state, "index": index_state}


class QuietHealth(logging.Filter):
    """Drops /healthz from uvicorn's access log: a monitor's calls, nothing to read."""

    def filter(self, record: logging.LogRecord) -> bool:
        return " /healthz " not in record.getMessage()
