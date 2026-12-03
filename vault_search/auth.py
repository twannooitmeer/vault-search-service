"""The X-Search-Token check. Stdlib only, so the tests pin it.

One token, from ``SEARCH_TOKEN``. The configured value is either the token
itself (32 to 512 printable ASCII characters) or ``sha256:<64 hex>`` of it,
so the environment need not hold the plain token. Only digests are compared,
in constant time. A configured value that is too short or malformed opens
nothing; a missing or malformed header is refused (401), never an error.
"""

from __future__ import annotations

import hashlib
import hmac
import re

HEADER = "X-Search-Token"
MIN_LENGTH = 32
MAX_LENGTH = 512
_TOKEN = re.compile(r"[\x21-\x7e]{1,%d}" % MAX_LENGTH)
_HASHED = re.compile(r"sha256:([0-9a-f]{64})")
_UNSET = hashlib.sha256(b"vault-search: no token configured").digest()


def configured_digest(value: str | None) -> bytes | None:
    """The digest a configured secret stands for, or None when it opens nothing."""
    if not isinstance(value, str):
        return None
    m = _HASHED.fullmatch(value)
    if m:
        return bytes.fromhex(m.group(1))
    if len(value) < MIN_LENGTH or not _TOKEN.fullmatch(value):
        return None
    return hashlib.sha256(value.encode("ascii")).digest()


def token_ok(given: str | None, configured: str | None) -> bool:
    try:
        want = configured_digest(configured)
        value = given.strip(" \t") if isinstance(given, str) else None
        valid = value is not None and _TOKEN.fullmatch(value) is not None
        got = hashlib.sha256((value if valid else "").encode("utf-8")).digest()
        same = hmac.compare_digest(got, want if want is not None else _UNSET)
        return bool(same and valid and want is not None)
    except Exception:  # noqa: BLE001
        return False
