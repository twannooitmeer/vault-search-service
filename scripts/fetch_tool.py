#!/usr/bin/env python3
"""Download the lexical tool (`bin/vault-search`) at the commit pinned in vault_search/tool.lock.

The service does not carry its own copy of the lexical ranking. It loads the
plugin's `bin/vault-search`, fetched here at one pinned commit and checked by
SHA-256, so the service and the command line tool rank words the same way.
The Docker build runs this; so do CI and a local test run that wants the
contract test against the real tool.

Usage: python3 scripts/fetch_tool.py [destination]   (default: tool/vault-search)

Stdlib only. Exits non-zero, and writes nothing, when the download does not
match the pinned hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "..", "vault_search", "tool.lock")


def main(argv: list[str]) -> int:
    dest = argv[1] if len(argv) > 1 else os.path.join(HERE, "..", "tool", "vault-search")
    with open(LOCK, encoding="utf-8") as fh:
        lock = json.load(fh)
    url = "https://raw.githubusercontent.com/{repository}/{commit}/{path}".format(**lock)
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != lock["sha256"]:
        print(f"fetch_tool: sha256 mismatch for {url}: got {got}, want {lock['sha256']}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, dest)
    print(f"fetch_tool: {lock['repository']}@{lock['commit'][:12]} {lock['path']} -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
