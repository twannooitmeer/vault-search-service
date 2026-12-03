"""The service's own read-only checkout of the vault, kept equal to origin/main. Stdlib only.

Nothing is ever written to the vault from here. ``sync()`` clones once, then
fetches and resets; a fetch when nothing changed is a ref negotiation of a
couple of KB, which is what makes polling every few minutes affordable.
"""

from __future__ import annotations

import os
import subprocess

ASKPASS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "askpass.sh")


class CheckoutError(Exception):
    pass


class Checkout:
    def __init__(self, path: str, remote: str, branch: str = "main", token_file: str = ""):
        self.path = path
        self.remote = remote
        self.branch = branch
        self.token_file = token_file
        self.last_sync_ok: bool | None = None

    def _env(self) -> dict:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C.UTF-8")
        if self.token_file:
            env.update(GIT_ASKPASS=ASKPASS, VAULT_TOKEN_FILE=self.token_file)
        return env

    def git(self, *args: str, cwd: str | None = None) -> str:
        r = subprocess.run(["git", *args], cwd=cwd or self.path, env=self._env(), check=False,
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise CheckoutError(f"git {args[0]}: {(r.stderr or r.stdout).strip()[-300:]}")
        return r.stdout.strip()

    def present(self) -> bool:
        return os.path.isdir(os.path.join(self.path, ".git"))

    def sync(self) -> str:
        """Checkout == origin/<branch>. Returns the head commit."""
        try:
            if not self.present():
                parent = os.path.dirname(self.path.rstrip("/")) or "."
                os.makedirs(parent, exist_ok=True)
                self.git("clone", "--quiet", "--filter=blob:none", "--branch", self.branch,
                         self.remote, self.path, cwd=parent)
            self.git("fetch", "--quiet", "origin", self.branch)
            self.git("checkout", "--quiet", "-B", self.branch, f"origin/{self.branch}")
            self.git("reset", "--quiet", "--hard", f"origin/{self.branch}")
            self.git("clean", "--quiet", "-fdx")
            head = self.git("rev-parse", "HEAD")
        except (CheckoutError, OSError, subprocess.TimeoutExpired):
            self.last_sync_ok = False
            raise
        self.last_sync_ok = True
        return head

    def state(self) -> str:
        """``ok`` | ``missing`` | ``error``, for /healthz."""
        if not self.present():
            return "missing"
        return "error" if self.last_sync_ok is False else "ok"
