#!/bin/sh
# git's credential prompt, answered from a token file (VAULT_TOKEN_FILE), so
# the token is never stored in .git/config. Used only when the vault remote
# needs one (a private repository over HTTPS).
case "$1" in
  Username*) echo "x-access-token" ;;
  *) cat "${VAULT_TOKEN_FILE:?VAULT_TOKEN_FILE not set}" ;;
esac
