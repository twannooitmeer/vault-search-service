-- vault-search: one vector per section of the vault.
--
-- The vault (its git remote) is the system of record; all of this can be
-- dropped and rebuilt from it by the service. The service applies this file
-- at start; it is idempotent.
--
-- CREATE EXTENSION needs a superuser (or a trusted-extension setup). The
-- bundled compose file's database user is one. On a shared cluster, create
-- the extension once as a superuser in the service's database; the line
-- below is then a no-op.
CREATE EXTENSION IF NOT EXISTS vector;

-- A vector per distinct text under one model. The digest is
-- sha256(model id, NUL, unit text), so a moved or renamed note reuses its
-- vectors and a model change re-embeds everything. The column has no fixed
-- dimension, so a model change needs no migration; the service never mixes
-- two models in one table for long (units point at one model's digests and
-- the rest are pruned after each sync).
CREATE TABLE IF NOT EXISTS vectors (
    digest      text PRIMARY KEY CHECK (digest ~ '^[0-9a-f]{64}$'),
    model       text NOT NULL,
    embedding   vector NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Every unit of the vault at the indexed commit: a heading-level section
-- (kind 'section', line = the heading's line) or a note's identity (title,
-- aliases, tags; kind 'identity', line 1). Replaced wholesale per sync in
-- one transaction.
CREATE TABLE IF NOT EXISTS units (
    rel      text NOT NULL,
    line     integer NOT NULL CHECK (line >= 1),
    kind     text NOT NULL CHECK (kind IN ('section', 'identity')),
    heading  text NOT NULL,
    digest   text NOT NULL REFERENCES vectors (digest),
    PRIMARY KEY (rel, line, kind)
);
CREATE INDEX IF NOT EXISTS units_digest ON units (digest);

-- 'commit': the vault commit the units describe.
CREATE TABLE IF NOT EXISTS state (
    key         text PRIMARY KEY,
    value       text NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT now()
);
