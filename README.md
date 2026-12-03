# vault-search-service

Search an Obsidian vault by meaning as well as by words.

[`vault-search`](https://github.com/twannooitmeer/claude-obsidian/blob/lite/bin/vault-search)
is the search tool of the [obsidian-claude-wiki](https://github.com/twannooitmeer/claude-obsidian)
Claude Code plugin: a single Python file, standard library only, that ranks a vault's notes
by their words (BM25 over heading-level sections, title, alias and tag boosts, one hop over
wikilinks). It needs no setup and is never stale. What it cannot do is find a note that
answers a question in other words, or in another language.

This service adds that. It keeps a checkout of your vault, embeds every section with a
local multilingual model, stores the vectors in Postgres with pgvector, and answers a
search with the tool's own lexical ranking fused with nearest neighbours by meaning. Point
`vault-search` at it with one environment variable and the tool asks the service first; if
the service is down or slow, the tool answers locally as before.

- A question in English finds a note written in Dutch, and the other way round.
- A question that shares no word with its answer can still find it.
- A search for exact terms keeps the order the words give it.
- Nothing of the vault leaves the machine: the model runs locally, on the CPU.

## How it works

1. **The checkout.** The service clones the vault's git remote read-only and resets it to
   `origin/<branch>` every `POLL_SECONDS` (300 by default). When nothing changed, a poll is
   a ref negotiation of a few KB. `POST /reindex` syncs at once, for example from a push hook.
2. **The units.** The vault is cut by `bin/vault-search` itself: one unit per heading-level
   section (title and heading prefixed, cut at 2,400 characters, about 512 model tokens),
   plus one identity unit per note (title, aliases, tags).
3. **The vectors.** Each unit's vector is stored under `sha256(model id, text)`. A sync
   embeds only the digests it has not seen: an ordinary commit costs a few sections, a moved
   or renamed note costs nothing, a model change re-embeds everything. The unit table is
   replaced in one transaction and orphan vectors are pruned after, so a search sees the old
   index or the new one, never half of each. Searches use the previous commit until the new
   one is complete.
4. **The model.** By default [`Xenova/bge-m3`](https://huggingface.co/Xenova/bge-m3), int8
   ONNX (about 570 MB), on onnxruntime without torch. It is pinned by revision and both files
   by SHA-256, downloaded once into a volume, and a file that does not match is deleted
   rather than loaded. It is multilingual because a personal vault often is: notes in one
   language, questions in another, borrowed terms in both. A monolingual model would treat a
   question and its answer in two languages as unrelated.
5. **The search.** The tool's lexical list (link expansion included) and the vector list
   (best unit per note, hub notes with more than 40 links damped) are each scaled to their
   own leader and mixed by score. The lexical share follows the question: when one note
   holds every rare word of the question, words keep the order (share 0.8 by default); when
   no note does, meaning decides (share 0.2). Rank fusion (RRF) was tried and lost; see
   [docs/design.md](docs/design.md).
6. **The answer** has `vault-search --json`'s shape, plus `engine`, `commit`, `model`,
   `vector`, and per hit `matched_by` (`words`, `meaning` or both).

### Fallback and degradation

| What fails | What happens |
|---|---|
| The service is unreachable, or slow (2 s to connect, 8 s to answer, configurable in the tool) | `vault-search` answers locally, and says so in its `@` line |
| The embedder or the database fails during a search | The answer is the lexical list, with `"vector": "unavailable"`; not an error |
| The first full embed is still running | `/healthz` is 200 with `"index": "building"`; searches are answered by words |
| An index run fails (embedder, database) | The previous commit keeps serving; `/healthz` is 503 until a sync succeeds |
| The checkout cannot sync | `/healthz` is 503 (`"vault": "error"` or `"missing"`) |
| The lexical tool is missing, is not the pinned file, or lacks a function the service calls | No index; `/healthz` is 503 and the log says why |

Notes changed in your working copy since the commit the service indexed are still found:
the tool searches those locally and lists them in a block of their own.

## One lexical ranking, shared

The service carries no copy of the lexical ranking. It loads the plugin's `bin/vault-search`
as a Python module and calls its `Index`, `search`, `passes_filters`, `tokenize` and
`snippet`, so the words half of every answer is exactly what the tool prints locally.

- `vault_search/tool.lock` pins one commit of `twannooitmeer/claude-obsidian` and the file's
  SHA-256.
- `scripts/fetch_tool.py` downloads that file and refuses it if the hash differs. The Docker
  build runs it, so the image holds the pinned tool at `/app/tool/vault-search`.
- At start the service checks the file against the lock again and checks that it exposes
  every function it calls. Either failing stops indexing and turns `/healthz` to 503.
- To move to a newer tool: change the commit and hash in `tool.lock`, run the tests (CI
  fetches the tool and runs `tests/test_tool_contract.py` against it), rebuild.

`VAULT_SEARCH_TOOL` can point elsewhere: an absolute path loads that file unchecked; a
relative path loads it from inside the vault checkout at every commit, for a vault that
carries its own copy. The latter runs whatever is pushed to the vault as code in the
service, so use it only for a vault whose pushes you trust.

## Run it

Needs Docker with Compose, a git remote for the vault the service can read, and about 3 GB
of disk (image, model, database).

```bash
cp .env.example .env
```

Fill in `SEARCH_TOKEN` (`openssl rand -hex 32`), `VAULT_REMOTE` and `POSTGRES_PASSWORD`. For
a private repository over HTTPS, put a read-only token in a file, mount it as shown in
`docker-compose.yml`, and set `VAULT_TOKEN_FILE`.

```bash
docker compose up -d --build
```

```bash
docker compose logs -f vault-search
```

The first start clones the vault, downloads the model and embeds every section; the log
prints a line every 512 sections and one line per indexed commit. Restarts after that embed
nothing that is already stored.

The compose file publishes the service on `127.0.0.1:8096` only. To reach it from other
machines, put it on a private network or behind a reverse proxy with TLS; the token is the
only access control.

`.env.example` documents every setting: branch, poll interval, model, ranking weights, and
`EXCLUDE_TAG_PREFIXES` / `EXCLUDE_PATH_PREFIXES`, which keep notes out of every answer and
out of the index whatever a request asks.

### Point `vault-search` at it

On each machine where you run the tool:

```bash
export VAULT_SEARCH_URL=http://127.0.0.1:8096
```

```bash
export VAULT_SEARCH_TOKEN_FILE=~/.config/vault-search/token
```

The token file holds the same value as `SEARCH_TOKEN` (or set `VAULT_SEARCH_TOKEN` directly).
Then `vault-search "a question"` prints `@   service: words + meaning, vault at <commit>` when the
service answered, and `--local` skips it. The tool's own docstring lists the other client
settings (`VAULT_SEARCH_TIMEOUT`, `VAULT_SEARCH_CONNECT_TIMEOUT`, `VAULT_SEARCH_BASE`).

## API

| Route | Does |
|---|---|
| `POST /search` | `{query, limit, mode, scope, tag[], type, status, path, since, no_links, exclude_tag_prefixes[]}`. `mode` is `hybrid` (default), `lexical` or `vector`. Header `X-Search-Token`. |
| `POST /reindex` | Sync now instead of at the next poll. Header `X-Search-Token`. 202. |
| `GET /healthz` | `{"status","vault","index"}`, at most 55 bytes, enum values only, `Cache-Control: no-store`. 503 when the checkout is missing or failed, the last index run failed, or the database is unreachable. No token. |

## Resources

These figures come from the original deployment (one personal vault of about 1,200 notes
and 12,000 to 13,000 units, bge-m3 int8, measured in the container) and are given as an
order of magnitude, not a guarantee. [docs/design.md](docs/design.md) has the detail.

| | |
|---|---|
| Memory, idle (model unloaded) | about 470 MB |
| Memory, model loaded | about 1.3 GB |
| Memory, peak of a sync | about 1.7 to 1.8 GB; the compose file sets a 2 GB limit |
| Model load | about 2 s; the first search after `EMBEDDER_IDLE_SECONDS` (900) waits for it |
| First full embed | 4 h 40 min for the whole vault on a 2013 4-core laptop i5 |
| Search | 0.3 to 0.5 s on the same i5 (on a 15-note test vault) |
| Disk | model about 570 MB; the vectors, 1,024 floats per unit |

The model is loaded only while it is used: a sync drops it when it ends, a search keeps it
for `EMBEDDER_IDLE_SECONDS`. Model runs go one at a time in arrival order, so a search waits
at most for one small batch of a running sync.

## Limits

- One vault per service, one branch, one token. There are no per-user permissions; use
  `EXCLUDE_TAG_PREFIXES` / `EXCLUDE_PATH_PREFIXES` for notes that must never be answered.
- Nearest neighbours are an exact scan. That is fast at the size of a personal vault (tens
  of thousands of units); a much larger corpus would want an approximate index.
- The first full embed is slow on a small CPU, and a change of model repeats it.
- Only Markdown notes the lexical tool indexes are searched; attachments are not.
- English and Dutch were the languages measured; other languages bge-m3 covers should work
  but were not measured.
- Telemetry: onnxruntime is started with `ORT_DISABLE_TELEMETRY=1` (image, compose file and
  code), because it otherwise contacts Microsoft's telemetry endpoint.

## Not included

The original deployment had parts that only made sense there, and they were left out:

- A second token and a narrowed, redacted view for a downstream service that forwards hits
  to a hosted model.
- Redaction of people's names and identifiers (emails, phone numbers, bank numbers,
  addresses) in passages.
- Rewrites of private sections by a local language model, served in place of the original.
- Fixed tag rules for personal and finance notes. The generic `EXCLUDE_TAG_PREFIXES` and
  `EXCLUDE_PATH_PREFIXES` settings replace them.
- Deployment glue for that host (secret materialisation, deploy hooks, monitoring rows).

## Development

```bash
uv sync --frozen --python 3.12
```

```bash
uv run python scripts/fetch_tool.py
```

```bash
uv run python -m unittest discover -s tests -v
```

The tests are standard library only, except `tests/test_schema.py`, which needs
`TEST_DATABASE_URL` pointing at a throwaway Postgres with pgvector (it drops and recreates
the tables) and psycopg; it is skipped otherwise. `tests/test_tool_contract.py` needs the
fetched tool (or `VAULT_SEARCH_TOOL`) and is skipped without it. The rest use a stub lexical
tool, an in-memory store and a bag-of-words fake embedder, so they need no model and no
network. CI runs everything, with a pgvector service container.

## License

MIT, see [LICENSE](LICENSE).
