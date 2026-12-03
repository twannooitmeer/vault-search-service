# Design notes

Why the service is built the way it is. Every number here comes from the original
deployment: one personal vault of about 1,200 notes in English and Dutch, served from a
small VPS, measured in the container image. Where a figure was taken on other hardware, it
says so. Nothing here was re-measured for this repository.

## A local model, not an embedding API

A personal vault holds whatever its owner writes, finance and health included. Sending it
to a hosted embedding API would send all of it. The model runs in the container on
onnxruntime (no torch), pinned by revision and checked by SHA-256 before it is loaded, so
an unknown file is never run. onnxruntime's telemetry is switched off before its first
import, because the version used opened a connection to Microsoft's telemetry endpoint when
a session started; `tests/test_service.py` pins the switch in the image, the compose file
and the code.

## A multilingual model

The vault mixes languages, and so do the questions. The original evaluation had a set of
34 hand-written questions in English whose answer is a Dutch note. On those, the lexical
tool alone found the answer in its top 5 for 47.1% of the questions; the hybrid ranking with
bge-m3 for 79.4% (top 1: 17.6% to 32.4%). A monolingual model cannot close that gap, since
it sees the question and its answer as unrelated text.

## The tool's own units and ranking, not a second search

The lexical half of an answer is `bin/vault-search`'s ranking, loaded as a module, rather
than Postgres full-text search or a copy of the code. The words half is then exactly what
the tool prints locally, including its title, alias and tag handling, query expansion and
link hop, and a change to the tool reaches the service when the pinned commit moves. The
units come from the same tool, so the service and the tool never disagree on what a section
is. The pin (`vault_search/tool.lock`, a commit and a SHA-256) keeps a change from arriving
unreviewed; the start-up check refuses a tool that no longer has the functions the service
calls.

## Vectors keyed by model and text

A vector's key is `sha256(model id, NUL, unit text)`. A sync embeds only keys it has not
seen. A renamed or moved note costs nothing, an edit costs the sections it touched, and a
model change re-embeds everything without a migration, since the vector column has no fixed
dimension. In the original deployment an ordinary commit embedded a few sections; a restart
embedded none.

## pgvector, exact scan

At about 13,000 units of 1,024 floats an exact scan takes tens of milliseconds. A dedicated
vector database would add a service, and an approximate index would trade recall for time
nobody waits for.

## Score fusion with an adaptive share, not rank fusion

Reciprocal rank fusion was measured first and lost. A question that shares no word with its
answer still gets a full lexical list of weak hits, and RRF gives those ranks the same
weight as the vector's, which drowns exactly the cases the vectors are for. Instead each
list is scaled to its own leader and mixed by score.

The lexical share follows the question. The service takes the top lexical note that matched
on its own words and computes the IDF-weighted share of the question's terms it holds: 1.0
when it holds every rare term, near 0 when it shares only common words. The share runs from
`ALPHA_LO` (0.2) at 0 to `ALPHA_HI` (0.8) at 1, quadratically. A fixed share had to choose:
high enough to keep searches for exact terms intact cost most of what the vectors add, and
the reverse.

The weights were chosen on a smaller model (e5-small) before bge-m3 was measured, so they
were not tuned on the numbers below.

Hub notes (more than 40 links: an index, a log) are damped by 0.85 on the vector side. Every
topic's words appear in them, so they win nearest-neighbour lookups by volume. The tool
uses the same threshold on its link side.

## Measured

The original deployment's retrieval evaluation, on the whole vault, through this ranking
code with bge-m3 vectors. Before is the lexical tool alone; after is hybrid at the default
weights.

| Protocol | Cases | Top 1, before and after | Top 5, before and after | MRR, before and after |
|---|---|---|---|---|
| Meaning (hand-written questions) | 104 | 25.0%, 41.3% | 49.0%, 75.0% | 0.337, 0.556 |
| of which: English question, Dutch note | 34 | 17.6%, 32.4% | 47.1%, 79.4% | 0.273, 0.527 |
| of which: no word shared with the answer | 34 | 0.0%, 17.6% | 5.9%, 44.1% | 0.021, 0.292 |
| Title | 1,241 | 74.8%, 79.6% | 95.2%, 96.9% | 0.836, 0.872 |
| Alias | 752 | 89.0%, 90.6% | 98.9%, 99.3% | 0.932, 0.944 |
| Passage (10 random body words) | 1,046 | 81.2%, 83.3% | 97.4%, 94.9% | 0.884, 0.885 |

The known cost is passage top 5, down 2.5 points: a bag of exact words is what lexical
search is best at. `vault-search --local` keeps the words-only ranking for that case. The
evaluation script and its question set are not part of this repository; they belong to
that vault.

## Memory

The service ran in a container with a 2 GiB limit, and most of `engine.py` is shaped by it.

| Part | MB |
|---|---|
| Python, the libraries, one snapshot (about 13,000 sections) | about 230 to 270 |
| A second snapshot | about 190 |
| The tokenizer (bge-m3's, 250k pieces) | about 280 |
| The onnx session | about 575 |
| One model run of 4 x 512 tokens / 8 x 512 tokens | about 165 / about 340 |
| Idle, model dropped, after many load and drop cycles | about 470 |
| Model loaded | about 1,300 |
| Peak of a sync, with searches arriving | about 1,670 to 1,800 |

What each rule in the code is for:

- **No onnxruntime CPU arena.** The arena grows in regions that double in size and never
  hands one back. With the varying batch shapes a sync feeds it, one run could leave a
  region of about 480 MB behind for good. Without it, full batches cost the same and small
  ones about 0.08 s more per section (measured on arm64).
- **`malloc_trim` after a new commit and after a search.** Each commit builds a whole
  snapshot while the old one serves, and glibc kept what dropping the old one freed, so the
  process crept up with every commit. A search runs on a worker thread with its own glibc
  arena, and the pages it freed raised the floor the next sync started from.
- **The model loaded only while used.** It is most of the loaded footprint, and loading it
  takes about 2 s. A sync's own load is dropped when the sync ends; a search keeps it for
  `EMBEDDER_IDLE_SECONDS` (900), since searches come in a row. Before this rule the model
  was held for hours a day for syncs that took seconds.
- **One model run at a time, in arrival order.** A search's run on top of a sync's run went
  past the limit twice. `threading.Lock` is not fair, so the sync could keep a waiting
  search out for a whole first embed; a ticket lock hands it out in order.
- **Runs of 4 sections.** A run's activations grow with its size at the same time per
  section, so smaller runs lower the peak and the longest a search waits behind a sync.
- **One snapshot while embedding.** A sync takes only the texts it must embed from the new
  snapshot, drops it, embeds, and builds it again for the swap.

`MALLOC_ARENA_MAX=2` and a fixed mmap threshold moved the peak by less than run-to-run noise,
so the image sets neither.

## Health

`/healthz` is for monitors that call it all day: a fixed set of keys, enum values only,
under 64 bytes, `Cache-Control: no-store`, no token. It is 503 when a hard dependency is down
(no checkout, a failed sync or index run, the database unreachable). `building`, the first
full embed, is 200 on purpose: searches are answered by words meanwhile, and a deploy should
not wait an hour for a healthy container. The size and key set are pinned in
`tests/test_surface.py`.

## Small things

- **`init: true`.** The app runs git, and git can detach its auto-maintenance after a fetch.
  That orphan goes to PID 1, which uvicorn never reaps; the original deployment collected one
  zombie per poll until Docker's init became PID 1.
- **Server-side exclusions.** `EXCLUDE_TAG_PREFIXES` and `EXCLUDE_PATH_PREFIXES` are applied
  to every search, on both lists, and excluded notes are never embedded. A hit reached
  through a wikilink from an excluded note is dropped too, since it would say what that
  note links to. A request can add exclusions, never remove the server's.
