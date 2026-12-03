"""vault-search's HTTP surface: /search, /reindex, /healthz.

The answer to /search has ``bin/vault-search --json``'s shape, so the command
line tool prints it with the code it already has.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .auth import token_ok
from .checkout import Checkout
from .config import Settings, split_list
from .embedder import Embedder, fetch
from .engine import Engine, NotReady, Query
from .health import HEADERS as HEALTH_HEADERS
from .health import QuietHealth, health_body
from .store import PgStore

settings = Settings()
logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vault-search")

# A monitor and the Docker healthcheck call /healthz all day.
logging.getLogger("uvicorn.access").addFilter(QuietHealth())

spec = settings.model_spec()
checkout = Checkout(settings.vault_path, settings.vault_remote, settings.vault_branch,
                    settings.vault_token_file)


def _embedder():
    return Embedder(spec, fetch(spec, settings.model_cache), settings.embed_threads)


engine = Engine(checkout, PgStore(settings.database_url), _embedder, spec.model_id,
                settings.alpha_lo, settings.alpha_hi, settings.embedder_idle_seconds,
                tool=settings.vault_search_tool,
                exclude_tag_prefixes=split_list(settings.exclude_tag_prefixes),
                exclude_path_prefixes=split_list(settings.exclude_path_prefixes))


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=engine.run_forever, args=(settings.poll_seconds,), daemon=True).start()
    yield


app = FastAPI(title="vault-search", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
NO_STORE = {"Cache-Control": "no-store"}


def _verify(x_search_token: str | None = Header(default=None, alias="X-Search-Token")) -> None:
    if not token_ok(x_search_token, settings.search_token):
        raise HTTPException(status_code=401, detail="bad token")


@app.get("/healthz")
def healthz():
    code, body = health_body(checkout.state(), engine.index_state())
    return JSONResponse(body, status_code=code, headers=HEALTH_HEADERS)


class SearchIn(BaseModel):
    # Long enough for an article excerpt: "which notes relate to this?"
    query: str = Field("", max_length=8000)
    limit: int = Field(12, ge=1, le=50)
    mode: str = Field("hybrid", pattern="^(hybrid|lexical|vector)$")
    scope: str | None = Field(None, pattern="^(wiki|raw|periodic|templates|other)$")
    tag: list[str] = Field(default_factory=list, max_length=10)
    type: str | None = Field(None, max_length=40)
    status: str | None = Field(None, max_length=40)
    path: str | None = Field(None, max_length=300)
    since: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    no_links: bool = False
    # Added to the server's own EXCLUDE_TAG_PREFIXES, never instead of them.
    exclude_tag_prefixes: list[str] = Field(default_factory=list, max_length=10)


@app.post("/search", dependencies=[Depends(_verify)])
def post_search(body: SearchIn):
    try:
        out = engine.search(Query(**body.model_dump()))
    except NotReady:
        raise HTTPException(status_code=503, detail="index not ready") from None
    return JSONResponse(out, headers=NO_STORE)


@app.post("/reindex", dependencies=[Depends(_verify)], status_code=202)
def post_reindex():
    """Sync now instead of at the next poll (for example from a git push hook)."""
    engine.wake.set()
    return {"queued": True}
