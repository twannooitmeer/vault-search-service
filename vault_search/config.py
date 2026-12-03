"""Settings, from the environment only. Every variable is documented in .env.example.

The service refuses to start without its token, its database URL or the
vault's remote. The model defaults are the original deployment's choice
(docs/design.md); changing any of them changes every digest, so the next
sync re-embeds the whole vault under the new model and prunes the old vectors.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .embedder import ModelSpec
from .units import DEFAULT_TOOL


def split_list(value: str) -> list[str]:
    return [p.strip() for p in (value or "").split(",") if p.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", protected_namespaces=())

    # The X-Search-Token callers send (auth.py): the token itself, or sha256:<hex>.
    search_token: str = Field(..., min_length=32)
    database_url: str = Field(..., min_length=10)

    # The vault: a git remote the service clones read-only and polls.
    vault_remote: str = Field(..., min_length=1)
    vault_branch: str = "main"
    vault_path: str = "/vault/checkout"
    # A file holding a token for an HTTPS remote that needs one. Empty: none.
    vault_token_file: str = ""
    poll_seconds: int = 300

    # bin/vault-search: the pinned copy in the image (units.py has the other choices).
    vault_search_tool: str = DEFAULT_TOOL

    # Kept out of every answer, whatever the request says. Comma-separated.
    # A note with a tag starting with one of these prefixes, or a path
    # starting with one of these, is never returned and never embedded.
    exclude_tag_prefixes: str = ""
    exclude_path_prefixes: str = ""

    model_repo: str = "Xenova/bge-m3"
    model_revision: str = "4de13258303883538bd53b696b452bf8099f0858"
    model_onnx_file: str = "onnx/model_quantized.onnx"
    model_onnx_sha256: str = "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d"
    model_tokenizer_sha256: str = "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790"
    model_pooling: str = Field("cls", pattern="^(cls|mean)$")
    model_query_prefix: str = ""
    model_passage_prefix: str = ""
    model_cache: str = "/models"
    embed_threads: int = 0  # 0: onnxruntime decides
    # Drop the model after this long unused (engine.py); 0 keeps it loaded.
    embedder_idle_seconds: int = 900

    # Lexical share of the fused score (ranking.adaptive_alpha): alpha_lo for a
    # question no note holds the rare words of, alpha_hi for one a note holds all of.
    alpha_lo: float = Field(0.2, ge=0.0, le=1.0)
    alpha_hi: float = Field(0.8, ge=0.0, le=1.0)
    log_level: str = "info"

    def model_spec(self) -> ModelSpec:
        return ModelSpec(repo=self.model_repo, revision=self.model_revision,
                         onnx_file=self.model_onnx_file, onnx_sha256=self.model_onnx_sha256,
                         tokenizer_sha256=self.model_tokenizer_sha256, pooling=self.model_pooling,
                         query_prefix=self.model_query_prefix, passage_prefix=self.model_passage_prefix)
