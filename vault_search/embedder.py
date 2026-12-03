"""Text to vectors, locally: onnxruntime and a tokenizer, no torch, no hosted API.

A vault holds whatever its owner writes, so nothing of it is sent to an
embedding API. The model is fetched once into the `models` volume, pinned by repository revision and
checked by SHA-256 before it is loaded; a file that does not match is
deleted and the service stays unhealthy rather than run an unknown model.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    onnx_file: str
    onnx_sha256: str
    tokenizer_sha256: str
    pooling: str = "cls"  # "cls" (bge) or "mean" (e5)
    query_prefix: str = ""
    passage_prefix: str = ""
    max_tokens: int = 512

    @property
    def model_id(self) -> str:
        return f"{self.repo}@{self.revision}/{self.onnx_file}"


class ModelFetchError(Exception):
    pass


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(spec: ModelSpec, cache_dir: str, base_url: str = "https://huggingface.co") -> str:
    """The model directory, downloaded and verified if it is not already."""
    target = os.path.join(cache_dir, spec.repo.replace("/", "--"), spec.revision)
    for name, want in ((spec.onnx_file, spec.onnx_sha256), ("tokenizer.json", spec.tokenizer_sha256)):
        path = os.path.join(target, name)
        if os.path.exists(path) and _sha256(path) == want:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = f"{base_url}/{spec.repo}/resolve/{spec.revision}/{name}"
        tmp = path + ".part"
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
        except OSError as e:
            raise ModelFetchError(f"download failed: {name}: {e}") from e
        got = _sha256(tmp)
        if got != want:
            os.remove(tmp)
            raise ModelFetchError(f"checksum mismatch for {name}")
        os.replace(tmp, path)
    return target


def quiet_onnxruntime():
    """onnxruntime with its telemetry off. Must run before the first import.

    onnxruntime 1.31 on Linux ships Microsoft's 1DS telemetry and, left alone,
    opens an HTTPS connection to Microsoft's telemetry endpoint when a
    session starts (observed in the original deployment).
    ``disable_telemetry_events()`` after the import is too late; only the
    environment switch, read at load time, stops it. The Dockerfile and the
    compose file set it too; this covers any other way the module is run."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort

    ort.disable_telemetry_events()
    return ort


class Embedder:
    def __init__(self, spec: ModelSpec, model_dir: str, threads: int = 0):
        import numpy as np  # noqa: F401  (fail here, not mid-request, if missing)
        from tokenizers import Tokenizer

        ort = quiet_onnxruntime()

        self.spec = spec
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=spec.max_tokens)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        # No CPU arena (and so no memory patterns, which live in it). The
        # arena grows in regions that double in size and never hands one
        # back; with the varying batch shapes a sync feeds it, one embed run
        # of a few dozen sections could leave a ~480 MB region behind for
        # good (docs/design.md, "Memory"). Without the arena onnxruntime mallocs and frees per run: full
        # batches cost the same, small ones ~0.08 s more per section.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(model_dir, spec.onnx_file), opts,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def _encode(self, texts: list[str], batch_size: int) -> list[list[float]]:
        import numpy as np

        # Length-sorted batches pad to similar lengths; order restored at the end.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs: dict[int, list[float]] = {}
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = self.tok.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]
            if self.spec.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                m = mask[..., None].astype(np.float32)
                pooled = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            pooled = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
            for i, v in zip(idx, pooled):
                vecs[i] = v.astype(float).tolist()
        return [vecs[i] for i in range(len(texts))]

    def passages(self, texts: list[str], batch_size: int = 8) -> list[list[float]]:
        return self._encode([self.spec.passage_prefix + t for t in texts], batch_size)

    def query(self, text: str) -> list[float]:
        return self._encode([self.spec.query_prefix + text], 1)[0]
