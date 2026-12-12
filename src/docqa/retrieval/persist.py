"""Save the BM25 index and the LSA embedding matrix to disk and load them on the next start.

Each component lives in its own `.npz` file in one directory (`bm25.npz`, `dense-lsa.npz`),
written with `allow_pickle=False` so loading one never runs code. Every file stores a
fingerprint: a SHA-256 over the chunks (ids, titles, sections, text), the build parameters
(BM25's k1 and b, the LSA dimension), a format version, and the source of the modules that
tokenize and build the index. If any of those differ from what the caller has now, the file
is stale, so the component is rebuilt and the file overwritten. A missing or unreadable file
is rebuilt the same way.

The chunks themselves are not stored. The caller loads and chunks the corpus as usual (that
part is cheap), and the fingerprint is computed from those chunks, which is how an edited,
added or removed document invalidates the index.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Literal

import numpy as np
import numpy.typing as npt

from docqa import __version__
from docqa import text as text_module
from docqa.models import Chunk
from docqa.retrieval import bm25 as bm25_module
from docqa.retrieval import dense as dense_module
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.dense import DenseRetriever, LsaEmbedder

# Bump when the file layout changes.
FORMAT_VERSION = 1

Status = Literal["loaded", "built"]
Arrays = Mapping[str, npt.NDArray[np.generic]]


def _source_digest(*modules: ModuleType) -> str:
    """Hash the source of the modules that decide what goes into an index.

    A change to the tokenizer or a scoring constant then invalidates stored files without
    anyone remembering to bump a version. Without source files (a bytecode-only install) the
    package version stands in.
    """
    digest = hashlib.sha256()
    for module in modules:
        try:
            digest.update(Path(str(module.__file__)).read_bytes())
        except OSError:
            digest.update(f"{module.__name__}=={__version__}".encode())
    return digest.hexdigest()


def fingerprint(chunks: Sequence[Chunk], component: str, params: Mapping[str, object]) -> str:
    """A SHA-256 that changes when the chunks, the parameters or the indexing code change."""
    modules = {"bm25": (text_module, bm25_module), "dense-lsa": (text_module, dense_module)}
    digest = hashlib.sha256()
    header = {
        "format": FORMAT_VERSION,
        "component": component,
        "params": dict(params),
        "code": _source_digest(*modules.get(component, (text_module,))),
    }
    digest.update(json.dumps(header, sort_keys=True).encode())
    for c in chunks:
        record = [c.id, c.doc_id, c.title, c.section, c.text]
        digest.update(json.dumps(record, ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class IndexStore:
    """Loads index components from `directory`, building and saving any that are stale.

    `events` records what happened to each component, in order, for the CLI to report.
    """

    directory: Path
    events: list[tuple[str, Status]] = field(default_factory=list)

    def path(self, component: str) -> Path:
        return self.directory / f"{component}.npz"

    def bm25(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> BM25Retriever:
        key = fingerprint(chunks, "bm25", {"k1": k1, "b": b})
        stored = self._load("bm25", key)
        if stored is not None:
            try:
                retriever = BM25Retriever.from_arrays(chunks, stored, k1=k1, b=b)
            except (KeyError, ValueError, IndexError, TypeError):
                pass
            else:
                self.events.append(("bm25", "loaded"))
                return retriever
        retriever = BM25Retriever(chunks, k1=k1, b=b)
        self._save("bm25", key, retriever.to_arrays())
        self.events.append(("bm25", "built"))
        return retriever

    def dense(self, chunks: Sequence[Chunk], *, lsa_dim: int = 96) -> DenseRetriever:
        key = fingerprint(chunks, "dense-lsa", {"dim": lsa_dim})
        stored = self._load("dense-lsa", key)
        if stored is not None:
            try:
                embedder = LsaEmbedder.from_arrays(stored, dim=lsa_dim)
                matrix = np.asarray(stored["matrix"], dtype=np.float64)
                if matrix.ndim != 2 or matrix.shape[1] != embedder.width:
                    raise ValueError("stored embedding matrix does not match the LSA components")
                retriever = DenseRetriever(chunks, embedder, matrix=matrix)
            except (KeyError, ValueError, TypeError):
                pass
            else:
                self.events.append(("dense-lsa", "loaded"))
                return retriever
        fresh = LsaEmbedder(dim=lsa_dim)
        retriever = DenseRetriever(chunks, fresh)
        arrays = {**fresh.to_arrays(), "matrix": retriever.matrix}
        self._save("dense-lsa", key, arrays)
        self.events.append(("dense-lsa", "built"))
        return retriever

    def _load(self, component: str, key: str) -> dict[str, npt.NDArray[np.generic]] | None:
        """The stored arrays if the file exists, reads cleanly and matches `key`."""
        path = self.path(component)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["fingerprint"]) != key:
                    return None
                return {name: data[name] for name in data.files if name != "fingerprint"}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def _save(self, component: str, key: str, arrays: Arrays) -> None:
        """Write to a temporary file and rename it, so a reader never sees half a file."""
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=f".{component}-", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, allow_pickle=False, fingerprint=np.array(key), **arrays)
            os.chmod(tmp, 0o644)  # mkstemp creates 0600; the index holds nothing secret
            os.replace(tmp, self.path(component))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
