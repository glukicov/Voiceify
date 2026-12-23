"""Stage 3: embed chunks and retrieve the ones closest to a query.

With ~100 chunks an exact cosine search over a normalised numpy matrix is faster to build, easier to
ship (two files) and more accurate than a vector database, and there is no server to scale to zero.
Swap this module for Qdrant if the corpus ever outgrows memory.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from voiceify.features import Chunk
from voiceify.store import read_jsonl, write_jsonl

if TYPE_CHECKING:
    from fastembed import TextEmbedding

type Vectors = NDArray[np.float32]

CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.npy"
META_FILE = "meta.json"


class Embedder(Protocol):
    """Turns text into L2-normalised vectors; documents and queries may be embedded differently."""

    def embed_documents(self, texts: list[str]) -> Vectors:
        """Embed passages to be retrieved."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """Embed a search query as a ``(1, dim)`` array."""
        ...


class FastEmbedder:
    """ONNX embeddings via ``fastembed``, loaded on first use so importing this module costs nothing."""

    def __init__(self, model_name: str) -> None:
        """Remember the model; nothing is downloaded or loaded yet."""
        self.model_name = model_name
        self._model: TextEmbedding | None = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @staticmethod
    def _normalise(vectors: list[NDArray[np.float32]]) -> Vectors:
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def embed_documents(self, texts: list[str]) -> Vectors:
        """Embed passages with the model's document mode."""
        return self._normalise(list(self._load().passage_embed(texts)))

    def embed_query(self, text: str) -> Vectors:
        """Embed a query with the model's query mode (some models prepend an instruction)."""
        return self._normalise(list(self._load().query_embed([text])))


class VectorIndex:
    """Chunks plus their vectors, searchable by cosine similarity and persistable as three small files."""

    def __init__(self, chunks: list[Chunk], vectors: Vectors, model_name: str) -> None:
        """Pair chunks with vectors; the counts must match because row ``i`` embeds chunk ``i``."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = vectors
        self.model_name = model_name

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, model_name: str) -> VectorIndex:
        """Embed every chunk and index them."""
        return cls(chunks, embedder.embed_documents([chunk.text for chunk in chunks]), model_name)

    def search(
        self, query: Vectors, k: int = 3, exclude_links: frozenset[str] = frozenset()
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` most similar chunks, best first, skipping chunks from ``exclude_links``.

        Exclusion exists so evaluation can retrieve style exemplars without ever showing the model
        the passage it is being asked to reproduce.
        """
        scores = (self.vectors @ query.reshape(-1)).tolist()
        ranked = sorted(zip(self.chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [(chunk, score) for chunk, score in ranked if chunk.link not in exclude_links][:k]

    def save(self, directory: Path) -> None:
        """Write chunks, vectors and the model name; the name guards against querying with a different model."""
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / CHUNKS_FILE, self.chunks)
        np.save(directory / VECTORS_FILE, self.vectors)
        (directory / META_FILE).write_text(json.dumps({"model_name": self.model_name, "dim": self.vectors.shape[1]}))

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        """Read an index written by ``save``."""
        meta = json.loads((directory / META_FILE).read_text())
        return cls(read_jsonl(directory / CHUNKS_FILE, Chunk), np.load(directory / VECTORS_FILE), meta["model_name"])
