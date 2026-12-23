from pathlib import Path

import numpy as np
import pytest

from voiceify.features import Chunk
from voiceify.rag import FastEmbedder, VectorIndex


def chunk(index: int, text: str, link: str) -> Chunk:
    return Chunk(id=f"c{index}", link=link, source="web", index=index, text=text)


CHUNKS = [
    chunk(0, "Exam strategy for the amateur radio licence", "https://a.test/radio"),
    chunk(1, "Cycling around the reservoir on a bike ride", "https://a.test/bike"),
    chunk(2, "Setting up a personal GPU server with Ubuntu", "https://a.test/gpu"),
]


@pytest.fixture(scope="module")
def index(embedder: FastEmbedder) -> VectorIndex:
    return VectorIndex.build(CHUNKS, embedder, embedder.model_name)


def test_search_ranks_the_relevant_chunk_first(index: VectorIndex, embedder: FastEmbedder) -> None:
    hits = index.search(embedder.embed_query("how do I pass the radio exam?"), k=2)
    assert hits[0][0].id == "c0"
    assert hits[0][1] > hits[1][1]
    assert len(hits) == 2


def test_excluded_links_are_never_returned(index: VectorIndex, embedder: FastEmbedder) -> None:
    hits = index.search(embedder.embed_query("radio exam"), k=3, exclude_links=frozenset({"https://a.test/radio"}))
    assert "c0" not in {c.id for c, _ in hits}
    assert len(hits) == 2


def test_save_and_load_round_trip(index: VectorIndex, embedder: FastEmbedder) -> None:
    directory = Path("artifacts/index")
    index.save(directory)
    loaded = VectorIndex.load(directory)
    assert loaded.chunks == index.chunks
    assert loaded.model_name == embedder.model_name
    assert np.array_equal(loaded.vectors, index.vectors)
    assert loaded.search(embedder.embed_query("graphics card machine for deep learning"), 1)[0][0].id == "c2"


def test_chunk_and_vector_counts_must_match() -> None:
    with pytest.raises(ValueError, match="3 chunks but 2 vectors"):
        VectorIndex(CHUNKS, np.zeros((2, 4), dtype=np.float32), "m")


def test_fast_embedder_is_lazy_and_returns_unit_vectors(embedder: FastEmbedder) -> None:
    fresh = FastEmbedder(embedder.model_name)
    assert fresh._model is None
    documents = fresh.embed_documents(["a short passage", "another one"])
    query = fresh.embed_query("a query")
    assert fresh._model is not None
    assert documents.shape == (2, 384)
    assert query.shape == (1, 384)
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(query), 1.0, atol=1e-5)
