"""The data stages as one ZenML pipeline: scrape -> features -> index -> pairs -> datasets -> upload.

Each step passes a small summary to the next, which is what makes ZenML run them in order (it builds
the graph from data dependencies, not from the order they are written in). Steps reuse the same
library functions as the CLI, so ``just pipeline`` and the stage-by-stage recipes cannot drift apart.

GPU training is deliberately not a step: a new project gets one L4 at best, a run takes most of an hour,
and its outputs are judged by a human. ``just train``, ``just judge`` and ``just vote`` follow this.
Run with ``just pipeline``; browse past runs with ``uv run zenml login --local``.
"""

from pathlib import Path

import httpx
from google.cloud import storage
from pydantic import BaseModel
from zenml import pipeline, step

from voiceify.config import Settings
from voiceify.datasets import build_examples, write_examples
from voiceify.documents import read_documents
from voiceify.features import Chunk, build_chunks
from voiceify.llm import build_chat_client
from voiceify.pairs import Pair, PairReport, generate_pairs
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.scrape.manual import load_manual
from voiceify.scrape.run import ScrapeReport, SeedLinks, scrape_links
from voiceify.store import read_jsonl, write_jsonl

REQUEST_TIMEOUT_SECONDS = 30


class Counts(BaseModel):
    """How many items a stage produced: the artifact ZenML tracks between steps."""

    items: int


@step(enable_cache=False)
def scrape_step() -> ScrapeReport:
    """Scrape new seed links; never cached, because the web changes even when the seed file does not."""
    settings = Settings()
    seed = SeedLinks.load(settings.seed_links)
    headers = {"User-Agent": settings.user_agent}
    with httpx.Client(headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True) as client:
        manual = load_manual(settings.manual_dir, seed.user_full_name)
        return scrape_links(seed.flat, client, seed.user_full_name, settings.documents_path, manual)


@step(enable_cache=False)
def features_step(scraped: ScrapeReport) -> Counts:
    """Clean and chunk every stored document."""
    settings = Settings()
    chunks = build_chunks(read_documents(settings.documents_path), settings.chunk_min_chars, settings.chunk_max_chars)
    write_jsonl(settings.chunks_path, chunks)
    return Counts(items=len(chunks))


@step(enable_cache=False)
def index_step(chunked: Counts) -> Counts:
    """Embed the chunks into the retrieval index."""
    settings = Settings()
    chunks = read_jsonl(settings.chunks_path, Chunk)
    VectorIndex.build(chunks, FastEmbedder(settings.embedding_model), settings.embedding_model).save(settings.index_dir)
    return Counts(items=len(chunks))


@step(enable_cache=False)
def pairs_step(indexed: Counts) -> PairReport:
    """Neutralise new or changed chunks with the Meta API; finished pairs are reused, not re-bought."""
    settings = Settings()
    client = build_chat_client(settings)
    try:
        return generate_pairs(
            read_jsonl(settings.chunks_path, Chunk), client, settings.pairs_path, settings.test_fraction
        )
    finally:
        client.close()


@step(enable_cache=False)
def datasets_step(paired: PairReport) -> Counts:
    """Build the train/test chat sets with retrieved exemplars."""
    settings = Settings()
    index = VectorIndex.load(settings.index_dir)
    examples = build_examples(read_jsonl(settings.pairs_path, Pair), index, FastEmbedder(index.model_name))
    write_examples(examples, settings.datasets_dir)
    return Counts(items=sum(len(items) for items in examples.values()))


def upload_tree(settings: Settings, local: Path, prefix: str) -> int:
    """Copy every file under ``local`` to ``gs://bucket/prefix/``; returns how many were copied."""
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    files = [path for path in sorted(local.rglob("*")) if path.is_file()]
    for path in files:
        bucket.blob(f"{prefix}/{path.relative_to(local).as_posix()}").upload_from_filename(path)
    return len(files)


@step(enable_cache=False)
def upload_step(built: Counts) -> Counts:
    """Publish the datasets for the GPU job, and the index and editor demonstrations for the gateway."""
    settings = Settings()
    copied = upload_tree(settings, settings.datasets_dir, "datasets")
    copied += upload_tree(settings, settings.datasets_dir, "serving/datasets")
    copied += upload_tree(settings, settings.index_dir, "serving/index")
    return Counts(items=copied)


@pipeline(enable_cache=False)
def data_pipeline() -> None:
    """Every data stage, in order, ending with the files the GPU job and the gateway read from the bucket."""
    upload_step(datasets_step(pairs_step(index_step(features_step(scrape_step())))))
