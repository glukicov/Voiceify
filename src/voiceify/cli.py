"""Command-line entry point."""

import logging
from pathlib import Path
from typing import Annotated

import httpx
import typer

from voiceify import __version__
from voiceify.candidates import publish_candidate
from voiceify.config import Settings
from voiceify.datasets import Example, build_examples, write_examples
from voiceify.documents import read_documents
from voiceify.evaluate import build_blind, judge, load_candidates, summarise, write_blind
from voiceify.features import Chunk, build_chunks
from voiceify.gpu import pull_run, submit_training
from voiceify.llm import ConfigurationError, build_chat_client
from voiceify.pairs import Pair, generate_pairs
from voiceify.rag import Embedder, FastEmbedder, VectorIndex
from voiceify.registers import prepare_register_dataset
from voiceify.scrape.manual import load_manual
from voiceify.scrape.run import SeedLinks, scrape_links
from voiceify.store import read_jsonl, write_jsonl

app = typer.Typer(help="Rewrite text in an author's voice: scrape, featurise, fine-tune, serve.", no_args_is_help=True)
log = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30
PREVIEW_CHARS = 160


def _show_version(value: bool) -> None:
    """Print the installed version and exit when ``--version`` is passed."""
    if value:
        typer.echo(__version__)
        raise typer.Exit


def _cloud_settings() -> Settings:
    """Settings for a command that touches Google Cloud; exits with the fix when the project or bucket is not set."""
    settings = Settings()
    try:
        settings.require_cloud()
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    return settings


def build_client(user_agent: str) -> httpx.Client:
    """Create the HTTP client shared by every crawler in a run."""
    return httpx.Client(headers={"User-Agent": user_agent}, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True)


def build_embedder(model_name: str) -> Embedder:
    """Create the embedder; a function so tests can swap in one that needs no model download."""
    return FastEmbedder(model_name)


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", "-V", callback=_show_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    """Configure logging from settings before any command runs."""
    logging.basicConfig(level=Settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


@app.command()
def scrape(
    links: Annotated[Path | None, typer.Option(help="Seed file; defaults to APP_SEED_LINKS.")] = None,
) -> None:
    """Stage 1: scrape the seed links into the document store, skipping links already stored."""
    settings = Settings()
    seed = SeedLinks.load(links or settings.seed_links)
    with build_client(settings.user_agent) as client:
        manual = load_manual(settings.manual_dir, seed.user_full_name)
        report = scrape_links(seed.flat, client, seed.user_full_name, settings.documents_path, manual)
    typer.echo(f"scraped {len(report.scraped)}, skipped {len(report.skipped)}, failed {len(report.failed)}")
    for link, reason in report.failed.items():
        typer.echo(f"  FAILED {link}: {reason}", err=True)
    typer.echo(f"documents: {settings.documents_path}")


@app.command()
def features() -> None:
    """Stage 2: clean the documents and cut them into chunks (rebuilt from scratch each run)."""
    settings = Settings()
    documents = read_documents(settings.documents_path)
    if not documents:
        typer.echo(f"no documents in {settings.documents_path}; run `scrape` first", err=True)
        raise typer.Exit(1)
    chunks = build_chunks(documents, settings.chunk_min_chars, settings.chunk_max_chars)
    write_jsonl(settings.chunks_path, chunks)
    sizes = sorted(len(chunk.text) for chunk in chunks)
    typer.echo(f"{len(documents)} documents -> {len(chunks)} chunks (chars: min {sizes[0]}, max {sizes[-1]})")
    typer.echo(f"chunks: {settings.chunks_path}")


@app.command()
def index() -> None:
    """Stage 3: embed the chunks and save the retrieval index (downloads the embedding model on first use)."""
    settings = Settings()
    chunks = read_jsonl(settings.chunks_path, Chunk)
    if not chunks:
        typer.echo(f"no chunks in {settings.chunks_path}; run `features` first", err=True)
        raise typer.Exit(1)
    built = VectorIndex.build(chunks, build_embedder(settings.embedding_model), settings.embedding_model)
    built.save(settings.index_dir)
    typer.echo(f"indexed {len(chunks)} chunks, {built.vectors.shape[1]} dims, model {built.model_name}")
    typer.echo(f"index: {settings.index_dir}")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Text to find similar passages for.")],
    k: Annotated[int, typer.Option("-k", help="How many passages to return.")] = 3,
) -> None:
    """Show the passages of the author's writing closest to QUERY."""
    settings = Settings()
    loaded = VectorIndex.load(settings.index_dir)
    query_vector = build_embedder(loaded.model_name).embed_query(query)
    for chunk, score in loaded.search(query_vector, k):
        preview = chunk.text[:PREVIEW_CHARS].replace("\n", " ")
        typer.echo(f"{score:.3f}  [{chunk.source}] {chunk.title or chunk.link}\n       {preview}")


@app.command()
def pairs(
    limit: Annotated[int | None, typer.Option(help="Only use the first N chunks; for a cheap smoke test.")] = None,
) -> None:
    """Stage 4: have the Meta API neutralise each chunk, writing (neutral -> original) pairs. Resumable."""
    settings = Settings()
    chunks = read_jsonl(settings.chunks_path, Chunk)[:limit]
    if not chunks:
        typer.echo(f"no chunks in {settings.chunks_path}; run `features` first", err=True)
        raise typer.Exit(1)
    try:
        client = build_chat_client(settings)
    except ConfigurationError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    try:
        report = generate_pairs(chunks, client, settings.pairs_path, settings.test_fraction)
    finally:
        client.close()
    typer.echo(
        f"generated {report.generated}, skipped {report.skipped}, rejected {report.rejected}, failed {report.failed}"
    )
    typer.echo(f"pairs: {settings.pairs_path}")


@app.command()
def datasets() -> None:
    """Stage 5: build chat-format train/test sets whose prompts carry retrieved style exemplars."""
    settings = Settings()
    pairs = read_jsonl(settings.pairs_path, Pair)
    if not pairs:
        typer.echo(f"no pairs in {settings.pairs_path}; run `pairs` first", err=True)
        raise typer.Exit(1)
    loaded = VectorIndex.load(settings.index_dir)
    examples = build_examples(pairs, loaded, build_embedder(loaded.model_name))
    write_examples(examples, settings.datasets_dir)
    typer.echo(f"train {len(examples['train'])}, test {len(examples['test'])} examples -> {settings.datasets_dir}")


@app.command()
def register_datasets(
    directory: Annotated[
        Path, typer.Argument(help="Separate candidate directory for augmentation, datasets and index.")
    ],
    documents: Annotated[
        Path | None, typer.Option(exists=True, help="Additional author documents, in the documents.jsonl format.")
    ] = None,
    probes: Annotated[Path | None, typer.Option(exists=True, help="Cases for post-training generation only.")] = None,
    normalise_dashes: Annotated[
        bool, typer.Option(help="Add AI-slop inputs and strip typeset em dashes from targets and exemplars.")
    ] = False,
) -> None:
    """Build a candidate dataset using genuine targets and varied informal source registers."""
    counts = prepare_register_dataset(Settings(), directory, documents, probes, normalise_dashes=normalise_dashes)
    typer.echo(f"train {counts['train']}, test {counts['test']} examples -> {directory / 'datasets'}")


@app.command("publish-candidate")
def publish(
    name: Annotated[str, typer.Argument(help="Immutable candidate name under artifacts/candidates.")],
    sources: Annotated[
        Path | None, typer.Option(exists=True, help="Source documents to fingerprint; defaults to the document store.")
    ] = None,
    probes: Annotated[Path | None, typer.Option()] = Path("data/eval/register_transfer.jsonl"),
) -> None:
    """Freeze the verified training, held-out and probe files alongside the training-only retrieval index."""
    settings = _cloud_settings()
    typer.echo(publish_candidate(settings, name, sources or settings.documents_path, probes))


@app.command()
def train(
    model: Annotated[str, typer.Option(help="Hugging Face model id to fine-tune.")],
    limit: Annotated[int, typer.Option(help="Use only N examples and skip the merge: a cheap smoke run.")] = 0,
    epochs: Annotated[float, typer.Option(help="Training epochs over the train split.")] = 2,
    candidate: Annotated[str | None, typer.Option(help="Named dataset under candidates/<name>/datasets.")] = None,
    preference_from: Annotated[
        str | None, typer.Option(help="Continue a completed candidate SFT timestamp with DPO.")
    ] = None,
) -> None:
    """Stage 6: boot a self-deleting L4 VM that generates, fine-tunes, generates again and merges one model."""
    typer.echo(
        submit_training(_cloud_settings(), model, limit, epochs, candidate=candidate, preference_from=preference_from)
    )


@app.command()
def pull(
    model: Annotated[str, typer.Option(help="Hugging Face model id whose run to download.")],
    smoke: Annotated[bool, typer.Option(help="Pull the smoke run rather than the real one.")] = False,
    candidate: Annotated[str | None, typer.Option(help="Named candidate to download.")] = None,
    preference: Annotated[bool, typer.Option(help="Download the preference-tuned continuation.")] = False,
) -> None:
    """Download one run's generations and training metrics into the runs directory."""
    typer.echo(pull_run(_cloud_settings(), model, smoke, candidate=candidate, preference=preference))


def _test_examples(settings: Settings) -> list[Example]:
    """The held-out examples every candidate rewrote; exits with a hint if stage 5 has not run."""
    examples = read_jsonl(settings.datasets_dir / "test_examples.jsonl", Example)
    if not examples:
        typer.echo(f"no test examples in {settings.datasets_dir}; run `datasets` first", err=True)
        raise typer.Exit(1)
    return examples


@app.command(name="judge")
def judge_command() -> None:
    """Stage 7a: have the Meta judge model score every pulled run, plus the originals as the control."""
    settings = Settings()
    examples = _test_examples(settings)
    candidates = load_candidates(examples, settings.runs_dir)
    try:
        client = build_chat_client(settings)
    except ConfigurationError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    try:
        judged = judge(examples, candidates, client, model=settings.meta_judge_model_id)
    finally:
        client.close()
    write_jsonl(settings.eval_dir / "judged.jsonl", judged)
    scores = summarise(judged)
    write_jsonl(settings.eval_dir / "scores.jsonl", scores)
    for score in scores:
        typer.echo(
            f"{score.candidate:32} voice {score.voice:.2f}  meaning {score.meaning:.2f}  "
            f"({score.graded} graded, {score.failed} failed)"
        )


@app.command()
def blind(seed: Annotated[int, typer.Option(help="Shuffle seed; change it for a fresh sheet.")] = 0) -> None:
    """Stage 7b: write the blind A/B/C test (one item per passage) and its separate answer key."""
    settings = Settings()
    examples = _test_examples(settings)
    items, key = build_blind(examples, load_candidates(examples, settings.runs_dir), seed)
    write_blind(items, key, settings.eval_dir)
    typer.echo(f"{len(items)} items -> {settings.eval_dir / 'blind.jsonl'}; vote with `just vote`")


@app.command(name="pipeline")
def pipeline_command() -> None:
    """Run every data stage as one ZenML pipeline, ending with the bucket upload."""
    from voiceify.pipeline import data_pipeline

    _cloud_settings()
    data_pipeline()
