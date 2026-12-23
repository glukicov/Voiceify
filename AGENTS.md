# AGENTS.md

Instructions for coding agents working in this repository.

## What this is

A template pipeline that fine-tunes an open Gemma 4 model on one author's writing and serves it on
Google Cloud, scaling to zero: scrape the writing, build (neutral -> original) pairs, QLoRA fine-tune on
a self-deleting GPU VM, judge it blind, and deploy it on Cloud Run behind an IAM-checked gateway. A typed Python 3.14 CLI (`typer` + `pydantic-settings`) drives every stage.

```
src/voiceify/             the package: cli.py (typer app), config.py (APP_* settings), documents.py (Document + JSONL store)
src/voiceify/features.py  stage 2: clean_text and chunk_text (keeps emoji and line breaks; drops code and markup)
src/voiceify/rag.py       stage 3: FastEmbedder (lazy ONNX) and VectorIndex (numpy cosine, three files on disk)
src/voiceify/llm.py       Meta API client (OpenAI-compatible; never sends max_tokens: reasoning tokens count against it)
src/voiceify/pairs.py     stage 4: (neutral -> original) pairs, resumable, split by document to avoid leakage
src/voiceify/prompting.py the one prompt template shared by training, eval and serving
src/voiceify/datasets.py  stage 5: chat train/test sets with 2 retrieved exemplars (never from test docs or the pair's own doc)
src/voiceify/pipeline.py  ZenML pipeline: stages 1-5 plus the bucket upload, in order
src/voiceify/gpu.py       stage 6: boot a self-deleting L4 VM running jobs/train.py, then pull its outputs
src/voiceify/evaluate.py  stage 7: Meta judge scores and the blind A/B/C test (the author's original is the hidden control)
src/voiceify/serve.py     stage 8: FastAPI gateway (IAM or bearer key, rate limits, RAG prompt) -> private vLLM service
src/voiceify/registers.py optional: harder input styles for a named candidate dataset; candidates.py publishes it
src/voiceify/source_editor.py optional: Gemini plans, picks and repairs drafts (with occasions, quotes, promotion, emoji, lineups)
src/voiceify/store.py     generic JSONL read/append/write used by every stage
src/voiceify/scrape/      one crawler per source (medium RSS, linkedin JSON-LD, x oEmbed, github README, web) and run.py
jobs/                    train.py (runs on the GPU VM: base gens, QLoRA SFT, tuned gens, merge), vm_startup.sh, requirements
deploy/model/            vLLM image for the GPU Cloud Run service; the gateway image is the root Dockerfile
data/                    scrape_links.json (seed links), manual/ (a fictional corpus for users to replace), eval/ (probe inputs)
artifacts/               generated stage outputs (gitignored); documents.jsonl is stage 1
tests/                   pytest with neutral public URLs, a fictional corpus in tests/corpus, the real bge-small embedder and the real Meta API
docs/                    README images; architecture and request are Excalidraw: edit the .excalidraw, then re-export the .svg
notebooks/               marimo notebooks (plain .py files): explore.py (corpus), blind_test.py (vote, then reveal)
scripts/                 gcp_setup.sh (one-off cloud setup), voiceify_client.py (API client), probes, github_settings.sh
```

## Commands

Use `just` (`uv run just <recipe>` works with nothing else installed). Never call `pip` or bare
`python`; go through `uv`. `just` lists every recipe.

```bash
just check              # the CI gate: every pre-commit hook (lock, ruff, format, ty, gitleaks), then pytest + coverage
just test -k cli        # pytest, extra args passed through
just gcp-setup          # live Google Cloud project: APIs, bucket, image repo, service accounts
just github-settings    # live repo: squash merges, main ruleset, secret scanning; needs gh admin
```

Run `just check` before saying a change is done. Ask the user before `just github-settings`,
`just gcp-setup`, `just train`, `just build` or any `deploy-*` recipe: they change live systems or cost money.

## Conventions

- Python 3.14 syntax: `X | None`, PEP 695 generics, `match`, `except A, B:`. No
  `from __future__ import annotations`.
- Docstrings (Google style) explain why; avoid inline `#` comments.
- Full type hints; `ty check` passes with no new `# ty: ignore`.
- `pathlib.Path`, never `os.path`. `logging`, never `print`, in `src/`; CLI output via `typer.echo`.
- Configuration goes through `config.Settings`, never `os.environ`.
- `typer` for CLIs, `pydantic` for data, `httpx` for HTTP, `marimo` (not Jupyter) for notebooks.

## Dependencies

`uv add <pkg>` or `uv add --dev <pkg>`. Never edit `uv.lock` by hand; commit it with
`pyproject.toml`.

## Tests

- New behaviour gets a test; a bug fix gets a test that failed before the fix.
- Warnings are errors; coverage must stay at or above 30%.
- `conftest.py` runs each test in an empty temp dir with `APP_*` variables cleared; set them with
  `monkeypatch.setenv`. Test the CLI with `typer.testing.CliRunner`.
- No fakes or mocks: tests use real data, real models and real API calls. The `meta_env` fixture
  loads `META_*` from the repo-root `.env` (tests skip without a key); `web` is a real HTTP client
  and `embedder` the real bge-small model. Keep paid calls to a handful per run.
- Tests that need Google Cloud credentials are disabled in every environment.

## Git

Branch as `feature/<topic>` or `fix/<topic>`; `just github-settings` protects `main` with the ruleset in
`.github/rulesets/main.json`; a fresh fork is unprotected until someone runs it. PRs are
squash-merged, so the PR title is the commit subject: short and imperative.

## Do not

- Weaken ruff, ty or the coverage threshold to get green. Fix the code.
- Add a bare `# noqa` or `# ty: ignore`; always name the code.
- Commit secrets, `.env`, or an author's personal data.
- Hard-code a project id, bucket, person or document in `src/`; put it in `config.Settings`.
