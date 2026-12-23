"""Corpus explorer: what the scraper actually collected.

Marimo notebooks are plain Python files: they diff cleanly, ruff and pre-commit check them like any
other module, and ``uv run marimo run notebooks/explore.py`` serves one as an app. Open it for
editing with ``just nb``. Run ``just scrape`` first.
"""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from voiceify.config import Settings
    from voiceify.documents import read_documents

    return Settings, mo, read_documents


@app.cell
def _(Settings, mo, read_documents):
    path = Settings().documents_path
    documents = read_documents(path)
    mo.stop(not documents, mo.md(f"No documents in `{path}`. Run `just scrape` first."))
    mo.md(f"**{len(documents)}** documents, **{sum(len(d.text) for d in documents):,}** characters, from `{path}`.")
    return (documents,)


@app.cell
def _(documents, mo):
    by_source: dict[str, list[int]] = {}
    for document in documents:
        by_source.setdefault(document.source, []).append(len(document.text))
    mo.ui.table(
        [{"source": s, "documents": len(n), "characters": sum(n), "longest": max(n)} for s, n in by_source.items()],
        selection=None,
    )
    return


@app.cell
def _(documents, mo):
    picker = mo.ui.dropdown(
        {f"{d.source}: {(d.title or d.text)[:60]}": i for i, d in enumerate(documents)},
        value=f"{documents[0].source}: {(documents[0].title or documents[0].text)[:60]}",
        label="Document",
    )
    picker
    return (picker,)


@app.cell
def _(documents, mo, picker):
    chosen = documents[picker.value]
    mo.vstack([mo.md(f"[{chosen.link}]({chosen.link})"), mo.md(f"```\n{chosen.text}\n```")])
    return


if __name__ == "__main__":
    app.run()
