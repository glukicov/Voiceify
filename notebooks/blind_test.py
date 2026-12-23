"""Blind test: which rewrite sounds most like the author?

Each item shows a neutral passage and anonymous rewrites in shuffled positions: every model before and
after fine-tuning, plus the author's real original hidden among them. Pick the one that sounds most like you.
The answer key stays unopened until you save your votes and tick "reveal". Run ``just blind`` first,
then ``just vote`` to open this as an app.
"""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from collections import Counter

    import marimo as mo

    from voiceify.config import Settings
    from voiceify.evaluate import BlindItem, Score
    from voiceify.store import read_jsonl

    return BlindItem, Counter, Score, Settings, json, mo, read_jsonl


@app.cell
def _(BlindItem, Settings, mo, read_jsonl):
    eval_dir = Settings().eval_dir
    items = read_jsonl(eval_dir / "blind.jsonl", BlindItem)
    mo.stop(not items, mo.md(f"No blind test in `{eval_dir}`. Run `just blind` first."))
    votes_path = eval_dir / "votes.json"
    choices = mo.ui.array(
        [mo.ui.radio(options=list(item.options), inline=True, label="Most like me:") for item in items]
    )
    mo.md(
        f"**{len(items)}** items, **{len(items[0].options)}** anonymous options each. Positions are shuffled per item."
    )
    return choices, eval_dir, items, votes_path


@app.cell
def _(choices, items, mo):
    def card(letter: str, text: str) -> object:
        return mo.vstack([mo.md(f"### {letter}"), mo.md(text)]).style(
            {"border": "1px solid #8884", "border-radius": "8px", "padding": "12px", "min-width": "0"}
        )

    sections = []
    for number, (item, choice) in enumerate(zip(items, choices, strict=True), start=1):
        sections.append(
            mo.vstack(
                [
                    mo.md(f"## {number}. Neutral input"),
                    mo.md(f"> {item.neutral.replace(chr(10), chr(10) + '> ')}"),
                    mo.hstack(
                        [card(letter, text) for letter, text in item.options.items()], widths="equal", align="start"
                    ),
                    choice,
                ]
            )
        )
    mo.vstack(sections, gap=3)
    return


@app.cell
def _(choices, mo):
    save = mo.ui.run_button(label="Save votes")
    reveal = mo.ui.checkbox(label="Reveal which option was which")
    answered = sum(value is not None for value in choices.value)
    mo.hstack([mo.md(f"Answered **{answered}/{len(choices.value)}**"), save, reveal], justify="start")
    return reveal, save


@app.cell
def _(choices, items, json, mo, save, votes_path):
    mo.stop(not save.value)
    votes = {item.id: value for item, value in zip(items, choices.value, strict=True) if value is not None}
    votes_path.write_text(json.dumps(votes, indent=2))
    mo.md(f"Saved {len(votes)} votes to `{votes_path}`.")
    return


@app.cell
def _(Counter, Score, eval_dir, json, mo, read_jsonl, reveal, votes_path):
    mo.stop(not reveal.value)
    mo.stop(not votes_path.exists(), mo.md("Save your votes before revealing."))
    key = json.loads((eval_dir / "blind_key.json").read_text())
    saved = json.loads(votes_path.read_text())
    wins = Counter(key[item_id][letter] for item_id, letter in saved.items())
    candidates = sorted({name for letters in key.values() for name in letters.values()})
    judge = {score.candidate: score for score in read_jsonl(eval_dir / "scores.jsonl", Score)}
    rows = [
        {
            "candidate": name,
            "your votes": wins.get(name, 0),
            "judge voice": round(judge[name].voice, 2) if name in judge else None,
            "judge meaning": round(judge[name].meaning, 2) if name in judge else None,
        }
        for name in candidates
    ]
    mo.vstack(
        [
            mo.md("## Reveal"),
            mo.ui.table(sorted(rows, key=lambda row: -row["your votes"]), selection=None),
            mo.md("Per item, what each letter was:"),
            mo.ui.table([{"item": item_id, **letters} for item_id, letters in key.items()], selection=None),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
