"""The one prompt used in training, evaluation and serving, so the model never sees a format it was not taught."""

PROMPT = """Rewrite the text below in the author's voice. Keep every fact and claim; change only the voice.

Passages the author wrote, to show their voice:
{exemplars}

Text to rewrite:
<text>
{text}
</text>

Reply with the rewritten text only."""


def build_prompt(text: str, exemplars: list[str]) -> str:
    """Wrap ``text`` with retrieved passages of the author's own writing as style exemplars."""
    shown = "\n".join(f"<passage>\n{exemplar}\n</passage>" for exemplar in exemplars) or "(none)"
    return PROMPT.format(exemplars=shown, text=text.strip())
