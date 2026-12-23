from voiceify.prompting import build_prompt


def test_exemplars_are_wrapped_and_the_text_is_stripped() -> None:
    prompt = build_prompt("  Plain text to rewrite.\n", ["First passage 😅", "Second passage"])
    assert "<passage>\nFirst passage 😅\n</passage>\n<passage>\nSecond passage\n</passage>" in prompt
    assert "<text>\nPlain text to rewrite.\n</text>" in prompt
    assert prompt.startswith("Rewrite the text below in the author's voice.")
    assert prompt.endswith("Reply with the rewritten text only.")


def test_no_exemplars_is_said_explicitly() -> None:
    prompt = build_prompt("x", [])
    assert "(none)" in prompt
    assert "<passage>" not in prompt
