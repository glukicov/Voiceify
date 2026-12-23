from jobs.preferences import build_preferences, factual_negative

from voiceify.datasets import Example
from voiceify.documents import Document
from voiceify.features import clean_text
from voiceify.prompting import build_prompt


def test_rough_echo_and_clear_preservation_share_only_an_authentic_target(sample_documents: list[Document]) -> None:
    doc = next(row for row in sample_documents if row.link.endswith("meetup-notes"))
    target = clean_text(doc.text)
    source = "repair night thurs 7 library upstairs yeah bring ur busted stuff no skills needed just rock up"
    rough = Example(
        id="chat", style="chat", link=doc.link, neutral=source, target=target, prompt=build_prompt(source, [])
    )
    clean = rough.model_copy(update={"style": "notes", "id": "clean"})
    pairs = build_preferences([e.model_dump() for e in (rough, clean)])
    assert pairs[0]["rejected"] == source + "."
    assert pairs[0]["chosen"] == target
    assert all(r["link"] == doc.link for r in pairs)
    assert all(r["chosen"] == target for r in pairs)


def test_factual_negatives_and_controls_preserve_source_provenance_and_change_a_fact() -> None:
    target = "The reservoir level was measured at 12 metres on Friday. Kim and Jo checked the reading."
    assert factual_negative(target, target) == (target.replace("12", "13"), "changed_number")
    plain = "levels read 12m friday. kim n jo double checked it"
    row = Example(
        id="notes", style="notes", link="survey", neutral=plain, target=target, prompt=build_prompt(plain, [])
    )
    (control,) = build_preferences([row.model_dump()])
    assert control["register"] == "clear"
    assert control["chosen"] == target
    assert control["rejected"] == target.replace("12", "13")
    assert control["prompt"] == build_prompt(target, [])
    assert factual_negative("A quick check.", "A quick check.") is None
