from pathlib import Path

import pytest
from scripts.probe_gateway import capture


def test_capture_validates_destination_and_cases_before_loading_credentials(tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    report = tmp_path / "result.jsonl"
    with pytest.raises(ValueError, match="distinct case IDs"):
        capture("https://sample.run.app", "tuned", report, cases)
    cases.write_text('{"id":"one","input":"The test message."}\n')
    with pytest.raises(ValueError, match="HTTPS origin"):
        capture("http://sample.run.app", "tuned", report, cases)
    report.write_text("previous release")
    with pytest.raises(ValueError, match="fresh output"):
        capture("https://sample.run.app", "tuned", report, cases)
    assert report.read_text() == "previous release"
