import json
from pathlib import Path

import pytest

from risk_language_detector.boundary import digest, execute
from risk_language_detector.engine import extract


def test_leaf_block_filing_with_toc_hidden_and_nested_text():
    html = """<table><tr><td><h2>Item 1A. Risk Factors</h2></td></tr></table>
    <p><a href="#rf">Item 1A. Risk Factors</a></p>
    <ix:hidden><p>Item 1A. Risk Factors</p></ix:hidden>
    <div><span id="rf">ITEM 1A.</span> <b>Risk Factors</b></div>
    <div><p>Weather may <a href="#weather">interrupt operations</a>.</p></div>
    <div hidden><p>Hidden narrative</p></div>
    <div>Debt may become due.</div>
    <p><b>Item 1B.</b> Unresolved Staff Comments</p><p>Outside scope.</p>"""
    assert extract(html) == ["Weather may interrupt operations .", "Debt may become due."]


@pytest.mark.parametrize(
    "ending", ["", "<p>Item 1B. Unresolved Staff Comments</p><p>Item 1A. Risk Factors</p>"]
)
def test_missing_close_or_duplicate_body_rejected(ending):
    with pytest.raises(ValueError):
        extract("<p>Item 1A. Risk Factors</p><p>Evidence</p>" + ending)


def test_large_diff_fails_before_expensive_matching():
    examples = Path(__file__).resolve().parents[1] / "examples"
    request = json.loads((examples / "request.json").read_text())
    policy = json.loads((examples / "policy.json").read_text())
    for record, word in zip(request["records"], ("earlier", "later"), strict=True):
        record["payload"]["html"] = (
            "<h2>Item 1A</h2>" + (("<p>" + (word + " ") * 480 + "</p>") * 10) + "<h2>Item 2</h2>"
        )
        record["payload_sha256"] = digest(record["payload"])
    with pytest.raises(ValueError, match="comparison budget"):
        execute(request, policy, policy["principal"])
