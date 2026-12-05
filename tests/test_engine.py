from datetime import UTC, datetime

import pytest

from av_risk_10k_risk_language_detector.boundary import digest, execute


def calculate(sample, policy):
    for record in sample["records"]:
        record["payload_sha256"] = digest(record["payload"])
    return execute(sample, policy, "researcher", now=datetime(2026, 12, 5, 12, tzinfo=UTC))["data"]


def test_toc_ignored_moved_not_added_and_cue_cited(sample, policy):
    changes = calculate(sample, policy)["changes"]
    assert any(c["kind"] == "moved" and "Currency" in c["after"] for c in changes)
    edited = next(c for c in changes if c["kind"] == "edited")
    assert edited["hypothetical_to_reported_review_cue"]
    assert edited["old_citation"]["accession"] == "filing-2024"
    assert edited["new_citation"]["paragraph"] == 1
    assert all(c["kind"] != "added" for c in changes)


@pytest.mark.parametrize(
    "html",
    [
        "<p>Only contents, no section.</p>",
        "<h2>Item 1A Risk Factors</h2><p>Risk</p>",
        "<h2>Item 1A Risk Factors</h2><h2>Item 1B</h2>",
    ],
)
def test_missing_ambiguous_or_empty_body_rejected(sample, policy, html):
    sample["records"][0]["payload"]["html"] = html
    with pytest.raises(ValueError):
        calculate(sample, policy)


def test_added_and_removed_keep_source_passages(sample, policy):
    sample["records"][1]["payload"]["html"] = (
        "<h2>Item 1A Risk Factors</h2><p>Entirely novel weather catastrophe.</p><h2>Item 1B Other</h2>"
    )
    d = calculate(sample, policy)
    assert sum(c["kind"] == "removed" for c in d["changes"]) == 2
    assert sum(c["kind"] == "added" for c in d["changes"]) == 1


def test_cross_issuer_or_nonconsecutive_years_rejected(sample, policy):
    sample["records"][1]["payload"]["issuer"] = "OTHER"
    with pytest.raises(ValueError):
        calculate(sample, policy)
