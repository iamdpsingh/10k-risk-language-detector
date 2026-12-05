"""Cited body Item 1A extraction and deterministic paragraph alignment."""

import difflib
import re
from typing import Annotated

from bs4 import BeautifulSoup
from pydantic import Field

from .boundary import Identifier, Model

PROJECT_ID = "MDP-01"


class Filing(Model):
    issuer: Identifier
    accession: Identifier
    fiscal_year: Annotated[int, Field(ge=1900, le=2200)]
    html: Annotated[str, Field(min_length=1, max_length=500000)]


class Options(Model):
    minimum_similarity: Annotated[float, Field(ge=0.3, le=1)] = 0.55


def payload_schema():
    return Filing.model_json_schema()


def extract(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav"]):
        tag.decompose()
    starts = []
    for tag in soup.find_all(re.compile(r"^h[1-6]$")):
        if tag.find("a", href=True) or tag.find_parent("a") or tag.find_parent("table"):
            continue
        if re.fullmatch(
            r"item\s+1a\.?\s*(?:risk\s+factors\.?)?", tag.get_text(" ", strip=True), re.I
        ):
            starts.append(tag)
    if len(starts) != 1:
        raise ValueError("Unique body Item 1A heading required")
    result = []
    ended = False
    for tag in starts[0].find_all_next():
        if re.fullmatch(r"h[1-6]", tag.name or "") and re.match(
            r"item\s+(?:1b|1c|2)\b", tag.get_text(" ", strip=True), re.I
        ):
            ended = True
            break
        if tag.name == "p" and not tag.find_parent("table"):
            text = " ".join(tag.get_text(" ", strip=True).split())
            if text:
                if len(text) > 4000:
                    raise ValueError("Paragraph length budget exceeded")
                result.append(text)
    if not ended or not result or len(result) > 100:
        raise ValueError("Bounded nonempty section and closing heading required")
    return result


def analyze(records, raw_options, as_of):
    options = Options.model_validate(raw_options)
    if len(records) != 2:
        raise ValueError("Exactly two eligible filings required")
    pairs = sorted(
        [(Filing.model_validate(r.payload), r) for r in records],
        key=lambda pair: pair[0].fiscal_year,
    )
    (old, old_source), (new, new_source) = pairs
    if (
        old.issuer != new.issuer
        or new.fiscal_year != old.fiscal_year + 1
        or old.accession == new.accession
    ):
        raise ValueError("Same issuer and consecutive distinct annual filings required")
    left, right = extract(old.html), extract(new.html)
    matched_left, matched_right = set(), set()
    changes = []

    def add(i, j, kind, similarity):
        before = None if i is None else left[i]
        after = None if j is None else right[j]
        hypothetical = bool(before and re.search(r"\b(could|might|may)\b", before, re.I))
        reported = bool(
            after and re.search(r"\b(interrupted|occurred|experienced|resulted)\b", after, re.I)
        )
        changes.append(
            {
                "kind": kind,
                "before": before,
                "after": after,
                "similarity": similarity,
                "hypothetical_to_reported_review_cue": kind == "edited"
                and hypothetical
                and reported,
                "old_citation": None
                if i is None
                else {
                    "source_id": old_source.source_id,
                    "accession": old.accession,
                    "paragraph": i,
                },
                "new_citation": None
                if j is None
                else {
                    "source_id": new_source.source_id,
                    "accession": new.accession,
                    "paragraph": j,
                },
            }
        )

    # Exact matches first preserve moved text rather than producing fabricated additions.
    for i, text in enumerate(left):
        candidates = [j for j, t in enumerate(right) if j not in matched_right and t == text]
        if candidates:
            j = min(candidates, key=lambda j: (abs(i - j), j))
            matched_left.add(i)
            matched_right.add(j)
            add(i, j, "unchanged" if i == j else "moved", 1.0)
    candidates = []
    for i, a in enumerate(left):
        if i in matched_left:
            continue
        for j, b in enumerate(right):
            if j in matched_right:
                continue
            # Token similarity limits matching work for lengthy disclosures.
            score = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
            if score >= options.minimum_similarity:
                candidates.append((-score, i, j))
    for negative, i, j in sorted(candidates):
        if i not in matched_left and j not in matched_right:
            matched_left.add(i)
            matched_right.add(j)
            add(i, j, "edited", -negative)
    for i in range(len(left)):
        if i not in matched_left:
            add(i, None, "removed", None)
    for j in range(len(right)):
        if j not in matched_right:
            add(None, j, "added", None)
    return {
        "issuer": old.issuer,
        "old_year": old.fiscal_year,
        "new_year": new.fiscal_year,
        "changes": changes,
        "algorithm": "exact-first token similarity, deterministic greedy one-to-one alignment",
    }, [
        "Review cues are lexical hypotheses, not proof that a risk occurred.",
        "This release requires explicit h1-h6 section headings; unsupported filing layouts are rejected.",
    ]
