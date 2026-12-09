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


ITEM = re.compile(r"item\s+(1a|1b|1c|2)\s*[.:–—-]?\s*(.*)", re.I)
TITLES = {
    "1a": "risk factors",
    "1b": "unresolved staff comments",
    "1c": "cybersecurity",
    "2": "properties",
}


def extract(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "template", "ix:hidden", "ix:header"]):
        tag.decompose()
    for tag in soup.select("[hidden], [aria-hidden=true]"):
        if tag.parent is not None:
            tag.decompose()
    blocks = []
    for tag in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "h5", "h6"]):
        if tag.find_parent(["table", "a"]) or tag.find(
            ["p", "div", "table", "h1", "h2", "h3", "h4", "h5", "h6"]
        ):
            continue
        if tag.find("a", href=True):
            # Inline citations are valid evidence. A block consisting of one link is
            # treated as navigation for the purpose of recognizing headings only.
            linked = bool(
                tag.get_text(" ", strip=True) == tag.find("a", href=True).get_text(" ", strip=True)
            )
        else:
            linked = False
        text = " ".join(tag.get_text(" ", strip=True).split())
        if not text:
            continue
        match = ITEM.fullmatch(text) if len(text) <= 80 and not linked else None
        section = None
        if match:
            number, title = match.groups()
            number = number.lower()
            title = title.rstrip(".").strip().lower()
            if (
                title == TITLES[number]
                or tag.name.startswith("h")
                and (number != "1a" or not title)
            ):
                section = number
        blocks.append((section, tag.name, text))

    starts = [i for i, (section, _, _) in enumerate(blocks) if section == "1a"]
    if len(starts) != 1:
        raise ValueError("Unique body Item 1A heading required")
    result = []
    for section, tag, text in blocks[starts[0] + 1 :]:
        if section in {"1b", "1c", "2"}:
            if result:
                return result
            break
        if tag in {"p", "div"}:
            if len(text) > 4000 or len(result) >= 100:
                raise ValueError("Paragraph length or count budget exceeded")
            result.append(text)
    raise ValueError("Bounded nonempty section and closing heading required")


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
    left_tokens = {i: a.split() for i, a in enumerate(left) if i not in matched_left}
    right_tokens = {j: b.split() for j, b in enumerate(right) if j not in matched_right}
    if sum(map(len, left_tokens.values())) * sum(map(len, right_tokens.values())) > 20_000_000:
        raise ValueError("Changed paragraph comparison budget exceeded")
    for i, a in left_tokens.items():
        for j, b in right_tokens.items():
            matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
            if (
                matcher.real_quick_ratio() < options.minimum_similarity
                or matcher.quick_ratio() < options.minimum_similarity
            ):
                continue
            score = matcher.ratio()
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
        "Section detection uses explicit headings or exact SEC item titles in leaf blocks. Review source boundaries.",
    ]
