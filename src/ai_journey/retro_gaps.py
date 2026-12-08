"""Quote the README sentences that name work which Ajay must still do.

The gap input names one file of the pinned commit and one phrase. The rule
reads the file as Markdown:

* a level-2 heading starts a section. A fenced block never starts one, and
  its lines are never read;
* a paragraph is a run of lines that are not blank, not a heading and not a
  fence. Its lines are joined with single spaces;
* a sentence starts at the phrase and ends at the first period that comes
  before a space or the end of the paragraph. A closing double quote can
  follow the period. Sentences do not overlap.

The sentences are kept word for word, in file order, under the title of
their section. They state what the repository says is still open. They are
not a plan and they do not say why the work is open.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .retro_config import PhraseInput, require
from .retro_rows import FENCE, markdown_sections

_END = re.compile(r'\."?(?= |$)')
_HEADING = re.compile(r"#{1,6}(?: |$)")


def paragraphs(lines: Iterable[str]) -> list[str]:
    """Return each paragraph outside fenced blocks, its lines joined by spaces."""

    found: list[str] = []
    current: list[str] = []
    fenced = False
    for line in lines:
        breaks = (
            line.startswith(FENCE)
            or fenced
            or not line.strip()
            or _HEADING.match(line) is not None
        )
        if line.startswith(FENCE):
            fenced = not fenced
        if breaks:
            if current:
                found.append(" ".join(current))
                current = []
            continue
        current.append(line.strip())
    if current:
        found.append(" ".join(current))
    return found


def phrase_sentences(paragraph: str, phrase: str) -> list[str]:
    """Return each sentence of one paragraph that starts with ``phrase``."""

    sentences: list[str] = []
    start = paragraph.find(phrase)
    while start != -1:
        end = _END.search(paragraph, start + len(phrase))
        require(
            end is not None,
            f"a sentence that starts with {phrase!r} has no end: "
            f"{paragraph[start : start + 60]!r}",
        )
        sentences.append(paragraph[start : end.end()])
        start = paragraph.find(phrase, end.end())
    return sentences


def gap_mapping(text: str, source: PhraseInput) -> dict[str, object]:
    """Group the sentences that start with the phrase by their section."""

    require(type(source) is PhraseInput, "source must be PhraseInput")
    sections = []
    for heading, lines in markdown_sections(text):
        sentences = [
            sentence
            for paragraph in paragraphs(lines)
            for sentence in phrase_sentences(paragraph, source.phrase)
        ]
        if sentences:
            sections.append({"section": heading[3:].strip(), "sentences": sentences})
    titles = [item["section"] for item in sections]
    require(len(set(titles)) == len(titles), f"{source.path} repeats a section title")
    return {
        "path": source.path,
        "phrase": source.phrase,
        "sentences": sum(len(item["sentences"]) for item in sections),
        "sections": sections,
    }
