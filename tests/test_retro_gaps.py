"""Tests of the README sentences that name the work that Ajay must still do."""

from pathlib import Path

import pytest

from ai_journey.retro_config import PhraseInput, RetroError, load_config
from ai_journey.retro_gaps import gap_mapping, paragraphs, phrase_sentences
from ai_journey.retro_git import open_repository

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
GAPS = PhraseInput("README.md", "Ajay must still")
README = """# Title

Intro. Ajay must still do A.

```text
Ajay must still skip fenced text.
```

## First section

Some text. Ajay must
still watch "A Talk". Ajay must still run B on 2 hosts,
compare it and explain why. Other text.

### A lower heading
Ajay must still read "Title." Then more.

## Second section

Nothing open here.

## Third
- Ajay must still list one item.
"""


def test_paragraphs_join_their_lines_and_skip_fences_and_headings():
    lines = ["a", "  b  ", "", "```", "c", "```", "### d", "e", "f"]

    assert paragraphs(lines) == ["a b", "e f"]


def test_a_sentence_runs_from_the_phrase_to_its_first_period():
    paragraph = 'Ajay must still do A, then B. Ajay must still read "T." Done.'

    assert phrase_sentences(paragraph, "Ajay must still") == [
        "Ajay must still do A, then B.",
        'Ajay must still read "T."',
    ]
    assert phrase_sentences("Ajay must still use v3.9.0 here.", "Ajay must still") == [
        "Ajay must still use v3.9.0 here."
    ]
    assert phrase_sentences(
        "Ajay must still do A and Ajay must still do B.", "Ajay must still"
    ) == ["Ajay must still do A and Ajay must still do B."]
    with pytest.raises(RetroError, match="has no end"):
        phrase_sentences("Ajay must still do it", "Ajay must still")


def test_the_gaps_keep_their_sections_and_their_words():
    assert gap_mapping(README, GAPS) == {
        "path": "README.md",
        "phrase": "Ajay must still",
        "sentences": 5,
        "sections": [
            {"section": "", "sentences": ["Ajay must still do A."]},
            {
                "section": "First section",
                "sentences": [
                    'Ajay must still watch "A Talk".',
                    "Ajay must still run B on 2 hosts, compare it and explain why.",
                    'Ajay must still read "Title."',
                ],
            },
            {"section": "Third", "sentences": ["Ajay must still list one item."]},
        ],
    }


def test_a_repeated_section_title_and_a_wrong_input_are_refused():
    text = "## Same\nAjay must still do A.\n\n## Same\nAjay must still do B.\n"

    with pytest.raises(RetroError, match="repeats a section title"):
        gap_mapping(text, GAPS)
    with pytest.raises(RetroError, match="PhraseInput"):
        gap_mapping(text, ("README.md", "Ajay must still"))


@pytest.fixture(scope="module")
def pinned():
    repository = open_repository(PATH.parent, CONFIG.commit)
    return gap_mapping(repository.text(CONFIG.inputs.gaps.path), CONFIG.inputs.gaps)


def test_the_pinned_readme_names_18_open_items_in_8_sections(pinned):
    assert pinned["sentences"] == 18
    assert [
        (item["section"].split()[:3], len(item["sentences"]))
        for item in pinned["sections"]
    ] == [
        (["Speed", "up", "a"], 1),
        (["Compile", "for", "Tensor"], 1),
        (["Simulate", "ring", "and"], 2),
        (["Check", "DDP", "gradient"], 3),
        (["Page", "the", "KV"], 3),
        (["Simulate", "prefix", "caching"], 4),
        (["Measure", "speculative", "decoding"], 2),
        (["Model", "a", "radix"], 2),
    ]
    first = pinned["sections"][0]
    assert first["section"] == (
        "Speed up a sum reduction step by step and compare three scans"
    )
    assert first["sentences"] == [
        "Ajay must still watch both lectures and check the labs against them."
    ]
    assert pinned["sections"][-1]["sentences"][-1] == (
        "Ajay must still benchmark vLLM against SGLang on the same model and the"
        " same hardware, and publish the comparison."
    )
    for item in pinned["sections"]:
        for sentence in item["sentences"]:
            assert sentence.startswith("Ajay must still ")
            assert sentence.endswith((".", '."')) and "  " not in sentence
