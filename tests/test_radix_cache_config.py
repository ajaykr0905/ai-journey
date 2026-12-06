"""Tests of the strict Day 89 config loader and its pinned Day 87 reference."""

import copy
import json
import re
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import radix_cache_schedule
from ai_journey.kernel_launch_io import canonical_sha256
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import load_config as load_day87
from ai_journey.radix_cache_config import (
    COST_NAMES,
    load_config,
    parse_config,
    parse_workloads,
    read_config,
    read_workloads,
)
from ai_journey.radix_cache_schedule import TokenCosts
from ai_journey.radix_cache_tree import RadixCacheError

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-89-radix-cache.json"
DAY87 = ROOT / "config/day-87-prefix-cache.json"


def raw():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_reads_back_from_its_mapping():
    config = load_config(PATH)

    assert config.name == "day-89-radix-cache"
    assert parse_config(config.to_mapping()) == config
    assert config.token_costs == TokenCosts(Fraction(50), Fraction(500))
    assert [item.status for item in config.costs] == ["declared", "declared"]
    assert config.source("sglang-paper").url == "https://arxiv.org/abs/2312.07104v2"
    assert config.paper("starvation").section == "3"
    assert read_config(PATH)[0] == PATH.read_bytes()
    with pytest.raises(RadixCacheError, match="no statement"):
        config.paper("missing")


def test_the_workloads_are_the_pinned_day_87_config():
    config = load_config(PATH)
    reference, day87 = read_workloads(config, PATH.parent)

    assert day87 == load_day87(DAY87)
    assert reference["file"] == DAY87.name
    assert reference["sha256"] == canonical_sha256(reference["content"])
    assert parse_workloads(reference["content"], config.workloads) == day87


def test_a_changed_day_87_config_is_refused(tmp_path):
    shutil.copyfile(PATH, tmp_path / PATH.name)
    content = json.loads(DAY87.read_text(encoding="utf-8"))
    content["cache"]["max_running"] = 7
    (tmp_path / DAY87.name).write_text(json.dumps(content), encoding="utf-8")
    config = load_config(tmp_path / PATH.name)

    with pytest.raises(RadixCacheError, match="changed"):
        read_workloads(config, tmp_path)
    (tmp_path / DAY87.name).unlink()
    with pytest.raises(RadixCacheError, match="day-87-prefix-cache.json"):
        read_workloads(config, tmp_path)
    # A new layout of the same values keeps the pinned digest.
    shutil.copyfile(DAY87, tmp_path / DAY87.name)
    original = json.loads(DAY87.read_text(encoding="utf-8"))
    (tmp_path / DAY87.name).write_text(json.dumps(original, indent=1))
    assert read_workloads(config, tmp_path)[1] == load_day87(DAY87)


def change(path, value):
    def edit(config):
        target = config
        for key in path[:-1]:
            target = target[key]
        if value is DELETE:
            del target[path[-1]]
        else:
            target[path[-1]] = value

    return edit


DELETE = object()
PREFILL = ("costs", COST_NAMES[0])


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (change(("extra",), 1), "fields mismatch"),
        (change(("costs",), DELETE), "fields mismatch"),
        (change(("schema_version",), True), "schema_version"),
        (change((*PREFILL, "value"), "050"), "canonical decimal"),
        (change((*PREFILL, "value"), "5.0"), "canonical decimal"),
        (change((*PREFILL, "value"), "0"), "microseconds"),
        (change((*PREFILL, "value"), 50), "canonical decimal"),
        (change((*PREFILL, "status"), "measured"), "declared"),
        (change((*PREFILL, "basis"), " lab"), "printable ASCII"),
        (change(("workloads", "sha256"), "A" * 64), "lowercase hex"),
        (change(("workloads", "file"), "../day-87.json"), "plain .json"),
        (change(("sources", "sglang-paper", "url"), "http://x.org"), "https"),
        (change(("design_sources",), ["other"]), "nothing cites|lacks"),
        (change(("paper_statements", 0, "source"), "other"), "lacks"),
        (change(("paper_statements", 1, "key"), "radix-tree"), "repeat"),
        (change(("paper_statements", 0, "section"), "Section 3"), "section"),
        (change(("paper_statements", 0, "states"), "café"), "printable ASCII"),
        (change(("paper_statements",), []), "nonempty"),
        (change(("statement",), "x" * 601), "600"),
    ),
)
def test_a_bad_config_is_refused(edit, message):
    config = raw()
    edit(config)

    with pytest.raises(PrefixCacheError, match=message):
        parse_config(copy.deepcopy(config))


def test_a_bad_file_is_refused(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"name": 1, "name": 2}', encoding="utf-8")
    with pytest.raises(RadixCacheError, match="duplicate"):
        load_config(path)
    with pytest.raises(RadixCacheError, match="config"):
        load_config(tmp_path / "missing.json")


def test_the_statements_keep_the_v2_words_and_the_v2_footnote_number():
    # The v2 PDF, its HTML page and its TeX source all write "first-come,
    # first-served" with a comma. The PDF counts the author note as footnote 1,
    # so the note on output tokens is footnote 2. The HTML page numbers it 1.
    config = load_config(PATH)

    assert config.paper("cache-aware-order").states.endswith(
        "instead of using a first-come, first-served schedule."
    )
    assert "first-come-first-served" not in config.paper("cache-aware-order").states
    assert config.paper("output-recompute").section == "3, footnote 2"


def test_the_schedule_docstring_quotes_the_words_that_the_config_pins():
    # The docstring names the paragraph and quotes two of its statements.
    doc = " ".join(radix_cache_schedule.__doc__.split())
    name, *quotes = re.findall(r'"([^"]+)"', doc)
    states = [item.states for item in load_config(PATH).paper_statements]

    assert name == "Cache-aware scheduling"
    assert len(quotes) == 2
    for quote in quotes:
        assert any(quote in words for words in states), quote


def test_the_source_title_names_each_section_that_a_statement_cites():
    config = load_config(PATH)
    title = config.source("sglang-paper").title
    named = set(re.findall(r"\b[0-9]+\b", title.split("v2,", 1)[1]))
    cited = {
        item.section.split(",")[0].split(".")[0] for item in config.paper_statements
    }

    assert cited <= named, sorted(cited - named)
