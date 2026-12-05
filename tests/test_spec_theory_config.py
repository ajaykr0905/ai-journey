"""Tests of the strict Day 88 speculative decoding theory config loader."""

import copy
import json
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.prefix_cache_config import load_config as load_day87_config
from ai_journey.spec_theory_config import (
    FORMULA_KEYS,
    SpecTheoryError,
    load_config,
    parse_config,
    printed,
    rational,
    read_config,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-88-spec-theory.json"
RAW = json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_round_trips():
    config = load_config(PATH)

    assert config.name == "day-88-spec-theory"
    assert config.acceptance.alphas == tuple(
        Fraction(50 + 5 * step, 100) for step in range(9)
    )
    assert config.acceptance.draft_costs[0] == Fraction(1, 20)
    assert config.acceptance.draft_costs[-1] == Fraction(1, 2)
    assert [case.name for case in config.cases][:2] == [
        "uniform-draft",
        "draft-misses-a-token",
    ]
    assert parse_config(config.to_mapping()) == config
    assert config.to_mapping() == RAW
    payload, again = read_config(PATH)
    assert payload == PATH.read_bytes() and again == config


def test_each_formula_names_the_section_of_the_paper_that_states_it():
    config = load_config(PATH)
    sections = {key: config.formula(key).section for key in FORMULA_KEYS}

    assert sections == {
        "sampling_rule": "2.3",
        "algorithm_1": "2.3",
        "tokens_per_step": "3.1",
        "acceptance_rate": "3.2",
        "walltime": "3.3",
        "parallel_verify": "3.3",
        "improvement_exists": "3.3",
        "operations": "3.4",
        "verify_reads": "3.4",
        "best_k": "3.5",
        "correctness": "A.1",
    }
    assert config.formula("tokens_per_step").label == "Equation (1)"
    assert "Theorem 3.8" in config.formula("walltime").label
    assert {item.source for item in config.formulas} == {"leviathan-2023"}
    assert all(item["status"] == "declared" for item in RAW["formulas"].values())
    assert config.table("table_1").section == "3.5"
    assert config.table("table_4").section == "A.3"
    assert "2211.17192" in config.source("leviathan-2023").url
    for words in ("No vLLM server, GPU or draft model ran", "nothing is timed"):
        assert words in config.statement


def test_the_cost_section_pins_the_files_that_day_87_pins():
    # Day 88 reads the same Day 61 plan and Day 82 devices as the Day 87 model.
    config = load_config(PATH)
    day87 = load_day87_config(ROOT / "config/day-87-prefix-cache.json")

    for role in ("model_plan", "devices"):
        assert config.cost.reference(role) == day87.disaggregation.reference(role)


def test_the_simulation_draft_overlaps_the_target_by_alpha():
    config = load_config(PATH)
    target = config.simulation.target

    for alpha in config.acceptance.alphas:
        draft = config.simulation.draft(alpha)
        assert sum(draft) == 1
        assert sum(min(a, b) for a, b in zip(target, draft)) == alpha
    assert config.simulation.draft(Fraction(1, 2))[0] == 0


def test_the_source_order_of_the_file_does_not_change_the_config():
    shuffled = copy.deepcopy(RAW)
    shuffled["sources"]["another-page"] = {
        "title": "Another page",
        "url": "https://example.org/",
        "read_on": "2026-12-05",
    }
    shuffled["paper_tables"]["table_1"]["source"] = "another-page"
    reordered = copy.deepcopy(shuffled)
    reordered["sources"] = dict(reversed(list(shuffled["sources"].items())))

    assert parse_config(reordered) == parse_config(shuffled)


def test_the_number_parsers_keep_exact_values_and_printed_places():
    assert rational("3/8", "x") == Fraction(3, 8)
    assert rational("0", "x") == 0 and rational("1", "x") == 1
    assert printed("1.60", "x") == (Fraction(8, 5), 2)
    assert printed("3.2", "x") == (Fraction(16, 5), 1)
    for bad in ("2/4", "4/3", "1/1", "0.5", "-1/2", 0.5):
        with pytest.raises(SpecTheoryError):
            rational(bad, "x")
    for bad in ("1", "1.", ".5", "1e2", 1.5):
        with pytest.raises(SpecTheoryError):
            printed(bad, "x")


def mutated(change):
    value = copy.deepcopy(RAW)
    change(value)
    return value


@pytest.mark.parametrize(
    ("change", "message"),
    (
        (lambda c: c.update(extra=1), "fields mismatch"),
        (lambda c: c.update(schema_version=2), "schema_version"),
        (lambda c: c.update(name="Day 88"), "slug"),
        (lambda c: c["formulas"].pop("best_k"), "fields mismatch"),
        (lambda c: c["formulas"]["walltime"].update(status="measured"), "declared"),
        (lambda c: c["formulas"]["walltime"].update(section="3.3.1"), "section"),
        (lambda c: c["formulas"]["walltime"].update(source="other"), "lacks"),
        (lambda c: c["formulas"]["walltime"].update(states="alpha α"), "ASCII"),
        (lambda c: c["paper_tables"]["table_1"]["rows"][0].update(gamma=True), "gamma"),
        (
            lambda c: c["paper_tables"]["table_4"]["rows"][0].update(c="0.02X"),
            "printed decimal",
        ),
        (
            lambda c: c["paper_tables"]["table_4"]["rows"][0].update(task="EnDe"),
            "upper",
        ),
        (lambda c: c["paper_tables"]["table_4"].update(rows={}), "JSON array"),
        (lambda c: c["acceptance"].update(alphas=["0.50", "0.6"]), "canonical"),
        (lambda c: c["acceptance"].update(alphas=["0.6", "0.5"]), "increase"),
        (lambda c: c["acceptance"].update(alphas=["0.5", "1"]), r"\(0, 1\)"),
        (lambda c: c["acceptance"].update(draft_costs=["0.055"]), "break-even grid"),
        (lambda c: c["acceptance"].update(draft_tokens=[2, 1]), "increasing"),
        (lambda c: c["acceptance"].update(draft_tokens=[0, 1]), "increasing"),
        (lambda c: c["acceptance"].update(break_even_denominator=1), "denominator"),
        (lambda c: c["simulation"].update(steps=10), "steps"),
        (lambda c: c["simulation"].update(z_bound=1), "z_bound"),
        (lambda c: c["simulation"].update(shift_to=0), "must move"),
        (lambda c: c["simulation"].update(target=["1/4", "3/4"]), "needs more"),
        (lambda c: c["simulation"].update(target=["1/2", "1/4"]), "sum to one"),
        (lambda c: c["sampling"]["cases"][0].update(p=["2/4", "1/2"]), "lowest"),
        (
            lambda c: c["sampling"]["cases"][0].update(q=["1/2", "1/2", "0"]),
            "one vocabulary",
        ),
        (lambda c: c["sampling"]["cases"][1].update(name="uniform-draft"), "distinct"),
        (lambda c: c["sampling"]["cases"][0].update(p=["1"]), "2 to 8"),
        (lambda c: c["cost"].update(math_path="fp32"), "2 bytes"),
        (lambda c: c["cost"]["draft"].update(status="checkpoint"), "lab_choice"),
        (lambda c: c["cost"]["draft"].update(kv_heads=5), "divide"),
        (lambda c: c["cost"].update(batch_sizes=[4, 1]), "increasing"),
        (lambda c: c["cost"].update(alphas=["0.8", "0.6"]), "increase"),
        (
            lambda c: c["cost"]["references"]["devices"].update(file="../x.json"),
            "plain .json file name",
        ),
        (
            lambda c: c["cost"]["references"]["model_plan"].update(sha256="AB"),
            "64 lowercase hex",
        ),
        (lambda c: c["cost"]["references"].pop("devices"), "fields mismatch"),
        (
            lambda c: c["sources"].update(
                unused={"title": "x", "url": "https://x.org", "read_on": "2026-12-05"}
            ),
            "nothing cites",
        ),
        (
            lambda c: c["sources"]["leviathan-2023"].update(url="http://x.org"),
            "https",
        ),
        (
            lambda c: c["sources"]["leviathan-2023"].update(read_on="2026-13-45"),
            "real YYYY-MM-DD date",
        ),
        (
            lambda c: c["sources"]["leviathan-2023"].update(read_on="2026-02-30"),
            "real YYYY-MM-DD date",
        ),
        (
            lambda c: c["sources"]["leviathan-2023"].update(read_on="20261205"),
            "real YYYY-MM-DD date",
        ),
    ),
)
def test_parse_config_refuses_each_bad_field(change, message):
    with pytest.raises(SpecTheoryError, match=message):
        parse_config(mutated(change))


def test_read_config_refuses_duplicate_keys_and_non_files(tmp_path):
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"name": 1, "name": 2}', encoding="utf-8")

    with pytest.raises(SpecTheoryError, match="duplicate JSON key"):
        load_config(duplicate)
    with pytest.raises(SpecTheoryError, match="regular"):
        load_config(tmp_path)
    with pytest.raises(SpecTheoryError):
        load_config(tmp_path / "missing.json")


def test_each_quote_keeps_the_whole_sentence_of_the_paper():
    # Three quotes once stopped before the end of their sentence, and one of
    # them also lost words with no mark. Each one now ends where the paper
    # ends the sentence.
    config = load_config(PATH)
    ends = {
        "tokens_per_step": "and cap gamma + 1, and the expected number of tokens "
        "generated by Algorithm 1 satisfies Equation (1).",
        "verify_reads": "shrinks by a factor of (1 - alpha^(gamma+1)) / (1 - alpha), "
        "according to Equation (1).",
        "best_k": "equation (Theorem 3.8): (1 - alpha^(gamma+1)) / "
        "((1 - alpha)(gamma c + 1)).",
    }
    for key, end in ends.items():
        assert config.formula(key).states.endswith(end)
    best_k = config.formula("best_k").states
    assert "compute resources (see Section 3.4), the optimal gamma" in best_k
    assert all(item.states.endswith(".") for item in config.formulas)
    assert "..." not in json.dumps(RAW["formulas"])
