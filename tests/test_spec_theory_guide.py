"""Tests that the Day 88 guide states what the formulas, proofs and model hold."""

import math
import re
import shlex
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import spec_theory_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.spec_theory_acceptance import MAX_SEARCH
from ai_journey.spec_theory_report import build_from_file

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/speculative-decoding-theory-lab.md"
COMMAND = ["python", "-m", "ai_journey.spec_theory_cli"]
COST_HEADER = (
    "| Batch | Decode ms | Decode bound | Draft ms | c | alpha 0.6: best k, gain | "
    "alpha 0.8: best k, gain | v | Day 61 plan, k = 4: gain | Verdict at alpha 0.8 |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def tables(header):
    lines = guide().splitlines()
    found = []
    for index, line in enumerate(lines):
        if line != header:
            continue
        rows = []
        for row in lines[index + 2 :]:
            if not row.startswith("|"):
                break
            rows.append([cell.strip() for cell in row.strip("|").split("|")])
        found.append(rows)
    return found


def value(mapping):
    return Fraction(mapping["numerator"], mapping["denominator"])


def dec(mapping, places=3):
    return decimal_text(value(mapping), places)


def exact(mapping):
    number = value(mapping)
    return str(number.numerator) if number.denominator == 1 else str(number)


def yes(flag):
    return "yes" if flag else "no"


@pytest.fixture(scope="module")
def built():
    config, _, report = build_from_file(ROOT / "config/day-88-spec-theory.json")
    return config, report


def test_every_documented_command_parses_and_names_the_config():
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", guide(), flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            for start in range(len(words)):
                if words[start : start + len(COMMAND)] == COMMAND:
                    commands.append(words[start + len(COMMAND) :])

    assert [words[0] for words in commands] == ["tables", "prove", "cost", "verify"]
    for words in commands:
        spec_theory_cli.build_parser().parse_args(words)
        if "--config" in words:
            assert (ROOT / words[words.index("--config") + 1]).is_file()
    assert f"`{spec_theory_cli.PROG}`" in guide()


def test_the_sources_table_names_the_section_of_each_formula(built):
    config, _ = built
    rows = tables("| Input | Section | Label in the paper |")[0]
    pairs = {(row[1], row[2]) for row in rows}

    for formula in config.formulas:
        assert (formula.section, formula.label) in pairs
    for table in config.tables:
        assert (table.section, table.label) in pairs
    assert config.source("leviathan-2023").url in guide()
    assert "arXiv:2211.17192v2" in guide()


def test_the_token_gain_and_break_even_tables_are_the_code(built):
    _, report = built
    acceptance = report["acceptance"]
    tokens = [
        [dec(row["alpha"], 2), *(dec(item) for item in row["tokens_per_step"])]
        for row in acceptance["tokens"]
    ]
    gains = [
        [
            dec(row["alpha"], 2),
            *(f"{c['best_draft_tokens']} / {dec(c['gain'])}" for c in row["cells"]),
        ]
        for row in acceptance["gains"]
    ]
    even = [
        [dec(row["draft_cost"], 2), *(dec(x, 2) for x in row["break_even_alpha"])]
        for row in acceptance["break_even"]
    ]

    assert tables(
        "| alpha | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 | k = 8 |"
    ) == [tokens]
    assert tables(
        "| alpha | c = 0.05 | c = 0.10 | c = 0.20 | c = 0.30 | c = 0.40 | c = 0.50 |"
    ) == [gains]
    assert tables("| c | k = 1 | k = 2 | k = 4 | k = 8 |") == [even]


def test_the_paper_check_tables_are_the_code(built):
    _, report = built
    first = [
        [
            row["alpha"],
            str(row["gamma"]),
            row["operations"],
            dec(row["operations_model"], 4),
            row["speed"],
            dec(row["speed_model"], 4),
            yes(row["operations_within_rounding"] and row["speed_within_rounding"]),
        ]
        for row in report["paper"]["table_1"]["rows"]
    ]
    fourth = [
        [
            row["task"],
            row["draft"],
            str(row["temperature"]),
            str(row["gamma"]),
            row["alpha"],
            row["c"],
            row["expected"],
            dec(row["expected_model"], 4),
            yes(row["expected_within_rounding"]),
            f"{dec(row['range_low'], 4)} to {dec(row['range_high'], 4)}",
            yes(row["range_within_rounding"]),
            row["empirical"],
        ]
        for row in report["paper"]["table_4"]["rows"]
    ]

    assert tables(
        "| alpha | gamma | Printed operations | Model operations | Printed speed | "
        "Model speed | Within rounding |"
    ) == [first]
    assert tables(
        "| Task | Draft | Temperature | gamma | alpha | c | Printed EXP | Model EXP | "
        "Point within rounding | Range of the rounding | Range within rounding | "
        "Printed EMP |"
    ) == [fourth]


def test_the_draw_table_is_the_code_at_four_drafts(built):
    _, report = built
    rows = [
        [
            dec(cell["alpha"], 2),
            str(cell["draft_tokens"]),
            dec(cell["mean_tokens"]),
            dec(cell["expected_tokens"]),
            dec(cell["mean_z_squared"], 2),
            dec(cell["acceptance"]),
            dec(cell["acceptance_z_squared"], 2),
            dec(cell["token_z_squared_max"], 2),
        ]
        for cell in report["simulation"]["cells"]
        if cell["draft_tokens"] == 4
    ]

    assert tables(
        "| alpha | k | Mean tokens | Equation (1) | z squared of the mean | "
        "Accepted share | z squared of the share | Largest token z squared |"
    ) == [rows]


def test_the_sampling_tables_are_the_code(built):
    _, report = built
    cases = [
        [
            proof["name"],
            str(proof["vocabulary"]),
            str(proof["paths"]),
            exact(proof["acceptance"]),
            exact(proof["overlap"]),
            exact(proof["lk_distance"]),
            exact(proof["residual_mass"]),
            yes(proof["output_equals_target"]),
        ]
        for proof in report["sampling"]["cases"]
    ]
    example = [
        [
            str(draw["token"]),
            exact(draw["target"]),
            exact(draw["draft"]),
            "never drawn"
            if draw["accept_probability"] is None
            else exact(draw["accept_probability"]),
            exact(draw["accepted_mass"]),
            exact(draw["rejected_mass"]),
            "unused" if draw["residual"] is None else exact(draw["residual"]),
            exact(draw["output"]),
        ]
        for draw in report["sampling"]["cases"][0]["draws"]
    ]

    assert tables(
        "| Case | Tokens | Paths | Acceptance | sum(min(p, q)) | D_LK | Residual mass | "
        "Output equals p |"
    ) == [cases]
    assert tables(
        "| Token | p | q | Keep probability | Kept mass | Rejected mass | Residual | "
        "Output |"
    ) == [example]
    assert report["sampling"]["cases"][0]["name"] == "uniform-draft"


def test_the_cost_tables_are_the_code(built):
    _, report = built
    expected = []
    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        for context in (256, 2048):
            rows = []
            for row in report["cost"]["rows"]:
                if (row["device"], row["context_tokens"]) != (device, context):
                    continue
                low, high = row["choices"]
                ratio = high["verify_ratio"]
                rows.append(
                    [
                        str(row["batch_size"]),
                        dec(row["decode_ms"]),
                        row["decode_bound"],
                        dec(row["draft_ms"]),
                        dec(row["draft_cost_ratio"]),
                        f"{low['best_draft_tokens']}, {dec(low['gain'])}",
                        f"{high['best_draft_tokens']}, {dec(high['gain'])}",
                        "none" if ratio is None else dec(ratio),
                        dec(row["plan_point"]["gain"]),
                        high["verdict"],
                    ]
                )
            expected.append(rows)
    stops = [
        [
            item["device"],
            str(item["context_tokens"]),
            dec(item["alpha"], 1),
            *(
                "none" if item[key] is None else str(item[key])
                for key in (
                    "largest_paying_batch",
                    "first_batch_where_it_stops",
                    "first_compute_bound_decode_batch",
                    "first_batch_that_does_not_fit",
                )
            ),
        ]
        for item in report["cost"]["summary"]
    ]

    assert tables(COST_HEADER) == expected
    assert tables(
        "| GPU | Context | alpha | Largest batch that pays | First batch where it stops "
        "| First compute-bound decode batch | First batch that does not fit |"
    ) == [stops]


def test_the_claims_in_the_text_match_the_report(built):
    config, report = built
    text = flat(guide())
    summary = report["summary"]
    devices = report["cost"]["inputs"]["devices"]

    assert summary["gain_cells_where_speculation_pays"] == 53
    assert "Speculation pays in 53 of the 54 cells." in text
    assert summary["pattern_tables"] == 72 and summary["patterns_enumerated"] == 4590
    assert "All 72 tables, 4590 outcomes in all, sum exactly to Equation (1)." in text
    assert "`E = 2101/625 = 3.3616`" in text
    assert summary["table_4_rows_within_rounding_at_printed_inputs"] == 9
    assert "give 9 of the 12 printed EXP values" in text
    # Section 4.1 measures at batch size 1 on one TPU-v4 against T5X.
    assert "measured at batch size 1 on one TPU-v4" in text
    assert "The baseline of each speedup is the T5X implementation" in text
    deepest = max(
        cell["searched_up_to"]
        for row in report["acceptance"]["gains"]
        for cell in row["cells"]
    )
    assert deepest == 22 and "the deepest search stops at `k = 22`" in text
    assert MAX_SEARCH == 4096 and "when a search passes `k = 4096`" in text
    # Theorem 3.8 in floats at alpha 0.999999 and c 0.001: the best k passes
    # the guard by far. The gain rises up to its peak and then falls.
    alpha, cost = 0.999999, 0.001

    def gain(k):
        tokens = -math.expm1((k + 1) * math.log1p(alpha - 1)) / (1 - alpha)
        return tokens / (k * cost + 1)

    assert max(range(1, 100_000), key=gain) > 40_000
    assert "`c = 0.001`, the best `k` is above 40000" in text
    assert "All 27 cells pass at `k = 2`, 4 and 8." in text
    assert "the best `k` is 13, and the gain is 4.674" in text
    assert [round(value(item["ridge_flops_per_byte"])) for item in devices] == [
        153,
        295,
    ]
    assert "Its ridge point is 295 FLOP/byte, against 153 for the A100." in text
    spec = config.simulation
    assert (spec.seed, spec.steps, spec.z_bound) == (88, 2000, 5)
    assert "the seed 88, 2000 steps for each cell and the bound `z = 5`" in text
    plan = report["cost"]["inputs"]["model_plan"]
    shape = (plan["layers"], plan["query_heads"], plan["head_dim"])
    for context, shown in ((256, 421), (2048, 56)):
        flops = (
            2 * plan["parameter_count"] + 4 * shape[0] * shape[1] * shape[2] * context
        )
        assert round(Fraction(flops, context * plan["kv_bytes_per_token"])) == shown
    assert "At 256 tokens, that is 421 FLOP for each byte" in text
    assert "At 2048 tokens, it is 56 FLOP for each byte" in text
    assert plan["context_tokens"] == 32768
    assert "`ctx + k + 1` tokens fit the 32768-token context of the Day 61" in text
    assert "| Target context | 32768 tokens | Day 61 plan |" in guide()
    # One verdict rule for each choice and the plan point. At 2048 tokens,
    # plain decoding fits more sequences than k = 1 does.
    draft = report["cost"]["inputs"]["draft"]
    budget = plan["kv_budget_bytes"]
    plain = budget // (2049 * plan["kv_bytes_per_token"])
    guess = (budget - draft["weight_bytes"]) // (
        2050 * (plan["kv_bytes_per_token"] + draft["kv_bytes_per_token"])
    )
    assert (plain, guess) == (239, 185)
    for words in (
        "- `speculate`: the best `k` that fits pays.",
        "- `decode`: a `k` fits, but no `k` that fits pays.",
        "- `does-not-fit`: no `k` fits.",
        "The Day 61 plan point uses the same rule for its `k = 4`.",
        "plain decoding fits up to batch 239, but `k = 1` fits only up to batch 185",
        'The column "First batch where it stops" counts only the verdict `decode`.',
    ):
        assert words in text
    assert "In each `does-not-fit` row of these tables, the batch does not fit" in text
    for row in report["cost"]["rows"]:
        verdicts = [row["plan_point"]["verdict"]]
        verdicts += [choice["verdict"] for choice in row["choices"]]
        if "does-not-fit" in verdicts:
            assert set(verdicts) == {"does-not-fit"} and not row["baseline_fits"]
    low = [row for row in report["cost"]["rows"] if row["context_tokens"] == 2048]
    assert (
        min(
            row["choices"][1]["best_draft_tokens"]
            for row in low
            if row["baseline_fits"]
        )
        == 3
    )
    for words in (
        "the Day 61 plan with `k = 4` gives 0.861, a loss",
        "A draft of `k = 1` still gives 1.232 there.",
        "`c` grows from 0.145 at batch 1 to 0.245 at batch 1024",
    ):
        assert words in text


def test_the_ridge_point_claims_hold_for_each_gpu_and_context(built):
    _, report = built
    text = flat(guide())
    plan = report["cost"]["inputs"]["model_plan"]
    ridges = [
        value(item["ridge_flops_per_byte"])
        for item in report["cost"]["inputs"]["devices"]
    ]
    shape = plan["layers"] * plan["query_heads"] * plan["head_dim"]
    work = {
        context: 2 * plan["parameter_count"] + 4 * shape * context
        for context in (256, 2048)
    }
    reads = {context: context * plan["kv_bytes_per_token"] for context in work}

    # Each added sequence brings far more FLOPs than KV bytes at both contexts.
    # Only its FLOPs for each byte against the ridge point set the bound.
    for context in work:
        assert work[context] > 50 * reads[context]
    assert all(Fraction(work[256], reads[256]) > ridge for ridge in ridges)
    assert all(Fraction(work[2048], reads[2048]) < ridge for ridge in ridges)
    assert "the bytes grow faster than the work" not in text
    assert "less work for each byte than either ridge point" in text
    assert "more work for each byte than either ridge point" in text

    # At 2048 tokens and alpha 0.8, the smallest best k differs by GPU.
    smallest = {}
    for row in report["cost"]["rows"]:
        if row["context_tokens"] == 2048 and row["baseline_fits"]:
            k = row["choices"][1]["best_draft_tokens"]
            smallest[row["device"]] = min(k, smallest.get(row["device"], k))
    assert smallest == {"a100-sxm4-80gb": 3, "h100-sxm5-80gb": 4}
    at_128 = {
        row["device"]: row["choices"][1]["best_draft_tokens"]
        for row in report["cost"]["rows"]
        if (row["context_tokens"], row["batch_size"]) == (2048, 128)
    }
    assert at_128 == smallest
    assert "the best `k` falls only to 3 on the A100 and to 4 on the H100" in text
    # In the grid, every 2048-token batch that fits pays. The KV room for one
    # guess ends between the grid points, so the claim names the grid.
    fitting = [
        row
        for row in report["cost"]["rows"]
        if row["context_tokens"] == 2048 and row["baseline_fits"]
    ]
    assert {row["batch_size"] for row in fitting} == {1, 4, 16, 64, 128}
    assert all(
        choice["verdict"] == "speculate" for row in fitting for choice in row["choices"]
    )
    assert "In the grid, speculation pays at every batch that fits" in text
    assert "the room for one guess ends after batch 185" in text

    # The H100 pays at a larger batch only at 256 tokens.
    largest = {
        (item["device"][:4], item["context_tokens"]): item["largest_paying_batch"]
        for item in report["cost"]["summary"]
        if item["alpha"]["decimal"] == "0.800000"
    }
    assert largest == {
        ("a100", 256): 128,
        ("a100", 2048): 128,
        ("h100", 256): 512,
        ("h100", 2048): 128,
    }
    assert "Thus at 256 tokens, speculation pays at larger batches on the H100" in text


def test_the_guide_keeps_its_boundary_and_names_the_pending_work():
    text = guide()
    plain = flat(text)

    assert "/Users/" not in text
    for words in (
        "no vLLM server, target model or draft model ran",
        "the lab times nothing",
        "The cost tables are a model.",
        "Ajay must still watch GPU MODE Lecture 22",
        "Ajay must still watch the vLLM Office Hours session",
        "Ajay must still enable speculative decoding in a real vLLM server",
        "This lab measures nothing.",
    ):
        assert words in plain
    for claim in ("we measured", "measured on an A100", "measured on an H100"):
        assert claim not in plain.lower()
    for name in ("Claude", "Anthropic", "generated with"):
        assert name.lower() not in plain.lower()
    for url in re.findall(r"https?://\S+", text):
        assert url.startswith("https://")
