"""The Day 87 guide agrees with the code, the config and its own tables."""

import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import serve_load_cli
from ai_journey.serve_load_bench import side_order
from ai_journey.serve_load_config import load_config
from ai_journey.serve_load_mix import build_mix, closed_loop_schedule
from ai_journey.serve_load_model import batch_models
from ai_journey.serve_load_report import MEASUREMENT_BOUNDARY
from test_serve_load_recorded import RECORDED_REPORT_JSON
from test_serve_load_report import parameter_count

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "serve-load-test-lab.md"
COMMAND = ["python", "-m", "ai_journey.serve_load_cli"]
PINNED = "config/day-87-serve-load.json"
CONFIG = load_config(ROOT / PINNED)
REQUESTS = build_mix(CONFIG)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def prose(text):
    return re.sub(r"```.*?```|`[^`]*`", "", text, flags=re.DOTALL)


def documented(text):
    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.splitlines():
            words = shlex.split(line)
            if words[: len(COMMAND)] == COMMAND:
                found.append(words[len(COMMAND) :])
    return found


def table(text, header):
    """The cells of the table whose header row starts with ``header``."""

    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip().strip("`") for cell in line.split("|")[1:-1]])
    return rows


def number(cell):
    return Fraction(cell.replace(",", ""))


def close(value, shown, digits):
    """``shown`` is ``value`` rounded to ``digits`` decimals, within half a unit."""

    return abs(Fraction(value) - number(shown)) <= Fraction(1, 2 * 10**digits)


def schedules():
    return {
        size: closed_loop_schedule(REQUESTS, size, CONFIG.slot_tokens)
        for size in CONFIG.load.batch_sizes
    }


def test_the_documented_commands_parse_and_use_the_pinned_config():
    run, verify = (
        serve_load_cli.build_parser().parse_args(argv) for argv in documented(guide())
    )

    assert (run.command, verify.command) == ("run", "verify")
    assert str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    assert run.require_mps is True
    assert f"the program name `{serve_load_cli.PROG}`" in flat(guide())


def test_the_guide_states_the_exit_codes_and_the_prefixes():
    text = flat(guide())

    for phrase in (
        "- 0: the command succeeded.",
        "- 1: the command read a report, but the report failed verification.",
        "- 3: this host cannot run torch, or the run requires MPS and MPS cannot run.",
        "A run that failed a token check, the reference lead check or its budget "
        "also gives 2.",
        "If that lead is not above zero, the run stops before its first pass, "
        "without a report.",
        "- 130: a SIGINT stopped the command.",
        "`serve_load_measurement=`",
        "`serve_load_synthetic_timing=`",
    ):
        assert phrase in text
    assert serve_load_cli.EXIT_UNAVAILABLE == 3
    assert serve_load_cli.EXIT_INTERRUPTED == 130


def test_the_guide_states_the_declared_shapes_of_the_pinned_config():
    text = flat(guide())
    spec = CONFIG.model

    assert (
        f"a seeded, untrained decoder of {parameter_count(spec):,} parameters" in text
    )
    assert f"`B` slots of {CONFIG.slot_tokens} tokens" in text
    assert (
        f"{spec.layer_count} layers, {spec.head_count} heads, "
        f"{spec.embedding_dim} channels, a vocabulary of {spec.vocab_size} and a "
        f"context of {spec.block_size}"
    ) in text
    prompt = sum(len(request.prompt) for request in REQUESTS)
    output = sum(request.output_tokens for request in REQUESTS)
    assert f"{prompt:,} prompt tokens and {output:,} output tokens" in text
    assert f"pools the {len(REQUESTS) * CONFIG.load.repeats} requests" in text
    assert f"repeat `r` of {CONFIG.load.repeats} visits the six sides" in text


def test_the_tick_table_matches_the_schedule_of_each_batch_size():
    rows = table(guide(), "| Side | Decode tick median")
    plans = schedules()

    assert [row[0] for row in rows] == [
        f"{device}-batch-{size}"
        for device in CONFIG.load.devices
        for size in CONFIG.load.batch_sizes
    ]
    for side, *_, counts in rows:
        kinds = [tick.kind for tick in plans[int(side.split("-")[-1])].ticks]
        assert counts == ", ".join(
            str(kinds.count(kind)) for kind in ("decode", "mixed", "prefill")
        )


def test_the_throughput_table_divides_the_tokens_by_the_median_wall():
    rows = table(guide(), "| Side | Output tokens per tick")
    plans = schedules()
    tokens = sum(request.output_tokens for request in REQUESTS)

    for side, per_tick, wall, _, rate, _ in rows:
        plan = plans[int(side.split("-")[-1])]
        assert close(Fraction(tokens, len(plan.ticks)), per_tick, 2)
        # The wall time is rounded to a microsecond, so allow for that too.
        exact = tokens * 1000 / number(wall)
        assert abs(exact - number(rate)) <= Fraction(1, 20) + exact * Fraction(1, 10**6)


def test_the_cost_table_divides_each_declared_price_by_tokens_per_hour():
    rates = {
        row[0]: number(row[4])
        for row in table(guide(), "| Side | Output tokens per tick")
    }
    prices = [price.hourly for price in CONFIG.prices]

    for side, per_hour, first, second in table(
        guide(), "| Side | Output tokens per hour"
    ):
        assert abs(rates[side] * 3600 - number(per_hour)) <= 3600 * Fraction(1, 20)
        for price, shown in zip(prices, (first, second)):
            assert close(price * 10**6 / number(per_hour), shown, 4)


def test_the_model_table_is_the_day_61_model_of_the_pinned_config():
    rows = table(guide(), "| Batch size | Weight bytes per output token")
    models = batch_models(CONFIG, REQUESTS, schedules(), parameter_count(CONFIG.model))

    assert len(rows) == len(models)
    for row, model in zip(rows, models):
        assert row == [
            str(model["batch_size"]),
            f"{model['weight_bytes_per_output_token']:,.0f}",
            f"{model['decode_flops_per_byte']:.3f}",
            f"{model['kv_allocated_bytes']:,}",
            f"{model['kv_mean_resident_fraction']:.3f}",
            f"{model['kv_peak_resident_tokens']:,}",
        ]


@pytest.mark.parametrize("device", ["CPU, one thread", "MPS on the Apple GPU"])
def test_each_ttft_median_starts_at_the_prefill_tick_and_grows(device):
    text = guide()
    start = text.index(f"{device}. Load averages")
    rows = table(text[start:], "| Batch size | TTFT median")
    ticks = {row[0]: row[3] for row in table(text, "| Side | Decode tick median")}
    prefix = "cpu" if device.startswith("CPU") else "mps"

    assert [row[0] for row in rows] == ["1", "4", "16"]
    assert rows[0][1] == ticks[f"{prefix}-batch-1"]
    medians = [number(row[1]) for row in rows]
    assert medians == sorted(medians)


def test_the_tpot_text_names_both_causes_of_its_growth():
    text = guide()
    start = text.index("CPU, one thread. Load averages")
    tpot = [row[4] for row in table(text[start:], "| Batch size | TTFT median")]
    ticks = {row[0]: row for row in table(text, "| Side | Decode tick median")}
    sides = [f"cpu-batch-{size}" for size in CONFIG.load.batch_sizes]
    decode = [ticks[side][1] for side in sides]
    gaps = [f"{float(number(t) - number(d)):.3f}" for t, d in zip(tpot, decode)]
    words = flat(text)

    # Batch size 1 has no mixed tick, so only the decode ticks set its TPOT.
    assert ticks[sides[0]][4].split(", ")[1] == "0"
    assert number(gaps[0]) < number(gaps[1]) < number(gaps[2])
    assert f"{tpot[0]}, {tpot[1]} and {tpot[2]} ms on the CPU" in words
    assert f"grows from {decode[0]} ms to {decode[1]} ms and {decode[2]} ms" in words
    assert f"only {gaps[0]} ms above its decode tick median" in words
    assert f"the gap is {gaps[1]} ms and {gaps[2]} ms" in words


def test_the_weight_bytes_text_holds_only_while_every_slot_is_busy():
    largest = CONFIG.load.batch_sizes[-1]
    plan = schedules()[largest]

    # An average tick returns fewer tokens than slots, so the 1 / B share of
    # the weight bytes in the model rows holds for a step with every slot busy.
    assert Fraction(plan.total_tokens, len(plan.ticks)) < largest
    assert (
        "So with every slot busy, the weight bytes for each output token fall"
        in flat(guide())
    )


def test_the_mps_prefill_text_gives_both_probes():
    # The probe outputs stay outside the repository, so this test checks that
    # the guide gives the first probe as well as the second.
    text = flat(guide())

    assert "The first probe used 5 prompt lengths." in text
    assert "A second call of each length took 1.931 to 2.044 ms" in text
    assert "made the next call fast with 5 lengths, but not with 57 lengths" in text
    assert "The two probes also used engines of 16 and 1 slots" in text
    assert "also after a warmup with that length" not in text


def test_the_ratios_in_the_prose_follow_from_the_tables():
    text = flat(guide())
    rates = {
        row[0]: number(row[4])
        for row in table(guide(), "| Side | Output tokens per tick")
    }
    ticks = {
        row[0]: number(row[1]) for row in table(guide(), "| Side | Decode tick median")
    }

    for ratio, shown in (
        (ticks["cpu-batch-16"] / ticks["cpu-batch-1"], "3.68"),
        (rates["cpu-batch-16"] / rates["cpu-batch-1"], "2.87"),
        (ticks["mps-batch-16"] / ticks["mps-batch-1"], "1.97"),
        (rates["mps-batch-16"] / rates["mps-batch-1"], "4.33"),
        (rates["cpu-batch-1"] / rates["mps-batch-1"], "4.47"),
        (rates["cpu-batch-16"] / rates["mps-batch-16"], "2.96"),
    ):
        assert f"{shown} times" in text
        assert close(ratio, shown, 2)


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    report = json.loads(RECORDED_REPORT_JSON)
    before = [f"{value:.2f}" for value in report["host_load"]["before"]]
    config = report["config"]

    assert "a run at 02:47 IST on 2026-12-04 under the timing lock" in text
    assert f"load averages of {before[0]}, {before[1]} and {before[2]}" in text
    assert f"model of {report['model']['parameter_count']:,} parameters" in text
    assert f"{config['requests']['count']} requests" in text
    assert config["load"]["batch_sizes"] == [1, 2, 4]
    assert report["devices"]["run"] == ["cpu", "mps"]


def test_the_guide_names_every_declared_source():
    text = guide()

    for source in CONFIG.sources:
        assert source.url in text
        assert source.read_on == "2026-12-04"
    for price in CONFIG.prices:
        assert f"| {price.usd_per_hour.value} |" in text
    assert "vllm-project/vllm/blob/d7964f956acf9e871cd763fcac22d269647f820f" in text
    assert "https://docs.vllm.ai/en/latest/features/disagg_prefill/" in text


def test_the_guide_names_the_main_commit_of_the_pinned_run():
    # A CI checkout has one commit and no history, so this test pins the text
    # that read-only git and GitHub API checks of the two commits gave.
    text = flat(guide())

    for phrase in (
        "The pinned run started on 2026-12-04 at 02:50 IST at commit `f456515e`",
        "Commit `f456515e` is a commit of the local lab branch. Main and GitHub do "
        "not hold it.",
        "On main, commit `89dd5849` from pull request #120 has the same subject "
        "and author time.",
        "It makes the same change as `f456515e`, but on a later base, so its tree "
        "is different.",
        "The load-test modules, each module that they import, the config and the "
        "load-test tests are the same in both commits.",
    ):
        assert phrase in text, phrase


def test_the_guide_keeps_the_boundary_and_the_learner_work_honest():
    text = flat(guide())

    for phrase in (
        "Ajay must still watch the two Office Hours sessions.",
        "Ajay must still load-test a real vLLM server on a GPU host.",
        "Ajay must still start a real vLLM server on a GPU instance.",
        "This host is not either instance.",
        "It shows the arithmetic, not the cost of a token on that instance.",
        "No test depends on the platform name or the macOS version of the host.",
        "This lab runs no disaggregated prefill.",
    ):
        assert phrase in text
    assert all(
        MEASUREMENT_BOUNDARY[key] is False
        for key in ("vllm_used", "cuda_used", "cloud_instance_used")
    )
    for claim in ("vLLM ran", "on the A100 instance, the", "measured on an A100"):
        assert claim not in text
    assert ";" not in prose(guide())
    assert "/Users/" not in guide()


def test_on_mps_only_the_widest_prefill_tick_is_faster_than_on_the_cpu():
    ticks = {row[0]: row for row in table(guide(), "| Side | Decode tick median")}
    faster = []
    for size in CONFIG.load.batch_sizes:
        cpu, mps = ticks[f"cpu-batch-{size}"], ticks[f"mps-batch-{size}"]
        for column, kind in ((2, "mixed"), (3, "prefill")):
            if cpu[column] != "none" and number(mps[column]) <= number(cpu[column]):
                faster.append((kind, size))

    assert faster == [("prefill", CONFIG.load.batch_sizes[-1])]
    assert (
        "On MPS, a tick with a prefill costs more than on the CPU. The one exception "
        "is the prefill tick at batch size 16, which runs the first 16 prompts "
        "together."
    ) in flat(guide())


def test_the_rotation_text_names_the_side_before_each_side():
    plan = CONFIG.load
    names = [
        f"{device}-batch-{size}" for device in plan.devices for size in plan.batch_sizes
    ]
    count = len(names)
    # The warmup passes run first in side order, then the rotated timed passes.
    order = list(range(count)) + [
        index for repeat in range(plan.repeats) for index in side_order(count, repeat)
    ]
    before = {
        side: Counter(
            order[at - 1] for at in range(count, len(order)) if order[at] == side
        )
        for side in range(count)
    }

    for side in range(count):
        assert max(before[side].values()) == plan.repeats - 1
    mps = names.index("mps-batch-1")
    assert names[before[mps].most_common(1)[0][0]] == "cpu-batch-16"
    assert (
        f"in {plan.repeats - 1} of its {plan.repeats} timed passes, each side runs "
        "right after the same side, for example `mps-batch-1` after `cpu-batch-16`."
    ) in flat(guide())


def test_verify_needs_neither_torch_nor_os_getloadavg(tmp_path):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")
    code = (
        "import os, sys; del os.getloadavg; sys.modules['torch'] = None; "
        "from ai_journey.serve_load_cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "verify", "--report", str(path)],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == serve_load_cli.EXIT_OK, result.stderr
    assert result.stdout.startswith("verified_serve_load_measurement=")
    assert (
        "`verify` never imports torch and never calls `os.getloadavg`, so it runs on "
        "any host with NumPy."
    ) in flat(guide())
