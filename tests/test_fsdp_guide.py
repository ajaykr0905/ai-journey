"""Tests that the Day 84 guide states what the code and the config hold."""

import re
import shlex
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from ai_journey import fsdp_cli
from ai_journey.fsdp_comm import step_volume
from ai_journey.fsdp_config import STRATEGIES, load_config
from ai_journey.fsdp_fit import size_decisions
from ai_journey.fsdp_memory import gigabyte_text, paper_check, rank_states
from ai_journey.fsdp_report import LABELS
from ai_journey.fsdp_shard import expected_rank_record, sharding_section
from ai_journey.matmul_model_traffic import decimal_text

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "fsdp-sharding-lab.md"
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
COMMAND = ["python", "-m", "ai_journey.fsdp_cli"]


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def table_rows(header):
    """Return the cells of each row of the table whose header starts so."""

    lines = guide().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def documented_commands():
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", guide(), flags=re.DOTALL):
        for line in block.splitlines():
            words = shlex.split(line)
            if words[: len(COMMAND)] == COMMAND:
                commands.append(words[len(COMMAND) :])
    return commands


def test_the_documented_commands_parse_and_chain():
    parser = fsdp_cli.build_parser()
    commands = documented_commands()
    parsed = [parser.parse_args(argv) for argv in commands]
    assert [argv[0] for argv in commands] == ["model", "verify", "shard", "verify"]
    assert parsed[1].report == parsed[0].output
    assert parsed[3].report == parsed[2].output
    assert {item.config for item in parsed} == {Path("config/day-84-fsdp-model.json")}
    for code in range(4):
        assert f"- {code}: " in guide()
    for label in LABELS:
        assert f"`{label}`" in guide()


def test_the_byte_table_is_the_config():
    states = load_config(CONFIG).model_states
    rows = table_rows("| Family | Bytes per parameter |")
    assert [int(row[1]) for row in rows] == [
        states.bytes_per_parameter(family)
        for family in ("parameters", "gradients", "optimizer_states")
    ]
    assert [row[2] for row in rows] == ["ZeRO-3", "ZeRO-2", "ZeRO-1"]
    assert '"Mixed-precision Adam has K=12."' in guide()


def test_the_strategy_table_names_each_fsdp_strategy():
    config = load_config(CONFIG)
    rows = table_rows("| Strategy | Paper name |")
    assert [row[1] for row in rows] == [
        config.strategy(key).paper_name for key in STRATEGIES
    ]
    assert [row[2].strip("`") for row in rows] == [
        config.strategy(key).fsdp_strategy or "none" for key in STRATEGIES
    ]


def test_the_guide_says_that_zero_1_rows_are_not_the_zero_optimizer_layout():
    """The padded ZeRO-1 bytes are the paper's Pos, not the torch optimizer's."""

    config = load_config(CONFIG)
    text = flat(guide())
    assert (
        "That is not the layout or the schedule of `ZeroRedundancyOptimizer`." in text
    )
    assert "The memory table below pads them as one flat parameter" in text
    for part in config.fit.note("zero_optimizer_partition").states.split(" ... "):
        assert f'"{part}"' in text
    sync = "each rank will broadcast its parameters to all other peers"
    assert sync in config.fit.note("zero_optimizer_sync").states
    assert f'"{sync}"' in text


def test_the_memory_table_is_the_model_output():
    config = load_config(CONFIG)
    expected = [
        [size.label, str(world)]
        + [
            gigabyte_text(
                config, rank_states(config, key, size.parameters, world).padded_bytes
            )
            for key in STRATEGIES
        ]
        for size in config.model_sizes
        for world in config.world_sizes
    ]
    assert table_rows("| Parameters | World size | DDP | ZeRO-1 |") == expected


def test_the_volume_tables_are_the_model_output():
    config = load_config(CONFIG)
    factors = [
        [
            str(world),
            decimal_text(Fraction(2 * (world - 1), world), 4),
            decimal_text(Fraction(3 * (world - 1), world), 4),
        ]
        for world in config.world_sizes
    ]
    assert table_rows("| World size | DDP, ZeRO-1, ZeRO-2 | ZeRO-3 |") == factors
    volumes = [
        [
            size.label,
            str(world),
            gigabyte_text(
                config, step_volume(config, "ddp", size.parameters, world).padded_bytes
            ),
            gigabyte_text(
                config,
                step_volume(config, "zero-3", size.parameters, world).padded_bytes,
            ),
        ]
        for size in config.model_sizes
        for world in config.world_sizes
    ]
    assert table_rows("| Parameters | World size | DDP, ZeRO-1, ZeRO-2 |") == volumes
    for key in ("zero-1", "zero-2"):
        assert all(
            step_volume(config, key, size.parameters, world).padded_bytes
            == step_volume(config, "ddp", size.parameters, world).padded_bytes
            for size in config.model_sizes
            for world in config.world_sizes
        )


def test_the_padding_table_and_the_example_are_the_simulation():
    sharding = load_config(CONFIG).sharding
    padding = {
        (item["case"], item["world_size"]): item["padding"]
        for item in sharding_section(sharding)["cases"]
    }
    expected = [
        [f"`{case.key}`"] + [str(padding[(case.key, world)]) for world in (2, 3, 4)]
        for case in sharding.cases
    ]
    assert table_rows("| Case | World size 2 |") == expected
    unit = expected_rank_record(sharding, sharding.case("fsdp1-full-shard"), 3, 2)
    record = unit["units"][0]
    assert record["infos"][4] == [True, 0, 9, 12, 20]
    assert "`[True, 0, 9, 12, 20]`" in guide()
    assert record["shard_numel_padded"] == 2 and record["sharded_numel"] == 18


def test_the_decision_table_is_the_fit_output():
    config = load_config(CONFIG)
    expected = [
        [
            row["label"],
            gigabyte_text(config, row["replica_bytes"]),
            row["decision"],
        ]
        + [
            "none"
            if row["smallest_world_size"][key] is None
            else str(row["smallest_world_size"][key])
            for key in ("zero-1", "zero-2", "zero-3")
        ]
        for row in size_decisions(config)
    ]
    assert table_rows("| Parameters | DDP replica, GB | Decision |") == expected
    approaches = [row[0] for row in table_rows("| Approach | Each rank holds |")]
    assert approaches == ["DDP", "FSDP", "RPC"]


def test_the_paper_check_and_the_rules_are_stated_as_declared():
    config = load_config(CONFIG)
    forms = paper_check(config)["forms"]
    text = flat(guide())
    assert (
        f"The check finds {forms['exact']} exact values, {forms['rounded']} "
        f"rounded values and {forms['truncated']} truncated values."
    ) in text
    assert "the model gives 4187.5 GB for the 1T model" in text
    for approach in ("DDP", "FSDP"):
        assert config.fit.rule(approach).states in text
    assert '"provides mechanisms for multi-machine model training"' in text
    assert config.fit.note("rpc_status").states in text
    assert "disable initial bucketing by using maxsize" in (
        config.fit.note("ddp_initial_one_bucket").states
    )
    assert (
        '"disable initial bucketing by using maxsize (put all params in one '
        'bucket initially)"'
    ) in text
    assert "After the first iteration, it's OK to rebuild buckets" in (
        config.fit.note("ddp_bucket_rebuild").states
    )
    assert '"After the first iteration, it\'s OK to rebuild buckets"' in text
    for source in config.sources:
        if source.url is not None:
            assert f"<{source.url}>" in guide()
        else:
            assert f"`{source.installed.path}`" in text


def test_the_guide_claims_no_more_rounding_than_the_check_shows():
    """A rounded value that cutting the digits also gives shows neither rule."""

    check = paper_check(load_config(CONFIG))
    both = 0
    for item in check["figure_1"] + check["table_1"]:
        if item["printed_form"] != "rounded":
            continue
        printed = item["printed_gigabytes"]
        places = len(printed.split(".")[1]) if "." in printed else 0
        model = Fraction(
            item["model_gigabytes"]["numerator"],
            item["model_gigabytes"]["denominator"],
        )
        both += Fraction(int(model * 10**places), 10**places) == Fraction(printed)
    text = flat(guide())
    assert both == 8
    assert (
        f"Cutting the digits also gives {both} of the "
        f"{check['forms']['rounded']} rounded values." in text
    )
    assert "Thus these 8 values do not show which rule the paper used." in text


def test_the_exit_codes_say_what_each_command_writes():
    text = flat(guide())
    assert (
        "When the paper check fails or a rank does not match, `model` and "
        "`shard` still write the report. When the verifier rejects a report, "
        "the command writes nothing."
    ) in text
    assert "never one that the verifier rejects" in flat(fsdp_cli.__doc__)


def test_the_guide_says_that_a_loaded_host_hurts_timing():
    text = flat(guide())
    assert "A loaded host makes timing and scaling numbers worse and noisier." in text


def test_the_guide_states_the_boundary_and_the_pending_learner_work():
    text = flat(guide())
    assert "Ajay must still watch both talks." in text
    assert (
        "Ajay must still train a small model with DDP on 2 GPUs, measure its "
        "scaling efficiency and explain why it is not 2x."
    ) in text
    for talk in load_config(CONFIG).talks:
        title = talk.title.removesuffix(" (SHARCNET HPC talk)")
        assert f'Ajay must still watch "{title}".' in text
    assert "Nothing here ran on a GPU." in text
    assert "The memory numbers are a model of model states only" in text
    assert "It measured no memory size and no time." in text
    assert "No row makes a speed claim." in text


def test_the_run_record_names_the_config_of_the_run():
    """A changed config needs a new recorded run, so the guide names its digest."""

    digest = sha256(CONFIG.read_bytes()).hexdigest()
    text = flat(guide())
    assert f"It used the config with the SHA-256 `{digest}`." in text
    assert (
        "A match needs the same JSON type in each field and the same bits in "
        "each float value."
    ) in text
