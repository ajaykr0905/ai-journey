"""The Day 89 serving guide agrees with the code, the config and its tables.

The pinned report stays outside the repository, so these tests check what
the code and the config fix. ``PINNED_OUTPUTS_JSON`` holds the reference
outputs of the pinned run, and the chat prompts hold them. With them, the
tests rebuild every plan of the guide: each hit, eviction and prefill count.
The times come from the run alone, so the tests check how each table and
each sentence of the guide follows from them.
"""

import json
import re
import shlex
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ai_journey import radix_serve_cli
from ai_journey.memory_access_report import DIGEST_FIELD
from ai_journey.radix_serve_bench import ROTATION_RULE, all_sides, side_order
from ai_journey.radix_serve_config import MODES, load_config, request_count
from ai_journey.radix_serve_report import MEASUREMENT_BOUNDARY, rebuild_workloads
from ai_journey.radix_serve_schedule import plan_pass
from ai_journey.radix_serve_stats import admission_prefill, mean
from ai_journey.radix_serve_verify import _parameters
from ai_journey.radix_serve_workload import outputs_sha256
from test_radix_serve_recorded import RECORDED_REPORT_JSON

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "radix-serve-lab.md"
COMMAND = ["python", "-m", "ai_journey.radix_serve_cli"]
PINNED = "config/day-89-radix-serve.json"
CONFIG = load_config(ROOT / PINNED)
NAMES = [workload.name for workload in CONFIG.workloads.workloads]
BATCHES = CONFIG.load.batch_sizes
# The report seal of the pinned run: its report_sha256 field, the SHA-256 of
# its canonical JSON without that field. The file bytes have another SHA-256.
PINNED_SHA256 = "8c789203a09ae01f58adf8cd078f8526975687b9597b7020f71a26e49752a69a"
PINNED_FILE_SHA256 = "aea7eb9ec0c9e3ff0ce5f082b0bc89e28eb3a438f610f6fc855e39c5a31ae832"
CPU_TIMES = "CPU, one thread. Load averages"
MPS_TIMES = "MPS on the Apple GPU. Load averages"
CPU_CHANGES = "CPU, one thread:"
MPS_CHANGES = "MPS on the Apple GPU:"

# The reference outputs of the pinned run, one list for each workload.
PINNED_OUTPUTS_JSON = (
    '{"shared-system-prompt":[[395,137,464,447,312,151,206],[33,411,490,298,396,6'
    "9,312,116],[185,163,490,461,69,116,115],[229,69,363,313,116,115,396],[74,191"
    ",343,490,395,60,298],[323,435,137,464,447,312,151,206],[234,74,309,464,447,1"
    "63,13,184],[323,435,137,464],[191,343,490,395,60,298],[343,484,346,334,411,7"
    "4,196],[194,395,180,46,93],[490,461,69,116,115,121,456,313],[92,137,377,396,"
    "270],[13,115,121,461,69],[461,13,115,191,195],[343,490,395,60,42,221,50,393]"
    ",[490,461,69,116,115,121,93],[266,343,490,411],[60,42,221,147],[137,464,447,"
    "163],[451,374,445,298,69,312,116,115],[115,435,115,191,195],[260,490,115,191"
    ',195,266],[142,121,461,69,116]],"multi-turn-chat":[[298,271,370,479,363,343,'
    "64],[115,15,21,115,393,115,115],[13,115,108,108],[298,6,185,298,396,6],[343,"
    "435,260,266,142,260,403,218],[462,121,267,221,185,395,48,221],[298,423,479,4"
    "79,479,451],[21,147,437,15,382,322],[351,265,218,174],[6,6,93,195,298,298],["
    "48,385,393,393],[25,435,446,48,13,376,42],[218,308,446,266,461,490,363,343],"
    "[10,115,393,265,13,115,137,118],[218,356,313,116,115,56,218,56],[298,274,298"
    ",185,458,298],[435,51,395,396,496],[298,234,116,266,88,48],[194,158,347,370]"
    ",[331,111,380,115,93,382,382,115],[115,331,161,108,363,115,405,108],[93,115,"
    '298,313,298,6],[435,312,234,46,375,288,435,441],[69,298,234,13,42,446]],"few'
    '-shot":[[116,115,191,93,239,429,459,331],[227,115,479,108,260],[115,479,479,'
    "479,363,308,248],[33,33,227,115],[308,267,239,45],[427,116,115,479,108,461],"
    "[152,86,508,108,389],[298,427,458,298,185,42],[161,479,325,340,479,470,456,5"
    "08],[479,479,470,427,325,116,115],[115,85,351,265],[115,108,115,298,427,185,"
    "42],[325,116,115,191,195,456,427,185],[115,479,13,115,191,93,239],[357,377,3"
    "89,479],[268,325,108,325],[495,25,325,108,325,160,479,325],[325,108,325,160,"
    "479,325,340],[479,479,343,479,325],[453,427,21,308],[108,115,298,427,185,21,"
    '427,458],[115,160,437,116],[18,115,331,266],[115,298,427,325,116,115]],"cont'
    'rol":[[114,87,510,347],[396,6,108,115,479],[490,479,439,255,351],[356,46,375'
    ",427,435,115],[6,185,458,69,456],[111,21,147,479,479,479],[111,313,229,156],"
    "[33,196,196,196,196,422],[115,433,377,396,6,351,464,115],[267,88,234,351,502"
    "],[260,339,33,453,255],[308,446,185,115,137,265],[375,446,458,115,455,427,46"
    "2],[121,437,115,385,137,265],[156,242,423,298,56,266,88,74],[385,137,265,13,"
    "115,393,265],[221,69,82,185,458],[265,13,411,56,453,479,479,265],[479,204,14"
    "1,487,315],[494,141,185,21],[437,115,422,13,343,323,462],[411,147,411,298,35"
    "6,174,382,50],[33,69,378,422,13,479,154,458],[479,299,12,115,422,13,185,115]"
    "]}"
)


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


def table(text, header, after=None):
    """The cells of the first table whose header starts with ``header``.

    With ``after``, the search starts at that text, so two tables with one
    header stay apart.
    """

    if after is not None:
        text = text[text.index(after) :]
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


def workloads():
    outputs = json.loads(PINNED_OUTPUTS_JSON)
    return rebuild_workloads(
        CONFIG,
        tuple(tuple(tuple(item) for item in outputs[name]) for name in NAMES),
    )


def plans():
    capacity = CONFIG.cache.capacity_tokens
    return {
        (workload.name, mode, size): plan_pass(workload, size, mode, capacity)
        for workload in workloads()
        for mode in MODES
        for size in BATCHES
    }


def saved_tokens(plan_map, name, mode, size):
    base = mean(admission_prefill(plan_map[(name, "no-reuse", size)]))
    return base - mean(admission_prefill(plan_map[(name, mode, size)]))


def test_the_documented_commands_parse_and_use_the_pinned_config():
    run, verify = (
        radix_serve_cli.build_parser().parse_args(argv) for argv in documented(guide())
    )

    assert (run.command, verify.command) == ("run", "verify")
    assert str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    assert run.require_mps is True
    assert f"the program name `{radix_serve_cli.PROG}`" in flat(guide())


def test_the_guide_states_the_exit_codes_and_the_prefixes():
    text = flat(guide())

    for phrase in (
        "- 0: the command succeeded.",
        "- 1: the command read a report, but the report failed verification.",
        "A run also gives 2 when a pass returns other tokens or leaves its plan.",
        "- 3: this host cannot run torch or cannot read its load averages, or the "
        "run requires MPS and MPS cannot run.",
        "- 130: a SIGINT stopped the command.",
        "`radix_serve_measurement=`",
        "`radix_serve_synthetic_timing=`",
        "`verify` never imports torch and never calls `os.getloadavg`",
    ):
        assert phrase in text
    assert radix_serve_cli.EXIT_REJECTED == 1
    assert radix_serve_cli.EXIT_INVALID == 2
    assert radix_serve_cli.EXIT_UNAVAILABLE == 3
    assert radix_serve_cli.EXIT_INTERRUPTED == 130


def test_the_guide_states_the_declared_shapes_of_the_pinned_config():
    text = flat(guide())
    spec = CONFIG.model
    per_token = 2 * spec.layer_count * spec.embedding_dim * 4
    pooled = {request_count(item) for item in CONFIG.workloads.workloads}

    assert f"untrained decoder of {_parameters(CONFIG):,} parameters" in text
    assert (
        f"It has {spec.layer_count} layers, {spec.head_count} heads, "
        f"{spec.embedding_dim} channels, a vocabulary of {spec.vocab_size} and a "
        f"context of {spec.block_size}."
    ) in text
    assert f"Each slot holds {CONFIG.slot_tokens} tokens" in text
    assert f"One token of KV takes {per_token:,} bytes" in text
    assert f"more than {CONFIG.cache.capacity_tokens} tokens, it cuts" in text
    sides = all_sides(CONFIG, CONFIG.load.devices)
    assert f"So the pinned config has {len(sides)} sides" in text
    assert pooled == {24}
    assert (
        f"Each side pools the {24 * CONFIG.load.repeats} requests of its "
        f"{CONFIG.load.repeats} timed passes."
    ) in text
    assert BATCHES == (1, 4, 8) and CONFIG.load.cpu_threads == 1


def test_the_workload_table_matches_the_pinned_outputs():
    rows = table(guide(), "| Workload | Requests")
    built = workloads()

    assert [row[0] for row in rows] == NAMES
    for row, workload in zip(rows, built):
        assert row[1:4] == [
            str(len(workload.requests)),
            f"{workload.prompt_tokens:,}",
            str(workload.output_tokens),
        ]
        assert len(row[5]) == 12
        assert outputs_sha256(workload.outputs).startswith(row[5])


def test_the_hit_table_is_the_plan_of_each_side():
    rows = table(guide(), "| Workload | Batch size | Hit tokens")
    found = plans()
    expected = []
    for name in NAMES:
        for size in BATCHES:
            fcfs = found[(name, "reuse-fcfs", size)]
            lpm = found[(name, "reuse-lpm", size)]
            expected.append(
                [
                    name,
                    str(size),
                    f"{sum(fcfs.hit_tokens):,}",
                    f"{sum(lpm.hit_tokens):,}",
                    f"{sum(fcfs.hit_tokens) / fcfs.prompt_tokens:.3f}",
                    f"{sum(lpm.hit_tokens) / lpm.prompt_tokens:.3f}",
                    f"{fcfs.evicted_tokens:,}",
                    f"{lpm.evicted_tokens:,}",
                ]
            )

    assert rows == expected


def test_each_shared_prompt_hit_is_the_whole_system_prompt():
    spec = CONFIG.workloads.workloads[0]
    found = plans()

    for size in BATCHES:
        for mode in MODES[1:]:
            hits = found[("shared-system-prompt", mode, size)].hit_tokens
            assert hits == (0,) * size + (spec.system_tokens,) * (spec.requests - size)
    assert (
        "the hits are `(24 - B) * 160` tokens: 3,680 at batch size 1 and 2,560 at "
        "batch size 8."
    ) in flat(guide())


def test_the_chat_text_follows_the_plans():
    chat = workloads()[1]
    found = plans()
    fcfs = found[("multi-turn-chat", "reuse-fcfs", 1)]
    lpm = found[("multi-turn-chat", "reuse-lpm", 1)]
    order = [index for tick in lpm.schedule.ticks for index in tick.admitted]
    fourth = [
        fcfs.hit_tokens[index]
        for index, request in enumerate(chat.requests)
        if request.request_id.endswith("turn-03")
    ]
    text = flat(guide())

    # At batch size 1, longest-prefix-first runs each chat to its end.
    assert [chat.requests[index].request_id for index in order] == [
        f"chat-{conversation:02d}-turn-{turn:02d}"
        for conversation in range(6)
        for turn in range(4)
    ]
    assert fourth == [36, 22, 8, 0, 0, 0]
    assert "The hits of the fourth turns fell to 36, 22, 8, 0, 0 and 0 tokens." in text
    assert max(BATCHES) > 6
    assert "At batch size 8, all 6 conversations run at once" in text


def test_the_few_shot_text_follows_the_plans():
    found = plans()
    fcfs = found[("few-shot", "reuse-fcfs", 8)]
    lpm = found[("few-shot", "reuse-lpm", 8)]
    late = lpm.schedule.ticks[12].admitted
    text = flat(guide())

    assert len(late) == 4 and [lpm.hit_tokens[index] for index in late] == [0] * 4
    assert [fcfs.hit_tokens[index] for index in late] == [124, 23, 124, 124]
    assert "So four requests waited until tick 12, and none of them had a hit" in text
    assert "the same four requests had hits of 124, 23, 124 and 124 tokens" in text


def test_each_timing_table_has_every_side_and_divides_the_tokens_by_the_wall():
    tokens = {workload.name: workload.output_tokens for workload in workloads()}
    names = [
        f"{name}-{mode}-batch-{size}"
        for name in NAMES
        for mode in MODES
        for size in BATCHES
    ]

    for marker in (CPU_TIMES, MPS_TIMES):
        rows = table(guide(), "| Side | TTFT median", after=marker)
        assert [row[0] for row in rows] == names
        for side, ttft, ttft_p90, _, tpot, tpot_p90, _, wall, rate in rows:
            assert number(ttft) <= number(ttft_p90)
            assert number(tpot) <= number(tpot_p90)
            workload = next(name for name in NAMES if side.startswith(f"{name}-"))
            exact = tokens[workload] * 1000 / number(wall)
            slack = Fraction(1, 20) + exact * Fraction(1, 2000) / number(wall)
            assert abs(exact - number(rate)) <= slack


def test_the_cpu_timing_text_follows_from_its_table():
    rows = {row[0]: row for row in table(guide(), "| Side | TTFT median", CPU_TIMES)}
    found = plans()
    text = flat(guide())
    none = rows["shared-system-prompt-no-reuse-batch-1"]
    fcfs = rows["shared-system-prompt-reuse-fcfs-batch-1"]
    ratio = number(fcfs[8]) / number(none[8])

    assert (none[1], fcfs[1]) == ("7.852", "2.227")
    assert close(ratio, "2.01", 2) and "2.01 times the output throughput" in text
    assert "1095.7 tokens/s against 544.5 at batch size 1" in text
    control = [rows[f"control-{mode}-batch-1"][8] for mode in MODES]
    assert control == ["690.2", "724.1", "713.5"]
    tpot = [number(row[4]) for side, row in rows.items() if side.endswith("batch-1")]
    assert (min(tpot), max(tpot)) == (number("0.594"), number("0.654"))
    assert "stay between 0.594 ms and 0.654 ms in every mode" in text
    # A batch of one never decodes and admits in one tick.
    for name in NAMES:
        for mode in MODES:
            ticks = found[(name, mode, 1)].schedule.ticks
            assert all(tick.kind != "mixed" for tick in ticks)
    shared = [rows[f"shared-system-prompt-{mode}-batch-8"][4] for mode in MODES[:2]]
    assert shared == ["7.877", "3.428"]
    mps = table(guide(), "| Side | TTFT median", MPS_TIMES)
    first = [number(row[1]) for row in mps if row[0].endswith("batch-1")]
    assert (min(first), max(first)) == (number("5.497"), number("7.152"))
    assert "every TTFT median at batch size 1 is between 5.497 and 7.152 ms" in text


def test_the_fits_and_the_explanations_follow_from_the_plans():
    text = guide()
    fits = {
        (row[0], int(row[1])): row
        for row in table(text, "| Device | Batch size | Points")
    }
    found = plans()
    points = sum(request_count(item) for item in CONFIG.workloads.workloads)
    keys = [
        (name, size, mode) for size in BATCHES for name in NAMES for mode in MODES[1:]
    ]

    assert list(fits) == [
        (device, size) for device in CONFIG.load.devices for size in BATCHES
    ]
    assert {row[2] for row in fits.values()} == {str(points * CONFIG.load.repeats)}
    for device, marker in (("cpu", CPU_CHANGES), ("mps", MPS_CHANGES)):
        rows = table(text, "| Workload | Batch size | Mode | Saved", after=marker)
        assert [(row[0], int(row[1]), row[2]) for row in rows] == keys
        for name, size, mode, saved, measured, predicted, residual in rows:
            exact = saved_tokens(found, name, mode, int(size))
            slope = number(fits[(device, int(size))][3])
            assert close(exact, saved, 2)
            assert abs(number(predicted) + slope * exact / 1000) <= Fraction(7, 10**4)
            gap = number(residual) - (number(measured) - number(predicted))
            assert abs(gap) <= Fraction(15, 10**4)


def test_the_cpu_explanation_text_follows_from_its_tables():
    text = flat(guide())
    rows = table(guide(), "| Workload | Batch size | Mode | Saved", CPU_CHANGES)
    fits = [row for row in table(guide(), "| Device | Batch size") if row[0] == "cpu"]
    shared = [row for row in rows if row[0] != "control"]
    ratios = [number(row[4]) / number(row[5]) for row in shared]
    residuals = [number(row[6]) for row in shared]
    control = [number(row[4]) for row in rows if row[0] == "control"]

    assert len(shared) == 18
    assert all(number(row[4]) < 0 < number(row[6]) for row in shared)
    assert (round(min(ratios) * 100), round(max(ratios) * 100)) == (22, 85)
    assert "The measured drop is 22 to 85 percent of the predicted drop." in text
    assert (min(residuals), max(residuals)) == (number("0.518"), number("3.845"))
    assert "from 0.518 ms to 3.845 ms in these rows" in text
    assert (min(control), max(control)) == (number("-1.078"), number("-0.084"))
    assert "by -1.078 ms to -0.084 ms at the three batch sizes" in text
    r_squared = sorted(row[5] for row in fits)
    slopes = sorted((row[3] for row in fits), key=number)
    assert f"Its r squared is {r_squared[0]} to {r_squared[-1]}" in text
    assert f"from {slopes[0]} us to {slopes[-1]} us" in text


def sides_before():
    """The side of the pass right before each timed pass of each side.

    The bench runs the warmup passes of each side first, in side order. Then
    repeat ``r`` visits the sides in the order of ``side_order``.
    """

    plan = CONFIG.load
    names = [side.name for side in all_sides(CONFIG, plan.devices)]
    runs = [name for name in names for _ in range(plan.warmup)]
    start = len(runs)
    for repeat in range(plan.repeats):
        runs.extend(names[index] for index in side_order(len(names), repeat))
    found = {}
    for place in range(start, len(runs)):
        found.setdefault(runs[place], []).append(runs[place - 1])
    return found


def test_each_side_runs_after_nearly_the_same_side_in_each_repeat():
    before = sides_before()
    same = Counter(max(Counter(names).values()) for names in before.values())
    text = flat(guide())

    assert "in side order" in ROTATION_RULE
    assert "side (r + k) mod S for k = 0 .. S - 1" in ROTATION_RULE
    assert {len(names) for names in before.values()} == {CONFIG.load.repeats}
    assert same == {7: 66, 6: 6}
    for phrase in (
        "So each of 66 of the 72 sides runs right after the same side in all 7 of "
        "its timed passes. Each of the other 6 sides does so in 6 of its 7 timed "
        "passes.",
        "So the rotation keeps nearly the same pass before each side.",
        "- the effect of the pass that runs before each side",
        "- Each side runs after nearly the same side in each repeat.",
    ):
        assert phrase in text


def test_the_control_rows_cannot_give_the_cost_of_the_tree_work():
    found = plans()
    before = sides_before()
    text = flat(guide())

    for size in BATCHES:
        none, *reuse = (found[("control", mode, size)] for mode in MODES)
        for plan in reuse:
            assert [tick.admitted for tick in plan.schedule.ticks] == [
                tick.admitted for tick in none.schedule.ticks
            ]
            assert plan.tick_prefill_tokens == none.tick_prefill_tokens
            assert sum(plan.hit_tokens) == 0 < plan.evicted_tokens
        for mode in MODES:
            assert len(set(before[f"cpu-control-{mode}-batch-{size}"])) == 1
    assert set(before["cpu-control-no-reuse-batch-1"]) == {
        "cpu-few-shot-reuse-lpm-batch-8"
    }
    assert set(before["cpu-control-reuse-fcfs-batch-1"]) == {
        "cpu-control-no-reuse-batch-8"
    }
    for phrase in (
        "So at each batch size, a reuse side of `control` runs the same ticks and "
        "the same prefill as the no-reuse side. It also does the tree work.",
        "For example, `control-no-reuse-batch-1` always runs after "
        "`few-shot-reuse-lpm-batch-8`, but `control-reuse-fcfs-batch-1` always runs "
        "after `control-no-reuse-batch-8`.",
        "So each control change holds the cost of the tree work, the effect of the "
        "passes before the sides and the host noise.",
        "This run cannot split these parts, so it does not give the cost of the "
        "tree work.",
        "So the reuse sides of `control` do the tree work with no hit. The TTFT "
        "section below shows why their times do not give the cost of that work.",
    ):
        assert phrase in text
    assert "the tree work alone did not make TTFT longer" not in text
    assert "show what the tree work costs" not in text


def test_the_extrapolation_text_counts_the_reuse_admissions():
    found = plans()
    smallest = min(
        x for name in NAMES for x in admission_prefill(found[(name, "no-reuse", 1)])
    )
    reuse = [
        x
        for name in NAMES[:3]
        for mode in MODES[1:]
        for x in admission_prefill(found[(name, mode, 1)])
    ]

    assert (smallest, len(reuse), sum(x < smallest for x in reuse)) == (34, 144, 110)
    assert (
        "At batch size 1, 110 of the 144 reuse admissions of these three workloads "
        "prefill fewer tokens than the smallest no-reuse prefill, 34 tokens."
    ) in flat(guide())


def padded_share(plan, workload):
    """The pad share of the prefill grids of one pass.

    ``prefill_from`` embeds one grid for each admission tick: one row for
    each admitted request, as wide as the longest uncached suffix. The
    engine test counts these grids, and ``x`` of the fit counts only the
    real suffix tokens.
    """

    grid = real = 0
    for tick in plan.schedule.ticks:
        if tick.admitted:
            sizes = [
                len(workload.requests[index].prompt) - plan.hit_tokens[index]
                for index in tick.admitted
            ]
            grid += len(sizes) * max(sizes)
            real += sum(sizes)
    assert real == sum(plan.tick_prefill_tokens)
    return Fraction(grid - real, grid)


def test_the_explanation_counts_the_pads_of_each_batched_prefill():
    found = plans()
    built = {workload.name: workload for workload in workloads()}
    share = {key: padded_share(plan, built[key[0]]) for key, plan in found.items()}
    text = flat(guide())

    assert all(share[(name, mode, 1)] == 0 for name in NAMES for mode in MODES)
    assert close(100 * share[("control", "no-reuse", 8)], "25.5", 1)
    assert close(100 * share[("shared-system-prompt", "no-reuse", 8)], "2.9", 1)
    for phrase in (
        "`x` is the real prefill tokens of its admission tick",
        "`prefill_from` pads each admitted suffix to the longest suffix of its tick, "
        "and each layer also computes the pad positions.",
        "At batch size 1, a tick has no pads.",
        "At batch size 8, the pads take 25.5 percent of the prefill positions of a "
        "`control` pass. Without reuse, they take 2.9 percent of a "
        "`shared-system-prompt` pass.",
        "- the pad positions of each batched prefill, which `x` does not count",
        "The report does not keep this refit, and the verifier does not recompute it.",
    ):
        assert phrase in text
    assert "So the slope is the time of one prefill token." not in text
    rows = table(guide(), "| Workload | Batch size | Mode | Saved", CPU_CHANGES)
    batched = [number(row[6]) for row in rows if row[0] != "control" and row[1] != "1"]
    assert len(batched) == 12
    assert (min(batched), max(batched)) == (number("1.440"), number("3.845"))
    assert "The line of the report gives 1.440 ms to 3.845 ms for them." in text
    saved = saved_tokens(found, "shared-system-prompt", "reuse-fcfs", 8)
    system = CONFIG.workloads.workloads[0].system_tokens
    assert close(saved, "253.33", 2) and saved > system == 160
    assert "253.33 tokens, is more than the 160 tokens of one system prompt" in text


def test_the_mps_explanation_text_follows_from_its_tables():
    text = flat(guide())
    rows = table(guide(), "| Workload | Batch size | Mode | Saved", MPS_CHANGES)
    fits = [row for row in table(guide(), "| Device | Batch size") if row[0] == "mps"]
    shared = [row for row in rows if row[0] != "control"]
    measured = [number(row[4]) for row in shared]
    predicted = [abs(number(row[5])) for row in shared]
    control = [number(row[4]) for row in rows if row[0] == "control"]

    assert [row[5] for row in fits] == ["0.019", "0.326", "0.412"]
    assert (
        "Its r squared is 0.019 at batch size 1, 0.326 at batch size 4 and 0.412 at "
        "batch size 8."
    ) in text
    assert (min(measured), max(measured)) == (number("-5.079"), number("2.357"))
    assert (min(control), max(control)) == (number("-1.835"), number("1.637"))
    assert (min(predicted), max(predicted)) == (number("0.652"), number("4.063"))
    assert "the predicted changes, 0.652 ms to 4.063 ms in size" in text
    assert (
        "These unexplained changes hold the costs of the residual list above. In "
        "a control row, these costs are the tree work, the effect of the passes "
        "before the sides and the noise of this host."
    ) in text
    assert "So the noise is about as large" not in text


def test_the_memory_table_follows_from_the_plans():
    rows = table(guide(), "| Workload | Mode | Full recompute KV")
    found = plans()
    size = max(BATCHES)
    spec = CONFIG.model
    per_token = 2 * spec.layer_count * spec.embedding_dim * 4
    text = flat(guide())

    assert [(row[0], row[1]) for row in rows] == [
        (name, mode) for name in NAMES for mode in MODES
    ]
    growth = []
    for name, mode, full, computed, reused, peak, start, top in rows:
        counts = found[(name, mode, size)].to_mapping()
        assert [full, computed, reused, peak] == [
            f"{counts[key] * per_token:,}"
            for key in (
                "prompt_tokens",
                "computed_prefill_tokens",
                "hit_tokens",
                "peak_cached_tokens",
            )
        ]
        if mode != "no-reuse":
            growth.append(number(top) - number(start))
    tree = CONFIG.cache.capacity_tokens * per_token
    assert (min(growth), max(growth)) == (4_522_496, 5_448_192)
    assert max(growth) - tree == 1_253_888
    assert f"The tree held 512 tokens, {tree:,} bytes" in text
    assert "4,522,496 to 5,448,192 bytes above the start" in text
    assert "at most 1,253,888 bytes more" in text
    # The tree fills on every reuse side, so its peak is its capacity.
    for (_, mode, _), plan in found.items():
        if mode != "no-reuse":
            assert max(plan.tick_cached_tokens) == CONFIG.cache.capacity_tokens
    saved = found[("shared-system-prompt", "reuse-fcfs", size)].to_mapping()
    assert f"{saved['hit_tokens'] * per_token:,} bytes of KV" in text


def test_the_guide_names_the_pinned_report_and_its_counts():
    text = flat(guide())
    plan = CONFIG.load
    sides = all_sides(CONFIG, plan.devices)
    passes = (plan.warmup + plan.repeats) * len(sides)
    sequences = sum(
        request_count(CONFIG.workloads.workloads[NAMES.index(side.workload)])
        for side in sides
    ) * (plan.warmup + plan.repeats)

    assert DIGEST_FIELD == "report_sha256"
    assert f"Its report seal (`report_sha256`) is `{PINNED_SHA256}`." in text
    assert f"the 553,218-byte report file is `{PINNED_FILE_SHA256}`." in text
    for phrase in (
        "Its last line starts with `radix_serve_measurement=` and the report seal.",
        "The seal is the `report_sha256` field: the SHA-256 of the canonical JSON "
        "of the report without that field. It is not the SHA-256 of the report file.",
    ):
        assert phrase in text
    assert "has the SHA-256" not in text
    assert "the SHA-256 of the report." not in text
    for phrase in (
        "After that run, the lab code changed only in its docstrings and in one "
        "rule. That rule refuses a stand-in load reader for a measurement.",
        "The `run` command always reads `os.getloadavg`, so the rule does not "
        "change a run of the command.",
    ):
        assert phrase in text
    counts = f"It compared the tokens of {passes} passes and {sequences:,} sequences"
    assert counts in text
    assert f"of its {plan.max_runtime_seconds} s budget" in text
    assert "under the shared timing lock" in text


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    report = json.loads(RECORDED_REPORT_JSON)
    before = [f"{value:.2f}" for value in report["host_load"]["before"]]

    assert "A run on 2026-12-06 at 11:01 IST under the timing lock made it." in text
    assert f"were {before[0]}, {before[1]} and {before[2]}." in text
    assert f"a decoder of {report['model']['parameter_count']:,} parameters" in text
    assert report["config"]["load"]["batch_sizes"] == [2]
    assert report["devices"]["run"] == ["cpu", "mps"]
    assert "at batch size 2 on the CPU and MPS" in text


def test_the_guide_keeps_the_boundary_and_the_learner_work_honest():
    text = flat(guide())

    for phrase in (
        "Ajay must still watch the two talks.",
        "Ajay must still benchmark vLLM against SGLang on the same model and on "
        "real GPU hardware",
        "Ajay must still publish that comparison.",
        "This lab runs neither SGLang nor vLLM.",
        "No number here is an SGLang, vLLM, CUDA, NVIDIA or cloud number.",
        "No test depends on the platform name, the macOS version or the torch "
        "version of the host.",
        "This run cannot assign an MPS change of TTFT to the prefill savings.",
    ):
        assert phrase in text
    for key in ("sglang_used", "vllm_used", "cuda_used", "cloud_instance_used"):
        assert MEASUREMENT_BOUNDARY[key] is False
    for claim in ("SGLang ran", "vLLM ran", "measured on an A100", "Ajay benchmarked"):
        assert claim not in text
    assert ";" not in prose(guide())
    assert "/Users/" not in guide()
