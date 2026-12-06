"""Tests that the Day 89 guide states what the simulator, the report and the config hold."""

import re
import shlex
import tomllib
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import radix_cache_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.prefix_cache_config import load_config as load_day87
from ai_journey.radix_cache_compare import CASES
from ai_journey.radix_cache_config import load_config, read_workloads
from ai_journey.radix_cache_report import build_report, seal_report
from ai_journey.radix_cache_runs import RadixSide, run_requests
from ai_journey.radix_cache_schedule import (
    COLD_ID,
    STARVATION_CACHE,
    STARVATION_OUTPUT,
    STARVATION_PREFIX,
    STARVATION_SUFFIX,
    THEOREM_SEGMENTS,
    starvation_requests,
)
from ai_journey.radix_cache_tree import EXAMPLE_STEPS, edge_text

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/radix-cache-scheduling-lab.md"
PATH = ROOT / "config/day-89-radix-cache.json"
CONFIG = load_config(PATH)
REFERENCE, DAY87 = read_workloads(CONFIG, PATH.parent)
GRID = DAY87.grid
COMMAND = ["python", "-m", "ai_journey.radix_cache_cli"]
PAPER_HEADER = "| Key | Section | Words from the paper |"
EXAMPLE_HEADER = (
    "| Time | Step | Hit tokens | Computed tokens | Inserted tokens | Split | "
    "Evicted | Tree after the step | Free | Evictable | Protected | Private |"
)
CASE_REQUEST_HEADER = "| Case | Request | Prompt | Output | Waits for |"
CASE_HEADER = "| Case | Cache | Hit tokens of each request | Evicted tokens | Peak cached tokens |"
WORKLOAD_HEADER = (
    "| Workload | Requests | Prompt tokens | Output tokens | Longest request |"
)
COMPARE_HEADER = (
    "| Workload | Cache tokens | Cache | Hit rate | Saved prefill tokens | "
    "Peak used slots | Peak cached tokens | Evicted tokens | Admission waits | Steps |"
)
COST_HEADER = "| Cost | Microseconds | Status | Basis |"
SCHEDULE_HEADER = (
    "| Workload | Cache tokens | Cache | Order | Hit rate | Computed prefill tokens | "
    "Simulated seconds | Output tokens per simulated second | Longest wait steps | "
    "Total wait steps |"
)
ORDER_HEADER = (
    "| Cache | More hits | Same hits | Fewer hits | Higher throughput | "
    "Longer longest wait |"
)
THEOREM_HEADER = (
    "| Order | Computed prefill tokens | Hit tokens | Hit rate | Reaches the bound |"
)
STARVATION_HEADER = (
    "| Hot requests | Order | Cold wait steps | Longest wait steps | Hit tokens | "
    "Computed prefill tokens | Steps |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def tables(header):
    """Return the rows of every table under ``header``, as lists of cells."""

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


def ratio(value):
    return Fraction(value["numerator"], value["denominator"])


def rate(value, places=3):
    return decimal_text(ratio(value), places)


def ids(values):
    return ", ".join(str(value) for value in values) or "none"


@pytest.fixture(scope="module")
def report():
    return seal_report(build_report(CONFIG, REFERENCE))


def runs_by_key(report, section):
    return {
        (run["workload"], run["cache_tokens"], run["cache"], run["order"]): run
        for run in report[section]["runs"]
    }


# The rows that the guide must show, built from the report and the config.


def example_rows(report):
    rows = []
    steps = report["tree_example"]["steps"]
    assert [step["time"] for step in steps] == [item.time for item in EXAMPLE_STEPS]
    for step, planned in zip(steps, EXAMPLE_STEPS):
        name, operation = step["request"], step["operation"]
        if operation == "admit":
            what = f"admit {name}, {step['prompt_tokens']} prompt tokens"
        elif operation == "decode":
            count = step["decode_tokens"]
            what = f"decode {name}, {count} token{'s' if count != 1 else ''}"
        elif operation == "finish":
            what = f"finish {name}"
        else:
            what = f"evict {planned.count} tokens"
        hit = str(step["hit_tokens"]) if operation == "admit" else "-"
        computed = str(step["computed_tokens"]) if operation == "admit" else "-"
        inserted = str(step["inserted_tokens"]) if operation == "finish" else "-"
        split = ", ".join(f"{upper} / {lower}" for upper, lower in step["splits"])
        rows.append(
            [
                str(step["time"]),
                what,
                hit,
                computed,
                inserted,
                split or "none",
                ids(step["evicted"]),
                f"`{step['tree']}`",
                str(step["free_tokens"]),
                str(step["evictable_tokens"]),
                str(step["protected_tokens"]),
                str(step["private_tokens"]),
            ]
        )
    return rows


def case_request_rows(report):
    return [
        [
            case["name"],
            item["request"],
            edge_text(item["prompt"]),
            edge_text(item["output"]),
            item["after"] or "none",
        ]
        for case in report["cases"]
        for item in case["requests"]
    ]


def case_rows(report):
    return [
        [
            case["name"],
            side["cache"],
            ids(side["hit_tokens"]),
            str(side["evicted_tokens"]),
            str(side["peak_cached_tokens"]),
        ]
        for case in report["cases"]
        for side in case["sides"]
    ]


def workload_rows(report):
    return [
        [
            item["name"],
            str(item["requests"]),
            str(item["prompt_tokens"]),
            str(item["output_tokens"]),
            str(item["longest_request_tokens"]),
        ]
        for item in report["compare"]["workloads"]
    ]


def compare_rows(report):
    return [
        [
            run["workload"],
            str(run["cache_tokens"]),
            run["cache"],
            rate(run["hit_rate"]),
            str(run["hit_tokens"]),
            str(run["peak_used_slots"]),
            str(run["peak_cached_tokens"]),
            str(run["evicted_tokens"]),
            str(run["admission_waits"]),
            str(run["steps"]),
        ]
        for run in report["compare"]["runs"]
    ]


def saved_header():
    runs = len(GRID.workloads) * len(GRID.cache_tokens)
    return f"| Cache | Saved prefill tokens in its {runs} runs |"


def saved_rows(report):
    saved = report["summary"]["saved_prefill_tokens"]
    return [[side, str(saved[side])] for side in report["compare"]["sides"]]


def cost_rows():
    costs = CONFIG.to_mapping()["costs"]
    return [
        [name, item["value"], item["status"], item["basis"]]
        for name, item in costs.items()
    ]


def schedule_rows(report):
    return [
        [
            run["workload"],
            str(run["cache_tokens"]),
            run["cache"],
            run["order"],
            rate(run["hit_rate"]),
            str(run["computed_prefill_tokens"]),
            rate(run["simulated_seconds"]),
            rate(run["output_tokens_per_simulated_second"], 1),
            str(run["max_wait_steps"]),
            str(run["total_wait_steps"]),
        ]
        for run in report["schedule"]["runs"]
    ]


def order_rows(report):
    changes = report["summary"]["lspf_against_fcfs"]
    return [
        [
            side,
            *(
                str(changes[side][key])
                for key in (
                    "more_hits",
                    "same_hits",
                    "fewer_hits",
                    "higher_throughput",
                    "longer_max_wait",
                )
            ),
        ]
        for side in report["schedule"]["sides"]
    ]


def theorem_rows(report):
    return [
        [
            row["order"],
            str(row["computed_prefill_tokens"]),
            str(row["hit_tokens"]),
            rate(row["hit_rate"]),
            "yes" if row["reaches_bound"] else "no",
        ]
        for row in report["schedule"]["theorem"]["orders"]
    ]


def starvation_rows(report):
    return [
        [
            str(row["hot_requests"]),
            row["order"],
            str(row["cold_wait_steps"]),
            str(row["max_wait_steps"]),
            str(row["hit_tokens"]),
            str(row["computed_prefill_tokens"]),
            str(row["steps"]),
        ]
        for row in report["schedule"]["starvation"]
    ]


def print_tables(report):
    """Print the generated tables of the guide, to paste after a change of the lab.

    The paper table is not here: it quotes parts of the config statements.
    """

    for header, rows in (
        (EXAMPLE_HEADER, example_rows(report)),
        (CASE_REQUEST_HEADER, case_request_rows(report)),
        (CASE_HEADER, case_rows(report)),
        (WORKLOAD_HEADER, workload_rows(report)),
        (COMPARE_HEADER, compare_rows(report)),
        (saved_header(), saved_rows(report)),
        (COST_HEADER, cost_rows()),
        (SCHEDULE_HEADER, schedule_rows(report)),
        (ORDER_HEADER, order_rows(report)),
        (THEOREM_HEADER, theorem_rows(report)),
        (STARVATION_HEADER, starvation_rows(report)),
    ):
        print(header)
        print("|" + "---|" * header.count(" | ") + "---|")
        for row in rows:
            print("| " + " | ".join(row) + " |")
        print()


# The tests.


def test_every_documented_command_parses_and_names_real_files():
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", guide(), flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            for start in range(len(words)):
                if words[start : start + len(COMMAND)] == COMMAND:
                    commands.append(words[start + len(COMMAND) :])

    assert [words[0] for words in commands] == [
        "simulate",
        "compare",
        "compare",
        "schedule",
        "verify",
    ]
    for words in commands:
        radix_cache_cli.build_parser().parse_args(words)
        if "--config" in words:
            assert (ROOT / words[words.index("--config") + 1]).is_file()
        if "--output" in words:
            assert words[words.index("--output") + 1].startswith("/tmp/")
    assert f"`{radix_cache_cli.PROG}`" in guide()
    # The console script of the package runs the same parser as the module.
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["scripts"]
    assert scripts[radix_cache_cli.PROG] == "ai_journey.radix_cache_cli:main"
    assert "An install of the package adds a console script of that name" in (
        flat(guide())
    )


def test_the_paper_table_quotes_the_config_in_its_order():
    (rows,) = tables(PAPER_HEADER)
    expected = {item.key: item for item in CONFIG.paper_statements}

    assert [row[0] for row in rows] == [item.key for item in CONFIG.paper_statements]
    for key, section, words in rows:
        assert section == expected[key].section
        quote = words.strip('"')
        assert words == f'"{quote}"' and quote in expected[key].states
    source = CONFIG.source("sglang-paper")
    text = flat(guide())
    assert source.url in text and source.read_on in text
    assert "arXiv:2312.07104v2" in text
    # The prose names the same footnote as the config.
    footnote = CONFIG.paper("output-recompute").section.rsplit(" ", 1)[1]
    assert f"Footnote {footnote} of the paper notes that" in text
    assert len(re.findall(r"Footnote [0-9]", text)) == 1
    # The v2 PDF counts the author note, but its HTML page does not.
    assert f"The number {footnote} comes from the v2 PDF." in text
    assert (
        "The HTML page of v2 does not count the author note, so it gives this "
        f"note the number {int(footnote) - 1}."
    ) in text


def test_the_random_runs_that_the_guide_names_mix_those_steps():
    source = (ROOT / "tests/test_radix_cache_tree.py").read_text(encoding="utf-8")
    (steps,) = re.findall(r"operation = rng\.choice\(\s*\((.*?)\)\s*\)", source, re.S)
    text = flat(guide())

    assert set(re.findall(r'"(\w+)"', steps)) == {
        "admit",
        "decode",
        "finish",
        "match",
        "peek",
        "evict",
    }
    assert (
        "Each run mixes admit, decode, finish, match, peek and evict steps on a "
        "small vocabulary"
    ) in text
    assert "rng.randint(1, 3)" in source


def test_the_worked_example_is_the_simulator_output(report):
    (rows,) = tables(EXAMPLE_HEADER)
    example = report["tree_example"]
    steps = {step["time"]: step for step in example["steps"]}
    text = flat(guide())

    assert rows == example_rows(report)
    assert f"a pool of {example['cache_tokens']} tokens" in text
    assert f"the insert rule `{example['insert_rule']}`" in text
    assert (
        f"Over the {len(steps)} steps, {example['hit_tokens']} of "
        f"{example['prompt_tokens']} prompt tokens hit, so the hit rate is "
        f"{rate(example['hit_rate'])}"
    ) in text
    assert (
        f"{example['splits']} splits, {example['evicted_nodes']} evicted nodes "
        f"with {example['evicted_tokens']} tokens and "
        f"{example['duplicate_tokens']} duplicate token"
    ) in text
    facts = radix_cache_cli.EXAMPLE_FACTS
    assert f"`example facts_matching={len(facts)}/{len(facts)}`" in text
    # Each fact that simulate checks has its own line in the guide.
    for name, time, _, _ in facts:
        assert f"At time {time}," in text, name
    # The numbers of each line, from the steps of the replay.
    assert (steps[4]["hit_tokens"], steps[4]["prompt_tokens"]) == (10, 12)
    assert "At time 4, r2 hits all 10 cached tokens of chat 1." in text
    assert "Its prompt has 12 tokens, so the cap allows a hit of 11." in text
    assert steps[7]["splits"] == [["1-6", "11-14"]]
    assert "At time 7, r3 shares only the system prompt 1-6." in text
    assert (steps[8]["computed_tokens"], steps[7]["free_tokens"]) == (8, 6)
    assert steps[8]["evicted"] == ["21-24"] and steps[10]["evicted"] == ["11-14"]
    assert "At time 8, r4 needs 8 slots and finds 6 free." in text
    assert (steps[13]["hit_tokens"], steps[13]["prompt_tokens"]) == (9, 10)
    assert steps[13]["splits"] == [["31-33", "34"]]
    assert "The hit stops at 9 tokens, and the match splits 31-34 into 31-33" in text
    assert steps[15]["duplicate_tokens"] == 1
    assert steps[16]["evicted"] == ["41-50"] and EXAMPLE_STEPS[-1].count == 5
    assert steps[16]["free_tokens"] - steps[15]["free_tokens"] == 10
    assert "the explicit eviction of 5 tokens takes the least recently used" in text
    assert "so the eviction frees 10 tokens" in text


def test_the_case_tables_are_the_case_runs(report):
    assert tables(CASE_REQUEST_HEADER) == [case_request_rows(report)]
    assert tables(CASE_HEADER) == [case_rows(report)]
    assert [case.name for case in CASES] == [c["name"] for c in report["cases"]]
    assert {case["block_size"] for case in report["cases"]} == {4}
    text = flat(guide())
    hits = report["summary"]["case_hit_tokens"]
    cases = {case.name: case.requests for case in CASES}

    def shared(name):
        first, second = (spec.prompt for spec in cases[name][:2])
        return next(
            i for i, pair in enumerate(zip(first, second)) if len(set(pair)) > 1
        )

    assert "The block side uses block size 4." in text
    assert shared("prefix-ends-inside-a-block") == 6
    assert hits["prefix-ends-inside-a-block"] == {
        "block-4": 4,
        "radix-finish": 6,
        "radix-prefill": 6,
    }
    assert "r2 shares 6 tokens with r1" in text
    assert "The block cache hits 4 of the 6 shared tokens" in text
    assert len(cases["fully-cached-prompt"][1].prompt) == 16
    assert hits["fully-cached-prompt"] == {
        "block-4": 12,
        "radix-finish": 15,
        "radix-prefill": 15,
    }
    assert "r2 sends the 16 tokens of r1 again" in text
    assert "15 of 16 tokens on the radix cache and 12 on the block cache" in text
    assert cases["partial-last-block"][0].output[-1] == 9
    assert hits["partial-last-block"] == {
        "block-4": 8,
        "radix-finish": 9,
        "radix-prefill": 9,
    }
    assert "The radix cache hits 9 tokens and the block cache 8" in text
    assert shared("same-step-sharing") == 8
    assert hits["same-step-sharing"] == {
        "block-4": 8,
        "radix-finish": 0,
        "radix-prefill": 8,
    }
    assert "start in the same step and share 8 tokens" in text
    assert "With the rule `finish`, r2 hits nothing" in text
    leaf = {side["cache"]: side for side in report["cases"][4]["sides"]}
    first, second, _ = cases["whole-leaf-eviction"]
    assert first.total_tokens == 24 and second.total_tokens == 6
    assert report["cases"][4]["cache_tokens"] - first.total_tokens == 4
    assert "r2 needs 6 slots and finds 4 free" in text
    assert (
        leaf["radix-finish"]["evicted_tokens"],
        leaf["block-4"]["evicted_tokens"],
    ) == (
        24,
        8,
    )
    assert leaf["radix-prefill"]["evicted_tokens"] == len(first.output) == 4
    assert leaf["radix-prefill"]["hit_tokens"] == [0, 0, 19]
    assert leaf["block-4"]["hit_tokens"] == [0, 0, 16]
    assert "the whole leaf of 24 tokens" in text
    assert "r3 hits 19 tokens with the rule `prefill` and 16 on the block cache" in text


def test_the_workload_and_comparison_tables_are_the_grid(report):
    assert tables(WORKLOAD_HEADER) == [workload_rows(report)]
    assert tables(COMPARE_HEADER) == [compare_rows(report)]
    assert tables(saved_header()) == [saved_rows(report)]
    text = flat(guide())
    summary = report["summary"]

    assert report["compare"]["sides"] == [
        "block-16",
        "block-64",
        "radix-finish",
        "radix-prefill",
    ]
    assert f"up to {GRID.max_running} running requests" in text
    assert f"the Day 87 limit of {GRID.max_running}" in text
    assert f"seed {GRID.seed}" in text
    assert "the block sizes 16 and 64" in text and GRID.block_sizes == (16, 64)
    sizes = ", ".join(str(tokens) for tokens in GRID.cache_tokens[:-1])
    assert f"cache sizes of {sizes} and {GRID.cache_tokens[-1]} tokens" in text
    tokens, size = GRID.cache_tokens[0], GRID.block_sizes[0]
    assert (
        f"a block cache of {tokens} tokens at block size {size} has "
        f"{tokens // size} blocks. A radix cache of {tokens} tokens has {tokens} "
        "pages of one token."
    ) in text
    # The table shows evicted tokens: the other counts change unit by side.
    rule = " ".join(report["rules"]["counts"].split())
    assert "evicted blocks on a block side and evicted nodes on a radix side" in rule
    assert "The report rule `counts` names the unit of each count" in text
    assert "A block side counts evictions and duplicates in blocks." in text
    assert "The radix cache counts evicted nodes and duplicate tokens." in text
    assert summary["compare_runs_matching_cold_kv"] == summary["compare_runs"]
    assert f"All {summary['compare_runs']} runs read the same stand-ins" in text
    saved = summary["saved_prefill_tokens"]
    assert max(saved, key=saved.get) == "radix-prefill"
    assert min(saved, key=saved.get) == "radix-finish"
    assert "the rule `prefill` saves the most prefill tokens" in text
    assert "The rule `finish` saves the fewest." in text


def requests_of(name):
    (workload,) = [item for item in GRID.workloads if item.name == name]
    return workload, workload.build(GRID.seed, GRID.vocab_size)


def radix_run(name, tokens, rule, order):
    _, requests = requests_of(name)
    side = RadixSide(tokens, rule)
    record = run_requests(
        requests, side, workload=name, order=order, max_running=GRID.max_running
    )
    return requests, side, record


def test_the_comparison_findings_quote_the_runs(report):
    runs = runs_by_key(report, "compare")
    text = flat(guide())
    workload, requests = requests_of("shared-system-prompt")
    system = workload.system_tokens

    def run(name, tokens, cache):
        return runs[(name, tokens, cache, "fcfs")]

    # One token pages keep the whole system prompt, 16-token blocks 688 tokens.
    sharers = len(requests) - 1
    assert run("shared-system-prompt", 8192, "radix-prefill")["hit_tokens"] == (
        sharers * system
    )
    assert run("shared-system-prompt", 8192, "block-16")["hit_tokens"] == (
        sharers * (system // 16 * 16)
    )
    assert (
        f"{sharers} requests hit all {system} system tokens: "
        f"{sharers * system} tokens"
    ) in text
    assert (
        f"Block size 16 hits {system // 16 * 16} of them: "
        f"{sharers * (system // 16 * 16)} tokens"
    ) in text
    # With the rule finish, the requests of the first step share nothing.
    for tokens, starters in ((8192, 8), (32768, 8), (4096, 4)):
        _, side, record = radix_run("shared-system-prompt", tokens, "finish", "fcfs")
        cold = [name for name, hit in side.hits.items() if hit == 0]
        assert len(cold) == starters
        assert all(record.waits[name] == 0 for name in cold)
        assert record.counts["hit_tokens"] == (len(requests) - starters) * system
        assert (
            record.to_mapping()["hit_tokens"]
            == run("shared-system-prompt", tokens, "radix-finish")["hit_tokens"]
        )
    assert (
        "At 8192 and 32768 cache tokens, all 8 requests of step 0 compute the system "
        "prompt, so only 40 requests hit it: 28000 tokens."
    ) in text
    assert (
        "At 4096 tokens, only 4 requests fit in step 0, so 44 requests hit it" in text
    )
    assert run("shared-system-prompt", 4096, "radix-finish")["admission_waits"] == 81
    assert "the run has 81 admission waits" in text
    # Few-shot on a tight cache: private copies of the templates.
    finish, prefill = (
        run("few-shot", 4096, f"radix-{rule}") for rule in ("finish", "prefill")
    )
    assert (finish["hit_tokens"], prefill["hit_tokens"]) == (9665, 21399)
    assert (finish["duplicates"], prefill["duplicates"]) == (1832, 0)
    assert (finish["evicted_tokens"], prefill["evicted_tokens"]) == (19207, 8313)
    assert (
        "the rule `finish` hits 9665 tokens and the rule `prefill` 21399 tokens"
    ) in text
    assert "the tree frees 1832 duplicate tokens at finish" in text
    assert (
        "The rule `finish` evicts 19207 tokens, and the rule `prefill` evicts 8313."
    ) in text
    # The radix pool fills at 4096 tokens. No block side reaches its size.
    for (name, tokens, cache, _), item in runs.items():
        if tokens == 4096:
            full = item["peak_cached_tokens"] == tokens
            assert full == cache.startswith("radix-"), (name, cache)
    assert (
        "At 4096 tokens, the radix cache fills the whole pool in each workload, "
        "and no block run reaches 4096 cached tokens."
    ) in text
    chat = run("multi-turn-chat", 32768, "radix-finish")["hit_tokens"]
    blocks = run("multi-turn-chat", 32768, "block-16")["hit_tokens"]
    assert (chat, blocks) == (28314, 28016)
    assert "multi-turn chat at 32768 tokens hits 28314 tokens against 28016" in text


def test_the_schedule_tables_are_the_report(report):
    assert tables(COST_HEADER) == [cost_rows()]
    assert tables(SCHEDULE_HEADER) == [schedule_rows(report)]
    assert tables(ORDER_HEADER) == [order_rows(report)]
    assert tables(THEOREM_HEADER) == [theorem_rows(report)]
    assert tables(STARVATION_HEADER) == [starvation_rows(report)]
    text = flat(guide())
    costs = CONFIG.token_costs

    assert costs.decode_microseconds == 10 * costs.prefill_microseconds
    assert "one decode token costs as much as 10 prefill tokens" in text
    prefill, decode = (item.value for item in CONFIG.costs)
    assert (
        f"`seconds = ({prefill} x computed prefill tokens + {decode} x decode "
        "tokens) / 10^6`"
    ) in text
    # The model has no step cost: the throughput rises only with the hits.
    runs = runs_by_key(report, "schedule")
    for (name, tokens, cache, order), lspf in runs.items():
        if order != "lspf":
            continue
        fcfs = runs[(name, tokens, cache, "fcfs")]
        faster = ratio(lspf["output_tokens_per_simulated_second"]) > ratio(
            fcfs["output_tokens_per_simulated_second"]
        )
        assert faster == (lspf["hit_tokens"] > fcfs["hit_tokens"])
    assert "the throughput rises in exactly the pairs where the hits rise" in text


def test_the_scheduling_findings_hold(report):
    runs = runs_by_key(report, "schedule")
    text = flat(guide())

    # A shared system prompt gives each request the same hit: no change.
    for (name, tokens, cache, order), item in runs.items():
        if name == "shared-system-prompt" and order == "lspf":
            twin = runs[(name, tokens, cache, "fcfs")]
            assert {**item, "order": "fcfs"} == twin
    assert "the two orders give the same run" in text
    fcfs = runs[("multi-turn-chat", 4096, "radix-finish", "fcfs")]
    lspf = runs[("multi-turn-chat", 4096, "radix-finish", "lspf")]
    assert 2.5 < lspf["hit_tokens"] / fcfs["hit_tokens"] < 3
    assert (rate(fcfs["hit_rate"]), rate(lspf["hit_rate"])) == ("0.254", "0.748")
    assert (fcfs["max_wait_steps"], lspf["max_wait_steps"]) == (346, 575)
    assert (fcfs["total_wait_steps"], lspf["total_wait_steps"]) == (4088, 2447)
    assert (rate(fcfs["simulated_seconds"]), rate(lspf["simulated_seconds"])) == (
        "4.176",
        "3.370",
    )
    assert "nearly triples the hit rate, from 0.254 to 0.748" in text
    assert "The time falls from 4.176 to 3.370 simulated seconds." in text
    assert "The order lowers the total wait from 4088 to 2447 steps" in text
    assert "but the longest wait grows from 346 to 575 steps" in text
    tight = {
        rule: [runs[("few-shot", 4096, f"radix-{rule}", o)] for o in ("fcfs", "lspf")]
        for rule in ("finish", "prefill")
    }
    assert [rate(item["hit_rate"]) for item in tight["finish"]] == ["0.298", "0.735"]
    assert [rate(item["hit_rate"]) for item in tight["prefill"]] == ["0.659", "0.773"]
    assert "the hit rate of the rule `finish` from 0.298 to 0.735" in text
    assert "the hit rate of the rule `prefill` from 0.659 to 0.773" in text
    for tokens in (8192, 32768):
        lost = [runs[("few-shot", tokens, "radix-finish", o)] for o in ("fcfs", "lspf")]
        assert [rate(item["hit_rate"]) for item in lost] == ["0.718", "0.682"]
    assert "the order lowers the hit rate of the rule `finish` from 0.718 to 0.682" in (
        text
    )
    changes = report["summary"]["lspf_against_fcfs"]
    assert changes["radix-prefill"]["fewer_hits"] == 0
    assert changes["radix-finish"]["fewer_hits"] == 2
    assert "With the rule `prefill`, the order never lowers the hits." in text
    assert "With the rule `finish`, the order can lower the hits." in text


def template_groups(side, record, workload, requests):
    """Return, for each few-shot template, its requests: start, output, hit."""

    templates = [
        workload.template(GRID.seed, GRID.vocab_size, k)
        for k in range(workload.templates)
    ]
    groups = []
    for template in templates:
        groups.append(
            sorted(
                (
                    record.waits[spec.request_id],
                    len(spec.output),
                    side.hits[spec.request_id] >= len(template),
                    spec.request_id,
                )
                for spec in requests
                if spec.prompt[: len(template)] == template
            )
        )
    return templates, groups


@pytest.mark.parametrize("tokens", (8192, 32768))
def test_the_order_holds_back_one_template_until_its_requests_run_together(tokens):
    workload, requests = requests_of("few-shot")
    found = {}
    for rule in ("finish", "prefill"):
        for order in ("fcfs", "lspf"):
            _, side, record = radix_run("few-shot", tokens, rule, order)
            found[(rule, order)] = template_groups(side, record, workload, requests)
    templates, held = found[("finish", "lspf")]
    (index,) = [k for k, group in enumerate(held) if not any(row[2] for row in group)]
    group = held[index]
    others = [row for k, rows in enumerate(held) if k != index for row in rows]
    text = flat(guide())

    assert len(templates[index]) == 579 and len(group) == 5
    # No request of the template is among the first arrivals of step 0.
    early = {spec.request_id for spec in requests[: GRID.max_running]}
    assert not early & {row[3] for row in group}
    # Every other request starts first: the hit of these five stays 0.
    assert max(row[0] for row in others) < group[0][0]
    assert (group[0][0], group[-1][0]) == (132, 142)
    # No request of the template finishes before the last of them starts.
    assert min(start + output for start, output, *_ in group) > group[-1][0]
    hits = {
        key: sum(row[2] for row in groups[index]) for key, (_, groups) in found.items()
    }
    assert hits == {
        ("finish", "fcfs"): 3,
        ("finish", "lspf"): 0,
        ("prefill", "fcfs"): 4,
        ("prefill", "lspf"): 4,
    }
    assert "Five requests share one template of 579 tokens." in text
    assert f"None of them is among the first {GRID.max_running} requests" in text
    assert "The order puts them behind every other request." in text
    assert "They start between steps 132 and 142" in text
    assert "none of them finishes before the last one starts" in text
    assert "none of the five hits the template" in text
    assert "In arrival order, 3 of the 5 hit it" in text
    assert "With the rule `prefill`, 4 of the 5 hit it in both orders" in text


def test_the_theorem_and_starvation_findings_hold(report):
    theorem = report["schedule"]["theorem"]
    rows = {row["order"]: row for row in theorem["orders"]}
    text = flat(guide())
    a, b, c = theorem["fanout"]
    first, second, third = THEOREM_SEGMENTS

    assert (
        theorem["edge_tokens_bound"] == a * first + a * b * second + a * b * c * third
    )
    assert (
        f"{a} x {first} + {a * b} x {second} + {a * b * c} x {third} = "
        f"{theorem['edge_tokens_bound']}"
    ) in text
    assert (
        f"The batch has {theorem['requests']} requests with "
        f"{theorem['prompt_tokens']} prompt tokens"
    ) in text
    assert f"The tree has {a} first segments of {first} tokens." in text
    assert (
        f"Each has {b} second segments of {second} tokens, and each of those has "
        f"{c} leaves of {third} tokens."
    ) in text
    assert f"Each request decodes {theorem['output_tokens']} tokens." in text
    assert theorem["cache_tokens"] == sum(THEOREM_SEGMENTS) + theorem["output_tokens"]
    assert f"a cache of {theorem['cache_tokens']} tokens holds the longest" in text
    assert f"optimal hit rate is {rate(theorem['optimal_hit_rate'])}" in text
    assert rows["lspf"]["computed_prefill_tokens"] == theorem["edge_tokens_bound"]
    assert f"computes exactly {theorem['edge_tokens_bound']} tokens" in text
    assert (
        f"Arrival order computes {rows['fcfs']['computed_prefill_tokens']} tokens."
    ) in text
    starvation = report["schedule"]["starvation"]
    hot = sorted({row["hot_requests"] for row in starvation})
    assert hot == [2, 4, 8, 16]
    by_key = {(row["hot_requests"], row["order"]): row for row in starvation}
    for n in hot:
        fcfs, lspf = by_key[(n, "fcfs")], by_key[(n, "lspf")]
        assert fcfs["cold_wait_steps"] == STARVATION_OUTPUT
        assert lspf["cold_wait_steps"] == STARVATION_OUTPUT * n
        assert fcfs["max_wait_steps"] == lspf["max_wait_steps"] == STARVATION_OUTPUT * n
        assert lspf["hit_tokens"] - fcfs["hit_tokens"] == STARVATION_PREFIX
        # Who has the longest wait: the last arrival, or the cold request.
        holders = {}
        for order in ("fcfs", "lspf"):
            record = run_requests(
                starvation_requests(n),
                RadixSide(STARVATION_CACHE, "finish"),
                workload="starvation",
                order=order,
                max_running=1,
            )
            top = max(record.waits.values())
            holders[order] = [k for k, v in record.waits.items() if v == top]
        assert holders == {
            "fcfs": [starvation_requests(n)[-1].request_id],
            "lspf": [COLD_ID],
        }
    assert (
        f"Each hot request has a shared prefix of {STARVATION_PREFIX} tokens and "
        f"{STARVATION_SUFFIX} tokens of its own"
    ) in text
    assert (
        f"The cold request has {STARVATION_PREFIX + STARVATION_SUFFIX} tokens that "
        "share nothing."
    ) in text
    assert f"The cache holds {STARVATION_CACHE} tokens" in text
    assert f"each request decodes {STARVATION_OUTPUT} tokens" in text
    assert "the cold request waits 4 steps for any n" in text
    assert "it waits 4n steps: 8, 16, 32 and 64" in text
    assert "The longest wait is 4n steps in both orders." in text
    assert "saves 64 hit tokens, one prefill of the shared prefix" in text


def test_the_report_digest_is_a_fresh_build(report):
    text = flat(guide())

    assert f"`{report['report_sha256']}`" in text
    assert "The field `report_sha256` holds the seal." in text
    assert "The seal is not the SHA-256 of the report file." in text
    assert report["summary"]["schedule_runs"] == len(report["schedule"]["runs"])
    assert report["summary"]["schedule_runs_matching_cold_kv"] == 36


# Every quotation in the guide comes from a source that the lab pins.
TALKS = (
    "SGLang Performance Optimization",
    "The Evolution of Multi-GPU Inference in vLLM",
)
# The notes and the exercise of the tracker, as the curriculum states them.
TRACKER = (
    "RadixAttention, scheduler design, and how SGLang differs from vLLM.",
    "Benchmark vLLM vs SGLang on the same model and hardware. Publish the "
    "comparison.",
)


def test_every_quotation_comes_from_a_pinned_source():
    day87 = load_day87(ROOT / "config/day-87-prefix-cache.json")
    pinned = [item.states for item in CONFIG.paper_statements]
    pinned += [item.title for item in CONFIG.sources]
    pinned += [item.title for item in day87.sources]
    pinned += [*TALKS, *TRACKER]
    prose = re.sub(r"```.*?```", "", guide(), flags=re.DOTALL)
    quotes = re.findall(r'"([^"]+)"', flat(prose))

    assert len(quotes) > 20
    for quote in quotes:
        assert any(quote in source for source in pinned), quote


def test_the_reading_notes_cite_the_sources_they_use():
    text = flat(guide())
    day87 = load_day87(ROOT / "config/day-87-prefix-cache.json")

    assert day87.source("vllm-prefix-caching").url in text
    assert "docs/prefix-cache-disaggregation-lab.md" in text
    assert (ROOT / "docs/prefix-cache-disaggregation-lab.md").is_file()
    assert CONFIG.paper("vllm-baseline").states in text
    assert "vLLM v0.2.5" in CONFIG.paper("vllm-baseline").states
    assert "The paper compares SGLang with vLLM v0.2.5." in text
    assert "96%" in CONFIG.paper("near-optimal").states
    assert CONFIG.paper("near-optimal").section == "6.2"
    assert "Section 6.2 of the paper reports that its cache-aware order reaches 96" in (
        text
    )
    assert "This guide states nothing from the two talks." in text


def test_the_guide_names_the_exit_codes_and_the_ci_job():
    text = flat(guide())
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert (radix_cache_cli.EXIT_OK, radix_cache_cli.EXIT_REJECTED) == (0, 1)
    assert radix_cache_cli.EXIT_INVALID == 2
    for line in (
        "- 0: success.",
        "- 1: a run or a report failed its check.",
        "- 2: a usage error",
    ):
        assert line in guide()
    assert "so this lab never returns 3" in text
    assert ci.count("\n  radix-cache-contracts:\n") == 1
    assert "The CI job `radix-cache-contracts` runs the tests of this lab" in text


def test_the_guide_states_the_boundary_and_the_work_that_remains():
    text = flat(guide())

    for words in (
        'Ajay must still watch GPU MODE Lecture 35 "SGLang Performance Optimization".',
        'Ajay must still watch the Ray Summit talk "The Evolution of Multi-GPU '
        'Inference in vLLM".',
        "Ajay must still benchmark vLLM against SGLang on the same model and the "
        "same hardware, and publish the comparison.",
        "No SGLang or vLLM server, model, tokenizer, GPU or CUDA ran for this lab.",
        "The simulated seconds are a model. They are not a measurement.",
    ):
        assert words in text
    for claim in ("SGLang ran", "vLLM ran", "we measured", "measured on"):
        assert claim not in text
    assert "/Users/" not in guide()


if __name__ == "__main__":
    print_tables(seal_report(build_report(CONFIG, REFERENCE)))
