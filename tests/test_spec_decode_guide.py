"""The Day 88 guide agrees with the code, the config, the recorded run and itself.

The pinned report stays outside the repository, so the tests hold its
tables to their own identities: each step cost is the sum of its parts, and
each speedup is the tokens per step over the step cost. The worked example
and the recorded-run text come from the recorded report of the test suite.
"""

import json
import re
import shlex
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from ai_journey import spec_decode_cli
from ai_journey.spec_decode_config import load_config, parameter_count
from ai_journey.spec_decode_mix import build_mix
from ai_journey.spec_decode_ngram import VLLM_COMMIT, ngram_match
from ai_journey.spec_decode_report import CANNOT_RECOMPUTE, MEASUREMENT_BOUNDARY
from test_spec_decode_recorded import RECORDED_REPORT_JSON, recorded_config

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "speculative-decoding-lab.md"
COMMAND = ["python", "-m", "ai_journey.spec_decode_cli"]
PINNED = "config/day-88-spec-decode.json"
CONFIG = load_config(ROOT / PINNED)
REQUESTS = build_mix(CONFIG)
VLLM = f"https://github.com/vllm-project/vllm/blob/{VLLM_COMMIT}/"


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


def side_names(device):
    names = [f"{device}-plain"]
    names += [f"{device}-draft-model-k{k}" for k in CONFIG.load.draft_tokens]
    names += [f"{device}-ngram-k{k}" for k in CONFIG.load.draft_tokens]
    return names


def test_the_documented_commands_parse_and_use_the_pinned_config():
    run, verify = (
        spec_decode_cli.build_parser().parse_args(argv) for argv in documented(guide())
    )

    assert (run.command, verify.command) == ("run", "verify")
    assert str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    assert run.require_mps is True
    assert f"The parser uses the program name `{spec_decode_cli.PROG}`." in flat(
        guide()
    )


def test_the_guide_states_the_exit_codes_and_the_prefixes():
    text = flat(guide())

    for phrase in (
        "- 0: the command succeeded.",
        "- 1: the command read a report, but the report failed verification.",
        "- 3: this host cannot run torch or has no `os.getloadavg`, or the run "
        "requires MPS and MPS cannot run.",
        "- 130: a SIGINT stopped the command.",
        "`spec_decode_measurement=`",
        "`spec_decode_synthetic_timing=`",
    ):
        assert phrase in text
    assert spec_decode_cli.EXIT_UNAVAILABLE == 3
    assert spec_decode_cli.EXIT_INTERRUPTED == 130


def test_the_guide_states_the_declared_shapes_of_the_pinned_config():
    text = flat(guide())
    prompt = sum(len(request.prompt) for request in REQUESTS)
    output = sum(request.output_tokens for request in REQUESTS)
    spec = CONFIG.requests

    assert f"target decoder of {parameter_count(CONFIG.target):,} parameters" in text
    assert f"draft decoder of {parameter_count(CONFIG.draft):,} parameters" in text
    assert f"The mix holds {spec.count} requests." in text
    assert f"{prompt:,} prompt tokens and {output:,} output tokens" in text
    assert (
        f"Each prompt has {spec.min_prompt_tokens} to {spec.max_prompt_tokens} "
        f"tokens, and each output has {spec.min_output_tokens} to "
        f"{spec.max_output_tokens} tokens."
    ) in text
    assert (
        f"one unit of {spec.min_unit_tokens} to {spec.max_unit_tokens} distinct "
        "tokens"
    ) in text
    assert CONFIG.load.draft_tokens == (2, 4, 8) and "k = 2, 4 and 8" in text
    assert f"pools the {spec.count * CONFIG.load.repeats} requests" in text
    assert (
        f"`prompt_lookup_min = {CONFIG.ngram.prompt_lookup_min}` and "
        f"`prompt_lookup_max = {CONFIG.ngram.prompt_lookup_max}`"
    ) in text


def test_the_worked_example_is_a_step_of_the_recorded_run():
    report = json.loads(RECORDED_REPORT_JSON)
    config = recorded_config()
    request = build_mix(config)[2]
    output = report["reference"]["outputs"][2]
    trace = next(
        side["trace"][2] for side in report["sides"] if side["side"] == "cpu-ngram-k4"
    )
    start, drafts = ngram_match(
        [*request.prompt, *output[:4]],
        min_n=config.ngram.prompt_lookup_min,
        max_n=config.ngram.prompt_lookup_max,
        k=4,
        max_model_len=config.slot_tokens,
    )
    text = flat(guide())

    assert (request.request_id, request.kind) == ("r002", "repetitive")
    assert len(request.prompt) == 46 and request.prompt[:4] == (49, 332, 456, 241)
    assert output[:6] == [322, 141, 101, 322, 141, 429]
    assert (trace["drafted"][3], trace["accepted"][3]) == (3, 1)
    assert (start, drafts) == (len(request.prompt) + 1, (141, 101, 322))
    for phrase in (
        "Its request `r002` has a repetitive prompt of 46 tokens",
        "the unit 49, 332, 456 and 241",
        "The target returns 322, 141, 101 and 322 as its first 4 tokens.",
        "The drafter proposes the 3 tokens after that 322: 141, 101 and 322.",
        "The target runs 322, 141, 101 and 322 in one pass at positions 49 to 52.",
        "The step returns 141 and 429: two tokens for one target pass.",
    ):
        assert phrase in text


def acceptance_rows():
    return table(guide(), "| Side | Steps | Verify steps")


def test_the_acceptance_table_follows_the_vllm_definitions():
    rows = acceptance_rows()
    tokens = sum(request.output_tokens - 1 for request in REQUESTS)
    half = Fraction(5, 10**5)

    assert [row[0] for row in rows] == side_names("cpu")[1:]
    for _, steps, verify, drafted, accepted, rate, length, per_step in rows:
        assert abs(number(accepted) / number(drafted) - number(rate)) <= half
        assert abs(1 + number(accepted) / number(verify) - number(length)) <= half
        assert abs(Fraction(tokens) / number(steps) - number(per_step)) <= half
        assert tokens == number(steps) + number(accepted)


def test_the_acceptance_prose_quotes_the_tables():
    text = flat(guide())
    rows = {row[0]: row for row in acceptance_rows()}
    lookup = table(guide(), "| k | Request kind | Drafts from")

    def cells(k, kind):
        found = [row for row in lookup if row[0] == k and row[1] == kind]
        return sum(number(row[4]) for row in found), sum(
            number(row[5]) for row in found
        )

    four = rows["cpu-ngram-k4"]
    two = rows["cpu-ngram-k2"]
    repetitive, distinct = cells("2", "repetitive"), cells("2", "distinct")
    assert f"only {four[2]} of the {four[1]} n-gram steps at k = 4" in text
    assert f"{repetitive[1]} of {repetitive[0]} drafts passed" in text
    assert f"{distinct[1]} of {distinct[0]} drafts passed" in text
    gaps = number(two[1]) - number(two[2])
    assert f"because {gaps} of its {two[1]} steps have no draft" in text
    prompt_steps = sum(
        number(row[3]) for row in lookup if row[0] == "4" and row[2] == "prompt"
    )
    assert f"In the pinned run at k = 4, {prompt_steps} verify steps drafted" in text
    draft = rows["cpu-draft-model-k2"]
    assert f"accepted {draft[4]} of {int(number(draft[3])):,} drafts at k = 2" in text


def test_the_lookup_table_adds_up_to_the_ngram_rows():
    accepted = {
        row[0]: (number(row[2]), number(row[3]), number(row[4]))
        for row in acceptance_rows()
    }
    totals = {}
    prompt_accepted = 0
    for k, _, source, steps, drafted, taken in table(
        guide(), "| k | Request kind | Drafts from"
    ):
        sums = totals.setdefault(f"cpu-ngram-k{k}", [0, 0, 0])
        for position, cell in enumerate((steps, drafted, taken)):
            sums[position] += number(cell)
        if source == "prompt":
            prompt_accepted += number(taken)

    assert sorted(totals) == [f"cpu-ngram-k{k}" for k in CONFIG.load.draft_tokens]
    for side, sums in totals.items():
        assert tuple(sums) == accepted[side]
    assert prompt_accepted == 0


def test_each_latency_table_lists_the_sides_of_one_device_with_its_load():
    text = guide()
    for label, device in (
        ("CPU, one thread.", "cpu"),
        ("MPS on the Apple GPU.", "mps"),
    ):
        start = text.index(f"{label} Load averages")
        rows = table(text[start:], "| Side | TTFT median")
        assert [row[0] for row in rows] == side_names(device)
        for row in rows:
            for median, p90 in ((row[1], row[2]), (row[4], row[5]), (row[7], row[8])):
                assert number(median) <= number(p90)
        sentence = text[start : text.index("\n\n", start)]
        assert re.search(
            r"Load averages \d+\.\d\d, \d+\.\d\d and \d+\.\d\d before the first "
            r"timed pass, and \d+\.\d\d, \d+\.\d\d and \d+\.\d\d after the last "
            r"timed pass\.",
            flat(sentence),
        )


def test_the_ttft_prose_quotes_the_latency_tables():
    text = guide()
    words = flat(text)
    for label, device in (
        ("CPU, one thread.", "cpu"),
        ("MPS on the Apple GPU.", "mps"),
    ):
        start = text.index(f"{label} Load averages")
        rows = {row[0]: row[1] for row in table(text[start:], "| Side | TTFT median")}
        plain, draft = rows[f"{device}-plain"], rows[f"{device}-draft-model-k2"]
        assert f"from {plain} to {draft}" in words
        assert number(draft) > number(plain)


def test_each_speedup_is_the_tokens_per_step_over_the_step_cost():
    rows = table(guide(), "| Side | Tokens per step")

    assert [row[0] for row in rows] == side_names("cpu")[1:] + side_names("mps")[1:]
    for _, tokens, draft, verify, step, speedup, _ in rows:
        assert abs(number(draft) + number(verify) - number(step)) <= Fraction(15, 10**5)
        assert abs(number(tokens) / number(step) - number(speedup)) <= Fraction(
            3, 10**4
        )


def test_the_guide_states_that_the_median_split_came_after_an_earlier_run():
    text = flat(guide())
    passes = re.search(
        r"Two of its `mps-plain` passes took ([\d,]+) and ([\d,]+) ms to decode, "
        r"against ([\d,]+) ms for the median pass\.",
        text,
    )
    pooled = re.search(
        r"the pooled parts of `mps-ngram-k2` gave a speedup of ([\d.]+), but its "
        r"median speedup was ([\d.]+)\.",
        text,
    )

    assert passes and pooled
    slow, slower, middle = (number(value) for value in passes.groups())
    assert middle < slow < slower
    assert number(pooled.group(1)) > number(pooled.group(2))
    assert (
        "The lab chose the median pass for the parts after it saw an earlier run "
        "of the pinned config."
    ) in text
    assert re.search(
        r"That run started on 2026-12-05 at \d\d:\d\d IST with the lab code "
        r"before this choice\. The `uptime` command printed "
        r"load averages of \d+\.\d\d, \d+\.\d\d and \d+\.\d\d before it, and "
        r"\d+\.\d\d, \d+\.\d\d and \d+\.\d\d after it\.",
        text,
    )
    assert "Then the lab made the recorded report of the test suite and the" in text


def test_each_model_row_needs_more_acceptance_than_the_draft_model_gave():
    rows = table(guide(), "| Side | Acceptance rate | Draft cost per token")
    speedups = {row[0]: row[5] for row in table(guide(), "| Side | Tokens per step")}
    steps = {row[0]: row[4] for row in table(guide(), "| Side | Tokens per step")}

    assert [row[0] for row in rows] == [
        f"{device}-draft-model-k{k}"
        for device in ("cpu", "mps")
        for k in CONFIG.load.draft_tokens
    ]
    for side, rate, _, textbook, step, measured, needed in rows:
        assert number(needed) > number(rate)
        assert step == steps[side] and measured == speedups[side]
        assert number(measured) < number(textbook) < 1
    text = flat(guide())
    share = Fraction(parameter_count(CONFIG.draft), parameter_count(CONFIG.target))
    costs = sorted((row[2] for row in rows), key=number)
    needs = {row[0]: row[6] for row in rows}
    assert f"holds {float(share) * 100:.1f}% of the parameters" in text
    assert f"costs {costs[0]} to {costs[-1]} plain steps" in text
    assert f"acceptance of {needs['mps-draft-model-k2']} at k = 2 on MPS" in text
    assert f"On the CPU, it needs {needs['cpu-draft-model-k2']}." in text


def test_the_speedup_facts_quote_the_speedup_table():
    text = flat(guide())
    rows = {row[0]: row for row in table(guide(), "| Side | Tokens per step")}
    cpu_ngram = sorted(
        (rows[f"cpu-ngram-k{k}"][5] for k in CONFIG.load.draft_tokens), key=number
    )

    assert f"runs at {cpu_ngram[0]} to {cpu_ngram[-1]} of the plain speed" in text
    assert f"its verify phase costs {rows['cpu-draft-model-k2'][3]} plain" in text
    assert f"the same verify phase costs {rows['mps-draft-model-k2'][3]}" in text
    assert f"costs only {rows['mps-ngram-k2'][4]} plain steps" in text
    assert f"its speedup is {rows['mps-ngram-k2'][5]}." in text
    assert f"grows to {rows['mps-ngram-k8'][4]} plain steps" in text
    assert f"the speedup falls to {rows['mps-ngram-k8'][5]}." in text
    assert f"for {rows['mps-draft-model-k8'][3]} plain steps" in text
    assert f"the same verify phase costs {rows['cpu-draft-model-k8'][3]} plain" in text
    for k in CONFIG.load.draft_tokens:
        for device in ("cpu", "mps"):
            assert number(rows[f"{device}-draft-model-k{k}"][5]) < number(
                rows[f"{device}-ngram-k{k}"][5]
            )


def test_each_verify_cost_is_a_mean_over_every_step_of_the_side():
    text = flat(guide())
    accepted = {row[0]: row for row in acceptance_rows()}
    rows = {row[0]: row for row in table(guide(), "| Side | Tokens per step")}
    two, eight = accepted["cpu-draft-model-k2"], accepted["cpu-draft-model-k8"]
    # At k = 2 a verify step drafts 1 or 2 tokens, so the steps with 2 drafts
    # are the drafted tokens minus the verify steps. Not every step has them.
    full = number(two[3]) - number(two[2])
    tokens = (number(eight[3]) + number(eight[1])) / number(eight[1])

    assert full < number(two[1])
    assert (
        f"`cpu-draft-model-k2` drafts 2 tokens in {full} of its {two[1]} steps, "
        f"and its verify phase costs {rows['cpu-draft-model-k2'][3]} plain steps "
        "for each step on average"
    ) in text
    assert (
        f"The verify pass of `mps-draft-model-k8` runs {float(tokens):.1f} tokens "
        f"on average, for {rows['mps-draft-model-k8'][3]} plain steps on average."
    ) in text


def test_a_step_without_a_draft_has_a_new_last_token_or_one_token_left():
    text = flat(guide())
    four = {row[0]: row for row in acceptance_rows()}["cpu-ngram-k4"]
    found = re.search(
        r"In the pinned run at k = 4, (\d+) steps had a new last token, and "
        r"(\d+) steps had one token left\.",
        text,
    )
    report = json.loads(RECORDED_REPORT_JSON)
    config = recorded_config()
    side = next(item for item in report["sides"] if item["side"] == "cpu-ngram-k4")
    causes = {"new": 0, "left": 0}
    for request, output, trace in zip(
        build_mix(config), report["reference"]["outputs"], side["trace"]
    ):
        emitted = 1
        for drafted, taken in zip(trace["drafted"], trace["accepted"]):
            context = [*request.prompt, *output[:emitted]]
            if drafted == 0 and request.output_tokens - emitted == 1:
                causes["left"] += 1
            elif drafted == 0:
                # With prompt_lookup_min = 1, no match means a new last token.
                assert context[-1] not in context[:-1]
                causes["new"] += 1
            emitted += taken + 1

    assert config.ngram.prompt_lookup_min == CONFIG.ngram.prompt_lookup_min == 1
    assert causes["new"] > 0 and causes["left"] > 0
    assert found
    new, left = (int(value) for value in found.groups())
    assert new + left + int(four[2]) == int(four[1])
    assert "In the second case, the request needs only one more token" in text


def test_the_best_speedup_is_break_even_inside_the_spread_of_the_passes():
    text = flat(guide())
    rows = {row[0]: row for row in table(guide(), "| Side | Tokens per step")}
    start = guide().index("MPS on the Apple GPU. Load averages")
    tpot = {row[0]: row[4] for row in table(guide()[start:], "| Side | TTFT median")}
    found = re.search(
        r"the decode time of a pass was ([\d.]+) to ([\d.]+) ms for `mps-plain` "
        r"and ([\d.]+) to ([\d.]+) ms for `mps-ngram-k2`\. The two ranges "
        r"overlap, and the medians of ([\d.]+) and ([\d.]+) ms differ by "
        r"([\d.]+)%\.",
        text,
    )
    second = re.search(r"Its speedup of `mps-ngram-k2` was ([\d.]+)", text)

    assert found and second
    low, high, side_low, side_high, middle, side_middle, gap = (
        number(value) for value in found.groups()
    )
    speedup = number(rows["mps-ngram-k2"][5])
    assert low <= middle <= high and side_low <= side_middle <= side_high
    assert low / side_high < 1 < high / side_low
    assert abs(middle / side_middle - speedup) < Fraction(1, 10**4)
    assert gap == (speedup - 1) * 100
    assert number(tpot["mps-ngram-k2"]) > number(tpot["mps-plain"])
    assert (
        f"the TPOT median of `mps-ngram-k2` is {tpot['mps-ngram-k2']} ms, above "
        f"the {tpot['mps-plain']} ms of `mps-plain`"
    ) in text
    assert number(second.group(1)) < 1
    assert all(
        number(row[5]) < 1 for side, row in rows.items() if side != "mps-ngram-k2"
    )
    assert "So no side is clearly faster than plain decoding on this host." in text


def test_the_guide_cites_the_vllm_files_at_one_commit():
    text = guide()

    for path in (
        "docs/features/speculative_decoding/n_gram.md",
        "docs/features/speculative_decoding/README.md",
        "docs/features/speculative_decoding/acceptance_metrics.md",
        "vllm/v1/spec_decode/ngram_proposer.py",
        "vllm/v1/sample/rejection_sampler.py",
        "tests/v1/spec_decode/test_ngram.py",
    ):
        assert VLLM + path in text
    assert "read on 2026-12-05" in flat(text)


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    report = json.loads(RECORDED_REPORT_JSON)
    before = [f"{value:.2f}" for value in report["host_load"]["before"]]
    after = [f"{value:.2f}" for value in report["host_load"]["after"]]

    assert "a run at 17:37 IST on 2026-12-05 under the timing lock" in text
    assert f"load averages of {before[0]}, {before[1]} and {before[2]}" in text
    assert f"and {after[0]}, {after[1]} and {after[2]} after it" in text
    assert report["devices"]["run"] == ["cpu", "mps"]
    assert report["config"]["load"]["draft_tokens"] == [2, 4]


def test_the_guide_keeps_the_boundary_and_the_learner_work_honest():
    text = flat(guide())

    for phrase in (
        "Ajay must still watch both talks.",
        "Ajay must still enable speculative decoding in a real vLLM server",
        "No number here is a vLLM, CUDA, NVIDIA or GPU-server number.",
        "No test depends on the platform name or the macOS version of the host.",
        "These acceptance rates say nothing about a trained draft model or about "
        "real text.",
    ):
        assert phrase in text
    assert all(
        MEASUREMENT_BOUNDARY[key] is False
        for key in ("vllm_used", "cuda_used", "trained_model", "production_claim")
    )
    for claim in ("vLLM ran", "on a GPU server, the", "measured on an A100"):
        assert claim not in text
    assert ";" not in prose(guide())
    assert "/Users/" not in guide()


def test_verify_needs_neither_torch_nor_os_getloadavg(tmp_path):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")
    code = (
        "import os, sys; del os.getloadavg; sys.modules['torch'] = None; "
        "from ai_journey.spec_decode_cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "verify", "--report", str(path)],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == spec_decode_cli.EXIT_OK, result.stderr
    assert result.stdout.startswith("verified_spec_decode_measurement=")
    assert (
        "`verify` never imports torch and never calls `os.getloadavg`, so it runs "
        "on a host without torch."
    ) in flat(guide())


def words(text, count):
    return [word.strip(",.:") for word in text.split()[:count]]


def test_the_guide_names_each_field_that_the_verifier_cannot_recompute():
    text = guide()
    start = text.index("### What the verifier rebuilds")
    section = text[start : text.index("\n## ", start)]
    bullets = [line[2:] for line in section.splitlines() if line.startswith("- ")]

    assert len(bullets) == len(CANNOT_RECOMPUTE)
    for bullet, item in zip(bullets, CANNOT_RECOMPUTE):
        assert words(bullet, 3) == words(item, 3)
    assert "`verification.cannot_recompute`" in section
