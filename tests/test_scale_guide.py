"""Tests that the autoscaling guide states what the sealed report holds."""

from fractions import Fraction
from pathlib import Path

from ai_journey import scale_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.scale_report import EVIDENCE_BOUNDARY
from test_scale_report import PINNED_SHA256, report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/autoscaling-lab.md"
STATIC_HEADER = (
    "| Fleet | Replicas | Mean sojourn | p99 sojourn | p99 after the step up "
    "| Replica-seconds |"
)
STEP_HEADER = "| Fleet | Step | Offered | Requests | Mean sojourn | p99 sojourn |"


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def tables(header):
    """Each table under ``header``, as lists of cells."""

    lines = guide().splitlines()
    found = []
    for start in [index for index, line in enumerate(lines) if line == header]:
        rows = []
        for line in lines[start + 2 :]:
            if not line.startswith("|"):
                break
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        found.append(rows)
    return found


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def ratio(top, bottom):
    return decimal_text(Fraction(top, bottom), 2)


def static_rows():
    return [row for row in report()["rows"] if row["kind"] == "static"]


def test_the_guide_is_ascii_and_names_the_commands_and_the_seal():
    text = guide()

    assert text.isascii()
    assert "python -m ai_journey.scale_cli report" in text
    assert "python -m ai_journey.scale_cli verify" in text
    assert f"`{scale_cli.PROG}`" in text
    assert f"`{PINNED_SHA256}`" in text
    assert "The exit code is 0 for a pass and 1" in flat(text)


def test_the_guide_states_the_model_boundary():
    text = flat(guide())

    assert EVIDENCE_BOUNDARY["new_measurement"] is False
    assert "The lab makes no new measurement, and no server ran for it." in text
    assert "No NVIDIA GPU, vLLM or Kubernetes ran for this lab." in text


def test_the_setup_numbers_match_the_report():
    found = report()
    text = flat(guide())
    service = found["service"]

    assert f"This gives {found['load']['requests']} requests." in text
    assert f"near the mean load of {found['load']['mean_offered']}" in text
    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"{found['load']['requests']} drawn service times have a mean of "
        f"{service['drawn_mean_ns']} ns."
    ) in text
    assert (
        f"The p99 of the drawn service times is "
        f"{service['percentiles'][-1]['service_ns']} ns."
    ) in text


def test_the_static_tables_match_the_report():
    (summary,), (steps,) = tables(STATIC_HEADER), tables(STEP_HEADER)

    assert summary == [
        [
            row["fleet"],
            str(row["initial_replicas"]),
            row["mean_sojourn_ns"],
            str(p99(row)),
            str(p99(row["window"])),
            row["replica_seconds"],
        ]
        for row in static_rows()
    ]
    assert steps == [
        [
            row["fleet"],
            str(step["step"]),
            step["offered"],
            str(step["requests"]),
            step["mean_sojourn_ns"],
            str(p99(step)),
        ]
        for row in static_rows()
        for step in row["steps"]
    ]


def test_the_static_facts_match_the_report():
    mean, peak = static_rows()
    text = flat(guide())

    assert ratio(p99(mean), p99(peak)) == "120.68"
    assert ratio(peak["replica_ns"], mean["replica_ns"]) == "1.99"
    assert p99(mean["steps"][2]) > p99(mean["steps"][1])
    for sentence in (
        "Its p99 sojourn time is 120.68 times the p99 of the fleet for the peak.",
        "The fleet for the peak costs 1.99 times the replica-seconds of the fleet "
        "for the mean.",
        "the requests of step 2 wait behind the requests of step 1.",
    ):
        assert sentence in text, sentence


AUTOSCALER_HEADER = (
    "| Autoscaler | Warm-up | Mean sojourn | p99 sojourn | p99 after the step up "
    "| Replica-seconds | Scale ups | Scale downs | Most replicas |"
)
MS = 10**6


def scaled_rows():
    return [row for row in report()["rows"] if row["kind"] == "autoscaler"]


def scaled(name, warmup_ms):
    (row,) = [
        row
        for row in scaled_rows()
        if row["fleet"] == name and row["warmup_ns"] == warmup_ms * MS
    ]
    return row


def percent(top, bottom):
    return decimal_text(Fraction(100 * top, bottom), 1)


def test_the_autoscaler_table_matches_the_report():
    (found,) = tables(AUTOSCALER_HEADER)

    assert found == [
        [
            row["fleet"],
            str(row["warmup_ns"] // MS),
            row["mean_sojourn_ns"],
            str(p99(row)),
            str(p99(row["window"])),
            row["replica_seconds"],
            str(row["scale_ups"]),
            str(row["scale_downs"]),
            str(row["max_provisioned"]),
        ]
        for row in scaled_rows()
    ]


def test_the_thresholds_in_the_guide_match_the_config():
    text = flat(guide())

    for item in report()["config"]["autoscalers"]:
        assert (
            f"`{item['name']}` adds a replica when the {item['signal']} signal is "
            f"above {item['up']} and removes one when it is below {item['down']}."
        ) in text


def test_the_autoscaler_facts_match_the_report():
    mean, peak = static_rows()
    shares = [percent(row["replica_ns"], peak["replica_ns"]) for row in scaled_rows()]
    shares = sorted(shares, key=Fraction)
    busy, queue3 = scaled("busy-90", 0), scaled("queue-3", 0)
    ups = [row["scale_ups"] for row in scaled_rows()]
    text = flat(guide())

    assert all(row["replica_ns"] < peak["replica_ns"] for row in scaled_rows())
    assert [shares[0], shares[-1]] == ["53.3", "82.2"]
    assert ratio(p99(busy), p99(peak)) == "1.31"
    assert percent(busy["replica_ns"], peak["replica_ns"]) == "71.1"
    assert ratio(p99(mean), p99(queue3)) == "8.37"
    assert ratio(p99(queue3), p99(scaled("queue-1", 0))) == "5.60"
    assert [min(ups), max(ups)] == [12, 26]
    for row in scaled_rows():
        early = [e for e in row["events"] if e[0] < report()["load"]["step_up_ns"]]
        assert {move for _, move, _ in early} == {1, -1}
    for sentence in (
        "from 53.3 to 82.2 percent of its replica-seconds.",
        "With no warm-up, `busy-90` has a p99 of 1.31 times the p99 of the fleet "
        "for the peak, for 71.1 percent of its replica-seconds.",
        f"With no warm-up, `queue-3` costs {queue3['replica_seconds']} "
        f"replica-seconds, near the {mean['replica_seconds']} of the fleet for "
        "the mean. Its p99 is 8.37 times lower",
        "With no warm-up, its p99 is 5.60 times the p99 of `queue-1`.",
        "from 12 to 26 scale ups.",
    ):
        assert sentence in text, sentence


WARMUP_HEADER = "| Autoscaler | 0 ms | 10 ms | 50 ms | 150 ms |"
NAMES = ("queue-1", "queue-3", "busy-90")


def at_step_up(row):
    count = row["initial_replicas"]
    for time, _, provisioned in row["events"]:
        if time <= report()["load"]["step_up_ns"]:
            count = provisioned
    return count


def ups_in_window(row):
    low = row["window"]["start_ns"]
    high = low + row["window"]["window_ns"]
    return sum(1 for time, move, _ in row["events"] if low <= time < high and move == 1)


def by_warmup(name, value):
    return [value(scaled(name, ns // MS)) for ns in report()["config"]["warmups_ns"]]


def test_the_warm_up_tables_match_the_report():
    tails, counts, ups = tables(WARMUP_HEADER)

    assert [f"{ns // MS} ms" for ns in report()["config"]["warmups_ns"]] == [
        "0 ms",
        "10 ms",
        "50 ms",
        "150 ms",
    ]
    assert tails == [
        [name, *map(str, by_warmup(name, lambda row: p99(row["window"])))]
        for name in NAMES
    ]
    assert counts == [[name, *map(str, by_warmup(name, at_step_up))] for name in NAMES]
    assert ups == [[name, *map(str, by_warmup(name, ups_in_window))] for name in NAMES]


def test_the_warm_up_facts_match_the_report():
    text = flat(guide())
    for name in ("queue-1", "busy-90"):
        tails = by_warmup(name, lambda row: p99(row["window"]))
        assert all(low < high for low, high in zip(tails, tails[1:])), name
    queue1 = by_warmup("queue-1", lambda row: p99(row["window"]))
    busy = by_warmup("busy-90", lambda row: p99(row["window"]))
    assert ratio(queue1[-1], queue1[0]) == "8.32"
    assert ratio(busy[-1], busy[0]) == "37.00"
    mean = static_rows()[0]["window"]
    slow = scaled("queue-1", 150)["window"]
    assert {key for key in mean if mean[key] != slow[key]} == {"replica_ns"}
    assert report()["config"]["window_ns"] < 150 * MS
    # One warming replica of 5 caps the busy signal at 4/5, below 9/10.
    assert Fraction(4, 5) < Fraction(report()["config"]["autoscalers"][2]["up"])
    queue3 = scaled("queue-3", 150)
    tails = by_warmup("queue-3", lambda row: p99(row["window"]))
    assert min(tails) == tails[-1] == p99(queue3["window"])
    early = [time for time, move, _ in queue3["events"] if move == 1]
    assert [time // MS for time in early if 300 * MS <= time <= 440 * MS] == list(
        range(300, 441, 20)
    )
    assert at_step_up(queue3) == 9
    for sentence in (
        "From no warm-up to 150 ms, the p99 of `queue-1` goes up 8.32 times, and "
        "the p99 of `busy-90` goes up 37.00 times.",
        "With a warm-up of 150 ms, `queue-1` has the window numbers of the fleet "
        "for the mean, except the replica-time.",
        "With one warming replica of 5, the busy signal is at most 0.8, below the "
        "threshold 0.9.",
        "it added a replica every 20 ms from 300 to 440 ms. It had 9 replicas at "
        "the step up.",
        "It also needs many seeds of the arrivals",
    ):
        assert sentence in text, sentence
