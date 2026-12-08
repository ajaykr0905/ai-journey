"""Tests that the Day 90 retrospective guide states only what the ledger holds.

Each number of the guide comes from the sealed report of the pinned config,
from a command output that the guide quotes, or from a file of the pinned
commit. Each quote must be in the file of the pinned commit that it names.
The GitHub facts stay in their own section with their check date.
"""

import hashlib
import json
import re
import shlex
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from test_retro_package import PINNED_SHA256

from ai_journey import retro_cli
from ai_journey.retro_config import load_config
from ai_journey.retro_counts import ci_jobs, console_scripts
from ai_journey.retro_git import FETCH_HINT, locate_git_dir, open_repository, run_git
from ai_journey.retro_report import DIGEST_FIELD, build_from_file, seal_report
from ai_journey.retro_rows import markdown_sections

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/retrospective-90-days.md"
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
COMMAND = ["python", "-m", "ai_journey.retro_cli"]
COMMANDS = "## Commands"
READ = "## How to read the ledger"
OUTPUT = "## The ledger output"
HISTORY = "## The history"
PHASES = "## What each phase built"
WRONG = "## What went wrong"
OPEN = "## The work that the README names as open"
NEXT = "## The next 90 days: open gaps only"
NETWORK = "## Facts from GitHub, outside the ledger"
BOUNDARY = "## Boundary"
CHECKED_ON = "2026-12-07"
REPOSITORY = "ajaykr0905/ai-journey"
# Only the README sentences that the guide quotes may name these words.
CLAIMS = ("vllm", "sglang", "cuda", "nvidia", "multi-gpu")
# No part of the guide may name these words.
NEVER = ("production", "model quality")
PHASE_HEADER = (
    "| Phase | Days | Both rows | PROGRESS only | Daily map only | Neither | Commits |"
)
PULL_HEADER = "| Day | Date | Pull requests | Reached main | Days behind |"
WORDS = {4: "four", 5: "five"}
# The README and guide statements that the guide quotes about open work.
RELEASE = "Project 1 release status"
MISSING = (
    "the required real NVIDIA multi-GPU run",
    "GPU utilization and memory measurements",
    "verified vLLM or SGLang deployment",
    "a distributed or GPU serving failure trace",
)
TELEMETRY = "Export recovery telemetry as metrics, traces and a dashboard"
LIVE = (
    "No Prometheus server scraped the metrics, no OpenTelemetry collector "
    "received the traces and no Grafana imported the dashboard."
)
LORA_GUIDE = "docs/lora-experiment.md"
LORA_TITLE = "# Paired CPU LoRA comparison"
LORA = "There are no downloads, credentials, personal data, or external corpora."
QUOTES = (RELEASE, *MISSING, TELEMETRY, LIVE, LORA)
EXIT_CODES = (
    retro_cli.EXIT_OK,
    retro_cli.EXIT_REJECTED,
    retro_cli.EXIT_INVALID,
    retro_cli.EXIT_UNAVAILABLE,
    retro_cli.EXIT_INTERRUPTED,
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def section(title):
    """Return the text of one level-2 section of the guide, without its heading."""

    found = [lines for heading, lines in markdown_sections(guide()) if heading == title]
    assert len(found) == 1, title
    return "\n".join(found[0])


def blocks(text, kind):
    return re.findall(rf"```{kind}\n(.*?)```", text, flags=re.DOTALL)


def prose(text):
    """Drop the fenced blocks and the inline code of a Markdown text."""

    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    return re.sub(r"`[^`]*`", " ", text)


def pinned_section(text, title):
    """Return one level-2 section of a pinned Markdown file, on one line."""

    found = [lines for heading, lines in markdown_sections(text) if heading == title]
    assert len(found) == 1, title
    return flat("\n".join(found[0]))


def nested(text, lead):
    """Return the sub-items of the one top-level item whose first line has a lead."""

    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith(lead)]
    assert len(starts) == 1, lead
    found = []
    for line in lines[starts[0] + 1 :]:
        if line.startswith("  - "):
            found.append(line[4:])
        elif line.startswith("    ") and found:
            found[-1] += " " + line.strip()
        elif not (line.startswith("  ") and not found):
            break
    return found


def missing_sentence():
    """Return the README sentence that the four quoted parts come from."""

    return (
        "What went wrong: this environment still lacks "
        + ", ".join(MISSING[:-1])
        + f", and {MISSING[-1]}."
    )


def table(text, header):
    lines = text.splitlines()
    rows = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def items(text):
    """Return the top-level list items of a text, each joined on one line."""

    found = []
    open_item = False
    for line in text.splitlines():
        if line.startswith("- "):
            found.append(line[2:])
            open_item = True
        elif open_item and line.startswith("  ") and line.strip():
            found[-1] += " " + line.strip()
        else:
            open_item = False
    return found


def listed(values):
    """Join values as the guide does: "1", "1 and 2" or "1, 2 and 3"."""

    words = [str(value) for value in values]
    if len(words) < 2:
        return "".join(words)
    return ", ".join(words[:-1]) + f" and {words[-1]}"


def numbers(text):
    """Return the whole numbers of a text, also at the end of a sentence."""

    found = re.findall(r"(?<![\w.])\d+(?!\w|\.\d)", text)
    return {int(token) for token in found}


def ints(value):
    """Return every integer of a value, with the parts of each date string."""

    found = set()
    if isinstance(value, bool):
        return found
    if isinstance(value, int):
        found.add(value)
    elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        found.update(int(part) for part in value.split("-"))
    elif isinstance(value, dict):
        for item in value.values():
            found |= ints(item)
    elif isinstance(value, list):
        for item in value:
            found |= ints(item)
    return found


def cited(report):
    """Return the integers that the prose of the guide may state.

    They are the counts, days and dates of the report. The commit counts of
    single dates and of single pull requests are left out. The guide states
    none of them.
    """

    history = report["history"]
    pulls = report["pull_requests"]
    return ints(
        [
            report["summary"],
            report["rows"],
            report["phases"],
            report["head"],
            pulls["days"],
            [report["commit"]["day"], report["commit"]["date"]],
            [[item["number"], item["reached_main_on"]] for item in pulls["merges"]],
            [[item["day"], item["date"]] for item in report["days"]],
            [history["days_without_commits"], history["root_commits"]],
            [history["first_commit"]["day"], history["first_commit"]["date"]],
            [report["gaps"]["sentences"], len(report["gaps"]["sections"])],
        ]
    )


@pytest.fixture(scope="module")
def report():
    return seal_report(build_from_file(PATH)[1])


@pytest.fixture(scope="module")
def pinned():
    repository = open_repository(PATH.parent, CONFIG.commit)
    return {
        path: repository.text(path)
        for path in (
            "README.md",
            ".github/workflows/ci.yml",
            "pyproject.toml",
            LORA_GUIDE,
        )
    }


def test_the_guide_is_plain_ascii_with_short_lines_and_no_identity():
    text = guide()
    output = run_git(
        ["log", "--format=%an%x00%cn", CONFIG.commit], git_dir=locate_git_dir(ROOT)
    )
    names = {
        name
        for line in output.decode("utf-8", "replace").splitlines()
        for name in line.split("\0")
        if " " in name.strip()
    }

    assert text.isascii() and text.endswith("\n") and "\t" not in text
    assert max(len(line) for line in text.splitlines()) <= retro_cli.MAX_LINE
    assert not [line for line in text.splitlines() if line.startswith(">")]
    for word in ("/Users/", "/home/", "@", "noreply", "Claude", "Generated with"):
        assert word not in text, word
    assert "Co-Authored" not in text
    # The names come from git at test time, and a failure prints only counts.
    assert len(names) > 0
    assert sum(name in text for name in names) == 0


def test_every_documented_command_parses_and_names_real_files():
    commands = []
    readers = []
    for block in blocks(guide(), "bash"):
        joined = block.replace("\\\n", " ")
        if joined.startswith("gh "):
            readers.append(block)
            continue
        for line in joined.splitlines():
            words = shlex.split(line)
            assert words[:1] == ["PYTHONPATH=src"] and words[1:4] == COMMAND, line
            commands.append(words[4:])

    assert [words[0] for words in commands] == ["ledger", "verify"]
    # verify reads the report that ledger wrote.
    ledger, verify = commands
    assert ledger[ledger.index("--output") + 1] == verify[verify.index("--report") + 1]
    for words in commands:
        retro_cli.build_parser().parse_args(words)
        assert (ROOT / words[words.index("--config") + 1]) == PATH
        for flag in ("--output", "--report"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith("/tmp/")
    assert f"`{retro_cli.PROG}`" in guide()
    # Only read-only gh commands, and only in the section of the network facts.
    assert readers == blocks(section(NETWORK), "bash") and len(readers) == 4
    for block in readers:
        words = shlex.split(block.replace("\\\n", " "))
        assert words[1:3] in (["run", "view"], ["run", "list"]) or words[1] == "api"
        if words[1] == "api":
            assert words[2] == f"repos/{REPOSITORY}/commits/main"
        else:
            assert words[words.index("--repo") + 1] == REPOSITORY
        for flag in ("-X", "--method", "-f", "-F", "--field", "--raw-field", "--input"):
            assert flag not in words


def test_the_opening_states_the_pin_and_the_day_rule(report):
    commit = report["commit"]
    boundary = report["evidence_boundary"]
    merge = next(
        item
        for item in report["pull_requests"]["merges"]
        if item["sha"] == commit["sha"]
    )
    curriculum = CONFIG.curriculum
    text = flat(guide())

    title = f"# The first {curriculum.days} days: a ledger from the git history\n"
    assert guide().startswith(title)
    for words in (
        f"This guide is the factual part of the Day {curriculum.days} retrospective "
        "of the curriculum.",
        "Tests tie its numbers and its quotes to the sealed ledger and to the files "
        "of the pinned commit.",
        f'The section "{NETWORK[3:]}" is the exception. No test can check its facts '
        "again.",
        "The `ledger` command counts the facts from the git objects of one pinned "
        "commit.",
        "It also reads its config file, which gives the rules.",
        "It reads no other file of the working tree, no network and no clock.",
        f"The pinned commit is `{commit['sha']}`.",
        f"It is the merge of pull request #{merge['number']} for Day "
        f"{merge['branch_days'][0]}.",
        f"Its author date in {CONFIG.counting.utc_offset} is {commit['date']}.",
        f"Day 1 falls on {curriculum.date_of(1)}, and Day N falls N minus 1 days "
        "after it.",
        f"Thus Day 0 falls on {curriculum.date_of(0)} and Day {curriculum.days} "
        f"falls on {curriculum.date_of(curriculum.days)}.",
        f"The pinned commit falls on the date of Day {commit['day']}.",
    ):
        assert words in text, words
    assert merge["branch_days"] == [89] and merge["first_parent"]
    # The opening states the boundary of the report, not more.
    assert boundary["facts_from_git_objects_only"] and not boundary["network_used"]
    assert not boundary["working_tree_read_besides_config"]
    assert "No other file of the working tree" in report["rules"]["source"]
    assert "no clock" in report["rules"]["source"]


def test_the_output_block_is_the_ledger_of_the_pinned_config(report):
    printed = blocks(section(OUTPUT), "text")
    seal = report[DIGEST_FIELD]
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    canonical = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    text = flat(section(OUTPUT))

    assert seal == PINNED_SHA256 == hashlib.sha256(canonical).hexdigest()
    assert printed == [
        "\n".join([*retro_cli.report_lines(report), f"retro_ledger={seal}"]) + "\n",
        f"retro_verified={seal}\n",
    ]
    for words in (
        "`ledger` printed these lines for the pinned config.",
        "The lines do not depend on the date of the run.",
        "`verify` printed the same lines, and its last line names the same seal:",
        "The seal is the SHA-256 of the canonical JSON of the report without its "
        "seal field.",
    ):
        assert words in text, words


def test_the_history_numbers_are_the_report(report):
    summary = report["summary"]
    history = report["history"]
    head = report["head"]
    files = head["files"]
    days = CONFIG.curriculum.days
    missing = history["days_without_commits"]
    text = flat(section(HISTORY))

    assert missing[:10] == list(range(1, 11)) and history["root_commits"] == 1
    assert history["commits_before_curriculum"] == 0
    for words in (
        f"The pinned history holds {summary['commits']} commits.",
        f"{summary['non_merge_commits']} commits are not merges, and "
        f"{summary['merge_commits']} commits are merges.",
        f"{summary['pull_request_merges']} merges have the subject of a GitHub pull "
        "request merge.",
        f"The history has {history['root_commits']} root commit, and the first "
        f"commit falls on {summary['first_commit_date']}, Day "
        f"{summary['first_commit_day']}.",
        f"Commits fall on {summary['dates_with_commits']} dates.",
        f"{summary['commits_in_curriculum']} commits fall on the dates of Days 1 to "
        f"{days}.",
        f"{summary['commits_after_curriculum']} commits fall after the date of Day "
        f"{days}, and no commit falls before Day 1.",
        f"{len(missing)} of Days 1 to {days} have no commit on their date.",
        f"They are Days 1 to 10, {listed(missing[10:])}.",
        f"At the pinned commit, the tree holds {head['tracked_files']} files.",
        f"src/ai_journey holds {files['source_modules']} Python modules, and tests "
        f"holds {files['test_files']} test files.",
        f"docs holds {files['guides']} guides, and config holds {files['configs']} "
        "JSON configs.",
        f"The CI workflow has {head['ci_jobs']} jobs, and pyproject.toml has "
        f"{head['console_scripts']} console scripts.",
        f"The readiness config lists {head['readiness_entries']['required_files']} "
        "required files.",
    ):
        assert words in text, words


def test_the_phase_table_and_quotes_are_the_rows(report):
    phases = report["phases"]
    rows = report["rows"]
    days = {item["day"]: item for item in report["days"]}
    text = section(PHASES)
    mapped = rows["daily_map_last_day"]

    for words in (
        f"The config splits Days 0 to {CONFIG.curriculum.days} into "
        f"{WORDS[len(phases)]} phases.",
        "The table counts the days of each row kind and the commits on the dates "
        "of each phase.",
    ):
        assert words in flat(text), words
    assert table(text, PHASE_HEADER) == [
        [
            item["key"],
            f"{item['first_day']}-{item['last_day']}",
            *(
                str(item[name])
                for name in (
                    "both",
                    "progress_only",
                    "daily_map_only",
                    "neither",
                    "commits",
                )
            ),
        ]
        for item in phases
    ]
    parts = re.split(r"^### ", text, flags=re.MULTILINE)[1:]
    assert len(parts) == len(phases)
    quoted = 0
    for part, phase in zip(parts, phases):
        heading, _, body = part.partition("\n")
        first, last = phase["first_day"], phase["last_day"]
        assert heading == f"{phase['key']}, Days {first} to {last}"
        assert f'The config title is "{phase["title"]}".' in flat(body)
        for item in items(body):
            label, _, quote = item.partition(": ")
            day = int(label.removeprefix("Day "))
            row = days[day]
            assert first <= day <= last
            if day <= report["rows"]["daily_map_last_day"]:
                assert quote == row["daily_map_focus"], day
            else:
                assert quote == row["progress_status"].split(". ")[0], day
            quoted += 1
        if phase["neither_days"]:
            assert f"Days {listed(phase['neither_days'])} have no row." in flat(body)
    assert quoted == 27
    total = len(rows["both"]) + len(rows["progress_only"]) + len(rows["daily_map_only"])
    assert total == 72
    for words in (
        f"The lists below quote {quoted} of the {total} rows word for word.",
        "They are a selection, and the table above counts every row.",
        f"For Days 0 to {mapped}, they quote the Focus cell of the Daily map.",
        f"The Daily map has no row after Day {mapped}.",
        f"Thus for Days {mapped + 1} to {CONFIG.curriculum.days}, they quote the "
        "first sentence of the PROGRESS code status.",
        "A row states what the repository says. It does not prove the work.",
    ):
        assert words in flat(text), words


def test_what_went_wrong_holds_only_ledger_facts(report, pinned):
    rows = report["rows"]
    summary = report["summary"]
    pulls = report["pull_requests"]
    merges = {item["number"]: item for item in pulls["merges"]}
    by_day = {item["day"]: item for item in pulls["days"]}
    late = by_day[summary["most_days_behind_days"][0]]
    text = flat(section(WRONG))

    def reached(on):
        found = [item for item in pulls["days"] if item["reached_main_on"] == on]
        prs = sorted({number for item in found for number in item["branch_prs"]})
        return (
            f"{listed([item['day'] for item in found])} reached main on {on}, "
            f"through {listed([f'#{number}' for number in prs])}."
        )

    stacked = [number for number, item in merges.items() if not item["first_parent"]]
    assert stacked == [102, 104]
    assert {merges[number]["main_commit"] for number in stacked} == {merges[105]["sha"]}
    assert "selected verified code through Day 67" in flat(pinned["README.md"])
    for words in (
        f"{len(rows['neither'])} days have no PROGRESS row and no Daily map row.",
        f"They are Days {listed(rows['neither'])}.",
        f"{rows['days_without_progress_row']} days have no PROGRESS row, and "
        f"{rows['days_without_daily_map_row']} days have no Daily map row.",
        f"The last PROGRESS row is Day {rows['progress_last_day']}, and the last "
        f"Daily map row is Day {rows['daily_map_last_day']}.",
        'The README intro says "selected verified code through Day 67".',
        f"The PROGRESS table has rows to Day {rows['progress_last_day']}.",
        f"{summary['pull_request_days_reached_main_late']} of Days "
        f"{pulls['first_day']} to {pulls['last_day']} reached main after their date.",
        f"Day {late['day']} has the longest delay: its date is {late['date']}, and "
        f"#{late['branch_prs'][0]} reached main on {late['reached_main_on']}.",
        f"Days {listed([day for day, item in by_day.items() if not item['branch_prs']])}"
        " have no pull request whose branch names them.",
        f"{summary['commits_after_curriculum']} commits fall after the date of Day 90.",
        f"#{stacked[0]} and #{stacked[1]} merged into the branches of other pull "
        "requests.",
        f"They reached main through #105 on {merges[105]['reached_main_on']}.",
    ):
        assert words in text, words
    first, last = pulls["first_day"], pulls["last_day"]
    assert f"The table gives the pull requests of Days {first} to {last}." in text
    assert table(section(WRONG), PULL_HEADER) == [
        [
            str(item["day"]),
            item["date"],
            ", ".join(f"#{number}" for number in item["branch_prs"]) or "none",
            item["reached_main_on"] or "none",
            "none" if item["days_behind"] is None else str(item["days_behind"]),
        ]
        for item in pulls["days"]
    ]
    late_dates = ("2026-12-05", "2026-12-06")
    for on in late_dates:
        assert f"Days {reached(on)}" in text, on
    merged_late = [
        item["day"] for item in pulls["days"] if item["reached_main_on"] in late_dates
    ]
    assert merged_late == [84, 86, 87, 88, 89]
    # The README statements of what went wrong, quoted from their sections.
    release = pinned_section(pinned["README.md"], f"## {RELEASE}")
    telemetry = pinned_section(pinned["README.md"], f"## {TELEMETRY}")
    assert missing_sentence() in release
    assert "Evidence boundary:" in telemetry and LIVE in telemetry
    lead = f'- The README section "{RELEASE}" states what went wrong.'
    assert nested(section(WRONG), lead) == [f'"{part}"' for part in MISSING]
    for words in (
        f'The README section "{RELEASE}" states what went wrong.',
        f'It says that "this environment still lacks" {WORDS[len(MISSING)]} parts:',
        f'The README section "{TELEMETRY}" gives the evidence boundary of the '
        "telemetry files.",
        f'It says "{LIVE}"',
    ):
        assert words in text, words


def test_the_open_items_are_the_readme_sentences(report):
    gaps = report["gaps"]
    text = section(OPEN)
    found = []
    numbered = []
    for line in text.splitlines():
        if re.match(r"\d+\. ", line):
            numbered.append(int(line.partition(". ")[0]))
            found.append([line.partition(". ")[2], []])
        elif line.startswith("   - "):
            found[-1][1].append(line[5:])
        elif line.startswith("     ") and line.strip():
            found[-1][1][-1] += " " + line.strip()
        elif line.startswith("   ") and line.strip():
            found[-1][0] += " " + line.strip()

    assert numbered == list(range(1, len(gaps["sections"]) + 1))
    assert [(title, sentences) for title, sentences in found] == [
        (item["section"], item["sentences"]) for item in gaps["sections"]
    ]
    assert (
        f"The README of the pinned commit holds {gaps['sentences']} sentences that "
        f'start with "{gaps["phrase"]}". They fall in {len(gaps["sections"])} '
        "sections."
    ) in flat(text)


def test_the_next_90_days_list_holds_only_open_gaps(report, pinned):
    rows = report["rows"]
    gaps = report["gaps"]
    days = CONFIG.curriculum.days
    text = section(NEXT)
    parts = " ".join(f'- "{part}"' for part in MISSING)

    assert rows["progress_last_day"] < days and days not in rows["both"]
    # Each quote is in the pinned file that the item names.
    assert missing_sentence() in pinned_section(pinned["README.md"], f"## {RELEASE}")
    assert LIVE in pinned_section(pinned["README.md"], f"## {TELEMETRY}")
    assert pinned[LORA_GUIDE].startswith(LORA_TITLE + "\n")
    assert LORA in flat(pinned[LORA_GUIDE])
    for words in (
        "This list holds only gaps that the sealed report or the pinned commit "
        "states.",
        "It is not a plan, and it does not rank the gaps.",
        "Each quote comes from a file of the pinned commit.",
    ):
        assert words in flat(text), words
    assert nested(text, "- The four parts") == [f'"{part}"' for part in MISSING]
    assert items(text) == [
        f"The {WORDS[len(MISSING)]} parts that the README section "
        f'"{RELEASE}" names as missing: {parts}',
        f'Live telemetry. The README says "{LIVE}"',
        f"A LoRA comparison on public data. The LoRA comparison guide, {LORA_GUIDE}, "
        f'says "{LORA}"',
        f"The {gaps['sentences']} open README items above, in "
        f"{len(gaps['sections'])} sections.",
        f"No row for {len(rows['neither'])} days. They are Days "
        f"{listed(rows['neither'])}.",
        f"No Daily map row for Days {rows['daily_map_last_day'] + 1} to {days}.",
        f"No PROGRESS row for Day {days}.",
        'The README intro says "selected verified code through Day 67".',
    ]


def test_the_network_facts_carry_their_date_and_command(report, pinned):
    network = section(NETWORK)
    text = flat(network)
    view, runs, failures, head = blocks(network, "text")
    run_id = shlex.split(blocks(network, "bash")[0])[3]
    conclusion, sha, jobs_field, passed_field = view.split()
    jobs = int(jobs_field.removeprefix("jobs="))
    counts = dict(item.split("=", 1) for item in runs.split())
    lines = failures.splitlines()
    last_failure = lines[-1].split()
    next_time = last_failure[3].removeprefix("next=")
    next_sha = last_failure[4]
    offset = CONFIG.counting.utc_offset
    zone = timezone(
        (-1 if offset[0] == "-" else 1)
        * timedelta(hours=int(offset[1:3]), minutes=int(offset[4:6]))
    )
    local = datetime.fromisoformat(next_time.replace("Z", "+00:00")).astimezone(zone)
    merge = [
        item
        for item in report["pull_requests"]["merges"]
        if item["sha"].startswith(next_sha)
    ]
    readme = pinned["README.md"]
    stale = [
        " ".join(part.split())
        for part in re.split(r"\n\s*\n", readme)
        if "No run of either job" in " ".join(part.split())
    ]
    workflow = ci_jobs(pinned[".github/workflows/ci.yml"])

    assert (conclusion, sha) == ("success", CONFIG.commit[:12])
    assert passed_field == f"successful_jobs={jobs}"
    assert jobs == report["head"]["ci_jobs"] == len(workflow)
    assert int(counts["success"]) + int(counts["failure"]) == int(counts["runs"])
    assert len(lines) == int(counts["failure"])
    assert all(line.split()[2] == "failure" for line in lines)
    assert all(line.endswith(" success") for line in lines)
    assert head == f"{CONFIG.commit}\n"
    # Each run is for a commit of the pinned history.
    git_dir = locate_git_dir(ROOT)
    for line in lines:
        for prefix in (line.split()[1], line.split()[4]):
            found = run_git(["rev-parse", f"{prefix}^{{commit}}"], git_dir=git_dir)
            full = found.decode().strip()
            run_git(
                ["merge-base", "--is-ancestor", full, CONFIG.commit], git_dir=git_dir
            )
    # The run after the last failure is the push of a merge of the ledger.
    assert len(merge) == 1 and merge[0]["first_parent"]
    assert local.date().isoformat() == merge[0]["reached_main_on"]
    assert len(stale) == flat(readme).count("No run of either job")
    assert all(any(f"`{job}`" in part for job in workflow) for part in stale)
    for words in (
        f"Read-only `gh` commands gave them on {CHECKED_ON}.",
        f"Run {run_id} is the CI run of the pinned commit.",
        f"All {jobs} of its jobs passed.",
        f"From {counts['first'][:10]} to {counts['last'][:10]}, CI ran "
        f"{counts['runs']} times for pushes to main.",
        f"{counts['success']} runs passed, and {counts['failure']} runs failed.",
        "gh gives each time in UTC.",
        "The next push run after each failure passed.",
        f"After the failure on {last_failure[0][:10]}, the next push run came on "
        f"{next_time[:10]} in UTC.",
        f"In {offset}, that time falls on {local.date().isoformat()}.",
        f"The run is for `{next_sha}`, the merge of #{merge[0]['number']}, and "
        f"#{merge[0]['number']} reached main on {merge[0]['reached_main_on']}.",
        f"On {CHECKED_ON}, the head of main was the pinned commit.",
        f'The pinned README says "No run of either job" in {len(stale)} paragraphs.',
        "Each of these paragraphs names jobs of the pinned workflow.",
        f"Run {run_id} ran all {jobs} jobs of that workflow on the pinned commit.",
        f"Thus on {CHECKED_ON}, these {len(stale)} statements are out of date.",
    ):
        assert words in text, words
    # The network facts stay in their section, with their check date.
    outside = guide().replace(network, "")
    for token in (
        run_id,
        counts["runs"],
        "successful_jobs",
        *(line.split()[1] for line in lines),
    ):
        assert not re.search(rf"\b{token}\b", outside), token
    shown = "".join(blocks(network, "text"))
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", f"{shown} {CHECKED_ON}")
    allowed = numbers(shown) | {int(part) for day in dates for part in day.split("-")}
    allowed |= {int(part) for part in merge[0]["reached_main_on"].split("-")}
    allowed |= {merge[0]["number"], int(offset[1:3]), int(offset[4:6])}
    assert numbers(prose(network)) <= allowed | {int(run_id), len(stale)}


def test_every_number_in_the_prose_comes_from_the_report(report):
    # Other tests match the quotes word for word and the network facts. So
    # the quotes and the network section do not count here.
    text = flat(guide().replace(section(NETWORK), ""))
    quotes = [phase["title"] for phase in report["phases"]]
    quotes += [item["daily_map_focus"] for item in report["days"]]
    quotes += [
        item["progress_status"].split(". ")[0]
        for item in report["days"]
        if item["progress_status"]
    ]
    quotes += [
        sentence
        for item in report["gaps"]["sections"]
        for sentence in item["sentences"]
    ]
    quotes += QUOTES
    for quote in sorted(filter(None, quotes), key=len, reverse=True):
        text = text.replace(quote, " ")
    # 256 is the digest size in the name SHA-256.
    assert numbers(prose(text)) - cited(report) - set(EXIT_CODES) - {256} == set()


def test_the_exit_codes_and_the_shallow_clone_rule(pinned):
    commands = section(COMMANDS)
    text = flat(commands)
    listed_codes = [
        int(line[2:].partition(":")[0])
        for line in commands.splitlines()
        if re.match(r"- \d+: ", line)
    ]

    assert EXIT_CODES == (0, 1, 2, 3, 130) and listed_codes == list(EXIT_CODES)
    for words in (
        "- 0: success.",
        "- 1: `verify` read a report, and the report failed verification. For "
        "example, its bytes are not canonical JSON, its seal or its config does not "
        "match, or a part differs from the repository.",
        "- 2: a usage error, an input that is not valid, a refused output, or a "
        "ledger that does not pass its own check. A config that pins a tree, a blob "
        "or a tag is not valid.",
        "- 3: git is missing, the config is outside a git repository, or the clone "
        "lacks the pinned commit or cuts its history. A partial clone that lacks a "
        "tree or a blob of the pinned commit also gives exit 3.",
        "- 130: a SIGINT stopped the command.",
        "With exit 1, 2, 3 or 130, `ledger` writes no report.",
        "A clone from `actions/checkout` with its default fetch depth is shallow.",
        "On such a clone, both commands exit 3, and the message names "
        "`fetch-depth: 0`.",
        "Thus a CI job for this lab needs the full history.",
    ):
        assert words in text, words
    assert "fetch-depth: 0" in FETCH_HINT
    # The pinned files have no CI job and no console script for this lab.
    jobs = ci_jobs(pinned[".github/workflows/ci.yml"])
    assert not [job for job in jobs if "retro" in job]
    assert retro_cli.PROG not in console_scripts(pinned["pyproject.toml"])
    for words in (
        f"The parser uses the program name `{retro_cli.PROG}`.",
        "At the pinned commit, pyproject.toml has no console script of that name.",
        "At the pinned commit, CI has no job for this lab.",
        "Until a commit adds the console script, the console script test of this "
        "lab skips.",
    ):
        assert words in text, words


def test_the_command_rules_and_the_reading_rules(report, tmp_path, capsys):
    commands = flat(section(COMMANDS))
    reading = flat(section(READ))
    rules = report["rules"]

    for words in (
        "`ledger` refuses an output that it cannot write before it reads the "
        "history.",
        "It reads the commit that the config pins, in the repository that holds "
        "the config file.",
        "It seals the report and checks it with the independent code of "
        "`retro_verify`.",
        "Then it writes the report in one atomic step. It never writes over the "
        "config.",
        "`verify` reads a report and binds it to the config file.",
        "Then it computes every part again from the same repository with the "
        "independent code.",
    ):
        assert words in commands, words
    # Outside a repository, a refused output still wins: no history was read.
    outside = tmp_path / PATH.name
    shutil.copyfile(PATH, outside)
    code = retro_cli.main(
        ["ledger", "--config", str(outside), "--output", str(tmp_path)]
    )
    assert code == retro_cli.EXIT_INVALID
    assert "regular non-symlink file" in capsys.readouterr().err
    for words in (
        f"A commit date is the author time of the commit in "
        f"{CONFIG.counting.utc_offset}.",
        "It tells when the author made the commit. It does not tell when the work "
        "of a day happened.",
        "A row is a line of the PROGRESS table or of the README Daily map table.",
        "A row states what the repository says about a day. It does not prove the "
        "work.",
        "The main history is the first-parent chain of the pinned commit.",
        "A pull request names a day when the branch in its merge subject has "
        "`day-N` or `days-N-M`.",
        "A day reached main on the date of the first commit of the main history "
        "that brings such a pull request.",
        "The report also lists the pull requests whose commit subjects alone name "
        "a day. That list is inference, and this guide does not use it.",
    ):
        assert words in reading, words
    # Each reading rule repeats a rule that the report states.
    assert "author time of the commit" in rules["dates"]
    assert "It does not prove the work." in rules["rows"]
    for words in (
        "day-N or days-N-M",
        "first-parent commit that brings the merge",
        "That list is inference.",
    ):
        assert words in rules["pull_requests"], words


def test_the_guide_makes_no_claim_and_no_reflection(report):
    boundary = report["evidence_boundary"]
    quotes = [
        sentence
        for item in report["gaps"]["sections"]
        for sentence in item["sentences"]
    ]
    text = flat(guide())
    rest = text
    for sentence in sorted((*quotes, *QUOTES), key=len, reverse=True):
        rest = rest.replace(sentence, " ")

    for word in CLAIMS:
        assert word not in rest.lower(), word
    for word in NEVER:
        assert word not in text.lower(), word
    assert not re.search(r"\b(I|we|We|our|Our|my|My|me)\b", flat(prose(guide())))
    disclaimer = "It does not state what Ajay watched, learned or felt."
    assert disclaimer in text and "This guide holds no personal reflection." in text
    for word in ("watched", "learned", "felt", "enjoyed", "proud"):
        assert text.count(word) == disclaimer.count(word), word
    assert boundary["facts_from_git_objects_only"]
    assert not boundary["working_tree_read_besides_config"]
    assert not boundary["personal_reflection"]
    assert not boundary["author_names_recorded"]
    assert not boundary["email_addresses_recorded"]
    assert not boundary["network_used"] and not boundary["ci_results_used"]
    rules = flat(section(BOUNDARY))
    for words in (
        "The ledger reads its config file and the git objects of the pinned commit. "
        "Every fact comes from those git objects. It records no author name and no "
        "e-mail address.",
        f"The seal does not cover the GitHub facts. They come from the network on "
        f"{CHECKED_ON}.",
        "The personal retrospective, the CV and LinkedIn update and the job "
        "applications are for Ajay. This guide does not hold them.",
    ):
        assert words in rules, words
