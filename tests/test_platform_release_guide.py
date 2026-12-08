"""The Day 90 release report agrees with the code, the configs and the runs.

``docs/inference-platform-release.md`` shows the commands, a diagram of the
platform, one recorded audit, one demo run, the definition of done, the cost
and the open gaps. These tests read each part of the guide. They compare it
with the code, the two configs, the pinned report of
``test_platform_release_recorded``, the demo lines of
``test_platform_release_demo`` and the quoted files.

In a block of command output, a line that starts with four spaces continues
the line above it. It joins that line with one space, or with no space when
that line ends with ``=``.
"""

import ast
import functools
import inspect
import json
import re
import shlex
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import platform_release_audit, platform_release_cli
from ai_journey.platform_release_cli import (
    PROG,
    REPORT_NAME,
    audit_line,
    build_parser,
    step_line,
)
from ai_journey.platform_release_config import SETUP_STEPS, load_config
from ai_journey.platform_release_demo import RADIX_SERVE_CONFIG, TORCH_SKIP
from ai_journey.platform_release_gates import (
    GIT_TIMEOUT_SECONDS,
    RELEASE_RULE,
    check_gates,
    gate_lines,
    load_definition,
    tracked_files,
)
from ai_journey.platform_release_host import ISOLATION_PROBE
from ai_journey.platform_release_report import (
    EVIDENCE_BOUNDARY,
    STEP_FACT_FIELDS,
    derive_steps,
)
from ai_journey.platform_release_verify import verified_line, verify_report
from test_platform_release_demo import (
    CI_TINY,
    CI_TINY_WORDS,
    FIXED_SPANS,
    LINES,
    spans_follow_attempts,
)
from test_platform_release_gates import BASELINE, history, in_git_checkout
import test_platform_release_recorded
from test_platform_release_recorded import (
    RECORDED_AUDIT_JSON,
    recorded,
    second,
    steps,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/inference-platform-release.md"
SRC = ROOT / "src/ai_journey"
DONE = Path("config/day-90-definition-of-done.json")
PLAN = Path("config/day-90-platform-release.json")
COMMAND = ["python", "-m", "ai_journey.platform_release_cli"]
GROUP = re.compile(r'subgraph ([a-z0-9]+) \["([^"]+)"\]')
NODE = re.compile(r'([A-Z][A-Z0-9]*)\["([^"]+)"\]')
EDGE = re.compile(r"([A-Z][A-Z0-9]*) -->(?:\|([^|]+)\|)? ([A-Z][A-Z0-9]*)")
CODE = re.compile(r"([a-z][a-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")
RUNS = "serving and worker run directories"
NOTE = "No HTTP server imports an engine or a simulator"
WRITTEN_FILES = ("metrics.prom", "rules.yml", "traces.otlp.json", "dashboard.json")
QUOTE = re.compile(r'From `([^`]+)`: "(.+)"')


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def prose(text):
    return re.sub(r"```.*?```|`[^`]*`", "", text, flags=re.DOTALL)


def section(title):
    text = guide()
    start = text.index(f"\n## {title}\n")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def blocks(language):
    return re.findall(rf"```{language}\n(.*?)```", guide(), flags=re.DOTALL)


def unwrap(block):
    lines = []
    for line in block.splitlines():
        if line.startswith("    "):
            part = line[4:]
            lines[-1] += part if lines[-1].endswith("=") else " " + part
        else:
            lines.append(line)
    return lines


def output(first):
    """The lines of the one output block whose first line starts with ``first``."""

    found = [unwrap(block) for block in blocks("text") if block.startswith(first)]
    assert len(found) == 1, first
    return found[0]


def table(header):
    lines = guide().splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.replace("`", "").strip() for cell in line.split("|")[1:-1]])
    return rows


def bullets(title):
    items = []
    inside = False
    for line in section(title).splitlines():
        if line.startswith("- "):
            items.append(line[2:])
            inside = True
        elif line.startswith("  ") and inside:
            items[-1] += " " + line.strip()
        else:
            # A blank line or a block ends the list item.
            inside = False
    return items


def documented():
    found = []
    for block in blocks("bash"):
        for line in block.replace("\\\n", " ").splitlines():
            if line.strip():
                found.append(shlex.split(line))
    return found


@functools.cache
def parsed(module):
    return ast.parse((SRC / f"{module}.py").read_text(encoding="utf-8"))


@functools.cache
def local_imports(module):
    """The modules of ``ai_journey`` that ``module`` imports, at any depth of it."""

    found = set()
    for node in ast.walk(parsed(module)):
        names = []
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            names = [node.module] if node.module else [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] == "ai_journey":
                names = parts[1:2] or [alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [
                alias.name.split(".")[1]
                for alias in node.names
                if alias.name.startswith("ai_journey.")
            ]
        found.update(name.split(".")[0] for name in names)
    return frozenset(name for name in found if (SRC / f"{name}.py").is_file())


@functools.cache
def closure(module):
    seen, todo = set(), [module]
    while todo:
        item = todo.pop()
        if item not in seen:
            seen.add(item)
            todo.extend(local_imports(item))
    return frozenset(seen)


@functools.cache
def packages(module):
    """The packages outside the standard library that the import closure loads.

    Imports inside functions count too, and so do ``import_module`` calls with
    a constant name.
    """

    found = set()
    for item in closure(module):
        for node in ast.walk(parsed(item)):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", getattr(node.func, "id", None))
                == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.add(node.args[0].value.split(".")[0])
    return frozenset(found - set(sys.stdlib_module_names) - {"ai_journey"})


@functools.cache
def constants(module):
    return frozenset(
        node.value
        for node in ast.walk(parsed(module))
        if isinstance(node, ast.Constant)
    )


def top_level(module, name):
    found = [
        node
        for node in parsed(module).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name
    ]
    assert len(found) == 1, f"{module} defines no top-level {name}"
    return found[0]


def code(label):
    """The module and the name of a box of code, or None for other boxes."""

    if set(label.split(", ")) <= set(WRITTEN_FILES):
        return None
    match = CODE.fullmatch(label)
    return None if match is None else (match[1], match[2])


def diagram():
    """The nodes, the groups, the group of each node and the arrows."""

    (block,) = blocks("mermaid")
    lines = block.splitlines()
    assert lines[0] == "flowchart TB"
    nodes, groups, member, edges = {}, {}, {}, []
    current = None
    for line in lines[1:]:
        text = line.strip()
        if match := GROUP.fullmatch(text):
            current = match[1]
            groups[current] = match[2]
        elif text == "end":
            current = None
        elif match := NODE.fullmatch(text):
            assert match[1] not in nodes, match[1]
            nodes[match[1]] = match[2]
            member[match[1]] = current
        elif match := EDGE.fullmatch(text):
            edges.append((match[1], match[2], match[3]))
        else:
            raise AssertionError(f"{text!r} is not a node, a group or an arrow")
    return nodes, groups, member, edges


def group_modules(group):
    nodes, _, member, _ = diagram()
    return {
        code(label)[0]
        for node, label in nodes.items()
        if member[node] == group and code(label)
    }


def test_the_documented_commands_parse_and_use_the_configs():
    lines = documented()
    release = [
        argv[len(COMMAND) :] for argv in lines if argv[: len(COMMAND)] == COMMAND
    ]
    gates, audit, verify, demo = (build_parser().parse_args(argv) for argv in release)

    assert [item.command for item in (gates, audit, verify, demo)] == [
        "gates",
        "audit",
        "verify",
        "demo",
    ]
    assert gates.config == DONE
    assert audit.config == verify.config == PLAN
    assert (ROOT / DONE).is_file() and (ROOT / PLAN).is_file()
    assert verify.report == audit.output / REPORT_NAME
    for path in (audit.output, audit.find_links, demo.output):
        assert str(path).startswith("/tmp/"), path
    venv, download = lines[:2]
    assert venv == ["python", "-m", "venv", "/tmp/numpy-pip"]
    assert download[:4] == ["/tmp/numpy-pip/bin/python", "-m", "pip", "download"]
    assert {"--no-deps", "--only-binary=:all:"} <= set(download)
    assert download[download.index("--dest") + 1] == str(audit.find_links)
    assert download[-1] in recorded()["pip_freeze"]
    assert download[-1].startswith("numpy==")
    assert len(lines) == 2 + len(release)
    assert f"The parser uses the program name `{PROG}`." in flat(guide())
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    script = scripts["project"]["scripts"].get(PROG)
    assert script in (None, "ai_journey.platform_release_cli:main")


def test_the_guide_states_the_exit_codes_and_the_audit_needs():
    text = flat(guide())
    config = load_config(ROOT / PLAN)

    for phrase in (
        "- 0: the command succeeded.",
        "- 1: an evidence item is missing, or an audit step, a demo component or "
        "a check failed.",
        "- 2: the command line is not valid, or an input file cannot be read or "
        "is not valid.",
        "- 3: the command did not run. Git is not on `PATH`, or a git command did "
        "not finish in 120 s. Or the root is not the top directory of a git work "
        "tree, or `git ls-files` failed. Or the Python has no `build` package, no "
        "`setuptools` package, no `ensurepip` or no tarfile data filter.",
        "- 130: a SIGINT stopped the command.",
        "When a step fails, `audit` still writes the report and prints its summary "
        "line. Then the check of the report fails, and the command exits 1.",
        "The `audit` command needs git and a Python with `ensurepip` and the "
        "`build` and `setuptools` packages.",
        "pip installs numpy from the index of the config, "
        f"`{config.numpy.index_url}`. That needs a network.",
    ):
        assert phrase in text, phrase
    assert platform_release_cli.EXIT_OK == 0
    assert platform_release_cli.EXIT_REJECTED == 1
    assert platform_release_cli.EXIT_INVALID == 2
    assert platform_release_cli.EXIT_UNAVAILABLE == 3
    assert platform_release_cli.EXIT_INTERRUPTED == 130


# A part of the message of each cause of exit code 3, and the words of the
# guide for that cause.
UNAVAILABLE = {
    "package is not installed for this Python": "no `build` package, no "
    "`setuptools` package",
    "has no ensurepip": "no `ensurepip`",
    "has no tarfile data filter": "no tarfile data filter",
    "git did not finish in": "a git command did not finish in 120 s",
    "git is not on PATH": "Git is not on `PATH`",
    "is not a git work tree": "the root is not the top directory of a git work tree",
    "is not the top directory of its git work tree": "the root is not the top "
    "directory of a git work tree",
    "git ls-files failed": "`git ls-files` failed",
}


def test_the_guide_names_each_cause_of_exit_code_3():
    text = flat(guide())
    found = []
    for path in sorted(SRC.glob("platform_release_*.py")):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Raise)
                and isinstance(node.exc, ast.Call)
                and getattr(node.exc.func, "id", None)
                == "PlatformReleaseUnavailableError"
            ):
                found.append(ast.get_source_segment(source, node.exc))

    assert len(found) == len(UNAVAILABLE)
    for segment in found:
        (key,) = [key for key in UNAVAILABLE if key in segment]
        assert UNAVAILABLE[key] in text, segment
    assert GIT_TIMEOUT_SECONDS == 120
    assert '("build", "setuptools")' in inspect.getsource(
        platform_release_audit._tool_versions
    )


def test_each_box_of_the_diagram_names_code_or_files_of_the_code():
    nodes, _, member, edges = diagram()
    others = []

    for node, label in nodes.items():
        if code(label):
            module, name = code(label)
            top_level(module, name)
        elif set(label.split(", ")) <= set(WRITTEN_FILES):
            assert [edge for edge in edges if edge[2] == node], label
        else:
            others.append(label)
    assert sorted(others) == sorted([RUNS, NOTE])
    assert member[next(node for node, label in nodes.items() if label == NOTE)] is None
    assert len(nodes) == 27 and len(edges) == 17


def test_each_arrow_of_the_diagram_follows_the_code():
    nodes, _, member, edges = diagram()

    for start, label, end in edges:
        source, target = nodes[start], nodes[end]
        if label == "is a subclass of":
            (module, name), (base_module, base) = code(source), code(target)
            bases = {ast.unparse(item) for item in top_level(module, name).bases}
            assert base in bases and base_module in local_imports(module)
        elif target == RUNS:
            assert label == "writes" and member[start] == "day70" and code(source)
            # The code that writes a run directory names its trace file.
            assert "trace.json" in constants(code(source)[0]), source
        elif source == RUNS:
            assert label is None and member[end] == "day73"
            assert {"serving_recovery_verify", "recovery_verify"} <= closure(
                code(target)[0]
            )
        elif code(target) is None:
            assert label == "writes"
            assert set(target.split(", ")) <= constants(code(source)[0]), target
        else:
            assert label in ("uses", "runs", "starts and restarts"), label
            assert code(target)[0] in closure(code(source)[0]), (source, target)


def test_each_group_imports_what_its_title_names():
    _, groups, _, _ = diagram()
    rules = {
        "Torch-free": lambda found: "torch" not in found,
        "with torch": lambda found: "torch" in found,
        "standard library only": lambda found: not found,
    }

    assert list(groups) == ["sim", "measured", "day48", "day70", "day73"]
    for group, title in groups.items():
        (rule,) = [check for key, check in rules.items() if key in title]
        assert group_modules(group), group
        for module in group_modules(group):
            assert rule(packages(module)), (title, module, sorted(packages(module)))


def test_no_http_server_imports_an_engine_or_a_simulator():
    servers = set()
    for path in sorted(SRC.glob("*.py")):
        if "HTTPServer" in path.read_text(encoding="utf-8"):
            for node in parsed(path.stem).body:
                bases = [ast.unparse(item) for item in getattr(node, "bases", ())]
                if any(base.endswith("HTTPServer") for base in bases):
                    servers.add(path.stem)
    labs = group_modules("sim") | group_modules("measured")
    stacks = {"day48": group_modules("day48"), "day70": group_modules("day70")}

    assert servers == {"ddp_http", "serving_recovery_server"}
    assert servers <= stacks["day48"] | stacks["day70"]
    for module in stacks["day48"] | stacks["day70"]:
        assert not closure(module) & labs, module
    for module in labs:
        assert not closure(module) & (stacks["day48"] | stacks["day70"]), module
    for module in stacks["day48"]:
        assert not closure(module) & stacks["day70"], module
    for module in stacks["day70"]:
        assert not closure(module) & stacks["day48"], module
    assert "prefix_cache_workload" in local_imports("radix_serve_workload")
    dashboard = top_level("telemetry_dashboard_report", "build_dashboard_artifact")
    assert [item.arg for item in dashboard.args.args] == ["config"]
    text = flat(guide())
    for phrase in (
        "The two HTTP servers import no engine and no simulator. The engines and "
        "the simulators import no HTTP server.",
        "The Day 48 code and the Day 70 code do not import each other.",
        "The Day 73 exports check each Day 70 run with the Day 70 verifiers.",
        "The radix prefix reuse lab makes its requests with the Day 87 workload "
        "code.",
        "A third command writes a Grafana dashboard from its config only.",
    ):
        assert phrase in text, phrase


def test_the_setup_steps_and_the_component_table_follow_the_audit_plan():
    config = load_config(ROOT / PLAN)
    text = flat(guide())
    listed = re.findall(r"^[0-9]+\. `([a-z-]+)`:", guide(), flags=re.MULTILINE)
    rows = []
    for component in dict.fromkeys(step.component for step in config.steps):
        group = [step for step in config.steps if step.component == component]
        kinds = [step.args[0] for step in group]
        if kinds == ["verify"]:
            assert group[0].args[2].startswith("{source}/config/day-90-recorded-")
            action = "check the recorded report"
        elif kinds == ["run", "verify"]:
            action = "run, then check the run"
        elif kinds == ["export", "verify", "export", "verify", "dashboard", "verify"]:
            action = "export, then check each export"
        else:
            assert len(kinds) == 2 and kinds[1] == "verify", kinds
            action = "write a report, then check it"
        seals = {step.seal for step in group if step.seal is not None}
        assert len(seals) <= 1
        seal = seals.pop()[:8] if seals else "none"
        rows.append([component, str(len(group)), action, seal])

    assert listed == list(SETUP_STEPS)
    assert f"The audit does {len(SETUP_STEPS)} setup steps:" in text
    assert f"Then the audit runs the {len(config.steps)} component steps of" in text
    assert f"pip installs `{config.numpy.requirement}`, the requirement" in text
    assert table("| Component | Steps | What the steps do | Seal |") == rows
    assert len(config.pinned_seals) == 14


def test_the_guide_names_the_tests_that_pin_each_seal():
    config = load_config(ROOT / PLAN)
    text = flat(guide())
    pinned = {step.component: step.seal for step in config.steps if step.seal}

    for component, seal in pinned.items():
        lab = component.split("-", 2)[2].replace("-", "_")
        # The parser joins the parts of a wrapped string into one constant.
        bodies = [
            node.value
            for path in sorted((ROOT / "tests").glob(f"test_{lab}*.py"))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        assert bodies, component
        if component == "day-73-telemetry":
            assert not any(seal in body for body in bodies), component
        else:
            assert any(seal in body for body in bodies), component
    fresh = (ROOT / "tests/test_platform_release_config.py").read_text("utf-8")
    assert "def test_the_pinned_dashboard_seal_is_a_fresh_build(" in fresh
    dashboard = [
        step.id for step in config.steps if step.seal == pinned["day-73-telemetry"]
    ]
    assert dashboard == ["telemetry-dashboard", "telemetry-dashboard-verify"]
    serving = config.step("serving-recovery-run")
    assert dict(serving.fields) == {
        "verified": True,
        "recovered": True,
        "requests": 48,
        "duplicate_executions": 0,
    }
    for phrase in (
        "The tests of the Day 86 to 89 labs pin the seals of those labs.",
        "The Day 73 seal is the seal of the dashboard report, and only the two "
        "dashboard steps have it. No Day 73 test pins that seal. A test of this "
        "release builds the dashboard again and checks that seal.",
        "The serving run step needs `verified` and `recovered` to be true, "
        "`requests` to be 48 and `duplicate_executions` to be 0.",
        "In that case, the serving run step fails, and the audit exits 1.",
        "The verifier also reads each last line, the probe, the pip freeze and the "
        "summary again with its own code.",
        "Then it compares the canonical bytes of these values with the report.",
    ):
        assert phrase in text, phrase


def test_the_audit_facts_of_the_guide_are_in_the_recorded_report():
    by_id = steps()
    report = recorded()
    variables = report["step_environment"]["variables"]
    text = flat(guide())

    assert by_id["build-wheel"]["argv"][1:5] == [
        "-m",
        "build",
        "--wheel",
        "--no-isolation",
    ]
    assert report["wheel"]["source_date_epoch"] == report["commit"]["commit_time"]
    assert {"--no-deps", "--no-index"} <= set(by_id["install-wheel"]["argv"])
    assert by_id["install-wheel"]["argv"][-1].startswith("{output}/dist/")
    assert by_id["install-numpy"]["argv"][-4:-1] == [
        "--no-index",
        "--find-links",
        "{wheelhouse}",
    ]
    assert {"freeze", "--all"} <= set(by_id["pip-freeze"]["argv"])
    shown = ", ".join(f"`{name}`" for name in variables[:-1])
    assert f"holds only {shown} and `{variables[-1]}`." in text
    for phrase in (
        "`SOURCE_DATE_EPOCH` holds the commit time.",
        "It installed the wheel from `{output}/dist` and numpy from the local "
        "wheelhouse.",
        "With `--find-links`, pip installs numpy from that wheelhouse with "
        "`--no-index`.",
    ):
        assert phrase in text, phrase


def test_a_skipped_step_names_the_step_that_blocked_it():
    config = load_config(ROOT / PLAN)
    report = recorded()
    facts = [{key: item[key] for key in STEP_FACT_FIELDS} for item in report["steps"]]
    index = SETUP_STEPS.index("install-numpy")
    facts[index]["exit_code"] = 1
    for item in facts[index + 1 :]:
        item.update(
            ran=False,
            exit_code=None,
            error=None,
            elapsed_seconds=None,
            last_stdout_line=None,
            last_stderr_line=None,
        )

    records, _ = derive_steps(
        config, facts, wheel=report["wheel"], pip_freeze=report["pip_freeze"]
    )

    assert records[index + 1]["status"] == "skipped"
    assert records[index + 1]["reason"] == "install-numpy did not pass"
    assert "a reason such as `install-numpy did not pass`" in flat(guide())


def test_the_environment_table_is_the_recorded_report():
    report = recorded()
    host, python, wheel = report["host"], report["audit_python"], report["wheel"]
    (numpy,) = report["numpy_source"]["wheels"]
    memory = host["memory_bytes"]

    assert memory % 2**30 == 0
    assert report["commit"]["dirty"] is False and python["in_virtual_environment"]
    assert report["environment"]["torch_found"] is False
    assert table("| Fact | Recorded value |") == [
        ["Commit", report["commit"]["commit"]],
        ["Tree", report["commit"]["tree"]],
        ["Dirty entries", str(report["commit"]["dirty_entries"])],
        ["System", f"{host['system']} {host['release']}, {host['platform']}"],
        ["CPU", f"{host['cpu_model']}, {host['machine']}, {host['cpu_count']} CPUs"],
        ["Memory", f"{memory} bytes ({memory // 2**30} GiB)"],
        ["Audit Python", f"{python['implementation']} {python['version']} in a venv"],
        [
            "Build tools",
            f"build {python['build_version']}, "
            f"setuptools {python['setuptools_version']}",
        ],
        ["Wheel", f"{wheel['file']}, {wheel['bytes']} bytes"],
        ["numpy wheel", f"{numpy['file']}, {numpy['bytes']} bytes"],
        ["New venv", ", ".join(report["pip_freeze"][1:])],
        ["Torch in the new venv", "no"],
        ["Start", report["started_utc"]],
        ["End", report["finished_utc"]],
        ["Load averages before", ", ".join(map(str, report["load_average_before"]))],
        ["Load averages after", ", ".join(map(str, report["load_average_after"]))],
    ]
    text = flat(guide())
    assert f"The SHA-256 of the wheel file is `{wheel['sha256']}`." in text
    assert f"The SHA-256 of the numpy wheel file is `{numpy['sha256']}`." in text
    assert f'The report states its own boundary: "{EVIDENCE_BOUNDARY}"' in text


def test_the_audit_block_is_what_the_recorded_audit_printed():
    report = recorded()
    elapsed = sorted((item["elapsed_seconds"], item["id"]) for item in report["steps"])[
        ::-1
    ]
    summary = report["summary"]
    text = flat(guide())

    assert output("step id=") == [
        *(step_line(item) for item in report["steps"]),
        audit_line(report, Path("{output}") / REPORT_NAME),
    ]
    assert (
        f"All {summary['steps']} steps passed, and all {summary['pinned_seals']} "
        "pinned seals matched."
    ) in text
    assert summary["passed"] == summary["steps"]
    assert summary["pinned_seals_matched"] == summary["pinned_seals"]
    total = round(sum(item["elapsed_seconds"] for item in report["steps"]), 2)
    assert f"The step times add up to {total} s." in text
    (first, first_id), (second, second_id) = elapsed[:2]
    assert (
        f"The slowest steps were `{first_id}` at {first} s and `{second_id}` at "
        f"{second} s."
    ) in text


def test_the_verify_line_and_the_second_audit_are_the_recorded_ones():
    payload = (RECORDED_AUDIT_JSON + "\n").encode("ascii")
    facts = verify_report(recorded(), load_config(ROOT / PLAN), payload=payload)
    other = second()
    start, end = (other[key][11:19] for key in ("started_utc", "finished_utc"))
    sentence = f"A second audit of the same commit ran from {start} to {end} UTC."

    assert output("verified_platform_audit=") == [verified_line(facts)]
    assert output("platform_audit=") == [
        audit_line(other, Path("{output}") / REPORT_NAME)
    ]
    assert sentence in flat(guide())


def test_the_guide_names_the_audited_commit():
    commit = recorded()["commit"]["commit"]
    docstring = " ".join(test_platform_release_recorded.__doc__.split())
    text = flat(guide())

    assert f"commit {commit[:8]}" in docstring
    for phrase in (
        f"A test pins one real audit of commit `{commit[:8]}`. That commit adds "
        "the demo.",
        "The later commits of this release do not change the audit plan. But "
        "they change files in `src`: the verifier, the report parsers and some "
        "docstrings.",
        "So no recorded audit is of the last commit of this release.",
        "`SECOND_AUDIT_JSON`",
        "An earlier second audit ran from 08:15:00 to 08:15:48 UTC. It printed "
        "the same wheel SHA-256, but its report file was not kept.",
    ):
        assert phrase in text, phrase


# The files in src that commits after the recorded commit change, as the
# guide names them: the verifier, the report parsers and some docstrings.
CHANGED_AFTER_RECORDING = {
    "src/ai_journey/platform_release_audit.py",
    "src/ai_journey/platform_release_cli.py",
    "src/ai_journey/platform_release_host.py",
    "src/ai_journey/platform_release_report.py",
    "src/ai_journey/platform_release_verify.py",
}


PLATFORM_SOURCES = "src/ai_journey/platform_release_"
RETRO_SOURCES = "src/ai_journey/retro_"


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_commits_after_the_recorded_audit_keep_its_plan():
    commit = recorded()["commit"]["commit"]
    if history("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        pytest.skip("this clone does not hold the recorded commit")
    changed = history("diff", "--name-only", commit, "HEAD").stdout.split()

    assert str(PLAN) not in changed
    platform = {path for path in changed if path.startswith(PLATFORM_SOURCES)}
    others = {path for path in changed if path.startswith("src/")} - platform
    assert platform == CHANGED_AFTER_RECORDING
    # The release merges the retrospective lab, which adds its own modules.
    assert all(path.startswith(RETRO_SOURCES) for path in others), others
    assert "The release also adds the `retro_*` modules of the Day 90" in guide()


def test_the_demo_block_has_the_lines_of_the_demo():
    lines = output("demo serving:")

    assert len(lines) == len(LINES) == 11
    for index, (line, pattern) in enumerate(zip(lines, LINES, strict=True)):
        if index == 8:
            assert line.startswith("demo radix-serve: radix_serve_measurement=")
            assert CI_TINY_WORDS in line
        else:
            assert re.fullmatch(pattern, line), line
    assert spans_follow_attempts(lines[0], lines[5])
    assert (
        "These values can change from run to run: the attempt counts, the "
        "duplicate executions, the span count, the times and the radix-serve "
        "seal. The traces have one span for each attempt, one span for each "
        f"request and {FIXED_SPANS} more spans."
    ) in flat(guide())
    assert output(TORCH_SKIP) == [TORCH_SKIP]
    assert f"`{RADIX_SERVE_CONFIG}`" in guide()
    path = ROOT / RADIX_SERVE_CONFIG
    assert json.loads(path.read_text(encoding="ascii")) == CI_TINY
    assert (
        "So it runs the code of the checkout in the Python of the command, not in "
        "a new venv."
    ) in flat(guide())


def test_the_definition_of_done_table_is_the_config():
    definition = load_definition(ROOT / DONE)

    assert table("| Id | Condition | Status |") == [
        [str(item.id), item.title, item.status] for item in definition.conditions
    ]
    assert all(item.gap is not None for item in definition.conditions)
    assert output("The artifact is not done") == [RELEASE_RULE]
    met = [item for item in definition.conditions if item.status == "met"]
    assert len(met) == 3
    assert "also for the three conditions that are met." in flat(guide())


def test_the_guide_gives_the_new_status_and_the_gap_of_condition_10():
    release = load_definition(ROOT / DONE).condition(10)

    assert release.status == "partly-met"
    assert output(release.gap.split(",")[0]) == [release.gap]
    assert BASELINE[9] == "not-met"
    for phrase in (
        "The first commit of this release adds the config, with condition 10 not "
        "met.",
        "So the config now scores condition 10 as partly met. Conditions 4 and 5 "
        "stay not met.",
    ):
        assert phrase in flat(guide()), phrase
    assert "docs/inference-platform-release.md" in release.evidence.paths


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_first_commit_of_the_config_scored_condition_10_as_not_met():
    if history("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow clone does not hold the whole history")
    added = history("log", "--diff-filter=A", "--format=%H", "--", str(DONE))
    (first,) = added.stdout.split()
    old = json.loads(history("show", f"{first}:{DONE}").stdout)

    # The parent of that commit has no config, so the release added it.
    assert history("cat-file", "-e", f"{first}^:{DONE}").returncode != 0
    assert [item["status"] for item in old["conditions"]] == list(BASELINE)
    assert BASELINE[9] == "not-met"


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_gates_summary_is_the_summary_of_this_checkout():
    results = check_gates(load_definition(ROOT / DONE), ROOT, tracked_files(ROOT))

    assert output("gates conditions=") == [gate_lines(results)[-1]]


def test_each_quote_of_the_gaps_is_in_its_file():
    quotes = [QUOTE.fullmatch(item) for item in bullets("What remains blocked")]
    long = [line.partition(": ") for line in output("README.md: What went wrong:")]

    assert len(quotes) == 15 and all(quotes)
    assert len(long) == 2
    for path, quote in [(match[1], match[2]) for match in quotes] + [
        (path, quote) for path, _, quote in long
    ]:
        source = (ROOT / path).read_text(encoding="utf-8")
        assert flat(quote) in flat(source), path


def test_the_cost_is_the_figure_of_project_1():
    project1 = flat((ROOT / "docs/project1-release.md").read_text(encoding="utf-8"))
    text = flat(guide())
    limit = "a total INR cost is unavailable and is not inferred"

    assert (
        "External cloud and GPU spend for the checked-in CPU fixtures is "
        "**\u20b90**." in project1
    )
    assert limit in project1
    for phrase in (
        "So the external cloud and GPU spend is 0 rupees.",
        "`docs/project1-release.md` gives the same figure for the checked-in CPU "
        "fixtures.",
        "So the total cost in rupees is unknown.",
        f'"{limit}"',
    ):
        assert phrase in text, phrase


def test_the_guide_keeps_what_went_wrong():
    lines = output("ajay-ai-journey 0.1.0 requires matplotlib")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert lines == [
        "ajay-ai-journey 0.1.0 requires matplotlib<4,>=3.7, which is not installed.",
        "ajay-ai-journey 0.1.0 requires torch<3,>=2.2, which is not installed.",
    ]
    assert lines[-1] == steps()["install-numpy"]["last_stderr_line"]
    assert steps()["install-numpy"]["exit_code"] == 0
    assert {"matplotlib>=3.7,<4", "torch>=2.2,<3"} <= set(
        project["project"]["dependencies"]
    )
    assert "real(os.path.dirname(sys.executable))" in ISOLATION_PROBE
    assert "Now the probe resolves only the directory of the executable." in flat(
        guide()
    )
    wrong = bullets("What went wrong")
    (pin,) = [item for item in wrong if "spans=119" in item]
    old, new = re.findall(r"`(demo traces: [^`]+)`", pin)
    assert (old, new) == (
        "demo traces: spans=117 traces=2",
        "demo traces: spans=119 traces=2",
    )
    assert re.fullmatch(LINES[5], old) and re.fullmatch(LINES[5], new)
    assert f"the attempt count plus the request count plus {FIXED_SPANS}." in pin
    for phrase in (
        "Four runs of the test suite failed on commits that have this test.",
        "At commits `bcbe8a37`, `04d189fd` and `f456ba26`, the test printed",
        "The log of the failed run at commit `6a49ad5a` was not kept, so its cause "
        "is unknown.",
        "The four commits before it keep the old test, so their tests can still "
        "fail.",
    ):
        assert phrase in pin, phrase
    (duplicates,) = [item for item in wrong if "`duplicate_executions=0`" in item]
    assert "The audit plan still needs 0, so a run with a duplicate execution " in (
        duplicates
    )
    assert "duplicate_executions=[0-9]+" in LINES[0]
    serving = load_config(ROOT / PLAN).step("serving-recovery-run")
    assert dict(serving.fields)["duplicate_executions"] == 0


def test_the_checklist_keeps_each_open_item():
    items = bullets("Limitation checklist")
    done = [item[4:] for item in items if item.startswith("[x] ")]
    still_open = [item[4:] for item in items if item.startswith("[ ] ")]
    summary = recorded()["summary"]

    assert len(done) + len(still_open) == len(items) == 17
    assert (
        f"All {summary['steps']} steps of the recorded audit passed, and all "
        f"{summary['pinned_seals']} pinned seals matched."
    ) in done
    assert (
        "The README Quick start installs the package before it runs the console "
        "scripts."
    ) in done
    for item in (
        "One macOS host ran the audit. No Linux host ran it. Tests with stand-in "
        "files cover the Linux host facts.",
        "Nothing in this repository runs NVIDIA GPUs, CUDA, vLLM or SGLang.",
        "The repository has no public release tag.",
        "The demo runs in the Python of the checkout, not in a new venv.",
        "The recorded audit is of an earlier commit of this release, not of its "
        "last commit. The later commits change the verifier, the report parsers "
        "and some docstrings.",
        "Two guides name run commits that are not on the main branch.",
    ):
        assert item in still_open, item
    assert recorded()["host"]["system"] == "Darwin"


def test_each_link_names_a_file_of_the_repository():
    links = re.findall(r"\]\(([^)]+)\)", guide())

    assert len(links) == 13
    for link in links:
        assert (GUIDE.parent / link).is_file(), link


def test_the_guide_is_ascii_narrow_and_keeps_its_boundaries():
    text = guide()
    definition = load_definition(ROOT / DONE)

    assert text.isascii()
    assert max(len(line) for line in text.splitlines()) <= 82
    assert "/Users/" not in text
    assert re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) is None
    assert ";" not in prose(text)
    for claim in (
        "vLLM ran",
        "SGLang ran",
        "served with vLLM",
        "served with SGLang",
        "production ready",
        "production-ready",
        "ready for production",
        "on an NVIDIA",
        "CUDA run",
        "multi-GPU run passed",
        "state of the art",
        "high quality",
    ):
        assert claim.lower() not in text.lower(), claim
    for phrase in (
        "The four commands use no GPU and start no vLLM, SGLang or cloud instance.",
        "It is a set of separate labs from Days 48, 70, 73 and 86 to 89, not one "
        "program.",
        "So the audit does not measure them again.",
        "The audit does not run the Day 48 service.",
    ):
        assert phrase in flat(text), phrase
    assert definition.condition(4).status == "not-met"
    assert definition.condition(5).status == "not-met"
