import json
import re
import shlex
import tomllib
from pathlib import Path

from test_serving_report import _report

from ai_journey.serving_evidence_cli import build_parser, main
from ai_journey.serving_recovery_cli import main as recovery_main
from ai_journey.serving_report import seal_serving_report
from ai_journey.serving_report_io import write_sealed_report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "serving-reliability.md"
COMMAND = "ai-journey-serving-evidence"
RECOVERY_COMMAND = "ai-journey-serving-recovery"
# A word of the guide that names a file or folder of the repository.
REPOSITORY_PATH = re.compile(
    r"(?:artifacts|config|data|docs|scripts|src|tests|tools)/\S+"
)


def flat(text):
    return " ".join(text.split())


def bash_lines(text):
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        yield from block.replace("\\\n", " ").splitlines()


def ci_job(name):
    """The text of one job of the workflow, up to the next job."""

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split(f"\n  {name}:\n", 1)[1]
    following = re.search(r"^  \S", job, flags=re.MULTILINE)
    return job if following is None else job[: following.start()]


def test_serving_evidence_cli_emits_verified_receipt(tmp_path: Path, capsys):
    path = tmp_path / "report.json"
    sealed = seal_serving_report(_report())
    write_sealed_report(path, sealed)

    assert main([str(path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {
        "engine_label": "fixture-engine",
        "execution_kind": "cpu_fixture",
        "report_sha256": sealed.report_sha256,
        "verified": True,
    }


def test_serving_evidence_cli_fails_closed_for_tampered_input(tmp_path: Path, capsys):
    path = tmp_path / "report.json"
    sealed = seal_serving_report(_report())
    write_sealed_report(path, sealed)
    document = json.loads(path.read_text())
    document["report"]["snapshot"]["peak_memory_bytes"] += 1
    path.write_text(json.dumps(document))

    assert main([str(path)]) == 1
    assert "digest mismatch" in capsys.readouterr().err


def test_the_guide_names_only_repository_paths_that_exist():
    text = GUIDE.read_text(encoding="utf-8")
    words = re.findall(r"`([^`\s]+)`", text)
    for line in bash_lines(text):
        words += shlex.split(line)
    paths = [word for word in words if REPOSITORY_PATH.fullmatch(word)]

    for path in paths:
        assert (ROOT / path).exists(), path
    assert "tests/test_serving_evidence_integration.py" in paths
    assert "config/ddp-lab.json" in paths


def test_the_guide_verifies_a_report_that_the_reader_wrote(tmp_path: Path, capsys):
    text = GUIDE.read_text(encoding="utf-8")
    commands = [
        words[1:]
        for words in map(shlex.split, bash_lines(text))
        if words[:1] == [COMMAND]
    ]
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    writers = sorted(
        source.name
        for source in (ROOT / "src" / "ai_journey").glob("*.py")
        if "write_sealed_report" in source.read_text(encoding="utf-8")
    )
    job = ci_job("serving-evidence-cpu")

    assert (
        pyproject["project"]["scripts"][COMMAND]
        == "ai_journey.serving_evidence_cli:main"
    )
    assert build_parser().prog == COMMAND
    assert commands == [["/tmp/serving-lab/serving-evidence.json"]]
    assert str(build_parser().parse_args(commands[0]).report).startswith("/tmp/")
    # Only the module that defines write_sealed_report names it.
    assert writers == ["serving_report_io.py"]
    assert "tests/test_serving_evidence_integration.py" in job
    assert job.count(COMMAND) == 1
    assert f"{COMMAND} --help" in job
    for phrase in (
        "The repository holds no report in the format that `write_sealed_report` "
        "writes, and no command of the package writes one.",
        "The test `tests/test_serving_evidence_integration.py` builds, seals and "
        "writes one CPU fixture report in a temporary directory.",
        "CI job `serving-evidence-cpu` runs that test. It runs the installed "
        "command only with `--help`.",
        "Verify a report that `write_sealed_report` wrote, without executing a "
        "model.",
        "the engine label, execution kind, report digest and `verified: true`",
    ):
        assert phrase in flat(text), phrase

    path = tmp_path / "serving-evidence.json"
    write_sealed_report(path, seal_serving_report(_report()))
    assert main([str(path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert sorted(receipt) == [
        "engine_label",
        "execution_kind",
        "report_sha256",
        "verified",
    ]
    assert receipt["verified"] is True


def test_the_guide_names_a_recovery_report_that_the_command_rejects(
    tmp_path: Path, capsys
):
    text = GUIDE.read_text(encoding="utf-8")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    run_dir = tmp_path / "run"
    argv = ["run", "--source", str(ROOT / "data" / "day-19-demo-names.txt")]
    argv += ["--config", str(ROOT / "config" / "day-70-serving-recovery.json")]

    assert (
        pyproject["project"]["scripts"][RECOVERY_COMMAND]
        == "ai_journey.serving_recovery_cli:main"
    )
    assert (
        f"The command `{RECOVERY_COMMAND} run` writes a sealed report in a "
        f"different format, and `{COMMAND}` rejects that report."
    ) in flat(text)
    # Exit code 3 means that the evidence verifies but the run did not recover.
    # The command writes the sealed report before it returns either code.
    assert recovery_main([*argv, "--run-dir", str(run_dir)]) in (0, 3)
    capsys.readouterr()
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["kind"] == "ai-journey-serving-recovery-report"
    assert "report_sha256" in report
    assert set(report) != {"report", "report_sha256"}

    assert main([str(run_dir / "report.json")]) == 1
    assert "sealed report has unexpected fields" in capsys.readouterr().err
