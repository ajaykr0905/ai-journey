"""The Day 90 clean-environment audit: build, install and run the platform.

``run_audit`` takes the audit plan and a new output directory. It does the
seven setup steps, then each component step of the plan:

1. ``source-archive``: ``git archive`` of HEAD, unpacked into
   ``{output}/source`` with the tarfile data filter. So the audit builds the
   commit, and no local change of the checkout gets into the wheel;
2. ``build-wheel``: ``python -m build --wheel --no-isolation`` of that
   source, with ``SOURCE_DATE_EPOCH`` set to the commit time;
3. ``create-venv``: ``python -m venv`` with no system site packages;
4. ``install-wheel``: pip installs the wheel with no deps and no index;
5. ``install-numpy``: pip installs the numpy requirement of the config,
   from the ``--find-links`` wheelhouse with no index, or from the index of
   the config;
6. ``probe-isolation``: the probe of ``platform_release_host`` runs in the
   new environment;
7. ``pip-freeze``: ``pip freeze --all`` of the new environment.

Each component step runs ``{venv}/bin/<command>`` in ``{output}/work``. Its
environment holds only PATH (``{venv}/bin``), HOME and TMPDIR (new
directories in the output), PIP_CONFIG_FILE (the null device) and
PYTHONUTF8. A step runs only when each step that it depends on passed.
``{output}/logs`` keeps the full stdout and stderr of each step. The report
keeps the last line of each, with each root path replaced by its name.

Before it writes anything, the audit refuses an output directory that is
not new or empty, or that is inside the repository. It also refuses a
wheelhouse with no numpy wheel. A host with no git, no ``build`` or
``setuptools`` package, no ``ensurepip`` or no tarfile data filter is
unavailable, and so is a root that is not the top directory of a git work
tree.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from .platform_release_config import AuditConfig, Step
from .platform_release_gates import GitRunner, git_command, run_git
from .platform_release_host import (
    ISOLATION_PROBE,
    Redactor,
    git_facts,
    host_facts,
    load_averages,
    other_site_directories,
    python_facts,
    utc_now,
)
from .platform_release_io import PlatformReleaseUnavailableError, require
from .platform_release_report import MAX_LINE, blocking_step, build_report, derive_steps

SETUP_TIMEOUT_SECONDS = 900
STEP_TIMEOUT_SECONDS = 600
MAX_WHEELHOUSE_WHEELS = 16
PROBE_NAME = "isolation_probe.py"
PIP = ("-m", "pip")
PIP_QUIET = ("--no-cache-dir", "--disable-pip-version-check", "--no-input")
_PLAIN_PATH = re.compile(r"[A-Za-z0-9._/-]+")


@dataclass(frozen=True)
class Completed:
    """The result of one process: its exit code or an error, and its output."""

    exit_code: int | None
    stdout: bytes
    stderr: bytes
    error: str | None = None


ProcessRunner = Callable[[Sequence[str], Path, Mapping[str, str], float], Completed]


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (AttributeError, OSError):
        process.kill()


def run_process(
    argv: Sequence[str], cwd: Path, environment: Mapping[str, str], timeout: float
) -> Completed:
    """Run one process in its own session, and stop the whole group on timeout."""

    try:
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError:
        return Completed(None, b"", b"", "the command was not found")
    except OSError:
        return Completed(None, b"", b"", "the command could not start")
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        try:
            stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            stdout, stderr = b"", b""
        return Completed(None, stdout, stderr, f"did not finish in {timeout:g} s")
    except BaseException:
        _kill_group(process)
        process.wait()
        raise
    return Completed(process.returncode, stdout, stderr)


def last_line(data: bytes, redact: Redactor) -> str | None:
    """The last line of an output that holds text, with each root redacted."""

    for line in reversed(data.decode("utf-8", "replace").splitlines()):
        if line.strip():
            return redact(line.strip())[:MAX_LINE].strip()
    return None


def file_facts(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"file": path.name, "sha256": digest.hexdigest(), "bytes": size}


def _inside(path: Path, root: Path) -> bool:
    path, root = Path(os.path.realpath(path)), Path(os.path.realpath(root))
    return path == root or root in path.parents


def _ascii_path(path: Path, label: str) -> None:
    value = str(path)
    require(
        value.isascii() and value.isprintable(),
        f"{label} must be a path of printable ASCII characters",
    )


def check_output_directory(output: Path, root: Path) -> None:
    """Refuse an output that is not new or empty, or that is in the repository."""

    # pip names the wheel in its freeze as a file URL. A plain path keeps that
    # URL equal to the path, so the redactor can replace it.
    require(
        _PLAIN_PATH.fullmatch(str(output)) is not None,
        "the output directory must be a path of letters, digits, '.', '_', "
        "'-' and '/' only",
    )
    require(not output.is_symlink(), "the output directory must not be a symlink")
    if output.exists():
        require(
            output.is_dir() and not any(output.iterdir()),
            "the output directory must be new or empty",
        )
    require(
        not _inside(output, root),
        "the output directory must be outside the repository",
    )


def _wheelhouse(find_links: Path) -> list[dict[str, object]]:
    _ascii_path(find_links, "the wheelhouse")
    require(find_links.is_dir(), "the --find-links wheelhouse must be a directory")
    wheels = sorted(item for item in find_links.glob("numpy-*.whl") if item.is_file())
    require(
        0 < len(wheels) <= MAX_WHEELHOUSE_WHEELS,
        f"the wheelhouse must hold 1 to {MAX_WHEELHOUSE_WHEELS} numpy wheels",
    )
    return [file_facts(item) for item in wheels]


def _tool_versions() -> dict[str, str]:
    versions = {}
    for name in ("build", "setuptools"):
        try:
            versions[f"{name}_version"] = metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise PlatformReleaseUnavailableError(
                f"the {name} package is not installed for this Python"
            ) from error
    if importlib.util.find_spec("ensurepip") is None:
        raise PlatformReleaseUnavailableError(
            "this Python has no ensurepip, so python -m venv cannot install pip"
        )
    if not hasattr(tarfile, "data_filter"):
        raise PlatformReleaseUnavailableError(
            "this Python has no tarfile data filter: use Python 3.11.4 or later"
        )
    return versions


@dataclass(frozen=True)
class Layout:
    """The directories of one audit output."""

    output: Path

    @property
    def source(self) -> Path:
        return self.output / "source"

    @property
    def dist(self) -> Path:
        return self.output / "dist"

    @property
    def venv(self) -> Path:
        return self.output / "venv"

    @property
    def work(self) -> Path:
        return self.output / "work"

    @property
    def logs(self) -> Path:
        return self.output / "logs"

    @property
    def home(self) -> Path:
        return self.output / "home"

    @property
    def tmp(self) -> Path:
        return self.output / "tmp"

    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    @property
    def archive(self) -> Path:
        return self.output / "source.tar"

    @property
    def probe(self) -> Path:
        return self.output / PROBE_NAME


def step_environment(layout: Layout) -> dict[str, str]:
    """The whole environment of each step that runs in the new venv."""

    return {
        "PATH": str(layout.venv / "bin"),
        "HOME": str(layout.home),
        "TMPDIR": str(layout.tmp),
        "PIP_CONFIG_FILE": os.devnull,
        "PYTHONUTF8": "1",
    }


def host_environment(layout: Layout, python: str) -> dict[str, str]:
    """The whole environment of the build and venv steps of this Python."""

    return {
        "PATH": os.pathsep.join((str(Path(python).parent), os.defpath)),
        "HOME": str(layout.home),
        "TMPDIR": str(layout.tmp),
        "PIP_CONFIG_FILE": os.devnull,
        "PYTHONUTF8": "1",
    }


def _git_environment() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


class _Audit:
    def __init__(
        self,
        config: AuditConfig,
        layout: Layout,
        *,
        runner: ProcessRunner,
        monotonic: Callable[[], float],
        redact: Redactor,
        on_step: Callable[[Mapping], None] | None,
    ) -> None:
        self.config = config
        self.layout = layout
        self.runner = runner
        self.monotonic = monotonic
        self.redact = redact
        self.on_step = on_step
        self.steps: list[dict] = []
        self.statuses: dict[str, str] = {}
        self.wheel: dict | None = None
        self.freeze: list[str] = []

    def _record(self, facts: dict) -> None:
        self.steps.append(facts)
        records, _ = derive_steps(
            self.config, self.steps, wheel=self.wheel, pip_freeze=self.freeze
        )
        self.statuses = {item["id"]: item["status"] for item in records}
        if self.on_step is not None:
            self.on_step(records[-1])

    def _facts(self, identifier: str, step: Step | None, argv: Sequence[str]) -> dict:
        return {
            "id": identifier,
            "kind": "setup" if step is None else "component",
            "component": None if step is None else step.component,
            "argv": [self.redact(str(item)) for item in argv],
            "ran": False,
            "exit_code": None,
            "error": None,
            "elapsed_seconds": None,
            "last_stdout_line": None,
            "last_stderr_line": None,
        }

    def run(
        self,
        identifier: str,
        argv: Sequence[str],
        environment: Mapping[str, str],
        timeout: float,
        *,
        step: Step | None = None,
        before: Callable[[], str | None] | None = None,
        after: Callable[[Completed], str | None] | None = None,
    ) -> Completed | None:
        facts = self._facts(identifier, step, argv)
        if blocking_step(identifier, self.config, self.statuses) is not None:
            self._record(facts)
            return None
        start = self.monotonic()
        error = before() if before is not None else None
        if error is None:
            result = self.runner(argv, self.layout.work, environment, timeout)
        else:
            result = Completed(None, b"", b"", error)
        if result.error is None and result.exit_code == 0 and after is not None:
            error = after(result)
            if error is not None:
                result = Completed(
                    result.exit_code, result.stdout, result.stderr, error
                )
        elapsed = round(max(self.monotonic() - start, 0.0), 2)
        name = f"{len(self.steps):02d}-{identifier}"
        (self.layout.logs / f"{name}.stdout").write_bytes(result.stdout)
        (self.layout.logs / f"{name}.stderr").write_bytes(result.stderr)
        facts.update(
            ran=True,
            exit_code=result.exit_code,
            error=result.error,
            elapsed_seconds=elapsed,
            last_stdout_line=last_line(result.stdout, self.redact),
            last_stderr_line=last_line(result.stderr, self.redact),
        )
        self._record(facts)
        return result


def run_audit(
    config: AuditConfig,
    output: Path,
    *,
    root: Path,
    find_links: Path | None = None,
    runner: ProcessRunner = run_process,
    git_runner: GitRunner = run_git,
    clock: Callable[[], float] = time.time,
    monotonic: Callable[[], float] = time.monotonic,
    load_reader: Callable[[], Sequence[float]] | None = None,
    on_step: Callable[[Mapping], None] | None = None,
) -> dict:
    """Run the whole audit once and return its sealed report."""

    require(isinstance(output, Path) and isinstance(root, Path), "paths must be Paths")
    # Each step runs in {output}/work, so a relative path would point elsewhere.
    output, root = Path(os.path.abspath(output)), Path(os.path.abspath(root))
    if find_links is not None:
        find_links = Path(os.path.abspath(find_links))
    python = sys.executable
    _ascii_path(root, "the repository")
    _ascii_path(Path(python), "the Python executable")
    commit = git_facts(root, runner=git_runner)
    tools = _tool_versions()
    check_output_directory(output, root)
    wheels = [] if find_links is None else _wheelhouse(find_links)
    git = git_command(root, "archive", "--format=tar")

    layout = Layout(output)
    for directory in (layout.output, layout.work, layout.logs, layout.home, layout.tmp):
        directory.mkdir(parents=True, exist_ok=True)
    roots = {
        "source": layout.source,
        "work": layout.work,
        "venv": layout.venv,
        "output": layout.output,
        "repository": root,
        "home": Path.home(),
    }
    if find_links is not None:
        roots["wheelhouse"] = find_links
    redact = Redactor(roots)
    audit = _Audit(
        config,
        layout,
        runner=runner,
        monotonic=monotonic,
        redact=redact,
        on_step=on_step,
    )
    host = host_environment(layout, python)
    venv = step_environment(layout)
    started = utc_now(clock)
    load_before = load_averages(load_reader)

    def unpack(result: Completed) -> str | None:
        try:
            with tarfile.open(layout.archive) as archive:
                archive.extractall(layout.source, filter="data")
        except (OSError, tarfile.TarError):
            return "the source archive did not unpack"
        return None

    audit.run(
        "source-archive",
        [*git, f"--output={layout.archive}", "HEAD"],
        _git_environment(),
        SETUP_TIMEOUT_SECONDS,
        after=unpack,
    )

    def found_wheel(result: Completed) -> str | None:
        built = sorted(layout.dist.glob("*.whl"))
        if len(built) == 1:
            audit.wheel = {
                **file_facts(built[0]),
                "source_date_epoch": commit["commit_time"],
            }
        return None

    audit.run(
        "build-wheel",
        [python, "-m", "build", "--wheel", "--no-isolation"]
        + ["--outdir", str(layout.dist), str(layout.source)],
        {**host, "SOURCE_DATE_EPOCH": str(commit["commit_time"])},
        SETUP_TIMEOUT_SECONDS,
        after=found_wheel,
    )
    audit.run(
        "create-venv",
        [python, "-m", "venv", str(layout.venv)],
        host,
        SETUP_TIMEOUT_SECONDS,
    )
    wheel_name = audit.wheel["file"] if audit.wheel else "no-wheel.whl"
    audit.run(
        "install-wheel",
        [str(layout.python), *PIP, "install", "--no-deps", "--no-index", *PIP_QUIET]
        + [str(layout.dist / wheel_name)],
        venv,
        SETUP_TIMEOUT_SECONDS,
    )
    if find_links is None:
        source = ["--index-url", config.numpy.index_url]
    else:
        source = ["--no-index", "--find-links", str(find_links)]
    audit.run(
        "install-numpy",
        [str(layout.python), *PIP, "install", *PIP_QUIET, "--only-binary=:all:"]
        + [*source, config.numpy.requirement],
        venv,
        SETUP_TIMEOUT_SECONDS,
    )

    def write_probe() -> str | None:
        layout.probe.write_text(ISOLATION_PROBE, encoding="utf-8")
        return None

    audit.run(
        "probe-isolation",
        [str(layout.python), str(layout.probe), str(root), *other_site_directories()],
        venv,
        SETUP_TIMEOUT_SECONDS,
        before=write_probe,
    )

    def read_freeze(result: Completed) -> str | None:
        lines = result.stdout.decode("utf-8", "replace").splitlines()
        audit.freeze = [redact(item.strip()) for item in lines if item.strip()]
        return None

    audit.run(
        "pip-freeze",
        [str(layout.python), *PIP, "freeze", "--all", "--disable-pip-version-check"],
        venv,
        SETUP_TIMEOUT_SECONDS,
        after=read_freeze,
    )
    for step in config.steps:
        command = layout.venv / "bin" / step.command

        def installed(command: Path = command) -> str | None:
            if command.is_file() and os.access(command, os.X_OK):
                return None
            return f"{command.name} is not an installed console script"

        audit.run(
            step.id,
            [str(command), *step.argv({"source": layout.source, "work": layout.work})],
            venv,
            STEP_TIMEOUT_SECONDS,
            step=step,
            before=installed,
        )
    facts = {
        "commit": commit,
        "host": host_facts(),
        "audit_python": {**python_facts(), **tools},
        "wheel": audit.wheel,
        "numpy_source": {
            "kind": "index" if find_links is None else "find-links",
            "requirement": config.numpy.requirement,
            "index_url": config.numpy.index_url if find_links is None else None,
            "wheels": wheels,
        },
        "pip_freeze": audit.freeze,
        "step_environment": {
            "cwd": redact(str(layout.work)),
            **{key: redact(venv[key]) for key in ("PATH", "HOME", "TMPDIR")},
            "variables": sorted(venv),
        },
        "started_utc": started,
        "finished_utc": utc_now(clock),
        "load_average_before": load_before,
        "load_average_after": load_averages(load_reader),
        "steps": audit.steps,
    }
    return build_report(config, facts)
