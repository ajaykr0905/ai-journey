"""The facts of the host, the commit and the new environment of one audit.

The audit records where it ran, so a reader can judge each number:

* the host: the operating system and its release, the platform string,
  the machine, the CPU count, the CPU model and the total memory. On macOS
  the CPU model and the memory come from ``sysctl``, and on Linux from
  ``/proc/cpuinfo`` and ``/proc/meminfo``. Elsewhere both are null, and the
  report says so;
* the commit: its id, its tree, its time and a dirty flag. The flag counts
  the entries of ``git status --porcelain`` of the checkout. The audit
  builds the commit, not the working tree, so a dirty checkout changes no
  step. The flag tells the reader that the checkout held other changes;
* the clock: UTC times to the second and the 1, 5 and 15 minute load
  averages before and after the steps;
* the new environment: ``ISOLATION_PROBE`` runs inside it and prints one
  JSON line. It names the Python of the environment, whether ``sys.prefix``
  differs from ``sys.base_prefix`` and where ``ai_journey`` and numpy load
  from. It also counts the import path entries in the repository and in the
  site-packages directories of the Python that runs the audit.

The absolute path of a root of the audit goes into no report. The roots are
the home directory, the repository, the output directory with its parts and
the wheelhouse. ``Redactor`` replaces each root with its name in braces, in
any text that the audit keeps. A path outside the roots stays as it is, such
as the path of git (``/usr/bin/git``) or of a Python outside the home
directory.
"""

from __future__ import annotations

import json
import os
import platform
import re
import site
import subprocess
import sys
import sysconfig
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .platform_release_gates import GitRunner, git_command, require_work_tree, run_git
from .platform_release_io import PlatformReleaseError, require

PROBE_FIELDS = (
    "python_version",
    "python_implementation",
    "prefix_differs_from_base_prefix",
    "executable_in_prefix",
    "ai_journey_in_prefix",
    "ai_journey_file",
    "numpy_in_prefix",
    "numpy_version",
    "torch_found",
    "user_site_enabled",
    "path_entries_in_repository",
    "path_entries_in_other_site_packages",
)
PROBE_FLAGS = (
    "prefix_differs_from_base_prefix",
    "executable_in_prefix",
    "ai_journey_in_prefix",
    "numpy_in_prefix",
    "torch_found",
    "user_site_enabled",
)
PROBE_COUNTS = ("path_entries_in_repository", "path_entries_in_other_site_packages")
# Runs inside the new environment as ``python -c``. Its first argument is the
# repository. The other arguments are the site-packages directories of the
# Python that runs the audit, which the new environment must not import from.
#
# The python of a virtual environment is often a symbolic link to its base
# Python. So the probe resolves the directory of the executable, not the
# executable itself.
ISOLATION_PROBE = """
import importlib.util, json, os, platform, site, sys
real = os.path.realpath
repository = real(sys.argv[1])
others = [real(item) for item in sys.argv[2:]]
prefix = real(sys.prefix)
def inside(path, root):
    return os.path.commonpath([path, root]) == root
executable = os.path.join(
    real(os.path.dirname(sys.executable)), os.path.basename(sys.executable)
)
import ai_journey
import numpy
package = real(ai_journey.__file__)
entries = [real(item or os.getcwd()) for item in sys.path]
print(json.dumps({
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "prefix_differs_from_base_prefix": prefix != real(sys.base_prefix),
    "executable_in_prefix": inside(executable, prefix),
    "ai_journey_in_prefix": inside(package, prefix),
    "ai_journey_file": os.path.relpath(package, prefix),
    "numpy_in_prefix": inside(real(numpy.__file__), prefix),
    "numpy_version": numpy.__version__,
    "torch_found": importlib.util.find_spec("torch") is not None,
    "user_site_enabled": bool(site.ENABLE_USER_SITE),
    "path_entries_in_repository": sum(inside(item, repository) for item in entries),
    "path_entries_in_other_site_packages": sum(
        any(inside(item, other) for other in others) for item in entries
    ),
}, sort_keys=True))
"""
PROBE_FILE = re.compile(r"lib/python3\.[0-9]+/site-packages/ai_journey/__init__\.py")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9.+]*")
_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_ROOT_NAME = re.compile(r"[a-z]+")

Runner = Callable[[Sequence[str]], tuple[int, str]]


def utc_now(clock: Callable[[], float] = time.time) -> str:
    """Return the UTC time to the second, as 2026-12-07T05:10:03Z."""

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))


def load_averages(
    reader: Callable[[], Sequence[float]] | None = None,
) -> list[float] | None:
    """Return the 1, 5 and 15 minute load averages to 2 places, or None."""

    read = reader or getattr(os, "getloadavg", None)
    if read is None:
        return None
    try:
        values = [round(float(value), 2) for value in read()]
    except OSError:
        return None
    return values if len(values) == 3 else None


def _command(argv: Sequence[str]) -> tuple[int, str]:
    try:
        result = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return result.returncode, result.stdout


def _proc_value(path: Path, key: str) -> str | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        name, _, value = line.partition(":")
        if name.strip() == key:
            return value.strip()
    return None


def host_facts(
    *,
    runner: Runner = _command,
    system: str | None = None,
    proc: Path = Path("/proc"),
) -> dict[str, object]:
    """Describe the host: system, platform, machine, CPUs and memory."""

    name = system or platform.system()
    cpu_model = memory = cpu_source = memory_source = None
    if name == "Darwin":
        code, out = runner(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
        if code == 0 and out.strip():
            cpu_model, cpu_source = out.strip(), "sysctl machdep.cpu.brand_string"
        code, out = runner(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        if code == 0 and out.strip().isdigit():
            memory, memory_source = int(out.strip()), "sysctl hw.memsize"
    elif name == "Linux":
        model = _proc_value(proc / "cpuinfo", "model name")
        if model:
            cpu_model, cpu_source = model, "/proc/cpuinfo model name"
        total = _proc_value(proc / "meminfo", "MemTotal")
        if total and total.endswith(" kB") and total[:-3].strip().isdigit():
            memory = int(total[:-3].strip()) * 1024
            memory_source = "/proc/meminfo MemTotal"
    return {
        "system": name,
        "release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model,
        "cpu_model_source": cpu_source,
        "memory_bytes": memory,
        "memory_source": memory_source,
    }


def python_facts() -> dict[str, object]:
    """Describe the Python that runs the audit and builds the wheel."""

    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "in_virtual_environment": sys.prefix != sys.base_prefix,
    }


def other_site_directories() -> list[str]:
    """The site-packages directories of this Python, its base and its user."""

    base = {"base": sys.base_prefix, "platbase": sys.base_exec_prefix}
    paths = sysconfig.get_paths(vars=base)
    found = [*site.getsitepackages(), site.getusersitepackages()]
    found += [paths["purelib"], paths["platlib"]]
    return list(dict.fromkeys(found))


def _git_text(runner: GitRunner, root: Path, *argv: str) -> str:
    result = runner(git_command(root, *argv))
    if result.returncode != 0:
        raise PlatformReleaseError(f"git {' '.join(argv)} failed in {root}")
    return result.stdout.decode("utf-8", "surrogateescape")


def git_facts(root: Path, *, runner: GitRunner = run_git) -> dict[str, object]:
    """Return the commit, its tree and time, and the dirty flag of the checkout."""

    require_work_tree(root, runner=runner)
    commit = _git_text(runner, root, "rev-parse", "HEAD").strip()
    tree = _git_text(runner, root, "rev-parse", "HEAD^{tree}").strip()
    seconds = _git_text(runner, root, "log", "-1", "--format=%ct", "HEAD").strip()
    status = _git_text(runner, root, "status", "--porcelain=v1", "-z")
    entries = [item for item in status.split("\0") if item]
    require(
        _OBJECT_ID.fullmatch(commit) is not None
        and _OBJECT_ID.fullmatch(tree) is not None
        and seconds.isdigit(),
        "git returned an unexpected commit, tree or time",
    )
    return {
        "commit": commit,
        "tree": tree,
        "commit_time": int(seconds),
        "dirty": bool(entries),
        "dirty_entries": len(entries),
    }


def parse_probe(line: str | None) -> dict[str, object]:
    """Refuse a probe line that is not the exact JSON of ``ISOLATION_PROBE``."""

    try:
        value = json.loads(line or "")
    except (ValueError, RecursionError) as error:
        raise PlatformReleaseError("the isolation probe printed no JSON") from error
    require(
        isinstance(value, dict) and set(value) == set(PROBE_FIELDS),
        "the isolation probe printed other fields",
    )
    for key in PROBE_FLAGS:
        require(type(value[key]) is bool, f"probe {key} must be a boolean")
    for key in PROBE_COUNTS:
        require(
            type(value[key]) is int and value[key] >= 0, f"probe {key} must be a count"
        )
    for key in ("python_version", "numpy_version"):
        require(
            type(value[key]) is str and _VERSION.fullmatch(value[key]) is not None,
            f"probe {key} must be a version",
        )
    require(
        type(value["python_implementation"]) is str
        and value["python_implementation"].isalnum(),
        "probe python_implementation must be a name",
    )
    require(
        type(value["ai_journey_file"]) is str and len(value["ai_journey_file"]) <= 200,
        "probe ai_journey_file must be a path of at most 200 characters",
    )
    return value


def isolated(probe: Mapping[str, object]) -> bool:
    """Whether a probe shows a separate environment that loads its own copies."""

    return (
        probe["prefix_differs_from_base_prefix"] is True
        and probe["executable_in_prefix"] is True
        and probe["ai_journey_in_prefix"] is True
        and PROBE_FILE.fullmatch(str(probe["ai_journey_file"])) is not None
        and probe["numpy_in_prefix"] is True
        and probe["user_site_enabled"] is False
        and probe["path_entries_in_repository"] == 0
        and probe["path_entries_in_other_site_packages"] == 0
    )


class Redactor:
    """Replace each root directory of an audit with its name in braces.

    The longest path goes first, so a root inside another root keeps its own
    name. A path matches only as a whole: ``/tmp/a`` does not change
    ``/tmp/ab`` or ``/x/tmp/a``.
    """

    def __init__(self, roots: Mapping[str, Path]) -> None:
        forms: dict[str, str] = {}
        for name, path in roots.items():
            require(_ROOT_NAME.fullmatch(name) is not None, f"bad root name {name!r}")
            require(isinstance(path, Path), f"root {name} must be a Path")
            for form in (str(path), os.path.realpath(path)):
                if len(form) > 1:
                    forms.setdefault(form, "{" + name + "}")
        ordered = sorted(forms, key=len, reverse=True)
        alternatives = "|".join(re.escape(form) for form in ordered)
        self._names = forms
        self._pattern = (
            re.compile(rf"(?<![A-Za-z0-9._-])(?:{alternatives})(?![A-Za-z0-9._-])")
            if ordered
            else None
        )

    def __call__(self, value: str | None) -> str | None:
        if value is None or self._pattern is None:
            return value
        return self._pattern.sub(lambda match: self._names[match.group(0)], value)
