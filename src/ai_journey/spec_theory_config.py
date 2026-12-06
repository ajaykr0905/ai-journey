"""Strict loader of the Day 88 speculative decoding theory config.

``config/day-88-spec-theory.json`` declares every input of the lab, so that
no number in a report comes from a place that a reader cannot check:

- ``formulas``: the rules and formulas of Leviathan, Kalman and Matias 2023
  (arXiv:2211.17192v2). Each one names the section of the paper that states
  it, the words of the paper, and the status ``declared``. The lab computes
  each formula and checks it; the paper stays the source;
- ``paper_tables``: Table 1 (Section 3.5) and Table 4 (Appendix A.3) as the
  paper prints them, so the lab can check its formulas against the printed
  numbers at their rounding;
- ``acceptance``: the acceptance rates, draft cost ratios and draft lengths
  of the tables. They are lab choices;
- ``simulation``: the seed, the step count, the draft lengths and the bound
  of the seeded draws, fixed before any draw;
- ``sampling``: small target and draft distributions for the exact proof,
  in exact fractions;
- ``cost``: a draft model shape that is a lab choice, the contexts and batch
  sizes of the cost model, and two earlier configs by file and digest: the
  Day 61 model plan and the Day 82 declared A100 and H100 inputs. This config
  copies no number from them.

``load_config`` refuses a missing or unknown field at every level, a bool as
an integer, a fraction that is not in lowest terms, a probability vector that
does not sum to one, a source that the table lacks, a source that nothing
cites and a read_on date that is not a real calendar day.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .matmul_model_reference import MatmulModelError
from .matmul_model_roofline import parse_decimal
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_config import Reference

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
FORMULA_KEYS = (
    "sampling_rule",
    "algorithm_1",
    "tokens_per_step",
    "acceptance_rate",
    "walltime",
    "parallel_verify",
    "improvement_exists",
    "operations",
    "verify_reads",
    "best_k",
    "correctness",
)
REFERENCE_ROLES = ("model_plan", "devices")
MATH_PATHS = ("bf16", "fp16")
MAX_DRAFT_TOKENS = 12
MAX_VOCABULARY = 8
MAX_STEPS = 20_000
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SECTION = re.compile(r"[1-9](?:\.[1-9])?|A\.[1-9]")
_RATIONAL = re.compile(r"0|1|[1-9][0-9]{0,5}/[1-9][0-9]{0,5}")
_PRINTED = re.compile(r"(?:0|[1-9][0-9]{0,2})\.[0-9]{1,3}")
_NAME = re.compile(r"[A-Z0-9][A-Z0-9-]{0,31}")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "formulas",
    "paper_tables",
    "acceptance",
    "simulation",
    "sampling",
    "cost",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_FORMULA_FIELDS = {"status", "source", "section", "label", "rule", "states"}
_TABLE_FIELDS = {"source", "section", "label", "states", "rows"}
_TABLE_1_FIELDS = {"alpha", "gamma", "operations", "speed"}
_TABLE_4_FIELDS = {
    "task",
    "draft",
    "temperature",
    "gamma",
    "alpha",
    "c",
    "expected",
    "empirical",
}
_ACCEPTANCE_FIELDS = {
    "alphas",
    "draft_costs",
    "draft_tokens",
    "break_even_draft_tokens",
    "break_even_denominator",
}
_SIMULATION_FIELDS = {
    "seed",
    "steps",
    "draft_tokens",
    "z_bound",
    "target",
    "shift_from",
    "shift_to",
}
_CASE_FIELDS = {"name", "p", "q"}
_COST_FIELDS = {
    "references",
    "math_path",
    "draft",
    "context_tokens",
    "batch_sizes",
    "alphas",
}
_DRAFT_FIELDS = {
    "name",
    "status",
    "parameter_count",
    "layers",
    "query_heads",
    "kv_heads",
    "head_dim",
}


class SpecTheoryError(ValueError):
    """Raised when a Day 88 input, model or report breaks its contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecTheoryError(message)


def require_int(value: object, name: str, low: int, high: int) -> int:
    """Return ``value`` if it is an integer in [low, high]; a bool is refused."""

    require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def _text(value: object, name: str, limit: int) -> str:
    require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _slug(value: object, name: str) -> str:
    require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


def _is_date(value: object) -> bool:
    """Accept only YYYY-MM-DD text that names a real calendar day."""

    if type(value) is not str or _DATE.fullmatch(value) is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise SpecTheoryError(str(error)) from error


def _array(value: object, name: str) -> list:
    require(type(value) is list, f"{name} must be a JSON array")
    return value


def _increasing(value: object, name: str, low: int, high: int) -> tuple[int, ...]:
    require(
        type(value) is tuple
        and 1 <= len(value) <= 16
        and all(type(item) is int and low <= item <= high for item in value)
        and list(value) == sorted(set(value)),
        f"{name} must hold 1 to 16 increasing integers in [{low}, {high}]",
    )
    return value


def decimal(value: object, name: str) -> Fraction:
    """Parse a canonical positive decimal string such as ``0.55``."""

    try:
        return parse_decimal(value, name)
    except MatmulModelError as error:
        raise SpecTheoryError(str(error)) from error


def rational(value: object, name: str) -> Fraction:
    """Parse ``0``, ``1`` or ``n/d`` in lowest terms with 1 < d, as a probability."""

    require(
        type(value) is str and _RATIONAL.fullmatch(value) is not None,
        f"{name} must be 0, 1 or a fraction n/d such as '3/8'",
    )
    result = Fraction(value)
    require(
        rational_text(result) == value and result <= 1,
        f"{name} must be a probability in lowest terms",
    )
    return result


def rational_text(value: Fraction) -> str:
    """Write a fraction as the config does: ``0``, ``1`` or ``n/d``."""

    if type(value) is not Fraction:
        raise TypeError("value must be a Fraction")
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def printed(value: object, name: str) -> tuple[Fraction, int]:
    """Parse a number as a paper prints it; return it and its decimal places.

    A trailing zero counts: ``1.60`` has two places, so its rounding is 0.005.
    """

    require(
        type(value) is str and _PRINTED.fullmatch(value) is not None,
        f"{name} must be a printed decimal such as '1.60'",
    )
    return Fraction(value), len(value.split(".")[1])


def distribution(value: object, name: str) -> tuple[Fraction, ...]:
    """Parse 2 to 8 probabilities that sum to one exactly."""

    require(
        type(value) is tuple and 2 <= len(value) <= MAX_VOCABULARY,
        f"{name} must hold 2 to {MAX_VOCABULARY} probabilities",
    )
    result = tuple(
        rational(item, f"{name}[{index}]") for index, item in enumerate(value)
    )
    require(sum(result) == 1, f"{name} must sum to one exactly")
    return result


@dataclass(frozen=True)
class Source:
    """One public page that the declared inputs cite."""

    key: str
    title: str
    url: str
    read_on: str

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 160)
        _text(self.url, f"{self.key} url", 200)
        require(self.url.startswith("https://"), f"{self.key} url must be https")
        require(
            _is_date(self.read_on),
            f"{self.key} read_on must be a real YYYY-MM-DD date",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "read_on": self.read_on}


@dataclass(frozen=True)
class Formula:
    """One declared rule or formula of the paper and the section that states it."""

    key: str
    source: str
    section: str
    label: str
    rule: str
    states: str

    def __post_init__(self) -> None:
        require(self.key in FORMULA_KEYS, f"formula must be one of {FORMULA_KEYS}")
        _slug(self.source, f"{self.key} source")
        require(
            type(self.section) is str and _SECTION.fullmatch(self.section) is not None,
            f"{self.key} section must look like 3.1 or A.1",
        )
        _text(self.label, f"{self.key} label", 80)
        _text(self.rule, f"{self.key} rule", 300)
        _text(self.states, f"{self.key} states", 400)

    def to_mapping(self) -> dict[str, str]:
        return {
            "status": "declared",
            "source": self.source,
            "section": self.section,
            "label": self.label,
            "rule": self.rule,
            "states": self.states,
        }


@dataclass(frozen=True)
class Table1Row:
    """One row of Table 1: c = c_hat = 0, so the speed is E(gamma, alpha)."""

    alpha: str
    gamma: int
    operations: str
    speed: str

    def __post_init__(self) -> None:
        value, _ = printed(self.alpha, "table_1 alpha")
        require(0 < value < 1, "table_1 alpha must be in (0, 1)")
        require_int(self.gamma, "table_1 gamma", 1, 64)
        printed(self.operations, "table_1 operations")
        printed(self.speed, "table_1 speed")

    def to_mapping(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "operations": self.operations,
            "speed": self.speed,
        }


@dataclass(frozen=True)
class Table4Row:
    """One row of Table 4: the printed alpha, c and expected factor of one run."""

    task: str
    draft: str
    temperature: int
    gamma: int
    alpha: str
    c: str
    expected: str
    empirical: str

    def __post_init__(self) -> None:
        for name in ("task", "draft"):
            value = getattr(self, name)
            require(
                type(value) is str and _NAME.fullmatch(value) is not None,
                f"table_4 {name} must be an upper-case name",
            )
        require_int(self.temperature, "table_4 temperature", 0, 1)
        require_int(self.gamma, "table_4 gamma", 1, 64)
        for name in ("alpha", "c"):
            value, _ = printed(getattr(self, name), f"table_4 {name}")
            require(0 < value < 1, f"table_4 {name} must be in (0, 1)")
        printed(self.expected, "table_4 expected")
        printed(self.empirical, "table_4 empirical")

    def to_mapping(self) -> dict[str, object]:
        return {
            "task": self.task,
            "draft": self.draft,
            "temperature": self.temperature,
            "gamma": self.gamma,
            "alpha": self.alpha,
            "c": self.c,
            "expected": self.expected,
            "empirical": self.empirical,
        }


@dataclass(frozen=True)
class PaperTable:
    """A printed table of the paper, its section and its caption."""

    key: str
    source: str
    section: str
    label: str
    states: str
    rows: tuple

    def __post_init__(self) -> None:
        require(self.key in ("table_1", "table_4"), "paper table must be 1 or 4")
        _slug(self.source, f"{self.key} source")
        require(
            type(self.section) is str and _SECTION.fullmatch(self.section) is not None,
            f"{self.key} section must look like 3.5 or A.3",
        )
        _text(self.label, f"{self.key} label", 40)
        _text(self.states, f"{self.key} states", 300)
        kind = Table1Row if self.key == "table_1" else Table4Row
        require(
            type(self.rows) is tuple
            and 1 <= len(self.rows) <= 32
            and all(type(row) is kind for row in self.rows),
            f"{self.key} rows must hold 1 to 32 rows",
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "source": self.source,
            "section": self.section,
            "label": self.label,
            "states": self.states,
            "rows": [row.to_mapping() for row in self.rows],
        }


def _decimals(value: object, name: str, high: Fraction) -> tuple[Fraction, ...]:
    require(
        type(value) is tuple and 1 <= len(value) <= 16,
        f"{name} must hold 1 to 16 decimal strings",
    )
    result = tuple(decimal(item, name) for item in value)
    require(
        list(result) == sorted(set(result)) and all(0 < item < high for item in result),
        f"{name} must increase strictly inside (0, {high})",
    )
    return result


def decimal_text(value: Fraction) -> str:
    """Write a grid value back as its canonical decimal string."""

    if type(value) is not Fraction:
        raise TypeError("value must be a Fraction")
    for places in range(7):
        scaled = value * 10**places
        if scaled.denominator == 1:
            whole, part = divmod(scaled.numerator, 10**places)
            return f"{whole}.{part:0{places}d}" if places else str(whole)
    raise SpecTheoryError(f"{value} has more than 6 decimals")


@dataclass(frozen=True)
class AcceptanceGrid:
    """The acceptance rates, draft cost ratios and draft lengths of the tables."""

    alphas: tuple[Fraction, ...]
    draft_costs: tuple[Fraction, ...]
    draft_tokens: tuple[int, ...]
    break_even_draft_tokens: tuple[int, ...]
    break_even_denominator: int

    def __post_init__(self) -> None:
        for name, high in (("alphas", Fraction(1)), ("draft_costs", Fraction(1))):
            value = getattr(self, name)
            require(
                type(value) is tuple
                and value
                and all(type(item) is Fraction and 0 < item < high for item in value)
                and list(value) == sorted(set(value)),
                f"{name} must increase strictly inside (0, 1)",
            )
        _increasing(self.draft_tokens, "draft_tokens", 1, MAX_DRAFT_TOKENS)
        _increasing(
            self.break_even_draft_tokens, "break_even_draft_tokens", 1, MAX_DRAFT_TOKENS
        )
        require_int(self.break_even_denominator, "break_even_denominator", 10, 1000)
        for cost in self.draft_costs:
            require(
                (cost * self.break_even_denominator).denominator == 1,
                "each draft cost must lie on the break-even grid",
            )

    def to_mapping(self) -> dict[str, object]:
        return {
            "alphas": [decimal_text(value) for value in self.alphas],
            "draft_costs": [decimal_text(value) for value in self.draft_costs],
            "draft_tokens": list(self.draft_tokens),
            "break_even_draft_tokens": list(self.break_even_draft_tokens),
            "break_even_denominator": self.break_even_denominator,
        }


@dataclass(frozen=True)
class SimulationSpec:
    """The seeded draws of Algorithm 1, fixed before any draw.

    For each acceptance rate alpha of the grid, the draft distribution is the
    target with 1 - alpha of probability moved from token ``shift_from`` to
    token ``shift_to``. Then sum(min(p, q)) = alpha exactly.
    """

    seed: int
    steps: int
    draft_tokens: tuple[int, ...]
    z_bound: int
    target: tuple[Fraction, ...]
    shift_from: int
    shift_to: int

    def __post_init__(self) -> None:
        require_int(self.seed, "simulation seed", 0, 2**31 - 1)
        require_int(self.steps, "simulation steps", 100, MAX_STEPS)
        _increasing(self.draft_tokens, "simulation draft_tokens", 1, MAX_DRAFT_TOKENS)
        require_int(self.z_bound, "z_bound", 3, 8)
        distribution(
            tuple(rational_text(item) for item in self.target), "simulation target"
        )
        size = len(self.target)
        require_int(self.shift_from, "shift_from", 0, size - 1)
        require_int(self.shift_to, "shift_to", 0, size - 1)
        require(self.shift_from != self.shift_to, "the shift must move probability")

    def draft(self, alpha: Fraction) -> tuple[Fraction, ...]:
        """Return the draft distribution whose overlap with the target is ``alpha``."""

        moved = 1 - alpha
        require(
            0 < alpha < 1 and moved <= self.target[self.shift_from],
            f"alpha {alpha} needs more probability than token {self.shift_from} holds",
        )
        result = list(self.target)
        result[self.shift_from] -= moved
        result[self.shift_to] += moved
        return tuple(result)

    def to_mapping(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "steps": self.steps,
            "draft_tokens": list(self.draft_tokens),
            "z_bound": self.z_bound,
            "target": [rational_text(item) for item in self.target],
            "shift_from": self.shift_from,
            "shift_to": self.shift_to,
        }


@dataclass(frozen=True)
class SamplingCase:
    """One target p and draft q over a small vocabulary, in exact fractions."""

    name: str
    p: tuple[Fraction, ...]
    q: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        _slug(self.name, "a sampling case name")
        for label in ("p", "q"):
            value = getattr(self, label)
            require(
                type(value) is tuple and all(type(item) is Fraction for item in value),
                f"{self.name} {label} must be a tuple of Fraction",
            )
            distribution(
                tuple(rational_text(item) for item in value), f"{self.name} {label}"
            )
        require(len(self.p) == len(self.q), f"{self.name}: p and q need one vocabulary")

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "p": [rational_text(item) for item in self.p],
            "q": [rational_text(item) for item in self.q],
        }


@dataclass(frozen=True)
class DraftModel:
    """The draft decoder of the cost model: a lab choice, not a checkpoint."""

    name: str
    parameter_count: int
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        _slug(self.name, "draft name")
        require_int(self.parameter_count, "draft parameter_count", 1, 10**12)
        require_int(self.layers, "draft layers", 1, 256)
        require_int(self.query_heads, "draft query_heads", 1, 256)
        require_int(self.kv_heads, "draft kv_heads", 1, 256)
        require_int(self.head_dim, "draft head_dim", 1, 1024)
        require(
            self.query_heads % self.kv_heads == 0,
            "draft kv_heads must divide query_heads",
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": "lab_choice",
            "parameter_count": self.parameter_count,
            "layers": self.layers,
            "query_heads": self.query_heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
        }


@dataclass(frozen=True)
class CostSpec:
    """The grid of the cost model and the earlier configs that feed it."""

    references: tuple[Reference, ...]
    math_path: str
    draft: DraftModel
    context_tokens: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    alphas: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        require(
            type(self.references) is tuple
            and all(type(item) is Reference for item in self.references)
            and tuple(item.role for item in self.references) == REFERENCE_ROLES,
            f"references must name {REFERENCE_ROLES}, in that order",
        )
        require(
            self.math_path in MATH_PATHS,
            f"math_path must be one of {MATH_PATHS}: the model plan stores 2 bytes",
        )
        require(type(self.draft) is DraftModel, "draft must be DraftModel")
        _increasing(self.context_tokens, "context_tokens", 1, 1 << 17)
        _increasing(self.batch_sizes, "batch_sizes", 1, 1 << 14)
        require(
            type(self.alphas) is tuple
            and 1 <= len(self.alphas) <= 4
            and all(type(item) is Fraction and 0 < item < 1 for item in self.alphas)
            and list(self.alphas) == sorted(set(self.alphas)),
            "cost alphas must hold 1 to 4 increasing rates inside (0, 1)",
        )

    def reference(self, role: str) -> Reference:
        require(role in REFERENCE_ROLES, f"role must be one of {REFERENCE_ROLES}")
        return self.references[REFERENCE_ROLES.index(role)]

    def to_mapping(self) -> dict[str, object]:
        return {
            "references": {item.role: item.to_mapping() for item in self.references},
            "math_path": self.math_path,
            "draft": self.draft.to_mapping(),
            "context_tokens": list(self.context_tokens),
            "batch_sizes": list(self.batch_sizes),
            "alphas": [decimal_text(value) for value in self.alphas],
        }


@dataclass(frozen=True)
class SpecTheoryConfig:
    """Every declared input of the Day 88 model half and the pages they follow."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    formulas: tuple[Formula, ...]
    tables: tuple[PaperTable, ...]
    acceptance: AcceptanceGrid
    simulation: SimulationSpec
    cases: tuple[SamplingCase, ...]
    cost: CostSpec

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement", 600)
        require(
            type(self.sources) is tuple
            and self.sources
            and all(type(item) is Source for item in self.sources),
            "sources must be a nonempty tuple of Source",
        )
        keys = [source.key for source in self.sources]
        require(len(set(keys)) == len(keys), "sources must not repeat")
        require(
            type(self.formulas) is tuple
            and tuple(item.key for item in self.formulas) == FORMULA_KEYS
            and all(type(item) is Formula for item in self.formulas),
            f"formulas must declare {FORMULA_KEYS}, in that order",
        )
        require(
            type(self.tables) is tuple
            and tuple(item.key for item in self.tables) == ("table_1", "table_4")
            and all(type(item) is PaperTable for item in self.tables),
            "paper_tables must declare table_1 and table_4",
        )
        require(type(self.acceptance) is AcceptanceGrid, "acceptance must be a grid")
        require(type(self.simulation) is SimulationSpec, "simulation must be a spec")
        for alpha in self.acceptance.alphas:
            self.simulation.draft(alpha)
        require(
            type(self.cases) is tuple
            and 1 <= len(self.cases) <= 16
            and all(type(item) is SamplingCase for item in self.cases)
            and len({item.name for item in self.cases}) == len(self.cases),
            "sampling cases must hold 1 to 16 cases with distinct names",
        )
        require(type(self.cost) is CostSpec, "cost must be CostSpec")
        cited = {item.source for item in self.formulas} | {
            item.source for item in self.tables
        }
        missing = sorted(cited - set(keys))
        require(not missing, f"the config cites sources it lacks: {missing}")
        unused = sorted(set(keys) - cited)
        require(not unused, f"the config lists sources that nothing cites: {unused}")

    def formula(self, key: str) -> Formula:
        require(key in FORMULA_KEYS, f"formula must be one of {FORMULA_KEYS}")
        return self.formulas[FORMULA_KEYS.index(key)]

    def table(self, key: str) -> PaperTable:
        for table in self.tables:
            if table.key == key:
                return table
        raise SpecTheoryError(f"the config has no paper table {key!r}")

    def source(self, key: str) -> Source:
        for source in self.sources:
            if source.key == key:
                return source
        raise SpecTheoryError(f"the config has no source {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "formulas": {item.key: item.to_mapping() for item in self.formulas},
            "paper_tables": {item.key: item.to_mapping() for item in self.tables},
            "acceptance": self.acceptance.to_mapping(),
            "simulation": self.simulation.to_mapping(),
            "sampling": {"cases": [case.to_mapping() for case in self.cases]},
            "cost": self.cost.to_mapping(),
        }

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of the config, as a report records it."""

        return canonical_sha256(self.to_mapping())


def _formula(key: str, value: object) -> Formula:
    item = _object(value, _FORMULA_FIELDS, f"formula {key}")
    require(item["status"] == "declared", f"formula {key} status must be declared")
    return Formula(
        key,
        item["source"],
        item["section"],
        item["label"],
        item["rule"],
        item["states"],
    )


def _table(key: str, value: object) -> PaperTable:
    item = _object(value, _TABLE_FIELDS, f"paper table {key}")
    fields, kind = (
        (_TABLE_1_FIELDS, Table1Row)
        if key == "table_1"
        else (_TABLE_4_FIELDS, Table4Row)
    )
    rows = tuple(
        kind(**_object(row, fields, f"{key} row"))
        for row in _array(item["rows"], f"{key} rows")
    )
    return PaperTable(
        key, item["source"], item["section"], item["label"], item["states"], rows
    )


def _acceptance(value: object) -> AcceptanceGrid:
    item = _object(value, _ACCEPTANCE_FIELDS, "acceptance")
    return AcceptanceGrid(
        alphas=_decimals(
            tuple(_array(item["alphas"], "alphas")), "alphas", Fraction(1)
        ),
        draft_costs=_decimals(
            tuple(_array(item["draft_costs"], "draft_costs")),
            "draft_costs",
            Fraction(1),
        ),
        draft_tokens=tuple(_array(item["draft_tokens"], "draft_tokens")),
        break_even_draft_tokens=tuple(
            _array(item["break_even_draft_tokens"], "break_even_draft_tokens")
        ),
        break_even_denominator=item["break_even_denominator"],
    )


def _simulation(value: object) -> SimulationSpec:
    item = _object(value, _SIMULATION_FIELDS, "simulation")
    return SimulationSpec(
        seed=item["seed"],
        steps=item["steps"],
        draft_tokens=tuple(_array(item["draft_tokens"], "simulation draft_tokens")),
        z_bound=item["z_bound"],
        target=distribution(
            tuple(_array(item["target"], "simulation target")), "simulation target"
        ),
        shift_from=item["shift_from"],
        shift_to=item["shift_to"],
    )


def _case(value: object) -> SamplingCase:
    item = _object(value, _CASE_FIELDS, "sampling case")
    name = _slug(item["name"], "a sampling case name")
    return SamplingCase(
        name=name,
        p=distribution(tuple(_array(item["p"], f"{name} p")), f"{name} p"),
        q=distribution(tuple(_array(item["q"], f"{name} q")), f"{name} q"),
    )


def _cost(value: object) -> CostSpec:
    item = _object(value, _COST_FIELDS, "cost")
    references = _object(item["references"], set(REFERENCE_ROLES), "references")
    draft = _object(item["draft"], _DRAFT_FIELDS, "draft")
    require(draft["status"] == "lab_choice", "the draft status must be lab_choice")
    try:
        parsed = tuple(
            Reference(
                role,
                **_object(references[role], {"file", "sha256"}, f"reference {role}"),
            )
            for role in REFERENCE_ROLES
        )
    except PrefixCacheError as error:
        raise SpecTheoryError(str(error)) from error
    return CostSpec(
        references=parsed,
        math_path=item["math_path"],
        draft=DraftModel(**{key: draft[key] for key in _DRAFT_FIELDS - {"status"}}),
        context_tokens=tuple(_array(item["context_tokens"], "context_tokens")),
        batch_sizes=tuple(_array(item["batch_sizes"], "batch_sizes")),
        alphas=_decimals(
            tuple(_array(item["alphas"], "cost alphas")), "cost alphas", Fraction(1)
        ),
    )


def parse_config(value: object) -> SpecTheoryConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    require(isinstance(sources, Mapping) and sources, "sources must be an object")
    formulas = _object(config["formulas"], set(FORMULA_KEYS), "formulas")
    tables = _object(config["paper_tables"], {"table_1", "table_4"}, "paper_tables")
    sampling = _object(config["sampling"], {"cases"}, "sampling")
    return SpecTheoryConfig(
        name=config["name"],
        statement=config["statement"],
        # Sorted by key, so a config read back from canonical JSON, which sorts
        # keys, equals the config read from its file.
        sources=tuple(
            Source(key, **_object(item, _SOURCE_FIELDS, f"source {key}"))
            for key, item in sorted(sources.items())
        ),
        formulas=tuple(_formula(key, formulas[key]) for key in FORMULA_KEYS),
        tables=tuple(_table(key, tables[key]) for key in ("table_1", "table_4")),
        acceptance=_acceptance(config["acceptance"]),
        simulation=_simulation(config["simulation"]),
        cases=tuple(_case(item) for item in _array(sampling["cases"], "cases")),
        cost=_cost(config["cost"]),
    )


def read_config(path: Path) -> tuple[bytes, SpecTheoryConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise SpecTheoryError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise SpecTheoryError(f"invalid config: {error}") from error


def load_config(path: Path) -> SpecTheoryConfig:
    return read_config(path)[1]
