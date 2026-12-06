"""Sealed report of the Day 88 model half: formulas, proofs, draws and costs.

``build_report`` computes every table that one config fixes:

- the acceptance tables: E(k, alpha), the best k and its gain for each alpha
  and c, the break-even alpha, and every acceptance pattern;
- the checks of Tables 1 and 4 of the paper at their printed rounding;
- the seeded draws of Algorithm 1 for each alpha and draft length;
- the exact proof of speculative sampling for each declared case;
- the cost model on the Day 61 plan and the declared Day 82 GPUs.

A build stops with ``SpecTheoryCheckError`` when a pattern, a paper row, a
draw or a proof fails its check, so no sealed report holds a failed check.
The report embeds the two referenced configs, so a verifier can rebuild it
from the report alone.

Everything follows from the config and its references, so two builds give
the same bytes. The report holds no host name, clock or time: nothing here
was timed. ``seal_report`` adds a SHA-256 over the canonical JSON of the
other fields. The seal detects drift. It is not a signature, and it proves
nothing about vLLM, a GPU or a real draft model.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_io import canonical_sha256
from .spec_theory_acceptance import (
    SpecTheoryCheckError,
    paper_mapping,
    tables_mapping,
)
from .spec_theory_config import SpecTheoryConfig, SpecTheoryError, load_config, require
from .spec_theory_cost import RULE as COST_RULE
from .spec_theory_cost import VERDICTS, cost_mapping, read_references
from .spec_theory_sampling import PROOF_CHECKS, proofs_mapping
from .spec_theory_simulation import STREAM_LABEL, simulation_mapping

SCHEMA_VERSION = 1
REPORT_KIND = "speculative_decoding_theory_model"
DIGEST_FIELD = "report_sha256"
ACCEPTANCE_RULE = (
    "E(k, alpha) = (1 - alpha**(k + 1)) / (1 - alpha) (Equation (1)) and "
    "S(k, alpha, c) = E(k, alpha) / (k c + 1) (Theorem 3.8); each value comes "
    "from inference_speculative.SpeculativePlan and must equal the closed form; "
    "k = 0 is plain decoding with E = S = 1"
)
BEST_K_RULE = (
    "the best k is the smallest k with the largest S; the search stops at the "
    "first k where 1 / ((1 - alpha) ((k + 1) c + 1)) <= the best S, since "
    "E(k, alpha) < 1 / (1 - alpha) for every k"
)
PATTERN_RULE = (
    "all 2**k accept or reject outcomes of k i.i.d. checks, each with "
    "probability alpha**accepts (1 - alpha)**rejects; a step gives the leading "
    "accepts + 1 tokens; the sum must equal Equation (1) and the capped "
    "geometric law"
)
BREAK_EVEN_RULE = (
    "the smallest alpha = i / denominator with S(k, alpha, c) >= 1, from "
    "SpeculativePlan.minimum_acceptance_for_break_even"
)
ROUNDING_RULE = (
    "a printed value with n decimals matches when |model - printed| <= "
    "5 / 10**(n + 1); the Table 4 range takes alpha and c at the ends of their "
    "printed rounding, and it must reach the printed EXP within its rounding"
)
STREAM_RULE = (
    f"uniform integers from 32-bit big-endian words of SHA-256('{STREAM_LABEL}:"
    "cell:<alpha>:<k>:<seed>:<counter>'), with rejection of the top partial "
    "range of 2**32"
)
DRAW_RULE = (
    "a step draws a draft x from Q, keeps it when a uniform integer in [0, Q(x)) "
    "is below min(P(x), Q(x)), stops at the first rejection with one draw from "
    "max(0, P - Q), and draws one more token from P after k kept drafts; P and Q "
    "are integer weights over one denominator"
)
SIMULATION_RULE = (
    "(mean - E)**2 N / var, (share - alpha)**2 n / (alpha (1 - alpha)) and, for "
    "each token, (count / N - p)**2 N / (p (1 - p)) over the first N output "
    "tokens must each be at most z**2"
)
SAMPLING_RULE = (
    "every draft outcome x with q(x) > 0, kept with min(1, p(x) / q(x)), and "
    "after a rejection every outcome of norm(max(0, p - q)); the output law is "
    "the sum of the paths and must equal p; the kept mass must equal "
    "sum(min(p, q)) and 1 - D_LK(p, q)"
)
_STATEMENT = (
    "Every number in this report comes from exact arithmetic on declared "
    "inputs: the formulas and tables of Leviathan et al. 2023, the Day 61 model "
    "plan, the declared Day 82 A100 and H100 inputs, a lab draft shape and "
    "seeded draws on the CPU. No vLLM server, target model, draft model, "
    "tokenizer, CUDA or GPU ran, and nothing was timed. The cost rows are a "
    "model, not a measurement."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "model_only": True,
    "declared_inputs": True,
    "simulated_on_cpu": True,
    "vllm_used": False,
    "target_model_run": False,
    "draft_model_run": False,
    "tokenizer_used": False,
    "cuda_used": False,
    "gpu_used": False,
    "timed": False,
    "production_claim": False,
    "statement": _STATEMENT,
}


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every section of a report follows."""

    return {
        "acceptance": ACCEPTANCE_RULE,
        "best_k": BEST_K_RULE,
        "patterns": PATTERN_RULE,
        "break_even": BREAK_EVEN_RULE,
        "rounding": ROUNDING_RULE,
        "stream": STREAM_RULE,
        "draws": DRAW_RULE,
        "simulation": SIMULATION_RULE,
        "sampling": SAMPLING_RULE,
        "cost": COST_RULE,
    }


def check_sections(
    acceptance: Mapping, paper: Mapping, simulation: Mapping, sampling: list
) -> None:
    """Stop the build at the first pattern, paper row, draw or proof that fails."""

    for item in acceptance["patterns"]:
        if not (item["matches_capped_geometric"] and item["matches_equation_1"]):
            raise SpecTheoryCheckError(
                f"the patterns of k={item['draft_tokens']} at alpha "
                f"{item['alpha']['decimal']} do not sum to Equation (1)"
            )
    for row in paper["table_1"]["rows"]:
        if not (row["operations_within_rounding"] and row["speed_within_rounding"]):
            raise SpecTheoryCheckError(
                f"Table 1 alpha {row['alpha']} gamma {row['gamma']} does not "
                "reproduce at its rounding"
            )
    for row in paper["table_4"]["rows"]:
        if not row["range_within_rounding"]:
            raise SpecTheoryCheckError(
                f"Table 4 {row['task']} {row['draft']} temperature "
                f"{row['temperature']} is outside the range of its rounding"
            )
    for cell in simulation["cells"]:
        for check in (
            "mean_within_bound",
            "acceptance_within_bound",
            "tokens_within_bound",
        ):
            if not cell[check]:
                raise SpecTheoryCheckError(
                    f"the draws at alpha {cell['alpha']['decimal']} and "
                    f"k={cell['draft_tokens']} fail {check}"
                )
    for proof in sampling:
        for check in PROOF_CHECKS:
            if not proof[check]:
                raise SpecTheoryCheckError(f"case {proof['name']} fails {check}")


def summarize(
    acceptance: Mapping,
    paper: Mapping,
    simulation: Mapping,
    sampling: list,
    cost: Mapping,
) -> dict[str, object]:
    """Count the checks and the cells that a reader looks at first."""

    cells = [cell for row in acceptance["gains"] for cell in row["cells"]]
    table_4 = paper["table_4"]["rows"]
    verdicts: dict[str, dict[str, int]] = {}
    for row in cost["rows"]:
        for choice in row["choices"]:
            key = choice["alpha"]["decimal"]
            verdicts.setdefault(key, dict.fromkeys(VERDICTS, 0))
            verdicts[key][choice["verdict"]] += 1
    return {
        "gain_cells": len(cells),
        "gain_cells_where_speculation_pays": sum(
            1 for cell in cells if cell["speculation_pays"]
        ),
        "largest_best_draft_tokens": max(cell["best_draft_tokens"] for cell in cells),
        "pattern_tables": len(acceptance["patterns"]),
        "patterns_enumerated": sum(item["patterns"] for item in acceptance["patterns"]),
        "table_1_rows": len(paper["table_1"]["rows"]),
        "table_4_rows": len(table_4),
        "table_4_rows_within_rounding_at_printed_inputs": sum(
            1 for row in table_4 if row["expected_within_rounding"]
        ),
        "table_4_rows_within_rounding_range": sum(
            1 for row in table_4 if row["range_within_rounding"]
        ),
        "simulation_cells": len(simulation["cells"]),
        "simulated_steps": sum(cell["steps"] for cell in simulation["cells"]),
        "sampling_cases": len(sampling),
        "sampling_paths": sum(proof["paths"] for proof in sampling),
        "cost_rows": len(cost["rows"]),
        "cost_verdicts": verdicts,
    }


def build_report(config: SpecTheoryConfig, references: Mapping) -> dict[str, object]:
    """Compute, check and tabulate everything that one config and its references fix."""

    if type(config) is not SpecTheoryConfig:
        raise TypeError("config must be SpecTheoryConfig")
    require(isinstance(references, Mapping), "references must be a mapping")
    cost = cost_mapping(config.cost, references)
    acceptance = tables_mapping(config.acceptance)
    paper = paper_mapping({table.key: table for table in config.tables})
    simulation = simulation_mapping(config.simulation, config.acceptance)
    sampling = proofs_mapping(config.cases)
    check_sections(acceptance, paper, simulation, sampling)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": config.fingerprint(),
        "references": {role: dict(item) for role, item in references.items()},
        "rules": rule_mapping(),
        "acceptance": acceptance,
        "paper": paper,
        "simulation": simulation,
        "sampling": {"cases": sampling},
        "cost": cost,
        "summary": summarize(acceptance, paper, simulation, sampling, cost),
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }


def build_from_file(path: Path) -> tuple[SpecTheoryConfig, dict, dict[str, object]]:
    """Load a config file and its references beside it; return the unsealed report."""

    config = load_config(path)
    references = read_references(config.cost, path.parent)
    return config, references, build_report(config, references)


def report_digest(report: Mapping[str, object]) -> str:
    """Return the SHA-256 of the canonical report without its digest field."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    return canonical_sha256(
        {key: value for key, value in report.items() if key != DIGEST_FIELD}
    )


def seal_report(report: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of an unsealed report with its SHA-256 digest added."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    if DIGEST_FIELD in report:
        raise SpecTheoryError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
