# Speculative decoding: exact formulas, an exact proof and a declared cost model

Day 88 of the curriculum follows two talks. The first is GPU MODE Lecture 22,
"Hacker's Guide to Speculative Decoding in vLLM". The second is the vLLM
Office Hours session "Speculative Decoding in vLLM". The tracker notes are
"Draft models, acceptance rate, and why speculative decoding is nearly free
latency." The exercise is "Enable speculative decoding in vLLM. Measure the
actual latency improvement on your workload." This lab is the model half of
Day 88.

The lab does these steps:

1. It computes the acceptance model of Leviathan, Kalman and Matias 2023 in
   exact fractions. The model gives the tokens of one speculative step, the
   walltime gain for a draft cost ratio `c`, and the best draft length `k`.
2. It checks the formulas against Tables 1 and 4 of the paper at their
   printed rounding.
3. It runs seeded draws of the speculative decoding step. Each draw is exact,
   and the draws must agree with the formulas.
4. It proves on small vocabularies that speculative sampling returns the
   target distribution exactly. The proof enumerates every draft outcome in
   exact fractions.
5. It models the gain on the declared A100 and H100 inputs of Day 82 with the
   decode step of Day 87. The model shows where speculation stops paying.
6. It seals one report, and an independent verifier checks the report on any
   CPU.

This host is an Apple M3 Pro with 11 CPU cores. It has no NVIDIA GPU, no CUDA
and no vLLM. Thus no vLLM server, target model or draft model ran for this
lab, and the lab times nothing. Every number comes from exact arithmetic on
declared inputs or from seeded draws on the CPU. The cost tables are a model.
They are not a measurement. The measured half of Day 88 is a separate stream
of work, and this guide does not report it.

Ajay must still watch both talks. Ajay must still enable speculative
decoding in a real vLLM server and measure the latency gain. This lab does not
replace them.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.spec_theory_cli tables \
  --config config/day-88-spec-theory.json
PYTHONPATH=src python -m ai_journey.spec_theory_cli prove \
  --config config/day-88-spec-theory.json
PYTHONPATH=src python -m ai_journey.spec_theory_cli cost \
  --config config/day-88-spec-theory.json \
  --output /tmp/day-88-spec-theory.json
PYTHONPATH=src python -m ai_journey.spec_theory_cli verify \
  --report /tmp/day-88-spec-theory.json \
  --config config/day-88-spec-theory.json
```

The parser uses the program name `ai-journey-spec-theory`. This branch does
not install a console script for it.

- `tables` prints the tables of the acceptance model, the checks of the two
  paper tables and the seeded draws.
- `prove` prints each sampling case and each draft outcome in exact
  fractions.
- `cost` prints the rows of the cost model and the batch sizes where
  speculation stops paying.
- With `--output`, `tables`, `prove` and `cost` write the same sealed report
  of the whole config. The command runs the verifier on the report before it
  writes it. It never writes over the config or a file that the config names.
- `verify` recomputes a report. With `--config`, the report must also come
  from that config and from the files beside it.

Each of `tables`, `prove` and `cost` prints a host line. The host line
gives the load averages and `timed=false`. The exit codes are:

- 0: success.
- 1: a check or a report failed.
- 2: a usage error, an input that is not valid or readable, or a refused
  output.

The Day 73 to 82 labs use exit code 3 for a host without a runtime. No command
here needs vLLM, a GPU or a network, so this lab never returns 3.

## Sources

Every formula comes from one paper: Yaniv Leviathan, Matan Kalman and Yossi
Matias, "Fast Inference from Transformers via Speculative Decoding", ICML
2023, arXiv:2211.17192v2. The paper is at https://arxiv.org/abs/2211.17192,
and the lab read it on 2026-12-05. The config
`config/day-88-spec-theory.json` declares each formula with its section, its
label and the words of the paper.

| Input | Section | Label in the paper |
|---|---|---|
| The sampling rule | 2.3 | Speculative Sampling |
| One speculative step | 2.3 | Algorithm 1 SpeculativeDecodingStep |
| The tokens of one step | 3.1 | Equation (1) |
| The acceptance rate | 3.2 | Theorem 3.5 and Corollary 3.6 |
| The walltime gain | 3.3 | Definition 3.7 and Theorem 3.8 |
| The assumption of one parallel target pass | 3.3 | the walltime assumption |
| A gain exists when alpha > c | 3.3 | Corollary 3.9 |
| The extra arithmetic | 3.4 | Theorem 3.11 |
| One read of weights and KV per step | 3.4 | memory accesses |
| The best draft length | 3.5 | Choosing gamma |
| The output follows p | A.1 | Correctness of Speculative Sampling |
| The printed check of the formulas | 3.5 | Table 1 |
| The printed expected gains | A.3 | Table 4 |

The paper names the draft length gamma. This guide names it `k`. The cost model
reads two earlier configs of this repository. It copies no number from them.

- `config/day-61-inference-plan.json` is the Day 61 plan of a 7B-class
  target decoder.
- `config/day-82-triton-tc.json` holds the declared A100 and H100 inputs of
  Day 82.

The Day 88 config pins the SHA-256 of the canonical JSON of each file. These
are the same digests that the Day 87 config pins. If a value in one of those
files changes, the load stops.

## The math step by step

### One speculative step

A draft model `q` is cheaper than the target model `p`. One step of
Algorithm 1 does these operations:

1. The draft model makes `k` guesses, one after another.
2. The target model runs once on the prefix and the `k` guesses. That run
   gives the target distribution at each of the `k + 1` positions.
3. The step checks the guesses in order with the sampling rule of Section 2.3.
   It keeps each guess until the first rejection.
4. After a rejection, the step draws one token from the residual
   `norm(max(0, p - q))` of that position. After `k` kept guesses, it draws one
   more token from `p`.

Each step gives between 1 and `k + 1` tokens. It runs the target model once
and gives at least one token. Thus the target model never runs more times than
in plain decoding.

### Equation (1): the tokens of one step

Section 3.1 assumes that the acceptances are i.i.d. with mean `alpha`. Then a
step keeps exactly `j` guesses with probability `alpha^j (1 - alpha)` for
`j < k`. It keeps all `k` guesses with probability `alpha^k`. A step that
keeps `j` guesses gives `j + 1` tokens. The expected count is the sum
`1 + alpha + ... + alpha^k`:

`E(k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)`

For `alpha = 4/5` and `k = 4`, the law is 1/5, 4/25, 16/125, 64/625 and
256/625 for 1 to 5 tokens. Thus `E = 2101/625 = 3.3616`.

The Day 61 module `inference_speculative` already sums this series. The lab
calls it for each value and checks the result against the closed form. The lab
also enumerates all `2^k` accept or reject outcomes of `k` checks for each
`alpha` of the grid and each `k` from 1 to 8. All 72 tables, 4590 outcomes in
all, sum exactly to Equation (1).

### Theorem 3.8: the walltime gain

Definition 3.7 calls `c` the time of one draft run over the time of one target
run. A step costs `k c + 1` target runs and gives `E(k, alpha)` tokens.
Plain decoding costs one target run for each token. Thus the gain is:

`S(k, alpha, c) = E(k, alpha) / (k c + 1)`

The proof assumes that one target run on `k + 1` tokens takes the time of one
run on one token. The cost model below tests that assumption. Theorem 3.11
also counts the extra arithmetic: a rejected guess wastes target work.

### Corollary 3.9 and the break-even alpha

At `k = 1`, the gain is `(1 + alpha) / (1 + c)`. Thus any `alpha > c` gives
a gain. The table gives the smallest `alpha` on a grid of 1/100 where the gain
is at least 1. The Day 61 helper `minimum_acceptance_for_break_even` finds it.
At `k = 1`, the break-even alpha equals `c` in each row, as Corollary 3.9
states. A longer draft needs a higher acceptance rate to break even.

| c | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| 0.05 | 0.05 | 0.10 | 0.17 | 0.29 |
| 0.10 | 0.10 | 0.18 | 0.29 | 0.45 |
| 0.20 | 0.20 | 0.31 | 0.46 | 0.63 |
| 0.30 | 0.30 | 0.43 | 0.58 | 0.73 |
| 0.40 | 0.40 | 0.53 | 0.67 | 0.80 |
| 0.50 | 0.50 | 0.62 | 0.75 | 0.85 |

### The best k

Section 3.5 picks the integer `k` with the largest gain. The search needs no
fixed list of `k`. `E(k, alpha)` is always below `1 / (1 - alpha)`, so no `k`
past a point can do better:

`S(k) < 1 / ((1 - alpha) (k c + 1))`

The search stops at the first `k` where this bound is at most the best gain.
It takes the smallest `k` on a tie. `k = 0` is plain decoding with a gain
of 1. For the `alpha` and `c` grid of the tables below, the deepest search
stops at `k = 22`.

As a guard, the code stops with an error when a search passes `k = 4096`. A
grid near `alpha = 1` with a small `c` can reach this guard. For example, at
`alpha = 0.999999` and `c = 0.001`, the best `k` is above 40000.

### The tables

The tokens of one speculative step, `E(k, alpha)`:

| alpha | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 | k = 8 |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 1.500 | 1.750 | 1.875 | 1.938 | 1.969 | 1.984 | 1.992 | 1.996 |
| 0.55 | 1.550 | 1.852 | 2.019 | 2.110 | 2.161 | 2.188 | 2.204 | 2.212 |
| 0.60 | 1.600 | 1.960 | 2.176 | 2.306 | 2.383 | 2.430 | 2.458 | 2.475 |
| 0.65 | 1.650 | 2.072 | 2.347 | 2.526 | 2.642 | 2.717 | 2.766 | 2.798 |
| 0.70 | 1.700 | 2.190 | 2.533 | 2.773 | 2.941 | 3.059 | 3.141 | 3.199 |
| 0.75 | 1.750 | 2.312 | 2.734 | 3.051 | 3.288 | 3.466 | 3.600 | 3.700 |
| 0.80 | 1.800 | 2.440 | 2.952 | 3.362 | 3.689 | 3.951 | 4.161 | 4.329 |
| 0.85 | 1.850 | 2.572 | 3.187 | 3.709 | 4.152 | 4.529 | 4.850 | 5.123 |
| 0.90 | 1.900 | 2.710 | 3.439 | 4.095 | 4.686 | 5.217 | 5.695 | 6.126 |

The best `k` and its gain `S`, written as "k / S", for each `alpha` and
draft cost ratio `c`:

| alpha | c = 0.05 | c = 0.10 | c = 0.20 | c = 0.30 | c = 0.40 | c = 0.50 |
|---|---|---|---|---|---|---|
| 0.50 | 3 / 1.630 | 2 / 1.458 | 1 / 1.250 | 1 / 1.154 | 1 / 1.071 | 0 / 1.000 |
| 0.55 | 4 / 1.759 | 3 / 1.553 | 2 / 1.323 | 1 / 1.192 | 1 / 1.107 | 1 / 1.033 |
| 0.60 | 4 / 1.921 | 3 / 1.674 | 2 / 1.400 | 1 / 1.231 | 1 / 1.143 | 1 / 1.067 |
| 0.65 | 5 / 2.113 | 3 / 1.805 | 2 / 1.480 | 2 / 1.295 | 1 / 1.179 | 1 / 1.100 |
| 0.70 | 6 / 2.353 | 4 / 1.981 | 3 / 1.583 | 2 / 1.369 | 2 / 1.217 | 1 / 1.133 |
| 0.75 | 7 / 2.666 | 5 / 2.192 | 3 / 1.709 | 2 / 1.445 | 2 / 1.285 | 1 / 1.167 |
| 0.80 | 8 / 3.092 | 6 / 2.470 | 4 / 1.868 | 3 / 1.554 | 2 / 1.356 | 2 / 1.220 |
| 0.85 | 10 / 3.701 | 7 / 2.853 | 5 / 2.076 | 4 / 1.686 | 3 / 1.448 | 2 / 1.286 |
| 0.90 | 13 / 4.674 | 10 / 3.431 | 7 / 2.373 | 5 / 1.874 | 4 / 1.575 | 3 / 1.376 |

Read the tables as follows:

- A higher `alpha` gives more tokens for each step, and a longer draft pays.
  At `alpha = 0.9` and `c = 0.05`, the best `k` is 13, and the gain is 4.674.
- A higher `c` makes each guess cost more, so the best `k` falls. At
  `c = 0.5`, the best `k` is 3 or less in every row.
- At `alpha = 0.5` and `c = 0.5`, the gain at `k = 1` is exactly 1. No `k`
  gives a gain, so the best choice is plain decoding.
- Speculation pays in 53 of the 54 cells. The gain falls fast as `c` grows.

### The check against the paper

Table 1 of the paper assumes `c = c_hat = 0`. Its speed column is then
`E(k, alpha)`, and its operations column is Theorem 3.11. All 12 numbers
reproduce at their two printed decimals:

| alpha | gamma | Printed operations | Model operations | Printed speed | Model speed | Within rounding |
|---|---|---|---|---|---|---|
| 0.6 | 2 | 1.53 | 1.5306 | 1.96 | 1.9600 | yes |
| 0.7 | 3 | 1.58 | 1.5792 | 2.53 | 2.5330 | yes |
| 0.8 | 2 | 1.23 | 1.2295 | 2.44 | 2.4400 | yes |
| 0.8 | 5 | 1.63 | 1.6263 | 3.69 | 3.6893 | yes |
| 0.9 | 2 | 1.11 | 1.1070 | 2.71 | 2.7100 | yes |
| 0.9 | 10 | 1.60 | 1.6031 | 6.86 | 6.8619 | yes |

Table 4 of the paper gives the gain that Theorem 3.8 expects (EXP) for 12 T5
runs. The paper prints each `alpha` and `c` rounded, and it estimated `c` from
profiler traces. The range column takes `alpha` and `c` at the ends of their
printed rounding:

| Task | Draft | Temperature | gamma | alpha | c | Printed EXP | Model EXP | Point within rounding | Range of the rounding | Range within rounding | Printed EMP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ENDE | T5-SMALL | 0 | 7 | 0.75 | 0.02 | 3.2 | 3.1575 | yes | 3.0208 to 3.3038 | yes | 3.4 |
| ENDE | T5-BASE | 0 | 7 | 0.8 | 0.04 | 3.3 | 3.2509 | yes | 2.7373 to 3.8956 | yes | 2.8 |
| ENDE | T5-LARGE | 0 | 7 | 0.82 | 0.11 | 2.5 | 2.4971 | yes | 2.4118 to 2.5867 | yes | 1.7 |
| ENDE | T5-SMALL | 1 | 7 | 0.62 | 0.02 | 2.3 | 2.2580 | yes | 2.1653 to 2.3571 | yes | 2.6 |
| ENDE | T5-BASE | 1 | 5 | 0.68 | 0.04 | 2.4 | 2.3467 | no | 2.2742 to 2.4227 | yes | 2.4 |
| ENDE | T5-LARGE | 1 | 3 | 0.71 | 0.11 | 2.0 | 1.9338 | no | 1.8977 to 1.9709 | yes | 1.4 |
| CNNDM | T5-SMALL | 0 | 5 | 0.65 | 0.02 | 2.4 | 2.4015 | yes | 2.3236 to 2.4834 | yes | 3.1 |
| CNNDM | T5-BASE | 0 | 5 | 0.73 | 0.04 | 2.6 | 2.6193 | yes | 2.5374 to 2.7052 | yes | 3.0 |
| CNNDM | T5-LARGE | 0 | 3 | 0.74 | 0.11 | 2.0 | 2.0247 | yes | 1.9868 to 2.0635 | yes | 2.2 |
| CNNDM | T5-SMALL | 1 | 5 | 0.53 | 0.02 | 1.9 | 1.8914 | yes | 1.8322 to 1.9536 | yes | 2.3 |
| CNNDM | T5-BASE | 1 | 3 | 0.55 | 0.04 | 1.8 | 1.8026 | yes | 1.7656 to 1.8407 | yes | 2.2 |
| CNNDM | T5-LARGE | 1 | 3 | 0.56 | 0.11 | 1.6 | 1.5408 | no | 1.5123 to 1.5700 | yes | 1.7 |

The printed `alpha` and `c` give 9 of the 12 printed EXP values. In the
other 3 rows, the range of the rounding reaches the printed EXP. Thus all 12
rows agree with Theorem 3.8 within the rounding of their inputs. The EMP
column holds the speedups that the paper measured at batch size 1 on one
TPU-v4. The baseline of each speedup is the T5X implementation of T5-XXL. This
lab cannot measure them, so it does not check them.

### The check with seeded draws

The draws run the full speculative step on a target
`p = (1/2, 1/4, 1/8, 1/8)`. For each `alpha` of the grid, the draft `q` moves
`1 - alpha` of probability from token 0 to token 1. Then
`sum(min(p, q)) = alpha` exactly. `p` and `q` do not depend on the context, so
the acceptances are i.i.d., as Equation (1) assumes.

Each draw is exact:

1. The probabilities share one denominator, so each one is an integer
   weight.
2. A uniform integer below `m` comes from 32-bit words of SHA-256 counter
   blocks. The draw skips a word in the top partial range, so it has no modulo
   bias.
3. A guess `x` stays when a uniform integer below `Q(x)` is below
   `min(P(x), Q(x))`. That happens with probability `min(1, p(x) / q(x))`
   exactly.

The config fixed the seed 88, 2000 steps for each cell and the bound `z = 5`
before the draw code existed. Each cell runs three checks in exact fractions,
and each value must be at most `z^2 = 25`:

- The mean tokens for each step, against `E(k, alpha)`. The check uses the
  variance of the capped geometric law.
- The share of the checked guesses that stay, against `alpha`.
- The count of each token in the first 2000 output tokens, against `p`.

All 27 cells pass at `k = 2`, 4 and 8. The cells at `k = 4` are:

| alpha | k | Mean tokens | Equation (1) | z squared of the mean | Accepted share | z squared of the share | Largest token z squared |
|---|---|---|---|---|---|---|---|
| 0.50 | 4 | 1.979 | 1.938 | 2.40 | 0.512 | 2.36 | 1.15 |
| 0.55 | 4 | 2.078 | 2.110 | 1.24 | 0.543 | 0.80 | 0.90 |
| 0.60 | 4 | 2.282 | 2.306 | 0.59 | 0.595 | 0.46 | 0.66 |
| 0.65 | 4 | 2.538 | 2.526 | 0.15 | 0.651 | 0.02 | 0.29 |
| 0.70 | 4 | 2.771 | 2.773 | 0.00 | 0.700 | 0.00 | 0.45 |
| 0.75 | 4 | 3.044 | 3.051 | 0.03 | 0.749 | 0.01 | 3.58 |
| 0.80 | 4 | 3.270 | 3.362 | 6.46 | 0.786 | 6.89 | 0.37 |
| 0.85 | 4 | 3.696 | 3.709 | 0.14 | 0.845 | 1.13 | 0.27 |
| 0.90 | 4 | 4.130 | 4.095 | 1.19 | 0.903 | 0.49 | 4.39 |

The draws are a simulation on the CPU. They test the arithmetic of the
formulas. They do not measure a model or a GPU.

## Speculative sampling is exact

### The rule

Section 2.3 gives the rule for one position:

1. Draw `x` from the draft `q`.
2. Keep `x` with probability `min(1, p(x) / q(x))`.
3. If the rule rejects `x`, draw again from `norm(max(0, p - q))`.

Appendix A.1 proves that the output follows `p` for any `p` and `q`. The lab
checks this claim with exact fractions, so a check passes only on exact
equality.

### The proof by enumeration

For each declared case, the lab does these steps:

1. It enumerates every draft outcome `x` with `q(x) > 0`. For a rejected
   `x`, it also enumerates every outcome `y` of the residual. Each path has
   the probability of its draws.
2. It adds the paths of each output token. The sum must equal `p` exactly.
3. It adds the kept mass of each `x`, `q(x) min(1, p(x) / q(x))`. That mass is
   `min(p(x), q(x))`, so the acceptance must equal `sum(min(p, q))`
   (Theorem 3.5). It must also equal `1 - D_LK(p, q)`, with
   `D_LK = sum(|p - q|) / 2` (Lemma 3.3).
4. It checks that the residual mass `sum(max(0, p - q))` equals
   `1 - acceptance`. Appendix A.1 names this value as the normalizer of the
   residual.

When `p` equals `q`, the residual mass is zero. Then the rule never rejects a
draw, and it never uses the residual.

### A worked example

The case `uniform-draft` has `p = (1/2, 1/4, 1/8, 1/8)` and a uniform draft
`q = (1/4, 1/4, 1/4, 1/4)`. `prove` prints this table:

| Token | p | q | Keep probability | Kept mass | Rejected mass | Residual | Output |
|---|---|---|---|---|---|---|---|
| 0 | 1/2 | 1/4 | 1 | 1/4 | 0 | 1 | 1/2 |
| 1 | 1/4 | 1/4 | 1 | 1/4 | 0 | 0 | 1/4 |
| 2 | 1/8 | 1/4 | 1/2 | 1/8 | 1/8 | 0 | 1/8 |
| 3 | 1/8 | 1/4 | 1/2 | 1/8 | 1/8 | 0 | 1/8 |

Follow the table step by step:

1. The draft proposes each token with probability 1/4.
2. For tokens 0 and 1, `q <= p`, so the rule always keeps them. For tokens 2
   and 3, the rule keeps them with probability `(1/8) / (1/4) = 1/2`.
3. The kept masses add to `1/4 + 1/4 + 1/8 + 1/8 = 3/4`. This is
   `sum(min(p, q))`, the acceptance rate.
4. The rejected masses add to `1/8 + 1/8 = 1/4`. Only token 0 has
   `p > q`, so `max(0, p - q) = (1/4, 0, 0, 0)`. Its sum is 1/4, so the
   residual is `(1, 0, 0, 0)`.
5. Token 0 gets its kept mass 1/4 and all of the rejected mass 1/4, so its
   output is 1/2. Each other token gets only its kept mass.

The output is `(1/2, 1/4, 1/8, 1/8)`, which is `p`. A common mistake is to
draw again from `p` after a rejection. Then token 0 gets only
`1/4 + 1/4 x 1/2 = 3/8`. A test of the lab plants this mistake, and the proof
fails.

### The cases

The config declares 8 cases. The case `draft-misses-a-token` has `q(0) = 0`
while `p(0) = 1/2`. The draft never proposes token 0, so token 0 comes only
from the residual. The case `greedy-target` has a one-hot `p`, as argmax
sampling gives in Section 2.2. Its acceptance is the draft probability of the
argmax token.

| Case | Tokens | Paths | Acceptance | sum(min(p, q)) | D_LK | Residual mass | Output equals p |
|---|---|---|---|---|---|---|---|
| uniform-draft | 4 | 6 | 3/4 | 3/4 | 1/4 | 1/4 | yes |
| draft-misses-a-token | 4 | 4 | 1/2 | 1/2 | 1/2 | 1/2 | yes |
| draft-proposes-a-banned-token | 3 | 4 | 2/3 | 2/3 | 1/3 | 1/3 | yes |
| disjoint-support | 4 | 4 | 0 | 0 | 1 | 1 | yes |
| identical | 3 | 3 | 1 | 1 | 0 | 0 | yes |
| greedy-target | 4 | 4 | 3/5 | 3/5 | 2/5 | 2/5 | yes |
| zeros-in-both | 5 | 5 | 1/4 | 1/4 | 3/4 | 3/4 | yes |
| six-tokens | 6 | 11 | 2/3 | 2/3 | 1/3 | 1/3 | yes |

In each case, the output equals `p` exactly, and the acceptance equals
`sum(min(p, q))`. A test also checks 300 random pairs of small distributions
with zeros. The report holds the 8 declared cases.

## When speculation helps and when it stops

### Why the extra work is nearly free

A decode step of a large model reads every weight once. At a small batch, the
memory bandwidth sets the step time, and the compute is mostly idle. A target
pass checks `k + 1` tokens of each sequence. It reads the weights and the KV
cache once for all of them, as Section 3.4 states. Thus the target pass takes
about the time of one decode step, and the extra work uses idle compute.

The vLLM page "Speculative Decoding" gives the same scope. The page states
that it shows how to "reduce inter-token latency under medium-to-low QPS
(queries per second), memory-bound workloads." The page is at
https://docs.vllm.ai/en/latest/features/speculative_decoding/, and the lab
read it on 2026-12-05.

The extra work is free only while the target pass stays memory-bound. The
draft time `k c` is never free. When the target pass becomes compute-bound,
the wasted work of each rejected guess also costs time.
Section 6 of the paper states this limit: the method "is not helpful for
configurations where additional computation resources are not available".

### The inputs

The cost model reads these values from the Day 61 and Day 82 configs. Each GPU
value has the status `declared` in the Day 82 config and names its public
source page.

| Input | Value | Source |
|---|---|---|
| Target parameters | 7e9, 2 bytes each | Day 61 plan |
| Target shape | 32 layers, 32 query heads, 8 KV heads, head size 128 | Day 61 plan |
| Target KV for each token | 131072 bytes | Day 61 plan |
| Target context | 32768 tokens | Day 61 plan |
| KV budget | 60 GiB of 80 GiB | Day 61 plan |
| Speculative plan | k = 4, alpha = 4/5 | Day 61 plan |
| A100 dense bf16 peak | 312 TFLOP/s | Day 82, a100-product |
| A100 memory bandwidth | 2039 GB/s | Day 82, a100-product |
| H100 dense bf16 peak | 1979 / 2 = 989.5 TFLOP/s | Day 82, h100-product |
| H100 memory bandwidth | 3350 GB/s | Day 82, h100-product |
| Draft parameters | 1e9, 2 bytes each | Day 88 lab choice |
| Draft shape | 16 layers, 32 query heads, 8 KV heads, head size 64 | Day 88 lab choice |
| Draft KV for each token | 32768 bytes | Day 88 lab choice |

The H100 page lists 1979 TFLOPS for bf16 with sparsity. Sparsity doubles the
rate, so the model uses half of the listed figure as the dense peak. The draft
is a 1B-class shape that the config chooses. It is not a published checkpoint.

### The step model

The model uses the decode step of Day 87, from the Day 61 helpers
`estimate_decode_step_work` and `estimate_decode_memory_traffic`. One step
over `rows` query tokens of `seqs` sequences at context `ctx` takes:

`F = 2 N rows + 4 L rows H d ctx`, `M = N w + seqs ctx b`,
`t = max(F / C, M / B)`

Here `N` is the parameter count, `w` the bytes of one weight, `b` the KV bytes
of one token, `C` the dense peak and `B` the memory bandwidth. The model uses
three kinds of step:

1. A decode step of the target has `rows = seqs = D` for a batch of `D`
   sequences.
2. A target pass checks `k + 1` tokens of each sequence, so it has
   `rows = D (k + 1)`. It reads the same bytes as a decode step.
3. A draft step uses the draft shape with `rows = seqs = D`.

With `t_d` for the decode step, `t_q` for one draft step and `t_v` for the
target pass, the model computes:

`c = t_q / t_d`, `v = t_v / t_d`, `gain = E(k, alpha) / (k c + v)`

Theorem 3.8 is the case `v = 1`. At batch 1, the target pass stays memory-bound,
so `v = 1` exactly, and the gain equals Theorem 3.8 with `c` from the roofline.
A test checks this equality in every batch-1 row. A test also checks that the
decode step at batch 16 and context 2048 equals the Day 87 decode step of the
same cell. `v >= 1` always, so the search bound for the best `k` still holds.

A `k` counts only when `ctx + k + 1` tokens fit the 32768-token context of the
Day 61 plan. The KV of the target and of the draft must also fit. The model
charges `D (ctx + k + 1)` tokens of both KV sizes against the Day 61 KV budget
less the draft weights. The load stops when a grid context leaves no room
for the new token of a decode step. The Day 87 model stops in the same way.

For each `alpha`, the choice of `k` gets one verdict:

- `speculate`: the best `k` that fits pays.
- `decode`: a `k` fits, but no `k` that fits pays.
- `does-not-fit`: no `k` fits.

The Day 61 plan point uses the same rule for its `k = 4`. A batch that does
not fit without speculation leaves no room for any `k`, so it gets
`does-not-fit`. A batch can also fit without speculation but leave no room
for one guess. At 2048 tokens, plain decoding fits up to batch 239, but
`k = 1` fits only up to batch 185. Thus a batch from 186 to 239 also gets
`does-not-fit`. This stop comes from the KV room, so it does not count as a
stop of the gain.

### The cost tables

Times are in milliseconds. The column "v" is the pass ratio at the best `k`
for `alpha = 0.8`. The last but one column applies the Day 61 plan,
`k = 4` and `alpha = 4/5`, at every batch size.

NVIDIA A100 80GB SXM at a context of 256 tokens:

| Batch | Decode ms | Decode bound | Draft ms | c | alpha 0.6: best k, gain | alpha 0.8: best k, gain | v | Day 61 plan, k = 4: gain | Verdict at alpha 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.883 | memory | 0.985 | 0.143 | 2, 1.524 | 5, 2.150 | 1.000 | 2.138 | speculate |
| 4 | 6.932 | memory | 0.997 | 0.144 | 2, 1.522 | 5, 2.146 | 1.000 | 2.134 | speculate |
| 16 | 7.129 | memory | 1.047 | 0.147 | 2, 1.515 | 5, 2.128 | 1.000 | 2.118 | speculate |
| 64 | 7.919 | memory | 1.244 | 0.157 | 2, 1.388 | 2, 1.727 | 1.098 | 1.367 | speculate |
| 128 | 8.973 | memory | 1.507 | 0.168 | 1, 1.095 | 1, 1.232 | 1.293 | 0.861 | speculate |
| 256 | 11.597 | compute | 2.034 | 0.175 | 0, 1.000 | 0, 1.000 | none | 0.590 | decode |
| 512 | 23.195 | compute | 3.337 | 0.144 | 0, 1.000 | 0, 1.000 | none | 0.603 | decode |
| 1024 | 46.389 | compute | 6.674 | 0.144 | 0, 1.000 | 0, 1.000 | none | 0.603 | decode |

NVIDIA A100 80GB SXM at a context of 2048 tokens:

| Batch | Decode ms | Decode bound | Draft ms | c | alpha 0.6: best k, gain | alpha 0.8: best k, gain | v | Day 61 plan, k = 4: gain | Verdict at alpha 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.998 | memory | 1.014 | 0.145 | 2, 1.520 | 5, 2.140 | 1.000 | 2.128 | speculate |
| 4 | 7.393 | memory | 1.113 | 0.150 | 2, 1.507 | 5, 2.105 | 1.000 | 2.098 | speculate |
| 16 | 8.973 | memory | 1.507 | 0.168 | 2, 1.467 | 4, 2.010 | 1.000 | 2.010 | speculate |
| 64 | 15.292 | memory | 3.087 | 0.202 | 2, 1.396 | 4, 1.848 | 1.011 | 1.848 | speculate |
| 128 | 23.717 | memory | 5.194 | 0.219 | 2, 1.363 | 3, 1.737 | 1.043 | 1.542 | speculate |
| 256 | 40.569 | memory | 9.407 | 0.232 | 0, 1.000 | 0, 1.000 | none | 1.371 | does-not-fit |
| 512 | 74.271 | memory | 17.832 | 0.240 | 0, 1.000 | 0, 1.000 | none | 1.280 | does-not-fit |
| 1024 | 141.676 | memory | 34.683 | 0.245 | 0, 1.000 | 0, 1.000 | none | 1.234 | does-not-fit |

NVIDIA H100 SXM at a context of 256 tokens:

| Batch | Decode ms | Decode bound | Draft ms | c | alpha 0.6: best k, gain | alpha 0.8: best k, gain | v | Day 61 plan, k = 4: gain | Verdict at alpha 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.189 | memory | 0.600 | 0.143 | 2, 1.524 | 5, 2.150 | 1.000 | 2.138 | speculate |
| 4 | 4.219 | memory | 0.607 | 0.144 | 2, 1.522 | 5, 2.146 | 1.000 | 2.134 | speculate |
| 16 | 4.339 | memory | 0.637 | 0.147 | 2, 1.515 | 5, 2.128 | 1.000 | 2.118 | speculate |
| 64 | 4.820 | memory | 0.757 | 0.157 | 2, 1.491 | 4, 2.064 | 1.000 | 2.064 | speculate |
| 128 | 5.461 | memory | 0.918 | 0.168 | 2, 1.462 | 2, 1.820 | 1.004 | 1.433 | speculate |
| 256 | 6.743 | memory | 1.238 | 0.184 | 1, 1.262 | 1, 1.419 | 1.085 | 0.976 | speculate |
| 512 | 9.307 | memory | 1.879 | 0.202 | 0, 1.000 | 1, 1.015 | 1.572 | 0.710 | speculate |
| 1024 | 14.627 | compute | 3.161 | 0.216 | 0, 1.000 | 0, 1.000 | none | 0.573 | decode |

NVIDIA H100 SXM at a context of 2048 tokens:

| Batch | Decode ms | Decode bound | Draft ms | c | alpha 0.6: best k, gain | alpha 0.8: best k, gain | v | Day 61 plan, k = 4: gain | Verdict at alpha 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.259 | memory | 0.617 | 0.145 | 2, 1.520 | 5, 2.140 | 1.000 | 2.128 | speculate |
| 4 | 4.500 | memory | 0.677 | 0.150 | 2, 1.507 | 5, 2.105 | 1.000 | 2.098 | speculate |
| 16 | 5.461 | memory | 0.918 | 0.168 | 2, 1.467 | 4, 2.010 | 1.000 | 2.010 | speculate |
| 64 | 9.307 | memory | 1.879 | 0.202 | 2, 1.396 | 4, 1.860 | 1.000 | 1.860 | speculate |
| 128 | 14.436 | memory | 3.161 | 0.219 | 2, 1.363 | 4, 1.792 | 1.000 | 1.792 | speculate |
| 256 | 24.692 | memory | 5.725 | 0.232 | 0, 1.000 | 0, 1.000 | none | 1.744 | does-not-fit |
| 512 | 45.206 | memory | 10.854 | 0.240 | 0, 1.000 | 0, 1.000 | none | 1.715 | does-not-fit |
| 1024 | 86.232 | memory | 21.110 | 0.245 | 0, 1.000 | 0, 1.000 | none | 1.698 | does-not-fit |

In each `does-not-fit` row of these tables, the batch does not fit even
without speculation. The plan column then shows the arithmetic only.

### Where speculation stops paying

The column "First batch where it stops" counts only the verdict `decode`.
The column "First batch that does not fit" gives the first batch that does
not fit even without speculation.

| GPU | Context | alpha | Largest batch that pays | First batch where it stops | First compute-bound decode batch | First batch that does not fit |
|---|---|---|---|---|---|---|
| a100-sxm4-80gb | 256 | 0.6 | 128 | 256 | 256 | none |
| a100-sxm4-80gb | 256 | 0.8 | 128 | 256 | 256 | none |
| a100-sxm4-80gb | 2048 | 0.6 | 128 | none | none | 256 |
| a100-sxm4-80gb | 2048 | 0.8 | 128 | none | none | 256 |
| h100-sxm5-80gb | 256 | 0.6 | 256 | 512 | 1024 | none |
| h100-sxm5-80gb | 256 | 0.8 | 512 | 1024 | 1024 | none |
| h100-sxm5-80gb | 2048 | 0.6 | 128 | none | none | 256 |
| h100-sxm5-80gb | 2048 | 0.8 | 128 | none | none | 256 |

The tables show these results:

- At a small batch, the target pass is memory-bound, so `v = 1`. The gain is
  then Theorem 3.8 with `c` near 0.14, and the best `k` is 5 at
  `alpha = 0.8`.
- Each added sequence brings `2 N + 4 L H d ctx` FLOPs and `ctx b` bytes of KV
  reads to a decode step. At 256 tokens, that is 421 FLOP for each byte, above
  the ridge point of both GPUs. At 2048 tokens, it is 56 FLOP for each byte,
  below both ridge points.
- At 256 tokens, each added sequence thus brings more work for each byte than
  either ridge point. The target pass checks `k + 1` tokens of each sequence, so
  it turns compute-bound before the decode step does. Then `v` grows, the best
  `k` falls to 1, and the gain falls.
- On the A100 at 256 tokens, speculation pays up to batch 128. At batch 256,
  the decode step itself turns compute-bound, and no `k` pays. The verdict is
  `decode`.
- The H100 has more compute for each byte of bandwidth. Its ridge point is
  295 FLOP/byte, against 153 for the A100. Thus at 256 tokens, speculation
  pays at larger batches on the H100: up to batch 512 at `alpha = 0.8`.
- A fixed `k` loses first. On the A100 at batch 128 and 256 tokens, the Day 61
  plan with `k = 4` gives 0.861, a loss. A draft of `k = 1` still gives
  1.232 there.
- At 2048 tokens, each added sequence brings less work for each byte than
  either ridge point. Thus the decode step stays memory-bound at every batch
  size in the grid. At `alpha = 0.8` and batch 128, the best `k` falls only to
  3 on the A100 and to 4 on the H100. In the grid, speculation pays at every
  batch that fits, and the KV budget stops the batch at 256 first. Between
  the grid points 128 and 256, the room for one guess ends after batch 185.
- While the decode step stays memory-bound, a larger batch raises `c`. At
  2048 tokens, `c` grows from 0.145 at batch 1 to 0.245 at batch 1024. The
  draft reads its own KV cache, so `c` moves toward 32768 / 131072 = 0.25.

### Limits of the model

- The times use the declared peaks with no kernel efficiency. Each step time
  is a lower bound for the work that the model counts. The gain is a ratio of
  such bounds, so it is not a bound.
- The model has no kernel launch overhead. A small draft model pays such an
  overhead at each of its `k` steps, so a real `c` can be much larger.
- The model has no KV writes of the new tokens and no rollback of the
  rejected tokens.
- Each checked token attends to `ctx` keys. The model ignores the extra
  keys of the earlier guesses.
- The model has no work for the sampling and rejection itself.
- All sequences of a batch have the same `alpha` and the same mean tokens.
  A real batch accepts a different count in each sequence.
- The model has no tensor parallelism, no CUDA graphs, no quantization and
  no vLLM scheduler.
- The Day 61 plan is a lab plan of a 7B-class decoder, and the draft is a lab
  shape. Neither is a published checkpoint.

## Draft models, EAGLE and n-gram drafting: reading notes

These notes are for reading only. The lab does not test any of these
methods, and no number above comes from them.

- Draft model. A smaller model of the same family makes the guesses. Section
  3.6 of the paper reports that a draft about two orders of magnitude smaller
  than the target usually performed best. That size balances `alpha` and `c`.
  The vLLM page names this method `draft_model`. The draft keeps its own KV
  cache, as the cost model above charges.
- EAGLE. Li, Wei, Zhang and Zhang, "EAGLE: Speculative Sampling Requires
  Rethinking Feature Uncertainty", arXiv:2401.15077,
  https://arxiv.org/abs/2401.15077, read on 2026-12-05. The abstract states
  that EAGLE drafts at the feature level, the second-to-top layer of the
  target, and that it keeps the distribution of the text. It reports a
  latency speedup of 2.7x to 3.5x for LLaMA2-Chat 70B. The vLLM page lists
  EAGLE as a model-based method that drafts from the hidden states of the
  target.
- N-gram drafting. Section 3.6 of the paper names n-gram models as drafts with
  a cost near zero, since a draft is a table lookup. With `c = 0`, the gain is
  `E(k, alpha)`, which stays below `1 / (1 - alpha)`. The paper reports
  `alpha` near 0.2 for a bigram draft on English to German translation, and a
  gain of 1.25X at `k = 3`. Section 3.6 also names a draft that copies tokens
  from the context. The vLLM method `ngram` has the keys `prompt_lookup_min`
  and `prompt_lookup_max`, which bound the size of the n-gram window. The vLLM
  page lists n-gram drafting among the simpler methods with modest speedups.

Ajay must still read the EAGLE paper and the vLLM page before he uses these
methods.

## The sealed report and its verifier

The report holds the config, the two referenced configs and the stated rules.
It also holds the acceptance tables, the paper checks, every draw cell, every
sampling proof, every cost row and a summary. Two builds give the same bytes.
The report holds no host name, clock or time. A SHA-256 over the canonical JSON
of all other fields seals the report. The seal detects drift. It is not a
signature.

A build stops when a pattern, a paper row, a draw or a proof fails its check.
Thus no sealed report holds a failed check. The verifier in
`spec_theory_verify` trusts no number in the report. It recomputes each
section with its own code:

- It computes `E` and `S` from the closed forms alone, without the Day 61
  sums that the lab calls.
- It enumerates the acceptance patterns with `itertools.product`, and it runs
  its own search for the best `k` and the break-even alpha.
- It makes every draw again from its own SHA-256 stream and its own loop of
  the speculative step.
- It computes the output law of each sampling case from the closed form of
  Appendix A.1, not from enumerated paths.
- It computes each cost row in fractions from the raw values of the embedded
  configs, with its own decimal rounding.

The verifier compares JSON types strictly, so an integer never matches a bool
or a float. It names the first field that differs. Last, the report must
equal a fresh build, byte for byte. The tests change one field at a time,
seal the report again and check that the verifier names that field. One test
draws from another stream label. Each draw cell still passes its bound, but
the verifier names the first cell that changes.

## The honest boundary

- This lab is a model with declared inputs. No vLLM server, target model,
  draft model, tokenizer, CUDA or GPU ran for it.
- The formulas and the paper tables come from Leviathan et al. 2023 as declared
  inputs. The lab checks its arithmetic against them. It does not test the
  i.i.d. assumption of Section 3.1 on a real model.
- The draws are simulations on the CPU from a fixed seed. They test the
  arithmetic, not a model.
- The cost tables come from declared A100 and H100 inputs and the stated
  formulas. They give no latency, throughput or cost of a real server.
- The lab timed nothing. The host line of each command gives the load
  averages and `timed=false`.

## What Ajay must still do

- Ajay must still watch GPU MODE Lecture 22, "Hacker's Guide to Speculative
  Decoding in vLLM".
- Ajay must still watch the vLLM Office Hours session "Speculative Decoding in
  vLLM".
- Ajay must still enable speculative decoding in a real vLLM server and
  measure the latency gain on his own workload. This lab measures nothing.
- Ajay must still read the acceptance rate that a real vLLM server reports
  and compare it with the tables of this lab.
- Ajay must still compare a measured gain with the cost model at the same
  batch size and context.
