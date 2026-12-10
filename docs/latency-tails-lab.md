# Tail latency of the Day 87 serve-load run: percentiles, intervals, goodput

The Day 87 lab ran a seeded, untrained decoder on one Apple host. It timed
each side, a device and a batch size, for three passes of eight requests.
The Day 87 guide gives the p50 and the p90 of each metric. A serving team
asks for more: the p95 and the p99, how sure each number is, and how many
requests met a latency target. This lab answers those questions from the
recorded run, and it states what 24 samples cannot tell.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It rebuilds the TTFT, TPOT and end-to-end latency of each request from
   the tick durations of each timed pass.
3. It gives the nearest-rank p50, p90, p95 and p99 of each metric of each
   side. It marks each percentile that is only the largest sample.
4. It bounds each percentile with a distribution-free interval from order
   statistics, when the samples allow one.
5. It counts the goodput of each side at two declared latency targets.
6. It splits the TTFT of each side at the median prompt length.
7. It plans the sample count that a later load test needs for each tail.
8. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement. It runs no GPU kernel, and it times
nothing. Each number comes from the recorded report
`config/day-90-recorded-serve-load-report.json`. No NVIDIA GPU, vLLM or
SGLang ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.latency_tails_cli report \
  --config config/latency-tails.json \
  --output /tmp/latency-tails.json
PYTHONPATH=src python -m ai_journey.latency_tails_cli plan \
  --config config/latency-tails.json
PYTHONPATH=src python -m ai_journey.latency_tails_cli verify \
  --config config/latency-tails.json \
  --report /tmp/latency-tails.json
```

The parser uses the program name `ai-journey-latency-tails`. An install of
the package adds a console script of that name, and it runs the same
commands. From a source checkout, the commands run the module.

- `report` builds the sealed report. It prints one line for each side and
  metric, the p99 plan row at the declared level and the seal. Each
  percentile on a line has the mark `max` when it is the largest sample.
  Otherwise it has the mark `ok`.
- `plan` prints the plan rows only.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails.

The commands do not write over the config or the source report. The exit
code is 0 for a pass and 1 for a report that fails its check. It is 2 for
bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

The report writes each rule as text in its `rules` field. In short:

- Percentile: the nearest rank. With `n` sorted samples, the p-th
  percentile is sample `ceil(p * n / 100)`, counted from 1. The lab uses
  exact fractions, so `p99.9` of 1000 samples is sample 999. A float
  rule can give sample 1000 there.
- Linear: the interpolation of NumPy's default method. The report gives it
  beside each nearest-rank value, because many tools print that value.
- Interval: the equal-tailed order-statistic interval. The count of
  samples below the true quantile `q` is binomial `(n, q)`. The lower rank
  `l` is the largest rank with `P(B < l) <= alpha / 2`. The upper rank `u`
  is the smallest rank with `P(B >= u) <= alpha / 2`. The interval is
  sample `l` to sample `u`. Its coverage is `P(l <= B < u)`, and it is at
  least the declared level. The rule needs no model of the distribution.
- Goodput: a request meets the targets when its TTFT and its TPOT are both
  at most the declared targets. Goodput is the fraction of the requests of
  a side that meet them.
- Segment: the split is the nearest-rank p50 of the prompt lengths. A
  sample is short when its prompt has at most that many tokens.

The interval rule assumes independent samples. The samples of one pass
share their ticks, so this assumption is not exact. The report states this
in its evidence boundary.

## Tails of the recorded run

Each side has 24 samples: three timed passes of eight requests. The values
are in nanoseconds. The interval is for the p50 at the level 0.95, with the
coverage 0.977344. No percentile above the p50 has an interval at 24
samples.

| Side | Metric | p50 | p50 interval | p90 | p95 | p99 | Maximum |
|---|---|---|---|---|---|---|---|
| cpu-batch-1 | ttft_ns | 180625 | 167417 to 207625 | 232250 | 247209 | 342875 | 342875 |
| cpu-batch-1 | tpot_ns | 121848 | 118620 to 128161 | 154796 | 158791 | 164052 | 164052 |
| cpu-batch-1 | e2e_ns | 991250 | 664083 to 1257542 | 1579459 | 1655291 | 1746167 | 1746167 |
| cpu-batch-2 | ttft_ns | 263833 | 244167 to 274125 | 287292 | 296417 | 298791 | 298791 |
| cpu-batch-2 | tpot_ns | 125364 | 120154 to 138958 | 143979 | 157266 | 160416 | 160416 |
| cpu-batch-2 | e2e_ns | 1085125 | 819667 to 1355292 | 1468041 | 1526583 | 1693375 | 1693375 |
| cpu-batch-4 | ttft_ns | 276959 | 255500 to 307916 | 320833 | 356666 | 356666 | 356666 |
| cpu-batch-4 | tpot_ns | 144554 | 138041 to 160500 | 176329 | 178468 | 183495 | 183495 |
| cpu-batch-4 | e2e_ns | 1208166 | 892083 to 1593000 | 1809584 | 1949666 | 2082542 | 2082542 |
| mps-batch-1 | ttft_ns | 4128625 | 1746542 to 5690125 | 6173833 | 6219500 | 7885167 | 7885167 |
| mps-batch-1 | tpot_ns | 1156975 | 1012975 to 1262073 | 1553963 | 1751281 | 1838437 | 1838437 |
| mps-batch-1 | e2e_ns | 11671375 | 7708334 to 13510833 | 16895916 | 18348916 | 20184083 | 20184083 |
| mps-batch-2 | ttft_ns | 3520542 | 2807750 to 5516583 | 7744917 | 8296333 | 8675834 | 8675834 |
| mps-batch-2 | tpot_ns | 1790416 | 1580666 to 2192041 | 4782458 | 5117208 | 5784208 | 5784208 |
| mps-batch-2 | e2e_ns | 15184791 | 11232125 to 20326875 | 22739625 | 22832417 | 27259625 | 27259625 |
| mps-batch-4 | ttft_ns | 6220166 | 5829917 to 6739917 | 8138792 | 8138792 | 8922916 | 8922916 |
| mps-batch-4 | tpot_ns | 2145354 | 1837843 to 2973991 | 4241916 | 5116084 | 5330083 | 5330083 |
| mps-batch-4 | e2e_ns | 20064792 | 14609625 to 24588709 | 30922250 | 35699750 | 37385750 | 37385750 |

Read the table with these facts:

- Each p99 is the maximum. With 24 samples, the nearest rank of the p99 is
  sample 24. A p99 from this run is thus the largest of 24 values. It is
  not an estimate of the 99th percentile.
- Each p95 is sample 23, the second largest. On `cpu-batch-4` TTFT, two
  samples have the largest value, so the p95 and the p99 are equal there.
- The p50 interval is wide. On `mps-batch-1` TTFT, it goes from 1746542 ns
  to 5690125 ns, more than a factor of three.
- The report has 72 percentiles. 18 of them are the maximum, and 54 have
  no interval.

## Goodput at declared targets

The config declares a TTFT target of 250000 ns and a TPOT target of
150000 ns. These values are near the TTFT and TPOT p90 of `cpu-batch-1`.
They are targets for this toy run only. They are not a product SLO.

| Side | Met | Requests | Fraction |
|---|---|---|---|
| cpu-batch-1 | 18 | 24 | 0.750000 |
| cpu-batch-2 | 9 | 24 | 0.375000 |
| cpu-batch-4 | 0 | 24 | 0.000000 |
| mps-batch-1 | 0 | 24 | 0.000000 |
| mps-batch-2 | 0 | 24 | 0.000000 |
| mps-batch-4 | 0 | 24 | 0.000000 |

In the Day 87 run, a larger batch gives more tokens per second on the CPU.
At these targets it also gives a lower goodput. On the CPU at batch size
4, no request meets both targets. On the Apple GPU, the TTFT p50 is more
than ten times the CPU value at each batch size for this small model. Thus
no request meets the targets there. Throughput alone does not show this.

## TTFT by prompt length

The eight prompts of the mix have 4 to 16 tokens. The median prompt length
is 8 tokens, so each side has 12 short and 12 long samples.

| Side | Split tokens | Short p50 | Short p90 | Long p50 | Long p90 |
|---|---|---|---|---|---|
| cpu-batch-1 | 8 | 164917 | 232250 | 184750 | 230208 |
| cpu-batch-2 | 8 | 246208 | 276583 | 266250 | 296417 |
| cpu-batch-4 | 8 | 255500 | 298208 | 307916 | 356666 |
| mps-batch-1 | 8 | 3940584 | 5929416 | 5602958 | 6219500 |
| mps-batch-2 | 8 | 3520542 | 7744917 | 2966250 | 7025750 |
| mps-batch-4 | 8 | 6220166 | 6739917 | 6646083 | 8138792 |

On the CPU, the long half has the higher TTFT p50 at each batch size. On
`mps-batch-2`, the long half has the lower p50. With 12 samples in each
half, the split shows a direction on the CPU, but it does not prove a
rule. The first tick of a request also runs the work of the other
requests in that tick. Thus its TTFT does not depend only on its own
prompt.

## Sample plan for a later load test

The plan gives two counts for each tail and level. `Below the maximum` is
the smallest count where the nearest rank is not the largest sample.
`With an interval` is the smallest count where the order-statistic
interval exists at that level. `Passes of 8` is the count of passes of
the eight-request mix that give that many samples.

| Percentile | Level | Below the maximum | With an interval | Passes of 8 |
|---|---|---|---|---|
| p90 | 0.9 | 10 | 29 | 4 |
| p90 | 0.95 | 10 | 36 | 5 |
| p90 | 0.99 | 10 | 51 | 7 |
| p95 | 0.9 | 20 | 59 | 8 |
| p95 | 0.95 | 20 | 72 | 9 |
| p95 | 0.99 | 20 | 104 | 13 |
| p99 | 0.9 | 100 | 299 | 38 |
| p99 | 0.95 | 100 | 368 | 46 |
| p99 | 0.99 | 100 | 528 | 66 |
| p99.9 | 0.9 | 1000 | 2995 | 375 |
| p99.9 | 0.95 | 1000 | 3688 | 461 |
| p99.9 | 0.99 | 1000 | 5296 | 662 |

A p99 with an interval at the level 0.95 needs 368 samples per side. The
Day 87 run has 24. At eight requests a pass, that is 46 timed passes per
side, not 3.

## Evaluation plan

Use these steps for the real load test of Day 87, with `vllm bench serve`
on an NVIDIA GPU:

1. Declare the TTFT and TPOT targets before the run. Write them in the
   config of the run.
2. Pick the tail and the level from the plan. For a p99 at the level 0.95,
   send at least 368 requests at each concurrency.
3. Keep the per-request latencies, not only the summary of the tool. This
   lab needs each sample to compute the interval and the goodput.
4. Give the nearest-rank value, the interval and the count for each tail.
   Mark a tail that is the maximum.
5. Give the goodput at each concurrency beside the throughput.
6. Split the TTFT by prompt length when the prompts differ in length.
7. Seal the report, and check it with an independent verifier.

This plan does not remove the dependence between the requests of one
batch. A real test can send requests with random gaps to make the samples
closer to independent.

## Evidence boundary

- `new_measurement` is false. The lab reads the recorded Day 87 report.
- `independent_samples_assumed` is true. The samples of one pass share
  their ticks, so the intervals are approximate.
- `gpu_nvidia`, `vllm` and `sglang` are false.
- `production_claim` is false. The model is untrained, and the host is one
  Apple laptop.

## Pinned seal

The report of `config/latency-tails.json` has the seal
`fe59ace3705e75484c23481c6d23ec804d1c130b69da62c7420d5c5f2359cff4`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
