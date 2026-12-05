# Speculative decoding on the local decode path: the measured half of Day 88

Day 88 of the curriculum follows two talks. The first is GPU MODE Lecture
22, "Hacker's Guide to Speculative Decoding in vLLM". The second is the vLLM
Office Hours session "Speculative Decoding in vLLM". The tracker note is
"Draft models, acceptance rate, and why speculative decoding is nearly free
latency." The hands-on task is "Enable speculative decoding in vLLM. Measure
the actual latency improvement on your workload."

The plan date was 2026-12-01. The lab code dates from 2026-12-05. This host
has no vLLM, no CUDA and no NVIDIA GPU. So the lab measures speculative
decoding on the decode path of this repository, and it models the rest:

1. A seeded, untrained target decoder of 3,454,464 parameters decodes
   greedily with a KV cache, one request at a time.
2. Two drafters propose tokens. One is a seeded, untrained draft decoder of
   123,840 parameters. The other is prompt lookup over n-grams, the `ngram`
   method of vLLM.
3. The target verifies the drafts in one pass over its KV cache. The run
   compares every output with plain greedy decoding, token for token.
4. The run times plain decoding and each drafter at k = 2, 4 and 8, on the
   CPU and on the Apple GPU through MPS.
5. The guide explains each speedup and each slowdown from the measured
   parts: the draft cost, the verify cost and the acceptance.
6. A model of `inference_speculative.SpeculativePlan` gives the acceptance
   that the draft model needs on this host.

Each time in this guide is a measurement of this host at the stated load
averages. No number here is a vLLM, CUDA, NVIDIA or GPU-server number.

Ajay must still watch both talks. Ajay must still enable speculative
decoding in a real vLLM server and measure the latency on a real workload.
This guide does not summarize the talks, and it does not replace them.

## Commands

```bash
python -m ai_journey.spec_decode_cli run --config config/day-88-spec-decode.json --output /tmp/day-88-spec-decode.json --require-mps
python -m ai_journey.spec_decode_cli verify --report /tmp/day-88-spec-decode.json --config config/day-88-spec-decode.json
```

From a source checkout, put `PYTHONPATH=src` in front of each command. The
parser uses the program name `ai-journey-spec-decode`. The package does not
install a command of that name yet. `verify` never imports torch and never
calls `os.getloadavg`, so it runs on a host without torch.

`run` always runs the CPU. It also runs MPS when the config lists `mps` and
torch reports MPS. Without `--require-mps`, a host without MPS runs the CPU
sides only, and the report names the reason for the skipped device.

The exit codes are:

- 0: the command succeeded.
- 1: the command read a report, but the report failed verification.
- 2: a usage error, an unreadable or invalid input, or a refused output. A
  run also gives 2 when its tokens differ from plain greedy decoding or a
  trace changes. So does a run whose reference lead is not above zero, a
  run past its budget and a run whose own report failed verification. In
  each case, `run` writes no report.
- 3: this host cannot run torch or has no `os.getloadavg`, or the run
  requires MPS and MPS cannot run. So `run` stopped before it wrote
  anything.
- 130: a SIGINT stopped the command. `run` wrote no report.

`run` prints one line for each side and one line for each speedup. Its last
line starts with `spec_decode_measurement=` and the SHA-256 of the report. A
report from a stand-in runner or clock prints `spec_decode_synthetic_timing=`
instead.

### What the verifier rebuilds

`verify` rebuilds each fact that the config, the reference outputs and the
raw times fix. It uses code of its own, and it never runs a model. It
compares each section with its rebuild as canonical JSON, so 1, 1.0 and true
stay different values. It rebuilds the mix, the plain and n-gram traces, the
acceptance figures, the lookup sources, every statistic, every speedup and
every model row.

The CPU that verifies cannot observe the run again. So `verify` tests these
fields for form and bounds only:

- the raw times of each pass
- the reference outputs, which it also hashes
- the accepted counts of each draft-model trace
- the model digests, the reference lead and the token comparison of each
  pass
- the environment, the load averages and the elapsed times

The report names the same fields in `verification.cannot_recompute`. A
matching digest shows that the report agrees with itself. It cannot prove
that a time came from a real clock.

## The algorithm, step by step

The decode loop is `ai_journey.spec_decode_engine`. It reuses the Day 87
`serve_load_engine.SlotEngine` with one slot, and it adds one step,
`extend`. An `extend` pass runs several tokens of one sequence over the KV
cache. It writes their keys and values at their positions, and it masks
every key after each query.

One request runs as follows:

1. The target prefills the prompt and returns the first token. The draft
   model, when the side has one, prefills the prompt into its own slot.
2. The drafter proposes `d` tokens. `d` is at most `k`, and at most
   `r - 1`, where `r` is the number of tokens that the request still needs.
3. The target runs the last accepted token and the `d` drafts in one
   `extend` pass. Its argmax at each position is the greedy token for the
   next position.
4. The step accepts the longest prefix of drafts that equals those argmax
   tokens. Then it adds the target token after that prefix. That token is a
   correction after a failed draft, or a bonus token when every draft
   passes.
5. Each KV cache rolls back to the accepted prefix. The rollback changes the
   valid length only. The next pass writes over the stale rows before any
   query can see them, and the mask hides them until then.

A step with `d = 0` is a plain decode step. Plain greedy decoding is the same
loop without a drafter. So each output must equal the greedy output of the
target, token for token. The run compares every request of every pass,
warmup and timed, on both devices. The reference is
`transformer_cache.generate_cached` with `top_k=1`, one request at a time on
the CPU.

vLLM uses the same rule for greedy requests. The kernel
`rejection_greedy_sample_kernel` in
[`vllm/v1/sample/rejection_sampler.py`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/vllm/v1/sample/rejection_sampler.py)
writes the target argmax at each draft position, up to the first draft
that differs. When no draft differs, it adds the bonus token.

The draft model keeps a valid length too. After a full acceptance, the last
draft never ran through the draft model. So the next proposal first runs two
tokens: that draft and the bonus token. A test fills every stale row of both
caches with large finite values after each step. The outputs stay equal to
plain greedy decoding, so no query reads a stale row.

### Prompt lookup as vLLM does it

The vLLM page "N-Gram Speculation" enables the method with
`"method": "ngram"`, `num_speculative_tokens` and `prompt_lookup_max`. It is
[`docs/features/speculative_decoding/n_gram.md`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/docs/features/speculative_decoding/n_gram.md).
The page
[`docs/features/speculative_decoding/README.md`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/docs/features/speculative_decoding/README.md)
names `prompt_lookup_min` and `prompt_lookup_max` as the keys of the method.
The proposer is `_find_longest_matched_ngram_and_propose_tokens` in
[`vllm/v1/spec_decode/ngram_proposer.py`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/vllm/v1/spec_decode/ngram_proposer.py).
Each vLLM link in this guide points to vLLM commit `155488d8`, read on
2026-12-05.

`spec_decode_ngram.propose_ngram` ports that proposer step for step:

1. The context is every token so far: the prompt and the accepted output.
2. The proposer finds the longest suffix of the context, of
   `prompt_lookup_min` to `prompt_lookup_max` tokens, that also occurs
   earlier and ends before the last token.
3. On a tie, it keeps the earliest occurrence.
4. It proposes the tokens that follow that occurrence: at most `k`, and
   never past the end of the context or the model length.

A proposal can thus be shorter than `k`, or empty. The pinned config uses
`prompt_lookup_min = 1` and `prompt_lookup_max = 3`, the values of the
example on the vLLM page
[`docs/features/speculative_decoding/acceptance_metrics.md`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/docs/features/speculative_decoding/acceptance_metrics.md).
The tests keep the cases of
[`tests/v1/spec_decode/test_ngram.py`](https://github.com/vllm-project/vllm/blob/155488d853a0bc42df227dbfc74005b3fd488e94/tests/v1/spec_decode/test_ngram.py).
The verifier rebuilds every n-gram draft with a direct search of its own.

## A worked example from a real run

The recorded report of the test suite holds a real run of this host. The
last section describes that run. Its request `r002` has a repetitive prompt
of 46 tokens: the unit 49, 332, 456 and 241, again and again. The target
returns 322, 141, 101 and 322 as its first 4 tokens. The fourth step of the
n-gram side at k = 4 runs as follows:

1. The context ends with 141, 101 and 322. The 3-gram and the 2-gram of that
   suffix occur nowhere earlier. The 1-gram 322 occurs once earlier, as the
   first output token.
2. The drafter proposes the 3 tokens after that 322: 141, 101 and 322. It
   proposes 3 tokens, not 4, because the context ends after them.
3. The target runs 322, 141, 101 and 322 in one pass at positions 49 to 52.
4. The target token after 322 is 141, so the first draft passes. The target
   token after 141 is 429, not 101, so the second draft fails.
5. The step returns 141 and 429: two tokens for one target pass. The target
   cache keeps the rows of 322 and 141. The rows of 101 and 322 are stale,
   and the next pass writes over them.

The prompt did not give this draft. The draft came from the output of the
target, which returned 322 a second time. The vLLM metric for this step is
an acceptance length of 2: one accepted draft and the target token.

## The workload

The mix holds 16 requests. Request `i` is repetitive when `i` is even, and
distinct when `i` is odd:

- A repetitive prompt repeats one unit of 2 to 6 distinct tokens, as a log
  line or a template repeats.
- A distinct prompt holds distinct tokens only, so no n-gram repeats inside
  it.

Each prompt has 24 to 48 tokens, and each output has 32 to 64 tokens. A
SHA-256 draw over the seed, the request index and a field name fixes each
length and each token. The mix has 582 prompt tokens and 737 output tokens.
Every request generates its declared number of tokens.

### What the seeded models mean for the acceptance rate

Each model is a seeded draw of untrained weights. That has three effects on
the acceptance rate:

1. The draft model learned nothing from the target. So a draft passes only by
   chance. In the pinned run, the draft model accepted 1 of 1,392
   drafts at k = 2.
2. The target never learned to copy its context. So it does not continue the
   pattern of a repetitive prompt. In the pinned run at k = 4, 23
   verify steps drafted from the prompt, and none of their drafts passed.
3. Every accepted n-gram draft came from a repeat in the output of the
   target. The untrained target often returns a token that it returned
   before, and prompt lookup finds those repeats.

These acceptance rates say nothing about a trained draft model or about real
text. A trained draft model learns to predict its target. A trained target
often copies text from its prompt, and prompt lookup gains from that. This
lab cannot show either effect.

## How the run times each side

A side is one device and one way to decode: plain decoding, the draft model
at one `k`, or n-gram at one `k`. So each device has 7 sides. Each side runs
one untimed warmup pass first. Then repeat `r` of 7 visits the 14 sides in an
order shifted by `r`, the rotation rule of the Day 73 to 75 timing labs. The
CPU uses one thread.

The clock reads `time.perf_counter_ns()` at the start of each request, after
its first token reaches the host, after each draft phase and after each
verify phase. `Tensor.tolist()` copies the tokens to host memory, and it
waits for the device. For a request with `n` output tokens:

- TTFT is the time from the start to the first token. With the draft model,
  it includes the prefill of the draft model.
- The draft time and the verify time sum those phases over every step of the
  request.
- TPOT is `(draft time + verify time) // (n - 1)`, the mean time of each
  token after the first, as `vllm bench serve` computes it.
- The end-to-end latency is TTFT + draft time + verify time.

Each side pools the 112 requests of its 7 timed passes. The statistics are
nearest-rank values without interpolation. The median is p50, and the IQR is
p75 - p25. The report keeps every raw time, so the verifier computes every
statistic again.

## The pinned run

The pinned run started on 2026-12-05 at 17:39 IST under the shared timing
lock. It ran the lab code of the commit "Split each speedup at the median
pass and pin a new recorded report". It used torch 2.15.0 and Python 3.11.14 on
macOS 27.2.1 (arm64), on an Apple M3 Pro with 11 CPU cores. The `uptime`
command printed load averages of 2.82, 3.14 and 3.06 before the run, and
2.80, 3.12 and 3.06 after it. Other jobs made that load. The run took
128.3 s of its 480 s budget. It compared the tokens of 112 passes with
plain greedy decoding, with no mismatch.
Its report has the SHA-256
`99f2342c0f56b9d1bc7cce191bb94bf032160e9ce5892e7e21a76bf245f46460`.
The 152,184-byte report stays outside the repository. `verify` passed on it,
also with torch blocked.

### Acceptance

The traces of the MPS sides equal those of the CPU sides, so one table holds
both devices. A verify step is a step with one or more drafts. The mean
acceptance length counts the accepted drafts and the target token of each
verify step, as vLLM does.

| Side | Steps | Verify steps | Drafted | Accepted | Acceptance rate | Mean acceptance length | Tokens per step |
|---|---|---|---|---|---|---|---|
| `cpu-draft-model-k2` | 720 | 704 | 1392 | 1 | 0.0007 | 1.0014 | 1.0014 |
| `cpu-draft-model-k4` | 720 | 704 | 2720 | 1 | 0.0004 | 1.0014 | 1.0014 |
| `cpu-draft-model-k8` | 720 | 704 | 5184 | 1 | 0.0002 | 1.0014 | 1.0014 |
| `cpu-ngram-k2` | 603 | 327 | 623 | 118 | 0.1894 | 1.3609 | 1.1957 |
| `cpu-ngram-k4` | 592 | 315 | 1093 | 129 | 0.1180 | 1.4095 | 1.2179 |
| `cpu-ngram-k8` | 590 | 313 | 1830 | 131 | 0.0716 | 1.4185 | 1.2220 |

A step has no draft in two cases. In the first case, the last token is new,
so the n-gram drafter finds no match. In the second case, the request needs
only one more token, so `d` is 0. In the pinned run at k = 4, 265 steps had
a new last token, and 12 steps had one token left. So only 315 of the 592
n-gram steps at k = 4 are verify steps.

The acceptance rate of the n-gram drafter falls as `k` grows. The tokens
after the first failed draft count as drafted tokens too, but they can never
pass.

The next table counts where each n-gram draft starts: in the prompt or in
the output.

| k | Request kind | Drafts from | Verify steps | Drafted | Accepted |
|---|---|---|---|---|---|
| 2 | repetitive | prompt | 1 | 2 | 0 |
| 2 | repetitive | output | 177 | 333 | 97 |
| 2 | distinct | prompt | 22 | 42 | 0 |
| 2 | distinct | output | 127 | 246 | 21 |
| 4 | repetitive | prompt | 1 | 4 | 0 |
| 4 | repetitive | output | 165 | 565 | 108 |
| 4 | distinct | prompt | 22 | 82 | 0 |
| 4 | distinct | output | 127 | 442 | 21 |
| 8 | repetitive | prompt | 1 | 8 | 0 |
| 8 | repetitive | output | 163 | 925 | 110 |
| 8 | distinct | prompt | 22 | 162 | 0 |
| 8 | distinct | output | 127 | 735 | 21 |

On repetitive requests at k = 2, 97 of 335 drafts passed. On distinct
requests, 21 of 288 drafts passed. Every one of those drafts started in the
output. This suggests that the target repeats its own output more often
after a repetitive prompt.

### Latency

All times in the next two tables are in milliseconds.

CPU, one thread. Load averages 3.25, 3.23 and 3.09 before the first timed pass,
and 2.80, 3.12 and 3.06 after the last timed pass.

| Side | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| `cpu-plain` | 1.226 | 1.408 | 0.267 | 0.324 | 0.332 | 0.006 | 16.653 | 20.051 | 6.438 |
| `cpu-draft-model-k2` | 1.380 | 1.546 | 0.292 | 0.894 | 0.928 | 0.013 | 44.154 | 53.571 | 18.859 |
| `cpu-draft-model-k4` | 1.373 | 1.544 | 0.289 | 1.032 | 1.051 | 0.015 | 49.695 | 61.594 | 19.518 |
| `cpu-draft-model-k8` | 1.365 | 1.537 | 0.312 | 1.322 | 1.349 | 0.036 | 64.833 | 78.818 | 26.845 |
| `cpu-ngram-k2` | 1.217 | 1.358 | 0.266 | 0.481 | 0.532 | 0.117 | 21.715 | 30.690 | 12.639 |
| `cpu-ngram-k4` | 1.222 | 1.366 | 0.285 | 0.470 | 0.534 | 0.125 | 20.469 | 30.551 | 12.404 |
| `cpu-ngram-k8` | 1.218 | 1.391 | 0.280 | 0.493 | 0.563 | 0.131 | 21.223 | 32.193 | 13.670 |

MPS on the Apple GPU. Load averages 3.23, 3.22 and 3.09 before the first timed
pass, and 2.80, 3.12 and 3.06 after the last timed pass.

| Side | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| `mps-plain` | 4.237 | 5.019 | 0.630 | 1.185 | 1.344 | 0.032 | 62.117 | 74.265 | 27.436 |
| `mps-draft-model-k2` | 7.071 | 8.099 | 0.842 | 2.431 | 2.658 | 0.167 | 127.056 | 145.979 | 50.745 |
| `mps-draft-model-k4` | 6.920 | 8.329 | 0.844 | 3.031 | 3.301 | 0.142 | 151.301 | 181.930 | 57.902 |
| `mps-draft-model-k8` | 6.814 | 7.894 | 0.762 | 4.078 | 4.434 | 0.186 | 197.934 | 240.835 | 79.386 |
| `mps-ngram-k2` | 4.181 | 5.183 | 0.610 | 1.251 | 1.445 | 0.160 | 59.068 | 81.338 | 28.103 |
| `mps-ngram-k4` | 4.165 | 4.980 | 0.555 | 1.284 | 1.503 | 0.291 | 60.393 | 85.919 | 28.064 |
| `mps-ngram-k8` | 4.090 | 4.894 | 0.551 | 1.483 | 1.651 | 0.311 | 67.993 | 94.728 | 35.193 |

The draft model adds its prefill to the TTFT. At k = 2, the TTFT median
grows from 1.226 to 1.380 ms on the CPU. On MPS, it grows from 4.237 to 7.071
ms. The n-gram drafter has no prefill, so its TTFT stays near the plain TTFT.

## Why each side is faster or slower

The speedup of a side is the median decode time of plain decoding over the
median decode time of the side, on the same device. The decode time of a
pass is the time after the first tokens: the draft and verify phases of all
16 requests. The parts come from the median pass of each side, so one slow
pass cannot move them:

- The tokens per step are the output tokens after the first, over the steps
  of the side.
- The draft cost and the verify cost of a step are in plain steps. One plain
  step is the decode time of the median plain pass over its 721 steps.
- The step cost is the draft cost plus the verify cost.

Then the speedup is the tokens per step over the step cost, exactly.

The lab chose the median pass for the parts after it saw an earlier run of
the pinned config. That run started on 2026-12-05 at 17:30 IST with the lab
code before this choice. The `uptime` command printed load averages of
2.81, 3.03 and 2.91 before it, and 4.29, 3.50 and 3.11 after it. It pooled
the parts over all 7 timed passes of each side.
Two of its `mps-plain` passes took 1,353 and 1,450 ms to decode, against
910 ms for the median pass. These two passes made the pooled plain step on
MPS longer. So the pooled parts of `mps-ngram-k2` gave a speedup of 1.1473,
but its median speedup was 1.0034. After that run, the parts moved to the
median pass. Then the lab made the recorded report of the test suite and
the pinned run again. The report of the earlier run has the SHA-256
`9a092192f7d5c14af634213290a04c6e0e6c572a4b6febbe9db9dbc1896b2b55` and
stays outside the repository.

| Side | Tokens per step | Draft cost | Verify cost | Step cost | Speedup | End-to-end speedup |
|---|---|---|---|---|---|---|
| `cpu-draft-model-k2` | 1.0014 | 0.4491 | 2.3256 | 2.7747 | 0.3609 | 0.3782 |
| `cpu-draft-model-k4` | 1.0014 | 0.8279 | 2.3690 | 3.1969 | 0.3132 | 0.3297 |
| `cpu-draft-model-k8` | 1.0014 | 1.5347 | 2.5443 | 4.0790 | 0.2455 | 0.2600 |
| `cpu-ngram-k2` | 1.1957 | 0.0112 | 1.7002 | 1.7114 | 0.6987 | 0.7166 |
| `cpu-ngram-k4` | 1.2179 | 0.0113 | 1.7132 | 1.7244 | 0.7063 | 0.7241 |
| `cpu-ngram-k8` | 1.2220 | 0.0116 | 1.7946 | 1.8062 | 0.6766 | 0.6950 |
| `mps-draft-model-k2` | 1.0014 | 0.6945 | 1.3547 | 2.0492 | 0.4887 | 0.4978 |
| `mps-draft-model-k4` | 1.0014 | 1.0117 | 1.5087 | 2.5204 | 0.3973 | 0.4102 |
| `mps-draft-model-k8` | 1.0014 | 1.6382 | 1.7716 | 3.4099 | 0.2937 | 0.3065 |
| `mps-ngram-k2` | 1.1957 | 0.0036 | 1.1893 | 1.1929 | 1.0023 | 1.0043 |
| `mps-ngram-k4` | 1.2179 | 0.0036 | 1.2500 | 1.2536 | 0.9715 | 0.9765 |
| `mps-ngram-k8` | 1.2220 | 0.0037 | 1.4369 | 1.4406 | 0.8483 | 0.8620 |

The table shows three facts:

1. The draft model returns 1.0014 tokens per step, because only 1 of its
   1,392 drafts at k = 2 passed. Each step still pays for its drafts and
   its verify pass. So the draft model is the slowest side at each `k` on
   both devices.
2. On the CPU, a verify pass costs much more than a plain step.
   `cpu-draft-model-k2` drafts 2 tokens in 688 of its 720 steps, and its
   verify phase costs 2.3256 plain steps for each step on average. So the
   n-gram drafter, at about 1.2 tokens per step, runs at 0.6766 to 0.7063
   of the plain speed.
3. On MPS, the same verify phase costs 1.3547 plain steps on average. A
   step of `mps-ngram-k2` costs only 1.1929 plain steps, because 276 of its
   603 steps have no draft. Its 1.1957 tokens per step pay for that cost,
   so its speedup is 1.0023. That is break-even, not a gain.

The speedup of `mps-ngram-k2` is inside the spread of the timed passes. From
p25 to p75, the decode time of a pass was 871.213 to 881.581 ms for
`mps-plain` and 868.596 to 880.471 ms for `mps-ngram-k2`. The two ranges
overlap, and the medians of 873.009 and 870.984 ms differ by 0.23%. Also,
the TPOT median of `mps-ngram-k2` is 1.251 ms, above the 1.185 ms of
`mps-plain`.

A later run of the pinned config started on 2026-12-05 at 18:13 IST under
the timing lock. It ran the same lab code as the pinned run. The
`uptime` command printed load averages of 2.15, 1.98 and 2.30 before it,
and 2.73, 2.29 and 2.36 after it. Its report has the SHA-256
`4f52235f63f97d8f7ba02e99404195b240b1d32e2e7a64f599dec0a3cca7ba39` and
stays outside the repository. Its tokens and traces equal those of the
pinned run.

The later run had a CPU plain TPOT median of 0.443 ms, against 0.324 ms in
the pinned run. Its speedup of `mps-ngram-k2` was 0.9812, and each other
speedup was lower than in the pinned run too. So no side is clearly faster
than plain decoding on this host.

At k = 8 on MPS, the n-gram step cost grows to 1.4406 plain steps, but the
tokens per step grow only to 1.2220. So the speedup falls to 0.8483.

On both devices, a pass of many tokens costs less per token than plain
decoding. The verify pass of `mps-draft-model-k8` runs 8.2 tokens on
average, for 1.7716 plain steps on average. On the CPU, the same verify
phase costs 2.5443 plain steps. The gain needs drafts that pass, and here
too few drafts pass.

The vLLM page on speculative decoding says that it reduces inter-token
latency "under medium-to-low QPS (queries per second), memory-bound
workloads". On a GPU server, memory often limits a decode step of a large
model. The step reads every weight once, so more tokens in one step add
little time. That is the premise of "nearly free latency". This lab cannot
measure that premise, and the verify cost of this host is far from it.

## The model: what the draft model would need

The model rows apply `inference_speculative.SpeculativePlan` to the
draft-model sides. The plan assumes `k` drafts in every step and an
independent acceptance at a rate `p`. It returns `1 + p + ... + p^k` tokens
for each step. Its textbook speedup also assumes that a verify pass costs
one plain step. The break-even acceptance is the smallest `p`, on a grid of
1/1000, at which those tokens reach the measured step cost.

| Side | Acceptance rate | Draft cost per token | Textbook speedup | Measured step cost | Measured speedup | Break-even acceptance |
|---|---|---|---|---|---|---|
| `cpu-draft-model-k2` | 0.0007 | 0.2323 | 0.6833 | 2.7747 | 0.3609 | 0.923 |
| `cpu-draft-model-k4` | 0.0004 | 0.2192 | 0.5331 | 3.1969 | 0.3132 | 0.775 |
| `cpu-draft-model-k8` | 0.0002 | 0.2131 | 0.3697 | 4.0790 | 0.2455 | 0.782 |
| `mps-draft-model-k2` | 0.0007 | 0.3592 | 0.5823 | 2.0492 | 0.4887 | 0.640 |
| `mps-draft-model-k4` | 0.0004 | 0.2678 | 0.4830 | 2.5204 | 0.3973 | 0.649 |
| `mps-draft-model-k8` | 0.0002 | 0.2275 | 0.3546 | 3.4099 | 0.2937 | 0.723 |

The draft model holds 3.6% of the parameters of the target. Yet one of its
tokens costs 0.2131 to 0.3592 plain steps. This suggests a fixed cost for
each forward pass that does not shrink with the model. At the measured
costs, the draft model needs an independent acceptance of 0.640 at k = 2 on
MPS to match plain decoding. On the CPU, it needs 0.923. Its textbook
speedup is below 1 too, because it accepts almost no draft.

These rows are a model with measured inputs, not a measurement. A real
acceptance is often not independent from token to token.

## The boundary

The lab ran small, seeded, untrained models in one Python process on this
host. It ran no vLLM, no GPU server, no CUDA and no NVIDIA GPU. The MPS
numbers come from PyTorch on the Apple GPU of this host, with one request at
a time. The CPU numbers come from one thread. So no number here predicts the
speedup of vLLM on a GPU server, or on any other host.

Ajay must still watch both talks. Ajay must still enable speculative
decoding in a real vLLM server, for example with a draft model or the
`ngram` method. Ajay must still measure the latency on his own workload.

## The recorded report of the test suite

`tests/test_spec_decode_recorded.py` keeps one canonical report of this host,
byte for byte. It comes from a run at 17:37 IST on 2026-12-05 under the
timing lock. The `uptime` command printed load averages of 3.51, 3.29 and 3.10
before the run and 3.39, 3.27 and 3.09 after it. The run used the two pinned
models and the first 4 prompts of the pinned mix. The outputs had 12 to 20
tokens, and k was 2 and 4. It ran on the CPU and on MPS, with one warmup and
three timed passes of each side.

The tests verify that report on any host, also without torch or MPS. No test
depends on the platform name or the macOS version of the host. The tests
also compare the worked example of this guide with that report.
