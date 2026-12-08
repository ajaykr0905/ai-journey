# Load test of the local serving path: the measured half of Day 87

Day 87 of the curriculum follows two vLLM Office Hours sessions. The first
is "Disaggregated Prefill and KV Cache Storage in vLLM". The second is
"Advanced Techniques for Maximizing vLLM Performance". The tracker note is
"KV cache lifecycle, disaggregated prefill/decode, prefix caching." The
hands-on task is "Load-test your vLLM server. Record TTFT, tokens/sec, and
cost per million tokens at 3 batch sizes." The plan date was 2026-11-30. The
lab code dates from 2026-12-04.

This host has no vLLM, no CUDA and no NVIDIA GPU. So the lab measures the
serving path of this repository, and it models the rest:

1. It serves a seeded, untrained decoder of 3,454,464 parameters with a
   batched decode loop and a slot KV cache, in one Python process.
2. It sends 64 seeded requests in a closed loop at batch sizes 1, 4 and 16,
   on the CPU and on the Apple GPU.
3. It records the TTFT, the time per output token, the end-to-end latency
   and the output throughput, with medians, p90 and IQR.
4. It divides two declared Azure prices by the tokens per hour of this host.
5. It seals one report, and an independent verifier checks the report.

Each time in this guide is a measurement of this host at the stated load
averages. No number here is a vLLM, CUDA, NVIDIA or cloud number. Each price
is a declared input, and this host is not the priced instance.

Ajay must still watch the two Office Hours sessions. Ajay must still
load-test a real vLLM server on a GPU host. This guide does not summarize the
sessions, and it does not replace them.

## Commands

```bash
python -m ai_journey.serve_load_cli run --config config/day-87-serve-load.json --output /tmp/day-87-serve-load.json --require-mps
python -m ai_journey.serve_load_cli verify --report /tmp/day-87-serve-load.json --config config/day-87-serve-load.json
```

From a source checkout, put `PYTHONPATH=src` in front of each command. The
parser uses the program name `ai-journey-serve-load`. An installed wheel
gives the same commands under that name. `verify` never imports torch and
never calls `os.getloadavg`, so it runs on any host with NumPy.

`run` always runs the CPU. It also runs MPS when the config lists `mps` and
torch reports MPS. Without `--require-mps`, a host without MPS runs the CPU
sides only, and the report names the reason for the skipped device.

The exit codes are:

- 0: the command succeeded.
- 1: the command read a report, but the report failed verification.
- 2: a usage error, an unreadable or invalid input, or a refused output. A
  run that failed a token check, the reference lead check or its budget also
  gives 2. So does a run whose own report failed verification. In each case,
  `run` writes no report.
- 3: this host cannot run torch, or the run requires MPS and MPS cannot run.
  So `run` stopped before it wrote anything.
- 130: a SIGINT stopped the command. `run` wrote no report.

`run` prints one line for each side and for each cost row. Its last line
starts with `serve_load_measurement=` and the SHA-256 of the report. A report
from a stand-in runner or clock prints `serve_load_synthetic_timing=`
instead.

## What the lab serves

The KV path of this repository is `transformer_cache.generate_cached`. It
decodes a batch of prompts of one length. It also hashes every weight twice
in each decode step, because it binds its cache to the model. A load test
needs prompts of many lengths in one batch. Requests must also join and leave
the batch between steps.

So `ai_journey.serve_load_engine` adds a thin loop of its own. It uses the
modules of the same `transformer_lab.DecoderLanguageModel`, and it changes no
old module. The KV cache of the loop has this lifecycle:

1. The engine allocates `B` slots of 112 tokens for each layer, once.
2. A prefill runs the prompts that a tick admits, right-padded to the longest
   prompt. It writes their keys and values into their slots. The causal mask
   keeps each pad after the real tokens, so no real token sees a pad.
3. A decode step runs all `B` slots, one token each. It writes each new key
   and value at the position of its slot, and it masks every later key. A
   free slot computes a row that nothing reads.
4. When a request returns its last token, its slot is free for the next
   request.

The next token is the argmax of the logits. The model is a seeded draw, with
4 layers, 8 heads, 256 channels, a vocabulary of 512 and a context of 128. Its
tokens are not text, so the test times the shapes of the work only.

The reference of each run is `generate_cached` with `top_k=1`, one request at
a time on the CPU. Each warmup and timed pass must return every output equal
to the reference token for token, or the run stops without a report. The
report also keeps the smallest lead of a reference token over the largest
other logit, from one full forward pass. If that lead is not above zero, the
run stops before its first pass, without a report. In the pinned run, that
lead is 3.49e-05. So a token can change only after a numeric change of at
least that size.

## How the load runs

The client keeps `B` requests in flight. The first `B` requests start at
once. Each later request starts when an earlier one returns its last token,
and the next tick admits it. Every request generates its declared number of
tokens. The vLLM benchmark client has the same two controls: `--max-concurrency`
and `--ignore-eos` in `vllm/benchmarks/serve.py` at vLLM commit
[d7964f9](https://github.com/vllm-project/vllm/blob/d7964f956acf9e871cd763fcac22d269647f820f/vllm/benchmarks/serve.py),
read on 2026-12-04.

The mix holds 64 requests. Each prompt has 8 to 64 tokens, and each output
has 8 to 48 tokens. A SHA-256 draw over the seed, the request index and a
field name fixes each length and each prompt token. The mix has 2,320 prompt
tokens and 1,976 output tokens. The schedule follows the tick rules of the
Day 61 scheduler, `inference_batching.simulate_continuous_batching`.

One tick does three things:

1. It runs one decode step for the requests that were running before the
   tick.
2. It runs one prefill for the requests that the tick admits.
3. It copies the new tokens to host memory with `Tensor.tolist()`, which
   waits for the device. Then the clock reads `time.perf_counter_ns()`.

The clock also reads once at the start of each pass. Each time of a request
is the end of one tick of its pass, counted from that start. With `E[t]` the
end of tick `t` and `E[-1] = 0`, a request that starts in tick `a`, ends in
tick `c` and has `n` output tokens has these metrics:

- TTFT is `E[a] - E[a - 1]`, the duration of its admission tick.
- TPOT is `(E[c] - E[a]) // (n - 1)`, the mean time of each token after the
  first. The vLLM client computes `(latency - ttft) / (output_len - 1)` in
  the same file, which is the same quantity.
- The end-to-end latency is `E[c] - E[a - 1]`.
- The output throughput of a pass is 1,976 tokens over the sum of its ticks.

Each side is one device and one batch size. Each side runs one untimed
warmup pass first. Then repeat `r` of 7 visits the six sides in an order
shifted by `r`, the rotation rule of the Day 73 to 75 timing labs. The CPU
uses one thread. A probe on 2026-12-04 at 01:05 IST timed 48 requests with
1, 2, 4 and 8 threads. One thread gave the most tokens per second at batch
sizes 1 and 16: 2,793 and 7,748, against 2,019 and 5,998 with 8 threads.
The `uptime` command printed load averages of 3.83, 5.15 and 4.52 before
that probe.

The statistics are nearest-rank values without interpolation. The median is
p50, and the IQR is p75 - p25. Each side pools the 448 requests of its 7
timed passes. The throughput of a side is 1,976 tokens over the median wall
time of its passes. The report keeps every raw tick duration, so the
verifier computes every statistic again.

## The pinned run

The pinned run started on 2026-12-04 at 02:50 IST at commit `f456515e`, under
the shared timing lock. It used torch 2.15.0 and Python 3.11.14 on macOS
27.2.1 (arm64), on an Apple M3 Pro with 11 CPU cores. The `uptime` command
printed load averages of 4.74, 4.77 and 4.39 before the run, and 4.54, 4.72
and 4.40 after it. Other jobs made that load. The run took 79.1 s of its
600 s budget, and it checked 48 passes with no mismatch. Its report has the
SHA-256 `85ca1c6b0b0d5978c56ead1ef0bc72e89c38844c40f418e775bfd396a0b8f5e6`.
The 320,743-byte report stays outside the repository. `verify` passed on it,
also with torch blocked.

Commit `f456515e` is a commit of the local lab branch. Main and GitHub do
not hold it. On main, commit `89dd5849` from pull request #120 has the same
subject and author time. It makes the same change as `f456515e`, but on a
later base, so its tree is different. The load-test modules, each module
that they import, the config and the load-test tests are the same in both
commits.

All times in the next two tables are in milliseconds.

CPU, one thread. Load averages 5.18, 4.85 and 4.43 before the first timed
pass, and 4.59, 4.73 and 4.40 after the last timed pass.

| Batch size | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.285 | 1.679 | 0.574 | 0.338 | 0.420 | 0.036 | 12.297 | 17.334 | 6.934 |
| 4 | 2.078 | 2.551 | 0.597 | 0.889 | 0.996 | 0.092 | 29.194 | 41.909 | 17.379 |
| 16 | 2.929 | 20.553 | 2.166 | 1.719 | 1.953 | 0.279 | 57.232 | 89.166 | 34.850 |

MPS on the Apple GPU. Load averages 5.18, 4.85 and 4.43 before the first
timed pass, and 4.54, 4.72 and 4.40 after the last timed pass.

| Batch size | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.603 | 8.200 | 1.246 | 1.438 | 2.047 | 0.221 | 54.007 | 79.788 | 31.258 |
| 4 | 8.159 | 11.335 | 1.796 | 2.624 | 3.814 | 0.830 | 91.430 | 138.889 | 52.832 |
| 16 | 10.496 | 14.840 | 3.180 | 5.214 | 7.702 | 2.886 | 164.053 | 297.355 | 118.493 |

The throughput of each side, from the median wall time of its 7 timed
passes. The last column uses the p75 and the p25 wall time.

| Side | Output tokens per tick | Wall median (ms) | Wall IQR (ms) | Output tokens/s | Slower and faster quarter |
|---|---|---|---|---|---|
| `cpu-batch-1` | 1.00 | 755.239 | 136.791 | 2616.4 | 2293.2 to 2726.0 |
| `cpu-batch-4` | 3.84 | 472.843 | 23.248 | 4179.0 | 4070.6 to 4275.4 |
| `cpu-batch-16` | 13.09 | 263.422 | 11.205 | 7501.3 | 7355.6 to 7675.8 |
| `mps-batch-1` | 1.00 | 3376.954 | 99.688 | 585.1 | 574.0 to 591.1 |
| `mps-batch-4` | 3.84 | 1454.513 | 175.753 | 1358.5 | 1231.2 to 1382.6 |
| `mps-batch-16` | 13.09 | 779.205 | 138.776 | 2535.9 | 2365.8 to 2837.2 |

## Why throughput grows with the batch size

The report also gives the median duration of each kind of tick. A decode
tick runs a decode step only. A prefill tick runs a prefill only. A mixed
tick runs both.

| Side | Decode tick median (ms) | Mixed tick median (ms) | Prefill tick median (ms) | Ticks per pass: decode, mixed, prefill |
|---|---|---|---|---|
| `cpu-batch-1` | 0.333 | none | 1.285 | 1912, 0, 64 |
| `cpu-batch-4` | 0.754 | 2.041 | 5.258 | 455, 59, 1 |
| `cpu-batch-16` | 1.226 | 2.636 | 20.190 | 111, 39, 1 |
| `mps-batch-1` | 1.355 | none | 6.603 | 1912, 0, 64 |
| `mps-batch-4` | 1.876 | 8.182 | 7.455 | 455, 59, 1 |
| `mps-batch-16` | 2.672 | 10.224 | 10.830 | 111, 39, 1 |

On the CPU, a tick at batch size 16 returns 13.09 tokens on average, 13.09
times the tokens of a tick at batch size 1. Its decode tick takes 1.226 ms,
only 3.68 times the 0.333 ms at batch size 1. So the output throughput grows
from 2616.4 to 7501.3 tokens/s, 2.87 times. The mixed ticks and the first
prefill take the rest of the wall time.

On MPS, the decode tick grows from 1.355 ms to 2.672 ms, 1.97 times, for the
same 13.09 times more tokens. So the throughput grows from 585.1 to 2535.9
tokens/s, 4.33 times. On both devices, a part of the step time does not grow
with the batch, so a larger batch shares that part between more rows. This
run does not time that part apart. The dispatch of each kernel and the copy
to host memory may be in it.

The Day 61 helpers give the same direction as a model. All rows of a decode
step share one read of the weights. So with every slot busy, the weight bytes
for each output token fall from 13,817,856 at batch size 1 to 863,616 at batch
size 16. These model rows describe the engine, not a measurement:

| Batch size | Weight bytes per output token | Decode FLOPs per byte | KV bytes allocated | Mean share of KV entries in use | Peak KV entries in use |
|---|---|---|---|---|---|
| 1 | 13,817,856 | 0.500 | 917,504 | 0.483 | 109 |
| 4 | 3,454,464 | 1.685 | 3,670,016 | 0.463 | 323 |
| 16 | 863,616 | 4.137 | 14,680,064 | 0.395 | 1,058 |

The measured throughput grows less than the tokens per tick. So the decode
step time also grows with each row on this host. The shared read of the
weights does not set the step time alone. The CPU beat MPS at each batch size
in this run, by 4.47 times at batch size 1 and 2.96 times at batch size 16.
With a model of this size, these numbers show the step costs of this loop,
not the peak rate of either device.

The static slots also hold space that no request uses. At batch size 16, the
requests use 0.395 of the allocated KV entries on average. A paged KV cache
allocates memory in blocks as a request grows. This lab does not build or
measure one.

## Why TTFT changes with the batch size

TTFT is the duration of the admission tick. At batch size 1, each request
starts in a prefill tick. So the TTFT median equals the prefill tick median:
1.285 ms on the CPU and 6.603 ms on MPS.

At batch sizes 4 and 16, most requests start in a mixed tick. That tick also
runs a decode step for every running request. So the CPU TTFT median grows
from 1.285 ms at batch size 1 to 2.078 ms and 2.929 ms at batch sizes 4
and 16. These values are close to the mixed tick medians of 2.041 ms and
2.636 ms.

The first `B` requests of each pass start together in one prefill tick. At
batch size 16, that tick runs 16 prompts and takes 20.190 ms on the CPU. These
16 requests are 25% of the mix. So the CPU TTFT p90 at batch size 16 is
20.553 ms, while its median is 2.929 ms.

The TPOT median also grows with the batch size: 0.338, 0.889 and 1.719 ms on
the CPU. Two causes make it longer. First, a decode tick runs one row for each
slot. Its median grows from 0.333 ms to 0.754 ms and 1.226 ms on the CPU.
Second, a mixed tick also runs a prefill, so a running request waits longer
for its next token.

Batch size 1 has no mixed ticks, and its TPOT median is only 0.005 ms above
its decode tick median. At batch sizes 4 and 16, the gap is 0.135 ms and
0.493 ms.

The vLLM page
[Disaggregated Prefilling (experimental)](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
describes the second cause. On 2026-12-04, it stated: "Without disaggregated
prefilling, vLLM may insert some prefill jobs during the decoding of one
request. This results in higher tail latency." This lab runs no
disaggregated prefill.

On MPS, a tick with a prefill costs more than on the CPU. The one exception is
the prefill tick at batch size 16, which runs the first 16 prompts together.
Two probes on 2026-12-04 at 01:40 IST point to the prompt length. The
`uptime` command printed load averages of 3.40, 4.84 and 5.58 before the
first probe, and 3.14, 4.60 and 5.46 before the second probe. The second
probe gave these medians:

- 57 MPS prefill calls with 57 different prompt lengths took 5.165 ms in
  their second cycle and 6.152 ms in their third.
- 57 MPS prefill calls with one prompt length took 2.928 ms.
- On the CPU, the second cycle took 1.342 ms, and one prompt length took
  0.977 ms.

The first probe used 5 prompt lengths. On MPS, each new length took 5.498 to
361.604 ms in its first call. A second call of each length took 1.931 to
2.044 ms, against a median of 2.159 ms for one fixed length. So on MPS, one
earlier call of a prompt length made the next call fast with 5 lengths, but
not with 57 lengths. The two probes also used engines of 16 and 1 slots, and
they did not find the cause.

Prompts padded to a few fixed lengths may help on MPS. This lab did not test
that.

## The cost arithmetic

The cost of one million output tokens is the hourly price over the tokens of
one hour, in millions:

```text
tokens_per_hour = output_tokens * 3600 * 10**9 / wall_ns
usd_per_million = usd_per_hour * wall_ns * 10**6 / (output_tokens * 3600 * 10**9)
```

The code multiplies exact fractions and rounds once, with the median wall
time of each side. The two prices are declared inputs from the Azure Retail
Prices API, read on 2026-12-04. Each is the `retailPrice` of the
`Consumption` row that is not Spot or Low Priority. Each row is in the
`eastus` region, in USD for `1 Hour`:

| Instance | Declared USD per hour | vCPUs | GPUs | Price source |
|---|---|---|---|---|
| `Standard_NC24ads_A100_v4`, Linux | 3.673 | 24 | 1 NVIDIA A100 PCIe 80GB | [API response](https://prices.azure.com/api/retail/prices?$filter=armSkuName%20eq%20%27Standard_NC24ads_A100_v4%27%20and%20armRegionName%20eq%20%27eastus%27) |
| `Standard_D16ps_v6`, Azure Cobalt 100 Arm64 | 0.562 | 16 | 0 | [API response](https://prices.azure.com/api/retail/prices?$filter=armSkuName%20eq%20%27Standard_D16ps_v6%27%20and%20armRegionName%20eq%20%27eastus%27) |

The [Azure Retail Prices REST API overview](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices)
defines `retailPrice` as "Microsoft Retail Prices without discount". The
vCPU and GPU counts come from the
[NC_A100_v4 size page](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nca100v4-series)
and the
[Dpsv6 size page](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dpsv6-series).

This host is not either instance. So each row below applies a declared price
to the throughput of this host. It shows the arithmetic, not the cost of a
token on that instance. An A100 instance that serves this model with vLLM
can have a very different throughput, and this lab did not measure one.

| Side | Output tokens per hour | USD per million output tokens at 3.673 USD/h | USD per million output tokens at 0.562 USD/h |
|---|---|---|---|
| `cpu-batch-1` | 9,419,011 | 0.3900 | 0.0597 |
| `cpu-batch-4` | 15,044,318 | 0.2441 | 0.0374 |
| `cpu-batch-16` | 27,004,574 | 0.1360 | 0.0208 |
| `mps-batch-1` | 2,106,514 | 1.7436 | 0.2668 |
| `mps-batch-4` | 4,890,711 | 0.7510 | 0.1149 |
| `mps-batch-16` | 9,129,310 | 0.4023 | 0.0616 |

At a fixed hourly price, the cost of a token falls as the throughput grows.
So in this run, batch size 16 gives the lowest cost on each device.

## The verifier and the recorded report

`ai_journey.serve_load_verify` never imports torch. It draws the mix again,
simulates the slots with its own heap, and computes every latency,
throughput, cost and model row again. Each section must equal its rebuild as
canonical JSON, so 1, 1.0 and true stay distinct.

The verifier cannot observe the run again. It checks the form of the raw
tick durations, the reference outputs, the model digest, the reference lead,
the environment and the load averages. It also requires a reference lead
above zero. The report names these fields in its `cannot_recompute` list. A
matching digest shows internal consistency. It cannot prove that a run made
the timings.

`tests/test_serve_load_recorded.py` holds a short real report from a run at
02:47 IST on 2026-12-04 under the timing lock. That run served a 2-layer model
of 30,592 parameters, 8 requests and batch sizes 1, 2 and 4, on the CPU and on
MPS. The `uptime` command printed load averages of 5.45, 4.43 and 4.19 before
the run. The tests run the verifier on that report without torch, so they
pass on a Linux host too. No test depends on the platform name or the macOS
version of the host. The MPS tests of the engine and the bench run only where
torch reports MPS.

The CI job `serve-load-contracts` runs the tests on a Linux runner with
CPU-only torch. Then the installed `run` serves one tiny mix on the CPU for
correctness only, and the installed `verify` checks that report and the
recorded report.

## The honest boundary

- The model is small and untrained, so its tokens are not text.
- One Python process runs the client and the engine. No HTTP server,
  tokenizer or detokenizer runs.
- The engine is a thin loop of this repository, not vLLM. It has no paged
  KV cache, no prefix cache, no chunked prefill and no disaggregated prefill.
- The engine decodes greedily, and every request runs to its declared length.
- A tick returns its tokens at the end of the tick. So each time has the
  resolution of one tick.
- The Apple GPU through MPS is not a datacenter GPU, and no CUDA ran.
- Other jobs shared the host, so each table holds for its load averages only.
- Each repeat starts at another side, but the sides keep one cyclic order. So
  in 6 of its 7 timed passes, each side runs right after the same side, for
  example `mps-batch-1` after `cpu-batch-16`. The order does not balance an
  effect of one pass on the next pass.

## What Ajay must still do

- Ajay must still watch "Disaggregated Prefill and KV Cache Storage in vLLM"
  and "Advanced Techniques for Maximizing vLLM Performance".
- Ajay must still start a real vLLM server on a GPU instance.
- Ajay must still run `vllm bench serve` against it at three values of
  `--max-concurrency`, and record the TTFT, the TPOT and the output tokens per
  second.
- Ajay must still compute the cost per million output tokens with the price
  of that instance and its measured throughput.

## Files

- `config/day-87-serve-load.json`: the model, the mix, the sweep and the
  declared prices.
- `src/ai_journey/serve_load_config.py`: the strict config loader.
- `src/ai_journey/serve_load_mix.py`: the seeded mix and the closed-loop
  schedule.
- `src/ai_journey/serve_load_engine.py`: the slot engine and the reference.
- `src/ai_journey/serve_load_bench.py`: the warmup, the rotation and the token
  checks.
- `src/ai_journey/serve_load_stats.py`: the metrics and the statistics.
- `src/ai_journey/serve_load_cost.py`: the cost arithmetic.
- `src/ai_journey/serve_load_model.py`: the KV and decode-work model.
- `src/ai_journey/serve_load_report.py`, `serve_load_verify.py`,
  `serve_load_io.py` and `serve_load_cli.py`: the sealed report, the verifier,
  the file input and output, and the command.
