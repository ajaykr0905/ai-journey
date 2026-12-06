# Prefix KV reuse with a radix tree: the measured half of Day 89

Day 89 of the curriculum follows two talks. The first is GPU MODE Lecture
35, "SGLang Performance Optimization". The second is the Ray Summit talk
"The Evolution of Multi-GPU Inference in vLLM". The tracker note is
"RadixAttention, scheduler design, and how SGLang differs from vLLM." The
hands-on task is "Benchmark vLLM vs SGLang on the same model and hardware.
Publish the comparison." The plan date was 2026-12-02. The lab code dates
from 2026-12-06.

This host has no vLLM, no SGLang, no CUDA and no NVIDIA GPU. So the lab
measures prefix KV reuse on the serving path of this repository:

1. It keeps the KV tensors of computed prefixes in a radix tree keyed by
   token ids.
2. On a hit, it copies the cached KV into the slot of the request, and it
   prefills only the uncached suffix.
3. It serves four seeded workloads in three modes at batch sizes 1, 4 and
   8, on the CPU and on the Apple GPU through MPS.
4. It compares every output with the output of a run with no reuse,
   token for token.
5. It seals one report, and an independent verifier recomputes the report
   on the CPU.

Each time in this guide is a measurement of this host at the stated load
averages. No number here is an SGLang, vLLM, CUDA, NVIDIA or cloud number.
The radix tree, the scheduler and the engine are code of this repository,
not code of either project.

Ajay must still watch the two talks. Ajay must still benchmark vLLM against
SGLang on the same model and on real GPU hardware, and publish that
comparison. This guide does not replace either task.

## Commands

```bash
python -m ai_journey.radix_serve_cli run --config config/day-89-radix-serve.json --output /tmp/day-89-radix-serve.json --require-mps
python -m ai_journey.radix_serve_cli verify --report /tmp/day-89-radix-serve.json --config config/day-89-radix-serve.json
```

From a source checkout, put `PYTHONPATH=src` in front of each command. The
parser uses the program name `ai-journey-radix-serve`. An install of the
package adds a console script of that name, and it runs the same commands.
`verify` never
imports torch and never calls `os.getloadavg`, so it runs on a host without
torch.

`run` always runs the CPU. It also runs MPS when the config lists `mps` and
torch reports MPS. Without `--require-mps`, a host without MPS runs the CPU
sides only, and the report names the reason for the skipped device.

The exit codes are:

- 0: the command succeeded.
- 1: the command read a report, but the report failed verification.
- 2: a usage error, an unreadable or invalid input, or a refused output. A
  run also gives 2 when a pass returns other tokens or leaves its plan. So
  does a run with a reference lead that is not above zero, or a run that
  passes its budget. A run whose own report failed verification also gives
  2. In each case, `run` writes no report.
- 3: this host cannot run torch or cannot read its load averages, or the
  run requires MPS and MPS cannot run. So `run` stopped before it wrote
  anything.
- 130: a SIGINT stopped the command. `run` wrote no report.

`run` prints one line for each side and for each fit. Its last line starts
with `radix_serve_measurement=` and the report seal. The seal is the
`report_sha256` field: the SHA-256 of the canonical JSON of the report
without that field. It is not the SHA-256 of the report file. A report from
a stand-in runner or clock prints `radix_serve_synthetic_timing=` instead.

## What the lab serves

The model is a seeded, untrained decoder of 3,487,232 parameters. It has 4
layers, 8 heads, 256 channels, a vocabulary of 512 and a context of 256. Its
tokens are not text, so the lab times the shapes of the work only.

`ai_journey.radix_serve_engine` extends the Day 87 `SlotEngine`, and it
changes no old module. It keeps all `B` slots in one tensor, so one copy
moves the KV of a run of tokens for every layer at once. Each slot holds
200 tokens, the most that one request of the config can need. One token of
KV takes 8,192 bytes: a key and a value of 256 float32 numbers in each of 4
layers.

A pass serves one workload with the radix tree of
`ai_journey.radix_serve_tree`:

1. Each edge of the tree holds a run of token ids and one KV tensor for
   those tokens.
2. When a tick admits a request, the tree matches the prompt without its
   last token. So the prefill always computes the token that gives the
   first output.
3. The engine copies the KV of each matched edge into the slot. Then
   `prefill_from` computes the suffix from the hit on. Each suffix query
   attends to every key of its slot up to its own position.
4. At the end of the tick, the tree inserts each admitted prompt. It also
   inserts the prompt and the output of each finished request, without
   the last output token, because that token never ran through the model.
5. After each insert, while the tree holds more than 512 tokens, it
   cuts tokens from the end of the least recently used leaf.

A hit is a copy here. So the tree needs no reference counts: a running
request reads its own slot, and an eviction cannot change that slot.
Section 3 of the SGLang paper (Zheng et al., arXiv:2312.07104v2, 6 June
2024) describes another design. There, the cached tokens and the running
requests share one memory pool, in pages of one token. A reference counter
on each node keeps a node from eviction while a running request uses it.

The reference of each run is `transformer_cache.generate_cached` with
`top_k=1`, one request at a time on the CPU, with no reuse. Each warmup and
timed pass must return every output equal to the reference token for token.
Each pass must also follow its plan from `radix_serve_schedule.plan_pass`:
the same admissions, hits and tree counts. Otherwise the run stops without a
report. The report also keeps the smallest lead of a reference token over
the largest other logit in each workload. If a lead is not above zero, the
run stops before its first pass.

## The workloads

The config declares four seeded workloads of 24 requests each. Three of
them are the Day 87 prefix cache workloads, with the same SHA-256 draws:

- `shared-system-prompt`: one system prompt of 160 tokens, then a user
  message of 8 to 32 tokens.
- `multi-turn-chat`: 6 conversations of 4 turns. Each turn resends the
  history of its conversation, with the answers that the model returned.
  Then it adds a user message. A turn waits for the turn before it.
- `few-shot`: one of 4 templates, each an instruction and 4 worked
  examples, then a query of 8 to 16 tokens.
- `control`: prompts of 32 to 192 tokens. Request `i` starts with token
  `i`, so no two prompts share a prefix.

Each output has 4 to 8 tokens. The chat prompts hold the answers of the
model, so the plans depend on the reference outputs. The guide test keeps
the reference outputs of the pinned run, and it rebuilds every plan in the
tables below. The last column gives the start of the SHA-256 of each list
of outputs.

| Workload | Requests | Prompt tokens | Output tokens | Smallest reference lead | Outputs SHA-256, first 12 |
|---|---|---|---|---|---|
| `shared-system-prompt` | 24 | 4,355 | 148 | 4.82e-04 | `c32da41ff22a` |
| `multi-turn-chat` | 24 | 1,861 | 154 | 6.38e-05 | `ada39b0d319b` |
| `few-shot` | 24 | 3,347 | 140 | 3.89e-04 | `b606052a86eb` |
| `control` | 24 | 2,950 | 146 | 7.36e-05 | `49338f8a0cdb` |

## Modes and the scheduler

Each pass is a closed loop with `B` slots, and it follows the Day 87 tick
rules. Every request waits in one queue from the start. The three modes
differ only in the tree and in the order of admission:

- `no-reuse`: first come, first served, and no tree.
- `reuse-fcfs`: the same order, with the tree.
- `reuse-lpm`: the ready requests go in order of the longest prefix that
  the tree holds, longest first, and then in queue order. Section 3 of the
  SGLang paper calls this order longest-shared-prefix-first.

## How the timing runs

Each side is one device, one workload, one mode and one batch size. So the
pinned config has 72 sides:

1. Each side runs one untimed warmup pass first. That pass also reads the
   memory of the tree after each tick.
2. Then repeat `r` of 7 visits all sides in side order, shifted by `r`.
3. Each pass runs with the cyclic garbage collector off, as `timeit` does.
   Each pass frees its tree when it ends.
4. The run reads the load averages before and after each timed pass.

The shift moves the start of each repeat by one side only. So each of 66 of
the 72 sides runs right after the same side in all 7 of its timed passes.
Each of the other 6 sides does so in 6 of its 7 timed passes. So the
rotation keeps nearly the same pass before each side. A part of each
difference between two sides can come from the passes before them, and
this run cannot measure that part.

The CPU uses one thread. A tick runs the scheduler, the decode step, the
copies of each hit, the prefill and the tree inserts. Then it copies the new
tokens to host memory with `Tensor.tolist()`, which waits for the device.
The clock reads `time.perf_counter_ns()` at the start of each pass and
after each tick.

The metrics are those of Day 87. With `E[t]` the end of tick `t` and
`E[-1] = 0`, a request that starts in tick `a`, ends in tick `c` and has
`n` output tokens has these metrics:

- TTFT is `E[a] - E[a - 1]`, the duration of its admission tick.
- TPOT is `(E[c] - E[a]) // (n - 1)`, the mean time of each token after
  the first.
- The output throughput of a side is its output tokens over the median
  wall time of its timed passes.

The statistics are nearest-rank values without interpolation. The median is
p50, and the IQR is p75 - p25. Each side pools the 168 requests of its 7
timed passes. The report keeps every raw tick duration, so the verifier
computes every statistic again.

TTFT starts at the admission tick here. So it leaves out the time that a
request waits in the queue, and it cannot show what an order costs a
request that waits.

## The pinned run

The pinned run started on 2026-12-06 at 11:01:57 IST, under the shared
timing lock. It used torch 2.15.0 and Python 3.11.14 on macOS 27.2.1
(arm64), on an Apple M3 Pro with 11 CPU cores. The `uptime` command printed
load averages of 4.28, 5.01 and 4.35 before the run, and 5.66, 5.12 and
4.48 after it. Other jobs made the load before the run. The run took
138.9 s of its 480 s budget. It compared the tokens of 576 passes and
13,824 sequences with the reference, with no mismatch.

Its report seal (`report_sha256`) is
`8c789203a09ae01f58adf8cd078f8526975687b9597b7020f71a26e49752a69a`. The
SHA-256 of the 553,218-byte report file is
`aea7eb9ec0c9e3ff0ce5f082b0bc89e28eb3a438f610f6fc855e39c5a31ae832`. The
file stays outside the repository. `verify` passed on it.

After that run, the lab code changed only in its docstrings and in one
rule. That rule refuses a stand-in load reader for a measurement. The `run`
command always reads `os.getloadavg`, so the rule does not change a run of
the command.

### Hits and evictions

The plan of a side does not depend on its device, so one table gives the
hits of both devices. The tree holds at most 512 tokens.

| Workload | Batch size | Hit tokens, FCFS | Hit tokens, LPM | Hit rate, FCFS | Hit rate, LPM | Evicted tokens, FCFS | Evicted tokens, LPM |
|---|---|---|---|---|---|---|---|
| `shared-system-prompt` | 1 | 3,680 | 3,680 | 0.845 | 0.845 | 287 | 287 |
| `shared-system-prompt` | 4 | 3,200 | 3,200 | 0.735 | 0.735 | 287 | 287 |
| `shared-system-prompt` | 8 | 2,560 | 2,560 | 0.588 | 0.588 | 359 | 359 |
| `multi-turn-chat` | 1 | 716 | 1,304 | 0.385 | 0.701 | 763 | 175 |
| `multi-turn-chat` | 4 | 1,125 | 1,304 | 0.605 | 0.701 | 977 | 246 |
| `multi-turn-chat` | 8 | 1,304 | 1,304 | 0.701 | 0.701 | 1,037 | 1,023 |
| `few-shot` | 1 | 2,099 | 2,556 | 0.627 | 0.764 | 852 | 395 |
| `few-shot` | 4 | 1,946 | 2,288 | 0.581 | 0.684 | 923 | 462 |
| `few-shot` | 8 | 1,662 | 1,524 | 0.497 | 0.455 | 1,351 | 804 |
| `control` | 1 | 0 | 0 | 0.000 | 0.000 | 2,560 | 2,560 |
| `control` | 4 | 0 | 0 | 0.000 | 0.000 | 4,885 | 4,885 |
| `control` | 8 | 0 | 0 | 0.000 | 0.000 | 5,378 | 5,378 |

The table shows four results:

- `shared-system-prompt`: both orders give the same hits, and each hit is
  the whole system prompt. The tree starts empty, and it inserts a prompt
  only at the end of its tick. So only the requests of the first tick miss,
  and the hits are `(24 - B) * 160` tokens: 3,680 at batch size 1 and 2,560
  at batch size 8.
- `multi-turn-chat`: at batch size 1, longest-prefix-first gives 1,304 hit
  tokens, and arrival order gives 716. Arrival order serves turn 0 of all
  6 conversations, then turn 1 of all 6, and so on. So the inserts of the
  other conversations evict the older histories. The hits of the fourth
  turns fell to 36, 22, 8, 0, 0 and 0 tokens.
  Longest-prefix-first serves each conversation to its end before the next
  one, a depth-first order over the conversations. Section 3 of the SGLang
  paper states that the longest-shared-prefix-first order is equivalent to
  a depth-first search order. At batch size 8, all 6 conversations run at
  once, and both orders give 1,304 hit tokens.
- `few-shot`: longest-prefix-first gives more hits at batch sizes 1 and 4,
  but fewer at batch size 8: 1,524 against 1,662. At batch size 8, it
  admitted the requests with longer cached prefixes first. So four requests
  waited until tick 12, and none of them had a hit then. In arrival order,
  the same four requests had hits of 124, 23, 124 and 124 tokens. Section 3
  of the SGLang paper warns that a greedy cache-aware order can lead to
  starvation. Here the four requests waited, and they also lost their hits.
- `control`: no mode gives a hit, but the tree still inserts and evicts.
  So the reuse sides of `control` do the tree work with no hit. The TTFT
  section below shows why their times do not give the cost of that work.

### TTFT, TPOT and throughput

All times in the next two tables are in milliseconds.

CPU, one thread. Load averages 4.56, 4.99 and 4.37 before the first timed
pass, and 5.66, 5.12 and 4.48 after the last timed pass. During the timed
passes, the 1-minute load average stayed between 4.15 and 5.74.

| Side | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Wall median | Output tokens/s |
|---|---|---|---|---|---|---|---|---|
| `shared-system-prompt-no-reuse-batch-1` | 7.852 | 8.685 | 0.932 | 0.654 | 0.803 | 0.139 | 271.828 | 544.5 |
| `shared-system-prompt-no-reuse-batch-4` | 15.159 | 33.955 | 13.863 | 4.519 | 7.302 | 2.581 | 250.491 | 590.8 |
| `shared-system-prompt-no-reuse-batch-8` | 28.580 | 72.227 | 54.602 | 7.877 | 12.838 | 7.247 | 238.290 | 621.1 |
| `shared-system-prompt-reuse-fcfs-batch-1` | 2.227 | 2.803 | 0.573 | 0.598 | 0.742 | 0.106 | 135.072 | 1095.7 |
| `shared-system-prompt-reuse-fcfs-batch-4` | 4.650 | 33.081 | 2.315 | 2.418 | 3.278 | 1.051 | 133.871 | 1105.5 |
| `shared-system-prompt-reuse-fcfs-batch-8` | 8.160 | 70.137 | 58.924 | 3.428 | 4.809 | 1.722 | 142.379 | 1039.5 |
| `shared-system-prompt-reuse-lpm-batch-1` | 2.380 | 2.759 | 0.464 | 0.650 | 0.798 | 0.115 | 140.128 | 1056.2 |
| `shared-system-prompt-reuse-lpm-batch-4` | 4.673 | 34.292 | 2.765 | 2.598 | 3.326 | 0.755 | 140.090 | 1056.5 |
| `shared-system-prompt-reuse-lpm-batch-8` | 8.691 | 70.570 | 57.454 | 3.596 | 4.792 | 1.699 | 143.834 | 1029.0 |
| `multi-turn-chat-no-reuse-batch-1` | 3.397 | 4.658 | 1.466 | 0.605 | 0.733 | 0.072 | 160.703 | 958.3 |
| `multi-turn-chat-no-reuse-batch-4` | 6.106 | 9.211 | 2.676 | 3.039 | 4.114 | 1.332 | 141.968 | 1084.8 |
| `multi-turn-chat-no-reuse-batch-8` | 10.162 | 13.416 | 4.318 | 4.084 | 5.507 | 2.173 | 130.253 | 1182.3 |
| `multi-turn-chat-reuse-fcfs-batch-1` | 2.185 | 4.421 | 1.383 | 0.594 | 0.707 | 0.077 | 141.877 | 1085.4 |
| `multi-turn-chat-reuse-fcfs-batch-4` | 4.211 | 8.797 | 4.189 | 2.590 | 3.421 | 0.713 | 120.556 | 1277.4 |
| `multi-turn-chat-reuse-fcfs-batch-8` | 5.674 | 12.895 | 2.012 | 3.256 | 3.966 | 0.882 | 104.290 | 1476.7 |
| `multi-turn-chat-reuse-lpm-batch-1` | 1.903 | 2.584 | 0.479 | 0.604 | 0.715 | 0.110 | 122.207 | 1260.2 |
| `multi-turn-chat-reuse-lpm-batch-4` | 4.042 | 8.076 | 1.637 | 2.164 | 2.830 | 0.525 | 120.545 | 1277.5 |
| `multi-turn-chat-reuse-lpm-batch-8` | 5.442 | 12.135 | 1.750 | 3.115 | 3.650 | 0.819 | 100.119 | 1538.2 |
| `few-shot-no-reuse-batch-1` | 5.632 | 6.119 | 0.390 | 0.626 | 0.736 | 0.096 | 210.898 | 663.8 |
| `few-shot-no-reuse-batch-4` | 8.074 | 21.252 | 5.516 | 3.865 | 5.588 | 1.867 | 182.622 | 766.6 |
| `few-shot-no-reuse-batch-8` | 13.330 | 47.231 | 32.129 | 6.504 | 8.784 | 3.488 | 161.744 | 865.6 |
| `few-shot-reuse-fcfs-batch-1` | 2.053 | 6.080 | 3.621 | 0.629 | 0.814 | 0.142 | 154.406 | 906.7 |
| `few-shot-reuse-fcfs-batch-4` | 6.601 | 23.528 | 7.609 | 2.678 | 4.552 | 1.514 | 140.511 | 996.4 |
| `few-shot-reuse-fcfs-batch-8` | 12.223 | 48.209 | 38.760 | 4.180 | 6.249 | 2.590 | 132.448 | 1057.0 |
| `few-shot-reuse-lpm-batch-1` | 1.870 | 5.897 | 0.426 | 0.608 | 0.738 | 0.098 | 132.432 | 1057.1 |
| `few-shot-reuse-lpm-batch-4` | 4.378 | 23.113 | 5.843 | 2.447 | 4.111 | 0.668 | 124.392 | 1125.5 |
| `few-shot-reuse-lpm-batch-8` | 7.159 | 48.626 | 40.298 | 3.175 | 6.278 | 1.583 | 130.933 | 1069.2 |
| `control-no-reuse-batch-1` | 5.284 | 7.936 | 2.553 | 0.649 | 0.915 | 0.227 | 211.539 | 690.2 |
| `control-no-reuse-batch-4` | 11.381 | 24.071 | 10.342 | 4.234 | 6.184 | 1.844 | 205.702 | 709.8 |
| `control-no-reuse-batch-8` | 20.116 | 66.166 | 47.334 | 6.974 | 10.265 | 4.093 | 203.308 | 718.1 |
| `control-reuse-fcfs-batch-1` | 5.202 | 7.706 | 2.407 | 0.611 | 0.766 | 0.123 | 201.616 | 724.1 |
| `control-reuse-fcfs-batch-4` | 10.395 | 24.511 | 8.327 | 4.210 | 5.626 | 1.579 | 203.215 | 718.5 |
| `control-reuse-fcfs-batch-8` | 20.019 | 62.780 | 45.600 | 7.144 | 10.417 | 3.950 | 202.669 | 720.4 |
| `control-reuse-lpm-batch-1` | 5.125 | 7.921 | 2.504 | 0.627 | 0.825 | 0.165 | 204.626 | 713.5 |
| `control-reuse-lpm-batch-4` | 10.239 | 25.541 | 8.852 | 4.121 | 5.593 | 1.603 | 198.913 | 734.0 |
| `control-reuse-lpm-batch-8` | 20.842 | 65.717 | 47.186 | 7.079 | 11.416 | 3.895 | 202.096 | 722.4 |

MPS on the Apple GPU. Load averages 4.44, 4.96 and 4.36 before the first
timed pass, and 5.66, 5.12 and 4.48 after the last timed pass. During the
timed passes, the 1-minute load average stayed between 4.15 and 5.74.

| Side | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Wall median | Output tokens/s |
|---|---|---|---|---|---|---|---|---|
| `shared-system-prompt-no-reuse-batch-1` | 7.152 | 11.143 | 3.933 | 2.190 | 3.065 | 0.834 | 514.384 | 287.7 |
| `shared-system-prompt-no-reuse-batch-4` | 10.275 | 21.708 | 6.244 | 4.937 | 8.113 | 2.694 | 231.960 | 638.0 |
| `shared-system-prompt-no-reuse-batch-8` | 11.681 | 15.355 | 5.569 | 5.421 | 8.286 | 3.012 | 124.255 | 1191.1 |
| `shared-system-prompt-reuse-fcfs-batch-1` | 5.926 | 8.583 | 2.942 | 2.072 | 2.598 | 0.743 | 404.023 | 366.3 |
| `shared-system-prompt-reuse-fcfs-batch-4` | 9.233 | 16.319 | 3.652 | 4.943 | 7.082 | 2.305 | 225.377 | 656.7 |
| `shared-system-prompt-reuse-fcfs-batch-8` | 10.077 | 33.146 | 6.515 | 5.226 | 8.106 | 2.435 | 128.209 | 1154.4 |
| `shared-system-prompt-reuse-lpm-batch-1` | 5.497 | 7.188 | 2.295 | 1.617 | 2.367 | 0.509 | 325.691 | 454.4 |
| `shared-system-prompt-reuse-lpm-batch-4` | 8.337 | 11.672 | 2.517 | 4.510 | 6.480 | 1.765 | 185.842 | 796.4 |
| `shared-system-prompt-reuse-lpm-batch-8` | 10.470 | 28.051 | 6.656 | 5.584 | 10.014 | 2.877 | 157.965 | 936.9 |
| `multi-turn-chat-no-reuse-batch-1` | 6.304 | 8.674 | 2.161 | 1.971 | 2.647 | 0.725 | 408.171 | 377.3 |
| `multi-turn-chat-no-reuse-batch-4` | 7.752 | 12.737 | 2.803 | 4.621 | 7.059 | 1.592 | 190.776 | 807.2 |
| `multi-turn-chat-no-reuse-batch-8` | 9.856 | 16.259 | 5.171 | 5.613 | 8.813 | 3.027 | 176.527 | 872.4 |
| `multi-turn-chat-reuse-fcfs-batch-1` | 6.938 | 9.379 | 2.694 | 2.177 | 2.797 | 0.762 | 467.501 | 329.4 |
| `multi-turn-chat-reuse-fcfs-batch-4` | 8.396 | 12.807 | 3.423 | 5.053 | 7.608 | 1.847 | 229.961 | 669.7 |
| `multi-turn-chat-reuse-fcfs-batch-8` | 7.840 | 12.613 | 2.827 | 4.709 | 7.795 | 2.003 | 142.393 | 1081.5 |
| `multi-turn-chat-reuse-lpm-batch-1` | 6.073 | 8.380 | 1.858 | 1.999 | 2.652 | 0.756 | 404.605 | 380.6 |
| `multi-turn-chat-reuse-lpm-batch-4` | 10.211 | 12.724 | 3.327 | 4.819 | 6.730 | 2.375 | 278.491 | 553.0 |
| `multi-turn-chat-reuse-lpm-batch-8` | 7.995 | 12.704 | 1.408 | 4.697 | 7.215 | 2.016 | 140.852 | 1093.3 |
| `few-shot-no-reuse-batch-1` | 6.255 | 9.942 | 3.000 | 2.010 | 2.583 | 0.714 | 399.429 | 350.5 |
| `few-shot-no-reuse-batch-4` | 12.450 | 18.543 | 7.141 | 6.228 | 9.188 | 3.279 | 290.017 | 482.7 |
| `few-shot-no-reuse-batch-8` | 11.560 | 28.619 | 11.092 | 6.834 | 9.598 | 2.416 | 150.642 | 929.4 |
| `few-shot-reuse-fcfs-batch-1` | 5.773 | 7.744 | 0.828 | 1.652 | 2.454 | 0.504 | 342.577 | 408.7 |
| `few-shot-reuse-fcfs-batch-4` | 8.443 | 12.995 | 2.684 | 4.859 | 6.901 | 1.529 | 206.031 | 679.5 |
| `few-shot-reuse-fcfs-batch-8` | 11.335 | 23.582 | 5.759 | 6.537 | 9.429 | 2.520 | 152.531 | 917.8 |
| `few-shot-reuse-lpm-batch-1` | 6.400 | 8.769 | 2.228 | 2.061 | 2.639 | 0.737 | 411.337 | 340.4 |
| `few-shot-reuse-lpm-batch-4` | 7.812 | 10.789 | 1.125 | 4.348 | 5.815 | 0.970 | 175.401 | 798.2 |
| `few-shot-reuse-lpm-batch-8` | 9.825 | 13.298 | 4.079 | 5.163 | 7.099 | 1.783 | 110.099 | 1271.6 |
| `control-no-reuse-batch-1` | 5.996 | 9.589 | 2.629 | 1.816 | 2.540 | 0.735 | 430.095 | 339.5 |
| `control-no-reuse-batch-4` | 10.830 | 17.742 | 4.880 | 5.910 | 8.011 | 2.167 | 260.621 | 560.2 |
| `control-no-reuse-batch-8` | 11.150 | 23.245 | 6.747 | 6.173 | 8.183 | 2.447 | 142.695 | 1023.2 |
| `control-reuse-fcfs-batch-1` | 6.073 | 10.049 | 2.754 | 1.657 | 2.617 | 0.610 | 362.548 | 402.7 |
| `control-reuse-fcfs-batch-4` | 10.518 | 20.183 | 5.381 | 6.090 | 9.141 | 2.621 | 254.713 | 573.2 |
| `control-reuse-fcfs-batch-8` | 12.501 | 25.172 | 5.713 | 6.451 | 9.137 | 2.974 | 158.763 | 919.6 |
| `control-reuse-lpm-batch-1` | 6.225 | 9.503 | 2.533 | 1.828 | 2.649 | 0.748 | 419.698 | 347.9 |
| `control-reuse-lpm-batch-4` | 8.844 | 16.857 | 2.285 | 5.263 | 7.061 | 1.379 | 213.697 | 683.2 |
| `control-reuse-lpm-batch-8` | 13.058 | 33.250 | 5.640 | 6.379 | 9.623 | 3.012 | 165.571 | 881.8 |

On the CPU at batch size 1, reuse in arrival order cut the TTFT median from
7.852 ms to 2.227 ms on `shared-system-prompt`. It also gave 2.01 times the
output throughput: 1095.7 tokens/s against 544.5 at batch size 1. On
`control`, the reuse sides stay close to the no-reuse side: 724.1 and 713.5
tokens/s against 690.2 at batch size 1.

At batch size 1, the TPOT medians on the CPU stay between 0.594 ms and
0.654 ms in every mode. A batch of one has no mixed tick, so each tick after
the first only decodes. At batch sizes 4 and 8, a mixed tick also prefills
the prompts that it admits. So reuse also cuts the TPOT there. At batch size
8, the TPOT median of `shared-system-prompt` falls from 7.877 ms to 3.428 ms
with reuse in arrival order.

On MPS, every TTFT median at batch size 1 is between 5.497 and 7.152 ms,
whatever the workload and the mode.

### Why TTFT falls: the measured prefill savings

For each device and batch size, the report fits one line by least squares
to the no-reuse sides of all four workloads. Each timed pass gives one
point for each request: `x` is the real prefill tokens of its admission
tick, and `y` is its TTFT. At batch size 1, the slope is then the time of
one prefill token. The intercept holds the fixed cost of a tick. At batch
sizes 4 and 8, it also holds the decode step of a mixed tick.

| Device | Batch size | Points | Time per prefill token (us) | Intercept (ms) | r squared |
|---|---|---|---|---|---|
| cpu | 1 | 672 | 42.420 | 0.072 | 0.856 |
| cpu | 4 | 672 | 43.315 | 1.382 | 0.902 |
| cpu | 8 | 672 | 49.011 | 0.948 | 0.900 |
| mps | 1 | 672 | 26.498 | 4.234 | 0.019 |
| mps | 4 | 672 | 14.716 | 7.788 | 0.326 |
| mps | 8 | 672 | 9.148 | 8.456 | 0.412 |

A reuse side computes fewer prefill tokens. The line predicts a change of
mean TTFT of `slope * (x_reuse - x_none)` from that saving alone. The
residual is the measured change minus that prediction. The saved prefill
tokens are the means of `x` over the requests, and the times are in
milliseconds. At batch sizes 4 and 8, `x` holds the tokens of every request
of the tick. So the mean saving of `shared-system-prompt` at batch size 8,
253.33 tokens, is more than the 160 tokens of one system prompt.

CPU, one thread:

| Workload | Batch size | Mode | Saved prefill tokens | Measured change (ms) | Predicted change (ms) | Residual (ms) |
|---|---|---|---|---|---|---|
| `shared-system-prompt` | 1 | reuse-fcfs | 153.33 | -5.401 | -6.504 | 1.104 |
| `shared-system-prompt` | 1 | reuse-lpm | 153.33 | -5.277 | -6.504 | 1.228 |
| `multi-turn-chat` | 1 | reuse-fcfs | 29.83 | -0.748 | -1.266 | 0.518 |
| `multi-turn-chat` | 1 | reuse-lpm | 54.33 | -1.392 | -2.305 | 0.913 |
| `few-shot` | 1 | reuse-fcfs | 87.46 | -2.483 | -3.710 | 1.227 |
| `few-shot` | 1 | reuse-lpm | 106.50 | -3.129 | -4.518 | 1.389 |
| `control` | 1 | reuse-fcfs | 0.00 | -0.221 | 0.000 | -0.221 |
| `control` | 1 | reuse-lpm | 0.00 | -0.148 | 0.000 | -0.148 |
| `shared-system-prompt` | 4 | reuse-fcfs | 213.33 | -7.567 | -9.241 | 1.674 |
| `shared-system-prompt` | 4 | reuse-lpm | 213.33 | -7.251 | -9.241 | 1.990 |
| `multi-turn-chat` | 4 | reuse-fcfs | 65.00 | -1.046 | -2.815 | 1.769 |
| `multi-turn-chat` | 4 | reuse-lpm | 74.33 | -1.780 | -3.220 | 1.440 |
| `few-shot` | 4 | reuse-fcfs | 113.08 | -2.176 | -4.898 | 2.722 |
| `few-shot` | 4 | reuse-lpm | 125.21 | -3.088 | -5.423 | 2.335 |
| `control` | 4 | reuse-fcfs | 0.00 | -0.672 | 0.000 | -0.672 |
| `control` | 4 | reuse-lpm | 0.00 | -0.738 | 0.000 | -0.738 |
| `shared-system-prompt` | 8 | reuse-fcfs | 253.33 | -10.449 | -12.416 | 1.967 |
| `shared-system-prompt` | 8 | reuse-lpm | 253.33 | -10.555 | -12.416 | 1.861 |
| `multi-turn-chat` | 8 | reuse-fcfs | 108.75 | -1.963 | -5.330 | 3.367 |
| `multi-turn-chat` | 8 | reuse-lpm | 108.75 | -2.903 | -5.330 | 2.427 |
| `few-shot` | 8 | reuse-fcfs | 126.88 | -2.373 | -6.218 | 3.845 |
| `few-shot` | 8 | reuse-lpm | 71.25 | -0.773 | -3.492 | 2.719 |
| `control` | 8 | reuse-fcfs | 0.00 | -1.078 | 0.000 | -1.078 |
| `control` | 8 | reuse-lpm | 0.00 | -0.084 | 0.000 | -0.084 |

On the CPU, the line fits well. Its r squared is 0.856 to 0.902, and one
real prefill token costs from 42.420 us to 49.011 us at the three batch
sizes. In all 18 rows of the three workloads with shared prefixes, reuse
lowered the mean TTFT, as the saved tokens predict. The measured drop is 22
to 85 percent of the predicted drop. So each residual is positive, from
0.518 ms to 3.845 ms in these rows.

The residual holds every cost that the line leaves out:

- the pad positions of each batched prefill, which `x` does not count
- the copies of each hit into its slot
- the tree work
- the part of the fixed cost of a tick that the intercept does not hold
- the noise of this host
- the effect of the pass that runs before each side

`prefill_from` pads each admitted suffix to the longest suffix of its tick,
and each layer also computes the pad positions. At batch size 1, a tick has
no pads. At batch size 8, the pads take 25.5 percent of the prefill
positions of a `control` pass. Without reuse, they take 2.9 percent of a
`shared-system-prompt` pass. A refit of the CPU passes of the pinned report
takes the padded positions of each tick as `x`. Its r squared is then 0.939
at batch size 4 and 0.969 at batch size 8.

With the refit, each of the 12 residuals of these three workloads at batch
sizes 4 and 8 falls. They go from 0.586 ms to 3.322 ms in the refit. The
line of the report gives 1.440 ms to 3.845 ms for them. So the pads explain
a part of the residual at batch sizes 4 and 8, but not all of it. The
report does not keep this refit, and the verifier does not recompute it.

At batch size 1, 110 of the 144 reuse admissions of these three workloads
prefill fewer tokens than the smallest no-reuse prefill, 34 tokens. So
there the line extrapolates below its data.

The control rows have no hit. So at each batch size, a reuse side of
`control` runs the same ticks and the same prefill as the no-reuse side.
It also does the tree work. But reuse changed the mean TTFT there by
-1.078 ms to -0.084 ms at the three batch sizes. Each of these sides runs
after the same side in every repeat. For example,
`control-no-reuse-batch-1` always runs after `few-shot-reuse-lpm-batch-8`,
but `control-reuse-fcfs-batch-1` always runs after
`control-no-reuse-batch-8`. So each control change holds the cost of the
tree work, the effect of the passes before the sides and the host noise.
This run cannot split these parts, so it does not give the cost of the tree
work.

MPS on the Apple GPU:

| Workload | Batch size | Mode | Saved prefill tokens | Measured change (ms) | Predicted change (ms) | Residual (ms) |
|---|---|---|---|---|---|---|
| `shared-system-prompt` | 1 | reuse-fcfs | 153.33 | -4.165 | -4.063 | -0.102 |
| `shared-system-prompt` | 1 | reuse-lpm | 153.33 | -5.079 | -4.063 | -1.016 |
| `multi-turn-chat` | 1 | reuse-fcfs | 29.83 | 0.564 | -0.791 | 1.354 |
| `multi-turn-chat` | 1 | reuse-lpm | 54.33 | -0.131 | -1.440 | 1.308 |
| `few-shot` | 1 | reuse-fcfs | 87.46 | -0.826 | -2.317 | 1.492 |
| `few-shot` | 1 | reuse-lpm | 106.50 | -0.579 | -2.822 | 2.243 |
| `control` | 1 | reuse-fcfs | 0.00 | 0.175 | 0.000 | 0.175 |
| `control` | 1 | reuse-lpm | 0.00 | 0.106 | 0.000 | 0.106 |
| `shared-system-prompt` | 4 | reuse-fcfs | 213.33 | -1.570 | -3.139 | 1.569 |
| `shared-system-prompt` | 4 | reuse-lpm | 213.33 | -3.246 | -3.139 | -0.107 |
| `multi-turn-chat` | 4 | reuse-fcfs | 65.00 | 0.709 | -0.957 | 1.665 |
| `multi-turn-chat` | 4 | reuse-lpm | 74.33 | 1.188 | -1.094 | 2.281 |
| `few-shot` | 4 | reuse-fcfs | 113.08 | -3.203 | -1.664 | -1.539 |
| `few-shot` | 4 | reuse-lpm | 125.21 | -3.911 | -1.843 | -2.068 |
| `control` | 4 | reuse-fcfs | 0.00 | 0.545 | 0.000 | 0.545 |
| `control` | 4 | reuse-lpm | 0.00 | -1.835 | 0.000 | -1.835 |
| `shared-system-prompt` | 8 | reuse-fcfs | 253.33 | 2.001 | -2.318 | 4.318 |
| `shared-system-prompt` | 8 | reuse-lpm | 253.33 | 2.357 | -2.318 | 4.675 |
| `multi-turn-chat` | 8 | reuse-fcfs | 108.75 | -2.226 | -0.995 | -1.231 |
| `multi-turn-chat` | 8 | reuse-lpm | 108.75 | -2.445 | -0.995 | -1.450 |
| `few-shot` | 8 | reuse-fcfs | 126.88 | -1.553 | -1.161 | -0.392 |
| `few-shot` | 8 | reuse-lpm | 71.25 | -4.119 | -0.652 | -3.467 |
| `control` | 8 | reuse-fcfs | 0.00 | 1.104 | 0.000 | 1.104 |
| `control` | 8 | reuse-lpm | 0.00 | 1.637 | 0.000 | 1.637 |

On MPS, the line explains little of the TTFT. Its r squared is 0.019 at
batch size 1, 0.326 at batch size 4 and 0.412 at batch size 8. The measured
changes go from -5.079 ms to 2.357 ms in these rows. The control rows have
no saved tokens, but they moved by -1.835 ms to 1.637 ms in this run. So the
changes that the prefill savings do not explain are about as large as the
predicted changes, 0.652 ms to 4.063 ms in size. These unexplained changes
hold the costs of the residual list above. In a control row, these costs
are the tree work, the effect of the passes before the sides and the noise
of this host. This run cannot assign an MPS change of TTFT to the prefill
savings.

### Memory

One token of KV takes 8,192 bytes. So `full_recompute_bytes` is the prompt
tokens of a workload times 8,192: the KV that a pass without reuse
computes. `computed_bytes` is the KV that a reuse side computed, and
`reused_bytes` is the KV that its hits copied from the tree. The next table
gives the MPS sides at batch size 8, in bytes. The KV columns are the same
on the CPU.

| Workload | Mode | Full recompute KV | Computed KV | Reused KV | Tree peak | MPS allocator start | MPS allocator peak |
|---|---|---|---|---|---|---|---|
| `shared-system-prompt` | no-reuse | 35,676,160 | 35,676,160 | 0 | 0 | 35,516,672 | 35,517,184 |
| `shared-system-prompt` | reuse-fcfs | 35,676,160 | 14,704,640 | 20,971,520 | 4,194,304 | 35,516,672 | 40,039,168 |
| `shared-system-prompt` | reuse-lpm | 35,676,160 | 14,704,640 | 20,971,520 | 4,194,304 | 35,516,672 | 40,039,168 |
| `multi-turn-chat` | no-reuse | 15,245,312 | 15,245,312 | 0 | 0 | 35,516,672 | 35,517,184 |
| `multi-turn-chat` | reuse-fcfs | 15,245,312 | 4,562,944 | 10,682,368 | 4,194,304 | 35,516,672 | 40,964,864 |
| `multi-turn-chat` | reuse-lpm | 15,245,312 | 4,562,944 | 10,682,368 | 4,194,304 | 35,516,672 | 40,964,864 |
| `few-shot` | no-reuse | 27,418,624 | 27,418,624 | 0 | 0 | 35,516,672 | 35,517,184 |
| `few-shot` | reuse-fcfs | 27,418,624 | 13,803,520 | 13,615,104 | 4,194,304 | 35,516,672 | 40,891,136 |
| `few-shot` | reuse-lpm | 27,418,624 | 14,934,016 | 12,484,608 | 4,194,304 | 35,516,672 | 40,850,176 |
| `control` | no-reuse | 24,166,400 | 24,166,400 | 0 | 0 | 35,516,672 | 35,517,184 |
| `control` | reuse-fcfs | 24,166,400 | 24,166,400 | 0 | 4,194,304 | 35,516,672 | 40,358,656 |
| `control` | reuse-lpm | 24,166,400 | 24,166,400 | 0 | 4,194,304 | 35,516,672 | 40,358,656 |

The tree held 512 tokens, 4,194,304 bytes, at its peak on every reuse side.
At batch size 8, a tree of that size saved the computation of 20,971,520
bytes of KV on `shared-system-prompt`. The MPS
allocator readings include every live tensor, such as the model, the slots
and the tree, and the rounding of the allocator. On the reuse sides of the
table, the peak was 4,522,496 to 5,448,192 bytes above the start. That is
4,194,304 bytes of tree and at most 1,253,888 bytes more. The report
cannot split that rest.

These numbers cannot show a shared paged pool. Here a hit is a copy, so a
running request holds its prefix twice: once in the tree and once in its
slot. They also cannot show allocator fragmentation, prefill activations,
process RSS or any GPU server.

## The recorded report in the test suite

`tests/test_radix_serve_recorded.py` keeps a second, much smaller report
from this host. A run on 2026-12-06 at 11:01 IST under the timing lock made
it. The `uptime` load averages before that run were 3.97, 4.99 and 4.33. It
serves a decoder of 22,272 parameters, with four workloads of 4 requests,
at batch size 2 on the CPU and MPS. The tests verify that report without
torch or MPS, so they pass on a Linux host too. No test depends on the
platform name, the macOS version or the torch version of the host.

The CI job `radix-serve-contracts` runs the tests of this lab on Linux with
CPU-only torch, and each skip there must need MPS. The installed `run` of
the documented command requires MPS, so it must exit 3 there. Then one tiny
CPU run tests correctness only. The installed `verify` must accept that
report and the recorded report.

## The boundary of this lab

- The model is a seeded, untrained decoder in one Python process. No HTTP
  server and no tokenizer ran.
- This lab runs neither SGLang nor vLLM. Its radix tree, scheduler and
  engine are code of this repository.
- Each time is a measurement of this host at the stated load averages.
  Another host or another load gives other times.
- Each side runs after nearly the same side in each repeat. So this run
  cannot show how the pass before a side changes its times.
- A hit is a copy into a slot here. So this lab cannot show the memory that
  a shared paged pool saves.
- The tree holds at most 512 tokens. Another tree size, a larger model,
  longer prompts or a GPU server can change each ratio here.
- TTFT starts at the admission tick. So it leaves out the queue time and
  the starvation cost of an order.

Ajay must still benchmark vLLM against SGLang on the same model and on real
GPU hardware. Ajay must still publish that comparison. This lab does not
give that result.
