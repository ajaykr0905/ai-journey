# Gradient bucketing in DDP, measured with CPU processes

Day 84 of the curriculum follows two talks. The first talk is "PyTorch
Distributed: Towards Large Scale Training". The second talk is the Sharcnet
HPC talk "Too Big to Train: Large model training in PyTorch with Fully
Sharded Data Parallel". Ajay must still watch both talks. This guide does
not summarize the talks, and it makes no claim about what the talks show.

The hands-on task of the day is to train a small model with DDP on 2
GPUs. The task then asks for the scaling efficiency and why it is not 2x.
This host has no NVIDIA GPU, no CUDA and no NCCL. So this lab runs DDP
with CPU processes and the gloo backend on one host, as a stand-in for the
GPU case. Ajay must still train with DDP on 2 GPUs and measure the
efficiency there.

The lab has three parts:

1. An exact simulator of how `DistributedDataParallel` puts gradients into
   buckets, checked against real DDP for 3 models and 5 caps.
2. A scaling run with world sizes 1, 2 and 4, strong and weak scaling, and
   bucket caps of 1, 5, 25 and 100 MiB. The run also times the backward pass
   alone and the all-reduce alone, so the guide can explain the efficiency
   from measured parts.
3. A correctness check: after 4 steps, DDP on every rank matches one process
   that trains on the same global batch, within a declared float32 bound.

Every timing is a wall-clock CPU measurement of this one host at the load
averages that the report records. No GPU, CUDA, NCCL, NVLink, InfiniBand or
second host ran.

## DDP, FSDP and RPC

This lab measures only DDP. The three tools fit different jobs:

- DDP keeps a full replica of the model, its gradients and its optimizer
  state on every rank. During the backward pass, it all-reduces the
  gradients in buckets, so every rank takes the same step. It fits when one
  replica fits on one device.
- FSDP shards the parameters, gradients and optimizer state over the ranks.
  Before a unit computes, the ranks gather its parameters. After its
  backward pass, they reduce-scatter its gradients. It fits when one replica
  does not fit on one device. With full sharding, it sends more data for
  each step than DDP.
- RPC (`torch.distributed.rpc`) gives remote calls, remote references and
  distributed autograd between processes. It fits model parallel and
  parameter-server designs, where ranks run different parts of a program.

## How DDP puts gradients into buckets

The rules below come from the installed torch 2.15.0 wheel. The file
`torch/nn/parallel/distributed.py` holds the Python part. The header
`torch/include/torch/csrc/distributed/c10d/reducer.hpp` documents the C++
reducer. The C++ source is not in the wheel. So the tests compare the
simulator with `dist._compute_bucket_assignment_by_size`, the C++ function
that DDP calls.

1. `DistributedDataParallel._build_params_for_reducer` lists the parameters
   in registration order. It drops a parameter that it saw before, such as
   the GPT-2 head that shares the token embedding.
2. `_BucketCapacityConfig.create` makes two byte caps. The cap is
   `bucket_cap_mb` MiB, 25 MiB by default. The first-bucket cap is
   `dist._DEFAULT_FIRST_BUCKET_BYTES` (1 MiB) only when `bucket_cap_mb` is
   None. An explicit `bucket_cap_mb` sets the first-bucket cap to the cap.
3. `_BucketCapacityConfig.compute_bucket_size_limits` decides the limits at
   construction. Without `find_unused_parameters`, DDP does not trust the
   registration order. It makes one unlimited bucket for each dtype.
4. In the first backward pass, the reducer records the order in which the
   gradients become ready (`Reducer::rebuild_buckets` in the header).
5. In the second forward pass, `_pre_forward` calls `_rebuild_buckets` once.
   The reducer fills buckets in the recorded order. The first bucket of each
   dtype uses the first-bucket cap, and the next buckets use the cap.
6. A bucket closes at the first gradient that brings it to its limit or past
   it. So one large gradient can make a bucket larger than its limit.
7. Each dtype and device has its own buckets and its own limits. At the end
   of a rebuild, the open buckets follow in the order of a C++
   `std::unordered_map`. On this host (libc++), two dtypes come out in the
   reverse of first appearance. The libstdc++ insertion rule gives the same
   order, and the Linux CI run of the tests checks it. For three or more
   dtypes, the two libraries can differ, so the simulator refuses that case.
8. With `find_unused_parameters=True`, `Reducer::should_rebuild_buckets`
   skips the rebuild. The construction then fills buckets in registration
   order with the caps of step 2, and `_ddp_init_helper` reverses the list.

During each later backward pass, the reducer all-reduces each bucket after
all its gradients are ready. The communication of early buckets can then run
while the backward pass computes the gradients of earlier layers.

### A worked example from the simulator

The `mlp` check model is a float32 stack of four `nn.Linear` layers. Its
weights `0.weight` and `4.weight` are exactly 1 MiB. In the textbook ready
order (the reverse of registration), the gradients arrive in this order:

| Index | Parameter | Bytes |
| --- | --- | --- |
| 7 | `6.bias` | 64 |
| 6 | `6.weight` | 16384 |
| 5 | `4.bias` | 1024 |
| 4 | `4.weight` | 1048576 |
| 3 | `2.bias` | 4096 |
| 2 | `2.weight` | 4194304 |
| 1 | `0.bias` | 4096 |
| 0 | `0.weight` | 1048576 |

With the default cap, the rebuild runs these steps:

1. The first bucket takes indices 7, 6 and 5, which hold 17472 bytes.
2. Index 4 brings the bucket to 1066048 bytes. That is at least 1 MiB, so
   bucket 0 closes with indices 7, 6, 5 and 4.
3. The next buckets use the 25 MiB cap. Indices 3, 2, 1 and 0 hold
   5251072 bytes, less than 25 MiB.
4. The recorded order ends there, so the open bucket becomes bucket 1 with
   indices 3, 2, 1 and 0.

The `simulate` command prints the layout for each cap:

| Cap | Rebuilt buckets | Bytes of each bucket |
| --- | --- | --- |
| default | 7 6 5 4, 3 2 1 0 | 1066048, 5251072 |
| 1 | 7 6 5 4, 3 2, 1 0 | 1066048, 4198400, 1052672 |
| 5 | 7 6 5 4 3 2, 1 0 | 5264448, 1052672 |
| 25 | 7 6 5 4 3 2 1 0 | 6317120 |
| 100 | 7 6 5 4 3 2 1 0 | 6317120 |

The explicit 25 MiB cap gives one bucket, but the default gives two. Only
the default has the small first bucket.

### Why the first bucket is small

In the rebuilt layout, the first bucket holds the gradients that become
ready first: the gradients of the last layers. A small first bucket closes
early. So the first all-reduce can start while the backward pass still
computes the gradients of the earlier layers. A large first bucket waits
for more gradients before any communication starts.

The construction layout of `find_unused_parameters=True` reverses the
buckets. There, the small bucket holds the first registered parameters,
which become ready last. So the communication that remains after the
backward pass is small. The real check shows this layout too. For `mlp`
with the default cap and `find_unused_parameters=True`, the last bucket
holds only `0.weight`, the first registered parameter.

In torch 2.15.0 the first bucket is small only with the default cap. For
the GPT-2 model of the sweep, the default gives a first bucket of 2363904
bytes. A 2.25 MiB weight closed that 1 MiB bucket. An explicit cap of 25
MiB gives a first bucket of 26617344 bytes.

## What real DDP built

The check runs on 2 gloo ranks. For each model, cap and
`find_unused_parameters` setting, each rank does these steps:

1. It builds the model from the seed and records the ready order of one
   plain backward pass, without DDP, through post-accumulate-grad hooks.
2. It wraps the model in DDP and reads the buckets from the reducer
   (`reducer._get_zeros_like_grad_buckets`) and from the logger
   (`_get_ddp_logging_data`).
3. It runs 3 iterations and reads the buckets again from both places.

The three models are `mlp`, `mixed` and `gpt2`. The `mixed` model
alternates float32 and float64 layers. The `gpt2` model is the GPT-2
decoder of the earlier DDP lab (`training_models.build_training_model`) at
the Day 84 size. The caps are the default, 1, 5, 25 and 100 MiB.

All 30 cases matched the simulator exactly. The simulator predicts from the
recorded parameter list and ready order, and it never sees the buckets
first. The readings show three rules:

- For `gpt2`, autograd makes each LayerNorm weight ready before its bias,
  so the ready order is not the reverse of registration. The textbook order
  gives the same bucket members and sizes here. But it gets the order inside
  all 5 rebuilt `gpt2` layouts wrong, and that order sets the place of each
  gradient in its bucket. The observed order predicts all 5 exactly.
- For `mixed` with a 5 MiB cap, no bucket closes before the end. The
  float32 bucket comes first, although the float64 gradients were ready
  first. That is the order of the unordered map.
- For `mlp` with a 1 MiB cap and `find_unused_parameters=True`, the 1 MiB
  weight alone closes a bucket. The limit is "at least", not "more than".

## The scaling run

The sweep model is that GPT-2 with a vocabulary of 256, a context of 32, a
width of 384, 6 heads and 4 layers. It has 7209216 parameters, so each step
all-reduces 28836864 bytes (27.5 MiB) of float32 gradients. A 1 MiB cap
gives 13 buckets, 5 MiB gives 5, 25 MiB gives 2 and 100 MiB gives 1.

The earlier lab's 120-byte public source holds only three 32-token samples.
That is too few for these batches. So each step draws seeded token ids. The
lab reuses the earlier sharding rule, `ddp_data.shard_indices`, to give each
rank its rows of the global batch.

The sweep has these settings:

- Strong scaling keeps a global batch of 16 rows of 32 tokens. Weak scaling
  keeps 4 rows on each rank.
- Each point runs 3 warmup steps. The second warmup step rebuilds the
  buckets.
- Each point then runs 12 timed DDP steps and 12 timed local steps in turns,
  each after a barrier. A local step runs under `no_sync`, so it has no
  communication and no update.
- The timed DDP wrapper does not broadcast the module buffers in a forward
  pass (`forward_sync_buffers=False`). The only buffers are the GPT-2 causal
  masks, and no step changes them. With the default, DDP broadcasts them
  from rank 0 in each forward after a synced forward. Then each local step
  would hold a broadcast.
- After the steps, each point times the all-reduce of its bucket buffers
  alone, 8 times. In each round, the ranks of each world size also time one
  all-reduce of the full gradient alone, 8 times.
- The sweep runs 3 rounds. Each round rotates the order of the world sizes
  and of the points, so a drift of the load spreads over all of them.
- Each rank uses one torch thread with SGD and a learning rate of 0.05.

A step lasts until its slowest rank ends, so each step is the largest
duration over the ranks. A point pools the 36 steps of its 3 rounds. The
tables give the nearest-rank median and the IQR in milliseconds.

### The pinned run

The pinned run used the pinned config on 2026-11-28 from 13:45 to 13:48
IST, under the shared timing lock. The host was a shared Darwin arm64
laptop with 11 cores (5 performance and 6 efficiency cores), CPython
3.11.14 and PyTorch 2.15.0. Other jobs used the CPU. The `uptime` command
printed load averages of 9.78, 10.28 and 10.81 before the run and 8.92,
9.87 and 10.53 after it. The sweep started its ranks 9 times, once for
each world size in each round. Around these starts, the 1-minute load
average stayed between 8.92 and 10.90.

The config digest is
`2e8f1b3626a45ee5ac6b7828d86032904a16ff426b2c5a8d01e3e4cfce120dcf`. The
report digest is
`55202a51aa107077b837667be417ca80810259d9d9b3b3102e6fcc54e131d5f3`. The run
took 194 seconds, and the CPU verifier accepted the report.

A loaded host makes these scaling numbers worse and noisier. Other jobs
take cores from the ranks, and the load changed during the run. For
example, an earlier run of the same config started at 12:52 IST, at a
1-minute load of 5.57 to 10.69. With a 1 MiB cap, its T1 was 48.58 ms,
against 79.43 ms in this run. That run kept the buffer broadcast in each
local step, so this guide uses no other number from it.

### Strong scaling

The global batch stays at 16 rows. The efficiency is T1 / (n x Tn).

| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 | 79.43 (5.05) | 76.45 (6.40) | 93.79 (13.02) | 0.520 | 0.212 |
| 5 | 5 | 79.71 (5.38) | 77.42 (4.05) | 87.38 (7.57) | 0.515 | 0.228 |
| 25 | 2 | 77.79 (5.09) | 91.95 (5.61) | 98.91 (5.58) | 0.423 | 0.197 |
| 100 | 1 | 78.58 (4.39) | 93.72 (6.14) | 102.73 (11.88) | 0.419 | 0.191 |

With a 1 MiB or a 5 MiB cap, two ranks were only a little faster than one
rank. With a 1 MiB cap, T2 is 76.45 ms against a T1 of 79.43 ms, so the
speedup is 1.04. With a 25 MiB or a 100 MiB cap, two ranks were slower than
one rank. Four ranks were slower than one rank with each cap. With a 1 MiB
cap, T4 is 93.79 ms, a speedup of 0.85.

### Weak scaling

Each rank keeps 4 rows. The efficiency is T1 / Tn.

| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 | 28.70 (2.96) | 54.71 (6.75) | 92.78 (8.19) | 0.525 | 0.309 |
| 5 | 5 | 28.30 (2.77) | 57.20 (6.72) | 86.11 (7.73) | 0.495 | 0.329 |
| 25 | 2 | 28.10 (2.29) | 67.95 (4.93) | 97.56 (6.10) | 0.414 | 0.288 |
| 100 | 1 | 28.51 (2.70) | 71.33 (6.36) | 97.84 (9.52) | 0.400 | 0.291 |

### The measured parts

The parts below are for strong scaling. Compute is a local step plus the
update. Like the step, it is the largest duration over the ranks. Exposed
communication is the median step minus the median compute.
Hidden communication is the bucket all-reduce alone minus the exposed
communication. A negative value means that communication beside the
backward pass cost more than alone.

| n | Cap (MiB) | Step | Compute | Exposed | Bucket all-reduce alone | Hidden | Compute share | Communication share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 79.43 | 76.41 | 3.02 | 0.09 | -2.93 | 0.962 | 0.038 |
| 2 | 1 | 76.45 | 65.73 | 10.72 | 16.90 | 6.18 | 1.655 | 0.270 |
| 4 | 1 | 93.79 | 56.40 | 37.39 | 42.34 | 4.95 | 2.840 | 1.883 |
| 2 | 100 | 93.72 | 65.73 | 27.99 | 16.35 | -11.64 | 1.673 | 0.712 |
| 4 | 100 | 102.73 | 54.99 | 47.74 | 33.50 | -14.24 | 2.799 | 2.430 |

One all-reduce of the full 27.5 MiB gradient alone took 15.95 ms (IQR
1.27) on 2 ranks and 35.41 ms (IQR 5.44) on 4 ranks. That is 1.81 and 0.81
GB of gradient for each second.

Weak scaling keeps the same 4 rows on each rank. With a 1 MiB cap, its
compute was 25.34 ms on 1 rank, 41.00 ms on 2 ranks and 55.96 ms on 4
ranks. The median gap between the fastest and the slowest rank was 14.43 ms
on 2 ranks and 20.51 ms on 4 ranks.

## Why the efficiency is below 1

The exposed communication is the gap between the step and the compute. So
for strong scaling, 1 / efficiency is the sum of two shares: n x compute /
T1 and n x exposed communication / T1. With a 1 MiB cap on 4 ranks, the
efficiency is 0.212, and 1 / 0.212 is 4.72. That is 2.84 for compute and
1.88 for communication. The lab measured the causes of each share.

The compute does not split over the ranks. The measured causes are these:

1. Core contention. Each weak-scaling rank has the same 4 rows. Alone, one
   rank needed a median of 25.34 ms of compute for each step. Beside one
   other rank, the slower rank of each step needed a median of 41.00 ms,
   and the faster rank needed 26.45 ms of compute. Beside three others, the
   slowest rank needed 55.96 ms, and the fastest rank needed 35.65 ms of
   compute. So on 2 ranks, most of the added time came from the slower rank
   of each step. On 4 ranks, even the fastest rank was slower than a rank
   alone. All ranks share the 11 cores with each other and with the other
   jobs of the host.
2. Slow ranks. DDP waits for every rank at every bucket, so each step
   follows the slowest rank. With a 1 MiB cap, the slowest of 4
   strong-scaling ranks needed a median of 20.90 ms more compute than the
   fastest rank. The host mixes performance and efficiency cores, and the
   lab does not record which core ran a rank.
3. Small batches. One rank took 76.41 ms for 16 rows (4.78 ms for each row)
   and 25.34 ms for 4 rows (6.33 ms for each row).

The communication adds time because the backward pass hides little of it:

1. On 4 ranks with a 1 MiB cap, 37.39 ms of communication stayed exposed.
   The 13 bucket all-reduces alone took 42.34 ms. The backward pass hid
   only 4.95 ms.
2. The gloo threads that move the buckets share the loaded cores with the
   compute of the ranks. So the two can slow each other.
3. Small buckets help. On 2 ranks, the exposed time was 10.72 ms with 13
   buckets and 27.99 ms with one bucket. One bucket can start only after
   the whole backward pass.
4. With one bucket, the exposed time was more than the all-reduce alone
   (27.99 ms against 16.35 ms). The step also copies each gradient into its
   bucket and back. The lab does not time those copies apart.

On 4 ranks, the four caps gave step medians from 87.38 to 102.73 ms and
efficiencies from 0.191 to 0.228. The 5 MiB cap gave the shortest steps.
Its 75th percentile, 92.86 ms, is below the 25th percentile of the 25 MiB
cap (97.15 ms) and of the 100 MiB cap (96.08 ms). The 1 MiB cap is between
them, and its IQR overlaps the other three. On 1 rank, DDP itself added
2.36 to 3.79 ms to each step.

## The GPU case

The CPU processes stand in for 2 GPUs, and some results carry over. The
bucket rules are the rules of the DDP reducer, which is the same code with
NCCL. The method also carries over: measure the step, the compute and the
all-reduce alone, and split 1 / efficiency into the two shares.

The timings do not carry over. On GPUs, each rank computes on its own
device, so the core contention of this host does not apply in the same
way. NCCL moves the buckets on its own GPU streams, so the backward pass
can hide more of the communication. This lab cannot measure that. These
numbers do not predict GPU, NCCL, multi-node or production DDP performance.

## Correctness

In round 0 of each world size, each rank trains two copies of the seeded
model for 4 SGD steps. The DDP copy trains on the rank's rows with the 1
MiB cap, which gives the most buckets. The plain copy trains on all 16
rows of each global batch. SGD has no momentum, so the update is linear in
the gradient.

The DDP replicas ended bit for bit equal on every rank, and so did the
plain copies. The largest parameter difference between DDP and the plain
copy was 2.38e-07 on 1 rank, 1.79e-07 on 2 ranks and 2.38e-07 on 4 ranks.
The declared bound is 1e-05, and the largest update was 0.279. Even 1 rank
is not bit equal to the plain copy. Its rows come in shuffled order, so the
float32 sums run in another order.

## Commands

The `simulate` command needs no torch. The `run` command runs the check and
the sweep, and the `verify` command rebuilds the report on the CPU:

```bash
python -m ai_journey.ddp_bucket_cli simulate \
  --config config/day-84-ddp-bucketing.json --model mlp
python -m ai_journey.ddp_bucket_cli run \
  --config config/day-84-ddp-bucketing.json \
  --output /tmp/day-84-ddp-bucketing.json
python -m ai_journey.ddp_bucket_cli verify \
  --report /tmp/day-84-ddp-bucketing.json \
  --config config/day-84-ddp-bucketing.json
```

On a shared host, run each timed command under the timing lock, and record
`uptime` before and after it. The parser uses the program name
`ai-journey-ddp-bucket`. This branch does not install that name as a
console script.

The `run` command prints the plan before it starts. After the run, it
prints the load averages, the check counts and the correctness errors. Then
it prints the all-reduce times, one line for each point and one line for
each efficiency. The last line starts with `ddp_bucket_measurement=` and
the report digest. An injected load reader gives
`ddp_bucket_synthetic_load_averages=` instead, because its load averages
describe no host. The result lines of a real run start with
`cpu_gloo_measurement`.

The exit codes are these:

- 0: the command succeeded.
- 1: the verifier read a report and rejected it.
- 2: a usage error, an invalid input, a refused output, or a run that
  failed a check, a rank or the deadline.
- 3: this host cannot run the lab (no torch, no torch.distributed or no
  gloo), so `run` stopped before it ran or wrote anything.

The `run` command also refuses to start when `DDP_SET_LAST_BUCKET_CAP` is
set. That variable makes the last bucket small instead of the first, and
the simulator does not model it.

## What the verifier rebuilds

The CPU verifier never imports torch. It rebuilds these fields:

- The config, its digest and the plan order of every start of ranks and of
  every point.
- Every simulator prediction and check comparison, from the recorded
  parameter lists and ready orders.
- The bucket bytes of every timed point on every rank. The sweep wraps the
  `gpt2` model of the check, so its ready order predicts them.
- The analytic parameter list of each model.
- Every summary, part, rate, efficiency and share, from the raw samples.
- The agreement of the correctness records, their plan and the declared
  bound.
- The summary and the SHA-256 seal.

It cannot rebuild what torch and the host reported:

- The raw samples of every rank. The verifier checks their form, count and
  sign.
- The bucket layouts, ready orders and logger fields. The verifier checks
  them against the simulator.
- The correctness errors, update sizes and fingerprints. The verifier
  checks their agreement and the bound.
- The load averages, the torch version and the environment. The verifier
  checks their form.

The report holds the same lists. A matching digest shows internal
consistency. It cannot prove that the host measured a timing, because the
seal is not a signature.

## The recorded report for CI

`tests/test_ddp_bucket_recorded.py` holds a small real report from this
host, byte for byte. The run started on 2026-11-28 at 12:51 IST. It used
a 1.6 MiB GPT-2, world sizes 1 and 2, caps 1 and 25 MiB and 3 timed steps
for each point. The `uptime` command printed load averages of 6.13, 11.08
and 14.57 before the run. Its 12 check cases matched the simulator. That
run came before the lab turned off the buffer broadcast, so each of its
local steps holds one broadcast.

The tests check that report on any host, also without torch. It does not
show speed. The tests do not read the operating system of the host. The
tests that run real ranks need torch with gloo, which the Linux CI job
installs. The recorded report verifies without torch.

## Work that Ajay must still do

- Ajay must still watch "PyTorch Distributed: Towards Large Scale
  Training" and "Too Big to Train: Large model training in PyTorch with
  Fully Sharded Data Parallel".
- Ajay must still train a model with DDP on 2 GPUs, measure the scaling
  efficiency and explain it with the same parts. That run needs a host with
  NVIDIA GPUs and NCCL.
- Ajay must still read the log of the first CI run of these tests on Linux.
  That run checks the two-dtype bucket order with libstdc++.
