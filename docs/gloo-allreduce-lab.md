# All-reduce with gloo on one CPU: the measured half of Day 83

Day 83 of the curriculum follows GPU MODE Lecture 17, "GPU Collective
Communication (NCCL)". It also follows the talk "NCCL: High-Speed Inter-GPU
Communication for Large-Scale Training" by Sylvain Jeaugey of NVIDIA. The
tracker note is "Ring vs tree all-reduce, bandwidth vs latency optimal,
NVLink and InfiniBand topology." The hands-on task is "Run a NCCL
all-reduce benchmark on a multi-GPU cloud instance." The plan date was
2026-11-26. The lab code dates from 2026-11-27, with fixes from 2026-11-28.

This host has no NVIDIA GPU, no CUDA and no NCCL. So the lab measures what
this host can run, and it models the rest:

1. It starts worlds of 2, 4 and 8 local processes with `torch.distributed`
   and the gloo backend on 127.0.0.1.
2. It times float32 sum all-reduces from 1 KiB to 64 MiB, as nccl-tests
   `all_reduce_perf` does, and it checks every result.
3. It gives the median, the IQR, `algbw` and `busbw` of each size.
4. It fits `time = a + b*S` for each world and compares the fits with the
   ring formula.
5. It seals one report, and an independent verifier checks the report.

Each time and rate in this guide is a CPU measurement of this host at the
stated load averages. No number here is an NCCL, GPU, NVLink or InfiniBand
number.

Ajay must still watch Lecture 17 and the NCCL talk. Ajay must still run
nccl-tests on a rented multi-GPU host. This guide does not summarize the
lecture or the talk, and it does not replace them.

## Commands

```bash
python -m ai_journey.gloo_cli run --config config/day-83-gloo-allreduce.json --output /tmp/day-83-gloo-allreduce.json
python -m ai_journey.gloo_cli verify --report /tmp/day-83-gloo-allreduce.json --config config/day-83-gloo-allreduce.json
```

From a source checkout, put `PYTHONPATH=src` in front of each command.
The parser uses the program name `ai-journey-gloo`. An installed wheel
gives the same commands under that name. `verify` never imports torch, so
it runs on any host with NumPy.

The exit codes are:

- 0: the command succeeded.
- 1: the command read a report, but the report failed verification.
- 2: a usage error, an unreadable or invalid input, or a refused output. A
  run that failed a check, a rank, a deadline or its budget also gives 2.
  So does a run whose own report failed verification. In each case, `run`
  writes no report.
- 3: this host cannot run `torch.distributed` with gloo, so `run` stopped
  before it wrote anything.
- 130: a SIGINT stopped the command. If a world ran, the launcher stopped
  its ranks and removed its folder first. `run` wrote no report.

`run` prints one line for each world, size, fit and ring row. Its last line
starts with `gloo_allreduce_measurement=` and the SHA-256 of the report. A
report from a stand-in runner prints `gloo_allreduce_synthetic_timing=`
instead.

## What gloo needs on this host

These probes ran on 2026-11-27 with two ranks, one all-reduce of 4 float32
values each, on macOS 27.2.1 (arm64) with torch 2.15.0:

| Setting | Result on this host |
|---|---|
| `GLOO_SOCKET_IFNAME` not set | gloo warns "Unable to resolve hostname to a (local) address" and uses the loopback address |
| `GLOO_SOCKET_IFNAME=lo0` | the all-reduce runs, with no warning |
| `GLOO_SOCKET_IFNAME=lo` | the start fails in `gloo/transport/uv/device.cc`: "Unable to find address for: lo" |
| `GLOO_DEVICE_TRANSPORT=TCP` | the start fails: "unsupported gloo device" |
| `GLOO_DEVICE_TRANSPORT=UV` | the all-reduce runs |

Thus the macOS build of torch 2.15.0 on this host uses the libuv transport
of gloo, and its loopback interface is `lo0`.

The launcher in `ai_journey.gloo_launch` applies these settings to every
rank:

- `GLOO_SOCKET_IFNAME` names the loopback interface that
  `socket.if_nameindex()` lists, `lo0` or `lo`. The launcher does not read
  the platform name.
- `OMP_NUM_THREADS` and `MKL_NUM_THREADS` hold the declared threads per
  rank, which is 1. Thus 8 ranks do not each start a full thread pool.
- The launcher removes `GLOO_DEVICE_TRANSPORT` and `TORCH_GLOO_LAZY_INIT`.
  Thus the platform default transport and the full connection mesh apply.
- The launcher refuses to start a world when the caller's environment sets
  a variable that changes each collective. Torch 2.15 reads these
  variables in each rank: `TORCH_DISTRIBUTED_DEBUG`, `TORCH_DIST_NAN_CHECK`,
  `TORCH_DISTRIBUTED_USE_TORCHCOMMS`, `TORCH_FR_BUFFER_SIZE` and
  `TORCH_NCCL_TRACE_BUFFER_SIZE`. The launcher accepts only `OFF` in any
  letter case for the first variable, and only `0` for the next two. The
  report records none of them. Another torch version can read more such
  variables, and the launcher does not refuse them.

A probe on 2026-11-27 at 11:46 IST measured the effect of the first
variable. It used an earlier launcher of this branch, which did not refuse
the variable. It ran three pairs of 2-rank worlds, one world without and
one with `TORCH_DISTRIBUTED_DEBUG=DETAIL`. The `uptime` command printed load
averages of 11.47, 10.93 and 10.70 before the probe and 11.43, 10.94 and
10.71 after it. With DETAIL, each 1 KiB median was 1.9 to 3.4 times the
median of the world without it. The recorded settings and the empty rank
logs did not change, so a report could not show the difference.

The PyTorch 2.15 distributed page names `GLOO_SOCKET_IFNAME` as the
override of the interface. The report records the interface and the
variables above, but not the transport. No Linux run occurred before this
text, so this guide does not state how gloo runs on Linux.

## How a world runs

The launcher starts one process of `ai_journey.gloo_worker` for each rank.
The ranks meet through a file store in the private folder of the world, as
`ai_journey.ddp_launch` of the distributed CPU lab does. Thus no rank
listens on a port for the rendezvous.

The config declares the address 127.0.0.1, and the loader refuses any other
address. The launcher does not give that address to the ranks. The gloo
sockets bind the address of the interface that `GLOO_SOCKET_IFNAME` names.

An earlier launcher of this branch gave rank 0 a TCP store instead. On
2026-11-27 at 11:47 IST, `lsof` showed that store as `*:57455` during a
2-rank world. So it listened on every interface of the host, not on
127.0.0.1 alone. Its port also came from a probe, and another process
could take that port first. With the file store, `lsof` showed only the
gloo sockets of the ranks, on 127.0.0.1.

The launcher writes the plan into a private folder and polls the ranks:

1. A rank that exits with an error stops the other ranks at once. They
   would otherwise wait in a collective until its timeout.
2. A world that passes its deadline stops. A SIGTERM or a SIGINT to the
   launcher also stops the world.
3. To stop a world, the launcher sends SIGTERM to each rank. After the
   grace period, it sends SIGKILL, and it waits for each process.
4. The launcher removes the private folder after each of these stops and
   after a normal end.

A SIGKILL stops the launcher at once, so the launcher cannot stop the ranks
or remove the folder. The ranks continue to the end of their sweep and
write their results into the folder. A probe on 2026-11-27 at 12:09 IST
showed this case. After a SIGKILL to the command, two ranks ran for 3 s
more and wrote their results into the folder, and the folder stayed.

The pinned config gives each world 300 s, a grace of 5 s and a collective
timeout of 60 s. The whole run has a budget of 600 s.

## The method

The sweep matches the nccl-tests command `all_reduce_perf -b 1K -e 64M -f 4
-d float -o sum -w 5 -n 20` in its sizes, type, operation and iterations.
It runs gloo instead of NCCL. For each size, each rank does these steps in
each iteration:

1. It copies its input into the work tensor. The copy is not timed.
2. It calls `dist.barrier()`. The barrier is not timed.
3. It reads `time.perf_counter_ns`, calls `dist.all_reduce`, and reads the
   clock again.
4. It compares the result with the exact sum by `torch.equal`, after the
   clock stopped.

The first 5 iterations are warmups and are not timed. The next 20 are
timed. After the last iteration of a size, each rank keeps the SHA-256 of
its result.

Rank r holds the float32 value `(r + 1) * (1 + i mod 251)` at element i.
Thus the sum over n ranks is `n(n+1)/2 * (1 + i mod 251)`. At 8 ranks the
largest sum is 36 x 251 = 9036. Each partial sum is an integer below 2^24,
so each order of the float32 additions gives the exact sum. A lost or
repeated rank changes the sum, so `torch.equal` finds it.

The report then gives these numbers for each size and world:

- The time of iteration k is the largest sample of iteration k over the
  ranks. The slowest rank ends the collective for the group.
- The median and the IQR of those times use the nearest-rank method, with
  no interpolation. The IQR is p75 minus p25.
- `algbw = S / t`, with t the median, in GB/s with 1 GB = 10^9 bytes.
- `busbw = algbw * 2(n-1)/n`, the AllReduce factor of the nccl-tests
  performance page.

These points differ from nccl-tests:

- nccl-tests reports the average operation time. With `-a 1`, its
  default, it averages the ranks. This lab times each iteration alone and
  takes the slowest rank. The nccl-tests README states that `-I` "reports
  the maximum iteration time across all ranks" when MPI does not start the
  processes.
- nccl-tests checks 1 iteration by default (`-c 1`). This lab checks every
  warmup and timed result.
- nccl-tests runs 1 warmup iteration by default (`-w 1`). This lab runs 5.
- This lab copies the input before each iteration, so each all-reduce sums
  the same inputs.
- nccl-tests times each size twice, out of place and then in place, and it
  reports both results. This lab passes one tensor as the input and the
  output of each all-reduce, so it times the in-place case only.

nccl-tests uses busbw to compare a run with the peak of the hardware link.
On one CPU, no such link exists. Thus a busbw here is a number of this
host, not the speed of an interconnect.

## Which algorithm gloo runs

Three facts from source code name the algorithm. The config declares the
last fact with its page:

- `ProcessGroupGloo.cpp` of PyTorch v2.15.0 gives a dense CPU tensor to
  `AsyncAllreduceWork`. The wheel does not hold this file, so the lab read
  it at the tag v2.15.0.
- The installed header `ProcessGroupGlooDetail.hpp` of torch 2.15.0 shows
  the `gloo::allreduce` call of `AsyncAllreduceWork`. That call sets no
  algorithm.
- gloo at commit 74cc005, the commit that PyTorch v2.15.0 pins, runs the
  ring algorithm when the caller sets no algorithm.

The gloo ring splits a message into segments. It uses at least 2 segments
for each rank, and each segment holds at most 1 MiB. So at 2 ranks, gloo
sends 4 segments up to 4 MiB, and it sends 64 segments of 1 MiB at
64 MiB. The report gives these counts in `gloo_ring_model`. They come from
the source, not from the run.

## Results of the pinned run

The pinned run started at 10:28:39 IST on 2026-11-27, from a clean tree.
It ran under the timing lock of the shared host. The report clock gives a
run time of 22 s. The `uptime` command printed load averages of 6.68, 6.37
and 5.94 before the run, and 8.32, 6.74 and 6.08 after it. Other jobs on
the host caused this load.

The run log names commit `d6abe0fe`, the state of the lab branch at the
time of the run. This run and the recorded run of the test suite used the
TCP store of that commit for the rendezvous. Later commits changed the
rendezvous, the signal handling and the checks of the launcher and the
report. Later fixes changed the config loader, the setup of the input
tensors, the verifier and the exit codes. A rewrite of the branch put the
review fixes into the earlier commits, so the lab branch does not hold
`d6abe0fe` now. These changes did not change the code of the timed part of
each iteration: the copy, the barrier and the clock around
`dist.all_reduce`.

Main and GitHub do not hold `d6abe0fe`. On main, commit `1b0122bc` from
pull request #118 has the same subject and author time. Its tree is
different, because it holds the review fixes on a later base. No commit on
main has the tree of `d6abe0fe`.

The report digest is
`324d265f4b90fa4d335a3f0638917c79effdbbfa4e2d15a1686f86378e023373`. It
holds 2520 timed samples and 3150 checked results, with 0 mismatches. Each
rank log was empty. The verifier accepted the report.

2 ranks. Load averages 6.46, 6.33, 5.93 before and 6.46, 6.33, 5.93 after:

| Size | Median (us) | IQR (us) | algbw (GB/s) | busbw (GB/s) | Segments |
|---|---|---|---|---|---|
| 1 KiB | 443.9 | 131.5 | 0.002 | 0.002 | 4 |
| 4 KiB | 427.7 | 98.9 | 0.010 | 0.010 | 4 |
| 16 KiB | 291.7 | 24.6 | 0.056 | 0.056 | 4 |
| 64 KiB | 293.5 | 10.8 | 0.223 | 0.223 | 4 |
| 256 KiB | 314.4 | 6.3 | 0.834 | 0.834 | 4 |
| 1 MiB | 451.9 | 24.1 | 2.321 | 2.321 | 4 |
| 4 MiB | 1259.5 | 83.4 | 3.330 | 3.330 | 4 |
| 16 MiB | 7520.5 | 1812.2 | 2.231 | 2.231 | 16 |
| 64 MiB | 24151.2 | 9022.8 | 2.779 | 2.779 | 64 |

4 ranks. Load averages 6.46, 6.33, 5.93 before and 6.54, 6.35, 5.94 after:

| Size | Median (us) | IQR (us) | algbw (GB/s) | busbw (GB/s) | Segments |
|---|---|---|---|---|---|
| 1 KiB | 1704.5 | 331.2 | 0.001 | 0.001 | 8 |
| 4 KiB | 1555.3 | 319.5 | 0.003 | 0.004 | 8 |
| 16 KiB | 1115.8 | 341.6 | 0.015 | 0.022 | 8 |
| 64 KiB | 1328.5 | 344.1 | 0.049 | 0.074 | 8 |
| 256 KiB | 1543.2 | 652.1 | 0.170 | 0.255 | 8 |
| 1 MiB | 2059.0 | 576.8 | 0.509 | 0.764 | 8 |
| 4 MiB | 3633.0 | 824.1 | 1.154 | 1.732 | 8 |
| 16 MiB | 22145.3 | 4426.5 | 0.758 | 1.136 | 16 |
| 64 MiB | 60582.7 | 15825.2 | 1.108 | 1.662 | 64 |

8 ranks. Load averages 6.54, 6.35, 5.94 before and 8.32, 6.74, 6.08 after:

| Size | Median (us) | IQR (us) | algbw (GB/s) | busbw (GB/s) | Segments |
|---|---|---|---|---|---|
| 1 KiB | 4447.6 | 162.0 | 0.000 | 0.000 | 16 |
| 4 KiB | 4840.5 | 129.5 | 0.001 | 0.001 | 16 |
| 16 KiB | 5047.0 | 605.3 | 0.003 | 0.006 | 16 |
| 64 KiB | 5038.4 | 175.7 | 0.013 | 0.023 | 16 |
| 256 KiB | 5348.5 | 221.7 | 0.049 | 0.086 | 16 |
| 1 MiB | 5533.1 | 472.8 | 0.190 | 0.332 | 16 |
| 4 MiB | 8814.9 | 869.9 | 0.476 | 0.833 | 16 |
| 16 MiB | 31897.2 | 1888.2 | 0.526 | 0.920 | 16 |
| 64 MiB | 130202.8 | 15106.9 | 0.515 | 0.902 | 64 |

These are the main observations:

- A 1 KiB all-reduce took 0.44 ms at 2 ranks, 1.70 ms at 4 ranks and
  4.45 ms at 8 ranks.
- The largest busbw was 3.330 GB/s at 2 ranks, 1.732 GB/s at 4 ranks and
  0.920 GB/s at 8 ranks.
- At 64 MiB, busbw fell from 2.779 GB/s at 2 ranks to 0.902 GB/s at 8
  ranks. On equal links, the bus factor would keep busbw level.
- At 2 and 4 ranks, the 1 KiB and 4 KiB times were longer than the 16 KiB
  time. The lab does not show why.
- At 2 and 4 ranks, busbw fell from 4 MiB to 16 MiB. At 16 MiB, gloo
  sends more segments, and each rank holds 48 MiB of buffers. The lab did
  not test which cause applies.

## The alpha-beta fit

The nccl-tests performance page states that the time is "roughly equal to
overhead + size / bw". The lab fits `median = a + b*S` for each world with
the Day 75 `fit_line`. It is a weighted least-squares fit with the weight
`1/median^2`, so each size counts about the same. Without the weights, the
64 MiB point would set the line, and the intercept would follow its noise.

| Ranks | a (us) | b (ns per byte) | 1/b (GB/s) | a equals bS at | Largest residual |
|---|---|---|---|---|---|
| 2 | 292.5 | 0.2783 | 3.593 | 1.00 MiB | 0.340 |
| 4 | 1301.0 | 0.8034 | 1.245 | 1.54 MiB | 0.333 |
| 8 | 4599.7 | 1.5054 | 0.664 | 2.91 MiB | 0.238 |

A residual is `(median - (a + b*S)) / median`. The 2-rank residuals from
1 KiB to 64 MiB are +0.340, +0.314, -0.018, -0.059, -0.162, -0.293, -0.159,
+0.340 and +0.215. Thus the fitted line misses some sizes by 34%. The
line passes below the slow small sizes and below 16 MiB and 64 MiB.

## The comparison with the ring formula

A ring all-reduce of n ranks sends 2(n-1) messages of S/n bytes from each
rank. With a link latency alpha and a link bandwidth B, its time is
`2(n-1) alpha + 2(n-1) S / (n B)`. The fit of each world gives
`alpha = a / (2(n-1))` and `B = 2(n-1) / (n b)`. This B is also the
asymptotic busbw of the line.

If the ring formula held on this host with one alpha and one B, each world
would give the same pair. The config declares the 2-rank world as the
reference and a tolerance of 0.25. The comparison predicts each median of
each world from the reference pair. A world agrees when every relative
error is within the tolerance.

| Ranks | Ring alpha (us) | Ring B (GB/s) | alpha ratio | B ratio | Largest error | Agrees |
|---|---|---|---|---|---|---|
| 2 | 146.2 | 3.593 | 1.000 | 1.000 | 0.340 | no |
| 4 | 216.8 | 1.867 | 1.483 | 0.520 | 0.644 | no |
| 8 | 328.5 | 1.162 | 2.247 | 0.324 | 0.733 | no |

No world agrees. The reference world fails too, because its own line
misses by 34%. At 4 ranks, the predictions are 21% to 64% below the
measured medians. At 8 ranks, they are 54% to 73% below. So a larger
world gets a larger alpha and a smaller B on this host.

The ring formula assumes n separate links of one speed. Here all ranks
share one CPU of 11 cores, 5 performance cores and 6 efficiency cores, and
one memory system. That is one possible cause, and the lab did not test
it. The gloo ring also sends 2 or more segments for each rank. By the gloo
source, each rank sends 4(n-1) segments for a message of up to 2n MiB, not
the 2(n-1) messages of the formula.

## What the fit can say and what it cannot say

The fit can say these things:

- how the median time of this host grows with the size in each world, at
  the recorded load averages
- the size at which the fixed part a equals the size part `b*S`
- where one straight line fails over the sweep, from the residuals
- whether one alpha and one B of the ring formula describe all world sizes
  on this host

The fit cannot say these things:

- the latency or the bandwidth of any link. All ranks share one CPU, one
  memory system and the loopback interface. Thus b mixes copies, float32
  additions, socket work and scheduling.
- how NCCL, a GPU, NVLink, NVSwitch or InfiniBand would perform. None of
  them ran.
- which part of a comes from gloo, Python, the barrier skew or the
  operating system.
- the time of a size outside the sweep, or of a run at another load.
- why the line fails where it fails. The residuals show where, not why.

## Ring and tree in the alpha-beta model

The nccl-tests page derives the bandwidth term `2(n-1) S / (n B)` as the
best time of an all-reduce with point-to-point transfers. A ring reaches
this term, so a ring is optimal for bandwidth. Its latency term grows with
2(n-1) steps.

A binary tree reduces up the tree and broadcasts down it. In this simple
model, it needs about 2 log2(n) steps, so its latency term grows more
slowly than the ring term. Thus a tree can be faster for small messages.
This lab ran the gloo ring only, so it measured no tree. Ajay must still
check how NCCL chooses a ring or a tree against Lecture 17 and the talk.

## The report and the verifier

`gloo_report.measure_report` runs the worlds and seals one report. The
report holds the config, the gloo settings and the load averages of each
world. It also holds the raw samples of each rank, the statistics, the
fits, the ring comparison and a summary. The SHA-256 seal covers canonical
JSON of every other field. The seal detects drift. It is not a signature.

`ai_journey.gloo_verify` rebuilds each field that the config and the raw
samples fix, with its own code:

- the config digest, the sizes and the gloo segment counts
- the digest of the exact expected sum of each size and world, with NumPy
- the slowest rank of each iteration, the quartiles and each rank median
- each algbw and busbw, and their ranges at p75 and p25
- each fit with the closed form of the Day 75 verifier, each residual and
  each ring quantity
- the ring predictions, the errors, the agreement and the summary

The verifier cannot recompute these fields, because only the run observed
them:

- the samples of each rank. It checks their form, and then it rebuilds
  each statistic from them.
- the output digest of each rank. It requires the digest of the exact sum,
  but a match does not show that a rank computed it.
- the check counts and the mismatch counts. It requires complete counts and
  zero mismatches.
- the start times, the log sizes, the gloo settings, the environment, the
  load averages and the elapsed times. It checks their form and bounds
  only.

The verifier applies these bounds:

- The start time and the timed samples of each rank sum to less than the
  elapsed time of its world. The rank joins its group and times its
  iterations inside its own process, and the clock of the world covers
  that process.
- The elapsed times of the worlds sum to no more than the elapsed time of
  the run, and the run stays within its budget.
- Each log size fits the signed 64-bit file size of `os.stat`.

The tamper tests change one field of a sealed report, seal it again and
expect the verifier to refuse it. A change without a new seal fails on the
digest.

## The recorded report of the test suite

`tests/test_gloo_recorded.py` holds one real report of this host. It came
from a short run at 10:29 IST on 2026-11-27 under the timing lock. The run
had 2 and 4 ranks, six sizes from 1 KiB to 1 MiB, 2 warmup iterations and 5
timed iterations. The `uptime` command printed load averages of 6.82, 6.55
and 6.04 before the run, and 6.83, 6.56 and 6.05 after it.

Up to 1 MiB, the 4-rank times did not grow with the size. Thus that fit
has a negative slope, and the report gives no ring B for it. The 2-rank
line held within 13.1%, so the 2-rank world agrees with its own ring pair.
The test suite verifies this report on any host, also without torch.

## Tests and CI

The tests are `tests/test_gloo_*.py`. The tests of the report, the
verifier and the command use a stand-in runner with SYNTHETIC samples, and
they label its reports synthetic. A few tests start real gloo ranks. They
skip when `torch.distributed` or gloo is not available. No test depends on
the platform name or the macOS version of the host. One CI-contract test sets
platform.system to Linux to emulate the CI job.

The CI job `gloo-allreduce-contracts` runs the tests on a Linux runner
with CPU-only torch, and it fails when a test skips. Then the installed
`run` starts one tiny world of 2 ranks for real, with 3 sizes from 1 KiB to
16 KiB. The job requires the counts of that run and zero mismatches, and
`verify` checks its report against its config.

That run checks correctness only. The job requires no time, and this guide
states none of its times. The job also verifies the recorded report with
the installed `verify`. CI run 47670874153 on commit `09ad4e7d` passed
that job on 2026-12-06.

## Sources

The lab read these pages on 2026-11-27. The config holds each declared
fact with the words of its page.

- nccl-tests performance page, for `algbw`, `busbw` and the time model:
  <https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md>
- nccl-tests README, for the arguments and their defaults:
  <https://github.com/NVIDIA/nccl-tests/blob/master/README.md>
- PyTorch 2.15 distributed page, for `GLOO_SOCKET_IFNAME`:
  <https://docs.pytorch.org/docs/2.15/distributed.html>
- the gloo commit that PyTorch v2.15.0 pins:
  <https://github.com/pytorch/pytorch/tree/v2.15.0/third_party>
- gloo `allreduce.cc` and `allreduce.h` at that commit:
  <https://github.com/pytorch/gloo/blob/74cc005ae13f69c11d8a41e50b42025b6730e796/gloo/allreduce.cc>
  and
  <https://github.com/pytorch/gloo/blob/74cc005ae13f69c11d8a41e50b42025b6730e796/gloo/allreduce.h>

The guide also cites these source files at fixed commits:

- PyTorch `ProcessGroupGloo.cpp` at the tag v2.15.0, for the work class of
  a dense CPU tensor:
  <https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp>
- nccl-tests `src/common.cu` at commit 826b3e6, for the out-of-place and
  in-place timings of each size:
  <https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu>

## The honest boundary

- All ranks ran on one CPU and sent their data through the loopback
  interface with gloo. Thus these numbers say nothing about GPU
  interconnects.
- The lab used no NCCL, no GPU, no CUDA, no NVLink, no NVSwitch and no
  InfiniBand. It ran on one host, not on a network of hosts.
- Each time is a host-specific CPU measurement at the stated load averages.
  Other jobs shared the host.
- The ring algorithm and the segment rule come from the gloo source. The
  run did not observe them.
- Ajay must still watch Lecture 17 and the NCCL talk.
- Ajay must still run nccl-tests on a rented multi-GPU host, and compare
  its busbw with the link peaks of that host.
- Ajay must still read the log of the first run of the CI job
  `gloo-allreduce-contracts`.
