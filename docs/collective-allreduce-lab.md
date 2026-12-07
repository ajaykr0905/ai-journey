# Ring and tree all-reduce: an exact simulator and a declared topology model

Day 83 of the curriculum follows two sources. The first is GPU MODE Lecture
17, "GPU Collective Communication (NCCL)". The second is the talk "NCCL:
High-Speed Inter-GPU Communication for Large-Scale Training" by Sylvain
Jeaugey of NVIDIA. The tracker notes name the topics: ring against tree
all-reduce, bandwidth-optimal against latency-optimal algorithms, and NVLink
and InfiniBand topology. The exercise is "Run a NCCL all-reduce benchmark on a
multi-GPU cloud instance." This lab is the model half of Day 83.

The lab does these steps:

1. It simulates three all-reduce algorithms step by step on NumPy buffers: the
   ring, the binary tree and the double binary tree of NCCL `trees.cc`.
2. It records, for each step, which rank sends which chunk to which rank, and
   the bytes on each link.
3. It checks every rank against `numpy.sum` for 2 to 16 ranks and for ragged
   buffers.
4. It states closed forms of the step counts and the critical path bytes. The
   tests hold each form equal to the counts of the simulator.
5. It computes algbw and busbw as nccl-tests computes them.
6. It predicts time and busbw from declared NVLink, NVSwitch and InfiniBand
   inputs. This prediction is a model.
7. It seals one report, and an independent verifier checks the report on any
   CPU.

This host is an Apple M3 Pro with 11 CPU cores. It has no NVIDIA GPU, no CUDA
and no NCCL. Thus no data moved on NVLink, NVSwitch or InfiniBand for this
lab, and the lab times nothing. The table of predicted times is a model from
declared inputs. It is not a measurement.

Ajay must still watch Lecture 17 and the NCCL talk. Ajay must still run
nccl-tests on a rented multi-GPU host. This lab does not replace them.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.collective_cli simulate \
  --algorithm ring --ranks 4 --elements 10
PYTHONPATH=src python -m ai_journey.collective_cli model \
  --config config/day-83-collective-model.json \
  --output /tmp/day-83-collective-model.json
PYTHONPATH=src python -m ai_journey.collective_cli verify \
  --report /tmp/day-83-collective-model.json \
  --config config/day-83-collective-model.json
```

The parser uses the program name `ai-journey-collective`. An installed wheel
gives the same commands under that name.

- `simulate` prints each step of one schedule with the critical bytes of the
  step. Then it runs the schedule on seeded int64 inputs. It compares every
  rank with `numpy.sum`, and the counts with the closed forms. The algorithms
  are `ring`, `tree` and `double_tree`.
- `model` prints the predicted time and busbw of each algorithm for each
  system, node count and message size. With `--output`, it also builds the
  sealed report, verifies it and writes it atomically. It never writes over
  the config.
- `verify` recomputes a report on the CPU. With `--config`, it also requires
  that the report comes from that config.

The exit codes are these:

- 0: the command succeeded.
- 1: a simulated run or a report failed its check.
- 2: a usage error, an unreadable or invalid input, or a refused output.

The Day 73 to 82 labs use code 3 for a host that cannot run a runtime. No
command of this lab needs NCCL, a GPU or a network. Thus this lab never
returns 3.

## The step model

A schedule is a list of steps. In one step, all transfers start at the same
time. Each transfer reads its source as the source was at the start of the
step. A transfer moves one chunk, a range of elements. The receiver adds the
chunk into its own range (`reduce`), or it writes the chunk over that range
(`copy`).

A rank sends on one path and receives on a second path at the same time. All
messages that a rank sends in a step share its send path. All messages that it
receives share its receive path. Thus a step takes `alpha + beta x B`, where B
is the largest byte count that one rank sends or receives in the step. The sum
of B over all steps is the critical path bytes of the schedule:

```text
time = steps x alpha + critical path bytes x beta
```

The simulator holds int64 values, so each sum is exact in any order. For each
rank and element, it also counts how many times the input of each rank entered
the result. A correct all-reduce ends with every count at 1. Thus a missing or
a doubled input fails the check, even when the sum looks correct.

## The ring, step by step

The ring splits the buffer into n chunks. When n does not divide S, the first
`S mod n` chunks hold one more element. In each step, rank r sends one chunk
to rank `(r + 1) mod n`:

1. In reduce-scatter step s, for s = 0 to n - 2, rank r sends chunk
   `(r - s) mod n`, and the receiver adds it.
2. After n - 1 steps, rank r holds the full sum of chunk `(r + 1) mod n`.
3. In all-gather step s, rank r sends chunk `(r + 1 - s) mod n`, and the
   receiver writes it over its own copy.

This is the simulator output for n = 4 ranks and S = 10 float32 elements, 40
bytes. The chunks are `[0, 3)`, `[3, 6)`, `[6, 8)` and `[8, 10)`. Thus chunks
0 and 1 hold 12 bytes, and chunks 2 and 3 hold 8 bytes.

| Step | Phase | Transfers, sender to receiver | Critical bytes |
|---:|---|---|---:|
| 1 | reduce-scatter | 0 to 1: chunk 0, 1 to 2: chunk 1, 2 to 3: chunk 2, 3 to 0: chunk 3 | 12 |
| 2 | reduce-scatter | 0 to 1: chunk 3, 1 to 2: chunk 0, 2 to 3: chunk 1, 3 to 0: chunk 2 | 12 |
| 3 | reduce-scatter | 0 to 1: chunk 2, 1 to 2: chunk 3, 2 to 3: chunk 0, 3 to 0: chunk 1 | 12 |
| 4 | all-gather | 0 to 1: chunk 1, 1 to 2: chunk 2, 2 to 3: chunk 3, 3 to 0: chunk 0 | 12 |
| 5 | all-gather | 0 to 1: chunk 0, 1 to 2: chunk 1, 2 to 3: chunk 2, 3 to 0: chunk 3 | 12 |
| 6 | all-gather | 0 to 1: chunk 3, 1 to 2: chunk 0, 2 to 3: chunk 1, 3 to 0: chunk 2 | 12 |

Each step moves every chunk once, so the largest chunk sets the critical bytes
of the step. The ring takes 2(n - 1) = 6 steps and 6 x 12 = 72 critical path
bytes.

## The tree and the double tree, step by step

The trees follow `ncclGetBtree` and `ncclGetDtree` in NCCL
`src/graph/trees.cc`, master 351f33fd, read on 2026-11-27. Rank 0 is the
root. Its one child is the largest power of two below n. A rank r > 0 with the
lowest set bit b has the parent `(r ^ b) | 2b`, or `r ^ b` when that value is
not a rank. No rank has an odd rank as its parent, so every odd rank is a
leaf.

The tree schedule moves the whole buffer, and it has no pipeline. In reduce
step t, every rank at depth D - t + 1 sends its partial sum to its parent. In
broadcast step t, every rank at depth t - 1 copies the sum to each child. The
tree depth D is `ceil(log2 n)`, so the tree takes 2D steps. A parent with two
children receives two buffers in one reduce step.

The double tree adds a second tree with the same shape. For an even n, the
second tree is the mirror: position p goes to rank n - 1 - p. For an odd n, it
is a shift: position p goes to rank (p + 1) mod n. The first tree carries the
first `ceil(S / 2)` elements, and the second tree carries the rest. Both trees
run in the same 2D steps.

For n = 4, the first tree goes from root 0 to rank 2 and then to the leaves 1
and 3. The second tree goes from root 3 to rank 1 and then to the leaves 2
and 0. This is the simulator output for S = 10 elements. Chunk 0 is
`[0, 5)` on the first tree, and chunk 1 is `[5, 10)` on the second tree, 20
bytes each.

| Step | Phase | Transfers, sender to receiver | Critical bytes |
|---:|---|---|---:|
| 1 | reduce | 1 to 2: chunk 0, 3 to 2: chunk 0, 0 to 1: chunk 1, 2 to 1: chunk 1 | 40 |
| 2 | reduce | 2 to 0: chunk 0, 1 to 3: chunk 1 | 20 |
| 3 | broadcast | 0 to 2: chunk 0, 3 to 1: chunk 1 | 20 |
| 4 | broadcast | 2 to 1: chunk 0, 2 to 3: chunk 0, 1 to 2: chunk 1, 1 to 0: chunk 1 | 40 |

In step 1, rank 2 receives chunk 0 from two children, 40 bytes in all. The
double tree takes 4 steps and 120 critical path bytes. The ring takes 6 steps
and 72 bytes for the same buffer.

The NCCL 2.4 blog makes two statements about the two trees. First, "There
might be one rank which is a leaf on both trees". Second, "no rank is a node
on both trees." A node is a rank with a child. The tests check both
statements for each n from 2 to 16:

- For every even n, the second statement holds. The mirror sends the even
  ranks, the nodes of the first tree, onto the odd ranks.
- For every odd n, the second statement fails for one rank. The shift of NCCL
  makes rank 0 a node in both trees.
- For every n, no rank is a leaf in both trees. The first statement allows
  this result.

The reason for an odd n is a count. Each tree of this shape has (n + 1) / 2
nodes when n is odd. Two trees need n + 1 node places, but only n ranks exist.

## Why the ring is bandwidth-optimal and the tree has a logarithmic latency

The closed forms below come from the counts of the simulator. The tests hold
each form equal to the counts for n = 2 to 16 and for S = 1 to 33, 97, 255 and
1000 elements. They also hold for n = 32 and 64, the ranks of 4 and 8 nodes.
The simulator accepts at most 64 ranks, so the 16-node rows of the model use
the closed forms alone. Here e is the element size in bytes, and L is
`ceil(log2 n)`.

| Algorithm | Steps | Critical path bytes |
|---|---|---|
| ring | 2(n - 1) | 2(n - 1) ceil(S / n) e |
| tree | 2L | 2 F(n) S e |
| double tree | 2L | 2 F(n) ceil(S / 2) e |

F(n) adds, over the levels of the tree, the most children of one rank on that
level. The root has one child. Every lower level has a rank with two children,
with one exception. When n - 1 is a power of two and n is 3 or more, the child
of the root has one child. So F(n) is 2L - 1, or 2L - 2 in that case.

When 2n divides S, the critical path bytes are c x M for a message of M bytes.
This table gives the steps and c of each algorithm:

| n | Ring steps | Ring c | Tree steps | Tree c | Double tree steps | Double tree c | F(n) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 2 | 2 | 2 | 1 | 1 |
| 3 | 4 | 4/3 | 4 | 4 | 4 | 2 | 2 |
| 4 | 6 | 3/2 | 4 | 6 | 4 | 3 | 3 |
| 5 | 8 | 8/5 | 6 | 8 | 6 | 4 | 4 |
| 8 | 14 | 7/4 | 6 | 10 | 6 | 5 | 5 |
| 9 | 16 | 16/9 | 8 | 12 | 8 | 6 | 6 |
| 16 | 30 | 15/8 | 8 | 14 | 8 | 7 | 7 |

The bandwidth bound comes from the PERFORMANCE.md page of nccl-tests. Each
element needs n - 1 additions and n assignments. Each operation needs one
transfer, except one assignment at most: the first output can stay on the rank
of the last input. Thus each element needs 2(n - 1) transfers.

The n ranks share these transfers, so one rank moves at least 2(n - 1) / n x M
bytes. The ring moves exactly that share when n divides S. The tests show that
no schedule here moves less. Thus the ring is bandwidth-optimal.

The trees take 2L steps, and the ring takes 2(n - 1) steps. For 16 ranks, that
is 8 steps against 30. For 128 ranks, it is 14 steps against 254. Thus the
latency term of a tree grows with log2 n, and the latency term of the ring
grows with n. The NCCL 2.4 blog calls this "a logarithmic latency".

In this step model, the tree is not latency-optimal. A rank can send and
receive several buffers in one step. Thus a direct schedule needs 1 step:
every rank sends its whole buffer to every other rank, and each receiver adds
it. The tests run this schedule, and every rank matches `numpy.sum`. But each
rank moves (n - 1) x M bytes in that step.

A tree and the ring take equal time at the crossover size:

```text
M* = (ring steps - tree steps) x alpha / ((c_tree - c_ring) x beta)
```

Below M*, the tree takes less time. For n = 2, the double tree and the ring
have equal counts. For n = 3, the ring takes no more steps than a tree. Thus
these two rank counts have no crossover. For one declared A100 node, n = 8,
alpha is 0.6 us and beta is 1 / (300 GB/s). Then M* = 8 x 0.6 us x 300 GB/s /
3.25, about 443,077 bytes or 432.7 KiB.

The NCCL 2.4 blog also gives the volume of data for two trees. It states:
"each rank will at most receive half of the data twice and send half of the
data twice". The simulator agrees in each phase, reduce or broadcast: one rank
sends at most two halves and receives at most two halves. Over the whole
double tree, one rank sends at most S + 2 ceil(S / 2) elements. That is 2S for
an even S and n of 4 or more.

But the critical path bytes are larger, F(n) S for an even S, because the
levels of the tree work one after another. The tree kernel of NCCL moves the
data of each channel in chunks. Thus its levels can work on different chunks
at the same time. This lab does not simulate chunks.

## busbw against algbw

nccl-tests reports two rates for an all-reduce of S bytes in time t.
`AllReduceGetBw` in `src/all_reduce.cu` computes algbw = S / t and busbw =
algbw x 2(n - 1) / n, with 1 GB = 10^9 bytes.

nccl-tests takes the factor 2(n - 1) / n from the bound above: each element
needs 2(n - 1) transfers, and n links share them. PERFORMANCE.md states that
this bound is "independent of the algorithm used (ring, tree, or other) as
long as they use point-to-point operations (send/receive)". The simulated
ring meets the bound when n divides S. In the simulated ring, each rank
sends 2(n - 1) chunks of S / n bytes. `ring_send_factor` reads that share off
the byte counts of the simulator. The tests hold it equal to 2(n - 1) / n for
each n from 2 to 16. Thus a ring whose ranks send at link rate B takes t =
2(n - 1) / n x S / B, and busbw gives back B.

nccl-tests applies the same factor to every algorithm. For a tree run, busbw
is the link rate that a ring needs to finish in the same time. It is not a
count of the bytes of the tree. In this model, a double tree with no alpha
term shows busbw = B x (2(n - 1) / n) / F(n).

## The topology model and its limits

These are the declared inputs. The config file names the URL, the date and
the quoted words of each source. Each value has the status `declared`, and no
value is a measurement.

| System | Input | Value | Source |
|---|---|---:|---|
| A100 | GPUs per node | 8 | DGX A100 User Guide |
| A100 | NVLink links per GPU | 12 | Ampere architecture blog |
| A100 | Rate of one NVLink link in each direction | 25 GB/s | Ampere architecture blog |
| A100 | NVLink rate of one GPU, both directions | 600 GB/s | A100 product page |
| A100 | NVSwitch GPU-to-GPU rate | 600 GB/s | DGX A100 User Guide |
| A100 | HDR InfiniBand 4x port rate | 200 Gb/s | Wikipedia InfiniBand rate table |
| A100 | InfiniBand ports per node | 8 | DGX A100 User Guide |
| H100 | GPUs per node | 8 | DGX H100/H200 User Guide |
| H100 | NVLink links per GPU | 18 | Hopper architecture blog |
| H100 | Rate of one NVLink link in each direction | 25 GB/s | Hopper architecture blog |
| H100 | NVLink rate of one GPU, both directions | 900 GB/s | H100 product page |
| H100 | NVSwitch GPU-to-GPU rate | 900 GB/s | DGX H100/H200 User Guide |
| H100 | NDR InfiniBand 4x port rate | 400 Gb/s | Wikipedia InfiniBand rate table |
| H100 | InfiniBand ports per node | 8 | DGX H100/H200 User Guide |
| Both | Latency of one step on NVLink | 0.6 us | NCCL v2.21.5-1 tuning.cc |
| Both | Latency of one step on the network | 2.7 us | NCCL v2.21.5-1 tuning.cc |

The two latencies are the LL values of the Ring column in the `hwLat` table
of NCCL `tuning.cc`. That file states "Latencies in us". NCCL release
v2.29.7-1 keeps the same two values.

The loader ties the inputs together:

- Links x the rate of one link x 2 must equal the NVLink rate of one GPU.
  Thus 12 x 25 x 2 = 600 GB/s for A100, and 18 x 25 x 2 = 900 GB/s for H100.
- The NVSwitch rate must equal that NVLink rate.
- HDR must be 200 Gb/s, and NDR must be 400 Gb/s.

The model gives each placement one alpha and one beta:

- One node of 8 GPUs: alpha is 0.6 us. Beta is one over the NVLink rate of one
  GPU in one direction, 300 GB/s for A100 and 450 GB/s for H100.
- N nodes, for N from 2 to 16: alpha is 2.7 us. Beta is one over the smaller
  of the NVLink rate and the network rate of a node. The network rate is 8
  ports x 25 GB/s = 200 GB/s for HDR, and 8 x 50 GB/s = 400 GB/s for NDR.

This is part of the predicted table. `model` prints all 21 sizes from 1 KiB to
1 GiB. The times are in microseconds, and busbw is in GB/s.

| System | Nodes | Ranks | Bytes | Ring time | Ring busbw | Double tree time | Double tree busbw | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| a100-nvswitch-hdr | 1 | 8 | 1024 | 8.4 | 0.2 | 3.6 | 0.5 | double_tree |
| a100-nvswitch-hdr | 1 | 8 | 1048576 | 14.5 | 126.4 | 21.1 | 87.1 | ring |
| a100-nvswitch-hdr | 1 | 8 | 1073741824 | 6271.9 | 299.6 | 17899.3 | 105.0 | ring |
| a100-nvswitch-hdr | 2 | 16 | 1024 | 81.0 | 0.0 | 21.6 | 0.1 | double_tree |
| a100-nvswitch-hdr | 2 | 16 | 1048576 | 90.8 | 21.6 | 58.3 | 33.7 | double_tree |
| a100-nvswitch-hdr | 2 | 16 | 1073741824 | 10147.3 | 198.4 | 37602.6 | 53.5 | ring |
| a100-nvswitch-hdr | 4 | 32 | 1024 | 167.4 | 0.0 | 27.0 | 0.1 | double_tree |
| a100-nvswitch-hdr | 4 | 32 | 1048576 | 177.6 | 11.4 | 74.2 | 27.4 | double_tree |
| a100-nvswitch-hdr | 4 | 32 | 1073741824 | 10569.3 | 196.8 | 48345.4 | 43.0 | ring |
| a100-nvswitch-hdr | 8 | 64 | 1024 | 340.2 | 0.0 | 32.5 | 0.1 | double_tree |
| a100-nvswitch-hdr | 8 | 64 | 1048576 | 350.5 | 5.9 | 90.1 | 22.9 | double_tree |
| a100-nvswitch-hdr | 8 | 64 | 1073741824 | 10909.8 | 193.8 | 59088.2 | 35.8 | ring |
| a100-nvswitch-hdr | 16 | 128 | 1024 | 685.8 | 0.0 | 37.9 | 0.1 | double_tree |
| a100-nvswitch-hdr | 16 | 128 | 1048576 | 696.2 | 3.0 | 106.0 | 19.6 | double_tree |
| a100-nvswitch-hdr | 16 | 128 | 1073741824 | 11339.3 | 187.9 | 69831.0 | 30.5 | ring |
| h100-nvswitch-ndr | 1 | 8 | 1024 | 8.4 | 0.2 | 3.6 | 0.5 | double_tree |
| h100-nvswitch-ndr | 1 | 8 | 1048576 | 12.5 | 147.1 | 15.3 | 120.3 | ring |
| h100-nvswitch-ndr | 1 | 8 | 1073741824 | 4184.1 | 449.1 | 11934.1 | 157.5 | ring |
| h100-nvswitch-ndr | 2 | 16 | 1024 | 81.0 | 0.0 | 21.6 | 0.1 | double_tree |
| h100-nvswitch-ndr | 2 | 16 | 1048576 | 85.9 | 22.9 | 40.0 | 49.2 | double_tree |
| h100-nvswitch-ndr | 2 | 16 | 1073741824 | 5114.2 | 393.7 | 18812.1 | 107.0 | ring |
| h100-nvswitch-ndr | 4 | 32 | 1024 | 167.4 | 0.0 | 27.0 | 0.1 | double_tree |
| h100-nvswitch-ndr | 4 | 32 | 1048576 | 172.5 | 11.8 | 50.6 | 40.2 | double_tree |
| h100-nvswitch-ndr | 4 | 32 | 1073741824 | 5368.3 | 387.5 | 24186.2 | 86.0 | ring |
| h100-nvswitch-ndr | 8 | 64 | 1024 | 340.2 | 0.0 | 32.4 | 0.1 | double_tree |
| h100-nvswitch-ndr | 8 | 64 | 1048576 | 345.4 | 6.0 | 61.2 | 33.7 | double_tree |
| h100-nvswitch-ndr | 8 | 64 | 1073741824 | 5625.0 | 375.8 | 29560.3 | 71.5 | ring |
| h100-nvswitch-ndr | 16 | 128 | 1024 | 685.8 | 0.0 | 37.8 | 0.1 | double_tree |
| h100-nvswitch-ndr | 16 | 128 | 1048576 | 691.0 | 3.0 | 71.9 | 28.9 | double_tree |
| h100-nvswitch-ndr | 16 | 128 | 1073741824 | 6012.6 | 354.4 | 34934.4 | 61.0 | ring |

In this model, the double tree is faster at 1 KiB for every placement, and the
ring is faster at 1 GiB for every placement. For one A100 node at 1 GiB, the
ring shows 299.6 GB/s, near the 300 GB/s of NVLink. For 16 A100 nodes, the
ring shows 187.9 GB/s against the 200 GB/s of the eight HDR ports. The
latency of its 254 steps causes that gap.

These are the crossover sizes of the double tree and the ring. Below each
size, the model gives the double tree less time:

| System | Nodes | Ranks | Crossover bytes | Crossover KiB |
|---|---:|---:|---:|---:|
| a100-nvswitch-hdr | 1 | 8 | 443077 | 432.7 |
| a100-nvswitch-hdr | 2 | 16 | 2318049 | 2263.7 |
| a100-nvswitch-hdr | 4 | 32 | 3975929 | 3882.7 |
| a100-nvswitch-hdr | 8 | 64 | 6816332 | 6656.6 |
| a100-nvswitch-hdr | 16 | 128 | 11765106 | 11489.4 |
| h100-nvswitch-ndr | 1 | 8 | 664615 | 649.0 |
| h100-nvswitch-ndr | 2 | 16 | 4636098 | 4527.4 |
| h100-nvswitch-ndr | 4 | 32 | 7951858 | 7765.5 |
| h100-nvswitch-ndr | 8 | 64 | 13632664 | 13313.1 |
| h100-nvswitch-ndr | 16 | 128 | 23530213 | 22978.7 |

The model has these limits:

1. It is a model. No NCCL, GPU, NVLink, NVSwitch or InfiniBand link took
   part, and the lab timed nothing.
2. The tree kernel of NCCL in `src/device/all_reduce.h` loops over the
   chunks of each channel. Thus the levels of an NCCL tree can work on
   different chunks at the same time. This lab does not simulate chunks or
   channels, so the tree rows overstate the time of an NCCL tree for large
   messages.
3. NCCL picks a protocol, LL, LL128 or Simple, for each size. The model uses
   the LL latencies for every size, and the full link rate for every byte.
4. The model is synchronous, so each step waits for its slowest transfer. The
   tuning code of NCCL v2.29.7-1 charges the network latency on 2(N - 1) ring
   steps only. For N >= 2, it charges each other ring step the larger of the
   NVLink latency and a network overhead. By default, `getNetOverhead` gives
   1 us, or 2 us on an AMD x86 CPU.
5. Both overheads exceed the 0.6 us of NVLink. Thus for 16 nodes, that NCCL
   rule gives 224 x 1 + 30 x 2.7 = 305.0 us, or 224 x 2 + 30 x 2.7 = 529.0 us.
   This model gives 254 x 2.7 = 685.8 us. The comparison leaves out two NCCL
   terms: a base latency and the latency of the network graph.
6. For two or more nodes, the model prices each tree step as if the step
   crosses the network. The tests show that some tree steps stay inside the
   nodes, so the model overstates the tree time.
7. The tuning code of NCCL prices a tree all-reduce at
   2((n / N - 1) x intraLat + log2(N) x interLat). That formula fits trees
   between nodes and a chain of GPUs inside each node. This lab builds flat
   trees over all ranks.
8. The Hopper blog states that third-generation NVSwitch can reduce data in
   the switch. The model leaves out that path.
9. The model leaves out congestion, PCIe, the time of the GPU kernels and the
   base latency of each call.

## The report and the verifier

`model --output` writes one sealed report. The report holds these sections:

- 315 checked runs: 3 algorithms x 15 rank counts x 7 buffer lengths, with
  the counts and the closed forms of each run. The lengths are 1, 3, 7, 16,
  31, 64 and 97 elements.
- The three worked examples of n = 4 and S = 10, step by step.
- Both NCCL trees and their node sets for n = 2 to 16.
- The alpha and beta coefficients, and the crossovers for one node of each
  system.
- The busbw factor and the share that a ring rank sends.
- The full prediction table and its crossovers.

The report holds no clock, no host name and no time. Thus each build from the
pinned config gives the same bytes. The `report_sha256` seal of the report from
`config/day-83-collective-model.json` is
`7cfd094964271a06e09ea1f553aa47d45d1213517cd3ea24b205fb640820e7ca`. It is a
SHA-256 over the other report fields, not over the file bytes. The seal
detects drift. It is not a signature, and it proves nothing about NCCL or a
GPU.

The verifier recomputes each section with its own code:

1. It builds the trees of NCCL from the parent rule `(r ^ b) | 2b` alone.
2. It runs every schedule again in pure Python on exact integers, with packed
   contribution counts.
3. It draws the inputs again from the declared NumPy stream, and it hashes
   them with `struct` and `hashlib`.
4. It computes the closed forms, the crossovers and the table in fractions
   from the raw config values.
5. Last, it requires that the report equals a fresh build of the lab code,
   byte for byte.

The tests reseal 21 tampered reports. Each report fails at the field that the
test names. One test changes a config value to another valid value. That
report fails at the first prediction row that depends on the value.

## Tests and CI

The tests are `tests/test_collective_*.py`, and they need NumPy only. The CI
job `collective-model-contracts` runs the tests with NumPy and without torch,
and it fails when a test skips. Then the installed command simulates two
schedules and builds the report of the pinned config. The job requires the
digest above, and it verifies the report. CI run 47670874153 on commit
`09ad4e7d` passed that job on 2026-12-06.

## Sources outside the config

The config file names the sources of its declared inputs. The guide also
uses these public pages, read on 2026-11-27:

- NCCL `src/graph/trees.cc` and `src/device/all_reduce.h` at master
  351f33fd087e0c4d0cfb99f1c61dc13da7996c28:
  <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc>
- NCCL `src/graph/tuning.cc` at release v2.29.7-1:
  <https://github.com/NVIDIA/nccl/blob/v2.29.7-1/src/graph/tuning.cc>
- The NCCL 2.4 blog, "Massively Scale Your Deep Learning Training with NCCL
  2.4":
  <https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>
- The nccl-tests pages `doc/PERFORMANCE.md`, `src/all_reduce.cu` and
  `README.md` at master 826b3e67e00e479cba37196806a5e310bf1adb20:
  <https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md>

## What Ajay must still do

- Ajay must still watch GPU MODE Lecture 17 and the NCCL talk by Sylvain
  Jeaugey.
- Ajay must still rent a multi-GPU host and run nccl-tests on it. The
  nccl-tests README shows `./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8`
  for one node of 8 GPUs. For the sizes of this model, Ajay can use
  `-b 1024 -e 1G -f 2`.
- Ajay must still compare the busbw that nccl-tests reports with the busbw of
  this model, and name the limits above that explain each gap.
- Ajay must still read the log of the first run of the CI job
  `collective-model-contracts`.
