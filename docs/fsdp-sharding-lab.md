# FSDP sharding and ZeRO memory in the Day 84 lab

Day 84 of the curriculum has two talks. The first is "PyTorch Distributed:
Towards Large Scale Training". The second is the SHARCNET HPC talk "Too Big
to Train: Large model training in PyTorch with Fully Sharded Data Parallel".
The tracker note is "DDP vs FSDP vs RPC. Where each is appropriate. The
gradient bucketing mechanism." The hands-on task is "Train a small model with
DDP on 2 GPUs. Measure scaling efficiency - it will not be 2x. Explain why."
This lab is the model half of Day 84. The plan date was 2026-11-27, and the
lab code dates from 2026-11-28.

This host has no NVIDIA GPU, CUDA or NCCL. The lab does these steps instead:

1. It models the bytes of model states that one rank holds under DDP and
   ZeRO stages 1, 2 and 3. The byte counts come from the ZeRO paper.
2. It derives the elements that one rank sends in one training step under
   each strategy.
3. It simulates how FSDP splits the parameters of a model, with the padding.
   Then it compares the simulation with torch FSDP in CPU processes with gloo.
4. It writes a table of where DDP, FSDP and RPC fit, with the declared rule
   for each row.
5. It seals one report, and an independent verifier checks the report.

Nothing here ran on a GPU. The memory numbers are a model of model states
only: parameters, gradients and optimizer states. They do not include
activations, temporary buffers or memory fragmentation. The torch check ran
in CPU processes and shows the layout of the shards only.

Ajay must still watch both talks. Ajay must still train a small model with
DDP on 2 GPUs, measure its scaling efficiency and explain why it is not 2x.
This guide does not replace the talks or that run.

## The declared bytes per parameter

Section 3.1 of the ZeRO paper by Rajbhandari, Rasley, Ruwase and He
(arXiv:1910.02054) gives the bytes for mixed-precision training with Adam.
The paper writes "Mixed-precision Adam has K=12." The config file
`config/day-84-fsdp-model.json` declares each count with its section and the
words of the paper.

| Family | Bytes per parameter | First stage that shards it |
|---|---:|---|
| Parameters, fp16 | 2 | ZeRO-3 |
| Gradients, fp16 | 2 | ZeRO-2 |
| Optimizer states, fp32 copy, momentum and variance | 12 | ZeRO-1 |

The total is 16 bytes for each parameter. The paper uses GB for 10^9 bytes,
and this guide uses the same unit.

## What each strategy shards

Psi is the parameter count, and N is the world size.

| Strategy | Paper name | FSDP name | Sharded families | Bytes on one rank |
|---|---|---|---|---|
| DDP | baseline DP | `NO_SHARD` | none | 16 Psi |
| ZeRO-1 | Pos | none | optimizer states | 4 Psi + 12 Psi / N |
| ZeRO-2 | Pos+g | `SHARD_GRAD_OP` | gradients, optimizer states | 2 Psi + 14 Psi / N |
| ZeRO-3 | Pos+g+p | `FULL_SHARD` | all three families | 16 Psi / N |

FSDP has no strategy for stage 1. In torch, `ZeroRedundancyOptimizer` on top
of DDP gives stage 1. `SHARD_GRAD_OP` keeps sharded parameters between steps.
It gathers whole parameters before the forward pass and keeps them to the end
of the backward pass. Thus its peak holds the 2 Psi of whole parameters, as
ZeRO-2 does.

The ZeRO-1 values of this lab follow Pos in the paper. The memory table
below pads them as one flat parameter, so each rank holds ceil(Psi / N)
elements of the optimizer states. The volume model counts one
reduce-scatter and one all-gather for them. That is not the layout or the
schedule of `ZeroRedundancyOptimizer`. Its torch 2.15.0 source states "Sort
the parameters by size (largest first)" and "Greedily add the parameter to
rank with smallest size so far". Thus it puts each whole parameter on one
rank and adds no padding, so two ranks can hold different counts. With it,
DDP all-reduces the gradients, and after the step "each rank will broadcast
its parameters to all other peers".

The byte split is the split of the paper. A real FSDP run with a
mixed-precision policy keeps other data types. This model does not show them.

## Per-rank memory of model states

`ai_journey.fsdp_memory` applies the rule in two forms. `paper_bytes` uses
the formula of the paper with real division. `padded_bytes` pads the flat
parameter to a multiple of N, as FSDP does. Then each rank holds
ceil(Psi / N) elements of each sharded family. The two forms differ by less
than 16 bytes on one rank. The table gives `padded_bytes` in GB on one rank.

| Parameters | World size | DDP | ZeRO-1 | ZeRO-2 | ZeRO-3 |
|---|---:|---:|---:|---:|---:|
| 125M | 8 | 2.000 | 0.688 | 0.469 | 0.250 |
| 125M | 16 | 2.000 | 0.594 | 0.359 | 0.125 |
| 125M | 32 | 2.000 | 0.547 | 0.305 | 0.062 |
| 125M | 64 | 2.000 | 0.523 | 0.277 | 0.031 |
| 125M | 128 | 2.000 | 0.512 | 0.264 | 0.016 |
| 125M | 256 | 2.000 | 0.506 | 0.257 | 0.008 |
| 125M | 512 | 2.000 | 0.503 | 0.253 | 0.004 |
| 125M | 1024 | 2.000 | 0.501 | 0.252 | 0.002 |
| 1.3B | 8 | 20.800 | 7.150 | 4.875 | 2.600 |
| 1.3B | 16 | 20.800 | 6.175 | 3.738 | 1.300 |
| 1.3B | 32 | 20.800 | 5.688 | 3.169 | 0.650 |
| 1.3B | 64 | 20.800 | 5.444 | 2.884 | 0.325 |
| 1.3B | 128 | 20.800 | 5.322 | 2.742 | 0.162 |
| 1.3B | 256 | 20.800 | 5.261 | 2.671 | 0.081 |
| 1.3B | 512 | 20.800 | 5.230 | 2.636 | 0.041 |
| 1.3B | 1024 | 20.800 | 5.215 | 2.618 | 0.020 |
| 7B | 8 | 112.000 | 38.500 | 26.250 | 14.000 |
| 7B | 16 | 112.000 | 33.250 | 20.125 | 7.000 |
| 7B | 32 | 112.000 | 30.625 | 17.062 | 3.500 |
| 7B | 64 | 112.000 | 29.312 | 15.531 | 1.750 |
| 7B | 128 | 112.000 | 28.656 | 14.766 | 0.875 |
| 7B | 256 | 112.000 | 28.328 | 14.383 | 0.438 |
| 7B | 512 | 112.000 | 28.164 | 14.191 | 0.219 |
| 7B | 1024 | 112.000 | 28.082 | 14.096 | 0.109 |
| 70B | 8 | 1120.000 | 385.000 | 262.500 | 140.000 |
| 70B | 16 | 1120.000 | 332.500 | 201.250 | 70.000 |
| 70B | 32 | 1120.000 | 306.250 | 170.625 | 35.000 |
| 70B | 64 | 1120.000 | 293.125 | 155.312 | 17.500 |
| 70B | 128 | 1120.000 | 286.562 | 147.656 | 8.750 |
| 70B | 256 | 1120.000 | 283.281 | 143.828 | 4.375 |
| 70B | 512 | 1120.000 | 281.641 | 141.914 | 2.188 |
| 70B | 1024 | 1120.000 | 280.820 | 140.957 | 1.094 |

This is a model of model states, not a measurement. A size whose model
states fit in a device can still fail to fit. A run also needs memory for
activations, temporary buffers, fragmentation and the CUDA context.

### The paper check

The model gives the 4 values of Figure 1 and the 54 values of Table 1 of the
paper. Each printed value is within one unit of its last printed digit of
the model value. For example, the model gives 4187.5 GB for the 1T model
under Pos at DP degree 64, and the paper prints 4187.

The check finds 34 exact values, 16 rounded values and 8 truncated values.
Rounding half up gives each rounded value. Only cutting the digits gives
each truncated value. Cutting the digits also gives 8 of the 16 rounded
values. Thus these 8 values do not show which rule the paper used.

The model also agrees with the Day 57 planner in `zero_planning` when the
planner uses the same split of 2, 2 and 12 bytes. For the Day 57 decoder of
6,738,415,616 parameters, the largest Day 57 rank holds the `padded_bytes`
of this model.

## Communication volume of one step

`ai_journey.fsdp_comm` counts the elements that one rank sends in one
training step. Section 7 of the paper gives 2 Psi for DDP and stage 2 and
3 Psi for stage 3. These counts are the limits of a ring at a large N. The
derivation has five steps:

1. A ring reduce-scatter splits Psi elements into N chunks of Psi / N. In
   each of N - 1 steps, a rank sends one chunk and adds the chunk that it
   receives. A rank sends (N - 1) / N x Psi elements.
2. A ring all-gather starts with one chunk on each rank. In each of N - 1
   steps, a rank forwards one chunk. A rank sends (N - 1) / N x Psi elements.
3. DDP all-reduces the gradients with one reduce-scatter and one all-gather.
   That is 2 (N - 1) / N x Psi.
4. Stages 1 and 2 reduce-scatter the gradients. After the optimizer step,
   they all-gather the updated parameters. That is also 2 (N - 1) / N x Psi.
5. Stage 3 all-gathers the parameters before the forward pass and frees
   them. It all-gathers them again before the backward pass. Then it
   reduce-scatters the gradients. That is 3 (N - 1) / N x Psi, 1.5 times
   DDP at every N.

The factor is the count of elements that one rank sends, divided by Psi.

| World size | DDP, ZeRO-1, ZeRO-2 | ZeRO-3 |
|---:|---:|---:|
| 8 | 1.7500 | 2.6250 |
| 16 | 1.8750 | 2.8125 |
| 32 | 1.9375 | 2.9062 |
| 64 | 1.9688 | 2.9531 |
| 128 | 1.9844 | 2.9766 |
| 256 | 1.9922 | 2.9883 |
| 512 | 1.9961 | 2.9941 |
| 1024 | 1.9980 | 2.9971 |

With padding, one collective sends (N - 1) x ceil(Psi / N) elements from each
rank. The `distributed_capacity` ring counts in the same way. A byte count
multiplies the elements by 2, the fp16 width. The table gives the GB that one
rank sends in one step.

| Parameters | World size | DDP, ZeRO-1, ZeRO-2 | ZeRO-3 |
|---|---:|---:|---:|
| 125M | 8 | 0.438 | 0.656 |
| 125M | 16 | 0.469 | 0.703 |
| 125M | 32 | 0.484 | 0.727 |
| 125M | 64 | 0.492 | 0.738 |
| 125M | 128 | 0.496 | 0.744 |
| 125M | 256 | 0.498 | 0.747 |
| 125M | 512 | 0.499 | 0.749 |
| 125M | 1024 | 0.500 | 0.749 |
| 1.3B | 8 | 4.550 | 6.825 |
| 1.3B | 16 | 4.875 | 7.312 |
| 1.3B | 32 | 5.038 | 7.556 |
| 1.3B | 64 | 5.119 | 7.678 |
| 1.3B | 128 | 5.159 | 7.739 |
| 1.3B | 256 | 5.180 | 7.770 |
| 1.3B | 512 | 5.190 | 7.785 |
| 1.3B | 1024 | 5.195 | 7.792 |
| 7B | 8 | 24.500 | 36.750 |
| 7B | 16 | 26.250 | 39.375 |
| 7B | 32 | 27.125 | 40.688 |
| 7B | 64 | 27.562 | 41.344 |
| 7B | 128 | 27.781 | 41.672 |
| 7B | 256 | 27.891 | 41.836 |
| 7B | 512 | 27.945 | 41.918 |
| 7B | 1024 | 27.973 | 41.959 |
| 70B | 8 | 245.000 | 367.500 |
| 70B | 16 | 262.500 | 393.750 |
| 70B | 32 | 271.250 | 406.875 |
| 70B | 64 | 275.625 | 413.438 |
| 70B | 128 | 277.812 | 416.719 |
| 70B | 256 | 278.906 | 418.359 |
| 70B | 512 | 279.453 | 419.180 |
| 70B | 1024 | 279.727 | 419.590 |

These numbers are volumes, not times. No bandwidth, latency, overlap or
bucket count enters them, and no collective ran at this scale.

The Day 57 schedule in `zero_planning` differs for two stages. For stage 1,
it counts an all-reduce and an all-gather. That is the schedule of
`ZeroRedundancyOptimizer` on top of DDP. For stage 3, it counts one
parameter all-gather. That schedule keeps the gathered parameters from the
forward pass to the backward pass.

## FSDP sharding of a toy model

The toy model has three layers: `Linear(5, 3)`, `LayerNorm(3)` and
`Linear(3, 7)`. It holds 52 elements. In registration order, element i has
the value (i + 1) / 256. Each value is exact in float32, so a shard compares
with torch bit for bit.

FSDP1 keeps the parameters of one wrapped unit in one `FlatParameter`. The
torch 2.15.0 source gives these steps:

1. Flatten the parameters of the unit in registration order.
2. With `use_orig_params=True`, put padding before each parameter, so that
   the parameter starts at a multiple of 16 bytes. Then pad the end to a
   multiple of N. This padding holds the value 42.
3. Split the flat parameter as `torch.chunk` does. Each rank gets a chunk of
   ceil(numel / N) elements.
4. Fill a short or empty last chunk with zeros up to the chunk size. FSDP
   records that count as `_shard_numel_padded`.

FSDP2 `fully_shard` does not flatten. It splits each parameter on dimension
0 as `torch.chunk` does. It pads each local part with zero rows up to
ceil(rows / N).

Here is one example at world size 3 with one FSDP1 unit. The flat parameter
has 52 elements, so each rank gets a chunk of 18 elements. Rank 2 holds the
last 16 elements and 2 zeros. Its record for `2.weight` is
`[True, 0, 9, 12, 20]`. The five fields are `in_shard`, `offset_in_shard`,
`numel_in_shard` and the first and last element of the parameter in the
shard. Thus the shard holds elements 12 to 20 of `2.weight` from offset 0.

The table gives the padding elements that each case holds over all ranks.

| Case | World size 2 | World size 3 | World size 4 |
|---|---:|---:|---:|
| `fsdp1-full-shard` | 0 | 2 | 0 |
| `fsdp1-shard-grad-op` | 0 | 2 | 0 |
| `fsdp1-no-shard` | 0 | 0 | 0 |
| `fsdp1-per-layer` | 0 | 2 | 4 |
| `fsdp1-aligned` | 8 | 8 | 8 |
| `fsdp2-per-parameter` | 12 | 8 | 12 |

`fsdp1-aligned` holds 8 padding elements at each world size: 7 before
parameters and 1 at the end. `fsdp1-per-layer` pads each unit on its own.
`fsdp2-per-parameter` pads each parameter whose row count is not a multiple
of N, so it holds the most padding at world sizes 2 and 4.

### The check against torch

`ai_journey.fsdp_probe` starts one CPU worker process for each rank. Each
worker owns a gloo process group through `ddp_runtime.process_group`, the
helper of the DDP lab. It wraps the toy model in each of the six declared
cases and records what torch holds on its rank. It also runs one forward and
backward pass. `compare_receipts` puts each rank record beside the simulated
record.

One run on this host on 2026-11-28 at 14:36 IST used torch 2.15.0 on CPU
with gloo. It used the config with the SHA-256
`e43c004d7ec27803720d878e2da0b67753e8c382bd71e09bdc5b223bf821f675`. All 54
rank records matched the simulation: 12 at world size 2, 18 at world size 3
and 24 at world size 4. A match needs the same JSON type in each field and
the same bits in each float value. Each gradient had the layout of its
shard. Each loss agreed with the loss of an unwrapped copy within the
tolerance of 1e-6. In this run, the two losses were equal bit for bit.

The load averages were 8.15, 8.97 and 8.97 before the run and 9.42, 9.20
and 9.05 after it. The run measured no time, so these values only describe
the host. A loaded host makes timing and scaling numbers worse and noisier.
This lab reports no time, so the load does not change its numbers. The
sealed report of that run has the digest
`a6bb20bcd95b33cac0383fdbc500d379ce7db0244755f42e0b2c4b4281b889b5`.

This check shows the layout of the shards only. It measured no memory size
and no time. It used no GPU, CUDA, NCCL or second node.

## Where DDP, FSDP and RPC fit

The two talks cover DDP, FSDP and RPC. These notes do not quote the talks,
because Ajay must still watch them. Each row is a reading note on the topic,
and a declared rule from a public PyTorch page decides it.

| Approach | Each rank holds | Communication | Fits when | Decided by |
|---|---|---|---|---|
| DDP | a full replica of parameters, gradients and optimizer states | an all-reduce of the gradients in each step, one bucket at a time | the model states of one replica fit in one device | the DDP row of the memory model |
| FSDP | 1/N of the sharded families | all-gathers of parameters and reduce-scatters of gradients | one replica does not fit, and the sharded states fit at a declared world size | the ZeRO-3 row of the memory model |
| RPC | what the program puts on each worker, such as parameter-server state | remote calls between named workers and distributed autograd | the program is not one replicated data-parallel program | the structure of the program |

The rules come from these pages:

- DDP: "Use DistributedDataParallel (DDP), if your model fits in a single
  GPU but you want to easily scale up training using multiple GPUs." The
  PyTorch Distributed Overview states it.
- FSDP: "Use FullyShardedDataParallel (FSDP2) when your model cannot fit on
  one GPU." The same page states it.
- RPC: the RPC page states that the framework "provides mechanisms for
  multi-machine model training". It also names an API to "automatically
  differentiate models split across several machines".

The memory model decides the DDP and FSDP rows. It compares the model states
with the 32GB V100 of Table 1 of the paper, read as 32 x 10^9 bytes. The
rules compare model states only, so a fit is a necessary condition only. No
row makes a speed claim.

| Parameters | DDP replica, GB | Decision | ZeRO-1 | ZeRO-2 | ZeRO-3 |
|---|---:|---|---:|---:|---:|
| 125M | 2.000 | DDP | 8 | 8 | 8 |
| 1.3B | 20.800 | DDP | 8 | 8 | 8 |
| 7B | 112.000 | FSDP | 32 | 8 | 8 |
| 70B | 1120.000 | FSDP | none | none | 64 |

The last three columns give the smallest declared world size at which the
largest rank of that stage fits. The RPC page names parameter-server
training and distributed model parallel training. It also states "APIs in
the RPC package are stable and in maintenance mode." The memory model cannot
select RPC, because RPC depends on the structure of the program.

### Gradient bucketing in DDP

The DDP design note of PyTorch gives the bucketing steps:

1. At construction, the Reducer puts the parameter gradients into buckets.
   `bucket_cap_mb` sets the size limit of a bucket. The order is roughly the
   reverse order of `model.parameters()`.
2. During the backward pass, a hook marks each gradient as ready.
3. When all gradients of a bucket are ready, the Reducer starts an
   asynchronous all-reduce on that bucket.
4. Every process runs the all-reduces in bucket order.

The installed torch 2.15.0 source of DDP adds one detail to the note. With
the default `find_unused_parameters=False`, the source states "disable
initial bucketing by using maxsize (put all params in one bucket
initially)". It also states "After the first iteration, it's OK to rebuild
buckets". Thus the first iteration all-reduces every gradient in one bucket.
Then the Reducer builds the buckets again in the order of the real backward
pass, and later iterations use those buckets.

The bucket size sets the number of all-reduce calls. Without padding, it
does not change the volume. The volume model in this guide has no bucket
count.

## Build and check the report

```bash
python -m ai_journey.fsdp_cli model --config config/day-84-fsdp-model.json --output /tmp/fsdp-day84/model.json
python -m ai_journey.fsdp_cli verify --report /tmp/fsdp-day84/model.json --config config/day-84-fsdp-model.json
python -m ai_journey.fsdp_cli shard --config config/day-84-fsdp-model.json --output /tmp/fsdp-day84/shard.json
python -m ai_journey.fsdp_cli verify --report /tmp/fsdp-day84/shard.json --config config/day-84-fsdp-model.json
```

`model` prints the tables of this guide and writes a sealed report with the
label `declared_model`. `shard` runs the torch check and writes a report
with the label `torch_cpu_gloo_check`. A runner that a test gives to `main`
makes the label `synthetic_check`. `verify` builds each section again from
the config with other code and compares it with the report. It needs no
torch run.

The exit codes are:

- 0: the command succeeded.
- 1: the verifier rejected a report, the paper check failed, or a rank did
  not match the simulation. When the paper check fails or a rank does not
  match, `model` and `shard` still write the report. When the verifier
  rejects a report, the command writes nothing.
- 2: a usage error, an input that the command cannot read, an output that it
  refuses, or a failed worker.
- 3: this host cannot run torch FSDP on CPU with gloo. `shard` stops before
  it writes a byte.

## Evidence boundary

- The memory model covers model states only. It does not include
  activations, temporary buffers, fragmentation or the CUDA context.
- No GPU, CUDA, NCCL or second node ran for this lab. The lab measured no
  memory size and no time.
- The torch check shows the layout of the shards in CPU processes with gloo.
- Ajay must still watch "PyTorch Distributed: Towards Large Scale Training".
- Ajay must still watch "Too Big to Train: Large model training in PyTorch
  with Fully Sharded Data Parallel".
- Ajay must still train a small model with DDP on 2 GPUs, measure its scaling
  efficiency and explain why it is not 2x.

## Sources

- ZeRO paper, ar5iv HTML of arXiv:1910.02054:
  <https://ar5iv.labs.arxiv.org/html/1910.02054>
- PyTorch Distributed Overview:
  <https://docs.pytorch.org/tutorials/beginner/dist_overview.html>
- PyTorch Distributed RPC Framework:
  <https://docs.pytorch.org/docs/stable/rpc.html>
- PyTorch Distributed Data Parallel note:
  <https://docs.pytorch.org/docs/stable/notes/ddp.html>
- The installed torch 2.15.0 files `torch/distributed/fsdp/_flat_param.py`,
  `torch/distributed/fsdp/api.py`,
  `torch/distributed/fsdp/_fully_shard/_fsdp_param.py`,
  `torch/distributed/optim/zero_redundancy_optimizer.py` and
  `torch/nn/parallel/distributed.py`. The config pins each file by its
  SHA-256.
