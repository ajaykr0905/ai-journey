# Paged attention decode on the Apple GPU

Day 86 of the curriculum follows two talks by Woosuk Kwon. The first is the
SOSP '23 talk "Efficient Memory Management for LLM Serving with
PagedAttention". The second is the PyTorch talk "vLLM: Easy, Fast, and Cheap
LLM Serving for Everyone". Ajay must still watch both talks. This guide does
not summarize the talks, and it makes no claim about what they show.

The hands-on task of the day is to read the PagedAttention paper beside the
talk, to install vLLM and to serve a 1B model locally. This host has no vLLM
install, and this lab does not run vLLM. Ajay must still install vLLM and
serve a 1B model with it.

This lab builds the Apple GPU half of the day. It writes the decode step of
attention in Metal and runs it on the Apple GPU through
`torch.mps.compile_shader`. One run compares five sides on the same logical
rows:

1. P1, paged decode, at blocks of 8, 16 and 32 tokens. K and V live in a
   pool of physical blocks. A block table names the physical block of each
   logical block of a sequence, and the blocks sit in a shuffled order.
2. C1, contiguous decode. K and V of each sequence and head sit in one run
   of rows. C1 is P1 at 32 tokens with an address in place of the table
   read.
3. `torch.nn.functional.scaled_dot_product_attention` on the MPS device,
   over the same contiguous cache as C1.

Each batch has 8 heads and one query token for each sequence and head. The
head dimension D is 64 or 128. Nothing here runs a CUDA kernel, uses an
NVIDIA GPU or runs vLLM. PyTorch does not report which kernels its call
runs. The lab reads no hardware counters. Every timing is a host-specific
Apple GPU (Metal) measurement at the load averages that the report records.

## What paging changes

A contiguous KV cache keeps the rows of one sequence in one run of memory.
A batch of sequences of different lengths then pads each run to the longest
length. The pad rows hold no token, but they take memory.

PagedAttention applies the idea of virtual memory to this cache. This table
maps the terms:

| Operating system | PagedAttention |
| --- | --- |
| page | block of B tokens |
| page table | block table of one sequence |
| process | sequence |
| physical frame | physical block in the pool |

A sequence takes a new block only when its last block is full. So the waste
of a sequence is less than one block, and the blocks of one sequence can sit
anywhere in the pool. The decode kernel reads each block through the table.

The paper (W. Kwon and others, SOSP 2023) gives these numbers. The plan of
this lab holds them as declared inputs with their source, not as results of
this host:

- Section 1 and Figure 2: only 20.4 to 38.2 percent of the KV cache memory
  holds token states in the earlier systems of the paper.
- Section 7.1: the paged kernel of vLLM has 20 to 26 percent higher
  attention kernel latency than the FasterTransformer kernel. The paper
  measured NVIDIA GPUs.
- Section 7.2: the default block size of vLLM is 16 tokens.

The lab compared these three numbers with the text of the arXiv version
2309.06180v1 of the paper. Ajay must still check them against the SOSP paper
and the talks. Section 5.1 of that text also states that the vLLM kernel
assigns one GPU warp to read each block. P1 does the same with one SIMD
group of 32 lanes.

## Commands

The `run` command needs a gpu-ceilings report from the Day 74 lab. A measured
run refuses a ceiling from another interpreter, library or platform, so the
pinned run used a Day 74 run from this host:

```bash
python -m ai_journey.gpu_ceiling_cli run \
  --config config/day-74-gpu-ceilings.json \
  --output /tmp/day-74-gpu-ceilings.json
```

Then the `run` command makes a report, and the `verify` command recomputes
it:

```bash
python -m ai_journey.metal_paged_cli run \
  --config config/day-86-metal-paged.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-86-metal-paged.json
python -m ai_journey.metal_paged_cli verify \
  --report /tmp/day-86-metal-paged.json \
  --config config/day-86-metal-paged.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

On a shared host, run each timed command under the GPU lock. The parser uses
the program name `ai-journey-metal-paged`. An installed wheel gives the same
commands under that name.

The `run` command prints these lines:

1. One line for each step of the plan, with its batch sizes and its
   predicted verdicts.
2. One line with the load averages before and after the run.
3. One line with the bandwidth ceiling and the digest of its report.
4. One line for the exp probe.
5. One line for each correctness case, with its sentinel rows and the bound
   ratio and the repeat result of each kernel side.
6. Two lines for each timing point. The first line gives the median time,
   the IQR, the GB/s and the share of the ceiling of each side. The second
   line gives the ratio, the verdict and the result of each step.
7. One line for the memory mix, with the KV bytes, the allocated bytes and
   the driver peak of each side.
8. One line with the count of Python warnings that the run caught.
9. A summary line with the report digest.

In a measured run, each line before the summary has the prefix
`apple_gpu_metal_measurement`. The summary line has the prefix
`metal_paged_measurement=`. A run with a stand-in backend or clock uses
`synthetic_timing` and `metal_paged_synthetic_timing=` instead.

The `verify` command recomputes a report on the CPU and prints the summary
line with the prefix `verified_`. It never imports torch. With `--config`, it
requires the exact config of the run. With `--ceilings`, it requires the
exact ceiling report of the run.

The exit codes are the codes of the Day 73 to 82 Metal labs:

- 0: the command succeeded.
- 1: the command read a report, but the report failed the checks.
- 2: a usage error, an unreadable or invalid input, or a refused output. Code
  2 also marks a run that failed a check, had a device error or exceeded its
  time budget. Such a run writes no report.
- 3: this host cannot run Metal kernels through PyTorch, so `run` stopped
  before it measured or wrote anything.

## The kernels

| Kernel | Group | Threadgroup bytes | Barriers | Text digest |
| --- | --- | --- | --- | --- |
| `paged_p1_b8_d64` | 256 | 2368 | 2 | `15dcf5deaec21b3d7b8b99ce87110d1f32c76441c14a7ace9f74780480a4d1eb` |
| `paged_p1_b16_d64` | 256 | 2368 | 2 | `b4714eec144c2ab499c70ce72d570e9e4814b7a365f93b26c522e849823e10b2` |
| `paged_p1_b32_d64` | 256 | 2368 | 2 | `5fca70fec5df9a8b6a3c04e17daed47445fe515af67c5e8847f6b038c7c861c7` |
| `paged_c1_d64` | 256 | 2368 | 2 | `67a2358ec495f542e163bfda920aef2fa62af0cc81b05d7c4da7bb75a55543bb` |
| `paged_p1_b8_d128` | 256 | 4672 | 2 | `e12e1de5c9ffc1f0967173dd404d2ddfc75cfcdde4de099639bc6e81ed935000` |
| `paged_p1_b16_d128` | 256 | 4672 | 2 | `71acaf31389d5c29e8fbc8e2c2a67af30f7639563f2298d76e9eb2a187f0dcac` |
| `paged_p1_b32_d128` | 256 | 4672 | 2 | `38eee8d553738974aa2c6613ac6d10b7d16e70f8bd55ac4bb18f2c04a6b7265d` |
| `paged_c1_d128` | 256 | 4672 | 2 | `43387fa165de03cb5eb2f6db67e2d4b1808592290a4d1ecd00b048a9a34f2560` |

The library digest is
`ef9ed368241d04dc6b6ee51c70420146decda2ad37ea5fea8c5fe4bb9699d351`. It also
holds the probe kernel `paged_probe_exp` for `precise::exp`.

One threadgroup of 256 threads takes one sequence and head. SIMD group g of
its 8 SIMD groups takes the blocks g, g + 8, g + 16 and so on. For a block of
B tokens, 32 / B lanes share one token. Each lane adds its part of the dot
product with `fma`, and `simd_shuffle_xor` adds the parts. Each SIMD group
keeps a running max, a running sum and an output, and it rescales them when
the max grows. After the last block, the 8 SIMD groups write their state to
threadgroup memory. Then one thread for each output value merges the 8
states.

One block of the pool holds its tokens for all 8 heads, in the order block,
head, token, value. So the K rows of one head in one block are one run of
B x D floats.

These rules keep each kernel correct:

- Every barrier is at the top level of the kernel body, so every thread of a
  group reaches every barrier. A test reads each kernel text and checks this
  rule.
- Every read of K sits inside `if (valid) {`, and every read of V sits inside
  the loop over the tokens of the block. A test checks this rule on each
  text too. So no kernel reads a free block, a slot past the length or a pad
  row.
- The kernels call `precise::exp` and `precise::divide`, so the compile
  options do not change the math functions.

The scale is `1 / sqrt(D)` rounded to float32. It is 0.125 for 64, which is
exact, and 0.088388346 for 128. The PyTorch call gets the same float32
scale.

## The plan

The plan names five steps. Each step compares a first side with a base side
by the ratio rule of Day 76. A step judges only the points of the batch sizes
that it names.

| Step | First side | Base side | Batches | Predicted verdict |
| --- | --- | --- | --- | --- |
| `p1_b32_over_c1` | P1 at 32 | C1 | 1, 8, 32 | no_clear_difference |
| `p1_b16_over_c1` | P1 at 16 | C1 | 1, 8, 32 | no_clear_difference or slower |
| `p1_b8_over_p1_b32_at_batch_1` | P1 at 8 | P1 at 32 | 1 | slower |
| `p1_b8_over_p1_b32_at_batch_32` | P1 at 8 | P1 at 32 | 32 | no_clear_difference |
| `c1_over_torch` | C1 | PyTorch call | 1, 8, 32 | slower |

The plan digest is
`78d19e67d8a735e53ca57a57e379b6ed5e5881f007de6057c5ba6e54b299c672`. The pinned
config names this digest, so a config for other hypotheses cannot run. The
lab committed the plan at 13:28 IST on 2026-12-01. The Day 74 ceiling run at
13:28:56 IST was the first timed run of this lab. So every prediction
came before any timing.

## Correctness

Each case draws a ragged batch from the seed. For each block size, a
placement puts the blocks in a shuffled order in a pool with free blocks.
The contiguous cache gets three pad rows after the longest run. The O buffer
gets four guard rows after the last row.

Every free block, every slot past the length in a last block and every pad
row holds a quiet NaN with the bits `0x7fc00000`. The guard rows of O hold
it too. A NaN in the K row of a token inside the length makes the output row
of that head NaN. A NaN in a V row that the weighted sum reads does the
same, because 0 times NaN is NaN. A GPU test points one table entry at a
free block, and the 8 heads of that sequence give NaN. A second GPU test
lets one kernel read V past the length, and every row gives NaN.

A K value from a slot past the length does not show. The kernel drops the
score of that slot with `valid`, and the weight of the slot is 0. A GPU test
removes the K guard from one kernel. That kernel reads the NaN of each such
slot, but each output stays finite and within its bound. So the NaN rows
show that no sentinel value entered an output. They cannot show that a
kernel never loaded such an address. For K, only the text rule on the reads
shows that.

These are the pinned cases:

| Case | D | Lengths | Inputs | Free blocks | Sentinel rows | Bound ratio, P1 8 / 16 / 32 / C1 | Unscaled exp overflows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 64 | 1, 7, 9, 33, 100, 257 | normal | 5 | 13664 | 0.00139 / 0.00162 / 0.00178 / 0.00178 | no |
| 1 | 128 | 1000, 2049 | wide_scores | 3 | 10464 | 0.00122 / 0.00092 / 0.00143 / 0.00143 | yes |
| 2 | 64 | 64, 700 | offset_values | 2 | 6128 | 0.00138 / 0.00112 / 0.00149 / 0.00149 | no |
| 3 | 128 | 8192, 31 | normal | 7 | 68496 | 0.00044 / 0.00068 / 0.00092 / 0.00092 | no |

A sentinel row is one K row of one head that holds the sentinel. The free
blocks, the tail slots and the pad rows hold these rows. With
`wide_scores` inputs, q and k come from 5 times a standard normal. There,
the largest score is 116.7, so a float32 exp with no max subtraction
overflows.

The reference is float64 from the float32 inputs. It adds the D products of
each score in column order and uses the Day 79 `exp64`. It adds the keys in
order. So each IEEE 754 host computes the same float64 bits.

The declared bound is the perturbation bound of Day 81, with the step count
of these kernels. Its scale is `a = sum_j P_j |v_j|`, the softmax mean of
`|v|`. A step is one block of 8 tokens in one SIMD group, plus the merge.
One bound covers all four kernel sides, because P1 at 8 tokens has the most
steps. The bound assumes that `precise::exp` has a relative error of at most
4 units of `2**-23`. The run measures this assumption first with the Day 79
probe, and a failed probe stops the run.

Each kernel side runs twice on each case. Three rules apply to the output of
each run, and a case that breaks one stops the run:

1. Each guard row keeps its sentinel bits.
2. Each output is finite.
3. Each value is within its bound of the reference.

Determinism is a measurement, not a rule. Each kernel side gave the same
bits in both runs of every case. P1 at 32 tokens and C1 gave the same output
digest in every case, because they do the same arithmetic in the same
order. The largest bound ratio was 0.00178, so each error is less than 0.2
percent of its bound. The exp probe measured 1.406 units in the last place.

## Timing

The timing is the Day 74 and Day 76 method, with the Day 78 rotating timer:

1. Each side runs 2 untimed warmup samples.
2. Each timed sample calls `torch.mps.synchronize()`, reads
   `time.perf_counter_ns`, runs a batch of calls, synchronizes again and
   reads the clock again.
3. Repeat `r` runs side `r mod 5` first, so each side runs first in 3 of the
   15 repeats.

The 14 points cross batch sizes 1, 8 and 32 with contexts of 512, 2048 and
8192 tokens and both head dimensions. A point holds three pools and one
contiguous cache at once. So the config refuses a point whose K and V take
more than 256 MiB in one copy. That rule leaves out 32 x 8192 at both head
dimensions, and 8 x 8192 and 32 x 2048 at a head dimension of 128.

Each point uses its own shuffled placement with no free blocks. A batch of
calls holds the fewest whole calls whose compulsory bytes reach 64 MiB. The
compulsory bytes of a call are K and V of every token and head, each query
row and each output row, as float32. The effective KV bandwidth of a side is
these bytes over its median time.

After the last sample, the run checks up to 16 query rows of each point,
spread evenly. P1 and C1 must be within the declared bound. The PyTorch call
must be within a sanity bound of `2**-14 a`, or the run stops.

The ratio rule is the rule of Day 76, with the declared `min_faster_ratio` of
1.1:

- `faster`: the ratio is 1.1 or more, and the p75 sample time of the first
  side is below the p25 time of the base side.
- `slower`: the inverse ratio is 1.1 or more, and the p75 sample time of the
  base side is below the p25 time of the first side.
- `no_clear_difference`: any other result.

### The timing table

Each value is the median time of one call in microseconds, with the IQR in
parentheses. "Calls" is the calls of one sample.

| Point (B x L, D) | Calls | P1 at 8 | P1 at 16 | P1 at 32 | C1 | PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| 1 x 512, d 64 | 32 | 22 (11) | 23 (17) | 22 (18) | 21 (6) | 23 (9) |
| 1 x 2048, d 64 | 8 | 161 (73) | 168 (59) | 139 (47) | 151 (54) | 92 (44) |
| 1 x 8192, d 64 | 2 | 655 (145) | 634 (301) | 656 (415) | 540 (216) | 481 (148) |
| 8 x 512, d 64 | 4 | 197 (80) | 195 (71) | 207 (101) | 221 (172) | 209 (203) |
| 8 x 2048, d 64 | 1 | 977 (480) | 828 (182) | 776 (147) | 1160 (909) | 916 (421) |
| 8 x 8192, d 64 | 1 | 3307 (614) | 3361 (548) | 3324 (807) | 3108 (605) | 3287 (933) |
| 32 x 512, d 64 | 1 | 703 (759) | 745 (387) | 807 (263) | 720 (683) | 736 (165) |
| 32 x 2048, d 64 | 1 | 2595 (284) | 2812 (289) | 2783 (248) | 2719 (423) | 2808 (327) |
| 1 x 512, d 128 | 16 | 33 (3) | 34 (10) | 34 (16) | 35 (4) | 38 (18) |
| 1 x 2048, d 128 | 4 | 254 (89) | 275 (116) | 268 (206) | 270 (54) | 237 (219) |
| 1 x 8192, d 128 | 1 | 1041 (361) | 1149 (655) | 921 (286) | 946 (623) | 814 (476) |
| 8 x 512, d 128 | 2 | 423 (308) | 399 (133) | 398 (181) | 411 (209) | 459 (147) |
| 8 x 2048, d 128 | 1 | 1871 (880) | 1717 (311) | 1553 (398) | 1662 (828) | 1973 (691) |
| 32 x 512, d 128 | 1 | 1564 (419) | 1662 (525) | 1572 (417) | 1327 (430) | 1504 (758) |

### The bandwidth table

Each value is the effective KV bandwidth in GB/s, with the share of the
105.37 GB/s bandwidth ceiling in parentheses.

| Point (B x L, D) | P1 at 8 | P1 at 16 | P1 at 32 | C1 | PyTorch |
| --- | --- | --- | --- | --- | --- |
| 1 x 512, d 64 | 96.4 (0.92) | 92.2 (0.88) | 94.1 (0.89) | 99.1 (0.94) | 92.1 (0.87) |
| 1 x 2048, d 64 | 52.1 (0.49) | 50.0 (0.47) | 60.2 (0.57) | 55.6 (0.53) | 90.9 (0.86) |
| 1 x 8192, d 64 | 51.2 (0.49) | 52.9 (0.50) | 51.1 (0.49) | 62.1 (0.59) | 69.8 (0.66) |
| 8 x 512, d 64 | 85.4 (0.81) | 86.4 (0.82) | 81.1 (0.77) | 76.2 (0.72) | 80.6 (0.76) |
| 8 x 2048, d 64 | 68.7 (0.65) | 81.0 (0.77) | 86.5 (0.82) | 57.9 (0.55) | 73.3 (0.70) |
| 8 x 8192, d 64 | 81.2 (0.77) | 79.9 (0.76) | 80.8 (0.77) | 86.4 (0.82) | 81.7 (0.78) |
| 32 x 512, d 64 | 95.7 (0.91) | 90.3 (0.86) | 83.3 (0.79) | 93.4 (0.89) | 91.4 (0.87) |
| 32 x 2048, d 64 | 103.5 (0.98) | 95.5 (0.91) | 96.5 (0.92) | 98.8 (0.94) | 95.7 (0.91) |
| 1 x 512, d 128 | 127.8 (1.21) | 122.4 (1.16) | 122.1 (1.16) | 120.7 (1.15) | 111.3 (1.06) |
| 1 x 2048, d 128 | 66.2 (0.63) | 61.0 (0.58) | 62.6 (0.59) | 62.2 (0.59) | 70.9 (0.67) |
| 1 x 8192, d 128 | 64.5 (0.61) | 58.4 (0.55) | 72.9 (0.69) | 70.9 (0.67) | 82.4 (0.78) |
| 8 x 512, d 128 | 79.4 (0.75) | 84.3 (0.80) | 84.6 (0.80) | 81.8 (0.78) | 73.2 (0.69) |
| 8 x 2048, d 128 | 71.8 (0.68) | 78.2 (0.74) | 86.5 (0.82) | 80.8 (0.77) | 68.1 (0.65) |
| 32 x 512, d 128 | 86.0 (0.82) | 80.9 (0.77) | 85.6 (0.81) | 101.4 (0.96) | 89.4 (0.85) |

### The verdict table

Each value is the ratio of a step and its verdict. A ratio divides the
median time of the base side by the median time of the first side. "none"
means `no_clear_difference`. A dash means that the step makes no prediction
at that batch size.

| Point (B x L, D) | P1 32 over C1 | P1 16 over C1 | P1 8 over P1 32, batch 1 | P1 8 over P1 32, batch 32 | C1 over PyTorch |
| --- | --- | --- | --- | --- | --- |
| 1 x 512, d 64 | 0.95 none | 0.93 none | 1.02 none | - | 1.08 none |
| 1 x 2048, d 64 | 1.08 none | 0.90 none | 0.87 none | - | 0.61 slower |
| 1 x 8192, d 64 | 0.82 none | 0.85 none | 1.00 none | - | 0.89 slower |
| 8 x 512, d 64 | 1.06 none | 1.13 none | - | - | 0.95 none |
| 8 x 2048, d 64 | 1.49 none | 1.40 none | - | - | 0.79 none |
| 8 x 8192, d 64 | 0.94 none | 0.92 none | - | - | 1.06 none |
| 32 x 512, d 64 | 0.89 none | 0.97 none | - | 1.15 none | 1.02 none |
| 32 x 2048, d 64 | 0.98 none | 0.97 none | - | 1.07 none | 1.03 none |
| 1 x 512, d 128 | 1.01 none | 1.01 none | 1.05 none | - | 1.08 none |
| 1 x 2048, d 128 | 1.01 none | 0.98 none | 1.06 none | - | 0.88 none |
| 1 x 8192, d 128 | 1.03 none | 0.82 none | 0.88 none | - | 0.86 none |
| 8 x 512, d 128 | 1.03 none | 1.03 none | - | - | 1.12 none |
| 8 x 2048, d 128 | 1.07 none | 0.97 none | - | - | 1.19 none |
| 32 x 512, d 128 | 0.84 none | 0.80 none | - | 1.01 none | 1.13 none |

The predictions held at 33 of 51 step results:

- `p1_b32_over_c1` held at 14 of 14 points.
- `p1_b16_over_c1` held at 14 of 14 points.
- `p1_b8_over_p1_b32_at_batch_1` missed at 6 of 6 points. The verdict was
  `no_clear_difference` at each point, with ratios from 0.87 to 1.06.
- `p1_b8_over_p1_b32_at_batch_32` held at 3 of 3 points.
- `c1_over_torch` held at 2 of 14 points. C1 was slower at 1 x 2048, d 64,
  with a ratio of 0.61. It was also slower at 1 x 8192, d 64, with a ratio
  of 0.89. At the other 12 points, the verdict was `no_clear_difference`.

## Memory

The memory mix draws 32 lengths uniform from 1 to 2048 from the memory
stream. The drawn lengths go from 36 to 2007 tokens and hold 29379 tokens in
total, at a head dimension of 64. Each side runs alone after
`torch.mps.empty_cache()`. It allocates its query rows, K and V and its
index buffers, and it runs one call. A kernel side also allocates its output
before the call. The PyTorch call allocates its own output. A second thread
polls both counters from just before the call until the call ends. After the
call, the run reads both counters one more time, and the peak and the poll
count include that reading. Each side's output must meet its bound, or the
run stops.

The pools hold exactly the blocks of the mix, in a shuffled order. The
contiguous cache pads each run to the longest length, 2007 rows. The PyTorch
call reads the same padded cache with zero pads and a boolean mask, because
the mix is ragged.

Each value is in MiB, except the token share. "KV" is the K and V bytes by
construction. "Live growth" is the growth of
`torch.mps.current_allocated_memory()` after the side allocated, before its
call. So the live growth of the PyTorch side does not include its output.
"Driver growth" is the largest value of `torch.mps.driver_allocated_memory()`
in the polls and in the reading after the call, less the value before the
side allocated. "Token share" is the share of the token slots of the layout
that hold a token.

| Side | KV | Live growth | Driver growth | Token slots | Token share |
| --- | --- | --- | --- | --- | --- |
| P1 at 8 | 115.19 | 116.14 | 1032.0 | 29488 | 0.996 |
| P1 at 16 | 115.81 | 116.13 | 1032.0 | 29648 | 0.991 |
| P1 at 32 | 117.00 | 118.13 | 1032.0 | 29952 | 0.981 |
| C1 | 250.88 | 252.13 | 1032.0 | 64224 | 0.457 |
| PyTorch | 250.88 | 252.12 | 1032.0 | 64224 | 0.457 |

By construction, the pools need 0.459, 0.462 and 0.466 of the contiguous KV
bytes at 8, 16 and 32 tokens. The live counts give 0.461, 0.461 and 0.469.
The last blocks waste 109, 269 and 573 token slots. The contiguous cache
wastes 34845 slots on pads.

The counters measure these things:

- `torch.mps.current_allocated_memory()`: the bytes of live tensors in the
  PyTorch MPS allocator, rounded up to its blocks.
- `torch.mps.driver_allocated_memory()`: the bytes that the Metal driver
  holds for this process. This count includes the allocator cache and the
  buffers of the MPS frameworks.

The counters cannot show these things:

- Which allocated bytes hold a token. Pad rows and the unused slots of a last
  block count as allocated.
- Whether the system backs each page of an allocation with physical memory.
- A buffer that lives and dies between two polls.
- Threadgroup memory, registers and other on-chip storage.
- Memory that Metal or the operating system holds outside these two
  counters.
- Which kernel PyTorch ran.
- A serving system that allocates one pool for all requests in advance. This
  lab does not model one.

The driver counter grows in large heaps, so it is coarse. It grew by 1032 MiB
for each side, so it cannot tell the sides apart.

The live count of P1 at 16 tokens grew 7424 bytes less than the live count of
P1 at 8 tokens. By construction, its pool is 655360 bytes larger. Each live
count is 0.2 to 1.2 MB larger than the bytes by construction that its side
allocated before the call. This agrees with an allocator that rounds each
large buffer up to a whole MiB. The lab
did not read the rules of the allocator. So these counters do not show a
difference of less than about 1 MiB.

During the PyTorch call, the polls saw 2485248 more live bytes than after the
allocation. One float32 score for each sequence, head and key takes 2055168
bytes, and the output takes 65536 bytes. After the call, the live count was
65536 bytes above its value after the allocation. This agrees with the
output that the call returned. For each kernel side, the live count after
the call was equal to its value after the allocation. This lab cannot tell
which buffers PyTorch allocated.

## The paged-versus-contiguous result

These conclusions come from the numbers above:

- The block table took no time that the 1.1 rule can show. P1 at 32 tokens
  and C1 differ only by the table, and the verdict was `no_clear_difference`
  at all 14 points.
- Their ratio went from 0.82 to 1.49. At 8 x 2048, d 64, C1 took 1160
  microseconds and P1 at 32 tokens took 776. The C1 IQR there was 909
  microseconds. The p75 time of P1 at 32 tokens, 866 microseconds, was above
  the p25 time of C1, 776 microseconds, so the IQRs overlap.
- A smaller block did not cost time that the rule can show. P1 at 8 tokens
  takes four times the steps of P1 at 32 tokens. Its verdict was
  `no_clear_difference` at all 9 points of batch 1 and batch 32.
- The paper declares 20 to 26 percent higher latency for its paged kernel than
  for FasterTransformer. That number compares two different kernels on NVIDIA
  GPUs. This lab compares a kernel with itself minus the table, on an Apple
  GPU. So this result does not support or refute the number of the paper.
- Paging saved memory. The pools held a token in 98.1 to 99.6 percent of
  their slots. The contiguous cache held a token in 45.7 percent of its
  slots. So the pools needed 0.46 of the contiguous bytes, by construction and
  by the live count.
- The paper declares 20.4 to 38.2 percent for earlier systems. Those systems
  also reserve memory for the longest possible output, and this lab does not
  model a reserve. So the two shares describe different layouts.

Some numbers need care:

- At batch 1, only 8 groups run. P1 and C1 reached 0.47 to 0.69 of the
  ceiling at 2048 and 8192 tokens. The PyTorch call reached 0.66 to 0.86
  there. The lab cannot tell which kernel PyTorch ran or how many groups it
  used.
- At batch 8 and 32, the 40 values were 0.55 to 0.98 of the ceiling, and 32
  of them were 0.75 or more.
- Five values passed the ceiling. All five were at 1 x 512, d 128. There,
  P1 at 8, 16 and 32 tokens reached 1.21, 1.16 and 1.16, C1 reached 1.15
  and the PyTorch call reached 1.06. The 16 calls of a sample at this point
  read the same 4 MiB of K and V again. So a cache can serve some reads. The
  ceiling is the median of one Day 74 kernel at 256 MiB, not a hardware
  limit, so a share above 1 is possible.
- Other jobs kept the load averages near 14 to 21 during the run. In 53 of
  the 70 timings, the IQR was 25 percent of the median or more. Over all 70
  timings, the median of the IQR divided by the median time was 0.35. Wide
  IQRs make the 1.1 rule give `no_clear_difference` often. A run at a lower
  load can give other verdicts.

## One run on the development host

This run used the pinned config on 2026-12-01 at 17:35 IST. The host was a
shared Darwin arm64 host with an Apple GPU, macOS 27.2.1, CPython 3.11.14,
NumPy 1.26.4 and PyTorch 2.15.0. The environment did not set
`PYTORCH_MPS_FAST_MATH` or `PYTORCH_MPS_PREFER_METAL`. The run held the GPU
lock. Other jobs used the CPU.

The ceiling came from the Day 74 run at 13:28 IST, which held the same lock.
The bandwidth ceiling is 105.37 GB/s, the median of `stream_read_reduce` at
256 MiB. That run recorded load averages of 8.84, 11.74 and 16.55 before and
8.41, 11.51 and 16.39 after. Its digest is
`25b1bd64a5fc8d081bb26f6e1f4a4ec1381a5a2f0b38e04b20239be624d4c2bc`.

The Day 86 report recorded load averages of 14.76, 20.62 and 19.46 before
the run. It recorded 13.70, 20.20 and 19.33 after the run. The `uptime`
command printed 14.91, 20.75 and 19.50 before the command and 13.70, 20.20
and 19.33 after it.

The report digest is
`c9a65b4b21cb87eba4a52ee2ea10550577fe82aebaa8a7e3eb6486e63b992a60`. The run
took 7.9 seconds after the library compiled, and the command took 14.9
seconds. The run caught 0 Python warnings, and its capture was active before the
import of torch. Each pipeline allowed 1024 threads, reported a SIMD width of
32 and reported its declared threadgroup bytes. The CPU verifier took about
5 seconds.

## The boundary of the evidence

These are wall-clock timings and allocator readings of one Apple GPU on one
shared host at the load averages above. They do not measure or predict vLLM,
CUDA, NVIDIA, serving or production performance. The lab timed the decode
step of attention only, with no model around it. It read no hardware
counter, so it observed no cache hit, stall or occupancy. Each byte count of
a model is a model. The PyTorch side names a call, not a kernel. The paper
numbers are declared inputs.

The CPU verifier recomputes the config, the plan, each input, table,
reference and bound digest, and each layout, launch, sentinel count and
admission. From the raw samples, it recomputes each statistic, rate, ratio,
verdict and ceiling share. From the raw readings, it recomputes each memory
difference, ratio and count of bytes by construction. It compares each
section as canonical JSON, so a value of another JSON type fails. It cannot
recompute the fields that only the GPU runs saw:

- The raw samples of each side. The verifier checks their form only.
- The digest and errors of each output that differs from the rounded
  reference. The verifier checks them against the bound.
- `identical_repeats`, because the CPU cannot run the GPU again.
- The results of the exp probe. The verifier checks them against the rule.
- The pipeline limits. The verifier checks their form and rebuilds the
  admissions from them.
- Every allocator reading and poll count. The verifier checks their form.
- The checks of the timing points and of the memory mix. The verifier checks
  them against their bounds.
- The warnings, the MPS switches and the load averages. The verifier checks
  their form.
- The elapsed time of the run. The verifier checks that it covers the timed
  samples and stays within the budget.
- The digests, rate, kernel, buffer and load averages of the ceiling. The
  verifier checks their form, and a measurement needs a measured ceiling
  from the same environment. Only `--ceilings` checks them against the
  ceiling report.

The report holds the same list in its `verification` section. A matching
digest shows internal consistency. It cannot prove that a timing was
observed or that a GPU ran.

## The recorded report for CI

`tests/test_metal_paged_recorded.py` holds a short real report from this
host, byte for byte. The run used two correctness cases, two points of 1 x
128 and 8 x 64 tokens and five repeats. It ran on 2026-12-01 at 17:26 IST. The
`uptime` command printed load averages of 11.05, 13.74 and 13.86 before the
run. At these small sizes, the cost of each synchronize call sets most of the
time. Two of its seven predictions missed, and the report records that
result. The report is there to be verified on a Linux host without torch,
not to show speed.

The tests do not depend on the operating system of the host. Each test that
needs MPS skips where MPS is not available. The CI job
`metal-paged-contracts` runs the tests with CPU-only torch. It requires the
installed `run` command to exit 3 and write no report, and it verifies the
recorded report. Ajay must still read the first log of that job.

## Work that Ajay must still do

- Ajay must still watch the SOSP '23 talk and the PyTorch talk by Woosuk
  Kwon.
- Ajay must still read the PagedAttention paper beside the talk.
- Ajay must still check the three declared numbers against the SOSP paper
  and the talks.
- Ajay must still install vLLM and serve a 1B model locally with it.
- Ajay must still read the first log of the CI job `metal-paged-contracts`.
- Ajay must still compare P1 with the vLLM kernel. That comparison needs a
  host with an NVIDIA GPU.
