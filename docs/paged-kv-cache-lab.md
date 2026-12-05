# Paged KV cache: an exact block manager and a declared waste model

Day 86 of the curriculum follows two talks. The first is the SOSP 2023 talk
"Efficient Memory Management for LLM Serving with PagedAttention". The second
is the PyTorch talk "vLLM: Easy, Fast, and Cheap LLM Serving for Everyone" by
Woosuk Kwon. The tracker note calls PagedAttention "virtual memory paging
applied to KV cache". The exercise is "Read the PagedAttention paper alongside
the talk. Install vLLM and serve a 1B model locally." This lab is the model
half of Day 86.

The lab does these steps:

1. It replays figures 6 to 9 of the paper on an exact block manager. The
   manager uses blocks of one size, a block table for each sequence, a FIFO
   free list and reference counts with copy-on-write.
2. It preempts a whole sequence group by a swap to a CPU block pool or by a
   recompute.
3. It runs requests first-come-first-serve (FCFS) on the declared OPT-13B
   pool. It preempts the latest group when the free list holds too few
   blocks.
4. It counts used, reserved, internally wasted and externally wasted bytes
   for contiguous chunks of 2048 slots and for blocks of 8, 16 and 32 slots.
5. It derives the KV bytes of one OPT-13B token step by step, and the largest
   batch that fits the declared KV budget of 12 GiB.
6. It seals one report, and an independent verifier checks the report on any
   CPU.

This host is an Apple M3 Pro. It has no NVIDIA GPU, no CUDA and no vLLM. The
lab runs no vLLM server and no PagedAttention kernel. It computes no attention
and times nothing. The block manager stores token ids, not key and value
vectors. Every number from a paper is a declared input.

Ajay must still read the paper, watch both talks, and install vLLM and serve
a 1B model. The last section lists this work. This lab does not replace it.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.paged_kv_cli simulate --example figure-6
PYTHONPATH=src python -m ai_journey.paged_kv_cli simulate --set sharegpt-synthetic \
  --requests 96 --mode swap --config config/day-86-paged-kv.json
PYTHONPATH=src python -m ai_journey.paged_kv_cli waste \
  --config config/day-86-paged-kv.json --output /tmp/day-86-paged-kv.json
PYTHONPATH=src python -m ai_journey.paged_kv_cli verify \
  --report /tmp/day-86-paged-kv.json --config config/day-86-paged-kv.json
```

The parser uses the program name `ai-journey-paged-kv`. An installed wheel
gives the same commands under that name.

- `simulate --example` replays one of six examples: `figure-6`, `figure-7`,
  `figure-8`, `figure-9`, `preempt-swap` and `preempt-recompute`. It prints
  each operation, its result, every block table and the free list.
- `simulate --set` runs one length set FCFS on the declared pool. It prints
  each preemption, each return to the GPU and one summary line. `--mode`
  selects `swap` or `recompute`.
- `waste` prints the derivation, the units of the budget, the waste rows,
  Figure 3 and the declared values of the paper. With `--output`, it also
  builds, checks and writes the sealed report. It never writes over the
  config.
- `verify` recomputes a report on the CPU. With `--config`, it also requires
  that the report comes from that config.

The exit codes are these:

- 0: success.
- 1: a report fails its check, or a run reads a wrong sequence through its
  block table.
- 2: a usage error, an invalid input or a refused output.

The Metal labs of Days 73 to 82 use 3 for a host without a GPU runtime. This
lab needs no GPU, so it never returns 3.

## Paging next to OS virtual memory

Section 4.2 of the paper compares the KV cache manager with virtual memory.
An operating system divides memory into pages of one size. A page table maps
the logical pages of a process to physical page frames. vLLM divides the KV
cache of a sequence into blocks of one size, and a block table maps logical
blocks to physical blocks. The table shows each pair and the code of this lab
for it.

| Operating system | PagedAttention and vLLM | This lab |
|---|---|---|
| Page of one size | KV block of B token slots | `PoolConfig.block_size` |
| Physical page frame | Physical KV block in GPU memory | A block number of the GPU pool |
| Page table of a process | Block table of a sequence | `BlockManager.table` |
| List of free frames | Free list of KV blocks | `BlockManager.free_list` |
| Demand paging | A new block only when the last block is full | `BlockManager.append` |
| Pages shared after a fork | Prompt blocks shared by samples and beam candidates | `BlockManager.admit`, `fork` |
| Copy-on-write | A copy of a shared last block before a write | `BlockManager.append` |
| Swap to disk | Swap of a sequence group to CPU memory | `BlockManager.swap_out`, `swap_in` |
| No match | Recompute of the KV cache from the tokens | `BlockManager.evict`, `restore` |

The match is not exact. Section 8 of the paper names two differences. First,
vLLM evicts all blocks of a sequence or none, because a request needs all its
token states in GPU memory. Second, an operating system cannot recompute an
evicted page, but a model can recompute the KV cache from the tokens.

## The block manager

`paged_kv_blocks` keeps a GPU pool and a CPU pool. Its rules are these:

- The free list is FIFO. An allocation takes the front block, and a freed
  block joins the back.
- `admit` stores a prompt once and maps its blocks into every sample of a new
  group. Each prompt block counts one reference for each sample.
- `append` stores one token. A full last block takes a new block. A shared
  last block with free slots gets a copy first. The writer gets the copy, and
  the count of the original drops by 1.
- `fork` maps every block of a sequence into a new sequence of the same
  group, and it adds 1 to the count of each block.
- `free` drops one sequence. A block returns to the free list in the call in
  which its count reaches 0, and at no other time.
- `swap_out` moves each distinct block of a group to a CPU block with the
  same count, so a shared block stays shared on the CPU.
- `evict` frees the blocks of a group of one sequence and keeps its token
  ids. `restore` stores them again in new blocks, as one prompt step.

Only the sequences of one group share blocks, so a preemption moves all blocks
of a group or none. This lab recomputes only a group of one sequence. A
recompute of a group of several sequences would store each shared block once
for each sequence, so such a group swaps.

The tests drive 40 seeded runs of admit, append, fork and free, and 30 seeded
runs that also swap and recompute. After every operation they check these
properties:

1. Each block in use has as many table references as its count says, all at
   one logical index of one group. So no block is in two places unless it is
   shared and its count says so.
2. A count reaches 0 only in the call that returns the block to its free
   list.
3. A read of each sequence through its table gives the exact tokens that
   it stored.
4. An operation that does not fit raises an error and changes nothing.

## A worked block table from the simulator

Figure 6 of the paper has one prompt of 7 tokens, a block size of 4 and two
decode steps. The free list of this example hands out blocks 7, 1 and 3 in
that order, as the figure draws them. A cell gives each logical block, its
physical block and its filled slots.

| Step | Operation | Block table of A |
|---|---|---|
| 0 | admit "Four score and seven years ago our" | 0 to 7 (4), 1 to 1 (3) |
| 1 | append "fathers" | 0 to 7 (4), 1 to 1 (4) |
| 2 | append "brought" | 0 to 7 (4), 1 to 1 (4), 2 to 3 (1) |

The prompt fills block 7 and three slots of block 1. The first decode step
writes into the free slot of block 1 and takes no block. The second decode
step finds block 1 full, so it takes block 3. A cell holds the same two facts
that a block table entry of section 4.2 records: the physical block and the
number of filled slots.

Figure 8 of the paper samples two outputs from the same prompt.

| Step | Operation | Block table of A1 | Block table of A2 |
|---|---|---|---|
| 0 | admit with samples A1 and A2 | 0 to 7 (4), 1 to 1 (3) | 0 to 7 (4), 1 to 1 (3) |
| 1 | append "fathers" to A1 | 0 to 7 (4), 1 to 3 (4) | 0 to 7 (4), 1 to 1 (3) |
| 2 | append "mothers" to A2 | 0 to 7 (4), 1 to 3 (4) | 0 to 7 (4), 1 to 1 (4) |

After step 0, blocks 7 and 1 each have a count of 2. At step 1, A1 finds a
count of 2 on block 1. It copies block 1 to block 3 and writes "fathers"
there, and the count of block 1 drops to 1. At step 2, A2 finds a count of 1
and writes "mothers" into block 1 itself. Block 7 keeps its count of 2.

Figure 9 of the paper shows beam search with 4 candidates. With the ascending
order of a FIFO free list, the replay gives the block numbers of the figure:

1. Before the new beam, candidates c0, c1 and c2 share blocks 0, 1 and 3.
   Their fourth blocks are 5, 6 and 7. Candidate c3 holds blocks 0, 2, 4
   and 8.
2. The beam drops c0 and c3. Their free calls return blocks 5, 2, 4 and 8
   to the free list.
3. The new beam forks c1b from c1 and c2b from c2. The four new candidates
   then take blocks 9, 10, 11 and 12 as their fifth blocks.
4. All four candidates share blocks 0, 1 and 3. Two share block 6 and two
   share block 7.

The four candidates use 9 physical blocks instead of 20. Section 6.3 measures
the memory saving as the blocks saved divided by the blocks without sharing.
Here the saving is 11 / 20 = 55%.

The two preemption examples use a pool of 6 GPU blocks with a block size of
2. In `preempt-swap`, the free list is empty after step 6, and the next token
of request A needs a block. Step 7 moves group B to the CPU. Its distinct
blocks 2, 4 and 3 go to CPU blocks 0, 1 and 2. CPU block 0 keeps the count of
2 of the shared prompt block, so B1 and B2 still share it on the CPU. After A
ends, step 10 moves B to GPU blocks 4, 3 and 0.

In `preempt-recompute`, group B has one sequence. Step 7 frees the three
blocks of B and keeps its 5 token ids. Step 10 stores them again in blocks 3,
4 and 0.

## FCFS runs on the declared pool

`paged_kv_scheduler` runs these rules in each step:

1. Running groups decode, the earliest group first. While the free list
   holds fewer blocks than a group needs, the scheduler preempts the latest
   running group, all of its blocks or none. That can be the group itself.
2. If the scheduler preempted no group in the step, swapped groups return,
   the earliest group first, while they fit.
3. If the scheduler preempted no group and no group waits on the CPU, groups
   that arrived enter, the earliest group first. The first group that does
   not fit blocks all later groups in that step.
4. When a sequence stored all its output tokens, the scheduler reads it
   through its table, compares it with its tokens and frees it.

A group fits when the free list holds its blocks plus one block for each of
its sequences. The extra blocks are only a test. The scheduler does not keep
them for the group. In the next step, earlier groups decode first and can
take them, so a group can still be preempted at its first decode step.
Section 4.5 of the paper gives the FCFS order, the all-or-nothing preemption
and the two recovery methods. The other details are rules of this lab, not
code from vLLM.

The pool is the declared budget at the default block size of 16 that
section 7.2 states: 983 GPU blocks. The CPU pool also holds 983 blocks.
Section 4.5 states that the blocks that vLLM swaps to the CPU never exceed
the physical blocks of the GPU. The rules of this lab do not give that bound.
Running groups grow while swapped groups wait, so a CPU pool of the same size
can run out. The run then stops with an error. The four runs use at most 461
CPU blocks. All requests arrive at step 0.

| Length set | Requests | Mode | Steps | Preemptions | Blocks moved to the CPU | Tokens recomputed | Peak CPU blocks | Filled share of allocated slots |
|---|---|---|---|---|---|---|---|---|
| sharegpt-synthetic | 96 | swap | 1177 | 75 | 1296 | 0 | 461 | 98.15% |
| sharegpt-synthetic | 96 | recompute | 1177 | 75 | 0 | 20207 | 0 | 98.15% |
| alpaca-synthetic | 512 | swap | 195 | 191 | 514 | 0 | 359 | 88.31% |
| alpaca-synthetic | 512 | recompute | 195 | 191 | 0 | 6870 | 0 | 88.31% |

A read through the tables gives the exact tokens of all 1,216 sequences of the
four runs. Each request here has one sample. So a swap and a recompute free
and take the same GPU blocks at the same steps. The two runs differ only in
where the KV cache goes. The model counts steps, blocks and tokens. It does
not time a swap or a recompute, so it cannot rank the two methods as section
7.3 does.

The last column divides the filled GPU slots by the allocated GPU slots, both
added over all steps. Alpaca requests are shorter, so the empty slots of a last
block are a larger share of their slots.

## The waste model

`paged_kv_config` loads the declared inputs, and `paged_kv_waste` derives
these numbers:

1. One token takes 2 (keys and values) x 40 layers x 40 heads x 128 x 2
   bytes = 819,200 bytes. Here 128 is the size of one head. The result is
   800 KiB, and section 3 prints "800 KB".
2. One request of 2048 tokens takes 2048 x 819,200 = 1,677,721,600 bytes,
   which is 1.5625 GiB. Section 3 prints "1.6 GB".
3. The KV budget of Table 1 is 12 GiB = 12,884,901,888 bytes. It holds
   15,728 slots, and Table 1 prints "15.7K".

The KB and GB of the paper are binary units. A budget of 12 x 10^9 bytes would
hold only 14,648 slots, which does not round to 15.7K. Section 3 gives the
hidden size of 5120 and the 40 layers. Table 1 of the OPT paper gives the 40
attention heads, so the head size is 128.

A request has p prompt tokens and stores o output tokens. At decode point g,
it holds n = p + g tokens, and it ends at f = p + o tokens. The rules are
these:

- Orca (Max) of section 6.1 gives each request a contiguous chunk of
  M = 2048 slots. The chunk has n used, f - n reserved and M - f internal
  slots.
- Paging holds ceil(n / B) blocks, and the last block has empty slots.
  Later tokens fill min(empty, f - n) of them, the reserved slots. The rest
  are internal slots.
- External waste is the tail of the budget that cannot hold one more chunk
  or block.
- The batch is the longest FCFS prefix of a length set that fits at its
  final length. No request of the batch needs a preemption.
- The waste of a batch adds the averages of its requests over their o + 1
  decode points. Free is the rest of the budget.

Section 3.1 names the memory allocator, for example a buddy allocator, as the
source of external fragmentation in the systems before vLLM. Every chunk of
this model has the same size, so the tail is the only external waste that the
model can show.

| Scheme | Unit bytes | Units in 12 GiB | External bytes |
|---|---|---|---|
| contiguous-2048 | 1677721600 | 7 | 1140850688 |
| paged-8 | 6553600 | 1966 | 524288 |
| paged-16 | 13107200 | 983 | 524288 |
| paged-32 | 26214400 | 491 | 13631488 |

Figure 3 of the paper draws request A in a chunk of 2048 slots and request B
in a chunk of 512 slots. Each request holds its prompt and one output token.
The contiguous rule gives the counts of the figure:

| Request | Prompt | Output | Chunk | Used | Reserved | Internal |
|---|---|---|---|---|---|---|
| A | 7 | 3 | 2048 | 8 | 2 | 2038 |
| B | 3 | 2 | 512 | 4 | 1 | 507 |

The length sets come from the means of Figure 11. A `mean` set repeats the
mean lengths rounded half to even: 161 and 338 for ShareGPT, 19 and 58 for
Alpaca. A `synthetic` set has 512 seeded draws. A prompt length is uniform on
[1, 2m - 1], and m is the rounded mean prompt length. An output length is
uniform on [1, 2n - 1], and n is the rounded mean output length. The draws are
synthetic. They do not follow the long tails that Figure 11 draws.

The table gives the batch and the shares of the 12 GiB budget, in percent.

| Length set | Scheme | Batch | Used | Reserved | Internal | External | Free |
|---|---|---|---|---|---|---|---|
| sharegpt-mean | contiguous-2048 | 7 | 14.69 | 7.52 | 68.94 | 8.85 | 0.00 |
| sharegpt-mean | paged-8 | 31 | 65.04 | 0.69 | 0.01 | 0.00 | 34.26 |
| sharegpt-mean | paged-16 | 30 | 62.94 | 1.42 | 0.02 | 0.00 | 35.61 |
| sharegpt-mean | paged-32 | 30 | 62.94 | 2.89 | 0.14 | 0.11 | 33.93 |
| sharegpt-synthetic | contiguous-2048 | 7 | 14.78 | 7.60 | 68.77 | 8.85 | 0.00 |
| sharegpt-synthetic | paged-8 | 31 | 65.04 | 0.67 | 0.02 | 0.00 | 34.27 |
| sharegpt-synthetic | paged-16 | 31 | 65.04 | 1.41 | 0.07 | 0.00 | 33.47 |
| sharegpt-synthetic | paged-32 | 30 | 63.53 | 2.69 | 0.24 | 0.11 | 33.43 |
| alpaca-mean | contiguous-2048 | 7 | 2.14 | 1.29 | 87.72 | 8.85 | 0.00 |
| alpaca-mean | paged-8 | 196 | 59.81 | 4.08 | 0.32 | 0.00 | 35.79 |
| alpaca-mean | paged-16 | 196 | 59.81 | 8.64 | 0.82 | 0.00 | 30.72 |
| alpaca-mean | paged-32 | 163 | 49.74 | 11.68 | 4.34 | 0.11 | 34.13 |
| alpaca-synthetic | contiguous-2048 | 7 | 2.19 | 1.07 | 87.88 | 8.85 | 0.00 |
| alpaca-synthetic | paged-8 | 192 | 58.57 | 3.86 | 0.45 | 0.00 | 37.12 |
| alpaca-synthetic | paged-16 | 183 | 55.95 | 7.34 | 1.43 | 0.00 | 35.28 |
| alpaca-synthetic | paged-32 | 169 | 51.24 | 12.21 | 4.69 | 0.11 | 31.75 |

Contiguous chunks fit 7 requests in every set, because the budget holds 7
chunks of 2048 slots. Internal waste then takes 68.94% of the budget for the
ShareGPT means and 87.72% for the Alpaca means. With blocks of 16, the same
budget fits 30 ShareGPT or 196 Alpaca mean requests. Reserved and internal
waste then stay below 10% of the budget in every set.

`waste` also prints each share in MiB of 2^20 bytes. For the ShareGPT means
in chunks, the 7 requests hold 1804.7 MiB of tokens on average. Internal
waste takes 8471.1 MiB of the 12288 MiB budget.

Blocks of 32 fit 163 Alpaca mean requests, not 196. A request of 77 tokens
then takes 3 blocks of 32 slots, 96 slots in all. Section 7.2 states the
same direction: a larger block size increases internal fragmentation.

Paging leaves 30.72% to 37.12% of the budget free on average. The batch must
fit at its final length, but a request holds only part of its final blocks
during most of its life. Section 4.3 allocates only the prompt blocks at the
start. So a scheduler that allocates on demand can admit more requests than
this batch. It must then preempt some of them when the free list is empty.
The FCFS runs above show such preemptions.

## Declared values of the paper next to the model

The config quotes two figures of the paper with the status `declared`. These
values are measurements of the paper's authors. This lab did not measure them.

| Quantity | Model | Declared value of the paper |
|---|---|---|
| Batch, chunks of 2048 | 7 | Orca (Max): 7.00, Figure 13, both traces |
| Batch, blocks of 16, ShareGPT means | 30 | vLLM: 30.42, Figure 13 |
| Batch, blocks of 16, Alpaca means | 196 | vLLM: 132.44, Figure 13 |
| Used share, chunks, ShareGPT and Alpaca means | 14.69% and 2.14% | Orca (Max) token states: 20.4%, Figure 2 |
| Reserved share, chunks | 7.52% and 1.29% | Orca (Max) reservation: 13.3%, Figure 2 |
| Internal share, chunks | 68.94% and 87.72% | Orca (Max) internal fragmentation: 57.3%, Figure 2 |
| External share, chunks | 8.85% | Orca (Max) external fragmentation and others: 8.9%, Figure 2 |

Only the Orca (Max) batch matches the arithmetic of the model: 15,728 slots
hold 7 chunks of 2048 slots. The other values of the paper are averages over
time in the traces of section 6, with the real length distributions. Figure 13
also depends on the request rates of 2 and 30 requests per second. This model
counts slots from mean lengths and from uniform draws. So the values need not
agree, and this lab does not claim that they agree.

## The report and the verifier

`waste --output` writes one sealed report. The report holds these
sections:

- The config, its digest and the rules.
- The six examples, step by step.
- The four FCFS runs.
- The derivation, the four length sets and the 16 waste rows.
- Figure 3 and a summary.

Two builds give the same bytes. The report holds no host name, clock or load
average, because nothing in it depends on the host.

The runs take the first 96 ShareGPT and the first 512 Alpaca draws. If the
config draws fewer requests, `waste --output` builds no report. The verifier
also refuses a report with a run that names more requests than it holds.

`paged_kv_verify` trusts no number in a report. It checks the seal and the
evidence boundary, and then it recomputes each section with its own code:

- It replays every example and every FCFS run on its own block pools, built
  from dicts and lists.
- It draws every request length again from its own SHA-256 word stream.
- It adds the waste of each row in closed form, not one decode point at a
  time.
- It compares every value as JSON with strict types, so true, 1 and 1.0
  stay different.

Last, the report must equal a fresh build of the lab code, byte for byte. The
tests reseal 26 changed reports. Each one fails, and the error names the
section or the check that the change breaks. A lab block manager that skips
the copy-on-write writes a report that the verifier refuses at the examples.
The seal detects drift. It is not a signature, and it proves nothing about
vLLM or a GPU.

The CI job `paged-kv-contracts` runs the tests with NumPy and without torch,
and it fails when a test skips. Then the installed command replays Figure 8,
runs one length set, and builds and verifies the report of the pinned
config.

## Limits of this model

- No vLLM server, PagedAttention kernel, CUDA call or NVIDIA GPU took part.
  The lab times nothing.
- The blocks hold token ids, not key and value vectors, and the lab computes
  no attention.
- The external waste of the model is the tail of the budget only. The model
  has no buddy allocator and no chunks of different sizes.
- The synthetic lengths are uniform, so they do not follow the long tails of
  Figure 11.
- The waste table is a static count at the declared means. The values of
  Figures 2 and 13 are averages over time in real traces.
- The scheduler follows the rules that this guide states. It does not copy
  the scheduler code of vLLM, and it has no request rate.

## Sources

- Kwon et al., "Efficient Memory Management for Large Language Model Serving
  with PagedAttention", SOSP 2023, arXiv:2309.06180v1. The declared values
  come from sections 3, 6.1 and 7.2, Table 1, and Figures 2, 11 and 13.
- Zhang et al., "OPT: Open Pre-trained Transformer Language Models",
  arXiv:2205.01068v4, Table 1, for the 40 attention heads of OPT-13B.

The `read_on` date of each source in the config is the day on which someone
checked the declared values against the text of the PDF. The date does not
record that Ajay read the paper.

## What Ajay must still do

- Ajay must still read the PagedAttention paper alongside the talk.
- Ajay must still watch the SOSP 2023 talk "Efficient Memory Management for
  LLM Serving with PagedAttention".
- Ajay must still watch the PyTorch talk "vLLM: Easy, Fast, and Cheap LLM
  Serving for Everyone" by Woosuk Kwon.
- Ajay must still install vLLM and serve a 1B model locally. This host has
  no NVIDIA GPU and no CUDA, so Ajay must first find a vLLM backend that
  this host supports, or use another host.
- If the vLLM server reports its KV cache size, Ajay must still derive the
  slots of the 1B model this way and compare them.
