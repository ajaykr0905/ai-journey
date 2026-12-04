# Prefix caching and disaggregated prefill: a CPU simulator and a declared model

Day 87 of the curriculum follows two vLLM Office Hours talks. The first is
"Disaggregated Prefill and KV Cache Storage in vLLM". The second is "Advanced
Techniques for Maximizing vLLM Performance". The tracker notes name three
topics: the KV cache lifecycle, disaggregated prefill and decode, and prefix
caching. The exercise is "Load-test your vLLM server. Record TTFT, tokens/sec,
and cost per million tokens at 3 batch sizes." This lab is the model half of
Day 87.

The lab does these steps:

1. It simulates automatic prefix caching exactly, as the vLLM design page
   "Automatic Prefix Caching" describes it. Each full KV block has a chained
   key. Each block has a reference count, and each free block has a place in
   an LRU free queue.
2. It follows the KV cache of each request through five stages. The stages
   are allocate, fill by prefill, append by decode, release, and keep as a
   cached free block until eviction.
3. It replays the example of the design page and checks five facts that the
   page states.
4. It runs three seeded synthetic workloads on 3 cache sizes and 2 block
   sizes. For each run, it gives the hit rate, the prefill tokens that hits
   save and the peak blocks.
5. It models disaggregated prefill and decode from declared A100, H100, NVLink
   and InfiniBand inputs. This part is a model.
6. It seals one report, and an independent verifier checks the report on any
   CPU.

This host is an Apple M3 Pro with 11 CPU cores. It has no NVIDIA GPU, no CUDA
and no vLLM. Thus no vLLM server ran for this lab, and the lab times nothing.
The token ids are synthetic, and each KV slot holds a stand-in, not a tensor.
The disaggregation table is a model from declared inputs. It is not a
measurement.

Ajay must still watch both talks. Ajay must still load-test a real vLLM
server. This lab does not replace them.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.prefix_cache_cli simulate
PYTHONPATH=src python -m ai_journey.prefix_cache_cli workload \
  --config config/day-87-prefix-cache.json
PYTHONPATH=src python -m ai_journey.prefix_cache_cli disaggregate \
  --config config/day-87-prefix-cache.json \
  --output /tmp/day-87-prefix-cache.json
PYTHONPATH=src python -m ai_journey.prefix_cache_cli verify \
  --report /tmp/day-87-prefix-cache.json \
  --config config/day-87-prefix-cache.json
```

The parser uses the program name `ai-journey-prefix-cache`. An installed wheel
gives the same commands under that name.

- `simulate` replays the example of the design page. It prints each stage,
  block table and free queue, and it ends with a host line. The host line
  gives the load averages and `timed=false`.
- `workload` runs each workload on each block size and cache size.
  `--workload`, `--block-size` and `--cache-tokens` pick a part of the grid.
- `disaggregate` prints one line for each GPU, prompt length and output
  length of the model.
- With `--output`, `workload` and `disaggregate` write the same sealed report
  of the whole config. The command verifies the report before it writes it.
  It never writes over the config or a file that the config names.
- `verify` recomputes a report. With `--config`, the report must also come
  from that config and from the files beside it.

The exit codes are:

- 0: success.
- 1: a run or a report failed its check.
- 2: a usage error, an input that is not valid or readable, or a refused
  output.

The Day 73 to 82 labs use exit code 3 for a host without a runtime. No command
here needs vLLM, a GPU or a network, so this lab never returns 3.

## Sources

The lab follows these pages. The `sources` table of
`config/day-87-prefix-cache.json` gives each page with the date that it was
read.

- The vLLM design page "Automatic Prefix Caching",
  https://docs.vllm.ai/en/latest/design/prefix_caching/. Its source file is
  `docs/design/prefix_caching.md` at vLLM commit 155488d8.
- The file `vllm/v1/core/kv_cache_manager.py` at the same commit. It caps a
  hit at prompt tokens - 1.
- The vLLM page "Disaggregated Prefilling (experimental)",
  https://docs.vllm.ai/en/latest/features/disagg_prefill/, and its source
  file at the same commit.

The model reads three earlier configs of this repository. It copies no number
from them.

- `config/day-61-inference-plan.json` is the Day 61 plan of a 7B-class
  decoder.
- `config/day-82-triton-tc.json` holds the declared A100 and H100 inputs of
  Day 82.
- `config/day-83-collective-model.json` holds the declared NVLink and
  InfiniBand inputs of Day 83.

The Day 87 config pins the SHA-256 of the canonical JSON of each file. If a
value in one of those files changes, the load stops.

## The KV cache lifecycle

The design page names four structures:

1. A block pool that holds every block from the start.
2. A free queue in LRU order. An allocation takes the block at the head.
3. A map from a key to the blocks that hold it.
4. A map from each request to its blocks.

The pool in `prefix_cache_blocks` keeps the first three structures. The cache
in `prefix_cache_lifecycle` keeps the fourth as the block table of each live
request. Each block also has a reference count, as on the page: the number of
requests that use it.

A key is the SHA-256 of the canonical JSON of [parent key, token ids]. The
first block has no parent. Each key covers the key of its parent, so one key
names the whole prefix up to the end of its block. Only full blocks get a key.

A request moves its blocks through five stages:

1. Allocate. The cache finds the keys of the full prompt blocks in its map
   and stops at the first miss. It touches each hit, and a touch removes a
   free block from the free queue. Then the cache takes the other blocks from
   the head of the queue. If such a block still has a key, the cache evicts
   that key.
2. Fill by prefill. The request computes the KV of each prompt token after the
   hit. The cache gives a block its key when the block becomes full.
3. Append by decode. Each step writes the KV of one output token. When the
   last block is full, the next token takes a new block from the head of the
   queue.
4. Release. A finished request returns its blocks in reverse order. A block
   at count zero goes to the tail of the queue. Thus the last block of the
   request is nearest to the head, and an allocation evicts it first. That
   block hashes the most tokens, so it is the least likely block to hit
   again.
5. Keep as a cached free block. A released full block keeps its key. A later
   request can hit it until an allocation takes it from the head, or until an
   explicit eviction removes its key.

A hit never covers the whole prompt. A request must compute at least its last
prompt token to get logits. vLLM caps a hit at prompt tokens - 1 and
keeps only whole blocks. Thus a fully cached prompt of whole blocks computes
its last block again. The tokens that a hit covers are the prefill tokens that
it saves.

Each slot holds a stand-in for its K and V. The stand-in is the SHA-256 of the
stand-in before it and the token id of the slot, cut to 16 bytes. Real K and
V after the first layer of a causal decoder change when any earlier token
changes. The stand-in changes in the same way. Thus a wrong hit shows as
content that is different from a run with no cache.

### Worked example from the simulator

The design page uses block size 4 and 10 blocks. Request r0 has 15 prompt
tokens and decodes 2 tokens. Request r1 has 14 prompt tokens, and its first 10
tokens match r0. Request r2 has 29 prompt tokens, and its first 12 tokens
match r0. Steps 7 and 8 are lab steps, not page steps. `simulate` prints this
table:

| Time | From the page | Step | Hits | New blocks | Evicted | Block table | Free queue after the step | Cached free blocks |
|---|---|---|---|---|---|---|---|---|
| 1 | yes | admit r0, 15 prompt tokens | none | 0, 1, 2, 3 | none | 0, 1, 2, 3 | 4, 5, 6, 7, 8, 9 | none |
| 2 | yes | decode r0, 2 tokens | none | 4 | none | 0, 1, 2, 3, 4 | 5, 6, 7, 8, 9 | none |
| 3 | yes | admit r1, 14 prompt tokens | 0, 1 | 5, 6 | none | 0, 1, 5, 6 | 7, 8, 9 | none |
| 4 | yes | finish r0 | none | none | none | none | 7, 8, 9, 4, 3, 2 | 3, 2 |
| 5 | yes | finish r1 | none | none | none | none | 7, 8, 9, 4, 3, 2, 6, 5, 1, 0 | 3, 2, 5, 1, 0 |
| 6 | yes | admit r2, 29 prompt tokens | 0, 1, 2 | 7, 8, 9, 4, 3 | 3 | 0, 1, 2, 7, 8, 9, 4, 3 | 6, 5 | 5 |
| 7 | no | finish r2 | none | none | none | none | 6, 5, 3, 4, 9, 8, 7, 2, 1, 0 | 5, 4, 9, 8, 7, 2, 1, 0 |
| 8 | no | evict 2 blocks | none | none | 5, 4 | none | 6, 5, 3, 4, 9, 8, 7, 2, 1, 0 | 9, 8, 7, 2, 1, 0 |

Read the table as follows:

- At time 3, only blocks 0 and 1 hit. The third block of r1 matches r0 in 2
  of 4 tokens, and a block hits only as a whole. The hit saves 8 prefill
  tokens.
- At time 4, r0 releases blocks 4, 3 and 2 in reverse order. Blocks 0 and 1
  stay in use by r1. Blocks 3 and 2 keep their keys. They become cached free
  blocks.
- At time 6, the cache touches the hits 0, 1 and 2 first. Then it takes
  blocks 7, 8, 9, 4 and 3 from the head of the queue. Block 3 was a cached
  free block, so the cache evicts its key.
- At time 8, an explicit eviction removes the keys of the two cached free
  blocks nearest to the head, 5 and 4. Blocks 6 and 3 have no key, so the
  eviction skips them.

These are the block ids that the design page gives. `simulate` checks five
facts from the page and prints `page facts_matching=5/5`. Over the eight
steps, 20 of 58 prompt tokens hit, so the hit rate is 0.345.

## The workloads

The config fixes three seeded synthetic workloads of 48 requests each. Each
token id and each length comes from SHA-256 counter blocks of a label and
seed 87, so any Python makes the same streams. No tokenizer or model made
these tokens.

- `shared-system-prompt`: each request sends one 700-token system prompt and
  then a user message of 40 to 200 tokens.
- `multi-turn-chat`: 8 conversations of 6 turns. Each turn sends the whole
  history again, every earlier user message and output, and then a new
  message. The workload sends turn t of each conversation before turn t + 1
  of any conversation. Thus the other conversations run between two turns of
  one conversation.
- `few-shot`: 6 task templates. Each template has a 60-token instruction and
  6 examples of 60 to 120 tokens. Each request picks one template and adds a
  query of 20 to 80 tokens.

At each step, the run first admits the oldest waiting requests that may start,
up to 8 running requests. A chat turn may start only after the previous turn
of its conversation finishes. Thus a later turn of one conversation can start
before an earlier turn of another. The run admits a request only when the free
blocks cover its whole life. If the next request that may start does not fit,
the step admits no more requests. The hit rate table counts each such step as
an admission wait. Then each running request decodes one token. Thus no decode
step lacks a block, and the run never preempts a request.

| Workload | Requests | Prompt tokens | Output tokens | Longest request |
|---|---|---|---|---|
| shared-system-prompt | 48 | 39279 | 2608 | 960 |
| multi-turn-chat | 48 | 32682 | 5915 | 1474 |
| few-shot | 48 | 32467 | 1290 | 752 |

## Hit rate, saved prefill tokens and peak blocks

A cache size counts KV slots in tokens, so the two block sizes compare at
equal memory. The hit rate is hit tokens over prompt tokens, as vLLM counts
its prefix cache queries and hits. Every run reads the same KV stand-ins as a
run with no cache.

| Workload | Block size | Cache tokens | Hit rate | Saved prefill tokens | Peak used blocks | Peak used tokens | Peak logical blocks | Evictions | Admission waits |
|---|---|---|---|---|---|---|---|---|---|
| shared-system-prompt | 16 | 4096 | 0.823 | 32336 | 143 | 2288 | 444 | 334 | 0 |
| shared-system-prompt | 16 | 8192 | 0.823 | 32336 | 143 | 2288 | 444 | 96 | 0 |
| shared-system-prompt | 16 | 32768 | 0.823 | 32336 | 143 | 2288 | 444 | 0 | 0 |
| shared-system-prompt | 64 | 4096 | 0.766 | 30080 | 44 | 2816 | 114 | 112 | 0 |
| shared-system-prompt | 64 | 8192 | 0.766 | 30080 | 44 | 2816 | 114 | 62 | 0 |
| shared-system-prompt | 64 | 32768 | 0.766 | 30080 | 44 | 2816 | 114 | 0 | 0 |
| multi-turn-chat | 16 | 4096 | 0.261 | 8528 | 250 | 4000 | 250 | 1604 | 1108 |
| multi-turn-chat | 16 | 8192 | 0.830 | 27136 | 485 | 7760 | 485 | 192 | 132 |
| multi-turn-chat | 16 | 32768 | 0.857 | 28016 | 515 | 8240 | 515 | 0 | 0 |
| multi-turn-chat | 64 | 4096 | 0.241 | 7872 | 60 | 3840 | 60 | 398 | 1136 |
| multi-turn-chat | 64 | 8192 | 0.797 | 26048 | 122 | 7808 | 122 | 55 | 132 |
| multi-turn-chat | 64 | 32768 | 0.832 | 27200 | 132 | 8448 | 132 | 0 | 0 |
| few-shot | 16 | 4096 | 0.689 | 22384 | 238 | 3808 | 362 | 442 | 49 |
| few-shot | 16 | 8192 | 0.797 | 25888 | 273 | 4368 | 364 | 2 | 0 |
| few-shot | 16 | 32768 | 0.797 | 25888 | 273 | 4368 | 364 | 0 | 0 |
| few-shot | 64 | 4096 | 0.643 | 20864 | 62 | 3968 | 95 | 123 | 60 |
| few-shot | 64 | 8192 | 0.783 | 25408 | 73 | 4672 | 95 | 14 | 0 |
| few-shot | 64 | 32768 | 0.783 | 25408 | 73 | 4672 | 95 | 0 | 0 |

The table shows these results:

- For the shared system prompt, the block size alone sets the hit rate. 688
  of the 700 system tokens fill whole 16-token blocks, but only 640 fill whole
  64-token blocks. Small caches evict private blocks, but the system blocks
  stay in use, so no eviction reaches them.
- For multi-turn chat, a hit needs the history of the previous turn to stay
  in the cache while the other conversations run. At 4096 tokens, the cache
  evicts that history, and the hit rate falls to 0.261. At 8192 tokens, it is
  0.830.
- For few-shot prompts, six templates of about 600 tokens compete for the
  cache. At 4096 tokens, the hit rate is 0.689. At 8192 tokens, it is 0.797.
- The grid has 9 pairs of runs that differ only in block size. In each pair,
  the 64-token block hits less, because it loses more tokens at the end of
  each shared prefix. It also holds more unused slots, so its peak use in
  tokens is higher in 8 of the 9 pairs. In multi-turn chat at 4096 tokens,
  the peak is 3840 tokens at block size 64 and 4000 tokens at block size 16.
- The peak logical blocks are the blocks that the same requests would hold
  without sharing. For the shared system prompt at block size 16, 143 used
  blocks hold 444 logical blocks.

## The disaggregation model

The model compares two layouts of one decode GPU that serves `D = 16`
streams. In the colocated layout, the same GPU also runs the prefill of each
new request. In the disaggregated layout, other GPUs run the prefill, and the
prompt KV moves to the decode GPU over a link.

The formulas use the Day 61 plan. It has `N = 7e9` parameters, `L = 32`
layers, `H = 32` query heads, 8 KV heads, head size `d = 128` and 2-byte
values. Thus one token has `b = 131072` KV bytes, and the weights have
`W = 14e9` bytes. `C` is the dense peak of the GPU, and `B` is its memory
bandwidth. For a prompt of `P` tokens and an output of `O` tokens, the model
uses these formulas:

1. Prefill: `F_p = 2 N P + 4 L H d P^2` and `t_p = max(F_p / C, W / B)`.
2. One decode step uses the mid-output context `c = P + O // 2`. Its work is
   `F_d = 2 N D + 4 L D H d c`, and its bytes are `M_d = W + D c b`. Its time
   is `t_d = max(F_d / C, M_d / B)`.
3. In steady state, `D / O` new prompts join each step. A colocated GPU mixes
   their prefill work into its decode steps, as ideal chunked prefill does.
   Its step time is `t_c = max((F_d + (D / O) F_p) / C, M_d / B)`.
4. Disaggregation removes `I = O (t_c - t_d)` from the decode time of each
   request.
5. The prompt KV moves once in `t_kv = latency + P b / R` over a link of rate
   `R`.

Moving the KV cache costs less than the interference that it removes when
`t_kv < I`. The link is fast enough when `(D / O) t_kv <= t_d`. One decode
GPU needs `(D / O) t_p / t_d` prefill GPUs in steady state.

### Declared inputs

All rates come from the Day 82 and Day 83 configs. Each value there has the
status `declared` and names its public source page.

| GPU | Input | Value | Config and source key |
|---|---|---|---|
| NVIDIA A100 80GB SXM | Dense bf16 peak | 312 TFLOP/s | Day 82, a100-product |
| NVIDIA A100 80GB SXM | Memory bandwidth | 2039 GB/s | Day 82, a100-product |
| NVIDIA A100 80GB SXM | NVLink rate of one GPU in one direction | 12 links x 25 GB/s = 300 GB/s | Day 83, ampere-blog |
| NVIDIA A100 80GB SXM | One HDR InfiniBand port | 200 Gb/s = 25 GB/s | Day 83, infiniband-rates |
| NVIDIA H100 SXM | Dense bf16 peak | 1979 / 2 = 989.5 TFLOP/s | Day 82, h100-product |
| NVIDIA H100 SXM | Memory bandwidth | 3350 GB/s | Day 82, h100-product |
| NVIDIA H100 SXM | NVLink rate of one GPU in one direction | 18 links x 25 GB/s = 450 GB/s | Day 83, hopper-blog |
| NVIDIA H100 SXM | One NDR InfiniBand port | 400 Gb/s = 50 GB/s | Day 83, infiniband-rates |
| Both | NVLink step latency | 0.6 us | Day 83, nccl-tuning |
| Both | Network step latency | 2.7 us | Day 83, nccl-tuning |

The H100 page lists 1979 TFLOPS for bf16 with sparsity. Sparsity doubles the
rate, so the model uses half of the listed figure as the dense peak. The model
takes one InfiniBand port for each GPU and the Day 83 step latency as the
fixed cost of one move.

### The model tables

Times are in milliseconds. "Share" is the part of one decode step that the
link needs for the KV of the prompts that join in that step.

NVIDIA A100 80GB SXM, with NVLink 3 in the node and HDR InfiniBand between
nodes:

| Prompt | Output | Prefill ms | Decode step ms | Colocated step ms | Interference removed ms | NVLink KV move ms | NVLink | InfiniBand KV move ms | InfiniBand share | InfiniBand | Prefill GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 32 | 47.711 | 7.936 | 24.601 | 533.297 | 0.448 | disaggregate | 5.371 | 0.338 | disaggregate | 3.01 |
| 1024 | 256 | 47.711 | 8.051 | 8.051 | 0.000 | 0.448 | colocate | 5.371 | 0.042 | colocate | 0.37 |
| 1024 | 2048 | 47.711 | 8.973 | 8.973 | 0.000 | 0.448 | colocate | 5.371 | 0.005 | colocate | 0.04 |
| 4096 | 32 | 211.987 | 11.095 | 106.822 | 3063.260 | 1.790 | disaggregate | 21.478 | 0.968 | disaggregate | 9.55 |
| 4096 | 256 | 211.987 | 11.211 | 14.081 | 734.760 | 1.790 | disaggregate | 21.478 | 0.120 | disaggregate | 1.18 |
| 4096 | 2048 | 211.987 | 12.132 | 12.132 | 0.000 | 1.790 | colocate | 21.478 | 0.014 | colocate | 0.14 |
| 16384 | 32 | 1186.261 | 23.734 | 594.289 | 18257.781 | 7.159 | disaggregate | 85.902 | 1.810 | link-bound | 24.99 |
| 16384 | 256 | 1186.261 | 23.849 | 75.303 | 13172.273 | 7.159 | disaggregate | 85.902 | 0.225 | disaggregate | 3.11 |
| 16384 | 2048 | 1186.261 | 24.771 | 24.771 | 0.000 | 7.159 | colocate | 85.902 | 0.027 | colocate | 0.37 |

NVIDIA H100 SXM, with NVLink 4 in the node and NDR InfiniBand between nodes:

| Prompt | Output | Prefill ms | Decode step ms | Colocated step ms | Interference removed ms | NVLink KV move ms | NVLink | InfiniBand KV move ms | InfiniBand share | InfiniBand | Prefill GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 32 | 15.044 | 4.830 | 7.757 | 93.660 | 0.299 | disaggregate | 2.687 | 0.278 | disaggregate | 1.56 |
| 1024 | 256 | 15.044 | 4.900 | 4.900 | 0.000 | 0.299 | colocate | 2.687 | 0.034 | colocate | 0.19 |
| 1024 | 2048 | 15.044 | 5.461 | 5.461 | 0.000 | 0.299 | colocate | 2.687 | 0.004 | colocate | 0.02 |
| 4096 | 32 | 66.842 | 6.753 | 33.682 | 861.726 | 1.194 | disaggregate | 10.740 | 0.795 | disaggregate | 4.95 |
| 4096 | 256 | 66.842 | 6.823 | 6.823 | 0.000 | 1.194 | colocate | 10.740 | 0.098 | colocate | 0.61 |
| 4096 | 2048 | 66.842 | 7.384 | 7.384 | 0.000 | 1.194 | colocate | 10.740 | 0.011 | colocate | 0.07 |
| 16384 | 32 | 374.041 | 14.446 | 187.386 | 5534.084 | 4.773 | disaggregate | 42.952 | 1.487 | link-bound | 12.95 |
| 16384 | 256 | 374.041 | 14.516 | 23.744 | 2362.379 | 4.773 | disaggregate | 42.952 | 0.185 | disaggregate | 1.61 |
| 16384 | 2048 | 374.041 | 15.077 | 15.077 | 0.000 | 4.773 | colocate | 42.952 | 0.022 | colocate | 0.19 |

Read the tables as follows:

- In each cell, compute sets the prefill time and memory bandwidth sets the
  decode step time. Thus the prefill time comes from the declared compute,
  and the decode time comes from the declared bandwidth.
- A long output gives few new prompts per step. Their prefill work then fits
  in the idle compute of the memory-bound decode steps. The colocated step
  takes no more time than a decode step, so disaggregation removes nothing.
  The verdict is `colocate`.
- A long prompt with a short output gives much prefill work per step. The
  work is more than the idle compute, so each decode step takes longer.
  Disaggregation then removes much more time than the KV move costs. The
  verdict is `disaggregate`.
- At 16384 prompt tokens and 32 output tokens, half a request joins in each
  step. One InfiniBand port then needs more than a whole decode step for its
  KV, so the link is too slow. The verdict is `link-bound`.
- The H100 has more compute for each byte of bandwidth than the A100. Thus its
  decode steps hold more idle compute, and it colocates in more cells.
- Where disaggregation removes any time in this grid, the KV move costs much
  less. At 4096 prompt tokens, the break-even link rate is below 1 GB/s. The
  report gives this rate for each cell.

The disaggregated layout uses more GPUs. The last column gives the prefill
GPUs that one decode GPU needs in steady state, up to 25 on the A100. Thus the
model compares the latency of the requests on one decode GPU. It does not
compare the cost per GPU. The vLLM page "Disaggregated Prefilling" states:
"Disaggregated prefill DOES NOT improve throughput." The same page names
"Controlling tail ITL" as a reason to use it. The report gives the tail ITL
without chunking, `t_d + t_p`, for each cell: one decode step that waits for a
whole prefill.

### Limits of the model

- One GPU holds the whole model. The model has no tensor or pipeline
  parallelism.
- All D streams have the same P and O. The model puts each stream at the
  mid-output context.
- The times use the declared peaks with no kernel efficiency. Thus each
  prefill, decode step, colocated step and KV move time is a lower bound for
  the work that the model counts. The interference removed is a difference of
  two such bounds, so it is not a bound. A lower kernel efficiency can make it
  larger or smaller, so a verdict can change.
- The colocated layout gets ideal chunked prefill. This is the best case for
  colocation.
- The prefill FLOPs count the full P x P attention, as the Day 61 formula
  does. A causal mask needs about half of the attention term. At 16384 prompt
  tokens, a causal kernel does about 19 percent less prefill work. Thus the
  prefill times and the colocated steps of the model can be longer than a
  causal kernel needs.
- The KV moves once, after the prefill, at the full link rate. The model has
  no overlap of the move with compute, no compression and no contention.
- The model has no queues, no prefix cache and no preemption.
- The Day 61 plan is a lab plan of a 7B-class decoder. It is not a published
  checkpoint.

## The sealed report and its verifier

The report holds the config, the three referenced configs, the stated rules,
the replayed example, each workload run, each model cell and a summary. Two
builds give the same bytes. The report holds no host name, clock or time. A
SHA-256 over the canonical JSON of all other fields seals the report. The seal
detects drift. It is not a signature.

The verifier in `prefix_cache_verify` trusts no number in the report. It
recomputes each section with its own code:

- It makes the token streams and the requests again, from SHA-256 counter
  blocks with labels that the verifier pins.
- It computes the KV stand-ins and the content digests with `hashlib` only.
- It runs the prefix cache on plain lists. There, a key is an integer that
  interns the pair of the parent key and the block tokens. Thus the check
  needs no hash of its own.
- It computes each number of the model in fractions, from the raw values of
  the embedded configs, with its own decimal rounding.

The verifier compares JSON types strictly, so an integer never matches a bool
or a float. It names the first field that differs. Last, the report must
equal a fresh build, byte for byte. The tests change one field at a time,
seal the report again and check that the verifier names that field. One test
plants a bug in the release order of the lab. Each run still reads cold-run
KV, but the verifier names the first step of the example that changes.

The CI job `prefix-cache-cpu` runs the tests of this lab and of the earlier
prefix lab on a Linux runner with CPU-only torch.

## Differences from vLLM

The lab follows the design page. The vLLM source at commit 155488d8 is
different from the page and from the lab in these points:

- `BlockPool.free_blocks` puts a freed block without a hash at the head of the
  free queue, so vLLM uses it again first. The page and the lab put each freed
  block at the tail.
- `BlockPool` takes one null block from the free queue at start. The page
  example and the lab have no null block.
- The default `sha256` key of vLLM hashes a pickle. The lab hashes canonical
  JSON, so each Python gives the same key.
- vLLM adds extra keys for LoRA, multimodal inputs and cache salts. The lab
  has no extra keys.
- vLLM writes the KV of a sampled token in the next forward pass. The lab
  writes it in the same decode step.
- vLLM preempts a request when no free block is available. The lab admits a
  request only when its whole life fits, so it never preempts.

## The honest boundary

- No vLLM server, model, tokenizer or GPU ran for this lab.
- The hit rates, saved tokens and peaks come from a CPU simulation with
  synthetic tokens. They show how the cache rules act on these workloads.
  They do not predict the hit rate of a real service.
- The disaggregation table is a model on declared inputs. It gives no TTFT,
  tokens per second or cost of a real server.
- The lab timed nothing. The host line of `simulate` and `workload` gives the
  load averages and `timed=false`.

## What Ajay must still do

- Ajay must still watch "Disaggregated Prefill and KV Cache Storage in vLLM".
- Ajay must still watch "Advanced Techniques for Maximizing vLLM Performance".
- Ajay must still start a real vLLM server and load-test it. The exercise
  asks for TTFT, tokens per second and cost per million tokens at 3 batch
  sizes. This lab records none of them.
- Ajay must still read the prefix cache hit rate that a real vLLM server
  reports. Ajay must still compare it with the hit rates of this simulator on
  a workload of the same shape.
