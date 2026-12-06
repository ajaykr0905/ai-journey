# Radix prefix cache and cache-aware scheduling: a CPU simulator

Day 89 of the curriculum follows two talks. The first is GPU MODE Lecture 35
"SGLang Performance Optimization". The second is the Ray Summit talk "The
Evolution of Multi-GPU Inference in vLLM". The tracker notes name three
topics: "RadixAttention, scheduler design, and how SGLang differs from vLLM."
The exercise is "Benchmark vLLM vs SGLang on the same model and hardware.
Publish the comparison." This lab is the model half of Day 89.

The lab does these steps:

1. It simulates an exact radix tree prefix cache, as Section 3 of the SGLang
   paper describes RadixAttention.
2. It runs the Day 87 workloads on the radix cache and on the Day 87 block
   cache, with the same token budget. Five small cases show where the two
   designs differ.
3. It runs the longest-shared-prefix-first order of the paper against
   first-come, first-served order. It gives the hit rate and a simulated time
   from two declared costs.
4. It shows the starvation risk of the cache-aware order with an explicit
   case.
5. It seals one report, and an independent verifier checks the report on any
   CPU.

The lab ran on an Apple M3 Pro host with no NVIDIA GPU, no CUDA, no SGLang
and no vLLM. Thus no SGLang or vLLM server ran for this lab, and the lab times
nothing. The token ids are synthetic, and each KV slot holds a stand-in, not a
tensor. Each time in this guide comes from a declared cost model.

Ajay must still watch both talks. Ajay must still benchmark vLLM against
SGLang on real hardware. This lab does not replace them.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.radix_cache_cli simulate
PYTHONPATH=src python -m ai_journey.radix_cache_cli compare \
  --config config/day-89-radix-cache.json
PYTHONPATH=src python -m ai_journey.radix_cache_cli compare \
  --config config/day-89-radix-cache.json \
  --workload few-shot --cache-tokens 4096
PYTHONPATH=src python -m ai_journey.radix_cache_cli schedule \
  --config config/day-89-radix-cache.json \
  --output /tmp/day-89-radix-cache.json
PYTHONPATH=src python -m ai_journey.radix_cache_cli verify \
  --report /tmp/day-89-radix-cache.json \
  --config config/day-89-radix-cache.json
```

The parser uses the program name `ai-journey-radix-cache`. An install of
the package adds a console script of that name, and it runs the same
commands. From a source checkout, the commands run the module.

- `simulate` replays the worked example on the radix tree. It prints one line
  for each step, the totals and a host line. The host line gives the load
  averages and `timed=false`.
- `compare` runs the five cases and the comparison grid. `--workload` and
  `--cache-tokens` pick rows of the grid.
- `schedule` runs both orders on each insert rule. Then it runs the Theorem
  3.1 batch and the starvation case.
- With `--output`, `compare` and `schedule` write the same sealed report of
  the whole config. The command checks the report before it writes it. It
  never writes over the config or the Day 87 config.
- `verify` recomputes a report. With `--config`, the report must also come
  from that config and from the Day 87 config beside it.

The exit codes are:

- 0: success.
- 1: a run or a report failed its check.
- 2: a usage error, an input that is not valid or readable, or a refused
  output.

The Day 73 to 82 labs use exit code 3 for a host without a runtime. No command
here needs SGLang, vLLM, a GPU or a network, so this lab never returns 3.

## Sources

The radix cache and the orders follow one paper: Zheng et al., "SGLang:
Efficient Execution of Structured Language Model Programs",
arXiv:2312.07104v2, https://arxiv.org/abs/2312.07104v2. The `sources` table of
`config/day-89-radix-cache.json` gives the paper and the date that it was
read, 2026-12-06.

The config keeps the exact words of each statement that the lab follows, with
its section. This table quotes each statement or a part of it:

| Key | Section | Words from the paper |
|---|---|---|
| radix-tree | 3 | "a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors" |
| page-size | 3 | "These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token." |
| lru-leaf | 3 | "we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted." |
| reference-counter | 3 | "each node maintains a reference counter indicating how many running requests are using it. A node is evictable if its reference counter is zero." |
| shared-pool | 3 | "we do not preallocate a fixed-size memory pool as a cache. Instead, we let the cached tokens and the currently running requests share the same memory pool." |
| cache-aware-order | 3 | "we sort the requests by matched prefix length and prioritize requests with longer matched prefixes instead of using a first-come, first-served schedule" |
| dfs-order | 3 | "The longest-shared-prefix-first order is equivalent to a depth-first search order." |
| starvation | 3 | "While greedy cache-aware scheduling can achieve high throughput, it can lead to starvation. We leave its integration with other fair scheduling methods [42] as future work." |
| output-recompute | 3, footnote 2 | "the unpredictable number of output tokens can cause the recomputation of the KV cache" |
| near-optimal | 6.2 | "showing that our cache-aware scheduling approaches 96% of the optimal hit rate on average." |
| vllm-baseline | 6.1 | "We use vLLM v0.2.5 and its default API server" |
| vllm-related | 7 | "vLLM [23] and ChunkedAttention [58] explore some simple reuse cases (e.g., system prompt sharing) but do not cover multi-level tree-structured sharing or LRU caching." |
| fair-future-work | 8 | "fixing starvation in cache-aware scheduling [42]" |

The config also pins the Day 87 config, `config/day-87-prefix-cache.json`, by
the SHA-256 of its canonical JSON. The lab takes the workloads, the block
sizes, the cache sizes and the batch limit from that file. If a value in that
file changes, the load stops.

## The radix tree

The tree maps runs of token ids to their KV, with one page for each token.
These rules follow Section 3 and Algorithm 1 of the paper:

1. An edge holds a run of tokens of any length. A match or an insert that ends
   inside an edge splits the node in two. The upper part keeps the head of the
   edge. A split moves no KV.
2. Each node counts the running requests that hold it. A request locks the
   path of its match before it takes slots. Thus its own allocation cannot
   evict its hit.
3. When too few slots are free, the cache evicts whole leaves that no request
   holds, least recently used first. A parent that loses its last child
   becomes a leaf, and it can go next.
4. The tree tokens and the private tokens of running requests share one pool
   of slots.

The lab adds two rules of its own and a choice of insert rule:

- A hit covers at most the prompt tokens - 1, because a request must compute
  its last prompt token to get logits. The paper states no cap. The lab takes
  the cap of the Day 87 lab, without its rounding to whole blocks.
- Each match and each insert takes the next tick of a logical clock and
  stamps each node on its path. Thus no two leaves have the same stamp, and
  the least recently used leaf is unique.
- The insert rule `finish` adds a request to the tree when it finishes, as
  Algorithm 1 in Appendix A.2 of the paper does. The insert rule `prefill`
  adds the prompt right after its prefill, as the Day 87 block cache keys a
  full block after prefill.

Each slot holds the Day 87 KV stand-in. The stand-in is the SHA-256 of the
stand-in before it and the token id of the slot, cut to 16 bytes. Thus a wrong
hit shows as content that is different from a run with no cache.

Seeded random runs check the invariants. Each run mixes admit, decode, finish,
match, peek and evict steps on a small vocabulary, so prefixes often match in
part. After each step, every count, stamp, link and stand-in must hold. A
match must never change the cached content. An eviction must never remove a
node that a running request holds.

### Worked example from the simulator

The example follows the shape of Figure 3 of the paper, with token ids in
place of text. It uses a pool of 22 tokens and the insert rule `finish`. The
system prompt is 1-6. Chat 1 sends 11-12 and gets 13-14. Then it sends 21-22
and gets 23-24. Chat 2 sends 31-32 and gets 33-34. A few-shot prompt 41-48
gets 49-50. Request r5 sends the whole of chat 2 again. Time 16 is an explicit
eviction. `simulate` prints this table:

| Time | Step | Hit tokens | Computed tokens | Inserted tokens | Split | Evicted | Tree after the step | Free | Evictable | Protected | Private |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | admit r1, 8 prompt tokens | 0 | 8 | - | none | none | `-` | 14 | 0 | 0 | 8 |
| 2 | decode r1, 2 tokens | - | - | - | none | none | `-` | 12 | 0 | 0 | 10 |
| 3 | finish r1 | - | - | 10 | none | none | `1-6,11-14` | 12 | 10 | 0 | 0 |
| 4 | admit r2, 12 prompt tokens | 10 | 2 | - | none | none | `1-6,11-14@1` | 10 | 0 | 10 | 2 |
| 5 | decode r2, 2 tokens | - | - | - | none | none | `1-6,11-14@1` | 8 | 0 | 10 | 4 |
| 6 | finish r2 | - | - | 4 | none | none | `1-6,11-14{21-24}` | 8 | 14 | 0 | 0 |
| 7 | admit r3, 8 prompt tokens | 6 | 2 | - | 1-6 / 11-14 | none | `1-6@1{11-14{21-24}}` | 6 | 8 | 6 | 2 |
| 8 | admit r4, 8 prompt tokens | 0 | 8 | - | none | 21-24 | `1-6@1{11-14}` | 2 | 4 | 6 | 10 |
| 9 | decode r4, 2 tokens | - | - | - | none | none | `1-6@1{11-14}` | 0 | 4 | 6 | 12 |
| 10 | decode r3, 2 tokens | - | - | - | none | 11-14 | `1-6@1` | 2 | 0 | 6 | 14 |
| 11 | finish r3 | - | - | 4 | none | none | `1-6{31-34}` | 2 | 10 | 0 | 10 |
| 12 | finish r4 | - | - | 10 | none | none | `1-6{31-34} 41-50` | 2 | 20 | 0 | 0 |
| 13 | admit r5, 10 prompt tokens | 9 | 1 | - | 31-33 / 34 | none | `1-6@1{31-33@1{34}} 41-50` | 1 | 11 | 9 | 1 |
| 14 | decode r5, 1 token | - | - | - | none | none | `1-6@1{31-33@1{34}} 41-50` | 0 | 11 | 9 | 2 |
| 15 | finish r5 | - | - | 1 | none | none | `1-6{31-33{34{35}}} 41-50` | 1 | 21 | 0 | 0 |
| 16 | evict 5 tokens | - | - | - | none | 41-50 | `1-6{31-33{34{35}}}` | 11 | 11 | 0 | 0 |

In the tree column, `a{b c}` means that b and c are the children of a. `@n`
marks a node that n running requests hold, and `-` is an empty tree. Free
slots hold no KV. Evictable tokens are tree tokens that no request
holds. Protected tokens are tree tokens that a running request holds. Private
tokens are the slots of running requests outside the tree.

Read the table as follows:

- At time 4, r2 hits all 10 cached tokens of chat 1. Its prompt has 12
  tokens, so the cap allows a hit of 11.
- At time 7, r3 shares only the system prompt 1-6. The match ends inside the
  edge 1-6,11-14, so the node splits into 1-6 and 11-14. Step (4) of Figure 3
  splits a node in the same way, so that two chats share the system prompt.
- At time 8, r4 needs 8 slots and finds 6 free. The least recently used leaf
  is 21-24, so it goes. The node 1-6 stays, because r3 holds it.
- At time 10, the node 11-14 is a leaf now. r3 needs slots for its output, so
  11-14 goes next.
- At time 13, r5 sends the 10 tokens of chat 2, and the tree holds all of
  them. The hit stops at 9 tokens, and the match splits 31-34 into 31-33 and
  34.
- At time 15, r5 finishes. The tree holds token 34 already, so it frees the
  copy that r5 computed as a duplicate.
- At time 16, the explicit eviction of 5 tokens takes the least recently used
  leaf 41-50. A whole leaf goes, so the eviction frees 10 tokens.

`simulate` checks five of these facts and prints
`example facts_matching=5/5`. Over the 16 steps, 25 of 46 prompt tokens hit,
so the hit rate is 0.543. The run has 2 splits, 3 evicted nodes with 18 tokens
and 1 duplicate token.

## The Day 87 block cache against the radix cache

Both designs serve the same requests with the same budget. A cache size
counts KV slots in tokens. Thus a block cache of 4096 tokens at block size 16
has 256 blocks. A radix cache of 4096 tokens has 4096 pages of one token. The
block side is the Day 87 cache with its own rules.

### Five cases

Each case is a tiny run that isolates one difference. The block side uses
block size 4. Each run reads the same stand-ins as a run with no cache. A
request starts only after the request in its Waits for column finishes.

| Case | Request | Prompt | Output | Waits for |
|---|---|---|---|---|
| prefix-ends-inside-a-block | r1 | 1-10 | 90 | none |
| prefix-ends-inside-a-block | r2 | 1-6,21-24 | 91 | r1 |
| fully-cached-prompt | r1 | 1-16 | 90 | none |
| fully-cached-prompt | r2 | 1-16 | 91 | r1 |
| partial-last-block | r1 | 1-6 | 7-9 | none |
| partial-last-block | r2 | 1-9,30 | 91 | r1 |
| same-step-sharing | r1 | 1-8,11-12 | 90 | none |
| same-step-sharing | r2 | 1-8,21-22 | 91 | none |
| whole-leaf-eviction | r1 | 1-20 | 21-24 | none |
| whole-leaf-eviction | r2 | 50-54 | 55 | r1 |
| whole-leaf-eviction | r3 | 1-20 | 90 | r2 |

| Case | Cache | Hit tokens of each request | Evicted tokens | Peak cached tokens |
|---|---|---|---|---|
| prefix-ends-inside-a-block | block-4 | 0, 4 | 0 | 15 |
| prefix-ends-inside-a-block | radix-finish | 0, 6 | 0 | 16 |
| prefix-ends-inside-a-block | radix-prefill | 0, 6 | 0 | 16 |
| fully-cached-prompt | block-4 | 0, 12 | 0 | 21 |
| fully-cached-prompt | radix-finish | 0, 15 | 0 | 19 |
| fully-cached-prompt | radix-prefill | 0, 15 | 0 | 18 |
| partial-last-block | block-4 | 0, 8 | 0 | 11 |
| partial-last-block | radix-finish | 0, 9 | 0 | 11 |
| partial-last-block | radix-prefill | 0, 9 | 0 | 11 |
| same-step-sharing | block-4 | 0, 8 | 0 | 13 |
| same-step-sharing | radix-finish | 0, 0 | 0 | 22 |
| same-step-sharing | radix-prefill | 0, 8 | 0 | 14 |
| whole-leaf-eviction | block-4 | 0, 0, 16 | 8 | 26 |
| whole-leaf-eviction | radix-finish | 0, 0, 0 | 24 | 27 |
| whole-leaf-eviction | radix-prefill | 0, 0, 19 | 4 | 27 |

The cases show these differences:

- `prefix-ends-inside-a-block`: r2 shares 6 tokens with r1. The block cache
  hits 4 of the 6 shared tokens, because a block hits only as a whole. The
  radix cache hits all 6.
- `fully-cached-prompt`: r2 sends the 16 tokens of r1 again. Both caches leave
  the last prompt token to compute. The hit is 15 of 16 tokens on the radix
  cache and 12 on the block cache, which keeps whole blocks only.
- `partial-last-block`: token 9 sat in the partial last block of r1. A partial
  block has no key, so the block cache cannot hit it. The radix cache hits 9
  tokens and the block cache 8.
- `same-step-sharing`: r1 and r2 start in the same step and share 8 tokens.
  The block cache keys a full block right after prefill, so r2 hits 8 tokens.
  With the rule `finish`, r2 hits nothing, because r1 enters the tree only
  when it finishes. The rule `prefill` hits 8 tokens.
- `whole-leaf-eviction`: on the radix cache, r2 needs 6 slots and finds 4
  free. With the rule `finish`, r1 is one leaf of 24 tokens, so the cache
  evicts the whole leaf of 24 tokens. Thus r3 hits nothing. With the rule
  `prefill`, the output 21-24 is a leaf of its own, and only that leaf goes.
  Thus r3 hits 19 tokens with the rule `prefill` and 16 on the block cache.

### The workloads and the run rule

The Day 87 config fixes three seeded synthetic workloads with seed 87. The
Day 87 guide, `docs/prefix-cache-disaggregation-lab.md`, describes how the
lab makes them. No tokenizer or model made these tokens.

| Workload | Requests | Prompt tokens | Output tokens | Longest request |
|---|---|---|---|---|
| shared-system-prompt | 48 | 39279 | 2608 | 960 |
| multi-turn-chat | 48 | 32682 | 5915 | 1474 |
| few-shot | 48 | 32467 | 1290 | 752 |

Each grid run keeps the Day 87 run rule in arrival order:

1. At each step, the run admits ready requests in order, up to 8 running
   requests. A chat turn is ready only after the previous turn of its
   conversation finishes.
2. A request fits when the pool can hold its whole prompt and output after
   what the running requests still need.
3. The run stops admitting at the first request that does not fit. The table
   counts each such step as an admission wait.
4. Then each running request decodes one token.

Thus no decode lacks a slot, and the run never preempts a request. The grid
has the block sizes 16 and 64 and the cache sizes of 4096, 8192 and 32768
tokens. The radix cache runs with each insert rule.

### Hit rate, saved prefill tokens and peaks

The hit rate is hit tokens over prompt tokens, as Section 3 of the paper
defines it. The saved prefill tokens are the hit tokens. Peak used slots
counts the slots of running requests: used blocks times the block size, or
the protected and private tokens of the radix cache. Peak cached tokens
counts each token whose KV the pool holds for use or reuse. For blocks, those
are the tokens in blocks in use and in cached free blocks. For the radix
cache, those are the tree tokens and the private tokens.

The report rule `counts` names the unit of each count that depends on the
side. A block side counts evictions and duplicates in blocks. The radix cache
counts evicted nodes and duplicate tokens. Thus the table gives evicted tokens,
which both sides count in the same unit.

All 36 runs read the same stand-ins as a run with no cache.

| Workload | Cache tokens | Cache | Hit rate | Saved prefill tokens | Peak used slots | Peak cached tokens | Evicted tokens | Admission waits | Steps |
|---|---|---|---|---|---|---|---|---|---|
| shared-system-prompt | 4096 | block-16 | 0.823 | 32336 | 2288 | 3933 | 5344 | 0 | 342 |
| shared-system-prompt | 4096 | block-64 | 0.766 | 30080 | 2816 | 3645 | 7168 | 0 | 342 |
| shared-system-prompt | 4096 | radix-finish | 0.784 | 30800 | 3866 | 4096 | 4992 | 81 | 374 |
| shared-system-prompt | 4096 | radix-prefill | 0.838 | 32900 | 2140 | 4096 | 4923 | 0 | 342 |
| shared-system-prompt | 8192 | block-16 | 0.823 | 32336 | 2288 | 7730 | 1536 | 0 | 342 |
| shared-system-prompt | 8192 | block-64 | 0.766 | 30080 | 2816 | 6818 | 3968 | 0 | 342 |
| shared-system-prompt | 8192 | radix-finish | 0.713 | 28000 | 6853 | 8192 | 838 | 0 | 342 |
| shared-system-prompt | 8192 | radix-prefill | 0.838 | 32900 | 2140 | 8192 | 838 | 0 | 342 |
| shared-system-prompt | 32768 | block-16 | 0.823 | 32336 | 2288 | 9202 | 0 | 0 | 342 |
| shared-system-prompt | 32768 | block-64 | 0.766 | 30080 | 2816 | 10626 | 0 | 0 | 342 |
| shared-system-prompt | 32768 | radix-finish | 0.713 | 28000 | 6853 | 8987 | 0 | 0 | 342 |
| shared-system-prompt | 32768 | radix-prefill | 0.838 | 32900 | 2140 | 8987 | 0 | 0 | 342 |
| multi-turn-chat | 4096 | block-16 | 0.261 | 8528 | 4000 | 4092 | 25664 | 1108 | 1449 |
| multi-turn-chat | 4096 | block-64 | 0.241 | 7872 | 3840 | 4070 | 25472 | 1136 | 1472 |
| multi-turn-chat | 4096 | radix-finish | 0.254 | 8315 | 3970 | 4096 | 26461 | 1108 | 1449 |
| multi-turn-chat | 4096 | radix-prefill | 0.263 | 8586 | 3970 | 4096 | 26190 | 1108 | 1449 |
| multi-turn-chat | 8192 | block-16 | 0.830 | 27136 | 7760 | 8149 | 3072 | 132 | 885 |
| multi-turn-chat | 8192 | block-64 | 0.797 | 26048 | 7808 | 8019 | 3520 | 132 | 914 |
| multi-turn-chat | 8192 | radix-finish | 0.835 | 27277 | 7711 | 8192 | 3427 | 128 | 885 |
| multi-turn-chat | 8192 | radix-prefill | 0.839 | 27428 | 7711 | 8192 | 2980 | 128 | 885 |
| multi-turn-chat | 32768 | block-16 | 0.857 | 28016 | 8240 | 10242 | 0 | 0 | 885 |
| multi-turn-chat | 32768 | block-64 | 0.832 | 27200 | 8448 | 10050 | 0 | 0 | 885 |
| multi-turn-chat | 32768 | radix-finish | 0.866 | 28314 | 8207 | 10283 | 0 | 0 | 885 |
| multi-turn-chat | 32768 | radix-prefill | 0.866 | 28314 | 8207 | 10283 | 0 | 0 | 885 |
| few-shot | 4096 | block-16 | 0.689 | 22384 | 3808 | 4066 | 7072 | 49 | 185 |
| few-shot | 4096 | block-64 | 0.643 | 20864 | 3968 | 3939 | 7872 | 60 | 187 |
| few-shot | 4096 | radix-finish | 0.298 | 9665 | 3801 | 4096 | 19207 | 193 | 244 |
| few-shot | 4096 | radix-prefill | 0.659 | 21399 | 3718 | 4096 | 8313 | 49 | 185 |
| few-shot | 8192 | block-16 | 0.797 | 25888 | 4368 | 7522 | 32 | 0 | 179 |
| few-shot | 8192 | block-64 | 0.783 | 25408 | 4672 | 6232 | 896 | 0 | 179 |
| few-shot | 8192 | radix-finish | 0.718 | 23300 | 5494 | 7429 | 0 | 0 | 179 |
| few-shot | 8192 | radix-prefill | 0.811 | 26328 | 4306 | 7429 | 0 | 0 | 179 |
| few-shot | 32768 | block-16 | 0.797 | 25888 | 4368 | 7522 | 0 | 0 | 179 |
| few-shot | 32768 | block-64 | 0.783 | 25408 | 4672 | 7010 | 0 | 0 | 179 |
| few-shot | 32768 | radix-finish | 0.718 | 23300 | 5494 | 7429 | 0 | 0 | 179 |
| few-shot | 32768 | radix-prefill | 0.811 | 26328 | 4306 | 7429 | 0 | 0 | 179 |

| Cache | Saved prefill tokens in its 9 runs |
|---|---|
| block-16 | 234848 |
| block-64 | 223040 |
| radix-finish | 206971 |
| radix-prefill | 237083 |

The tables show these results:

- Pages of one token keep a whole shared prefix. In the shared system prompt
  with the rule `prefill`, 47 requests hit all 700 system tokens: 32900
  tokens. Block size 16 hits 688 of them: 32336 tokens.
- With the rule `finish`, a request can hit only the KV of requests that
  finished before it started. At 8192 and 32768 cache tokens, all 8
  requests of step 0 compute the system prompt, so only 40 requests hit it:
  28000 tokens. At 4096 tokens, only 4 requests fit in step 0, so 44 requests
  hit it, and the run has 81 admission waits.
- On a tight cache, private copies fill the pool. In few-shot at 4096 tokens,
  the rule `finish` hits 9665 tokens and the rule `prefill` 21399 tokens. With
  the rule `finish`, the tree frees 1832 duplicate tokens at finish. These are
  private copies of prefixes that another request added first. The copies
  take slots of the pool. The rule `finish` evicts 19207 tokens, and the rule
  `prefill` evicts 8313.
- At 4096 tokens, the radix cache fills the whole pool in each workload, and
  no block run reaches 4096 cached tokens. A block side counts the tokens in
  its blocks, and a partial block holds unused slots.
- Over the whole grid, the rule `prefill` saves the most prefill tokens. The
  rule `finish` saves the fewest.
- The radix cache in multi-turn chat at 32768 tokens hits 28314 tokens against
  28016 at block size 16. The block cache can hit only whole blocks of each
  history.

## Cache-aware scheduling

Section 3 of the paper sorts the waiting requests by matched prefix length
and serves the longer matches first. Algorithm 1 in Appendix A.2 does this for
continuous batching. Theorem 3.1 states that a depth-first order of the radix
tree of the requests gives the optimal hit rate of an offline batch. The cache
must hold at least the longest request. The theorem also states that the
longest-shared-prefix-first order is such an order.

The lab runs two orders on the radix cache:

- `fcfs` keeps arrival order.
- `lspf` sorts the ready requests once in each step by the hit that each one
  would get now, longest first. It keeps arrival order on a tie. As in
  Algorithm 1, a step sorts before it admits anyone.

The loop of the lab differs from Algorithm 1 in three points:

- Algorithm 1 tests each sorted request and skips a request that does not
  fit. The lab keeps the Day 87 run rule and stops at the first request that
  does not fit.
- Algorithm 1 states no limit on running requests. The lab keeps the Day 87
  limit of 8.
- The lab admits a request only when the pool can hold its whole prompt and
  output. Algorithm 1 compares `req.size()` with the available size, and its
  text does not define `req.size()`.

### The declared time model

The config declares two costs for each token. They are lab choices, not
measurements:

| Cost | Microseconds | Status | Basis |
|---|---|---|---|
| prefill_microseconds_per_token | 50 | declared | A lab choice, not a measurement: one computed prompt token. |
| decode_microseconds_per_token | 500 | declared | A lab choice, not a measurement: one decoded output token costs 10 prompt tokens. |

With these costs, one decode token costs as much as 10 prefill tokens. The
simulated time of a run is
`seconds = (50 x computed prefill tokens + 500 x decode tokens) / 10^6`. The
throughput is the decode tokens over that time. The model has no step cost.
Thus a larger batch gains nothing, and an order changes the time only through
the prefill tokens that it saves. The simulated seconds are a model. They are
not a measurement.

### Both orders on the Day 87 workloads

| Workload | Cache tokens | Cache | Order | Hit rate | Computed prefill tokens | Simulated seconds | Output tokens per simulated second | Longest wait steps | Total wait steps |
|---|---|---|---|---|---|---|---|---|---|
| shared-system-prompt | 4096 | radix-finish | fcfs | 0.784 | 8479 | 1.728 | 1509.3 | 326 | 8097 |
| shared-system-prompt | 4096 | radix-finish | lspf | 0.784 | 8479 | 1.728 | 1509.3 | 326 | 8097 |
| shared-system-prompt | 4096 | radix-prefill | fcfs | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| shared-system-prompt | 4096 | radix-prefill | lspf | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| shared-system-prompt | 8192 | radix-finish | fcfs | 0.713 | 11279 | 1.868 | 1396.2 | 296 | 6625 |
| shared-system-prompt | 8192 | radix-finish | lspf | 0.713 | 11279 | 1.868 | 1396.2 | 296 | 6625 |
| shared-system-prompt | 8192 | radix-prefill | fcfs | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| shared-system-prompt | 8192 | radix-prefill | lspf | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| shared-system-prompt | 32768 | radix-finish | fcfs | 0.713 | 11279 | 1.868 | 1396.2 | 296 | 6625 |
| shared-system-prompt | 32768 | radix-finish | lspf | 0.713 | 11279 | 1.868 | 1396.2 | 296 | 6625 |
| shared-system-prompt | 32768 | radix-prefill | fcfs | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| shared-system-prompt | 32768 | radix-prefill | lspf | 0.838 | 6379 | 1.623 | 1607.0 | 296 | 6625 |
| multi-turn-chat | 4096 | radix-finish | fcfs | 0.254 | 24367 | 4.176 | 1416.5 | 346 | 4088 |
| multi-turn-chat | 4096 | radix-finish | lspf | 0.748 | 8250 | 3.370 | 1755.2 | 575 | 2447 |
| multi-turn-chat | 4096 | radix-prefill | fcfs | 0.263 | 24096 | 4.162 | 1421.1 | 346 | 4088 |
| multi-turn-chat | 4096 | radix-prefill | lspf | 0.748 | 8220 | 3.368 | 1756.0 | 575 | 2447 |
| multi-turn-chat | 8192 | radix-finish | fcfs | 0.835 | 5405 | 3.228 | 1832.5 | 80 | 128 |
| multi-turn-chat | 8192 | radix-finish | lspf | 0.840 | 5238 | 3.219 | 1837.3 | 75 | 162 |
| multi-turn-chat | 8192 | radix-prefill | fcfs | 0.839 | 5254 | 3.220 | 1836.8 | 80 | 128 |
| multi-turn-chat | 8192 | radix-prefill | lspf | 0.840 | 5238 | 3.219 | 1837.3 | 75 | 162 |
| multi-turn-chat | 32768 | radix-finish | fcfs | 0.866 | 4368 | 3.176 | 1862.5 | 0 | 0 |
| multi-turn-chat | 32768 | radix-finish | lspf | 0.866 | 4368 | 3.176 | 1862.5 | 0 | 0 |
| multi-turn-chat | 32768 | radix-prefill | fcfs | 0.866 | 4368 | 3.176 | 1862.5 | 0 | 0 |
| multi-turn-chat | 32768 | radix-prefill | lspf | 0.866 | 4368 | 3.176 | 1862.5 | 0 | 0 |
| few-shot | 4096 | radix-finish | fcfs | 0.298 | 22802 | 1.785 | 722.6 | 217 | 5386 |
| few-shot | 4096 | radix-finish | lspf | 0.735 | 8610 | 1.076 | 1199.4 | 154 | 3408 |
| few-shot | 4096 | radix-prefill | fcfs | 0.659 | 11068 | 1.198 | 1076.4 | 150 | 3531 |
| few-shot | 4096 | radix-prefill | lspf | 0.773 | 7369 | 1.013 | 1272.9 | 140 | 3134 |
| few-shot | 8192 | radix-finish | fcfs | 0.718 | 9167 | 1.103 | 1169.2 | 144 | 3245 |
| few-shot | 8192 | radix-finish | lspf | 0.682 | 10313 | 1.161 | 1111.4 | 142 | 3196 |
| few-shot | 8192 | radix-prefill | fcfs | 0.811 | 6139 | 0.952 | 1355.1 | 144 | 3245 |
| few-shot | 8192 | radix-prefill | lspf | 0.811 | 6139 | 0.952 | 1355.1 | 143 | 3157 |
| few-shot | 32768 | radix-finish | fcfs | 0.718 | 9167 | 1.103 | 1169.2 | 144 | 3245 |
| few-shot | 32768 | radix-finish | lspf | 0.682 | 10313 | 1.161 | 1111.4 | 142 | 3196 |
| few-shot | 32768 | radix-prefill | fcfs | 0.811 | 6139 | 0.952 | 1355.1 | 144 | 3245 |
| few-shot | 32768 | radix-prefill | lspf | 0.811 | 6139 | 0.952 | 1355.1 | 143 | 3157 |

This table compares `lspf` with `fcfs` in each pair of runs that differ only
in the order:

| Cache | More hits | Same hits | Fewer hits | Higher throughput | Longer longest wait |
|---|---|---|---|---|---|
| radix-finish | 3 | 4 | 2 | 3 | 1 |
| radix-prefill | 3 | 6 | 0 | 3 | 1 |

The tables show these results:

- In the shared system prompt, each request gets the same hit, so the two
  orders give the same run.
- In multi-turn chat at 4096 tokens, the order serves first the turns whose
  history the cache still holds. With the rule `finish`, it nearly triples
  the hit rate, from 0.254 to 0.748. The time falls from 4.176 to 3.370
  simulated seconds. The order lowers the total wait from 4088 to 2447 steps,
  but the longest wait grows from 346 to 575 steps.
- In few-shot at 4096 tokens, the order raises the hit rate of the rule
  `finish` from 0.298 to 0.735. It raises the hit rate of the rule `prefill`
  from 0.659 to 0.773.
- With the rule `prefill`, the order never lowers the hits.
- With the rule `finish`, the order can lower the hits. In few-shot at 8192
  and 32768 tokens, the order lowers the hit rate of the rule `finish` from
  0.718 to 0.682. Five requests share one template of 579 tokens. None of them
  is among the first 8 requests, so no request puts their template in the
  tree, and their hit stays 0. The order puts them behind every other request.
  They start between steps 132 and 142, and none of them finishes before the
  last one starts. Thus none of the five hits the template. In arrival order,
  3 of the 5 hit it. With the rule `prefill`, 4 of the 5 hit it in both
  orders.
- The model has no step cost, so the throughput rises in exactly the pairs
  where the hits rise.

### The Theorem 3.1 batch

The batch has 18 requests with 504 prompt tokens. Their prompts form a radix
tree of three levels. The tree has 3 first segments of 16 tokens. Each has 3
second segments of 8 tokens, and each of those has 2 leaves of 4 tokens. Each
request decodes 2 tokens. One request runs at a time, and a cache of 30 tokens
holds the longest request. The arrival order sorts the requests by the SHA-256
of their ids, so it is a fixed shuffle.

Any order must compute each edge of the prompt tree once. The edges hold
3 x 16 + 9 x 8 + 18 x 4 = 192 tokens, so the optimal hit rate is 0.619.

| Order | Computed prefill tokens | Hit tokens | Hit rate | Reaches the bound |
|---|---|---|---|---|
| fcfs | 408 | 96 | 0.190 | no |
| lspf | 192 | 312 | 0.619 | yes |

The order `lspf` computes exactly 192 tokens, the bound of the proof in
Appendix A.3. Arrival order computes 408 tokens. Footnote 2 of the paper notes
that, in practice, unknown output lengths can force a recompute. Here the lab
admits a request only when its whole output fits, so no output forces one.
The number 2 comes from the v2 PDF. The HTML page of v2 does not count the
author note, so it gives this note the number 1.

### Starvation

Section 3 of the paper warns that greedy cache-aware scheduling "can lead to
starvation". The paper leaves fair scheduling as future work, in Section 3
and in Section 8. This case makes the risk explicit.

Each hot request has a shared prefix of 64 tokens and 8 tokens of its own. The
cold request has 72 tokens that share nothing. The cache holds 80 tokens,
about one request, and each request decodes 4 tokens. One request runs at a
time. The cold request arrives second, after the first hot request. Each row
has n hot requests.

| Hot requests | Order | Cold wait steps | Longest wait steps | Hit tokens | Computed prefill tokens | Steps |
|---|---|---|---|---|---|---|
| 2 | fcfs | 4 | 8 | 0 | 216 | 12 |
| 2 | lspf | 8 | 8 | 64 | 152 | 12 |
| 4 | fcfs | 4 | 16 | 128 | 232 | 20 |
| 4 | lspf | 16 | 16 | 192 | 168 | 20 |
| 8 | fcfs | 4 | 32 | 384 | 264 | 36 |
| 8 | lspf | 32 | 32 | 448 | 200 | 36 |
| 16 | fcfs | 4 | 64 | 896 | 328 | 68 |
| 16 | lspf | 64 | 64 | 960 | 264 | 68 |

The table shows these results:

- In arrival order, the cold request waits 4 steps for any n. In the
  cache-aware order, it waits 4n steps: 8, 16, 32 and 64. Each later hot
  request hits the shared prefix, so the order serves each of them first.
- The longest wait is 4n steps in both orders. In arrival order, the last hot
  request has it, and that request arrived last. In the cache-aware order, the
  cold request has it, but it arrived second.
- A steady stream of hot requests can hold the cold request back without end.
  This is the starvation that the paper names.
- For each n, the cache-aware order saves 64 hit tokens, one prefill of the
  shared prefix.

## Reading notes: how SGLang differs from vLLM

These notes come from the SGLang paper and from the vLLM design page
"Automatic Prefix Caching", https://docs.vllm.ai/en/latest/design/prefix_caching/.
Day 87 read that page. The Day 87 guide,
`docs/prefix-cache-disaggregation-lab.md`, describes its design. The notes
are not results of a run of SGLang or vLLM. This guide states nothing from
the two talks.

- The unit of reuse. In the paper, each page holds one token, and a hit can
  end at any token. The vLLM page keys only full blocks, so a hit ends at the
  last whole block. The first three cases show this difference.
- The index. The paper keeps the prefixes in a radix tree with runs of tokens
  on its edges. The vLLM page keeps a map from a block key to the blocks that
  hold it. Each key covers the key of its parent block, so the map holds a
  tree of blocks without explicit edges.
- Eviction. The paper evicts the least recently used leaf that no request
  holds, as a whole node. The vLLM page evicts the cached free block at the
  head of an LRU free queue, one block at a time. The case
  `whole-leaf-eviction` shows the difference.
- The time when KV becomes reusable. Algorithm 1 of the paper adds a request
  to the tree when it finishes. The vLLM page keys a block as soon as it is
  full. The case `same-step-sharing` and the rule `prefill` show what that
  changes. This lab did not read the SGLang source, so it does not say which
  rule the SGLang code uses.
- Scheduling. The paper sorts the waiting requests by matched prefix length
  instead of first-come, first-served order. This lab did not read the vLLM
  scheduler, so it does not state the vLLM order.
- Memory. In both designs, cached KV and running requests share one pool. In
  the vLLM page, a cached free block stays in the free queue of the block pool
  until an allocation takes it.
- The baseline. The paper compares SGLang with vLLM v0.2.5. Section 7 states
  that vLLM did not cover "multi-level tree-structured sharing or LRU
  caching". That statement is about the vLLM of the paper. The vLLM page that
  Day 87 read describes an LRU free queue of cached blocks.

## The sealed report and its verifier

The report holds the config, the embedded Day 87 config, the stated rules,
the worked example, the five cases and each grid run. It also holds both
orders with the declared costs, the Theorem 3.1 batch, the starvation case
and a summary. Two builds give the same bytes. The report holds no host name,
clock or time. A SHA-256 over the canonical JSON of all other fields seals the
report. The seal detects drift. It is not a signature.

The field `report_sha256` holds the seal. For the pinned config, the seal is
`479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374`. The seal is
not the SHA-256 of the report file. The guide test builds the report again and
compares the seal.

The verifier in `radix_cache_verify` trusts no number in the report. It
recomputes each section with its own code:

- It makes the Day 87 requests and their cold KV digests with the code of the
  Day 87 verifier.
- It runs the radix cache as a trie with one node for each token. A flag marks
  the last token of each edge, so a split only sets a flag. This model shares
  no code with `radix_cache_tree`.
- It runs the block cache with the list cache of the Day 87 verifier. It
  counts the cached tokens of that cache with its own code.
- It runs its own loop, both orders, the example, the cases, the Theorem 3.1
  batch, the starvation case and every simulated time, in fractions.

The verifier compares JSON types strictly, so an integer never matches a bool
or a float. It names the first field that differs. Last, the report must
equal a fresh build, byte for byte. The tests change one field at a time,
seal the report again and check that the verifier names that field. One test
plants a bug in the eviction order of the lab. Each run still reads cold-run
KV, but the verifier names the first field of the example that differs.

The CI job `radix-cache-contracts` runs the tests of this lab on Linux with
NumPy and without torch. It fails when a test skips. Then the installed
command replays the worked example, builds the report of the pinned config
and requires its seal, and the installed `verify` checks that report.

## The honest boundary

- No SGLang or vLLM server, model, tokenizer, GPU or CUDA ran for this lab.
- The hit rates, saved tokens and peaks come from a CPU simulation with
  synthetic tokens. They show how the cache rules act on these workloads. They
  do not predict the hit rate of a real service.
- The simulated seconds are a model. They are not a measurement. The two costs
  are lab choices with the status `declared`.
- The lab timed nothing. The host lines of `simulate`, `compare` and
  `schedule` give the load averages and `timed=false`.
- Section 6.2 of the paper reports that its cache-aware order reaches 96
  percent of the optimal hit rate on average over its benchmarks. That is a
  result of the paper. This lab did not measure it.

## What Ajay must still do

- Ajay must still watch GPU MODE Lecture 35 "SGLang Performance Optimization".
- Ajay must still watch the Ray Summit talk "The Evolution of Multi-GPU
  Inference in vLLM".
- Ajay must still benchmark vLLM against SGLang on the same model and the
  same hardware, and publish the comparison. This host has no NVIDIA GPU, so
  that run needs other hardware.
- Ajay must still read the scheduler and the radix cache of the SGLang source.
  Ajay must still check which insert rule and which order that code uses.
