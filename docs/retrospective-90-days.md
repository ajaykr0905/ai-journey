# The first 90 days: a ledger from the git history

This guide is the factual part of the Day 90 retrospective of the curriculum.
Tests tie its numbers and its quotes to the sealed ledger and to the files of
the pinned commit. The section "Facts from GitHub, outside the ledger" is the
exception. No test can check its facts again.

The `ledger` command counts the facts from the git objects of one pinned
commit. It also reads its config file, which gives the rules. It reads no other
file of the working tree, no network and no clock.

The pinned commit is `09ad4e7de876e46b344bdaca42de73d5e693c2ef`. It is the
merge of pull request #122 for Day 89. Its author date in +05:30 is
2026-12-06.

The config gives the day rule. Day 1 falls on 2026-09-05, and Day N falls N
minus 1 days after it. Thus Day 0 falls on 2026-09-04 and Day 90 falls on
2026-12-03. The pinned commit falls on the date of Day 93.

This guide holds no personal reflection. It does not state what Ajay watched,
learned or felt.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.retro_cli ledger \
  --config config/day-90-retrospective.json \
  --output /tmp/day-90-retrospective.json
PYTHONPATH=src python -m ai_journey.retro_cli verify \
  --report /tmp/day-90-retrospective.json \
  --config config/day-90-retrospective.json
```

The parser uses the program name `ai-journey-retro`. From a source checkout,
the commands run the module. At the pinned commit, pyproject.toml has no
console script of that name. When pyproject.toml holds that console script, an
install runs the same commands. The Day 90 release adds that console script to
pyproject.toml.

- `ledger` refuses an output that it cannot write before it reads the history.
  It reads the commit that the config pins, in the repository that holds the
  config file. It seals the report and checks it with the independent code of
  `retro_verify`. Then it writes the report in one atomic step. It never writes
  over the config.
- `verify` reads a report and binds it to the config file. Then it computes
  every part again from the same repository with the independent code.

Exit codes:

- 0: success.
- 1: `verify` read a report, and the report failed verification. For example,
  its bytes are not canonical JSON, its seal or its config does not match, or a
  part differs from the repository.
- 2: a usage error, an input that is not valid, a refused output, or a ledger
  that does not pass its own check. A config that pins a tree, a blob or a tag
  is not valid.
- 3: git is missing, the config is outside a git repository, or the clone lacks
  the pinned commit or cuts its history. A partial clone that lacks a tree or a
  blob of the pinned commit also gives exit 3.
- 130: a SIGINT stopped the command.

With exit 1, 2, 3 or 130, `ledger` writes no report.

A clone from `actions/checkout` with its default fetch depth is shallow. On
such a clone, both commands exit 3, and the message names `fetch-depth: 0`.
Thus a CI job for this lab needs the full history. At the pinned commit, CI has
no job for this lab. Until a commit adds the console script, the console script
test of this lab skips.

The CI job `retro-contracts` checks out the full history. It runs the tests of
this lab on Linux with NumPy and without torch, and it fails when a test skips.
Then the installed `ledger` and `verify` must print the seal of the pinned
config. On a clone of depth 1, the installed `ledger` must exit 3 and write no
report.

## How to read the ledger

- A commit date is the author time of the commit in +05:30. It tells when the
  author made the commit. It does not tell when the work of a day happened.
- A row is a line of the PROGRESS table or of the README Daily map table. A
  row states what the repository says about a day. It does not prove the work.
- The main history is the first-parent chain of the pinned commit.
- A pull request names a day when the branch in its merge subject has `day-N`
  or `days-N-M`. A day reached main on the date of the first commit of the
  main history that brings such a pull request.
- The report also lists the pull requests whose commit subjects alone name a
  day. That list is inference, and this guide does not use it.

## The ledger output

`ledger` printed these lines for the pinned config. The lines do not depend on
the date of the run.

```text
retro commit sha=09ad4e7de876 tree=e86f81160c7e date=2026-12-06 day=93
retro history commits=2388 non_merge_commits=2214 merge_commits=174
retro history pull_request_merges=87 first_commit_date=2026-09-15
retro history first_commit_day=11 dates_with_commits=74
retro plan day_0=2026-09-04 day_90=2026-12-03 days_without_commits=19
retro plan commits_in_plan=2289 commits_after_plan=99
retro rows both=41 progress_only=21 daily_map_only=10 neither=19
retro rows progress_last_day=89 daily_map_last_day=70
retro phase foundations days=0-14 commits=7 both=15 neither=0
retro phase language-models days=15-38 commits=432 both=21 neither=2
retro phase adaptation-and-evaluation days=39-50 commits=288 both=3 neither=3
retro phase scale-data-and-project-1 days=51-70 commits=851 both=2 neither=8
retro phase gpu-and-serving days=71-90 commits=711 both=0 neither=6
retro pulls days=71-89 with_branch_pr=17 reached_main_late=13 most_days_behind=8
retro pull day=71 date=2026-11-14 prs=85 reached_main=2026-11-14 behind=0
retro pull day=72 date=2026-11-15 prs=- reached_main=- behind=-
retro pull day=73 date=2026-11-16 prs=101,102,105 reached_main=2026-11-18 behind=2
retro pull day=74 date=2026-11-17 prs=104 reached_main=2026-11-18 behind=1
retro pull day=75 date=2026-11-18 prs=106,107 reached_main=2026-11-18 behind=0
retro pull day=76 date=2026-11-19 prs=110 reached_main=2026-11-20 behind=1
retro pull day=77 date=2026-11-20 prs=111 reached_main=2026-11-21 behind=1
retro pull day=78 date=2026-11-21 prs=112 reached_main=2026-11-23 behind=2
retro pull day=79 date=2026-11-22 prs=113 reached_main=2026-11-23 behind=1
retro pull day=80 date=2026-11-23 prs=114 reached_main=2026-11-23 behind=0
retro pull day=81 date=2026-11-24 prs=115 reached_main=2026-11-24 behind=0
retro pull day=82 date=2026-11-25 prs=117 reached_main=2026-11-28 behind=3
retro pull day=83 date=2026-11-26 prs=118 reached_main=2026-12-01 behind=5
retro pull day=84 date=2026-11-27 prs=119 reached_main=2026-12-05 behind=8
retro pull day=85 date=2026-11-28 prs=- reached_main=- behind=-
retro pull day=86 date=2026-11-29 prs=120 reached_main=2026-12-05 behind=6
retro pull day=87 date=2026-11-30 prs=120 reached_main=2026-12-05 behind=5
retro pull day=88 date=2026-12-01 prs=121 reached_main=2026-12-06 behind=5
retro pull day=89 date=2026-12-02 prs=122 reached_main=2026-12-06 behind=4
retro head files=2485 configs=73 guides=84 source_modules=956 test_files=1290
retro head ci_jobs=46 console_scripts=96
retro readiness optional_env=0 required_commands=1 required_directories=3
retro readiness required_env=0 required_files=2170
retro gaps sentences=18 sections=8
retro boundary author_names_recorded=false ci_results_used=false
retro boundary email_addresses_recorded=false facts_from_git_objects_only=true
retro boundary github_merge_times_used=false network_used=false
retro boundary personal_reflection=false working_tree_read_besides_config=false
retro_ledger=351f9c988b236763a32c77e38997f1355cd74234c927c3a0ed8f7bf850f7bf82
```

`verify` printed the same lines, and its last line names the same seal:

```text
retro_verified=351f9c988b236763a32c77e38997f1355cd74234c927c3a0ed8f7bf850f7bf82
```

The seal is the SHA-256 of the canonical JSON of the report without its seal
field.

## The history

The pinned history holds 2388 commits. 2214 commits are not merges, and 174
commits are merges. 87 merges have the subject of a GitHub pull request merge.
The history has 1 root commit, and the first commit falls on 2026-09-15, Day
11.

Commits fall on 74 dates. 2289 commits fall on the dates of Days 1 to 90. 99
commits fall after the date of Day 90, and no commit falls before Day 1.

19 of Days 1 to 90 have no commit on their date. They are Days 1 to 10, 18, 29,
36, 39, 46, 82, 87, 89 and 90.

At the pinned commit, the tree holds 2485 files. src/ai_journey holds 956
Python modules, and tests holds 1290 test files. docs holds 84 guides, and
config holds 73 JSON configs. The CI workflow has 46 jobs, and pyproject.toml
has 96 console scripts. The readiness config lists 2170 required files.

## What each phase built

The config splits Days 0 to 90 into five phases. The table counts the days of
each row kind and the commits on the dates of each phase.

| Phase | Days | Both rows | PROGRESS only | Daily map only | Neither | Commits |
|---|---|---:|---:|---:|---:|---:|
| foundations | 0-14 | 15 | 0 | 0 | 0 | 7 |
| language-models | 15-38 | 21 | 1 | 0 | 2 | 432 |
| adaptation-and-evaluation | 39-50 | 3 | 3 | 3 | 3 | 288 |
| scale-data-and-project-1 | 51-70 | 2 | 3 | 7 | 8 | 851 |
| gpu-and-serving | 71-90 | 0 | 14 | 0 | 6 | 711 |

The lists below quote 27 of the 72 rows word for word. They are a selection,
and the table above counts every row. For Days 0 to 70, they quote the Focus
cell of the Daily map. The Daily map has no row after Day 70. Thus for Days 71
to 90, they quote the first sentence of the PROGRESS code status. A row states
what the repository says. It does not prove the work.

### foundations, Days 0 to 14

The config title is "Setup, gradients by hand and transformer parts in NumPy".

- Day 0: Added repository setup and configuration safety day
- Day 5: Two-layer backward-pass derivation
- Day 10: Deterministic XOR training
- Day 13: Single-head scaled dot-product attention in NumPy
- Day 14: Transformer MLPs as key/value memories and superposition

### language-models, Days 15 to 38

The config title is "Autodiff, character models and a small transformer".

- Day 15: Scalar values, computation graphs, and reverse-mode autodiff
- Day 19: Character bigram counts, broadcasting, and deterministic sampling
- Day 24: Deterministic transformer training, exact restart, and overfit
  capacity gate
- Day 33: Primitive WaveNet rebuild, equivalence audits, and exact resume
- Day 37: Full residual blocks, multi-head audits, controlled configurations,
  and inference restart

Days 29 and 30 have no row.

### adaptation-and-evaluation, Days 39 to 50

The config title is "Tokenizers, adapters, fine-tuning, GPT-2, DDP and
evaluation".

- Day 42: Low-rank adapter primitives, frozen-base audits, dense merge
  equivalence, paired comparison, and exact replay
- Day 45: Exact GPT-2 architecture, public checkpoint import, full-logit
  parity, and tamper-evident evidence
- Day 48: Real DDP processes, global-batch equivalence, exact recovery,
  document-held-out evaluation, and bounded serving
- Day 49: Pinned HellaSwag ingestion, completion-only scoring, calibration,
  uncertainty, sharding, and evidence replay
- Day 50: Source-backed BPE merge replay, bounded audits, Unicode controls,
  and document-safe streaming

Days 39, 46 and 47 have no row.

### scale-data-and-project-1, Days 51 to 70

The config title is "Capacity plans, data pipelines and the Project 1 release".

- Day 51: Exact transformer parameter, FLOP, memory, sharding, runtime, and
  cost planning
- Day 57: Exact ZeRO stage planning and executed CPU/Gloo collective
  conformance
- Day 60: Analytical Chinchilla target, IsoFLOP allocation, corpus
  sufficiency, and sealed replay
- Day 63: Held-out likelihood, HellaSwag, and contamination-audited LAMBADA
  evaluation suite
- Day 70: Real local worker kill, measured detection and recovery, exact loss
  accounting, and Project 1 release boundaries

Days 52, 53, 54, 56, 58, 61, 64 and 67 have no row.

### gpu-and-serving, Days 71 to 90

The config title is "GPU kernels, collectives and KV cache serving labs".

- Day 76: Tiled Metal matmul kernels with threadgroup memory at tiles 8, 16
  and 32 present
- Day 78: Six float32 Metal sum reductions, R0 to R5, and three float32 Metal
  inclusive scans present, each with one hypothesis committed before timing
- Day 81: One pinned Triton flash attention forward text with four declared
  configs and a NumPy blockwise copy present
- Day 83: Exact NumPy step simulators of the ring, binary tree and double
  binary tree all-reduce for 2 to 16 ranks present
- Day 86: An exact paged KV block manager that replays figures 6 to 9 of the
  PagedAttention paper present
- Day 88: Greedy speculative decoding on the KV-cache decode loop of this
  repository, with a seeded draft model and n-gram prompt lookup, present
- Day 89: An exact radix tree prefix cache simulator beside the Day 87 block
  cache on the Day 87 workloads present

Days 71, 72, 73, 74, 85 and 90 have no row.

## What went wrong

Each item below comes from the sealed report or from a file of the pinned
commit.

- 19 days have no PROGRESS row and no Daily map row. They are Days 29, 30, 39,
  46, 47, 52, 53, 54, 56, 58, 61, 64, 67, 71, 72, 73, 74, 85 and 90.
- 29 days have no PROGRESS row, and 40 days have no Daily map row. The last
  PROGRESS row is Day 89, and the last Daily map row is Day 70.
- The README intro says "selected verified code through Day 67". The PROGRESS
  table has rows to Day 89.
- 13 of Days 71 to 89 reached main after their date. Day 84 has the longest
  delay: its date is 2026-11-27, and #119 reached main on 2026-12-05.
- Days 84, 86 and 87 reached main on 2026-12-05, through #119 and #120. Days 88
  and 89 reached main on 2026-12-06, through #121 and #122.
- Days 72 and 85 have no pull request whose branch names them.
- 99 commits fall after the date of Day 90.
- #102 and #104 merged into the branches of other pull requests. They reached
  main through #105 on 2026-11-18.
- The README section "Project 1 release status" states what went wrong. It
  says that "this environment still lacks" four parts:
  - "the required real NVIDIA multi-GPU run"
  - "GPU utilization and memory measurements"
  - "verified vLLM or SGLang deployment"
  - "a distributed or GPU serving failure trace"
- The README section "Export recovery telemetry as metrics, traces and a
  dashboard" gives the evidence boundary of the telemetry files. It says "No
  Prometheus server scraped the metrics, no OpenTelemetry collector received
  the traces and no Grafana imported the dashboard."

The table gives the pull requests of Days 71 to 89.

| Day | Date | Pull requests | Reached main | Days behind |
|---:|---|---|---|---:|
| 71 | 2026-11-14 | #85 | 2026-11-14 | 0 |
| 72 | 2026-11-15 | none | none | none |
| 73 | 2026-11-16 | #101, #102, #105 | 2026-11-18 | 2 |
| 74 | 2026-11-17 | #104 | 2026-11-18 | 1 |
| 75 | 2026-11-18 | #106, #107 | 2026-11-18 | 0 |
| 76 | 2026-11-19 | #110 | 2026-11-20 | 1 |
| 77 | 2026-11-20 | #111 | 2026-11-21 | 1 |
| 78 | 2026-11-21 | #112 | 2026-11-23 | 2 |
| 79 | 2026-11-22 | #113 | 2026-11-23 | 1 |
| 80 | 2026-11-23 | #114 | 2026-11-23 | 0 |
| 81 | 2026-11-24 | #115 | 2026-11-24 | 0 |
| 82 | 2026-11-25 | #117 | 2026-11-28 | 3 |
| 83 | 2026-11-26 | #118 | 2026-12-01 | 5 |
| 84 | 2026-11-27 | #119 | 2026-12-05 | 8 |
| 85 | 2026-11-28 | none | none | none |
| 86 | 2026-11-29 | #120 | 2026-12-05 | 6 |
| 87 | 2026-11-30 | #120 | 2026-12-05 | 5 |
| 88 | 2026-12-01 | #121 | 2026-12-06 | 5 |
| 89 | 2026-12-02 | #122 | 2026-12-06 | 4 |

## The work that the README names as open

The README of the pinned commit holds 18 sentences that start with "Ajay must
still". They fall in 8 sections. The list quotes each sentence word for word
under the title of its section.

1. Speed up a sum reduction step by step and compare three scans

   - Ajay must still watch both lectures and check the labs against them.

2. Compile for Tensor Cores in CI and time the Apple GPU matrix path

   - Ajay must still watch Lectures 23 and 15, read the first CI dump and
     measure an fp32 and bf16 ratio on an NVIDIA GPU.

3. Simulate ring and tree all-reduce and time gloo on one CPU

   - Ajay must still watch GPU MODE Lecture 17 and the NCCL talk.
   - Ajay must still run nccl-tests on a rented multi-GPU host and compare its
     busbw with this model.

4. Check DDP gradient buckets and model ZeRO memory on one CPU

   - Ajay must still watch the talk "PyTorch Distributed: Towards Large Scale
     Training".
   - Ajay must still watch the Sharcnet talk "Too Big to Train: Large model
     training in PyTorch with Fully Sharded Data Parallel".
   - Ajay must still train a model with DDP on 2 GPUs with NCCL, measure the
     scaling efficiency and explain why it is not 2x.

5. Page the KV cache and time paged attention on the Apple GPU

   - Ajay must still read the PagedAttention paper alongside the talk.
   - Ajay must still watch the SOSP 2023 talk and the PyTorch talk by Woosuk
     Kwon.
   - Ajay must still install vLLM and serve a 1B model locally.

6. Simulate prefix caching and load-test the local decode loop

   - Ajay must still watch "Disaggregated Prefill and KV Cache Storage in vLLM"
     and "Advanced Techniques for Maximizing vLLM Performance".
   - Ajay must still start a real vLLM server on a GPU instance.
   - Ajay must still load-test it at 3 batch sizes for TTFT, tokens/sec and cost
     per million tokens.
   - Ajay must still compare a real prefix cache hit rate with this simulator.

7. Measure speculative decoding on the local decode loop and model its gain

   - Ajay must still watch GPU MODE Lecture 22, "Hacker's Guide to Speculative
     Decoding in vLLM", and the vLLM Office Hours session "Speculative Decoding
     in vLLM".
   - Ajay must still enable speculative decoding in a real vLLM server and
     measure the latency on his own workload.

8. Model a radix prefix cache and measure prefix KV reuse on the local
   serving path

   - Ajay must still watch GPU MODE Lecture 35, "SGLang Performance
     Optimization", and the Ray Summit talk "The Evolution of Multi-GPU
     Inference in vLLM".
   - Ajay must still benchmark vLLM against SGLang on the same model and the
     same hardware, and publish the comparison.

## The next 90 days: open gaps only

This list holds only gaps that the sealed report or the pinned commit states.
It is not a plan, and it does not rank the gaps. Each quote comes from a file
of the pinned commit.

- The four parts that the README section "Project 1 release status" names as
  missing:
  - "the required real NVIDIA multi-GPU run"
  - "GPU utilization and memory measurements"
  - "verified vLLM or SGLang deployment"
  - "a distributed or GPU serving failure trace"
- Live telemetry. The README says "No Prometheus server scraped the metrics, no
  OpenTelemetry collector received the traces and no Grafana imported the
  dashboard."
- A LoRA comparison on public data. The LoRA comparison guide,
  docs/lora-experiment.md, says "There are no downloads, credentials, personal
  data, or external corpora."
- The 18 open README items above, in 8 sections.
- No row for 19 days. They are Days 29, 30, 39, 46, 47, 52, 53, 54, 56, 58,
  61, 64, 67, 71, 72, 73, 74, 85 and 90.
- No Daily map row for Days 71 to 90.
- No PROGRESS row for Day 90.
- The README intro says "selected verified code through Day 67".

## Facts from GitHub, outside the ledger

These facts need the network, so the sealed report does not hold them.
Read-only `gh` commands gave them on 2026-12-07. They can change after that
date. gh gives each time in UTC.

```bash
gh run view 47670874153 --repo ajaykr0905/ai-journey \
  --json conclusion,headSha,jobs --jq '
  "\(.conclusion) \(.headSha[0:12]) jobs=\(.jobs | length)",
  "successful_jobs=\([.jobs[] | select(.conclusion == "success")] | length)"'
```

```text
success 09ad4e7de876 jobs=46
successful_jobs=46
```

Run 47670874153 is the CI run of the pinned commit. All 46 of its jobs passed.

```bash
gh run list --repo ajaykr0905/ai-journey --workflow ci.yml --branch main \
  --event push --limit 1000 --json conclusion,createdAt --jq '
  "runs=\(length)",
  (group_by(.conclusion) | map("\(.[0].conclusion)=\(length)") | join(" ")),
  "first=\(map(.createdAt) | min) last=\(map(.createdAt) | max)"'
```

```text
runs=103
failure=3 success=100
first=2026-09-18T13:59:04Z last=2026-12-06T16:05:22Z
```

From 2026-09-18 to 2026-12-06, CI ran 103 times for pushes to main. 100 runs
passed, and 3 runs failed.

```bash
gh run list --repo ajaykr0905/ai-journey --workflow ci.yml --branch main \
  --event push --limit 1000 --json conclusion,createdAt,headSha --jq '
  sort_by(.createdAt) | . as $runs | to_entries[]
  | select(.value.conclusion == "failure") | $runs[.key + 1] as $next
  | "\(.value.createdAt) \(.value.headSha[0:8]) failure"
  + " next=\($next.createdAt) \($next.headSha[0:8]) \($next.conclusion)"'
```

```text
2026-11-08T18:25:15Z f545d3ac failure next=2026-11-08T18:26:17Z d65f48f2 success
2026-11-18T07:20:11Z 9fa25a7c failure next=2026-11-18T07:31:35Z 23ff0601 success
2026-11-24T08:41:34Z 567f54bc failure next=2026-11-27T18:59:41Z 078b1b27 success
```

The next push run after each failure passed. After the failure on 2026-11-24,
the next push run came on 2026-11-27 in UTC. In +05:30, that time falls on
2026-11-28. The run is for `078b1b27`, the merge of #117, and #117 reached main
on 2026-11-28.

```bash
gh api repos/ajaykr0905/ai-journey/commits/main --jq .sha
```

```text
09ad4e7de876e46b344bdaca42de73d5e693c2ef
```

On 2026-12-07, the head of main was the pinned commit.

The pinned README says "No run of either job" in 8 paragraphs. Each of these
paragraphs names jobs of the pinned workflow. Run 47670874153 ran all 46 jobs
of that workflow on the pinned commit. Thus on 2026-12-07, these 8 statements
are out of date.

## Boundary

- The ledger reads its config file and the git objects of the pinned commit.
  Every fact comes from those git objects. It records no author name and no
  e-mail address.
- The ledger does not measure a model, a GPU or a server. Its rows and quotes
  state what the repository says.
- The seal does not cover the GitHub facts. They come from the network on
  2026-12-07.
- The personal retrospective, the CV and LinkedIn update and the job
  applications are for Ajay. This guide does not hold them.
