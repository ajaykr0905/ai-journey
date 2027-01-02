# AI Journey: Reproducible Transformer Training and Serving Lab

This repository is a public-safe, executable record of an added setup day plus the
selected verified code through Day 90 of a 90-day AI engineering learning plan. It combines
short study notes with small, deterministic Python exercises that can be reviewed
and rerun.

The schedule is adapted from the user-provided **AI Engineer 90-Day Tracker**
workbook. Workbook entries are planning inputs, not proof that lectures or manual
work were completed. See [`PROGRESS.md`](PROGRESS.md) for the evidence status.

**Learning goal:** build and explain reliable AI systems from first principles,
then grow these exercises into production-quality training and inference projects.
**Target role:** AI infrastructure / ML systems engineer. **Start date:**
2026-09-05.

## What is included

- A reproducible 500-example SFT dataset builder with an immutable public source,
  explicit CC BY-SA attribution, category-balanced selection, assistant-only ChatML
  spans, leakage-free partitions, sealed artifacts, exact source replay, and an
  installed CI gate in the [SFT dataset guide](docs/sft-dataset-construction.md)
- A replayable Project 1 MinHash/LSH deduplicator with stable word shingles,
  seeded signatures, exact Jaccard acceptance, transitive clusters, deterministic
  representatives, removal metrics, sealed artifacts, source-byte replay, and an
  installed CI gate in the [MinHash deduplication guide](docs/minhash-deduplication.md)
- A bounded 100-page HTML-to-text path with public URL validation, explicit
  charset evidence, boilerplate suppression, per-page quality outcomes, atomic
  publication, and independent verification in the
  [HTML extraction guide](docs/html-extraction.md)
- A bounded scaling experiment protocol with immutable run identities, complete
  replicate grids, held-out-model evaluation, honest extrapolation gates,
  tamper-evident reports, and an explicitly non-measured reference fixture in the
  [Day 62 scaling experiment guide](docs/scaling-experiment-protocol.md)
- A content-private serving experiment protocol with immutable workload contracts,
  deterministic traces, exact request and recovery metrics, regression gates, and
  tamper-evident reports in the
  [serving reliability guide](docs/serving-reliability.md)
- A preregistered 100M-parameter scaling plan with exact token and 6ND compute
  targets, optimizer-step alignment, corpus-reuse warnings, IsoFLOP allocation,
  sealed replay, installed CI verification, and explicit non-execution boundaries
  in the [scaling-law planning guide](docs/scaling-law-planning.md)
- An exact 7B/32k/batch-16 KV-cache and inference-capacity plan, including GQA,
  paged allocation, prefill/decode work, continuous batching, speculative
  decoding, and sealed verification, documented in the
  [inference capacity guide](docs/inference-capacity-planning.md)
- A checksum-pinned public-data build with deterministic cleaning, explainable
  quality rejection, deduplication, leakage-safe splits, balanced shards,
  train-only BPE compression evidence, atomic publication, independent replay,
  and installed CI acceptance in the
  [Day 59 data pipeline guide](docs/day-59-data-pipeline.md)
- Explicit LoRA adapters, gradient audits, dense inference export, and bounded
  JSON checkpoints in the [adapter operating guide](docs/lora-adapters.md)
- Deterministic GPT-2-style gradient accumulation, AdamW grouping, warmup and
  cosine scheduling, clipping, rollback, exact checkpoint resume, and fresh-run
  evidence replay in the [training controls guide](docs/gpt2-training-controls.md)
- Real CPU/Gloo process training, exact checkpoint recovery, controlled global-batch
  comparisons, held-out evaluation, cached inference, and loopback serving in the
  [distributed lab runbook](docs/distributed-cpu-lab.md)
- Exact ZeRO 0–3 state ownership, stage-specific collective schedules, sealed
  analytical comparisons, and executed CPU/Gloo collective equivalence in the
  [ZeRO stage runbook](docs/zero-stage-comparison.md)
- Checksum-pinned HellaSwag ingestion, completion-only likelihood scoring,
  calibration, uncertainty, exact sharding, and sealed paired comparisons in the
  [bounded evaluation runbook](docs/hellaswag-evaluation.md)
- A checksum-pinned LAMBADA last-word evaluator with contamination checks,
  content-private score records, deterministic uncertainty, paired comparisons,
  and a model-identity-gated three-axis suite in the
  [evaluation harness guide](docs/evaluation-harness.md)
- Grouped preference cross-validation with response-only DPO-style scoring,
  matched full/LoRA arms, negative findings, and exact replay in the
  [preference optimization guide](docs/preference-optimization.md)
- Day-by-day notes in [`days/`](days/)
- Reusable Python 3.11 code in [`src/ai_journey/`](src/ai_journey/)
- One command to run Days 0–11 in [`scripts/run_days_00_11.py`](scripts/run_days_00_11.py)
- A validated GPT tensor-shape diagram generator in
  [`scripts/run_day_12.py`](scripts/run_day_12.py)
- A deterministic NumPy attention experiment in
  [`scripts/run_day_13.py`](scripts/run_day_13.py)
- A deterministic MLP memory and superposition experiment in
  [`scripts/run_day_14.py`](scripts/run_day_14.py)
- A scalar reverse-mode autodiff engine and independent gradient check in
  [`scripts/run_day_15.py`](scripts/run_day_15.py)
- An edge-by-edge manual backprop trace with three-way gradient verification in
  [`scripts/run_day_16.py`](scripts/run_day_16.py)
- A deterministic scalar MLP trainer with parameter gradient probes in
  [`scripts/run_day_17.py`](scripts/run_day_17.py)
- A deterministic character bigram count model, corpus manifest, and model smoke
  test in [`scripts/run_day_19.py`](scripts/run_day_19.py)
- A deterministic neural bigram model with exact smoothed-count equivalence,
  negative log-likelihood, and gradient checks in
  [`scripts/run_day_20.py`](scripts/run_day_20.py)
- A CI-ready corpus drift gate with explicit divergence and perplexity limits in
  [`scripts/check_corpus_shift.py`](scripts/check_corpus_shift.py)
- A boundary-safe context-window dataset and deterministic embedding MLP in
  [`src/ai_journey/context_mlp.py`](src/ai_journey/context_mlp.py)
- Leakage-safe train/development/test model selection, learning-rate sweeps, and
  overfitting diagnostics in
  [`src/ai_journey/model_selection.py`](src/ai_journey/model_selection.py)
- A deterministic PyTorch decoder-only transformer, exact restart checkpoints,
  held-out evaluation, and an exact-size overfit capacity gate in
  [`src/ai_journey/transformer_lab.py`](src/ai_journey/transformer_lab.py)
- Controlled transformer initialization comparisons with activation and gradient
  histograms, distribution-health checks, and update-to-parameter ratios in
  [`src/ai_journey/activation_experiment.py`](src/ai_journey/activation_experiment.py)
- A controlled fixed-normal versus fan-in Kaiming experiment with initialization
  audits, matched loss curves, held-out evaluation, and evidence gates in
  [`src/ai_journey/initialization_comparison.py`](src/ai_journey/initialization_comparison.py)
- A scratch BatchNorm implementation with persistent running statistics,
  checkpoint-safe transformer integration, and a controlled train/eval mode-trap
  experiment in [`src/ai_journey/batch_normalization.py`](src/ai_journey/batch_normalization.py)
- A stable manual categorical loss, finite-difference and PyTorch gradient checks,
  and a parameter-wide transformer audit in
  [`scripts/run_day_28.py`](scripts/run_day_28.py)
- A strict one-variable ablation protocol with paired deterministic trials,
  negative-result-preserving interpretation, and self-verifying evidence in
  [`scripts/run_ablation.py`](scripts/run_ablation.py)
- A hierarchical character model built from registered PyTorch module containers,
  with runtime shape traces, exact restart checkpoints, seeded sampling, and
  self-verifying evidence in [`scripts/run_day_32.py`](scripts/run_day_32.py)
- An independent rebuild of the hierarchical character model from raw parameters
  and tensor operations, with reference equivalence, numerical gradient audits,
  exact restart, and a bounded capacity gate in
  [`scripts/run_day_33.py`](scripts/run_day_33.py)
- A bounded reliability certification for the rebuild covering parameter,
  activation, gradient, update, reproducibility, sampling, footprint, and
  tamper-evident report contracts in
  [`scripts/certify_day_33.py`](scripts/certify_day_33.py)
- A checksum-pinned Tiny Shakespeare character bigram baseline with exhaustive
  held-out evaluation, exact restart, deterministic sampling, and tamper-evident
  evidence in [`scripts/run_day_34.py`](scripts/run_day_34.py)
- Four equivalent causal-prefix averaging methods with gradient, no-future-leak,
  padding, streaming, restart, and tamper-evident evidence in
  [`scripts/run_day_35.py`](scripts/run_day_35.py)
- A checksum-pinned, scale-limited Tiny Shakespeare transformer run with bounded
  token partitions, exact restart checkpoints, deterministic sampling, runtime
  provenance, and tamper-evident evidence in
  [`src/ai_journey/day38_training.py`](src/ai_journey/day38_training.py)
- Unit tests in [`tests/`](tests/)
- A lossless multilingual BPE tokenizer, verified public-data training pipeline,
  durable restart, strict UTF-8 cached serving and parity-gated benchmarks;
  reproduce them using [`docs/bpe-training-serving.md`](docs/bpe-training-serving.md)
- A matched-seed 18-decoder vocabulary experiment with document-isolated
  bits-per-byte scoring, analytical no-learning baselines, paired uncertainty,
  and exact source-backed replay in [`docs/bpe-model-comparison.md`](docs/bpe-model-comparison.md)
- A deployment-readiness checker in
  [`tools/deployment_readiness_check.py`](tools/deployment_readiness_check.py)
- GitHub Actions CI in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

## Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install pytest==9.0.2
python scripts/run_days_00_11.py
python scripts/run_day_12.py --output artifacts/day-12-gpt-shapes.md
python scripts/run_day_13.py --output artifacts/day-13-attention.md
python scripts/run_day_14.py --output artifacts/day-14-mlp-memory.md
python scripts/run_day_15.py --output artifacts/day-15-scalar-autodiff.md
python scripts/run_day_16.py --output artifacts/day-16-manual-backprop.md
python scripts/run_day_17.py --output artifacts/day-17-scalar-mlp.md
python scripts/run_day_19.py \
  --output artifacts/day-19-bigram.md \
  --json-output artifacts/day-19-bigram.json \
  --manifest-output artifacts/day-19-corpus-manifest.json
python scripts/run_day_20.py \
  --output artifacts/day-20-neural-bigram.md \
  --json-output artifacts/day-20-neural-bigram.json
python scripts/check_corpus_shift.py \
  --baseline data/day-19-demo-names.txt \
  --candidate data/day-21-indian-cities.txt \
  --max-js-divergence 0.05 \
  --max-perplexity-ratio 2.5 \
  --output artifacts/corpus-shift.json
python scripts/train_context_mlp.py \
  --corpus data/day-19-demo-names.txt \
  --steps 100 \
  --seed 22 \
  --output artifacts/context-mlp.json \
  --checkpoint artifacts/context-mlp-checkpoint.json
python scripts/run_day_23.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-23-model-selection.json \
  --checkpoint artifacts/day-23-context-mlp.json \
  --plot artifacts/day-23-learning-rate-sweep.svg
python scripts/run_day_24.py \
  --corpus data/day-19-demo-names.txt \
  --steps 100 \
  --output artifacts/day-24-transformer.json \
  --checkpoint artifacts/day-24-transformer.pt
python scripts/check_day_24_overfit.py \
  --corpus data/day-19-demo-names.txt \
  --examples 100 \
  --output artifacts/day-24-overfit.json
python scripts/run_day_25.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-25-diagnostics.json \
  --plot artifacts/day-25-activations.svg \
  --gradient-plot artifacts/day-25-gradients.svg
python scripts/run_day_26.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-26-kaiming.json \
  --loss-plot artifacts/day-26-loss-curves.svg \
  --audit-plot artifacts/day-26-initialization.svg
python scripts/run_day_27.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-27-batchnorm.json \
  --plot artifacts/day-27-batchnorm.svg
python scripts/run_ablation.py \
  --protocol config/day-31-learning-rate-ablation.json \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-31-ablation.json
python scripts/run_day_32.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-32-wavenet.json
python scripts/run_day_33.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-33-wavenet-rebuild.json
python scripts/certify_day_33.py \
  --corpus data/day-19-demo-names.txt \
  --output artifacts/day-33-certification.json
ai-journey-day-34 \
  --corpus artifacts/tinyshakespeare.txt \
  --download \
  --output artifacts/day-34-bigram.json \
  --checkpoint artifacts/day-34-bigram.pt
ai-journey-day-35 \
  --output artifacts/day-35-causal-average.json
ai-journey-day-38 \
  --corpus artifacts/tinyshakespeare.txt \
  --download \
  --output artifacts/day-38-transformer.json \
  --checkpoint artifacts/day-38-transformer.pt
ai-journey-gpt2-train verify \
  --report artifacts/gpt2-training-2026-10-21/training-evidence.json
ai-journey-gpt2-train replay \
  --source data/day-19-demo-names.txt \
  --report artifacts/gpt2-training-2026-10-21/training-evidence.json
python -m unittest discover -s tests -v
```

The GPT-2 training report records the exact Python, PyTorch build, operating
system, machine architecture, CPU capability, and thread count. Replay requires
that environment because floating-point kernels can differ across platforms;
`verify` remains portable and checks the published report without re-execution.

Day 64 wraps this exact training path in a hash-chained lifecycle journal and a
content-addressed final bundle. The [Project 1 run operator](docs/project1-run-operator.md)
documents the checked-in CPU fixture, installed commands, artifact layout, and
the strict boundary between automated run evidence and learner or GPU evidence.

## Compare opt-in decoder architectures on CPU

The GPT-2 weight-interoperable model remains unchanged. A separate decoder can
select RMSNorm, SwiGLU, and RoPE independently or together, then compare all
five named arms on identical byte windows and a separate held-out file:

```bash
mkdir -p artifacts
ai-journey-decoder-compare \
  --train data/day-19-demo-names.txt \
  --heldout data/day-21-indian-cities.txt \
  --output artifacts/decoder-comparison.json
ai-journey-decoder-verify \
  --report artifacts/decoder-comparison.json \
  --train data/day-19-demo-names.txt \
  --heldout data/day-21-indian-cities.txt
```

Supply only independently cleared public data. The example is a bounded
pipeline smoke test: its tiny, different-domain inputs and one-step default
cannot support model-quality or generalization claims. The JSON records input
hashes, matched-window digest, architecture fingerprints, parameter counts,
and training/held-out loss; verification reruns the CPU experiment with the same
PyTorch version and compares every recorded value. Neither command runs on a
GPU or demonstrates distributed or production-scale behavior. Increase steps
only within the CLI's explicit resource limits, and keep the training and
held-out byte files disjoint.

## Train the Day 38 full transformer

The installed Day 38 command verifies the pinned Tiny Shakespeare bytes, keeps
the ordered train and validation partitions disjoint, and trains the complete
decoder stack with attention, feed-forward layers, residual paths, LayerNorm,
and dropout. Default work is explicitly bounded to 65,536 training tokens,
8,192 held-out tokens, 80 updates, and a 30,656-parameter CPU model. The final
sample is replayed from the published restart checkpoint, while the report
records exact configs, losses, token counts, runtime, model/source fingerprints,
and scope limitations.

Two independent local runs on 2026-10-12 produced the same model fingerprint,
losses, update trace, and 201-token sample. The measured run reduced training
NLL from 4.184218 to 2.575125 and held-out NLL from 4.181267 to 2.710894 in
about 10 seconds per run on an Apple-silicon CPU with five PyTorch intra-op
threads. These are bounded diagnostic measurements, not a claim of language
quality, GPU performance, distributed scale, production readiness, lecture
completion, or Ajay's personal exercise completion. See
[`days/day-38.md`](days/day-38.md) for the operating contract and remaining
learner evidence.

## Verify causal prefix averaging

The Day 35 command compares the explicit prefix loop, normalized
lower-triangular matrix multiplication, masked softmax over zero logits, and a
linear-memory cumulative implementation. It also checks input-gradient parity,
weight invariants, future-token isolation, variable-length padding, chunked
streaming, exact stream restart, and the self-verifying report contract.

The experiment is a deterministic CPU float64 numerical audit. It demonstrates
the masking mechanism that precedes learned attention, not learned query-key
scores, language-model quality, GPU performance, or distributed execution. See
[`days/day-35.md`](days/day-35.md) for the operating limits and learner evidence
that still requires Ajay's own confirmation.

## Certify transformer attention and inference restart

```bash
ai-journey-day-37 --output artifacts/day-37-certification.json \
  --protocol config/day-37-head-count-ablation.json \
  --corpus data/day-19-demo-names.txt \
  --ablation-output artifacts/day-37-head-count.json
```

Independent per-head forward/backward checks cover all attention projection
parameters. The command also verifies padding isolation and exact cached decode
through learned-position rollover. Three predeclared head counts use matched
seeds and batches; four updates per trial provide a reproducibility check with
supporting, contradicting or inconclusive findings, not a model-quality claim.
See [the operating guide](docs/transformer-attention-serving.md) for pre/post-norm,
SDPA, activation checkpointing, cache restart, and the CPU-only scope.

## Measure cached generation on a bounded CPU control

```bash
mkdir -p artifacts
ai-journey-serving-benchmark --output artifacts/serving-benchmark.json
```

The installed command compares full-context and cached greedy generation using
a seeded, untrained float32 CPU model and synthetic token IDs. Every warmup and
measured output must match exactly. The report records per-call samples, median,
nearest-rank p95, generated-token throughput, controls and model/prompt/output
hashes. Warmups are excluded; complete-call timings include validation, cache
hashing and context rollover. Calls always run full then cached, and a three-run
p95 is just the largest sample, not a stable tail-latency estimate.

The output directory must exist. CLI limits are 1–32 new tokens, 1–20 repeats,
0–5 warmups, batch size 1–4 and 1–128 prompt tokens. Timing varies by machine and
load; cached generation may be slower. This is not trained-model quality,
production throughput, GPU or distributed evidence. Existing output is replaced
only after the complete JSON report is flushed successfully.

## Train the Tiny Shakespeare baseline

The Day 34 command fetches the exact checksum-pinned public corpus, trains a
seeded character bigram model, evaluates every consecutive pair in the ordered
held-out suffix, writes a complete restart checkpoint, and publishes a
self-verifying JSON report. Re-running with the same source and controls produces
the same update trace, sample, and model fingerprint. Interrupted training can
restore the model, AdamW state, and sampling RNG without changing later updates.

The corpus is downloaded rather than vendored. This remains a small CPU baseline,
not a transformer-quality, GPU, distributed, or production claim. See
[`days/day-34.md`](days/day-34.md) for the evidence contract and learner work that
still requires Ajay's own confirmation.

## Resume transformer checkpoints safely

The Day 24 training command accepts `--resume` with the same corpus and
configuration. Saves flush a unique temporary archive before replacing the
checkpoint; serialization, flush and replacement errors preserve the previous
file. Concurrent saves publish a complete archive from one writer, with no
ordering guarantee. These checks cover filesystem errors, not power-loss recovery.

Save and restore reject nonfinite model and optimizer state. AdamW moments must
match their parameters, variance estimates must be non-negative, and step
counters must be non-negative integers. A rejected restore preserves the caller's
model, optimizer, batch position and CPU RNG. No running training thread may
mutate these objects during save or restore.

## Verify the BatchNorm reverse pass

```bash
python scripts/check_batchnorm_backward.py --output artifacts/batchnorm-backward.json
```

The handwritten reverse pass exposes ten intermediate/leaf gradients, compared
with CPU float64 autograd. Inputs, scale and bias also pass centered finite
differences. Tests compare against native PyTorch BatchNorm and cover constant
features, negative/zero scales and arbitrary upstream gradients. This checks
training-mode biased variance; it does not model running-statistic updates or
claim that the learner completed the manual derivation. Exit codes are 0 for a
passing audit, 1 for failed tolerances and 2 for invalid arguments. Invalid inputs
leave an existing report untouched.

## Verify the loss derivative

```bash
python scripts/run_day_28.py --output artifacts/day-28-gradient-audit.json
```

The JSON report compares handwritten mean cross-entropy gradients with PyTorch
autograd and centered finite differences, including tied maxima and underflowing
target probabilities. It also compares every parameter gradient in the existing
small transformer using manual versus native loss derivatives. Model derivatives
still use PyTorch. The fixed synthetic token batch is CPU float64 diagnostic
evidence, not public-corpus training, GPU performance, or production evidence.

Exit code 0 means all declared tolerances passed; 1 means a numerical gate failed;
2 means an argument is invalid. Failed numerical gates retain their diagnostic
report. Invalid arguments leave an existing report untouched. Reports are
published with an atomic file replacement. Set `--seed`, `--epsilon`,
`--tolerance`, and `--transformer-tolerance` explicitly when changing the experiment.

PyTorch is required for the Day 24–28 transformer experiments. The default verification
commands run on CPU and do not claim GPU or distributed execution.

## Run a controlled ablation

The checked-in Day 31 protocol declares its hypothesis, primary metric, minimum
effect, fixed model/training controls, three learning-rate arms, and paired seeds
before execution. The loader rejects unknown or duplicate fields and any arm that
changes more than the named independent variable. Reports retain supporting,
contradicting, and inconclusive outcomes rather than turning a negative result into
a failed run. Canonical fingerprints bind the protocol, corpus, measurements, and
interpretation; they detect accidental or manual report changes but are not digital
signatures.

The default protocol is a small CPU reproducibility gate over the public demo corpus.
It is not evidence of GPU performance, model quality, statistical significance, or
the learner's blank-file backward-pass completion. Increase steps and seed count in
a new predeclared protocol before drawing research conclusions.

## Configuration safety

Repository experiments require no credentials. Never commit `.env`, credentials, browser data,
cookies, or access tokens. See [`SECURITY.md`](SECURITY.md).

## Plan distributed training capacity

Build the pinned 16-rank analytical plan and then independently recompute every
derived field and its SHA-256 integrity digest:

```bash
ai-journey-distributed-capacity build \
  --config config/day-55-distributed-capacity.json \
  --output artifacts/day-55-distributed-capacity.json
ai-journey-distributed-capacity verify \
  --report artifacts/day-55-distributed-capacity.json
```

The report inventories exact parameter shards, persistent parameter/gradient/
optimizer state, forward all-gather peaks, gradient bucket communication, and
full or sharded checkpoint capacity. Checkpoint write, retention, and recovery
calculations use the rates declared in the config. They are planning estimates:
the command does not launch ranks, allocate a GPU, execute a collective, access
remote storage, or claim measured throughput. Change bandwidth, latency,
topology, dtype, and storage values only when recording a new explicit scenario;
do not reinterpret the pinned assumptions as observations of local hardware.

## Inject serving failures and measure recovery

Kill a real loopback inference server under bounded client load, restart it,
and verify what the clients observed. Use a run directory that does not exist
yet; the runner refuses to reuse one or overwrite evidence:

```bash
ai-journey-serving-recovery run \
  --source data/day-19-demo-names.txt \
  --config config/day-70-serving-recovery.json \
  --run-dir /tmp/day-70-serving-recovery
ai-journey-serving-recovery verify \
  --run-dir /tmp/day-70-serving-recovery
```

Both commands print the same JSON receipt. `verify` recomputes every identity,
digest and derived metric from the raw attempts, per-lifetime journals and
hash-chained trace. The wall-clock run duration has no independent raw record,
so `verify` only checks that it covers the traced lifecycle and stays within
`max_run_ms`. Exit code 0 means verified and recovered, 1 rejected evidence,
2 invalid input or an incomplete run, and 3 verified but not recovered within
the declared bounds.

Detection, restart, client-observed unavailability, time to SLO recovery and
nearest-rank p50/p95/p99 latency are real measurements from one monotonic clock
on the host that runs `run`, so they change with that host and its load. The
SLO, timeout, retry and backoff values are declared lab controls, not external
targets. Evidence boundary: one CPU host, 127.0.0.1 loopback, and a tiny
deterministic character-bigram model. This is not GPU, CUDA, distributed,
multi-host or production serving evidence and makes no model-quality, capacity
or cost claim. See the
[serving failure recovery guide](docs/serving-failure-recovery.md) for the run
directory, metrics, reconciliation and limitations.

## Model SIMT execution limits analytically

Build the pinned SIMT execution-model report from declared NVIDIA inputs, then
recompute every field independently:

```bash
ai-journey-simt build \
  --config config/day-71-simt-execution-plan.json \
  --output /tmp/day-71-simt-report.json
ai-journey-simt verify \
  --report /tmp/day-71-simt-report.json
```

Both commands print the same SHA-256 digest with the counts `devices=3`,
`sweep_cells=40`, `memory_rows=18` and `arithmetic_rows=12` and the flags
`measured=false gpu_executed=false`. They return 0 on success and 1 for an
invalid plan, report or path; `build` refuses to write over its plan. The report
covers CUDA launch limits, 1D and 2D index coverage with masked lanes,
theoretical occupancy under the `cuda_occupancy.h` allocation rules,
Little's-law latency hiding, wave quantization, and FP32/DRAM roofline balance
for the V100 SXM2, T4 and A100 SXM4 80GB.

Everything in the report is analytical. Architecture limits, device specs,
latencies, register budgets and kernel byte and FLOP counts are declared inputs
cited from the CUDA C++ Programming Guide v12.6, CUDA 12.6 `cuda_occupancy.h`,
and NVIDIA datasheets and whitepapers; each device must reproduce its datasheet
FP32 peak. No GPU, CUDA kernel, or latency was executed or measured, so no
number in it is achieved occupancy, bandwidth or run time. See the
[SIMT execution model guide](docs/simt-execution-model.md).

## Model GPU memory access and time CPU matmul baselines

Seal the analytical report, measure the CPU baseline into a separate report,
and verify each against the pinned plan:

```bash
ai-journey-memory-access analyze \
  --config config/day-74-memory-access-plan.json \
  --output /tmp/day-74-memory-access-analysis.json
ai-journey-memory-access verify \
  --report /tmp/day-74-memory-access-analysis.json \
  --config config/day-74-memory-access-plan.json
ai-journey-memory-access benchmark \
  --config config/day-74-memory-access-plan.json \
  --output /tmp/day-74-memory-access-measurement.json
ai-journey-memory-access verify \
  --report /tmp/day-74-memory-access-measurement.json \
  --config config/day-74-memory-access-plan.json
```

`analyze` is analytical and prints `measured=false gpu_executed=false`: per-warp
32-byte sectors, 128-byte lines and coalescing efficiency, shared-memory bank
conflicts for 1-, 2- and 4-byte lanes, a 32 x 32 transpose tile with and
without padding, and naive versus shared-tiled matmul traffic on a roofline
whose A100 80GB SXM FP32 ceilings are declared from NVIDIA's specifications
table. `benchmark` is the only measurement: wall-clock float32 NumPy and torch
matmuls on the CPU of the host that runs it, each checked against a float64
rounding bound and sealed in a separate report with scope
`cpu_wall_clock_this_host`. `verify` recomputes every analytical number
independently and checks the measurement accounting, but cannot re-observe a
timing. Exit code 0 means success, 1 a report that failed verification, and 2
invalid input or a refused output.

No GPU, CUDA kernel, cache, or device timing was executed or measured for the
analytical report, and the CPU timings do not measure or predict GPU, CUDA,
tensor-core, distributed, or production performance. CI benchmarks
`config/day-74-memory-access-ci-smoke.json`, which equals the pinned plan
except for its name and a benchmark of one 32^3 case per backend with 1 warmup
and 3 repeats instead of 2 and 7. See the
[memory-access model guide](docs/memory-access-model.md).

## Measure the CPU memory hierarchy

Measure STREAM bandwidth across working-set sizes, access-pattern costs and a
NumPy roofline on the CPU of the host that runs the command, then verify the
sealed report against the pinned config:

```bash
ai-journey-memory-hierarchy run \
  --config config/day-71-memory-hierarchy.json \
  --output /tmp/day-71-memory-hierarchy.json
ai-journey-memory-hierarchy verify \
  --report /tmp/day-71-memory-hierarchy.json \
  --config config/day-71-memory-hierarchy.json
```

`run` times STREAM copy, scale, add and triad at 12 sweep points (triad's
working set grows from 24 KiB to 192 MiB), copy and sequential, strided and
random `take` gathers over one 64 MiB source, and a 1024^3 float64 NumPy
matmul as the compute ceiling, within a 20-second budget and a 256 MiB
allocation bound. It derives a measured roofline through `roofline.py` and a
Little's-law view from a stated, unmeasured 100 ns latency, prints lines
labeled `cpu_host_measurement`, and ends with the report digest,
`scope=cpu_wall_clock_this_host` and `gpu_executed=false`. `verify`
recomputes every statistic, rate, ceiling and Little's-law product from the
raw samples, but cannot re-observe a timing. Exit code 0 means success, 1 a
report that failed verification, and 2 usage errors, invalid inputs, refused
outputs or failed runs.

Bandwidths count the operand bytes each NumPy call reads and writes, not
hardware traffic, and include NumPy call overhead. The matmul may use several
BLAS threads; the other kernels use one. No cache size is detected or claimed,
and nothing here measures or predicts GPU, CUDA, distributed, or production
performance. CI runs the installed command on
`config/day-71-memory-hierarchy-ci-smoke.json`, the pinned config with fewer
sweep points, smaller arrays and fewer, shorter samples, so its timings are a
smoke check, not a baseline. See the
[memory-hierarchy lab guide](docs/memory-hierarchy-lab.md).

## Export recovery telemetry as metrics, traces and a dashboard

Derive Prometheus metrics and alerting rules, OpenTelemetry traces and a
Grafana dashboard from one serving-recovery run and one worker-recovery run,
then verify each output against those runs. Every run and output directory
must be new; nothing is overwritten:

```bash
ai-journey-serving-recovery run \
  --source data/day-19-demo-names.txt \
  --config config/day-70-serving-recovery.json \
  --run-dir /tmp/day-73/serving
ai-journey-recovery run \
  --source data/day-19-demo-names.txt \
  --config config/day-70-worker-recovery.json \
  --run-dir /tmp/day-73/worker
ai-journey-telemetry-metrics export \
  --config config/day-73-telemetry-metrics.json \
  --serving-run-dir /tmp/day-73/serving \
  --worker-run-dir /tmp/day-73/worker \
  --output-dir /tmp/day-73/telemetry
ai-journey-telemetry-metrics verify \
  --output-dir /tmp/day-73/telemetry \
  --serving-run-dir /tmp/day-73/serving \
  --worker-run-dir /tmp/day-73/worker \
  --config config/day-73-telemetry-metrics.json
ai-journey-telemetry-traces export \
  --config config/day-73-telemetry-traces.json \
  --serving-run-dir /tmp/day-73/serving \
  --worker-run-dir /tmp/day-73/worker \
  --output-dir /tmp/day-73/traces
ai-journey-telemetry-traces dashboard \
  --config config/day-73-telemetry-traces.json \
  --output-dir /tmp/day-73/dashboard
ai-journey-telemetry-traces verify \
  --report /tmp/day-73/traces/report.json \
  --serving-run-dir /tmp/day-73/serving \
  --worker-run-dir /tmp/day-73/worker \
  --config config/day-73-telemetry-traces.json
ai-journey-telemetry-traces verify \
  --report /tmp/day-73/dashboard/report.json \
  --config config/day-73-telemetry-traces.json
```

Neither run is converted until its own lab verifier accepts it. The metrics
export writes `metrics.prom` in Prometheus text exposition format 0.0.4, 28
families with every series labeled `scope="local_cpu_lab"`, and `rules.yml`
with 3 recording and 11 alerting rules generated from the declared
objectives. The traces export writes `traces.otlp.json`, one OTLP/JSON
request with a trace per run, and `dashboard` writes Grafana `dashboard.json`
(schemaVersion 39, 7 panels, 12 queries) whose queries select only series
the metrics export writes. Each command prints one JSON receipt. `export`
and `dashboard` seal a report and verify what they wrote. `verify` rebuilds
every stored file byte for byte, after re-running the lab verifiers on an
export's runs, and `--config` binds it to the pinned config.

`ai-journey-telemetry-metrics` exits 0 when the export verifies and every
declared objective is met, 1 when `verify` rejects an export or its
evidence, 2 for usage errors, invalid inputs, refused outputs or evidence
that `export` rejects, and 3 when the export verifies but an objective is
breached, so its alert would fire. `ai-journey-telemetry-traces` exits 0 on
success, 1 for rejected evidence or a rejected stored artifact, and 2 for
usage errors, invalid inputs or a refused output.

Evidence boundary: these are offline files derived from sealed local CPU
evidence recorded on one host. No Prometheus server scraped the metrics, no
OpenTelemetry collector received the traces and no Grafana imported the
dashboard. Durations are measured monotonic-clock differences; absolute
timestamps come from a declared anchor and are synthetic. The objectives
are declared lab controls, not service-level agreements, and the measured
timings change with the host and its load. This is not GPU, CUDA,
distributed, multi-host or production monitoring evidence. CI job
`telemetry-cpu` runs these commands from an installed wheel without torch,
NumPy or matplotlib. See the
[telemetry metrics guide](docs/telemetry-metrics.md) and the
[telemetry traces and dashboards guide](docs/telemetry-traces-dashboards.md).

## Simulate CUDA kernel launches and time Metal kernels on an Apple GPU

Two labs write a vector-add kernel and an RGB-to-grayscale kernel. Both labs
use the same exact integer rule for grayscale. The kernel-launch lab
simulates CUDA launches of both kernels in pure Python on the CPU. The Metal
lab compiles both kernels for the Apple GPU of a Mac and times them against
PyTorch. Each `run` seals a report, and each `verify` checks a report against
the pinned config:

```bash
ai-journey-kernel-launch run \
  --config config/day-73-kernel-launch.json \
  --output /tmp/day-73-kernel-launch-report.json
ai-journey-kernel-launch verify \
  --report /tmp/day-73-kernel-launch-report.json \
  --config config/day-73-kernel-launch.json
ai-journey-kernel-metal run \
  --config config/day-73-kernel-metal.json \
  --output /tmp/day-73-kernel-metal.json
ai-journey-kernel-metal verify \
  --report /tmp/day-73-kernel-metal.json \
  --config config/day-73-kernel-metal.json
```

`ai-journey-kernel-launch` runs each kernel thread by thread, in the
canonical order and in three seeded orders. It records each out-of-bounds
access and each data race in the simulated buffers. On the pinned plan, all
8 runs of the guarded kernels match exact references. At ragged extents, the
unguarded kernels make 128 out-of-bounds writes and 232 write conflicts. The
lab also pins CUDA C++ source for both kernels, and 10 structural checks pass
on it without a compiler. Both commands print one line with the report digest
`95b6791cc71fddc96e0e8e45bba60f1f95951921a8b382fbcae383e447ed9d9a`.

`ai-journey-kernel-metal` compiles the kernels at run time through
`torch.mps.compile_shader`. The Metal kernels and their PyTorch equivalents on
the MPS device and on the CPU must each match a NumPy reference bit for bit.
Then the command times the Metal kernels against PyTorch on the same MPS
device. `verify` does not import torch. It rebuilds the correctness results
on the CPU, and it checks the timings for structure only.

In three runs of the pinned config on the development host, all 13
correctness cases were exact. The Metal grayscale kernel was 12.8 to 23.6
times faster than the eager PyTorch equivalent. For vector add, the ratio of
the PyTorch median to the Metal median stayed between 0.85 and 1.24. Neither
side was faster at every point. Later runs, while other jobs used the host,
gave grayscale speedups from 8.1 to 24.3 times and vector-add ratios up to
1.30. These values are host-specific Apple GPU (Metal) measurements from one
shared host, not portable figures.

`ai-journey-kernel-launch` and `ai-journey-kernel-metal` exit 0 on success, 1
when a report fails verification, and 2 for usage errors, unreadable or
invalid inputs, or a refused output. For `ai-journey-kernel-metal`, code 2
also marks a run that failed a check, had a device error or exceeded its time
budget. Code 3 means that the host cannot run Metal kernels through PyTorch.
Then `run` stops before it measures anything.

Evidence boundary: the kernel-launch lab runs no GPU, compiles no CUDA
source and measures no time. Its CUDA C++ text is source for a later run on
an NVIDIA GPU. The Metal timings do not measure or predict CUDA, NVIDIA,
distributed or production performance. No CUDA kernel ran, and the labs used
no NVIDIA GPU.

CI job `kernel-launch-cpu` runs and verifies the pinned plan from an
installed wheel without torch, NumPy or matplotlib. CI job
`kernel-metal-contracts` runs the Metal lab tests on Linux, where the GPU
tests skip. It also requires the installed `run` to exit 3 and write no
report. See the [kernel-launch lab guide](docs/kernel-launch-lab.md) and the
[Metal kernel lab guide](docs/kernel-metal-lab.md).

## Model a naive matmul and compare it with measured Apple GPU ceilings

The Day 74 labs write a naive matmul kernel, time it and compare its rate with
ceilings that the same host measured. Five commands do this work:

- `ai-journey-matmul-model` runs the naive kernel in a pure-Python launch
  simulator on the CPU. It counts the memory requests of each warp, the FLOPs
  and the bytes. It also checks the structure of pinned CUDA C source without
  a compiler.
- `ai-journey-matmul-metal` times two naive Metal kernels and `torch.matmul`
  on the Apple GPU of a Mac.
- `ai-journey-gpu-ceilings` measures an FMA ceiling and a bandwidth ceiling on
  the same GPU.
- `ai-journey-metal-launch-sweep` times the naive kernel at 7 threadgroup
  shapes and vector add at 9 group sizes.
- `ai-journey-matmul-roofline` compares a matmul-metal report with a ceiling
  report and seals the gap between them.

Each command seals a report, and each `verify` checks a report again. These
commands model the kernel and measure its gap on a Mac:

```bash
ai-journey-matmul-model run \
  --config config/day-74-matmul-model.json \
  --output /tmp/day-74-matmul-model-report.json
ai-journey-matmul-model verify \
  --report /tmp/day-74-matmul-model-report.json \
  --config config/day-74-matmul-model.json
ai-journey-matmul-metal run \
  --config config/day-74-matmul-metal.json \
  --output /tmp/day-74-matmul-metal.json
ai-journey-gpu-ceilings run \
  --config config/day-74-gpu-ceilings.json \
  --output /tmp/day-74-gpu-ceilings.json
ai-journey-matmul-roofline gap \
  --matmul-report /tmp/day-74-matmul-metal.json \
  --ceiling-report /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-74-matmul-roofline.json
ai-journey-matmul-roofline verify \
  --report /tmp/day-74-matmul-roofline.json \
  --matmul-report /tmp/day-74-matmul-metal.json \
  --ceiling-report /tmp/day-74-gpu-ceilings.json
```

On the pinned plan, all 16 model runs match the reference bit for bit, and all
16 CUDA checks pass. Both model commands print one line with the report digest
`85f0aa8ddefb7e99d0e9de81047663a1e2e3d43332347a51560b1a19b34b1136`.

In this section, "peak" means a ceiling that the gpu-ceilings lab measured on
this host. On the development host, the naive `matmul_x_columns` kernel
reached at most 406 GFLOP/s. That rate is 0.088 of the measured FMA ceiling of
4618 GFLOP/s. `torch.matmul` reached 3963 GFLOP/s, 0.858 of the same ceiling.
At all 9 sizes, both naive kernels ran 4.79 to 16.15 times above the no-reuse
bandwidth roof. Thus caches probably served part of their loads. The labs read
no hardware counters, so they do not measure this traffic.

The 1-minute load averages were 7.98 to 10.72 before and after the two runs.
These values are host-specific Apple GPU (Metal) measurements from one shared
host, not portable figures.

All five commands exit 0 on success and 1 when a report fails verification.
They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. The gap command also exits 2 for two reports that do not pair. For the
three Metal commands, code 2 also marks a run that failed a check, had a
device error or exceeded its time budget. Code 3 means that the host cannot
run Metal kernels through PyTorch. Then `run` stops before it measures
anything.

Evidence boundary: the model lab runs no GPU and compiles no CUDA source. Its
CUDA C text is source for a later run on an NVIDIA GPU. Each ceiling is a rate
that the ceiling lab's own kernels reached on this host, not a vendor peak.
The Metal timings do not measure or predict CUDA, NVIDIA, distributed or
production performance.

CI job `matmul-model-cpu` runs and verifies the pinned plan from an installed
wheel without torch, NumPy or matplotlib. CI job `metal-roofline-contracts`
runs the tests of the other four labs on Linux, where the GPU tests skip. It
also requires each installed Metal `run` to exit 3 and write no report. See
the [matmul model lab guide](docs/matmul-model-lab.md), the
[matmul-metal lab guide](docs/matmul-metal-lab.md), the
[gpu-ceilings lab guide](docs/gpu-ceilings-lab.md), the
[launch-sweep guide](docs/metal-launch-sweep.md) and the
[gap guide](docs/matmul-roofline-gap.md).

## Profile the naive matmul and name its top bottleneck

The Day 75 labs profile the Day 74 kernels and name a bottleneck from the
measurements. Four commands do this work:

- `ai-journey-sim-profile` profiles the pure-Python launch simulator with
  `cProfile` and times it on the CPU. It seals one snapshot for each
  optimization round.
- `ai-journey-profile-trace` captures `torch.profiler` traces of the naive
  Metal kernels and `torch.matmul`. It parses, analyzes and verifies the
  Chrome trace files.
- `ai-journey-gpu-timing` times each launch on three clocks: MPS events, the
  host wait and the host dispatch.
- `ai-journey-matmul-bottleneck` names a bottleneck for each naive kernel at
  each shape. It reads three Day 74 reports and a one-call timing input.

Each command seals a report, and each `verify` checks a report again. These
commands profile the kernels on a Mac and name the bottleneck:

```bash
ai-journey-sim-profile run \
  --config config/day-75-sim-profile.json \
  --stage round-4 --output /tmp/day-75-round-4.json
ai-journey-profile-trace capture \
  --config config/day-75-profile-trace.json \
  --output-dir /tmp/day-75-profile-trace
ai-journey-profile-trace verify \
  --report /tmp/day-75-profile-trace/report.json \
  --config config/day-75-profile-trace.json
ai-journey-gpu-timing run \
  --config config/day-75-gpu-timing.json \
  --output /tmp/day-75-gpu-timing.json
ai-journey-gpu-timing verify \
  --report /tmp/day-75-gpu-timing.json \
  --config config/day-75-gpu-timing.json
ai-journey-matmul-bottleneck classify \
  --matmul-report /tmp/day-75-matmul-metal-cubes.json \
  --ceiling-report /tmp/day-74-gpu-ceilings.json \
  --gap-report /tmp/day-75-matmul-roofline-cubes.json \
  --timing /tmp/day-75-gpu-timing.json \
  --config config/day-75-matmul-bottleneck.json \
  --output /tmp/day-75-matmul-bottleneck-joined.json
```

The `classify` command reads the sealed gpu-timing report. That report must
pass its own verifier first. The bottleneck guide gives the commands for the
cube matmul-metal report and its gap.

On the development host, the profiler trace at 2048 x 2048 x 2048 named
`matmul_x_rows/synchronize` as the top op. It had a share of 0.685 of the
iteration host time. The load averages were 11.00, 12.79 and 12.49 before
that capture.

The gpu-timing lab measured an empty-kernel event median of 64.9 us and 69.6
us in two runs. At 4096 cubed, `torch.matmul` reached 0.834 and 0.850 of the
4618 GFLOP/s FMA ceiling that Day 74 measured. The load averages were 9.87,
13.62 and 12.65 before run 1.

The joined bottleneck report named `latency or occupancy-bound` as the top
name of each naive kernel, at 4 of 6 shapes. At 128 cubed, both kernels were
`dispatch-bound`. The load averages were 8.90, 8.80 and 10.84 before the
joined run. All values in these three paragraphs are host-specific Apple GPU
(Metal) measurements from one shared host, not portable figures.

On the CPU, round 3 of the simulator profiling gave the only repeatable
gain, 1.29 to 1.40 in each run. The sealed sessions gave overall speedups of
2.079 and 1.508 at a 1-minute load of 14.7 to 18.4.

All four commands exit 0 on success and 1 when a report fails verification.
They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. The bottleneck command also exits 2 for inputs that do not pair.
Code 3 means that the host cannot run Metal kernels through PyTorch. Then
`capture` or `run` stops before it measures anything.

Evidence boundary: each bottleneck name is an inference from timings and
from the ceilings that Day 74 measured on the same host. The labs read no
hardware counter and used no Nsight and no Instruments. `torch.profiler`
records host spans only, so GPU work shows as host wait time. The timings
do not measure or predict CUDA, NVIDIA, distributed or production
performance.

CI job `profile-sim-cpu` runs the trace and sim-profile tests without torch.
It also runs and verifies the pinned sim-profile stage from an installed
wheel. CI job `gpu-timing-contracts` runs the timing and bottleneck tests on
Linux with CPU torch. It also requires each installed Apple GPU command to
exit 3 and write no report. See the
[simulator profiling guide](docs/simulator-profiling.md), the
[profile-trace lab guide](docs/profile-trace-lab.md), the
[gpu-timing lab guide](docs/gpu-timing-lab.md) and the
[bottleneck lab guide](docs/matmul-bottleneck-lab.md).

## Tile the matmul and compare the naive, tiled and vendor rates

The Day 76 labs tile the Day 74 matmul with threadgroup memory, the Metal
counterpart of CUDA shared memory. Three commands do this work:

- `ai-journey-matmul-tiled` checks three tiled Metal kernels, with tiles of 8,
  16 and 32. It times them with the naive Day 74 kernel and `torch.matmul` on
  the Apple GPU of a Mac.
- `python -m ai_journey.matmul_tiled_gap_cli` times one call of each side. It
  compares each side with the Day 74 ceilings and gives the Day 75 bottleneck
  name.
- `python -m ai_journey.gpu_tiled_cli` writes a tiled CUDA kernel and one
  cuBLAS SGEMM call as source text. It checks the texts without a compiler,
  and it runs the kernel schedule in a CPU simulator.

Each command seals a report, and each `verify` checks a report again. These
commands run the Metal lab on a Mac and check the CUDA texts on any host:

```bash
ai-journey-matmul-tiled run \
  --config config/day-76-matmul-tiled.json \
  --output /tmp/day-76-matmul-tiled.json
ai-journey-matmul-tiled verify \
  --report /tmp/day-76-matmul-tiled.json \
  --config config/day-76-matmul-tiled.json
python -m ai_journey.gpu_tiled_cli run \
  --output /tmp/day-76-gpu-tiled-cuda.json
python -m ai_journey.gpu_tiled_cli verify \
  --report /tmp/day-76-gpu-tiled-cuda.json
```

The gap commands read the tiled report, a gpu-ceilings report and a one-call
timing report. The tiled lab guide gives these commands in order.

On the development host, one run of the pinned config gave these numbers. Each
value is the median GFLOP/s of 11 samples, and the guide gives the IQR range of
each median. The tiled column gives the best tile, which was tile 32 at each
shape. The vendor column gives `torch.matmul` on the MPS device.

| M x N x K | Naive | Tiled | Vendor | cuBLAS |
| --- | --- | --- | --- | --- |
| 1000 x 1000 x 1000 | 369.1 | 324.2 | 2160.0 | not measured |
| 1024 x 1024 x 1024 | 380.2 | 338.5 | 2294.1 | not measured |
| 2048 x 2048 x 2048 | 387.3 | 339.6 | 3608.8 | not measured |
| 4096 x 4096 x 4096 | 369.4 | 353.5 | 3940.1 | not measured |
| 2000 x 3000 x 1000 | 393.8 | 342.3 | 3448.9 | not measured |

The tiled kernels were not faster than the naive kernel. Tile 32 was slower at
4 shapes, and the rule found no clear difference at 4096 x 4096 x 4096.
`torch.matmul` was 6.7 to 11.1 times as fast as the best tile. The report
recorded load averages of 9.93, 11.62 and 14.06 before the run and 9.70, 11.40
and 13.90 after it.

The gap run gave `latency or occupancy-bound` as the top name of the naive
kernel and of each tile. Each kernel used at most 0.082 of the measured FMA
ceiling of 4836.8 GFLOP/s. The `uptime` command printed 9.81, 10.52 and 13.03
before the ceiling run. All values in the table and in these two paragraphs
are host-specific Apple GPU (Metal) measurements from one shared host, not
portable figures.

On the pinned CUDA plan, all 297 CUDA checks and all 63 cuBLAS checks pass. The
CPU simulator gives the replay bits in all 27 runs. Both CUDA commands print
the report digest
`2419f0bfedcffd5eaa363e07640023e4e81a4bcfc752a415fd8a30158f06ffae`.

The Metal commands exit 0 on success and 1 when a report fails verification.
They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. The gap command also exits 2 for reports that do not pair. Code 2 also
marks a run that failed a check, had a device error or exceeded its time
budget. Code 3 means that the host cannot run Metal kernels through PyTorch.
The CUDA command needs no GPU, so it uses only the codes 0, 1 and 2.

Evidence boundary: the Metal numbers come from one Apple GPU through Metal on
one host. PyTorch does not name the kernel of `torch.matmul`, so the vendor
number names the call, not a kernel. No CUDA kernel ran, the labs used no
NVIDIA GPU, and they did not measure cuBLAS. Nothing compiled or ran the CUDA
and cuBLAS texts. Each bottleneck name is an inference from timings and
measured ceilings, not from hardware counters.

CI job `matmul-tiled-contracts` runs the tiled and gap tests on Linux with CPU
torch. It also requires each installed Apple GPU command to exit 3 and write no
report. Then it verifies the recorded reports and builds their gap again from
the installed wheel. CI job `nvidia-preflight-contracts` runs the CUDA contract
tests. See the [tiled matmul lab guide](docs/matmul-tiled-lab.md) and the
[tiled CUDA contract guide](docs/gpu-tiled-cuda-contract.md).

## Apply a GPU performance checklist and record the speedup of each step

The Day 77 labs apply a GPU performance checklist to the float32 matmul of the
Day 74 and Day 76 labs. The items are coalescing, occupancy, tiling,
arithmetic intensity, memory vs compute bound and control divergence. Three
commands do this work:

- `ai-journey-matmul-checklist` declares eight steps, S0 to S7, each with one
  change and one hypothesis. It checks each kernel and times it with
  `torch.matmul` on the Apple GPU of a Mac.
- `python -m ai_journey.matmul_checklist_bound_cli` times one call of each
  side. It compares each rate with the measured Day 74 ceilings and a traffic
  model, and it gives the Day 75 bottleneck name.
- `python -m ai_journey.gpu_checklist_cli` writes thread-coarsened and
  register-blocked CUDA matmul texts. It checks the texts without a compiler.

These commands run the Metal lab on a Mac and check the CUDA texts on any
host:

```bash
ai-journey-matmul-checklist run \
  --config config/day-77-matmul-checklist.json \
  --output /tmp/day-77-matmul-checklist.json
ai-journey-matmul-checklist verify \
  --report /tmp/day-77-matmul-checklist.json \
  --config config/day-77-matmul-checklist.json
python -m ai_journey.gpu_checklist_cli sources \
  --output-dir /tmp/day-77-cuda-sources
python -m ai_journey.gpu_checklist_cli check \
  --source-dir /tmp/day-77-cuda-sources
```

The bound commands read the checklist report, a gpu-ceilings report and a
one-call timing report. The printable checklist guide gives these commands in
order. Every hypothesis entered the repository before the first timed run of a
Day 77 kernel.

On the development host, one run of the pinned config gave these speedups.
Each cell gives the ratio of the median GFLOP/s of the step kernel to that of
its base kernel, at one sweep point. Each median comes from 11 samples. The
word after the ratio is the verdict of the Day 76 rule.

| Step | Item | Kernel | Base kernel | 1024 x 1024 x 1024 | 2048 x 2048 x 2048 | 4096 x 4096 x 4096 | 2000 x 3000 x 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | coalescing | `matmul_x_columns` | `matmul_x_rows` | 1.983, faster | 2.647, faster | 1.753, faster | 3.296, faster |
| S1 | tiling | `matmul_tiled_32` | `matmul_x_columns` | 0.914, no clear difference | 0.893, slower | 1.142, faster | 0.889, slower |
| S2 | arithmetic intensity | `matmul_s2_coarse_4x1` | `matmul_tiled_32` | 1.942, faster | 2.036, faster | 1.807, faster | 2.163, faster |
| S3 | arithmetic intensity | `matmul_s3_block_4x4` | `matmul_s2_coarse_4x1` | 1.463, no clear difference | 1.662, faster | 1.896, faster | 1.808, faster |
| S4 | memory vs compute bound | `matmul_s4_vec4` | `matmul_s3_block_4x4` | 1.324, faster | 1.319, faster | 1.350, faster | 1.153, faster |
| S5 | tiling | `matmul_s5_pad4` | `matmul_s4_vec4` | 1.060, no clear difference | 0.981, no clear difference | 0.986, no clear difference | 1.002, no clear difference |
| S6 | occupancy | `matmul_s6_group_8x8` | `matmul_s5_pad4` | 0.886, no clear difference | 1.038, no clear difference | 1.025, no clear difference | 1.024, no clear difference |
| S6 | occupancy | `matmul_s6_group_32x32` | `matmul_s5_pad4` | 0.712, no clear difference | 0.749, slower | 0.779, slower | 0.722, slower |
| S7 | control divergence | `matmul_s7_interior` | `matmul_s5_pad4` | 1.015, no clear difference | 1.164, faster | 1.182, faster | 1.080, no clear difference |

The rule calls a ratio faster or slower only when it is 1.1 or more in that
direction and the IQR ranges do not overlap. The steps form one chain, so each
ratio measures one change on top of the changes before it. The predictions
held at 24 of 36 points. They failed most for S4 and for the 8 x 8 groups, at
all four points each.

S7 was the fastest kernel at each point. It reached 1312.0 to 1825.8 GFLOP/s,
3.70 to 6.16 times the S0 rate. That is 0.518 to 0.584 of the `torch.matmul`
rate at the same point. The report recorded load averages of 19.21, 21.17 and
23.01 before the run and 16.63, 20.39 and 22.64 after it. The `uptime` command
printed 16.11, 20.65 and 22.85 before the lock.

The bound run joined that report with a gpu-ceilings run and a one-call timing
run of the same day. The FMA ceiling was 4835.1 GFLOP/s. The highest FMA share
of a kernel was 0.378, for S7 at 4096 cubed. `torch.matmul` reached 0.465 to
0.728. The rule named 16 of the 44 points `latency or occupancy-bound`, a
residual name, and the other 28 points `indeterminate`. The `uptime` command
printed 17.24, 15.91 and 16.75 before the ceiling run.

All values in the table and in the three paragraphs after it come from
host-specific Apple GPU (Metal) measurements on one shared host. They are not
portable figures.

The CUDA check runs 11 checks on each coarsened text and 12 checks on each
blocked text, at each of 18 Day 74 shapes. Each pinned text passes each check.
The CPU block simulator gives the replay bits in all 45 runs. These results
come from text checks and a CPU model, not from a GPU.

The Metal commands exit 0 on success and 1 when a report fails verification.
They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. The bound command also exits 2 for reports that do not pair. Code 2
also marks a run that failed a check, had a device error or exceeded its time
budget. Code 3 means that the host cannot run Metal kernels through PyTorch.
The CUDA command needs no GPU, so it uses only the codes 0, 1 and 2.

Evidence boundary: the Metal numbers come from one Apple GPU through Metal on
one host. PyTorch does not name the kernel of `torch.matmul`, so the vendor
number names the call, not a kernel. No CUDA kernel ran, the labs used no
NVIDIA GPU, and they did not measure cuBLAS. Nothing compiled or ran the CUDA
texts. The labs read no hardware counter, so they did not measure occupancy.
Each bottleneck name is an inference from timings and measured ceilings, not
from hardware counters.

CI job `matmul-checklist-contracts` runs the checklist and bound tests on
Linux with CPU torch. It also requires each installed Apple GPU command to
exit 3 and write no report. Then it verifies the recorded reports and builds
their bound again from the installed wheel. CI job
`nvidia-preflight-contracts` runs the CUDA contract tests. See the
[checklist lab guide](docs/matmul-checklist-lab.md), the
[printable GPU checklist](docs/gpu-performance-checklist.md) and the
[checklist CUDA contract guide](docs/gpu-checklist-cuda-contract.md).

## Speed up a sum reduction step by step and compare three scans

Day 78 of the curriculum names GPU MODE Lecture 9, "Reductions", and Lecture
20, "Scan Algorithm". Ajay must still watch both lectures and check the labs
against them. Three commands do this work:

- `ai-journey-gpu-reduce` declares six float32 sum reductions, R0 to R5. Each
  step makes one change to the step before it and states one hypothesis. The
  command checks each kernel against the exact sum and a derived error bound.
  It times each kernel with `torch.sum` on the Apple GPU of a Mac.
- `python -m ai_journey.gpu_reduce_cuda_cli` writes R1 and a warp-shuffle twin
  of R3 as CUDA C++ text. It checks the texts without a compiler, and a CPU
  simulator predicts the bits of each result.
- `ai-journey-gpu-scan` declares three float32 inclusive scans, S0 to S2, each
  with one hypothesis. It checks each scan against a float64 reference and a
  declared bound. It times the scans with `torch.cumsum` and the Day 74 copy
  kernel on the Apple GPU.

These commands run the Metal labs on a Mac and check the CUDA texts on any
host:

```bash
ai-journey-gpu-ceilings run \
  --config config/day-74-gpu-ceilings.json \
  --output /tmp/day-74-gpu-ceilings.json
ai-journey-gpu-reduce run \
  --config config/day-78-gpu-reduce.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-78-gpu-reduce.json
ai-journey-gpu-reduce verify \
  --report /tmp/day-78-gpu-reduce.json \
  --config config/day-78-gpu-reduce.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
ai-journey-gpu-scan run \
  --config config/day-78-gpu-scan.json \
  --output /tmp/day-78-gpu-scan.json
ai-journey-gpu-scan verify \
  --report /tmp/day-78-gpu-scan.json \
  --config config/day-78-gpu-scan.json
python -m ai_journey.gpu_reduce_cuda_cli sources \
  --output-dir /tmp/day-78-cuda-sources
python -m ai_journey.gpu_reduce_cuda_cli check \
  --source-dir /tmp/day-78-cuda-sources
python -m ai_journey.gpu_reduce_cuda_cli simulate \
  --config config/day-78-gpu-reduce.json
```

The reduction run divides each rate by the bandwidth ceiling of a Day 74
report, so the first command makes a fresh one. Each hypothesis of both labs
entered the repository before the first timed run of its kernels. The scan
plan uses one fact from an untimed correctness check, and the scan guide
states it.

On the development host, one run of the pinned reduction config gave these
rates. Each value is the median GB/s of 14 samples, with 4 n bytes for each
call. The reduction guide gives the IQR range of each median.

| n | R0 | R1 | R2 | R3 | R4 | R5 | `torch.sum` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 65536 | 13.4 | 23.5 | 28.4 | 33.8 | 38.6 | 24.8 | 36.9 |
| 1048576 | 19.3 | 50.8 | 90.1 | 141.2 | 199.1 | 283.8 | 331.9 |
| 16777216 | 19.7 | 56.2 | 93.6 | 110.1 | 107.3 | 106.6 | 101.5 |
| 67108864 | 19.9 | 55.2 | 100.9 | 108.2 | 107.7 | 108.0 | 108.1 |
| 10000019 | 19.9 | 55.3 | 95.2 | 97.5 | 99.0 | 93.6 | 18.7 |

Each cell of the next table gives the ratio of a step kernel over its base
kernel, from their median GB/s at one size. The word after the ratio is the
verdict of the Day 76 rule. The rule calls a ratio faster or slower only
when it is 1.1 or more in that direction and the IQR ranges do not overlap.

| Step | Kernel | Base | 65536 | 1048576 | 16777216 | 67108864 | 10000019 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | `reduce_r0_interleaved` | `torch.sum` | 0.362, slower | 0.058, slower | 0.194, slower | 0.184, slower | 1.063, no clear difference |
| R1 | `reduce_r1_sequential` | R0 | 1.755, faster | 2.630, faster | 2.848, faster | 2.768, faster | 2.785, faster |
| R2 | `reduce_r2_first_add` | R1 | 1.213, faster | 1.774, faster | 1.667, faster | 1.829, faster | 1.721, faster |
| R3 | `reduce_r3_simd_shuffle` | R2 | 1.188, faster | 1.568, faster | 1.176, faster | 1.073, no clear difference | 1.025, no clear difference |
| R4 | `reduce_r4_simd_sum` | R3 | 1.144, faster | 1.410, faster | 0.974, no clear difference | 0.995, no clear difference | 1.015, no clear difference |
| R5 | `reduce_r5_grid_stride` | R4 | 0.642, slower | 1.425, faster | 0.994, no clear difference | 1.003, no clear difference | 0.946, no clear difference |

The steps form one chain, so each ratio measures one change on top of the
changes before it. The predictions held at 23 of 30 points. At 2^16, R0 was
slower than `torch.sum`, and R2, R3 and R4 were each faster than their bases.
The plan said that the host dispatch sets the time there. The fastest kernel
reached 2.891 to 14.707 times the R0 rate.

The ceiling of the fresh Day 74 run was 87.77 GB/s, from `stream_copy` at 256
MiB. From 2^24, R2 to R5 reached 1.067 to 1.254 of the ceiling. The ceiling is
the best median of the Day 74 kernels, not a hardware limit. At the ragged size
of 10000019, `torch.sum` gave 18.7 GB/s. PyTorch does not report which kernel
`torch.sum` ran, so the lab cannot tell why.

All 78 outputs stayed within their bounds: 13 cases and 6 kernels. In the
three exact cases, every kernel gave the exact sum. R3 kept the bits of R2 in
all 13 cases and at all 5 sizes, as the plan predicted. The reduction report
recorded load averages of 12.58, 11.47 and 12.76 before the run and 12.51,
11.51 and 12.74 after it. The `uptime` command printed 12.40, 11.38 and 12.76
before the ceiling run.

One run of the pinned scan config gave these rates. Each value is the median
GB/s of 11 samples, with 8 bytes for each element. The scan guide gives the IQR
range of each median.

| Length | S0 | S1 | S2 | `torch.cumsum` | `stream_copy` |
| --- | --- | --- | --- | --- | --- |
| 2^16 | 31.93 | 27.54 | 51.49 | 39.32 | 134.47 |
| 2^20 | 63.44 | 72.46 | 100.62 | 23.38 | 159.38 |
| 2^24 | 42.98 | 47.08 | 47.78 | 4.21 | 80.00 |
| 5000003 | 44.01 | 44.58 | 45.35 | 5.08 | 77.42 |

Each cell of the next table gives the ratio over the base kernel of the plan
and the verdict of the same rule.

| Step | Kernel | Base | 2^16 | 2^20 | 2^24 | 5000003 |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | `scan_s0_hillis_steele` | `torch.cumsum` | 0.812, slower | 2.714, no clear difference | 10.210, faster | 8.667, faster |
| S1 | `scan_s1_blelloch` | `scan_s0_hillis_steele` | 0.862, slower | 1.142, faster | 1.095, no clear difference | 1.013, no clear difference |
| S2 | `scan_s2_simd` | `scan_s0_hillis_steele` | 1.612, faster | 1.586, faster | 1.112, faster | 1.030, no clear difference |

S2 was the fastest kernel at each point. The predictions held at 5 of 12
points. At 2^24 and at 5000003, S0 was 10.2 and 8.7 times as fast as
`torch.cumsum`. At 2^20, the IQR range of `torch.cumsum` was 11.58 to 92.55
GB/s, a factor of 8.

Each run of each kernel kept its sentinel tail and stayed within its bound. S0
and S1 held the bits of their CPU replays in each of the 8 normal cases.
`torch.cumsum` gave other bits from run to run in the normal cases of 65536,
1048577 and 5000003 elements. The scan report recorded load averages of 10.46,
10.89 and 12.69 before the run and 11.51, 11.12 and 12.74 after it.

The four tables and the paragraphs between the first table and this one give
host-specific Apple GPU (Metal) measurements. They come from one shared host,
and they are not portable figures. One run gives each ratio, so another run can
give another verdict.

The CUDA check runs 13 checks on the R1 text and 14 checks on the shuffle
text, at each of 14 sizes. Each pinned text passes each check. The simulator
predicts 36 results, and each result is within its bound and has no race. At
all 8 inputs of the recorded Metal report, each simulated result has the bits
of its Metal twin. These results come from text checks and a CPU model, not
from a GPU.

The Metal commands exit 0 on success and 1 when a report fails verification.
They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. Code 2 also marks a run that failed a check, had a device error or
exceeded its time budget. Code 3 means that the host cannot run Metal kernels
through PyTorch. The CUDA command needs no GPU, so it uses only the codes 0, 1
and 2.

Evidence boundary: the Metal numbers come from one Apple GPU through Metal on
one host. SIMD-group functions are Metal's counterpart of CUDA warp shuffles,
not the same instruction. PyTorch does not name the kernels of `torch.sum` and
`torch.cumsum`, so each vendor number names the call, not a kernel. No CUDA
kernel ran, and the labs used no NVIDIA GPU. Nothing compiled or ran the CUDA
texts. The labs read no hardware counter, so each bound name is an inference
from timings and measured rates.

CI job `gpu-reduce-scan-contracts` runs the reduction, CUDA and scan tests on
Linux with CPU torch. It also requires each installed Apple GPU command to exit
3 and write no report. Then the installed `verify` command of each lab checks
its recorded report against its recorded config. The reduction report must also
match the recorded Day 74 ceiling. CI job `nvidia-preflight-contracts` runs the
same tests. See the [reduction lab guide](docs/gpu-reduction-lab.md), the
[reduction CUDA contract guide](docs/gpu-reduce-cuda-contract.md) and the
[scan lab guide](docs/gpu-scan-lab.md).

## Port the matmul to Triton and fuse a softmax on the Apple GPU

The Day 79 labs have two parts. The first part ports the tiled float32 matmul
of Day 76 to Triton. It compares the lines of code with the Day 76 and Day 77
CUDA and Metal texts. The second part fuses a row softmax on the Apple GPU of
a Mac in four steps. Two commands do this work:

- `ai-journey-triton-matmul` counts the lines of each text. It checks one
  pinned Triton text in the Triton CPU interpreter on the nine Day 74 shapes,
  with six declared configs.
- `ai-journey-metal-fused` checks the softmax steps U0 to F3 against a
  float64 reference. It times each step with `torch.softmax` on the Apple GPU.

These commands count the lines, make a Triton report and recompute it.
Triton has no macOS wheel, so the `check` command needs a Linux host with
triton:

```bash
ai-journey-triton-matmul loc
ai-journey-triton-matmul check \
  --config config/day-79-triton-matmul.json \
  --output /tmp/day-79-triton-matmul.json
ai-journey-triton-matmul verify \
  --report /tmp/day-79-triton-matmul.json \
  --config config/day-79-triton-matmul.json
```

These commands run the fused softmax lab on a Mac and recompute its report
on any host. The guide gives the command that writes the gpu-ceilings report:

```bash
ai-journey-metal-fused run \
  --config config/day-79-metal-fused.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-79-metal-fused.json
ai-journey-metal-fused verify \
  --report /tmp/day-79-metal-fused.json \
  --config config/day-79-metal-fused.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

One declared rule counts the lines of each text. Kernel lines are the code
lines of a kernel and of its helpers. Host lines are the code lines of the
launcher and of its helpers. These rows come from the full table of the
Triton guide:

| Lab | Language | Text | Kernel lines | Host lines | Other | Comment | Blank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Day 79 | Triton | `matmul_kernel` | 33 | 9 | 2 | 10 | 4 |
| Day 76 | CUDA C++ | `tiled_matmul_t32_kernel` | 24 | 9 | 0 | 10 | 3 |
| Day 77 | CUDA C++ | `coarsened_matmul_t16_c2_kernel` | 33 | 9 | 0 | 11 | 3 |
| Day 77 | CUDA C++ | `blocked_matmul_m64_n64_k16_t4x4_kernel` | 84 | 9 | 0 | 15 | 3 |
| Day 76 | Metal | `matmul_tiled_32` | 31 | none | 0 | 4 | 0 |
| Day 77 | Metal | `matmul_s7_interior` | 420 | none | 0 | 3 | 0 |

Nine of the 33 Triton kernel lines are the grouped order, which no CUDA text
has. One Triton text serves all six configs. A generator writes the Day 77
Metal texts, so their counts measure generated text. A line count is not a
speed.

The Triton check ran in a linux/aarch64 container on the development Mac. It
did 108 runs: 9 cases, 6 configs and 2 families. All 54 normal runs kept the
Day 74 bound, and all 54 exact runs held the exact bits. The largest share of
the bound was 0.516, at 1 x 1 x 1. These runs are CPU correctness checks, not
performance numbers. The lab gives no Triton GPU rate, no CUDA rate and no
cuBLAS rate, because this host has no NVIDIA or AMD GPU.

On the development host, one run of the pinned fused softmax config gave
these rates. Each cell gives the median effective GB/s of 50 samples. The
last column gives the count of steps whose declared hypothesis held at that
point.

| Point | G | U0 | F1 | F2 | F3 | `torch.softmax` | Hypotheses held |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 x 128 | 32 | 60.3 | 60.5 | 125.7 | 106.2 | 182.5 | 3 of 4 |
| 4096 x 1024 | 64 | 54.8 | 106.2 | 104.5 | 104.9 | 81.4 | 4 of 4 |
| 1024 x 4096 | 256 | 55.9 | 106.3 | 104.1 | 107.9 | 98.7 | 4 of 4 |
| 256 x 16384 | 1024 | 57.2 | 93.4 | 100.8 | 101.3 | 67.1 | 4 of 4 |
| Ragged, 2048 rows | 256 | 54.5 | 101.9 | 105.4 | 104.6 | 51.6 | 3 of 4 |

The predictions held at 18 of 20 points: 4 steps at 5 points each. At the
four points of 4.1 to 4.2 million elements, F1 was 1.632 to 1.937 times as
fast as U0. At 4096 x 128, F1 showed no clear difference from U0, with a ratio
of 1.004. At the ragged point, `torch.softmax` processed the padded matrix,
about twice the elements of the rows.

The report recorded load averages of 8.00, 8.05 and 8.17 before the run. It
recorded 7.72, 7.99 and 8.14 after the run. All 32 outputs (8 cases, 4 steps)
met the four rules in both runs. All values in the softmax table and in the
two paragraphs after it come from host-specific Apple GPU (Metal)
measurements on one shared host. They are not portable figures.

The commands exit 0 on success and 1 when a report fails verification. They
exit 2 for usage errors, unreadable or invalid inputs, or a refused output.
Code 2 also marks a check or a run that broke a rule. Code 3 means that the
host cannot run the Triton CPU interpreter, or that it cannot run Metal
kernels through PyTorch.

Evidence boundary: no Triton kernel ran on a GPU, and the labs tuned no
config. No CUDA kernel ran, the labs used no NVIDIA GPU, and they did not
measure cuBLAS. The softmax rates come from one Apple GPU through Metal on one
host. PyTorch does not name the kernel of `torch.softmax`. The labs read no
hardware counter, so each statement about a cache is an inference from
timings.

CI job `triton-matmul-contracts` runs the Triton tests in the triton 3.9.0
CPU interpreter on Linux. It also checks the pinned plan and verifies the
recorded report with the installed command. CI job `metal-fused-contracts`
runs the fused softmax tests on Linux with CPU torch. It requires the
installed `run` command to exit 3 and write no report, and it verifies the
recorded report. See the [Triton matmul lab guide](docs/triton-matmul-lab.md)
and the [fused softmax lab guide](docs/metal-fused-softmax-lab.md).

## Read the Triton compiler output and fuse LLM layers on the Apple GPU

The Day 80 labs have two parts. The first part reads the TTIR, TTGIR and PTX
that triton 3.9.0 wrote for the Day 79 matmul kernel. The second part fuses
three forward layers of LLM training on the Apple GPU of a Mac. Two commands
do this work:

- `ai-journey-triton-ir` checks the recorded dump, counts the committed texts
  and maps each kernel line to its ops. Only its `check` command needs triton.
- `ai-journey-metal-liger` checks fused RMSNorm, SwiGLU and cross-entropy
  kernels against a float64 reference. It times each kernel against its
  PyTorch sequence on the Apple GPU.

These commands check the dump, write a sealed report and recompute it. The
fixtures stay in `tests/`, so each command needs `--fixtures` with the path of
a checkout:

```bash
ai-journey-triton-ir summarize \
  --fixtures tests/fixtures/day80_triton_ir \
  --output /tmp/day-80-triton-ir.json
ai-journey-triton-ir verify \
  --report /tmp/day-80-triton-ir.json \
  --fixtures tests/fixtures/day80_triton_ir
ai-journey-triton-ir stage-map \
  --fixtures tests/fixtures/day80_triton_ir
```

These commands run the fused kernel lab on a Mac and recompute its report on
any host. The guide gives the command that writes the gpu-ceilings report:

```bash
ai-journey-metal-liger run \
  --config config/day-80-metal-liger.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-80-metal-liger.json
ai-journey-metal-liger verify \
  --report /tmp/day-80-metal-liger.json \
  --config config/day-80-metal-liger.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

The repository holds the TTIR, TTGIR and PTX of `sm_80` for the config
`m32_n64_k32_g8_w2_s5`. The other 11 compiles stay digest only. The entry
holds 3097 instructions. These rows come from the PTX table of the Triton IR
guide:

| Family | Count |
| --- | ---: |
| `fma.rn.f32` | 1024 |
| `cp.async` copies | 240 |
| `ld.shared` | 96 |
| `bar.sync` | 18 |
| `st.global` | 32 |
| `ld.global` | 0 |
| `mma` | 0 |

The K loop starts on line 2216 of `ptx.ptx` and ends on line 3869. One pass
holds 1450 instructions in this order:

1. `cp.async.wait_group 6` and one `bar.sync` make the oldest ring slot ready.
2. 96 `ld.shared.v4.b32` loads move the A and B tiles into registers.
3. 1024 `fma.rn.f32` instructions compute the part of one thread.
4. A second `bar.sync` protects the slot from the next copies.
5. 48 `cp.async` copies fetch the tile of the iteration 4 steps ahead.

The kernel calls `tl.dot` with `input_precision="ieee"`, so Triton took the
FMA path. The TTGIR has no `#mma` encoding, and the PTX has no `mma`
instruction. With `num_stages = 5`, each operand has a ring of 4 shared
buffers. In all 12 compiles, the shared bytes equal `(num_stages - 1)` times
the tile bytes. The TTIR is identical for `sm_80` and `sm_90` in all 6
configs. These texts are compiler output for declared targets. No `ptxas`
report exists, so the lab states no register use and no occupancy.

On the development host, one run of the pinned fused kernel config gave these
times. Each median and IQR is the time of one call. Each GB/s divides the
compulsory bytes by the median time. "Of the ceiling" divides that GB/s by
the ceiling of 124.61 GB/s from a fresh Day 74 run.

| Family | Shape | Kernel median (IQR), us | Kernel GB/s | Of the ceiling | PyTorch median (IQR), us | Ratio, verdict |
| --- | --- | --- | --- | --- | --- | --- |
| RMSNorm | 4096 x 1024 | 287.6 (23.6) | 116.7 | 0.936 | 1664.6 (24.9) | 5.79, faster |
| RMSNorm | 4096 x 4096 | 1160.4 (57.5) | 115.7 | 0.928 | 6496.2 (198.8) | 5.60, faster |
| RMSNorm | 4096 x 2049 | 625.7 (57.5) | 107.3 | 0.861 | 3325.1 (76.1) | 5.31, faster |
| SwiGLU | 4096 x 1024 | 452.0 (47.9) | 111.3 | 0.894 | 710.4 (43.7) | 1.57, faster |
| SwiGLU | 4096 x 4096 | 1742.9 (113.9) | 115.5 | 0.927 | 2754.2 (196.7) | 1.58, faster |
| SwiGLU | 4096 x 2049 | 864.2 (55.1) | 116.5 | 0.935 | 1413.6 (71.9) | 1.64, faster |
| cross-entropy | 1024 x 32000 | 1039.3 (63.2) | 126.1 | 1.012 | 4130.5 (112.6) | 3.97, faster |
| cross-entropy | 1024 x 50257 | 1678.4 (136.0) | 122.7 | 0.984 | 6679.0 (201.4) | 3.98, faster |

The predictions held at 8 of 8 points. All 12 cases met the three rules in
both runs. The cross-entropy kernel does not write the softmax: 131072000
bytes at 32000 columns and 205852672 bytes at 50257 columns. These are counts
of a model, not measured allocations. The ceiling is the best Day 74 median,
not a hardware limit, so a fraction above 1 is possible.

The Day 80 report recorded load averages of 7.73, 8.02 and 7.68 before the
run. It recorded 7.10, 7.87 and 7.63 after the run. All values in the fused
kernel table and in the paragraph after it come from host-specific Apple GPU
(Metal) measurements on one shared host. They are not portable figures.

The commands exit 0 on success and 1 when a report fails verification. Code
1 also marks a `check` whose regenerated text or metadata differs from the
dump. They exit 2 for usage errors, unreadable or invalid inputs, or a refused
output. Code 2 also marks a run that broke a rule. Code 3 means that the host
cannot compile with triton, or that it cannot run Metal kernels through
PyTorch.

Evidence boundary: the Triton IR and PTX are compiler output for the declared
NVIDIA targets `sm_80` and `sm_90`. No PTX or cubin ran, and the labs used no
NVIDIA GPU. The fused kernel times come from one Apple GPU through Metal on
one host. The lab ran no Liger Kernel code and no backward pass. PyTorch does
not name the kernels of its sequences. The labs read no hardware counter.

CI job `triton-ir-contracts` runs the installed `check` on an x86_64 Linux
runner and compares each stage with the aarch64 dump. Its tests with the real
triton then require every text to match. CI job `metal-liger-contracts` runs
the fused kernel tests on Linux with CPU torch. It requires the installed
`run` command to exit 3 and write no report, and it verifies the recorded
report. See the [Triton IR lab guide](docs/triton-ir-lab.md) and the
[fused kernel lab guide](docs/metal-liger-lab.md).

## Check flash attention in the Triton interpreter and time it on the Apple GPU

The Day 81 labs have two parts. The first part writes a simplified flash
attention forward pass in Triton and states a memory model of naive and flash
attention. The second part times a naive and a flash attention kernel in
Metal against the PyTorch attention call on the Apple GPU of a Mac. Two
commands do this work:

- `ai-journey-triton-flash` prints the memory model and checks the Triton
  kernel against a float64 reference. Only its `check` command needs triton,
  and it runs only the Triton CPU interpreter.
- `ai-journey-metal-flash` checks the naive kernel N0 and the flash kernel F1
  against a float64 reference. It times N0, F1 and
  `torch.nn.functional.scaled_dot_product_attention` on the Apple GPU.

These commands print the model, check the pinned plan in the interpreter and
recompute the report. Triton has no macOS wheel, so `check` runs on a Linux
host:

```bash
ai-journey-triton-flash model
ai-journey-triton-flash check \
  --config config/day-81-triton-flash.json \
  --output /tmp/day-81-triton-flash.json
ai-journey-triton-flash verify \
  --report /tmp/day-81-triton-flash.json \
  --config config/day-81-triton-flash.json
```

These commands run the Metal lab on a Mac and recompute its report on any
host. The guide gives the command that writes the gpu-ceilings report:

```bash
ai-journey-metal-flash run \
  --config config/day-81-metal-flash.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-81-metal-flash.json
ai-journey-metal-flash verify \
  --report /tmp/day-81-metal-flash.json \
  --config config/day-81-metal-flash.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

The memory model counts the float32 bytes of one head. Naive attention holds
Q, K, V and O, and also S and P of N x N values. Flash attention holds Q, K,
V and O, and only `m` and `l` of N values. Flash traffic reads K and V once
for each query block of 128 rows. This table comes from the model:

| N | d | Naive MiB | Flash MiB | Memory ratio | Traffic ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 2.50 | 0.50 | 4.96 | 3.59 |
| 1024 | 64 | 9.00 | 1.01 | 8.93 | 3.77 |
| 2048 | 64 | 34.00 | 2.02 | 16.87 | 3.88 |
| 4096 | 64 | 132.00 | 4.03 | 32.74 | 3.94 |
| 8192 | 64 | 520.00 | 8.06 | 64.50 | 3.97 |
| 512 | 128 | 3.00 | 1.00 | 2.99 | 2.00 |
| 1024 | 128 | 10.00 | 2.01 | 4.98 | 2.00 |
| 2048 | 128 | 36.00 | 4.02 | 8.96 | 2.00 |
| 4096 | 128 | 136.00 | 8.03 | 16.93 | 2.00 |
| 8192 | 128 | 528.00 | 16.06 | 32.87 | 2.00 |

This model is not a measured GPU footprint. The pinned Triton plan holds 6
cases, and each case runs with 4 configs and 2 input families. Thus a check
holds 48 runs. On 2026-12-06, CI run 47670874153 on commit `09ad4e7d`
checked the pinned plan in the interpreter.

On the development host, one run of the pinned Metal config gave these times.
Each point holds 32768 tokens with a head dimension of 64. Each time is the
median time of one call in milliseconds, with the IQR in parentheses. A ratio
divides the median time of the base side by the median time of the first
side.

| Shape | Mode | N0 ms | F1 ms | PyTorch ms | F1 over N0 | F1 over PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| 64 x 512 | full | 14.28 (0.29) | 4.62 (0.23) | 1.84 (0.32) | 3.09 | 0.40 |
| 64 x 512 | causal | 7.42 (0.31) | 2.52 (0.28) | 0.98 (0.11) | 2.95 | 0.39 |
| 32 x 1024 | full | 29.25 (0.72) | 8.92 (0.40) | 3.30 (0.31) | 3.28 | 0.37 |
| 32 x 1024 | causal | 14.37 (0.24) | 4.95 (0.26) | 1.75 (0.23) | 2.90 | 0.35 |
| 16 x 2048 | full | 61.48 (1.61) | 17.78 (0.30) | 6.10 (0.47) | 3.46 | 0.34 |
| 16 x 2048 | causal | 29.00 (0.50) | 9.36 (0.22) | 3.12 (0.19) | 3.10 | 0.33 |
| 8 x 4096 | full | 134.68 (4.23) | 35.36 (1.07) | 12.44 (0.53) | 3.81 | 0.35 |
| 8 x 4096 | causal | 60.90 (4.08) | 18.71 (1.93) | 6.37 (0.71) | 3.26 | 0.34 |
| 4 x 8192 | full | 285.65 (15.42) | 77.50 (6.75) | 26.12 (6.01) | 3.69 | 0.34 |
| 4 x 8192 | causal | 135.89 (3.35) | 38.65 (1.54) | 14.09 (1.42) | 3.52 | 0.36 |

The predictions held at 30 of 30 step results. F1 was faster than N0 at all
10 points, and slower than the PyTorch call at all 10 points. F1 ran at
about 0.2 of the FMA ceiling of 4665.5 GFLOP/s from a fresh Day 74 run.

The same run measured the memory of each side alone, in MiB. "Allocated" is
the growth of the live tensor count. "Driver peak" is the largest polled
driver count during the call, less the count before the side allocated:

| Shape | N0 allocated | N0 driver peak | F1 allocated | F1 driver peak | PyTorch allocated | PyTorch driver peak |
| --- | --- | --- | --- | --- | --- | --- |
| 64 x 512 | 96.3 | 1064.0 | 32.0 | 40.0 | 24.0 | 32.0 |
| 32 x 1024 | 160.3 | 1064.0 | 32.0 | 40.0 | 24.0 | 32.0 |
| 16 x 2048 | 288.3 | 1064.0 | 32.0 | 40.0 | 24.0 | 32.0 |
| 8 x 4096 | 544.3 | 552.0 | 32.0 | 40.0 | 24.0 | 32.0 |
| 4 x 8192 | 1056.3 | 1064.0 | 32.0 | 40.0 | 24.0 | 32.0 |

The driver count grows in heaps of about 1 GiB. For the PyTorch call, no
counter showed an N x N buffer. This result does not prove that no such
buffer existed, because the polls cannot see a buffer that lived between two
polls.

The Day 81 report recorded load averages of 8.87, 8.36 and 11.07 before the
run. It recorded 11.94, 9.21 and 11.24 after the run. All values in the two
Metal tables come from host-specific Apple GPU (Metal) measurements on one
shared host. They are not portable figures.

The commands exit 0 on success and 1 when a report fails verification. They
exit 2 for usage errors, unreadable or invalid inputs, or a refused output.
Code 2 also marks a run or a check that broke a rule. Code 3 means that the
host cannot run the Triton CPU interpreter, or that it cannot run Metal
kernels through PyTorch.

Evidence boundary: the Triton kernel runs only in the Triton CPU interpreter.
No GPU compiled or ran the Triton text, and the lab reports no Triton time.
The Triton memory table is a model. The Metal times and memory readings come
from one Apple GPU through Metal on one host. The labs used no NVIDIA GPU and
ran no CUDA kernel. The labs read no hardware counter.

CI job `triton-flash-contracts` runs the Triton tests in the CPU interpreter
on Linux with triton 3.9.0 and fails on a skipped test. It then runs the
installed `check` on the pinned plan and verifies the report. CI job
`metal-flash-contracts` runs the Metal tests on Linux with CPU torch. It
requires the installed `run` command to exit 3 and write no report, and it
verifies the recorded report. CI run 47670874153 on commit `09ad4e7d`
passed both jobs on 2026-12-06. See the
[Triton flash attention lab guide](docs/triton-flash-attention-lab.md) and
the [Metal flash attention lab guide](docs/metal-flash-attention-lab.md).

## Compile for Tensor Cores in CI and time the Apple GPU matrix path

The Day 82 labs have two parts. The first part pins one Triton matmul text
with four variants: fp32 with IEEE math, fp32 with TF32, fp16 and bf16. A
Linux CI job compiles each variant offline for the declared targets sm_80
and sm_90. The lab reads the PTX and the TTGIR of each compile and checks
its instruction classes. It also models the fp32, tf32 and bf16 times on
A100 and H100 from declared datasheet inputs. The second part times a matmul
with and without the `simdgroup_matrix` path on the Apple GPU of a Mac. Two
commands do this work:

- `ai-journey-triton-tc` prints the speedup model and verifies a sealed
  report. Only its `compile` command needs triton. Triton has no macOS
  wheel, so `compile` runs only on a Linux host.
- `ai-journey-metal-tc` checks the scalar kernel S1 and the matrix-path
  kernels M1, M2 and M3 against a float64 reference. It times them and
  `torch.matmul` in float32, float16 and bfloat16 on the Apple GPU.

These commands print the model, compile the pinned text and recompute each
report:

```bash
ai-journey-triton-tc model \
  --config config/day-82-triton-tc.json \
  --output /tmp/day-82-model.json
ai-journey-triton-tc verify \
  --report /tmp/day-82-model.json \
  --config config/day-82-triton-tc.json
ai-journey-triton-tc compile \
  --config config/day-82-triton-tc.json \
  --output /tmp/day-82-compile.json \
  --dump /tmp/day-82-dump
ai-journey-triton-tc verify \
  --report /tmp/day-82-compile.json \
  --config config/day-82-triton-tc.json \
  --dump /tmp/day-82-dump
```

The model uses the listed dense peaks and the memory bandwidth of each
device. A square N x N x N matmul does 2 N^3 FLOPs. It moves at least one
read of A and B and one float32 write of C. The time of a path is the larger
of its compute time and its memory time. This table comes from the model,
and its times are in microseconds:

| Device | N | fp32 us | tf32 us | bf16 us | Memory-bound paths | fp32 : tf32 : bf16 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| A100 | 512 | 13.766 | 1.721 | 1.029 | fp16, bf16 | 13.38 : 1.67 : 1 |
| A100 | 1024 | 110.127 | 13.766 | 6.883 | none | 16.00 : 2.00 : 1 |
| A100 | 2048 | 881.019 | 110.127 | 55.064 | none | 16.00 : 2.00 : 1 |
| A100 | 4096 | 7048.151 | 881.019 | 440.509 | none | 16.00 : 2.00 : 1 |
| A100 | 8192 | 56385.212 | 7048.151 | 3524.076 | none | 16.00 : 2.00 : 1 |
| H100 | 512 | 4.006 | 0.939 | 0.626 | tf32, fp16, bf16 | 6.40 : 1.50 : 1 |
| H100 | 1024 | 32.052 | 4.343 | 2.504 | fp16, bf16 | 12.80 : 1.73 : 1 |
| H100 | 2048 | 256.416 | 34.742 | 17.362 | none | 14.77 : 2.00 : 1 |
| H100 | 4096 | 2051.328 | 277.935 | 138.897 | none | 14.77 : 2.00 : 1 |
| H100 | 8192 | 16410.621 | 2223.482 | 1111.179 | none | 14.77 : 2.00 : 1 |

Per clock, the Tensor Cores of one SM do 16 times more bf16 FMAs than its
FMA lanes do FP32 FMAs. They do 8 times more TF32 FMAs. So a compute-bound
matmul has the time ratio 16 : 2 : 1 when all paths run at one clock. A100
shows that ratio from N = 1024. The listed H100 peaks imply about 1983 MHz
for FP32 and about 1830 MHz for the Tensor Cores. So H100 gives
14.77 : 2.00 : 1 at large N. At small N, the 16-bit paths are memory-bound,
and the ratio falls. This table is a model, not a measurement.

These commands run the Metal lab on a Mac and recompute its report on any
host. The guide gives the command that writes the gpu-ceilings report:

```bash
ai-journey-metal-tc run \
  --config config/day-82-metal-tc.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-82-metal-tc.json
ai-journey-metal-tc verify \
  --report /tmp/day-82-metal-tc.json \
  --config config/day-82-metal-tc.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

On the development host, one run of the pinned Metal config gave these
times. S1 uses scalar `fma` with float32 inputs. M1, M2 and M3 use the
matrix path with float32, half and bfloat inputs on the same tiles. Each
time is the median time of one call in milliseconds, with the IQR in
parentheses:

| Side | 512 | 1024 | 2048 | 4096 |
| --- | --- | --- | --- | --- |
| S1 | 0.212 (0.004) | 1.504 (0.007) | 12.199 (0.412) | 98.171 (1.306) |
| M1 | 0.147 (0.004) | 1.040 (0.010) | 8.681 (0.077) | 78.656 (2.130) |
| M2 | 0.147 (0.007) | 1.002 (0.005) | 10.129 (0.094) | 95.811 (2.719) |
| M3 | 0.145 (0.006) | 1.003 (0.017) | 10.030 (0.122) | 95.502 (1.466) |
| PyTorch float32 | 0.100 (0.014) | 0.585 (0.009) | 4.431 (0.077) | 34.036 (1.089) |
| PyTorch float16 | 0.088 (0.008) | 0.535 (0.013) | 4.059 (0.050) | 30.399 (1.013) |
| PyTorch bfloat16 | 0.089 (0.008) | 0.533 (0.009) | 4.025 (0.082) | 30.019 (0.341) |

M1 over S1 is 1.44, 1.45, 1.41 and 1.25. M3 over S1 is the pair of the
hands-on task: bfloat with the matrix path over float32 without it. Its
ratios are 1.46, 1.50, 1.22 and 1.03. M3 over M1 is 1.04 or less at each
size, so the gain comes from the matrix path, not from bfloat. The float16
and bfloat16 PyTorch calls ran 1.09 to 1.14 times as fast as the float32
call. The predictions held at 31 of 36 step results. These bf16 over fp32
ratios are not Tensor Core ratios, because Apple GPUs have no NVIDIA Tensor
Cores.

The FMA ceiling is 4665.5 GFLOP/s, and the bandwidth ceiling is 107.71 GB/s.
Both come from a fresh Day 74 run on this host. The Day 82 report recorded
load averages of 7.09, 5.19 and 5.35 before the run. It recorded 5.86, 5.02
and 5.29 after the run. All values in the Metal table come from
host-specific Apple GPU (Metal) measurements on one shared host. They are
not portable figures.

The commands exit 0 on success and 1 when a report fails verification. The
`compile` command also exits 1 when a compile breaks the instruction-class
rule, and it still writes the report. The commands exit 2 for usage errors,
unreadable or invalid inputs, or a refused output. Code 2 also marks a Metal
run that failed a check. Code 3 means that the host cannot compile with
triton, or that it cannot run Metal kernels through PyTorch.

Evidence boundary: the Triton instruction classes come only from the Linux
CI compile and its artifact. CI run 47670874153 on commit `09ad4e7d` passed
that job on 2026-12-06. This section still states no Day 82 instruction
count. Triton compiles offline for the declared
targets, and nothing runs a PTX text or a cubin. The speedup model uses
declared datasheet inputs, and it is not a measurement. The Metal numbers
come from one Apple GPU through Metal on one host. The labs used no NVIDIA
GPU and ran no CUDA kernel. The labs read no hardware counter.

CI job `triton-tc-contracts` runs the Day 82 Triton tests on Linux with
triton 3.9.0 and fails on a skipped test. It sets `TRITON_TC_DUMP_DIR`, runs
the installed `compile` with a dump, verifies the report against the dump
and keeps the dump as an artifact. CI job `metal-tc-contracts` runs the
Metal tests on Linux with CPU torch. It requires the installed `run` command
to exit 3 and write no report, and it verifies the recorded report. CI run
47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06. Ajay must
still watch Lectures 23 and 15, read
the first CI dump and measure an fp32 and bf16 ratio on an NVIDIA GPU. See
the [Tensor Core lab guide](docs/triton-tensor-core-lab.md) and the
[Metal matrix lab guide](docs/metal-matrix-precision-lab.md).

## Simulate ring and tree all-reduce and time gloo on one CPU

The Day 83 labs have two parts. The first part simulates three all-reduce
algorithms on NumPy buffers, step by step: the ring, the binary tree and the
double binary tree. The trees follow `ncclGetBtree` and `ncclGetDtree` of
NCCL `src/graph/trees.cc`, and the lab builds them over all ranks. NCCL
`tuning.cc` prices its tree as a chain inside each node and a tree between
nodes, so the one-node tree rows are not an NCCL tree. The lab
checks every rank against `numpy.sum` and predicts the time from declared
NVLink, NVSwitch and InfiniBand inputs. The second part times float32 sum
all-reduces with `torch.distributed` and gloo between local processes on
the CPU of one host. Two commands do this work:

- `ai-journey-collective` prints each step of one schedule, prints the
  declared model and verifies a sealed report. It needs NumPy only.
- `ai-journey-gloo` runs the declared gloo sweep and verifies its report.
  Only its `run` command needs torch.

These commands simulate one ring, print the model, build the sealed report
and recompute it:

```bash
ai-journey-collective simulate --algorithm ring --ranks 4 --elements 10
ai-journey-collective model \
  --config config/day-83-collective-model.json \
  --output /tmp/day-83-collective-model.json
ai-journey-collective verify \
  --report /tmp/day-83-collective-model.json \
  --config config/day-83-collective-model.json
```

In the step model, one step takes `alpha + beta x B`. B is the largest byte
count that one rank sends or receives in the step. For n ranks, the ring
takes 2(n - 1) steps, and each tree takes 2 ceil(log2 n) steps. The tests
hold these step counts and the closed forms of the critical path bytes equal
to the counts of the simulator.

One node of 8 GPUs gets the NVLink latency of 0.6 us. Its beta is one over
the NVLink rate of one GPU in one direction. Two to 16 nodes get the network
latency of 2.7 us. Their beta is one over the smaller of the NVLink rate and
the network rate of a node. The config names a source for each input.

This is part of the predicted table. The times are in microseconds, and
busbw is in GB/s, with 1 GB = 10^9 bytes:

| System | Nodes | Ranks | Bytes | Ring time | Ring busbw | Double tree time | Double tree busbw | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| a100-nvswitch-hdr | 1 | 8 | 1024 | 8.4 | 0.2 | 3.6 | 0.5 | double_tree |
| a100-nvswitch-hdr | 1 | 8 | 1048576 | 14.5 | 126.4 | 21.1 | 87.1 | ring |
| a100-nvswitch-hdr | 1 | 8 | 1073741824 | 6271.9 | 299.6 | 17899.3 | 105.0 | ring |
| a100-nvswitch-hdr | 16 | 128 | 1024 | 685.8 | 0.0 | 37.9 | 0.1 | double_tree |
| a100-nvswitch-hdr | 16 | 128 | 1048576 | 696.2 | 3.0 | 106.0 | 19.6 | double_tree |
| a100-nvswitch-hdr | 16 | 128 | 1073741824 | 11339.3 | 187.9 | 69831.0 | 30.5 | ring |
| h100-nvswitch-ndr | 1 | 8 | 1024 | 8.4 | 0.2 | 3.6 | 0.5 | double_tree |
| h100-nvswitch-ndr | 1 | 8 | 1048576 | 12.5 | 147.1 | 15.3 | 120.3 | ring |
| h100-nvswitch-ndr | 1 | 8 | 1073741824 | 4184.1 | 449.1 | 11934.1 | 157.5 | ring |
| h100-nvswitch-ndr | 16 | 128 | 1024 | 685.8 | 0.0 | 37.8 | 0.1 | double_tree |
| h100-nvswitch-ndr | 16 | 128 | 1048576 | 691.0 | 3.0 | 71.9 | 28.9 | double_tree |
| h100-nvswitch-ndr | 16 | 128 | 1073741824 | 6012.6 | 354.4 | 34934.4 | 61.0 | ring |

In this model, the double tree is faster at 1 KiB for every placement, and
the ring is faster at 1 GiB for every placement. For one A100 node at 1 GiB,
the ring shows 299.6 GB/s, near the 300 GB/s of NVLink. For 16 A100 nodes,
the ring shows 187.9 GB/s against the 200 GB/s of the eight HDR ports. For
one A100 node, the double tree takes less time than the ring below 443,077
bytes. This table is a model of declared inputs, not a measurement.

These commands run the gloo lab on this host and recompute its report on any
host with NumPy:

```bash
ai-journey-gloo run \
  --config config/day-83-gloo-allreduce.json \
  --output /tmp/day-83-gloo-allreduce.json
ai-journey-gloo verify \
  --report /tmp/day-83-gloo-allreduce.json \
  --config config/day-83-gloo-allreduce.json
```

The sweep follows `all_reduce_perf -b 1K -e 64M -f 4 -d float -o sum -w 5
-n 20` of nccl-tests in its sizes, type, operation and iterations. It uses
worlds of 2, 4 and 8 ranks. Each rank waits at an untimed barrier and then
times `dist.all_reduce` alone. The time of one iteration is the largest time
over the ranks, and the lab checks every result against the exact sum.

The pinned run started at 10:28:39 IST on 2026-11-27, under the timing lock
of the shared host. The `uptime` command printed load averages of 6.68, 6.37
and 5.94 before the run, and 8.32, 6.74 and 6.08 after it. Other jobs on the
host caused this load. Each cell gives the median time of one all-reduce in
microseconds, with the IQR in parentheses, or busbw in GB/s:

| Size | 2 ranks, median (IQR) | 2 ranks, busbw | 4 ranks, median (IQR) | 4 ranks, busbw | 8 ranks, median (IQR) | 8 ranks, busbw |
|---|---:|---:|---:|---:|---:|---:|
| 1 KiB | 443.9 (131.5) | 0.002 | 1704.5 (331.2) | 0.001 | 4447.6 (162.0) | 0.000 |
| 4 KiB | 427.7 (98.9) | 0.010 | 1555.3 (319.5) | 0.004 | 4840.5 (129.5) | 0.001 |
| 16 KiB | 291.7 (24.6) | 0.056 | 1115.8 (341.6) | 0.022 | 5047.0 (605.3) | 0.006 |
| 64 KiB | 293.5 (10.8) | 0.223 | 1328.5 (344.1) | 0.074 | 5038.4 (175.7) | 0.023 |
| 256 KiB | 314.4 (6.3) | 0.834 | 1543.2 (652.1) | 0.255 | 5348.5 (221.7) | 0.086 |
| 1 MiB | 451.9 (24.1) | 2.321 | 2059.0 (576.8) | 0.764 | 5533.1 (472.8) | 0.332 |
| 4 MiB | 1259.5 (83.4) | 3.330 | 3633.0 (824.1) | 1.732 | 8814.9 (869.9) | 0.833 |
| 16 MiB | 7520.5 (1812.2) | 2.231 | 22145.3 (4426.5) | 1.136 | 31897.2 (1888.2) | 0.920 |
| 64 MiB | 24151.2 (9022.8) | 2.779 | 60582.7 (15825.2) | 1.662 | 130202.8 (15106.9) | 0.902 |

At 64 MiB, busbw fell from 2.779 GB/s at 2 ranks to 0.902 GB/s at 8 ranks.
On equal links, the bus factor would keep busbw level. The fit of
`median = a + b*S` gives a = 292.5 us and 1/b = 3.593 GB/s at 2 ranks. The
ring formula with the alpha and B of that fit predicts no world within the
declared tolerance of 0.25. The 2-rank world fails too, because its own
line misses by 34%. The guide gives the load averages of each world.

The collective commands exit 0 on success and 1 when a simulated run or a
report fails its check. They exit 2 for usage errors, unreadable or invalid
inputs, or a refused output. No collective command needs NCCL, a GPU or a
network, so they never exit 3.

The gloo commands exit 0 on success and 1 when a report fails verification.
They exit 2 for the same input errors and for a run that failed. They exit
3 when the host cannot run `torch.distributed` with gloo, and 130 after a
SIGINT.

Evidence boundary: the collective lab times nothing, and its table is a
model. The config declares the NVLink, NVSwitch and InfiniBand values as
model inputs, with a source for each. The gloo numbers come from local CPU
processes on one shared host, over the loopback interface, at the stated
load averages. They are host-specific CPU measurements, not portable
figures. The labs used no NCCL, no GPU, no NVLink, no NVSwitch and no
InfiniBand, and they ran on one host only.

CI job `collective-model-contracts` runs the collective tests with NumPy and
without torch. It simulates two schedules, builds the report of the pinned
config, requires its digest and verifies it. CI job
`gloo-allreduce-contracts` runs the gloo tests on Linux with CPU-only torch.
It runs one tiny 2-rank gloo sweep for correctness only, and it verifies the
recorded report. CI run 47670874153 on commit `09ad4e7d` passed both jobs on
2026-12-06.

Ajay must still watch GPU MODE Lecture 17 and the NCCL talk. Ajay must still
run nccl-tests on a rented multi-GPU host and compare its busbw with this
model. See the [collective model guide](docs/collective-allreduce-lab.md)
and the [gloo all-reduce guide](docs/gloo-allreduce-lab.md).

## Check DDP gradient buckets and model ZeRO memory on one CPU

The Day 84 labs have two parts. The first part simulates how
`DistributedDataParallel` in torch 2.15.0 puts gradients into buckets. It
checks the simulator against real DDP on 2 gloo ranks, and it times DDP with
CPU processes and the gloo backend on one host. The second part models the
bytes of model states that one rank holds under DDP and ZeRO stages 1, 2 and
3. It also simulates how FSDP shards a toy model, and it checks the shards
against torch FSDP in CPU processes with gloo. Two commands do this work:

- `ai-journey-ddp-bucket` prints simulated bucket layouts, runs the check
  and the scaling sweep, and verifies a sealed report. Only its `run`
  command needs torch.
- `ai-journey-fsdp` prints the memory and volume model, runs the sharding
  check, and verifies a sealed report. Only its `shard` command needs
  torch.

These commands print the buckets of one check model, run the bucketing lab
on this host and recompute its report on the CPU:

```bash
ai-journey-ddp-bucket simulate \
  --config config/day-84-ddp-bucketing.json --model mlp
ai-journey-ddp-bucket run \
  --config config/day-84-ddp-bucketing.json \
  --output /tmp/day-84-ddp-bucketing.json
ai-journey-ddp-bucket verify \
  --report /tmp/day-84-ddp-bucketing.json \
  --config config/day-84-ddp-bucketing.json
```

The check wraps 3 models in DDP on 2 gloo ranks. It uses the default cap and
caps of 1, 5, 25 and 100 MiB, each with `find_unused_parameters` false and
true. All 30 cases matched the simulator exactly. The simulator predicts
from the recorded parameter list and ready order, and it never sees the
buckets first. For the GPT-2 model, autograd makes each LayerNorm weight
ready before its bias, so the ready order is not the reverse of
registration. For the GPT-2 model of the sweep, the default gives a first
bucket of 2363904 bytes. A 2.25 MiB weight closed that 1 MiB bucket. An
explicit cap of 25 MiB gives a first bucket of 26617344 bytes.

The sweep model is a GPT-2 with 7209216 parameters, so each step all-reduces
28836864 bytes of float32 gradients. The pinned run used the pinned config
on 2026-11-28 from 13:45 to 13:48 IST, under the shared timing lock. The
`uptime` command printed load averages of 9.78, 10.28 and 10.81 before the
run and 8.92, 9.87 and 10.53 after it. Other jobs used the CPU. Around the 9
starts of the ranks, the 1-minute load average stayed between 8.92 and
10.90. The report digest is `55202a51`.

Each T cell gives the nearest-rank median step time in milliseconds over the
36 steps of a point, with the IQR in parentheses. A step lasts until its
slowest rank ends. Strong scaling keeps a global batch of 16 rows, and its
efficiency is T1 / (n x Tn):

| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 | 79.43 (5.05) | 76.45 (6.40) | 93.79 (13.02) | 0.520 | 0.212 |
| 5 | 5 | 79.71 (5.38) | 77.42 (4.05) | 87.38 (7.57) | 0.515 | 0.228 |
| 25 | 2 | 77.79 (5.09) | 91.95 (5.61) | 98.91 (5.58) | 0.423 | 0.197 |
| 100 | 1 | 78.58 (4.39) | 93.72 (6.14) | 102.73 (11.88) | 0.419 | 0.191 |

Weak scaling keeps 4 rows on each rank, and its efficiency is T1 / Tn:

| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 | 28.70 (2.96) | 54.71 (6.75) | 92.78 (8.19) | 0.525 | 0.309 |
| 5 | 5 | 28.30 (2.77) | 57.20 (6.72) | 86.11 (7.73) | 0.495 | 0.329 |
| 25 | 2 | 28.10 (2.29) | 67.95 (4.93) | 97.56 (6.10) | 0.414 | 0.288 |
| 100 | 1 | 28.51 (2.70) | 71.33 (6.36) | 97.84 (9.52) | 0.400 | 0.291 |

With a 1 MiB cap, T2 is 76.45 ms against a T1 of 79.43 ms, so the speedup is
1.04. With a 25 MiB or a 100 MiB cap, two ranks were slower than one rank.
With a 1 MiB cap on 4 ranks, the efficiency is 0.212, and 1 / 0.212 is 4.72.
That is 2.84 for compute and 1.88 for communication. The measured causes are
core contention between the ranks, slow ranks, small batches and
communication that the backward pass hides only in part. On 4 ranks with a 1
MiB cap, 37.39 ms of communication stayed exposed. The 13 bucket all-reduces
alone took 42.34 ms. A loaded host makes these scaling numbers worse and
noisier.

The correctness check trains DDP and one process on the same global batch
for 4 SGD steps. The largest parameter difference was 2.38e-07 on 1 rank,
1.79e-07 on 2 ranks and 2.38e-07 on 4 ranks. The declared bound is 1e-05.

These commands print the memory model, write its report, shard the toy model
with torch and run `verify` on each report:

```bash
ai-journey-fsdp model --config config/day-84-fsdp-model.json --output /tmp/fsdp-day84/model.json
ai-journey-fsdp verify --report /tmp/fsdp-day84/model.json --config config/day-84-fsdp-model.json
ai-journey-fsdp shard --config config/day-84-fsdp-model.json --output /tmp/fsdp-day84/shard.json
ai-journey-fsdp verify --report /tmp/fsdp-day84/shard.json --config config/day-84-fsdp-model.json
```

Section 3.1 of the ZeRO paper (arXiv:1910.02054) gives the bytes for
mixed-precision training with Adam. Each parameter has 2 bytes of fp16
parameters, 2 bytes of fp16 gradients and 12 bytes of fp32 optimizer states.
The total is 16 bytes for each parameter. The config declares each count as
a model input, with its section and the words of the paper. DDP holds 16 Psi
bytes on one rank. ZeRO-1 holds 4 Psi + 12 Psi / N, ZeRO-2 holds 2 Psi + 14
Psi / N and ZeRO-3 holds 16 Psi / N. Psi is the parameter count, and N is
the world size.

This is part of the model table. Each cell gives the model-state bytes of
one rank in GB, with 1 GB = 10^9 bytes. The model pads the flat parameter to
a multiple of N, as FSDP does:

| Parameters | World size | DDP | ZeRO-1 | ZeRO-2 | ZeRO-3 |
|---|---:|---:|---:|---:|---:|
| 125M | 8 | 2.000 | 0.688 | 0.469 | 0.250 |
| 125M | 64 | 2.000 | 0.523 | 0.277 | 0.031 |
| 1.3B | 8 | 20.800 | 7.150 | 4.875 | 2.600 |
| 1.3B | 64 | 20.800 | 5.444 | 2.884 | 0.325 |
| 7B | 8 | 112.000 | 38.500 | 26.250 | 14.000 |
| 7B | 64 | 112.000 | 29.312 | 15.531 | 1.750 |
| 70B | 8 | 1120.000 | 385.000 | 262.500 | 140.000 |
| 70B | 64 | 1120.000 | 293.125 | 155.312 | 17.500 |

This table is a model of declared inputs, not a measurement. It holds model
states only. It does not include activations, temporary buffers,
fragmentation or the CUDA context. The model gives the 4 values of Figure 1
and the 54 values of Table 1 of the paper. Each printed value is within one
unit of its last printed digit of the model value. ZeRO-3 sends 1.5 times
the ring volume of DDP for each step at every world size.

The Day 85 hands-on task asks for the memory budget of a 7B model with Adam.
The 7B rows of this Day 84 table cover that task for model states. With DDP,
each rank holds 112 GB. On 8 ranks, ZeRO stages 1, 2 and 3 hold 38.5, 26.25
and 14 GB on each rank. The Day 85 talks are still pending.

The sharding check ran on 2026-11-28 at 14:36 IST with torch 2.15.0 in CPU
processes with gloo. All 54 rank records matched the simulation: 12 at world
size 2, 18 at world size 3 and 24 at world size 4. The load averages were
8.15, 8.97 and 8.97 before the run and 9.42, 9.20 and 9.05 after it. The run
measured no time and no memory size. The report digest is `a6bb20bc`.

The bucketing commands exit 0 on success and 1 when the verifier rejects a
report. They exit 2 for usage errors, invalid inputs and refused outputs.
They also exit 2 for a run that failed a check, a rank or the deadline. They
exit 3 when the host cannot run the lab. Then `run` writes nothing.

The FSDP commands exit 0 on success. They exit 1 when the verifier rejects a
report, the paper check fails or a rank does not match the simulation. They
exit 2 for the same input errors and for a failed worker. They exit 3 when
the host cannot run torch FSDP on CPU with gloo. Then `shard` writes
nothing.

Evidence boundary: the bucketing times come from local CPU processes with
gloo on one shared host, at the stated load averages. They are host-specific
CPU measurements, not portable figures, and they do not predict GPU, NCCL,
multi-node or production DDP performance. The ZeRO bytes are a model of the
declared inputs of the paper. The sharding check shows the layout of the
shards only. The labs used no GPU, no CUDA and no NCCL, and they ran on one
host only.

CI job `distributed-cpu-lab` runs the bucketing tests on Linux with CPU-only
torch. The earlier DDP lab tests run in the same job. Its timeout is now 25
minutes. CI job `fsdp-model-contracts` runs the FSDP tests on Linux with
CPU-only torch. It fails on a skip that it does not explain. Then it runs
the installed `model`, `shard` and `verify` commands. CI run 47670874153 on
commit `09ad4e7d` passed both jobs with these tests on 2026-12-06.

Ajay must still watch the talk "PyTorch Distributed: Towards Large Scale
Training". Ajay must still watch the Sharcnet talk "Too Big to Train: Large
model training in PyTorch with Fully Sharded Data Parallel". Ajay must still
train a model with DDP on 2 GPUs with NCCL, measure the scaling efficiency
and explain why it is not 2x. See the [bucketing
guide](docs/ddp-gradient-bucketing-lab.md) and the [FSDP sharding
guide](docs/fsdp-sharding-lab.md).

## Page the KV cache and time paged attention on the Apple GPU

The Day 86 labs have two parts. The first part replays the paged KV block
manager of the PagedAttention paper on the CPU. It runs requests
first-come-first-serve (FCFS) with preemption on a declared OPT-13B pool. It
also models the KV waste of contiguous chunks and of blocks from declared
inputs. The second part times a paged and a contiguous float32 decode
attention kernel on the Apple GPU of a Mac, beside
`torch.nn.functional.scaled_dot_product_attention`. Two commands do this
work:

- `ai-journey-paged-kv` replays figures 6 to 9 of the paper, runs one length
  set, prints the waste model and verifies a sealed report. It needs no
  NumPy, no torch and no GPU.
- `ai-journey-metal-paged` checks the paged kernel P1 at block sizes 8, 16
  and 32 and the contiguous kernel C1 against a float64 reference. It times
  them and the PyTorch call on the Apple GPU, and it measures the KV memory
  of each side. Only its `run` command needs torch.

These commands replay Figure 6, run one length set, and build and recompute
the sealed report:

```bash
ai-journey-paged-kv simulate --example figure-6
ai-journey-paged-kv simulate --set sharegpt-synthetic \
  --requests 96 --mode swap --config config/day-86-paged-kv.json
ai-journey-paged-kv waste \
  --config config/day-86-paged-kv.json --output /tmp/day-86-paged-kv.json
ai-journey-paged-kv verify \
  --report /tmp/day-86-paged-kv.json --config config/day-86-paged-kv.json
```

One OPT-13B token takes 2 x 40 layers x 40 heads x 128 x 2 bytes = 819,200
bytes of KV cache. The declared KV budget of 12 GiB holds 15,728 token
slots. The model gives this batch and these shares of the budget, in
percent, for the mean lengths of Figure 11. This table is a model of
declared inputs, not a measurement:

| Length set | Scheme | Batch | Used | Reserved | Internal | External | Free |
|---|---|---|---|---|---|---|---|
| sharegpt-mean | contiguous-2048 | 7 | 14.69 | 7.52 | 68.94 | 8.85 | 0.00 |
| sharegpt-mean | paged-16 | 30 | 62.94 | 1.42 | 0.02 | 0.00 | 35.61 |
| alpaca-mean | contiguous-2048 | 7 | 2.14 | 1.29 | 87.72 | 8.85 | 0.00 |
| alpaca-mean | paged-16 | 196 | 59.81 | 8.64 | 0.82 | 0.00 | 30.72 |
| alpaca-mean | paged-32 | 163 | 49.74 | 11.68 | 4.34 | 0.11 | 34.13 |

Contiguous chunks fit 7 requests in every set, because the budget holds 7
chunks of 2048 slots. With blocks of 16, the same budget fits 30 ShareGPT or
196 Alpaca mean requests. Only the batch of 7 matches a value of the paper by
the same arithmetic: Orca (Max) 7.00 in Figure 13. The other values of the
paper are averages over time in real traces, so the lab does not claim that
they agree.

The FCFS runs use 983 GPU blocks and 983 CPU blocks of 16 slots. All
requests arrive at step 0:

| Length set | Requests | Mode | Steps | Preemptions | Blocks moved to the CPU | Tokens recomputed | Peak CPU blocks | Filled share of allocated slots |
|---|---|---|---|---|---|---|---|---|
| sharegpt-synthetic | 96 | swap | 1177 | 75 | 1296 | 0 | 461 | 98.15% |
| sharegpt-synthetic | 96 | recompute | 1177 | 75 | 0 | 20207 | 0 | 98.15% |
| alpaca-synthetic | 512 | swap | 195 | 191 | 514 | 0 | 359 | 88.31% |
| alpaca-synthetic | 512 | recompute | 195 | 191 | 0 | 6870 | 0 | 88.31% |

A read through the block tables gives the exact tokens of all 1,216
sequences of the four runs.

These commands run the Metal lab on a Mac and recompute its report on any
host. The guide gives the command that writes the gpu-ceilings report:

```bash
ai-journey-metal-paged run \
  --config config/day-86-metal-paged.json \
  --ceilings /tmp/day-74-gpu-ceilings.json \
  --output /tmp/day-86-metal-paged.json
ai-journey-metal-paged verify \
  --report /tmp/day-86-metal-paged.json \
  --config config/day-86-metal-paged.json \
  --ceilings /tmp/day-74-gpu-ceilings.json
```

This run used the pinned config on 2026-12-01 at 17:35 IST. The Day 86
report recorded load averages of 14.76, 20.62 and 19.46 before the run. It
recorded 13.70, 20.20 and 19.33 after the run. Other jobs on the host caused
this load. The bandwidth ceiling is 105.37 GB/s, from a Day 74 run on this
host. Each value is the median time of one call in microseconds, with the
IQR in parentheses. "Calls" is the calls of one sample:

| Point (B x L, D) | Calls | P1 at 8 | P1 at 16 | P1 at 32 | C1 | PyTorch |
| --- | --- | --- | --- | --- | --- | --- |
| 1 x 2048, d 64 | 8 | 161 (73) | 168 (59) | 139 (47) | 151 (54) | 92 (44) |
| 1 x 8192, d 64 | 2 | 655 (145) | 634 (301) | 656 (415) | 540 (216) | 481 (148) |
| 8 x 2048, d 64 | 1 | 977 (480) | 828 (182) | 776 (147) | 1160 (909) | 916 (421) |
| 8 x 8192, d 64 | 1 | 3307 (614) | 3361 (548) | 3324 (807) | 3108 (605) | 3287 (933) |
| 32 x 2048, d 64 | 1 | 2595 (284) | 2812 (289) | 2783 (248) | 2719 (423) | 2808 (327) |
| 32 x 512, d 128 | 1 | 1564 (419) | 1662 (525) | 1572 (417) | 1327 (430) | 1504 (758) |

P1 at 32 tokens and C1 differ only by the block table. The verdict was
`no_clear_difference` at all 14 points, so the block table took no time that
the 1.1 rule can show. The predictions held at 33 of 51 step results.

The memory mix holds 32 sequences with 29379 tokens. Each value is in MiB,
except the token share:

| Side | KV | Live growth | Driver growth | Token slots | Token share |
| --- | --- | --- | --- | --- | --- |
| P1 at 8 | 115.19 | 116.14 | 1032.0 | 29488 | 0.996 |
| P1 at 16 | 115.81 | 116.13 | 1032.0 | 29648 | 0.991 |
| P1 at 32 | 117.00 | 118.13 | 1032.0 | 29952 | 0.981 |
| C1 | 250.88 | 252.13 | 1032.0 | 64224 | 0.457 |
| PyTorch | 250.88 | 252.12 | 1032.0 | 64224 | 0.457 |

By construction, the pools need 0.459, 0.462 and 0.466 of the contiguous KV
bytes at 8, 16 and 32 tokens. The driver counter grew by 1032 MiB for each
side, so it cannot tell the sides apart.

The paged KV commands exit 0 on success and 1 when a report fails
verification or a run reads back a wrong sequence. They exit 2 for usage
errors, unreadable or invalid inputs, or a refused output. No paged KV
command needs vLLM, a GPU or a network, so they never exit 3. The paged
attention commands exit 0 on success and 1 when a report fails
verification. They exit 2 for the same input errors and for a run that
failed a check. They exit 3 when the host cannot run Metal kernels through
PyTorch.

Evidence boundary: the paged KV lab times nothing, and its tables are a
model. The config declares each value of the paper as an input, with its
source. The block manager stores token ids, not key and value vectors. The
paged attention numbers are wall-clock timings and allocator readings of one
Apple GPU on one shared host, at the stated load averages. They are
host-specific Apple GPU (Metal) measurements, not portable figures. The labs
used no vLLM, no CUDA and no NVIDIA GPU.

CI job `paged-kv-contracts` runs the paged KV tests with NumPy and without
torch, and it fails on a skipped test. It replays Figure 8, runs one length
set, builds the report of the pinned config, requires its digest and
verifies it. CI job `metal-paged-contracts` runs the paged attention tests
on Linux with CPU-only torch. It requires the installed `run` command to exit
3 and write no report, and it verifies the recorded report. CI run
47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06.

Ajay must still read the PagedAttention paper alongside the talk. Ajay must
still watch the SOSP 2023 talk and the PyTorch talk by Woosuk Kwon. Ajay must
still install vLLM and serve a 1B model locally. See the
[paged KV guide](docs/paged-kv-cache-lab.md) and the
[paged attention guide](docs/metal-paged-attention-lab.md).

## Simulate prefix caching and load-test the local decode loop

The Day 87 labs have two parts. The first part replays automatic prefix
caching on the CPU, as the vLLM design page states it. Each full block has a
chained key, and free blocks wait in an LRU queue. The lab runs three seeded
workloads on this cache, and it models disaggregated prefill and decode from
declared A100, H100, NVLink and InfiniBand inputs. The second part
load-tests the batched KV-cache decode loop of this repository in one
process, on the CPU and on the Apple GPU. It records the TTFT, the time per
output token (TPOT) and the output tokens per second at batch sizes 1, 4 and
16. Then it divides two declared prices by those rates. Two commands do this
work:

- `ai-journey-prefix-cache` replays the example of the design page, runs the
  workloads, prints the disaggregation model and verifies a sealed report. It
  needs no torch and no GPU.
- `ai-journey-serve-load` runs the load test and verifies its report. Only
  its `run` command needs torch.

These commands replay the example, run the workloads, and build and
recompute the sealed report:

```bash
ai-journey-prefix-cache simulate
ai-journey-prefix-cache workload \
  --config config/day-87-prefix-cache.json
ai-journey-prefix-cache disaggregate \
  --config config/day-87-prefix-cache.json \
  --output /tmp/day-87-prefix-cache.json
ai-journey-prefix-cache verify \
  --report /tmp/day-87-prefix-cache.json \
  --config config/day-87-prefix-cache.json
```

The replay of the design page example uses blocks of 4 tokens and 10
blocks. It matches the 5 facts that the page states. A cache size counts KV
slots in tokens. The hit rate is hit tokens over prompt tokens. This part of
the grid uses blocks of 16 tokens:

| Workload | Block size | Cache tokens | Hit rate | Saved prefill tokens | Peak used blocks | Peak used tokens | Peak logical blocks | Evictions | Admission waits |
|---|---|---|---|---|---|---|---|---|---|
| shared-system-prompt | 16 | 4096 | 0.823 | 32336 | 143 | 2288 | 444 | 334 | 0 |
| multi-turn-chat | 16 | 4096 | 0.261 | 8528 | 250 | 4000 | 250 | 1604 | 1108 |
| multi-turn-chat | 16 | 8192 | 0.830 | 27136 | 485 | 7760 | 485 | 192 | 132 |
| multi-turn-chat | 16 | 32768 | 0.857 | 28016 | 515 | 8240 | 515 | 0 | 0 |
| few-shot | 16 | 4096 | 0.689 | 22384 | 238 | 3808 | 362 | 442 | 49 |
| few-shot | 16 | 8192 | 0.797 | 25888 | 273 | 4368 | 364 | 2 | 0 |

Every run reads the same KV stand-ins as a run with no cache. For multi-turn
chat, a hit needs the history of the previous turn to stay in the cache. At
4096 tokens, the cache evicts that history, and the hit rate falls to 0.261.

The disaggregation model compares two layouts of one decode GPU that serves
16 streams. The model uses the Day 61 lab plan of a 7B-class decoder. Each
time is in milliseconds and comes from the declared peaks, so the table is a
model, not a measurement. This part of the A100 table uses NVLink 3 in the
node and HDR InfiniBand between nodes:

| Prompt | Output | Prefill ms | Decode step ms | Colocated step ms | Interference removed ms | NVLink KV move ms | NVLink | InfiniBand KV move ms | InfiniBand share | InfiniBand | Prefill GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 32 | 47.711 | 7.936 | 24.601 | 533.297 | 0.448 | disaggregate | 5.371 | 0.338 | disaggregate | 3.01 |
| 1024 | 2048 | 47.711 | 8.973 | 8.973 | 0.000 | 0.448 | colocate | 5.371 | 0.005 | colocate | 0.04 |
| 4096 | 256 | 211.987 | 11.211 | 14.081 | 734.760 | 1.790 | disaggregate | 21.478 | 0.120 | disaggregate | 1.18 |
| 16384 | 32 | 1186.261 | 23.734 | 594.289 | 18257.781 | 7.159 | disaggregate | 85.902 | 1.810 | link-bound | 24.99 |

Over the 18 cells of both GPUs, NVLink gives 9 `disaggregate` and 9
`colocate` verdicts. InfiniBand gives 7 `disaggregate`, 2 `link-bound` and 9
`colocate` verdicts. A long output gives few new prompts per step, so their
prefill work fits in the idle compute of the memory-bound decode steps. The
disaggregated layout also uses more GPUs: up to 25 prefill GPUs for each A100
decode GPU.

These commands run the load test on this host and recompute its report on
any host with NumPy:

```bash
ai-journey-serve-load run --config config/day-87-serve-load.json --output /tmp/day-87-serve-load.json --require-mps
ai-journey-serve-load verify --report /tmp/day-87-serve-load.json --config config/day-87-serve-load.json
```

The served model is a seeded, untrained decoder of 3,454,464 parameters. The
load is 64 seeded requests in a closed loop. The pinned run started on
2026-12-04 at 02:50 IST, under the shared timing lock. The `uptime` command
printed load averages of 4.74, 4.77 and 4.39 before the run, and 4.54, 4.72
and 4.40 after it. Other jobs made that load. The run checked 48 passes with
no mismatch. All times in the next two tables are in milliseconds.

CPU, one thread. Load averages 5.18, 4.85 and 4.43 before the first timed
pass, and 4.59, 4.73 and 4.40 after the last timed pass.

| Batch size | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.285 | 1.679 | 0.574 | 0.338 | 0.420 | 0.036 | 12.297 | 17.334 | 6.934 |
| 4 | 2.078 | 2.551 | 0.597 | 0.889 | 0.996 | 0.092 | 29.194 | 41.909 | 17.379 |
| 16 | 2.929 | 20.553 | 2.166 | 1.719 | 1.953 | 0.279 | 57.232 | 89.166 | 34.850 |

MPS on the Apple GPU. Load averages 5.18, 4.85 and 4.43 before the first
timed pass, and 4.54, 4.72 and 4.40 after the last timed pass.

| Batch size | TTFT median | TTFT p90 | TTFT IQR | TPOT median | TPOT p90 | TPOT IQR | Latency median | Latency p90 | Latency IQR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.603 | 8.200 | 1.246 | 1.438 | 2.047 | 0.221 | 54.007 | 79.788 | 31.258 |
| 4 | 8.159 | 11.335 | 1.796 | 2.624 | 3.814 | 0.830 | 91.430 | 138.889 | 52.832 |
| 16 | 10.496 | 14.840 | 3.180 | 5.214 | 7.702 | 2.886 | 164.053 | 297.355 | 118.493 |

The throughput of each side comes from the median wall time of its 7 timed
passes:

| Side | Output tokens per tick | Wall median (ms) | Wall IQR (ms) | Output tokens/s | Slower and faster quarter |
|---|---|---|---|---|---|
| `cpu-batch-1` | 1.00 | 755.239 | 136.791 | 2616.4 | 2293.2 to 2726.0 |
| `cpu-batch-4` | 3.84 | 472.843 | 23.248 | 4179.0 | 4070.6 to 4275.4 |
| `cpu-batch-16` | 13.09 | 263.422 | 11.205 | 7501.3 | 7355.6 to 7675.8 |
| `mps-batch-1` | 1.00 | 3376.954 | 99.688 | 585.1 | 574.0 to 591.1 |
| `mps-batch-4` | 3.84 | 1454.513 | 175.753 | 1358.5 | 1231.2 to 1382.6 |
| `mps-batch-16` | 13.09 | 779.205 | 138.776 | 2535.9 | 2365.8 to 2837.2 |

The CPU beat MPS at each batch size in this run, by 4.47 times at batch size
1 and 2.96 times at batch size 16. With a model of this size, these numbers
show the step costs of this loop, not the peak rate of either device.

The config declares two hourly prices from the Azure Retail Prices API,
read on 2026-12-04. They are 3.673 USD for `Standard_NC24ads_A100_v4` and
0.562 USD for `Standard_D16ps_v6`, both in `eastus`. This host is not either
instance. So each row applies a declared price to the throughput of this
host. It shows the arithmetic, not the cost of a token on that instance:

| Side | Output tokens per hour | USD per million output tokens at 3.673 USD/h | USD per million output tokens at 0.562 USD/h |
|---|---|---|---|
| `cpu-batch-1` | 9,419,011 | 0.3900 | 0.0597 |
| `cpu-batch-4` | 15,044,318 | 0.2441 | 0.0374 |
| `cpu-batch-16` | 27,004,574 | 0.1360 | 0.0208 |
| `mps-batch-1` | 2,106,514 | 1.7436 | 0.2668 |
| `mps-batch-4` | 4,890,711 | 0.7510 | 0.1149 |
| `mps-batch-16` | 9,129,310 | 0.4023 | 0.0616 |

The prefix cache commands exit 0 on success and 1 when a run or a report
fails its check. They exit 2 for usage errors, unreadable or invalid inputs,
or a refused output. No prefix cache command needs vLLM, a GPU or a network,
so they never exit 3. The load-test commands exit 0 on success and 1 when a
report fails verification. They exit 2 for the same input errors. They also
exit 2 for a run that failed a token check, the reference lead, the budget or
the verification of its own report. They exit 3 when the host lacks torch, or
MPS when the run requires it, and 130 after a SIGINT.

Evidence boundary: the prefix cache lab times nothing. Its tokens are
synthetic, and its KV content is a SHA-256 stand-in, not tensors. The
disaggregation tables are a model of declared inputs. No GPU, NVLink link or
InfiniBand link ran. The load-test numbers come from one Python process on
one shared host, at the stated load averages. They are host-specific CPU and
Apple GPU (MPS) measurements, not portable figures. No HTTP server,
tokenizer, vLLM, CUDA, NVIDIA GPU or cloud instance took part.

CI job `prefix-cache-cpu` runs the Day 87 prefix cache tests with the tests
of the earlier prefix lab, on Linux with CPU-only torch. CI job
`serve-load-contracts` runs the load-test tests on Linux with CPU-only
torch. It runs one tiny CPU load test for correctness only, and it verifies
the recorded report. CI run 47670874153 on commit `09ad4e7d` passed both
jobs with the Day 87 files on 2026-12-06.

Ajay must still watch "Disaggregated Prefill and KV Cache Storage in vLLM"
and "Advanced Techniques for Maximizing vLLM Performance". Ajay must still
start a real vLLM server on a GPU instance. Ajay must still load-test it at 3
batch sizes for TTFT, tokens/sec and cost per million tokens. Ajay must still
compare a real prefix cache hit rate with this simulator. See the
[prefix cache guide](docs/prefix-cache-disaggregation-lab.md) and the
[load-test guide](docs/serve-load-test-lab.md).

## Measure speculative decoding on the local decode loop and model its gain

The Day 88 labs have two parts. The first part measures greedy speculative
decoding on the KV-cache decode loop of this repository. It runs in one
process, on the CPU and on the Apple GPU. A seeded, untrained target decoder of
3,454,464 parameters decodes plain and with two drafters. One drafter is a
seeded, untrained draft decoder of 123,840 parameters. The other drafter is
prompt lookup over n-grams, the `ngram` method of vLLM.

The second part computes the formulas of Leviathan, Kalman and Matias 2023 in
exact fractions. It proves speculative sampling exact on small vocabularies,
and it models the gain on declared A100 and H100 inputs. Two commands do this
work:

- `ai-journey-spec-decode` runs the measured lab and verifies its report.
  Only its `run` command needs torch.
- `ai-journey-spec-theory` prints the formula tables, the proofs and the
  cost model. It also builds and verifies a sealed report. It needs no torch
  and no GPU.

The two guides show the same commands in the form
`python -m ai_journey.<module>`. These commands run the measured lab on
this host and recompute its report on any host with NumPy:

```bash
ai-journey-spec-decode run --config config/day-88-spec-decode.json --output /tmp/day-88-spec-decode.json --require-mps
ai-journey-spec-decode verify --report /tmp/day-88-spec-decode.json --config config/day-88-spec-decode.json
```

The run times plain decoding and each drafter at k = 2, 4 and 8, on the CPU
and on the Apple GPU through MPS. Each output must equal the greedy output
of the target, token for token. The mix holds 16 requests. Request `i` is
repetitive when `i` is even, and distinct when `i` is odd.

The pinned run started on 2026-12-05 at 17:39 IST under the shared timing
lock. The `uptime` command printed load averages of 2.82, 3.14 and 3.06
before the run, and 2.80, 3.12 and 3.06 after it. Other jobs made that load.
The run compared the tokens of 112 passes with plain greedy decoding, with
no mismatch.

The traces of the MPS sides equal those of the CPU sides, so one table holds
both devices. A verify step is a step with one or more drafts. The mean
acceptance length counts the accepted drafts and the target token of each
verify step, as vLLM does.

| Side | Steps | Verify steps | Drafted | Accepted | Acceptance rate | Mean acceptance length | Tokens per step |
|---|---|---|---|---|---|---|---|
| `cpu-draft-model-k2` | 720 | 704 | 1392 | 1 | 0.0007 | 1.0014 | 1.0014 |
| `cpu-draft-model-k4` | 720 | 704 | 2720 | 1 | 0.0004 | 1.0014 | 1.0014 |
| `cpu-draft-model-k8` | 720 | 704 | 5184 | 1 | 0.0002 | 1.0014 | 1.0014 |
| `cpu-ngram-k2` | 603 | 327 | 623 | 118 | 0.1894 | 1.3609 | 1.1957 |
| `cpu-ngram-k4` | 592 | 315 | 1093 | 129 | 0.1180 | 1.4095 | 1.2179 |
| `cpu-ngram-k8` | 590 | 313 | 1830 | 131 | 0.0716 | 1.4185 | 1.2220 |

In the pinned run, the draft model accepted 1 of 1,392 drafts at k = 2.
Every accepted n-gram draft came from a repeat in the output of the target.
These acceptance rates say nothing about a trained draft model or about real
text.

The speedup of a side is the median decode time of plain decoding over the
median decode time of the side, on the same device. The parts come from the
median pass of each side. The draft cost and the verify cost of a step are
in plain steps. Each value comes from the pinned run, at the load averages
above:

| Side | Tokens per step | Draft cost | Verify cost | Step cost | Speedup | End-to-end speedup |
|---|---|---|---|---|---|---|
| `cpu-draft-model-k2` | 1.0014 | 0.4491 | 2.3256 | 2.7747 | 0.3609 | 0.3782 |
| `cpu-draft-model-k4` | 1.0014 | 0.8279 | 2.3690 | 3.1969 | 0.3132 | 0.3297 |
| `cpu-draft-model-k8` | 1.0014 | 1.5347 | 2.5443 | 4.0790 | 0.2455 | 0.2600 |
| `cpu-ngram-k2` | 1.1957 | 0.0112 | 1.7002 | 1.7114 | 0.6987 | 0.7166 |
| `cpu-ngram-k4` | 1.2179 | 0.0113 | 1.7132 | 1.7244 | 0.7063 | 0.7241 |
| `cpu-ngram-k8` | 1.2220 | 0.0116 | 1.7946 | 1.8062 | 0.6766 | 0.6950 |
| `mps-draft-model-k2` | 1.0014 | 0.6945 | 1.3547 | 2.0492 | 0.4887 | 0.4978 |
| `mps-draft-model-k4` | 1.0014 | 1.0117 | 1.5087 | 2.5204 | 0.3973 | 0.4102 |
| `mps-draft-model-k8` | 1.0014 | 1.6382 | 1.7716 | 3.4099 | 0.2937 | 0.3065 |
| `mps-ngram-k2` | 1.1957 | 0.0036 | 1.1893 | 1.1929 | 1.0023 | 1.0043 |
| `mps-ngram-k4` | 1.2179 | 0.0036 | 1.2500 | 1.2536 | 0.9715 | 0.9765 |
| `mps-ngram-k8` | 1.2220 | 0.0037 | 1.4369 | 1.4406 | 0.8483 | 0.8620 |

The draft model is the slowest side at each `k` on both devices. On the
CPU, a verify pass costs much more than a plain step. On MPS, the speedup of
`mps-ngram-k2` is 1.0023. That is break-even, not a gain.

A later run of the pinned config started on 2026-12-05 at 18:13 IST under
the timing lock. The `uptime` command printed load averages of 2.15, 1.98
and 2.30 before it, and 2.73, 2.29 and 2.36 after it. Its speedup of
`mps-ngram-k2` was 0.9812, and each other speedup was lower than in the
pinned run too. So no side is clearly faster than plain decoding on this
host.

These commands print the formula tables, the proofs and the cost model, and
they build and recompute the sealed report:

```bash
ai-journey-spec-theory tables --config config/day-88-spec-theory.json
ai-journey-spec-theory prove --config config/day-88-spec-theory.json
ai-journey-spec-theory cost \
  --config config/day-88-spec-theory.json \
  --output /tmp/day-88-spec-theory.json
ai-journey-spec-theory verify \
  --report /tmp/day-88-spec-theory.json \
  --config config/day-88-spec-theory.json
```

One speculative step gives `E(k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)`
tokens, from Equation (1) of the paper. With a draft cost ratio `c`, the
gain is `S(k, alpha, c) = E(k, alpha) / (k c + 1)`, from Theorem 3.8. The
best `k` and its gain `S`, written as "k / S", for each `alpha` and draft
cost ratio `c`:

| alpha | c = 0.05 | c = 0.10 | c = 0.20 | c = 0.30 | c = 0.40 | c = 0.50 |
|---|---|---|---|---|---|---|
| 0.50 | 3 / 1.630 | 2 / 1.458 | 1 / 1.250 | 1 / 1.154 | 1 / 1.071 | 0 / 1.000 |
| 0.55 | 4 / 1.759 | 3 / 1.553 | 2 / 1.323 | 1 / 1.192 | 1 / 1.107 | 1 / 1.033 |
| 0.60 | 4 / 1.921 | 3 / 1.674 | 2 / 1.400 | 1 / 1.231 | 1 / 1.143 | 1 / 1.067 |
| 0.65 | 5 / 2.113 | 3 / 1.805 | 2 / 1.480 | 2 / 1.295 | 1 / 1.179 | 1 / 1.100 |
| 0.70 | 6 / 2.353 | 4 / 1.981 | 3 / 1.583 | 2 / 1.369 | 2 / 1.217 | 1 / 1.133 |
| 0.75 | 7 / 2.666 | 5 / 2.192 | 3 / 1.709 | 2 / 1.445 | 2 / 1.285 | 1 / 1.167 |
| 0.80 | 8 / 3.092 | 6 / 2.470 | 4 / 1.868 | 3 / 1.554 | 2 / 1.356 | 2 / 1.220 |
| 0.85 | 10 / 3.701 | 7 / 2.853 | 5 / 2.076 | 4 / 1.686 | 3 / 1.448 | 2 / 1.286 |
| 0.90 | 13 / 4.674 | 10 / 3.431 | 7 / 2.373 | 5 / 1.874 | 4 / 1.575 | 3 / 1.376 |

Speculation pays in 53 of the 54 cells. The gain falls fast as `c` grows.
All 12 numbers of Table 1 of the paper reproduce at their two printed
decimals. The printed `alpha` and `c` give 9 of the 12 printed EXP values of
Table 4. In the other 3 rows, the range of the rounding reaches the printed
EXP.

All 27 cells of the seeded draws pass at `k = 2`, 4 and 8. The config
declares 8 sampling cases. In each case, the output equals `p` exactly, and
the acceptance equals `sum(min(p, q))`.

The cost model uses the Day 61 lab plan of a 7B-class target decoder and
the declared A100 and H100 inputs of Day 82. The cost tables are a model.
They are not a measurement. The column "First batch where it stops" counts
only the verdict `decode`. The column "First batch that does not fit" gives
the first batch that does not fit even without speculation.

| GPU | Context | alpha | Largest batch that pays | First batch where it stops | First compute-bound decode batch | First batch that does not fit |
|---|---|---|---|---|---|---|
| a100-sxm4-80gb | 256 | 0.6 | 128 | 256 | 256 | none |
| a100-sxm4-80gb | 256 | 0.8 | 128 | 256 | 256 | none |
| a100-sxm4-80gb | 2048 | 0.6 | 128 | none | none | 256 |
| a100-sxm4-80gb | 2048 | 0.8 | 128 | none | none | 256 |
| h100-sxm5-80gb | 256 | 0.6 | 256 | 512 | 1024 | none |
| h100-sxm5-80gb | 256 | 0.8 | 512 | 1024 | 1024 | none |
| h100-sxm5-80gb | 2048 | 0.6 | 128 | none | none | 256 |
| h100-sxm5-80gb | 2048 | 0.8 | 128 | none | none | 256 |

On the A100 at 256 tokens, speculation pays up to batch 128. On the H100 at
256 tokens, it pays up to batch 512 at `alpha = 0.8`. At 2048 tokens,
speculation pays at every batch of the grid that fits, and the KV budget
stops the batch at 256 first. Between the grid points 128 and 256, the room
for one guess ends after batch 185.

The speculative decoding commands exit 0 on success and 1 when a report
fails verification. They exit 2 for usage errors, unreadable or invalid
inputs, or a refused output. A run also exits 2 when its tokens differ from
plain greedy decoding or a trace changes. So does a run that fails the
reference lead, the budget or the verification of its own report. They exit
3 when the host lacks torch or `os.getloadavg`, or MPS when the run requires
it, and 130 after a SIGINT.

The theory commands exit 0 on success. They exit 1 when a pattern, a paper
row, a draw, a proof or a report fails. They exit 2 for usage errors,
invalid inputs or a refused output. No theory command needs vLLM, a GPU or
a network, so they never exit 3.

Evidence boundary: the measured lab ran small, seeded, untrained models in
one Python process on one shared host, at the stated load averages. Its
numbers are host-specific CPU and Apple GPU (MPS) measurements, not
portable figures. It ran no vLLM, no GPU server, no CUDA and no NVIDIA GPU.
The theory lab timed nothing. Its cost tables come from declared A100 and
H100 inputs and the stated formulas. No target model, draft model or GPU ran
for them.

CI job `spec-decode-contracts` runs the speculative decoding tests on Linux
with CPU-only torch. Its installed run of the documented command requires
MPS, so it must exit 3 there. Then one tiny CPU run tests correctness only.
The installed `verify` must accept that report and the recorded report.

CI job `spec-theory-contracts` runs the theory tests with NumPy and without
torch. It runs the installed `tables`, `prove` and `cost` commands, and it
requires the seal of the report of the pinned config. Then the installed
`verify` must accept that report. CI run 47670874153 on commit `09ad4e7d`
passed both jobs with the Day 88 files on 2026-12-06.

Ajay must still watch GPU MODE Lecture 22, "Hacker's Guide to Speculative
Decoding in vLLM", and the vLLM Office Hours session "Speculative Decoding
in vLLM". Ajay must still enable speculative decoding in a real vLLM server
and measure the latency on his own workload. See the
[speculative decoding guide](docs/speculative-decoding-lab.md) and the
[theory guide](docs/speculative-decoding-theory-lab.md).

## Model a radix prefix cache and measure prefix KV reuse on the local serving path

The Day 89 labs have two parts. The first part simulates an exact radix tree
prefix cache, as Section 3 of the SGLang paper describes RadixAttention. It
runs the Day 87 workloads on the radix cache and on the Day 87 block cache,
with the same token budget. It also runs the longest-shared-prefix-first
order of the paper against first-come, first-served order. It times
nothing.

The second part measures prefix KV reuse on the serving path of this
repository. A radix tree keyed by token ids keeps the KV tensors of computed
prefixes, and a hit prefills only the uncached suffix. It serves a seeded,
untrained decoder on the CPU and on the Apple GPU through MPS. Two commands
do this work:

- `ai-journey-radix-cache` runs the simulator and builds and verifies its
  sealed report. It needs NumPy, and it needs no torch and no GPU.
- `ai-journey-radix-serve` runs the measured lab and verifies its report.
  Only its `run` command needs torch.

The two guides show the same commands in the form
`python -m ai_journey.<module>`. These commands replay the worked example,
run the comparison and the orders, and build and recompute the sealed
report:

```bash
ai-journey-radix-cache simulate
ai-journey-radix-cache compare --config config/day-89-radix-cache.json
ai-journey-radix-cache schedule --config config/day-89-radix-cache.json --output /tmp/day-89-radix-cache.json
ai-journey-radix-cache verify --report /tmp/day-89-radix-cache.json --config config/day-89-radix-cache.json
```

The report seal of the pinned config is
`479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374`. All 36
runs of the comparison read the same stand-ins as a run with no cache. The
hit rates and the simulated seconds come from a CPU simulation with
synthetic tokens and two declared costs. They are not measurements:

- With the shared system prompt at 4096 cache tokens, the radix cache with
  the insert rule `prefill` saves 32900 prefill tokens. The block cache with
  blocks of 16 tokens saves 32336.
- In multi-turn chat at 4096 cache tokens with the rule `finish`, the
  cache-aware order raises the hit rate from 0.254 to 0.748. The longest
  wait grows from 346 to 575 steps.
- In the Theorem 3.1 batch, the cache-aware order computes 192 prefill
  tokens, the bound of the proof in Appendix A.3. Arrival order computes 408.
- In the starvation case, the cold request waits 4 steps in arrival order.
  In the cache-aware order, it waits 4n steps for n hot requests: 8, 16, 32
  and 64.

These commands run the measured lab on this host and recompute its report on
any host:

```bash
ai-journey-radix-serve run --config config/day-89-radix-serve.json --output /tmp/day-89-radix-serve.json --require-mps
ai-journey-radix-serve verify --report /tmp/day-89-radix-serve.json --config config/day-89-radix-serve.json
```

The run serves four seeded workloads in three modes: no reuse, reuse in
arrival order and reuse in longest-prefix-first order. It compares every
output with the output of a run with no reuse, token for token.

The pinned run started on 2026-12-06 at 11:01:57 IST under the shared timing
lock. The `uptime` command printed load averages of 4.28, 5.01 and 4.35
before the run, and 5.66, 5.12 and 4.48 after it. Other jobs made the load
before the run. It compared the tokens of 576 passes and 13,824 sequences
with the reference, with no mismatch. Its report seal is
`8c789203a09ae01f58adf8cd078f8526975687b9597b7020f71a26e49752a69a`.

- In `shared-system-prompt` at batch size 1, both orders hit 3,680 tokens.
- In `multi-turn-chat` at batch size 1, longest-prefix-first hits 1,304
  tokens, and arrival order hits 716.
- On the CPU with one thread, the median TTFT of `shared-system-prompt` at
  batch size 1 was 7.852 ms with no reuse. With reuse in arrival order, it
  was 2.227 ms at the same batch size. The load averages were 4.56, 4.99 and
  4.37 before the first timed pass, and 5.66, 5.12 and 4.48 after the last
  timed pass.
- On MPS, the same median TTFT was 7.152 ms with no reuse and 5.926 ms with
  reuse in arrival order. The load averages were 4.44, 4.96 and 4.36 before
  the first timed pass, and 5.66, 5.12 and 4.48 after the last timed pass.

The radix cache commands exit 0 on success and 1 when a run or a report
fails its check. They exit 2 for a usage error, an input that is not valid
or readable, or a refused output. No radix cache command needs SGLang,
vLLM, a GPU or a network, so they never exit 3. The radix-serve commands
exit 0 on success and 1 when a report fails verification. They exit 2 for
usage errors, invalid inputs, a refused output or a run that fails its own
checks. They exit 3 when the host cannot run torch or read its load
averages, or when the run requires MPS and MPS cannot run. They exit 130
after a SIGINT.

Evidence boundary: no SGLang or vLLM server, CUDA or NVIDIA GPU ran for
either lab. The simulator timed nothing. The measured lab ran a small,
seeded, untrained model in one Python process on one shared host, at the
stated load averages. Its times are host-specific CPU and Apple GPU (MPS)
measurements, not portable figures.

CI job `radix-cache-contracts` runs the radix cache tests on Linux with
NumPy and without torch. It runs the installed `simulate`, `compare` and
`schedule` commands, and it requires the seal of the report of the pinned
config. Then the installed `verify` must accept that report.

CI job `radix-serve-contracts` runs the radix-serve tests on Linux with
CPU-only torch. Its installed run of the documented command requires MPS,
so it must exit 3 there. Then one tiny CPU run tests correctness only. The
installed `verify` must accept that report and the recorded report. CI run
47670874153 on commit `09ad4e7d` passed both jobs with the Day 89 files on
2026-12-06.

Ajay must still watch GPU MODE Lecture 35, "SGLang Performance
Optimization", and the Ray Summit talk "The Evolution of Multi-GPU Inference
in vLLM". Ajay must still benchmark vLLM against SGLang on the same model and
the same hardware, and publish the comparison. See the
[radix cache guide](docs/radix-cache-scheduling-lab.md) and the
[radix prefix reuse guide](docs/radix-serve-lab.md).

## Check the inference platform release and count the first 90 days in git

The Day 90 labs have two parts. The first part is the release report of
Project 3, the inference platform. Project 3 is a set of separate labs from
Days 48, 70, 73 and 86 to 89, not one program. The second part is a sealed
ledger of the first 90 days. It counts facts from the git objects of one
pinned commit. Two commands do this work:

- `ai-journey-platform` has four commands. `gates` checks the evidence of
  the ten definition-of-done conditions. `audit` builds the wheel of the
  commit and installs it in a new venv with numpy only. Then it runs the
  platform components in that venv. `verify` checks an audit report again,
  with no new run. `demo` kills and restarts a local server, exports its
  telemetry and checks both.
- `ai-journey-retro` has two commands. `ledger` builds the sealed report of
  the pinned config. `verify` computes every part again from the same
  repository. Both commands need git and the full history.

The two guides show the same commands in the form
`python -m ai_journey.<module>`. The audit needs a local wheelhouse with one
numpy wheel, and the release report shows how to make it. These commands
check the gates, audit the package, check the audit report and run the demo:

```bash
ai-journey-platform gates --config config/day-90-definition-of-done.json
ai-journey-platform audit --config config/day-90-platform-release.json \
  --output /tmp/ai-journey-platform-audit --find-links /tmp/numpy-wheelhouse
ai-journey-platform verify \
  --report /tmp/ai-journey-platform-audit/platform-audit.json \
  --config config/day-90-platform-release.json
ai-journey-platform demo --output /tmp/ai-journey-platform-demo
```

A test pins one real audit of commit `bcbe8a37`. No recorded audit is of
the last commit of this release. The audit ran on 2026-12-07 under the
shared timing lock of the host. The host was an Apple M3 Pro with 11 CPUs
and macOS, and the audit Python was CPython 3.11.14.

- All 29 steps passed, and all 14 pinned seals matched.
- The report seal is
  `941a67e8c97b04efc17aa845d780f69058d8c3c8483e863331ea555540d0a570`.
- The SHA-256 of the wheel file is
  `2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d`. A
  second audit of the same commit built a wheel with the same SHA-256.
- In this checkout, `gates` scores 3 conditions as met, 5 as partly met and
  2 as not met. All 61 evidence items are present.
- Condition 4, "Real multi-GPU run on NVIDIA GPUs", and condition 5, "Serve
  a model with vLLM or SGLang", stay not met.
- The demo on 2026-12-07 at 08:18 UTC passed in 2.65 s. The server got a
  SIGKILL after 16 acknowledged requests, and all 48 requests succeeded.

These commands build the ledger of the pinned config and compute it again:

```bash
ai-journey-retro ledger --config config/day-90-retrospective.json \
  --output /tmp/day-90-retrospective.json
ai-journey-retro verify --report /tmp/day-90-retrospective.json \
  --config config/day-90-retrospective.json
```

The pinned commit is `09ad4e7de876e46b344bdaca42de73d5e693c2ef`. It is the
merge of pull request #122 for Day 89. The ledger seal is
`351f9c988b236763a32c77e38997f1355cd74234c927c3a0ed8f7bf850f7bf82`.

- The pinned history holds 2388 commits. 2214 commits are not merges, and
  174 commits are merges.
- 19 of Days 1 to 90 have no commit on their date.
- 13 of Days 71 to 89 reached main after their date.
- The README of the pinned commit holds 18 sentences that start with "Ajay
  must still". They fall in 8 sections.

The platform commands exit 0 on success. They exit 1 when an evidence item
is missing, or an audit step, a demo component or a check failed. They exit
2 when the command line is not valid, or an input file cannot be read or is
not valid. They exit 3 when the command did not run, for example when git
is not on `PATH`. The retro commands exit 0 on success, and `verify` exits 1
for a report that fails verification. They exit 2 for a usage error, an
input that is not valid or a refused output. They exit 3 when git is
missing, or the clone lacks the pinned commit or cuts its history. A clone
from `actions/checkout` with its default fetch depth is shallow. All
commands exit 130 after a SIGINT.

Evidence boundary: the four platform commands use no GPU and start no vLLM,
SGLang or cloud instance. One macOS host ran the clean-environment audit,
with CPU code paths only. No Linux host ran it. The new venv had no torch,
so the audit did not measure the engines again. The ledger reads only its
config and the git objects of the pinned commit. A row states what the
repository says about a day. It does not prove the work. The ledger holds
no personal reflection.

CI job `platform-release-contracts` runs the release tests on Linux with
NumPy and CPU-only torch, and it fails when a test skips. Its installed
command checks the gates, verifies the two recorded audit reports and runs
the demo. The job does not run `audit`.

CI job `retro-contracts` fetches the full history and runs the ledger tests
on Linux without torch. The installed `ledger` and `verify` must print the
seal of the pinned config. On a clone of depth 1, the installed `ledger`
must exit 3 and write no report.

Ajay must still write the personal retrospective, update the CV and
LinkedIn profile and send the job applications. The ledger guide says: "The
personal retrospective, the CV and LinkedIn update and the job applications
are for Ajay." The release does not close the open gaps of the definition
of done. The release report quotes the Project 1 guide. It says: "The
current environment does not provide the required real NVIDIA multi-GPU
run, utilization and memory measurements, or distributed worker-failure
trace." It also says: "The repository has bounded serving controls and CPU
measurements, but no verified vLLM or SGLang deployment on supported GPU
hardware." No lockfile, container or constraints file pins the build tools
or the Python. The repository has no public release tag. See the
[release report](docs/inference-platform-release.md) and the
[ledger guide](docs/retrospective-90-days.md).

## Read the tail latency of the Day 87 serve-load run

The [serve-load guide](docs/serve-load-test-lab.md) gives the p50 and the
p90 of each metric of the recorded serve-load run. This lab reads the same recorded report and asks three more
questions. How sure is each percentile? How many requests met a latency
target? How many samples does a p99 need? It makes no new measurement. The
installed command `ai-journey-latency-tails` has three commands:

- `report` rebuilds the TTFT, TPOT and end-to-end latency of each request.
  It gives the nearest-rank percentiles and an order-statistic interval for
  each percentile where the samples allow one. It also gives the goodput at
  two declared targets and a split of the TTFT by prompt length.
- `plan` gives the sample count that each tail needs at each level.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.latency_tails_cli`. These commands build the report
of the pinned config, print the plan and verify the report:

```bash
ai-journey-latency-tails report --config config/latency-tails.json \
  --output /tmp/latency-tails.json
ai-journey-latency-tails plan --config config/latency-tails.json
ai-journey-latency-tails verify --config config/latency-tails.json \
  --report /tmp/latency-tails.json
```

The report seal is
`fe59ace3705e75484c23481c6d23ec804d1c130b69da62c7420d5c5f2359cff4`.

- Each p99 is the maximum. With 24 samples, the nearest rank of the p99 is
  sample 24.
- The report has 72 percentiles. 18 of them are the maximum, and 54 have no
  interval.
- On `cpu-batch-1`, 18 of 24 requests meet both targets. On `cpu-batch-2`,
  9 of 24 meet them. No request on `cpu-batch-4` or on the Apple GPU meets
  them.
- A p99 with an interval at the level 0.95 needs 368 samples per side. At
  eight requests a pass, that is 46 timed passes per side, not 3.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the lab reads the recorded Day 87 report of one Apple
host. It runs no GPU kernel and times nothing. The intervals assume
independent samples, but the samples of one pass share their ticks. The
targets are for this toy run only. They are not a product SLO.

CI job `latency-tails-contracts` runs the lab tests on Linux without torch,
and it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run the real Day 87 load test with at least 368 requests at
each concurrency, and keep the per-request latencies. See the
[latency tails guide](docs/latency-tails-lab.md) for the rules, the tables
and the evaluation plan.

## Serve open-loop arrivals with the recorded service times

A closed-loop load test at concurrency 1 sends a request only when the
last one returns, so no request waits in a queue. This lab serves
open-loop arrivals with the recorded service times of the serve-load run,
at four offered loads, and shows the queue wait. It makes no new
measurement, and no server ran for it. The installed command
`ai-journey-arrivals` has two commands:

- `report` draws seeded open-loop arrivals for each load and serves them
  in a one-server queue. It gives the percentiles of the service time, the
  wait and the sojourn time, and the mean wait beside the M/G/1 formula.
  It also runs a closed-loop sender on the same schedule. It gives the
  latency that this sender records beside the latency from the intended
  send time.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.arrivals_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-arrivals report --config config/arrivals.json \
  --output /tmp/arrivals.json
ai-journey-arrivals verify --config config/arrivals.json \
  --report /tmp/arrivals.json
```

The report seal is
`502af04cf3ec15e31ba710b8ae578d79a02377917aff87aed311067c4abce85f`.

- The mean service time is 993620.9 ns.
- At the load 0.8, the p99 sojourn time is 11175459 ns. The p99 service
  time is 1746167 ns.
- At the load 0.95, the simulated mean wait is 4993858.1 ns. The M/G/1
  value is 11082511.9 ns, so 400 requests do not reach the steady state.
- At the load 1.1, 399 of 400 requests wait.
- At the load 0.95, a closed-loop sender on the same schedule records a
  p99 of 1746167 ns. The p99 from the intended send time is 15913581 ns.
- With 32 connections, the sender still hides 2484084 ns of the p99 at
  the load 1.1.
- A fixed-concurrency test gives 1006.420 requests per second with 1 or
  32 connections. Its mean latency grows from 993620.9 ns to 30544904.8
  ns.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the queue is a model with one server. Its service times
are the recorded end-to-end latencies of one side of the Day 87 run on one
Apple host. A batching server does not serve one request at a time, so the
model does not predict the latency of vLLM.

CI job `arrivals-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must print
the seal of the pinned config.

Ajay must still run the real Day 87 load test with a request rate, and give
the offered load beside each latency percentile. See the
[open-loop arrivals guide](docs/open-loop-arrivals-lab.md) for the rules,
the tables and the steps.

## Send open-loop arrivals to replicas with five dispatch policies

A real service runs several replicas behind a load balancer, and the
balancer picks one replica for each request. This lab sends open-loop
arrivals to 1, 2, 4 and 8 replicas with five dispatch policies and to one
central queue. It makes no new measurement, and no server ran for it. The
installed command `ai-journey-dispatch` has two commands:

- `report` draws seeded open-loop arrivals for each replica count and each
  load of a replica. It sends them to the replicas with the random,
  round-robin, shortest-queue, two-choices and least-work policies, and to
  one central queue. It gives the mean wait and the wait and sojourn
  percentiles beside the split and Erlang C model waits. It also sends
  them with five stale and counted policies, which read a board of the
  replicas once in each read period.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.dispatch_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-dispatch report --config config/dispatch.json \
  --output /tmp/dispatch.json
ai-journey-dispatch verify --config config/dispatch.json \
  --report /tmp/dispatch.json
```

The report seal is
`684d8b7576bf1f8f4a32adbddf72ba78a03a99695167b65c96dedf59da759cf2`.

- Each request gets a seeded draw of the 24 recorded samples. The samples
  have a mean of 992399.3 ns.
- In each of the 12 rows, the least-work policy gives each request the
  wait of the central queue.
- With 8 replicas at the load 0.8, the random split waits 2194722.0 ns on
  average, and the central queue waits 208370.0 ns.
- At the loads 0.5 and 0.8 with 4 or 8 replicas, round-robin waits less
  than two choices. At the load 0.95, two choices waits less.
- At 4 replicas and the load 0.8, the central queue waits 439701.5 ns. The
  Allen-Cunneen approximation gives 434174.8 ns.
- With 8 replicas at the load 0.95, the random split gives a p99 sojourn
  time of 25825625 ns, and least work gives 3973871 ns.
- With the read period 10000000 ns, stale shortest queue waits more than
  random in each of the 9 rows with two or more replicas.
- At 8 replicas and the load 0.8 with that read period, stale shortest
  queue waits 26310544.0 ns on average. Counted shortest queue adds the
  requests that it sent since the read, and it waits 385397.2 ns.
- Stale shortest queue sends up to 102 requests of one period to one
  replica. The largest herd of counted shortest queue is 15 or less.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas are a model, and each replica serves one
request at a time. The service times are seeded draws from the recorded
end-to-end latencies of one side of the Day 87 run on one Apple host. The
stale board reads at fixed periods with no delay, and a real load balancer
reads at other times. Thus the model does not predict the latency of vLLM
behind a load balancer.

CI job `dispatch-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must print
the seal of the pinned config.

Ajay must still run a real load test with several replicas behind a load
balancer. That test must give the load of each replica beside each latency
percentile. See the [replica dispatch guide](docs/replica-dispatch-lab.md)
for the rules, the tables and the steps.

## Send open-loop arrivals to replicas of unequal speed

A real fleet often mixes fast and slow replicas. This lab gives each
replica a slowdown factor and sends open-loop arrivals to four fleets of
four replicas with eight policies. It makes no new measurement, and no
server ran for it. The installed command `ai-journey-speeds` has two
commands:

- `report` draws seeded open-loop arrivals for each fleet and each load of
  the fleet. It sends them to the replicas with the random, round-robin,
  weighted-random, weighted-round-robin, shortest-queue,
  shortest-expected-delay, least-work and earliest-finish policies. It
  gives the mean wait, the mean sojourn time and the percentiles beside
  the equal and weighted split model waits.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.speeds_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-speeds report --config config/speeds.json \
  --output /tmp/speeds.json
ai-journey-speeds verify --config config/speeds.json \
  --report /tmp/speeds.json
```

The report seal is
`91064d62d97126f7cd57b74dd27d892fe1d87e9531350c162708158954be47db`.

- Each replica has a slowdown factor of 1, 2 or 4. A replica with the
  factor `f` serves a request in `f` times its service time.
- On the fleet 1-1-1-1, each policy that knows the speeds gives the run
  of its blind form.
- The equal split puts a replica at a load of 1 or more in 7 of the 12
  rows. In those rows, random and round-robin wait at least 3.7 times as
  long as weighted random.
- On the fleet 1-1-1-4 at the load 0.5, random waits 36561574.0 ns on
  average, and weighted random waits 640496.9 ns.
- Least work has the least mean wait in each of the 12 rows.
- Least work has the least mean sojourn time in 9 rows. Earliest finish
  has it in the other 3 rows, at the load 0.5 on each fleet with a slow
  replica.
- Shortest expected delay has a lower p99 than shortest queue in each of
  the 9 rows with a slow replica, and its mean wait is longer in each of
  them.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas and their factors are a model, and each
replica serves one request at a time. The service times are seeded draws
from the recorded end-to-end latencies of one side of the Day 87 run on
one Apple host. A real slow replica does not slow down each request by
one fixed factor. Thus the model does not predict the latency of vLLM
behind a load balancer.

CI job `speeds-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must print
the seal of the pinned config.

Ajay must still run a real load test with replicas of unequal speed
behind a load balancer. That test must give the speed and the load of
each replica beside each latency percentile. See the
[replica speeds guide](docs/replica-speeds-lab.md) for the rules, the
tables and the steps.

## Learn the replica speeds from the responses

A real load balancer does not know the slowdown factor of each replica.
This lab gives the balancer only the responses, and three policies learn
an EWMA estimate of each replica from them. It uses the fleets, the loads
and the arrivals of the replica speeds lab. It makes no new measurement,
and no server ran for it. The installed command `ai-journey-learned` has
two commands:

- `report` sends the arrivals of each fleet and each load with four
  reference policies of the speeds lab. Then, for each alpha, it sends
  them with the learned-expected-delay, learned-weighted-round-robin and
  peak-ewma policies. It gives the mean wait, the percentiles and the
  last estimate of each replica.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.learned_cli`. These commands build the report of
the pinned config and verify it:

```bash
ai-journey-learned report --config config/learned.json \
  --output /tmp/learned.json
ai-journey-learned verify --config config/learned.json \
  --report /tmp/learned.json
```

The report seal is
`f9b770f947e1408539fec174152f4223d046bba558eaa92b71d7d7511b02b19b`.

- A smaller alpha gives a shorter mean wait for learned expected delay
  and for peak EWMA in each of the 12 rows.
- At the alpha 1, peak EWMA has the longest mean wait of the three
  learned policies in each of the 12 rows.
- Shortest queue waits less than each learned policy, at each alpha, in
  each of the 12 rows.
- At the alpha 0.125, learned expected delay waits less than shortest
  expected delay in 8 of the 9 rows with a slow replica.
- At the alpha 0.125, learned expected delay has a lower p99 than
  shortest queue in each of the 9 rows with a slow replica.
- Learned weighted round-robin sends 77, 81 and 87 requests to the slow
  replica at the alphas 0.125, 0.5 and 1. Weighted round-robin with the
  factor weights sends 77.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, their factors and the balancer are a
model. The balancer sees each response at its finish, with no delay, and
each replica reports its exact work time. The service times are seeded
draws from the recorded end-to-end latencies of one side of the Day 87
run on one Apple host. Thus the model does not predict the latency of
vLLM behind a load balancer.

CI job `learned-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test with a balancer that learns the
replica speeds. That test must give the alpha, the speed and the load of
each replica beside each latency percentile. See the
[learned speeds guide](docs/learned-speeds-lab.md) for the rules, the
tables and the steps.

## Follow replica speeds that change during the run

A real replica can change its speed during a run. This lab changes the
slowdown factors of a fleet of four replicas one time, at the arrival of
request 500 of 1000. In `slow-down`, a replica becomes slow. In
`recovery`, the slow replica comes back to full speed. In `move`, the
slow replica moves to another host. It makes no new measurement, and no
server ran for it. The installed command `ai-journey-drift` has two
commands:

- `report` sends the arrivals of each scenario and each load with four
  reference policies. Then, for each alpha, it sends them with the
  learned-expected-delay, learned-weighted-round-robin, peak-ewma and
  probed-expected-delay policies. It gives the mean wait, the
  percentiles and the balance before and after the change, and the
  estimates at the change and at the end.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.drift_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-drift report --config config/drift.json \
  --output /tmp/drift.json
ai-journey-drift verify --config config/drift.json \
  --report /tmp/drift.json
```

The report seal is
`9c5b8aba83b0384f97355d04ef0b5a388abeeff5903b010f149f06729aa27ead`.

- After the change, stale weighted round-robin waits 13.17 to 275.38
  times as long as current expected delay in the 6 rows of `slow-down`
  and `move`.
- Before the change, a smaller alpha gives a shorter mean wait for
  learned expected delay and for peak EWMA in each of the 9 rows. After
  the change, that is true in 7 of the 9 rows for each of the two
  policies.
- At the load 0.5, learned expected delay sends no request to replica 3
  after it recovers, at each alpha. Its estimate at the end is the
  estimate at the change.
- Probed expected delay has a shorter mean wait after the change than
  learned expected delay in 8 of the 9 rows at each alpha.
- Shortest queue waits less after the change than each learned policy,
  at each alpha, in each `slow-down` and `recovery` row.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, their factors, the change and the
balancer are a model. Each factor changes one time, at one instant. The
balancer sees each response at its finish, with no delay, and each
replica reports its exact work time. The service times are seeded draws
from the recorded end-to-end latencies of one side of the Day 87 run on
one Apple host. Thus the model does not predict the latency of vLLM
behind a load balancer.

CI job `drift-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test in which the speed of a replica
changes during the run. That test must give the time of the change and
the latency percentiles before and after it, for each policy. See the
[speed drift guide](docs/speed-drift-lab.md) for the rules, the tables
and the steps.

## Serve interactive and batch requests from one queue

A real serving fleet often has two classes of requests. A user waits
for the answer of an interactive request, but a batch job can wait. This
lab sends both classes to one central queue in front of four identical
replicas. It compares the FIFO order with the strict priority of the
interactive class. It also compares a weighted fair share of the starts
between the classes. The interactive shares are 20, 50 and 80 percent. It
makes no new measurement, and no server ran for it. The installed
command `ai-journey-priority` has two commands:

- `report` sends the same 2000 requests with the policies `fifo`,
  `strict` and `weighted` with the weights 2, 4 and 8. It gives the mean
  wait, the percentiles and the longest wait of each class, and it tests
  the conservation law.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.priority_cli`. These commands build the report of
the pinned config and verify it:

```bash
ai-journey-priority report --config config/priority.json \
  --output /tmp/priority.json
ai-journey-priority verify --config config/priority.json \
  --report /tmp/priority.json
```

The report seal is
`f1291b7b21319ebedeeb9417967ed43c49f7c0098b02ab71a852ca59225ee9c4`.

- In each of the 9 rows, strict priority gives the interactive class a
  shorter mean wait than FIFO. In each row, it gives the batch class a
  longer mean wait.
- At the load 0.95 and the share 80, the strict batch p99 wait is
  22647660 ns. The FIFO value is 5326749 ns, so strict priority waits
  4.25 times as long.
- The longest batch wait goes from 23577125 ns with strict priority to
  4739504 ns with the weight 2.
- The law holds in each of the 9 rows. The spread goes from 0.0028 to
  0.0247.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, the classes, the queue and the policies
are a model. Each replica serves one request at a time, and no request
stops before its end. The class of a request does not change its service
time. The service times come from seeded draws of 24 recorded values of
the CPU side of one Apple host. Thus the model does not predict the latency
of a real inference server that batches and preempts requests.

CI job `priority-contracts` runs the lab tests on Linux without torch,
and it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test with a server that accepts a class
with each request. That test must give the queue wait of each request
from the server log, for each class, share and load. See the
[priority classes guide](docs/priority-classes-lab.md) for the rules, the
tables and the steps.

## Reject requests above the fleet capacity

A real service can get more requests than it can serve. Then a fleet
that admits each request builds a queue that grows with no bound. This
lab sends open-loop arrivals to a fleet of four equal replicas at offered
loads from 0.7 to 1.3. It compares a fleet that admits all requests with
fleets that reject some requests at arrival. It makes no new
measurement, and no server ran for it. The installed command
`ai-journey-shed` has two commands:

- `report` sends the same 2000 requests with seven policies. They are
  admit all, three bounded queues, two global limits and one wait limit.
  The bounds are 2, 4 and 8, and the global limits are 8 and 16 requests.
  The wait limit uses the SLO of 5 ms as its limit. It gives the reject
  rate, the goodput and the sojourn percentiles of each load. It gives
  them for the whole run and for each half of the requests.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.shed_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-shed report --config config/shed.json \
  --output /tmp/shed.json
ai-journey-shed verify --config config/shed.json \
  --report /tmp/shed.json
```

The report seal is
`e7b356dc4dc23c84f8881daad7e0e7ea430ae84ff72d5392933cd036dc4517bf`.

- Admit-all collapses above a load of 1. At 1.3, the p99 sojourn time is
  more than 20 times the SLO, and the goodput is about 5% of the goodput
  at 0.9.
- With the bound 4, the p99 sojourn time stays below 5.4 ms at each
  load.
- The global limit 8 rejects 33% of the requests at 1.3, more than each
  bounded queue.
- The wait limit keeps each admitted sojourn below 5.75 ms at each load.
- In this run the bounded queue with the bound 4 gets the highest
  goodput at 1.3, 3902.8 per second.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, the balancer and the admission policies
are a model. A rejected request gets no retry, and a reject costs no
time. The arrivals are open-loop. The wait limit sees the exact backlog
of each replica. The service times come from seeded draws of 24 recorded
values of the CPU side of one Apple host. Thus the model does not
predict the goodput of a real fleet above its capacity.

CI job `shed-contracts` runs the lab tests on Linux without torch, and it
fails when a test skips. The installed `report` and `verify` must print
the seal of the pinned config.

Ajay must still run a real load test with a server fleet that runs with
a real admission limit. That test must push the offered load above the
capacity and give the measured reject rate, goodput and sojourn tail at
each load. See the [load shedding guide](docs/load-shedding-lab.md) for
the rules, the tables and the steps.

## Stop retries that keep a fleet overloaded

A client that gets no response within its timeout often sends the
request again. The replica still does the work of the first attempt.
Under a short overload, these retries can keep the fleet overloaded after
the overload is gone. This lab sends open-loop arrivals to a fleet of 4
equal replicas. In a pulse, each of the arrivals 1000 to 1059 brings 5
requests. It compares four
retry policies at the base loads 0.22, 0.5 and 0.7. It makes no new
measurement, and no server ran for it. The installed command
`ai-journey-retry` has two commands:

- `report` sends the same requests with the policies `no-retry`,
  `immediate`, `backoff` and `budget`. The client has a timeout of 8 ms
  and sends up to 3 retries. It gives the amplification, the success
  rate, the wasted work and the recovery time of each run. It also gives
  them for the phases before, in and after the pulse.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.retry_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-retry report --config config/retry.json \
  --output /tmp/retry.json
ai-journey-retry verify --config config/retry.json \
  --report /tmp/retry.json
```

The report seal is
`f88727f1f479f74dac24adb9cf78e1a21f5e9ac9aac8a5def55d198fcbdfb901`.

- No retry has the amplification 1.000 at each load, and the fleet
  recovers 14.43 ms, 68.43 ms and 156.83 ms after the pulse.
- Immediate retry has the amplification 2.280, 3.025 and 3.038. At the
  base loads 0.5 and 0.7 the fleet does not recover in the run.
- This is the metastable state: the retries alone keep the fleet
  overloaded.
- The budget has the amplification 1.042, 1.049 and 1.070, below 1.1 at
  each load.
- No policy has a higher success rate than no retry in any row.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, the pulse, the client, its timeout and
its retries are a model. The replicas have no cancel, and a retry does
the same work as its first try. All the clients share one retry budget.
The service times come from seeded draws of 24 recorded values of the
CPU side of one Apple host. Thus the model does not predict the recovery
of a real fleet after an overload.

CI job `retry-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test with clients that have real
timeouts and retries. That test must send the pulse and give server
counters for the attempts, the abandoned work and the queue length over
time. See the [retry storms guide](docs/retry-storms-lab.md) for the
rules, the tables and the steps.

## Grow and shrink a fleet with a warm-up delay

A real fleet gets more traffic at some times of the day, and an
autoscaler adds replicas when the traffic goes up. A new replica does
not serve at once: it must start, load its weights and warm up. This lab
puts a step up and a step down in the offered load. The offered load is
2 replicas of work in step 0, 6 in step 1 and 2 in step 2. It compares
two static fleets with three autoscalers and four warm-up delays. It
makes no new measurement, and no server ran for it. The installed
command `ai-journey-scale` has two commands:

- `report` sends the same 5046 requests to one central FIFO queue in
  front of each fleet. The static fleets have 4 and 8 replicas. Each
  autoscaler starts with 3 replicas and runs with the warm-up delays 0,
  10, 50 and 150 ms in turn. It gives the sojourn percentiles, the p99 after the
  step up, the replica-seconds and the scale events of each run.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.scale_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-scale report --config config/scale.json \
  --output /tmp/scale.json
ai-journey-scale verify --config config/scale.json \
  --report /tmp/scale.json
```

The report seal is
`f848b2bec8a71ef3b3ed5f52e602044b95312e440d8c51bc81ebdf72b735d87c`.

- The fleet for the mean gets 6 replicas of work on 4 replicas in step
  1, so its queue grows for the whole step. Its p99 sojourn time is
  120.68 times the p99 of the fleet for the peak.
- The fleet for the peak costs 1.99 times the replica-seconds of the
  fleet for the mean.
- Each of the 12 autoscaled runs costs less than the fleet for the peak:
  from 53.3 to 82.2 percent of its replica-seconds.
- With no warm-up, `busy-90` has a p99 of 1.31 times the p99 of the
  fleet for the peak, for 71.1 percent of its replica-seconds.
- From no warm-up to 150 ms, the p99 of `queue-1` goes up 8.32 times,
  and the p99 of `busy-90` goes up 37.00 times.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, the load steps, the warm-up delay and
the autoscaler are a model. A new replica serves at full speed at the
end of a fixed warm-up. The autoscaler reads its signal at once and adds
one replica at a time. The service times come from seeded draws of 24
recorded values of the CPU side of one Apple host. Thus the model does
not predict the tail of a real autoscaled fleet.

CI job `scale-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test with a fleet of servers that start
from cold. That test must send the same steps and give the measured
start time, queue and latency of each replica, for many seeds of the
arrivals. See the [autoscaling guide](docs/autoscaling-lab.md) for the
rules, the tables and the steps.

## Send a hedged copy after a delay

A request that goes to a slow or busy replica has a long sojourn time,
and the p99 of the fleet comes from those requests. A hedged request
sends a second copy to another replica when the first copy has not
finished after a hedge delay. The first response wins. This lab uses the
four fleets of the replica speeds lab and 1000 requests. The hedge
delays are the p50, p90 and p95 of the sojourn times with no hedge. It
makes no new measurement, and no server ran for it. The installed
command `ai-journey-hedge` has two commands:

- `report` sends the requests with no hedge and with each delay, in the
  modes `cancel` and `no-cancel`. It gives the sojourn percentiles, the
  hedge rate and the extra work of each run.
- `verify` computes each number again with code of its own.

The guide shows the same commands in the form
`python -m ai_journey.hedge_cli`. These commands build the report of the
pinned config and verify it:

```bash
ai-journey-hedge report --config config/hedge.json \
  --output /tmp/hedge.json
ai-journey-hedge verify --config config/hedge.json \
  --report /tmp/hedge.json
```

The report seal is
`e93a498f074a5839124b283b2216d93690169691328f00b1f6bc2fe68dc828a6`.

- With `cancel`, each delay cuts the p99 of each row.
- The largest cut is on 1-1-1-4 at the load 0.8: the p50 delay takes the
  p99 from 34556500 ns to 10684629 ns.
- With `cancel`, the extra work is at most 0.1715, on 1-1-1-1 at the load
  0.5 with the p50 delay.
- With `no-cancel`, the p50 delay makes the p99 of each row longer. On
  1-1-1-1 at the load 0.8, the p99 goes from 11189876 ns to 182047585
  ns.

The commands exit 0 on success, and `verify` exits 1 for a report that
fails verification. They exit 2 for bad input or a file that the command
cannot read. They exit 130 after an interrupt.

Evidence boundary: the replicas, their factors, the hedge and the
balancer are a model. The balancer knows the work left at each replica.
A cancel stops the other copy at once and costs nothing. The copy takes
an independent draw of the service time. The service times come from
seeded draws of 24 recorded values of the CPU side of one Apple host.
Thus the model does not predict the tail of a real hedged fleet.

CI job `hedge-contracts` runs the lab tests on Linux without torch, and
it fails when a test skips. The installed `report` and `verify` must
print the seal of the pinned config.

Ajay must still run a real load test with real replicas and a real
cancel path. That test must give the measured p99 and busy time for each
delay and mode. See the [hedged requests guide](docs/hedged-requests-lab.md)
for the rules, the tables and the steps.

## Project 1 release status

The flagship is a decoder-only transformer training and serving lab with
deterministic checkpoints, public-data GPT-2 interoperability, assistant-only
SFT, LoRA/full-fine-tune comparisons, HellaSwag and LAMBADA evaluation paths,
serving admission controls, and verifiable-reward fixtures. Day 70 adds a real
local CPU worker process kill, measured controller-side detection and recovery,
restart from a sealed checkpoint, and exact lost/replayed work accounting.

Run `ai-journey-recovery run` with
`config/day-70-worker-recovery.json`, then use `ai-journey-recovery verify` on the
result directory. The [Project 1 release guide](docs/project1-release.md) records
the architecture, evaluation surface, operating steps, claim boundary, and
remaining failures.

Recorded external cloud and GPU spend for the checked-in CPU fixtures is **₹0**.
Host electricity, engineering time, and employer-provided compute were not
metered, so total INR cost is unavailable. What went wrong: this environment
still lacks the required real NVIDIA multi-GPU run, GPU utilization and memory
measurements, verified vLLM or SGLang deployment, and a distributed or GPU
serving failure trace. The local recovery measurement is useful process
evidence, not a GPU, distributed-scale, production-readiness, or model-quality
claim.

## Daily map

Run the sealed Day 68 public-data SFT comparison with
`ai-journey-sft-finetune build`, then bind or reproduce it with `verify` and
`replay`. See [the SFT fine-tuning operator guide](docs/sft-finetuning.md) for the
assistant-only masking, deterministic checkpoint, evidence, and interpretation
boundaries.

Run the Day 69 fixture-backed reward and recovery workflow with
`ai-journey-verifiable-rewards build`, then independently reconstruct it with
`verify` or reproduce it with `replay`. The
[verifiable reward guide](docs/verifiable-rewards.md) defines its verifier,
failure-injection, recovery, and evidence boundaries.

| Day | Date | Focus |
|---:|:---:|---|
| 0 | 2026-09-04 | Added repository setup and configuration safety day |
| 1 | 2026-09-05 | LLM lifecycle and learning goal |
| 2 | 2026-09-06 | Python, NumPy, PyTorch, and notebook diagnostics |
| 3 | 2026-09-07 | Gradient descent for `f(x) = x²` |
| 4 | 2026-09-08 | Single sigmoid-neuron derivation |
| 5 | 2026-09-09 | Two-layer backward-pass derivation |
| 6 | 2026-09-10 | Pure-NumPy two-layer forward pass |
| 7 | 2026-09-11 | Manual output-bias gradient |
| 8 | 2026-09-12 | Manual output-layer weight gradients |
| 9 | 2026-09-13 | Full backpropagation and gradient checks |
| 10 | 2026-09-14 | Deterministic XOR training |
| 11 | 2026-09-15 | Python fluency drills |
| 12 | 2026-09-16 | Decoder-only GPT dataflow and tensor shapes |
| 13 | 2026-09-17 | Single-head scaled dot-product attention in NumPy |
| 14 | 2026-09-18 | Transformer MLPs as key/value memories and superposition |
| 15 | 2026-09-19 | Scalar values, computation graphs, and reverse-mode autodiff |
| 16 | 2026-09-20 | Manual add/multiply backprop and chain-rule trace |
| 17 | 2026-09-21 | Scalar neurons, dense layers, and deterministic MLP training |
| 18 | 2026-09-22 | Blank-file micrograd rebuild; learner evidence remains pending |
| 19 | 2026-09-23 | Character bigram counts, broadcasting, and deterministic sampling |
| 20 | 2026-09-24 | Neural bigram NLL, smoothing equivalence, and gradient checks |
| 21 | 2026-09-25 | Dataset shift, cross-corpus evaluation, and record-boundary integrity |
| 22 | 2026-09-26 | Context windows, embeddings, deterministic training, and checkpoint restart |
| 23 | 2026-09-27 | Minibatches, learning-rate search, held-out evaluation, and overfitting diagnostics |
| 24 | 2026-09-28 | Deterministic transformer training, exact restart, and overfit capacity gate |
| 25 | 2026-09-29 | Controlled initialization, activation histograms, and gradient diagnostics |
| 26 | 2026-09-30 | Fan-in Kaiming initialization, scale audits, and matched loss curves |
| 27 | 2026-10-01 | Scratch BatchNorm, persistent running state, and train/eval mode diagnostics |
| 28 | 2026-10-02 | Manual cross-entropy and transformer parameter-gradient audit |
| 31 | 2026-10-05 | Predeclared paired transformer ablation protocol and evidence gate |
| 32 | 2026-10-06 | Hierarchical character model, module containers, and exact restart |
| 33 | 2026-10-07 | Primitive WaveNet rebuild, equivalence audits, and exact resume |
| 34 | 2026-10-08 | Tiny Shakespeare character bigram and training loop |
| 35 | 2026-10-09 | Causal prefix averaging, masked softmax, and streaming equivalence |
| 36 | 2026-10-10 | Single-head forward/backward and causal-isolation foundations verified with Day 37 |
| 37 | 2026-10-11 | Full residual blocks, multi-head audits, controlled configurations, and inference restart |
| 42 | 2026-10-16 | Low-rank adapter primitives, frozen-base audits, dense merge equivalence, paired comparison, and exact replay |
| 43 | 2026-10-17 | Validated chat/tool conversations, assistant-only SFT, matched full/LoRA trials, uncertainty, and exact replay |
| 45 | 2026-10-19 | Exact GPT-2 architecture, public checkpoint import, full-logit parity, and tamper-evident evidence |
| 48 | 2026-10-22 | Real DDP processes, global-batch equivalence, exact recovery, document-held-out evaluation, and bounded serving |
| 49 | 2026-10-23 | Pinned HellaSwag ingestion, completion-only scoring, calibration, uncertainty, sharding, and evidence replay |
| 50 | 2026-10-24 | Source-backed BPE merge replay, bounded audits, Unicode controls, and document-safe streaming |
| 51 | 2026-10-25 | Exact transformer parameter, FLOP, memory, sharding, runtime, and cost planning |
| 55 | 2026-10-29 | Reproducible roofline analysis and distributed capacity, sharding, and checkpoint planning |
| 57 | 2026-10-31 | Exact ZeRO stage planning and executed CPU/Gloo collective conformance |
| 60 | 2026-11-03 | Analytical Chinchilla target, IsoFLOP allocation, corpus sufficiency, and sealed replay |
| 62 | 2026-11-05 | Bounded scaling sweep protocol, held-out extrapolation gates, and sealed reference replay |
| 63 | 2026-11-06 | Held-out likelihood, HellaSwag, and contamination-audited LAMBADA evaluation suite |
| 68 | 2026-11-11 | Public-data assistant-only SFT, matched pre/post evaluation, checkpoints, and exact replay |
| 69 | 2026-11-12 | Verifiable reward groups, deterministic failure injection, exact recovery, and sealed replay |
| 70 | 2026-11-13 | Real local worker kill, measured detection and recovery, exact loss accounting, and Project 1 release boundaries |
| 71 | 2026-11-14 | Model SIMT execution limits analytically, and measure the CPU memory hierarchy |
| 73 | 2026-11-16 | Export recovery telemetry as metrics, traces and a dashboard, and simulate CUDA kernel launches and time Metal kernels on an Apple GPU |
| 74 | 2026-11-17 | Model GPU memory access and time CPU matmul baselines, and model a naive matmul and compare it with measured Apple GPU ceilings |
| 75 | 2026-11-18 | Profile the naive matmul and name its top bottleneck |
| 76 | 2026-11-19 | Tile the matmul and compare the naive, tiled and vendor rates |
| 77 | 2026-11-20 | Apply a GPU performance checklist and record the speedup of each step |
| 78 | 2026-11-21 | Speed up a sum reduction step by step and compare three scans |
| 79 | 2026-11-22 | Port the matmul to Triton and fuse a softmax on the Apple GPU |
| 80 | 2026-11-23 | Read the Triton compiler output and fuse LLM layers on the Apple GPU |
| 81 | 2026-11-24 | Check flash attention in the Triton interpreter and time it on the Apple GPU |
| 82 | 2026-11-25 | Compile for Tensor Cores in CI and time the Apple GPU matrix path |
| 83 | 2026-11-26 | Simulate ring and tree all-reduce and time gloo on one CPU |
| 84 | 2026-11-27 | Check DDP gradient buckets and model ZeRO memory on one CPU |
| 86 | 2026-11-29 | Page the KV cache and time paged attention on the Apple GPU |
| 87 | 2026-11-30 | Simulate prefix caching and load-test the local decode loop |
| 88 | 2026-12-01 | Measure speculative decoding on the local decode loop and model its gain |
| 89 | 2026-12-02 | Model a radix prefix cache and measure prefix KV reuse on the local serving path |
| 90 | 2026-12-03 | Check the inference platform release and count the first 90 days in git |

## License

The code in this learning repository is available under the MIT License.
