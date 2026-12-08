# Project 3 release report: the inference platform

Project 3 of this repository is an inference platform. It is a set of
separate labs from Days 48, 70, 73 and 86 to 89, not one program. Each lab
has its own command. This report gives the parts and their connections, a
clean-environment audit, a short demo, the definition of done and the open
gaps.

The Day 90 code adds one program with four commands:

- `gates` checks the evidence of the ten definition-of-done conditions.
- `audit` builds the wheel (the package file) of the commit. It installs the
  wheel in a new virtual environment (venv) with numpy only. Then it runs
  the platform components in that venv and writes a sealed report.
- `verify` checks an audit report again, with no new run.
- `demo` kills and restarts a local server, exports its telemetry and checks
  both in some seconds.

The four commands use no GPU and start no vLLM, SGLang or cloud instance.

## The parts

- Day 48: bounded CPU serving. `ddp_http.BoundedHTTPServer` sends each
  request to `ddp_service.GenerationService`, which generates tokens with
  torch. See [serving-reliability.md](serving-reliability.md).
- Day 70: serving recovery. A supervisor starts a loopback HTTP server as a
  child process. During the client load, the experiment kills the server
  process with SIGKILL. Then the supervisor starts a new server process. See
  [serving-failure-recovery.md](serving-failure-recovery.md).
- Day 70: worker recovery. A controller kills a worker process. Then it
  starts the work again from the last checkpoint. See
  [project1-release.md](project1-release.md).
- Day 73: offline telemetry. Two exports read the two Day 70 run
  directories. They write Prometheus text and rules, and OTLP/JSON spans. A
  third command writes a Grafana dashboard from its config only. See
  [telemetry-metrics.md](telemetry-metrics.md) and
  [telemetry-traces-dashboards.md](telemetry-traces-dashboards.md).
- Day 86: an exact block manager of a paged KV cache and a declared waste
  model. See [paged-kv-cache-lab.md](paged-kv-cache-lab.md).
- Day 86: paged attention decode on the Apple GPU. See
  [metal-paged-attention-lab.md](metal-paged-attention-lab.md).
- Day 87: a CPU simulator of prefix caching and a declared model of
  disaggregated prefill. See
  [prefix-cache-disaggregation-lab.md](prefix-cache-disaggregation-lab.md).
- Day 87: a load test of the local serving path. See
  [serve-load-test-lab.md](serve-load-test-lab.md).
- Day 88: exact formulas, an exact proof and a declared cost model of
  speculative decoding. See
  [speculative-decoding-theory-lab.md](speculative-decoding-theory-lab.md).
- Day 88: speculative decoding on the local decode path. See
  [speculative-decoding-lab.md](speculative-decoding-lab.md).
- Day 89: a CPU simulator of a radix prefix cache and of cache-aware
  scheduling. See
  [radix-cache-scheduling-lab.md](radix-cache-scheduling-lab.md).
- Day 89: prefix KV reuse with a radix tree on the local serving path. See
  [radix-serve-lab.md](radix-serve-lab.md).

## Architecture

Each box names a class or a function of `src/ai_journey`, a set of run
directories, or files that the code writes. The title of a group gives the
days and the packages that the code of the group imports. A test reads this
diagram and checks each name, group and arrow against the code.

```mermaid
flowchart TB
  subgraph sim ["Torch-free simulators, Days 86 to 89"]
    FS["paged_kv_scheduler.FcfsScheduler"]
    BM["paged_kv_blocks.BlockManager"]
    KM["prefix_cache_lifecycle.KVCacheManager"]
    BP["prefix_cache_blocks.BlockPool"]
    RCM["radix_cache_tree.RadixCacheManager"]
    SC["spec_theory_simulation.simulate_cell"]
  end
  subgraph measured ["Measured labs with torch, Days 86 to 89"]
    SE["serve_load_engine.SlotEngine"]
    VE["spec_decode_engine.VerifyEngine"]
    RSE["radix_serve_engine.RadixSlotEngine"]
    DLM["transformer_lab.DecoderLanguageModel"]
    MPR["metal_paged_runtime.MetalPagedRuntime"]
  end
  subgraph day48 ["Day 48 HTTP service with torch"]
    BHS["ddp_http.BoundedHTTPServer"]
    GS["ddp_service.GenerationService"]
    GT["ddp_generation.generate_tokens"]
  end
  subgraph day70 ["Day 70 recovery labs, standard library only"]
    SRE["serving_recovery_experiment.run_serving_recovery_experiment"]
    SUP["serving_recovery_supervisor.ServingSupervisor"]
    RHS["serving_recovery_server.RecoveryHTTPServer"]
    SM["serving_recovery_model.ServingModel"]
    WRE["recovery_experiment.run_recovery_experiment"]
    RUNS["serving and worker run directories"]
  end
  subgraph day73 ["Day 73 telemetry files, standard library only"]
    BME["telemetry_metrics_report.build_metrics_export"]
    BTE["telemetry_traces_report.build_trace_export"]
    BDA["telemetry_dashboard_report.build_dashboard_artifact"]
    PROM["metrics.prom, rules.yml"]
    OTLP["traces.otlp.json"]
    DASH["dashboard.json"]
  end
  NOTE["No HTTP server imports an engine or a simulator"]
  FS -->|uses| BM
  KM -->|uses| BP
  VE -->|is a subclass of| SE
  RSE -->|is a subclass of| SE
  SE -->|runs| DLM
  BHS -->|uses| GS
  GS -->|uses| GT
  SRE -->|uses| SUP
  SUP -->|starts and restarts| RHS
  RHS -->|uses| SM
  SRE -->|writes| RUNS
  WRE -->|writes| RUNS
  RUNS --> BME
  RUNS --> BTE
  BME -->|writes| PROM
  BTE -->|writes| OTLP
  BDA -->|writes| DASH
```

The diagram shows these facts of the code:

- `VerifyEngine` and `RadixSlotEngine` are subclasses of `SlotEngine`. The
  three engines run the `DecoderLanguageModel` of this repository with
  torch.
- The two HTTP servers import no engine and no simulator. The engines and
  the simulators import no HTTP server. So no HTTP server of this
  repository runs the Day 86 to 89 code.
- The Day 48 code and the Day 70 code do not import each other.
- The Day 73 exports check each Day 70 run with the Day 70 verifiers. They
  convert a run only when its check passes.
- The radix prefix reuse lab makes its requests with the Day 87 workload
  code.

## Run the commands

Run each command from the top directory of a source checkout. Put
`PYTHONPATH=src` in front of each command. The parser uses the program name
`ai-journey-platform`. An install of the package adds a console script of
that name, and it runs the same commands.

First, make a wheelhouse with one numpy wheel. Use the Python of the audit,
so that pip gets a wheel for that Python and that platform:

```bash
python -m venv /tmp/numpy-pip
/tmp/numpy-pip/bin/python -m pip download --no-deps --only-binary=:all: \
  --disable-pip-version-check --dest /tmp/numpy-wheelhouse numpy==1.26.4
```

The recorded audit used a wheelhouse that these two commands made, with
other paths. On the audit host, pip took the wheel from its cache. Then run
the four commands:

```bash
python -m ai_journey.platform_release_cli gates \
  --config config/day-90-definition-of-done.json
python -m ai_journey.platform_release_cli audit \
  --config config/day-90-platform-release.json \
  --output /tmp/ai-journey-platform-audit --find-links /tmp/numpy-wheelhouse
python -m ai_journey.platform_release_cli verify \
  --report /tmp/ai-journey-platform-audit/platform-audit.json \
  --config config/day-90-platform-release.json
python -m ai_journey.platform_release_cli demo \
  --output /tmp/ai-journey-platform-demo
```

The `audit` command needs git and a Python with `ensurepip` and the `build`
and `setuptools` packages. Its output directory must be new or empty and
outside the repository. The path must use only letters, digits, `.`, `_`,
`-` and `/`.

With `--find-links`, pip installs numpy from that wheelhouse with
`--no-index`. Without `--find-links`, pip installs numpy from the index of
the config, `https://pypi.org/simple`. That needs a network.

The exit codes of the four commands:

- 0: the command succeeded.
- 1: an evidence item is missing, or an audit step, a demo component or a
  check failed.
- 2: the command line is not valid, or an input file cannot be read or is
  not valid.
- 3: the command did not run. Git is not on `PATH`, or a git command did
  not finish in 120 s. Or the root is not the top directory of a git work
  tree, or `git ls-files` failed. Or the Python has no `build` package, no
  `setuptools` package, no `ensurepip` or no tarfile data filter.
- 130: a SIGINT stopped the command.

When a step fails, `audit` still writes the report and prints its summary
line. Then the check of the report fails, and the command exits 1.

The CI job `platform-release-contracts` runs the tests of this release on
Linux with NumPy and CPU-only torch. It checks out the full history, and it
fails when a test skips. Then the installed command checks the gates,
verifies the two recorded audit reports and runs the demo. The job does not
run `audit`.

## What the audit does

The audit does 7 setup steps:

1. `source-archive`: `git archive` exports HEAD into `{output}/source`. So
   no local change of the checkout gets into the wheel.
2. `build-wheel`: `python -m build --wheel --no-isolation` builds the wheel
   of that source. `SOURCE_DATE_EPOCH` holds the commit time.
3. `create-venv`: `python -m venv` makes a new venv with no system site
   packages.
4. `install-wheel`: pip installs the wheel with `--no-deps` and
   `--no-index`.
5. `install-numpy`: pip installs `numpy>=1.24,<2`, the requirement of the
   config.
6. `probe-isolation`: a probe runs in the new venv. It checks that the venv
   loads its own copies of `ai_journey` and numpy, and that torch is not
   importable.
7. `pip-freeze`: `pip freeze --all` lists the packages of the new venv.

Then the audit runs the 22 component steps of
`config/day-90-platform-release.json` in their order. Each step runs a
console script of the new venv in `{output}/work`. The environment of the
step holds only `HOME`, `PATH`, `PIP_CONFIG_FILE`, `PYTHONUTF8` and
`TMPDIR`. A step passes when it exits 0 and its last line passes the checks
of the config.

The seal column gives the first 8 hex digits of the pinned seal of each
component. The tests of the Day 86 to 89 labs pin the seals of those labs.
The Day 73 seal is the seal of the dashboard report, and only the two
dashboard steps have it. No Day 73 test pins that seal. A test of this
release builds the dashboard again and checks that seal.

| Component | Steps | What the steps do | Seal |
|---|---:|---|---|
| `day-86-paged-kv` | 2 | write a report, then check it | `886ac519` |
| `day-87-prefix-cache` | 2 | write a report, then check it | `b1b9c10b` |
| `day-88-spec-theory` | 2 | write a report, then check it | `33107336` |
| `day-89-radix-cache` | 2 | write a report, then check it | `479c37aa` |
| `day-87-serve-load` | 1 | check the recorded report | `3df3156e` |
| `day-88-spec-decode` | 1 | check the recorded report | `9af97734` |
| `day-89-radix-serve` | 1 | check the recorded report | `7b8c30fc` |
| `day-86-metal-paged` | 1 | check the recorded report | `870913ae` |
| `day-70-serving-recovery` | 2 | run, then check the run | none |
| `day-70-worker-recovery` | 2 | run, then check the run | none |
| `day-73-telemetry` | 6 | export, then check each export | `6ebb4c79` |

The four measured labs need torch for a run, and the new venv has no torch.
So the audit does not measure them again. It checks the recorded report of
each lab, which the tests of that lab pin. The audit does not run the Day 48
service.

The serving run step needs `verified` and `recovered` to be true,
`requests` to be 48 and `duplicate_executions` to be 0. The Day 70 server
does not deduplicate keys, so a kill can make a retry run a request again.
In that case, the serving run step fails, and the audit exits 1. The demo
accepts any count of duplicate executions.

A step runs only when each step that it needs passed. Each setup step needs
the setup steps before it. Each component step needs all setup steps and
the steps of its `after` list. A step that cannot run gets the status
`skipped` and a reason such as `install-numpy did not pass`. The audit
prints each step, also a failed or a skipped step.

The report keeps the last stdout line and the last stderr line of each
step. In these lines, each root path becomes its name, such as `{output}`,
`{venv}` or `{source}`. `{output}/logs` keeps the full output of each step.

The report seal is the `report_sha256` field: the SHA-256 of the canonical
JSON of the report without that field. It is not the SHA-256 of a file. The
verifier reads the report strictly and checks the seal, the config, and the
argv and the environment of each step. Then it derives each status and the
summary again from the raw facts and compares the canonical bytes. The
verifier also reads each last line, the probe, the pip freeze and the
summary again with its own code. It derives the status, the reason and the
seal of each step, the environment and the summary again. Then it compares
the canonical bytes of these values with the report. So one fault in the
checks of the audit cannot make a bad report pass.

## The recorded audit

A test pins one real audit of commit `bcbe8a37`. That commit adds the
demo. The later commits of this release do not change the audit plan. But
they change files in `src`: the verifier, the report parsers and some
docstrings. The release also adds the `retro_*` modules of the Day 90
retrospective lab. The later commits also change tests, docs and the
definition of done. So no
recorded audit is of the last commit of this release. A build of the last
commit gives a wheel with another SHA-256.

`tests/test_platform_release_recorded.py` keeps the canonical report as
`RECORDED_AUDIT_JSON` and a second audit of the same commit as
`SECOND_AUDIT_JSON`. Its tests check both reports, also in a Python that
blocks numpy and torch.

The audit ran on 2026-12-07 under the shared timing lock of the host. The
checkout was clean. Pip used no index. It installed the wheel from
`{output}/dist` and numpy from the local wheelhouse. The report records
these facts:

| Fact | Recorded value |
|---|---|
| Commit | `bcbe8a37257350c6899e609f219d6f4ad53b1398` |
| Tree | `a4706edabb0c058ffbfddf41c54af8b585c8c94d` |
| Dirty entries | 0 |
| System | Darwin 27.2.0, `macOS-27.2.1-arm64-arm-64bit` |
| CPU | Apple M3 Pro, arm64, 11 CPUs |
| Memory | 19327352832 bytes (18 GiB) |
| Audit Python | CPython 3.11.14 in a venv |
| Build tools | build 1.2.2.post1, setuptools 84.2.1 |
| Wheel | `ajay_ai_journey-0.1.0-py3-none-any.whl`, 2950334 bytes |
| numpy wheel | `numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl`, 13997127 bytes |
| New venv | `numpy==1.26.4`, `pip==24.0`, `setuptools==79.0.1` |
| Torch in the new venv | no |
| Start | 2026-12-07T08:14:02Z |
| End | 2026-12-07T08:14:49Z |
| Load averages before | 3.0, 3.05, 3.67 |
| Load averages after | 2.95, 3.05, 3.64 |

The SHA-256 of the wheel file is
`2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d`.
The SHA-256 of the numpy wheel file is
`edd8b5fe47dab091176d21bb6de568acdd906d1887a4584a15a9a96a1dca06ef`.

The report states its own boundary: "One host ran this audit on one commit,
with CPU code paths only. The new environment held the wheel, numpy and the
pip tools, and no torch. The audit verified the recorded measured reports
again, but it did not measure them again."

The `audit` command printed these lines. Here `{output}` stands for the
output directory of the run. In each block of command output, a line that
starts with four spaces continues the line above it.

```text
step id=source-archive status=passed exit=0 seconds=0.61
step id=build-wheel status=passed exit=0 seconds=9.59
step id=create-venv status=passed exit=0 seconds=2.12
step id=install-wheel status=passed exit=0 seconds=2.19
step id=install-numpy status=passed exit=0 seconds=1.5
step id=probe-isolation status=passed exit=0 seconds=2.0
step id=pip-freeze status=passed exit=0 seconds=0.43
step id=paged-kv-waste status=passed exit=0 seconds=2.58
step id=paged-kv-verify status=passed exit=0 seconds=1.04
step id=prefix-cache-disaggregate status=passed exit=0 seconds=2.1
step id=prefix-cache-verify status=passed exit=0 seconds=0.85
step id=spec-theory-cost status=passed exit=0 seconds=1.27
step id=spec-theory-verify status=passed exit=0 seconds=0.59
step id=radix-cache-schedule status=passed exit=0 seconds=9.42
step id=radix-cache-verify status=passed exit=0 seconds=4.15
step id=serve-load-verify-recorded status=passed exit=0 seconds=0.7
step id=spec-decode-verify-recorded status=passed exit=0 seconds=0.67
step id=radix-serve-verify-recorded status=passed exit=0 seconds=0.77
step id=metal-paged-verify-recorded status=passed exit=0 seconds=0.86
step id=serving-recovery-run status=passed exit=0 seconds=1.29
step id=serving-recovery-verify status=passed exit=0 seconds=0.08
step id=worker-recovery-run status=passed exit=0 seconds=0.73
step id=worker-recovery-verify status=passed exit=0 seconds=0.06
step id=telemetry-metrics-export status=passed exit=0 seconds=0.72
step id=telemetry-metrics-verify status=passed exit=0 seconds=0.08
step id=telemetry-traces-export status=passed exit=0 seconds=0.76
step id=telemetry-traces-verify status=passed exit=0 seconds=0.09
step id=telemetry-dashboard status=passed exit=0 seconds=0.08
step id=telemetry-dashboard-verify status=passed exit=0 seconds=0.07
platform_audit=941a67e8c97b04efc17aa845d780f69058d8c3c8483e863331ea555540d0a570
    steps=29 passed=29 failed=0 skipped=0 pinned_seals=14/14 isolated=true
    wheel_sha256=2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d
    report={output}/platform-audit.json
```

All 29 steps passed, and all 14 pinned seals matched. The step times add up
to 47.4 s. The slowest steps were `build-wheel` at 9.59 s and
`radix-cache-schedule` at 9.42 s.

The `verify` command printed this line for the report:

```text
verified_platform_audit=
    941a67e8c97b04efc17aa845d780f69058d8c3c8483e863331ea555540d0a570 steps=29
    passed=29 pinned_seals=14/14 commit=bcbe8a372573
    wheel_sha256=2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d
    numpy_source=find-links isolated=true
```

A second audit of the same commit ran from 19:06:04 to 19:07:03 UTC. It
ran on 2026-12-07 in a new clone of the branch, under the same lock. Its
seal is different, because its times are different. Its wheel has the same
SHA-256, so the two builds of the commit gave the same wheel on this host.
The test pins this report too, and the verifier accepts it. The audit
printed this summary line:

```text
platform_audit=ca77df1c358f2a2968979aabaa5174d860adf0b5f2c0261674f265e42f8498bf
    steps=29 passed=29 failed=0 skipped=0 pinned_seals=14/14 isolated=true
    wheel_sha256=2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d
    report={output}/platform-audit.json
```

An earlier second audit ran from 08:15:00 to 08:15:48 UTC. It printed the
same wheel SHA-256, but its report file was not kept.

## The demo

The demo runs the Day 70 serving and worker recoveries and the Day 73
exports. It checks each run and each export with its verifier. The demo
calls the `main` function of each lab command in the process of the demo.
So it runs the code of the checkout in the Python of the command, not in a
new venv. When torch is importable, the demo also runs
`config/day-90-demo-radix-serve.json`. That file is the tiny CPU config of
the radix prefix reuse job of CI.

The demo on 2026-12-07 at 08:18 UTC printed these lines, with torch
importable:

```text
demo serving: requests=48 succeeded=48 failed=0 attempts=56 failed_attempts=8
    duplicate_executions=0
demo fault: signal=SIGKILL after_acknowledged=16 server_lifetimes=2
demo recovery_ms: detection=8.276 restart=106.53 slo_recovery=192.621
    unavailability=187.946
demo worker: work_items=20 final_items=20 omitted=0 duplicated_committed=0
    killed_exit_code=-9
demo metrics: families=28 series=45 samples=171 recording_rules=3
    alerting_rules=11 firing_alerts=0
demo traces: spans=117 traces=2
demo dashboard: panels=7 targets=12
demo verified: serving=true worker=true metrics=true traces=true dashboard=true
demo radix-serve: radix_serve_measurement=
    12843e2985db356ebe217e88889e5e0da8455d43320e8aabc486613471792feb devices=cpu
    skipped=none timed_passes=72 checked_passes=96 checked_sequences=384
    mismatched_sequences=0 scope=local_engine_this_host load_before=3.17,3.15,3.55
    load_after=3.17,3.15,3.55 sglang=false vllm=false cuda=false nvidia_gpu=false
    cloud_instance=false
demo boundary: one CPU host and 127.0.0.1 only. No Prometheus server,
    OpenTelemetry collector or Grafana read these files.
platform_demo passed=true seconds=2.65
```

These values can change from run to run: the attempt counts, the duplicate
executions, the span count, the times and the radix-serve seal. The traces
have one span for each attempt, one span for each request and 13 more spans.
Without torch, the radix-serve line is:

```text
demo radix-serve: skipped, torch is not importable in this Python
```

## Definition of done

`config/day-90-definition-of-done.json` holds the ten conditions in the
exact words of the governance file. Each status is a claim of that file.
`gates` checks each evidence item of each condition in the checkout: a
tracked file, a CI job or a quote. The `release_rule` field of the config
holds the release rule of the governance file:

```text
The artifact is not done if results cannot be reproduced from a clean
    environment, failed runs are hidden, hardware details are missing, or the
    report makes a larger claim than the experiment tests.
```

The `gates` command printed this summary line in this checkout:

```text
gates conditions=10 met=3 partly_met=5 not_met=2 evidence=61/61 missing=0
    holds=true
```

| Id | Condition | Status |
|---:|---|---|
| 1 | Small PyTorch transformer, open data | met |
| 2 | Determinism, tests, gradients, restart | met |
| 3 | Three controlled configurations | met |
| 4 | Real multi-GPU run on NVIDIA GPUs | not-met |
| 5 | Serve a model with vLLM or SGLang | not-met |
| 6 | Serving and recovery measurements | partly-met |
| 7 | Injected failure and recovery | partly-met |
| 8 | OpenTelemetry, Prometheus, Grafana | partly-met |
| 9 | LoRA against full fine-tuning | partly-met |
| 10 | Reproducible release package | partly-met |

The first commit of this release adds the config, with condition 10 not
met. The later commits add the clean-environment audit, this report with its
diagram, and the demo. So the config now scores condition 10 as partly met.
Conditions 4 and 5 stay not met. The config states this gap for condition
10:

```text
One macOS host ran the clean-environment audit, with CPU code paths only. No Linux
    host ran it. The recorded audit is of an earlier commit of this release, not
    of its last commit. No lockfile, container or constraints file pins the build
    tools or the Python. The new environment has no torch, so the audit does not
    measure the engines again. Two guides name run commits that are not on the
    main branch: d6abe0fe and f456515e. The labs ran on a CPU and an Apple GPU
    only, with no vLLM, SGLang or NVIDIA run. The LoRA and fine-tuning data are
    fixtures that the repository wrote, not public data. The repository has no
    public release tag.
```

The config also states a gap for each condition, also for the three
conditions that are met.

## Compute cost

The audit, the demo and the tests of this release ran on the CPU of one
existing host. No cloud instance and no paid GPU ran. So the external cloud
and GPU spend is 0 rupees. `docs/project1-release.md` gives the same figure
for the checked-in CPU fixtures. Nobody metered the host, its electricity or
the engineering time. So the total cost in rupees is unknown. Project 1
states the same limit: "a total INR cost is unavailable and is not
inferred".

## What went wrong

- The first isolation probe resolved the symbolic link of the venv Python.
  So it found the base Python and put the executable outside the venv. Now
  the probe resolves only the directory of the executable.
- The first demo test accepted only the line
  `demo traces: spans=117 traces=2`. Four runs of the test suite failed on
  commits that have this test. At commits `bcbe8a37`, `04d189fd` and
  `f456ba26`, the test printed `demo traces: spans=119 traces=2`. The log of
  the failed run at commit `6a49ad5a` was not kept, so its cause is unknown.
  Nine more runs at that commit passed. Each attempt adds one span, and the
  attempt count changes from run to run. Commit `a44f7944` changes the test.
  Now it checks that the span count is the attempt count plus the request
  count plus 13. The four commits before it keep the old test, so their
  tests can still fail.
- The first demo test also accepted only `duplicate_executions=0`. A kill
  can make a retry run a request again. So now the demo test accepts any
  count of duplicate executions. The audit plan still needs 0, so a run
  with a duplicate execution fails the audit.
- In the recorded audit, `install-numpy` exited 0, but pip wrote a line that
  starts with `ERROR: pip's dependency resolver` to stderr. The wheel
  declares torch and matplotlib, and the audit leaves both out with
  `--no-deps`. The log ends with these two lines, and the report keeps the
  last one:

```text
ajay-ai-journey 0.1.0 requires matplotlib<4,>=3.7, which is not installed.
ajay-ai-journey 0.1.0 requires torch<3,>=2.2, which is not installed.
```

## What remains blocked

This release does not close these gaps. Each quote comes from the named
file:

- From `docs/project1-release.md`: "The current environment does not
  provide the required real NVIDIA multi-GPU run, utilization and memory
  measurements, or distributed worker-failure trace."
- From `docs/project1-release.md`: "The repository has bounded serving
  controls and CPU measurements, but no verified vLLM or SGLang deployment
  on supported GPU hardware."
- From `docs/project1-release.md`: "It does not substitute for the
  model-serving or multi-GPU milestone."
- From `docs/nvidia-preflight.md`: "Even a passed preflight retains
  `training_executed`, `gpu_kernel_executed`, and `collective_executed` as
  false."
- From `README.md`: "Ajay must still install vLLM and serve a 1B model
  locally."
- From `docs/serving-failure-recovery.md`: "Network partitions, slow disks,
  GPU faults and multi-replica failover are not exercised."
- From `README.md`: "No Prometheus server scraped the metrics, no
  OpenTelemetry collector received the traces and no Grafana imported the
  dashboard."
- From `docs/project1-release.md`: "The Project 1 training fixtures
  demonstrate reproducibility and failure handling, not useful
  pretrained-model quality or production readiness."
- From `docs/project1-release.md`: "Recovery time depends on this host and
  workload."
- From `README.md`: "Ajay must still run nccl-tests on a rented multi-GPU
  host and compare its busbw with this model."
- From `README.md`: "Ajay must still train a model with DDP on 2 GPUs with
  NCCL, measure the scaling efficiency and explain why it is not 2x."
- From `README.md`: "Ajay must still start a real vLLM server on a GPU
  instance. Ajay must still load-test it at 3 batch sizes for TTFT,
  tokens/sec and cost per million tokens."
- From `README.md`: "Ajay must still enable speculative decoding in a real
  vLLM server and measure the latency on his own workload."
- From `README.md`: "Ajay must still benchmark vLLM against SGLang on the
  same model and the same hardware, and publish the comparison."
- From `docs/ai-infrastructure-program-ledger.md`: "This milestone provides
  no NVIDIA, CUDA, NCCL, multi-GPU, multi-node, bandwidth, throughput,
  latency, measured utilization, memory, cost, production-readiness,
  lecture-completion, manual-exercise, or learner-understanding evidence."

Two more statements have sentences that are longer than the sentences of
this report. This block gives them word for word. Each one starts with the
name of its file:

```text
README.md: What went wrong: this environment still lacks the required real
    NVIDIA multi-GPU run, GPU utilization and memory measurements, verified vLLM
    or SGLang deployment, and a distributed or GPU serving failure trace.
docs/project1-release.md: Ajay still needs to run the GPU and serving milestone
    with a hardware/software manifest, exact commands, utilization, memory,
    throughput, p50/p95/p99 latency, cost, injected failure, checkpoint or data
    loss, and measured recovery time. The interpretability video, personal
    write-up, and public blog post also require learner-authored evidence and
    are not claimed by this repository change.
```

## Limitation checklist

- [x] The audit builds the wheel of a clean commit and installs it in a new
  venv with numpy only.
- [x] All 29 steps of the recorded audit passed, and all 14 pinned seals
  matched.
- [x] Two audits of one commit built wheels with the same SHA-256. A test
  pins both reports.
- [x] A test pins the recorded report. The report passes its check in a
  Python that blocks numpy and torch.
- [x] A test checks each name, group and arrow of the diagram against the
  code.
- [x] The demo kills and restarts a local server. Then it exports and checks
  the telemetry of the run.
- [x] The README Quick start installs the package before it runs the
  console scripts.
- [ ] No lockfile, constraints file or container pins the build tools or
  the Python. The report records their versions only.
- [ ] One macOS host ran the audit. No Linux host ran it. Tests with
  stand-in files cover the Linux host facts.
- [ ] The new venv has no torch. So the audit does not measure the engines
  again, and it does not run the Day 48 service or the Metal kernel.
- [ ] The demo runs in the Python of the checkout, not in a new venv.
- [ ] The recorded audit is of an earlier commit of this release, not of its
  last commit. The later commits change the verifier, the report parsers
  and some docstrings.
- [ ] Two guides name run commits that are not on the main branch.
- [ ] Nothing in this repository runs NVIDIA GPUs, CUDA, vLLM or SGLang.
- [ ] No Prometheus server, OpenTelemetry collector or Grafana reads the
  telemetry files.
- [ ] The repository has no public release tag.
- [ ] The LoRA and fine-tuning data are fixtures that this repository
  wrote, not public data. So the release does not use only public,
  independently produced material.
