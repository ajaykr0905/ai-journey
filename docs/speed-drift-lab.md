# Speed drift: replica speeds that change during the run

The replica speeds lab and the learned speeds lab give each replica one
slowdown factor for the whole run. A real replica can change its speed
during a run. A host can get a busy neighbour, a GPU can throttle, or a
slow host can come back to full speed. This lab changes the factors of a
fleet one time, at the arrival of request 500 of 1000. It shows which
policies follow the change and which policies keep the old speeds.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 1000 requests gets one of them with a seeded uniform draw.
3. Each scenario has a fleet of four replicas before the change and one
   after the change. In `slow-down`, the fleet 1-1-1-1 becomes 1-1-1-4.
   In `recovery`, the fleet 1-1-1-4 becomes 1-1-1-1. In `move`, the fleet
   1-1-1-4 becomes 4-1-1-1, so the slow replica moves to another host.
4. For each scenario and load, it draws the 1000 open-loop arrivals of
   the fleet 1-1-1-4 of the speeds lab. Each scenario has the capacity of
   that fleet in one of its two phases.
5. It sends the arrivals with four reference policies. Then it sends
   them with four learned policies, for each alpha.
6. It gives each result for the whole run and for the two phases before
   and after the change.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
their factors, the change and the balancer are a model. The service times
are recorded values from one Apple host. No NVIDIA GPU or vLLM ran for
this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.drift_cli report \
  --config config/drift.json \
  --output /tmp/drift.json
PYTHONPATH=src python -m ai_journey.drift_cli verify \
  --config config/drift.json \
  --report /tmp/drift.json
```

The parser uses the program name `ai-journey-drift`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. For each row, it prints one
  reference line with the mean wait after the change of each reference
  policy. Then it prints one learned line for each alpha, with the mean
  wait and the p99 sojourn time after the change of each learned policy.
  Then it prints the seal last. With `--output`, it checks the report
  with the verifier and then writes the file. A refused output prints no
  line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, alphas and
  policies.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals, service and percentiles: the rules of the replica speeds lab.
  The percentiles are the nearest rank, as in the latency tails lab.
- Change: the change time `T = a[k]` is the arrival of the change request
  `k = 500`. Replica `r` serves request `i` in `s[i] * before[r]` ns if
  `start[i] < T`, and in `s[i] * after[r]` ns if not. A request in service
  at `T` keeps its work time.
- Load: the load uses the fleet with the smaller capacity, so no phase has
  a load above the target. Each scenario here has the capacity 13/4.
- Phases: the phase `before` holds the requests with `a[i] < T`, and the
  phase `after` holds the other requests.
- Response and estimate: the rules of the learned speeds lab. At `a[i]`,
  the balancer has the responses with `finish[j] <= a[i]`. Each later value
  sets `e[r] = e[r] + round(alpha * (v - e[r]))`. A replica that gets no
  request sends no response, so its estimate does not move.

The four reference policies do not learn from the responses:

- `stale-weighted-round-robin`: the smooth weighted round-robin of nginx
  with the weights of the fleet before the change, for the whole run. An
  operator set these weights one time.
- `shortest-queue`: the replica with the fewest requests. It does not know
  the factors, so the change does not change its rule.
- `stale-expected-delay`: the replica with the least `(c[r] + 1) *
  before[r]`, with the factors before the change for the whole run.
- `current-expected-delay`: the replica with the least `(c[r] + 1) *
  f[r]`, with `f` the factors at the arrival. It knows the change at
  once, so it is the best case of a balancer that knows the speeds.

The four learned policies do not know the factors or the change:

- `learned-expected-delay`: the replica with the least `(c[r] + 1) *
  e[r]`, with `e[r]` the EWMA of the work times of replica `r`.
- `learned-weighted-round-robin`: the smooth weighted round-robin with the
  weight `max(1, round(10**6 * min(e) / e[r]))`. Each weight is at least
  1, so each replica gets some requests.
- `peak-ewma`: the replica with the least `(c[r] + 1) * e[r]`, with `e[r]`
  the peak EWMA of the response times.
- `probed-expected-delay`: learned expected delay, but the request `i`
  with `i mod P = P - 1` is a probe, with `P = 50`. A probe goes to the
  replica whose last response has the least finish, and a replica with no
  response comes first.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 1000 drawn service
times have a mean of 990435.5 ns. The service times are the same as in
the replica speeds lab.

## The reference policies

Each value is the mean wait in ns over the 500 requests before the change.

| Scenario | Load | Stale weighted round-robin | Shortest queue | Stale expected delay | Current expected delay |
|---|---|---|---|---|---|
| slow-down | 0.5 | 59548.3 | 51493.2 | 51493.2 | 51493.2 |
| slow-down | 0.8 | 148285.7 | 149198.8 | 149198.8 | 149198.8 |
| slow-down | 0.95 | 352157.2 | 320074.9 | 320074.9 | 320074.9 |
| recovery | 0.5 | 141009.1 | 123636.2 | 192059.2 | 192059.2 |
| recovery | 0.8 | 421832.4 | 341278.9 | 597162.6 | 597162.6 |
| recovery | 0.95 | 1265130.0 | 1181776.6 | 1453545.8 | 1453545.8 |
| move | 0.5 | 141009.1 | 123636.2 | 192059.2 | 192059.2 |
| move | 0.8 | 421832.4 | 341278.9 | 597162.6 | 597162.6 |
| move | 0.95 | 1265130.0 | 1181776.6 | 1453545.8 | 1453545.8 |

Each value is the mean wait in ns over the 500 requests after the change.

| Scenario | Load | Stale weighted round-robin | Shortest queue | Stale expected delay | Current expected delay |
|---|---|---|---|---|---|
| slow-down | 0.5 | 25461488.0 | 82395.2 | 82395.2 | 161117.8 |
| slow-down | 0.8 | 40356511.8 | 1129733.3 | 1129733.3 | 1442580.2 |
| slow-down | 0.95 | 43920843.4 | 2738667.2 | 2738667.2 | 3334715.6 |
| recovery | 0.5 | 126366.9 | 36366.1 | 161117.8 | 36366.1 |
| recovery | 0.8 | 1264607.7 | 316786.9 | 1193834.6 | 316661.2 |
| recovery | 0.95 | 3127983.4 | 805493.6 | 2265498.1 | 786632.8 |
| move | 0.5 | 44368507.1 | 223806.7 | 848454.2 | 161117.8 |
| move | 0.8 | 63372815.5 | 1436098.4 | 4014760.6 | 1256935.8 |
| move | 0.95 | 68813699.2 | 3172173.7 | 7183031.4 | 3017016.2 |

Each value is the p99 sojourn time in ns over the 500 requests after the
change.

| Scenario | Load | Stale weighted round-robin | Shortest queue | Stale expected delay | Current expected delay |
|---|---|---|---|---|---|
| slow-down | 0.5 | 201715164 | 6621164 | 6621164 | 2935043 |
| slow-down | 0.8 | 320639164 | 11813508 | 11813508 | 7115626 |
| slow-down | 0.95 | 347149164 | 27619664 | 27619664 | 11798960 |
| recovery | 0.5 | 2548168 | 2239374 | 2935043 | 2239374 |
| recovery | 0.8 | 8782877 | 3384460 | 5687626 | 3384460 |
| recovery | 0.95 | 15688249 | 4747666 | 8419122 | 4747666 |
| move | 0.5 | 283444652 | 9042328 | 14478168 | 2935043 |
| move | 0.8 | 405180613 | 15780504 | 26459289 | 6558583 |
| move | 0.95 | 433230613 | 28036376 | 53811528 | 11220957 |

- Before the change, the reference policies of `recovery` and `move` have
  the same mean waits. The two scenarios have the same fleet and the same
  arrivals before the change. At the loads 0.8 and 0.95, some requests
  arrive before the change and start after it at replica 0. These
  requests take the factor after the change, so some mean sojourn times
  before the change differ.
- In each `slow-down` row, stale expected delay has the numbers of
  shortest queue. Each factor before the change is 1, so the two
  policies make the same choices.
- After the change, stale weighted round-robin waits 13.17 to 275.38
  times as long as current expected delay in the 6 rows of `slow-down`
  and `move`.
- After the change, stale expected delay waits 2.88 to 4.43 times as long
  as current expected delay in the 3 `recovery` rows. In the 3 `move`
  rows, the range is 2.38 to 5.27.
- In the 3 `slow-down` rows, shortest queue has a shorter mean wait after
  the change than current expected delay, but a higher p99.
- After the change, current expected delay has a lower p99 than shortest
  queue in each of the 6 rows of `slow-down` and `move`. In the 3
  `recovery` rows, the two p99 values are the same.

## Evidence boundary

- `new_measurement` and `server_ran` are false.
- `replica_model`, `speed_factors_model`, `speed_change_model`,
  `balancer_model` and `service_times_recorded` are true.
- `gpu_nvidia`, `vllm` and `production_claim` are false.

## Pinned seal

The report of `config/drift.json` has the seal
`9c5b8aba83b0384f97355d04ef0b5a388abeeff5903b010f149f06729aa27ead`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
