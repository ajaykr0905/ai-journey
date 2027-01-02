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

## The learned policies

Each value is the mean wait in ns over the 500 requests before the change.

| Scenario | Load | Alpha | Learned expected delay | Learned weighted round-robin | Peak EWMA | Probed expected delay |
|---|---|---|---|---|---|---|
| slow-down | 0.5 | 0.125 | 53237.5 | 73399.7 | 72215.7 | 52177.0 |
| slow-down | 0.5 | 0.5 | 91991.9 | 85307.3 | 173366.4 | 92052.9 |
| slow-down | 0.5 | 1 | 220718.8 | 127698.7 | 348866.7 | 214207.4 |
| slow-down | 0.8 | 0.125 | 144673.3 | 159198.4 | 167289.6 | 138004.7 |
| slow-down | 0.8 | 0.5 | 184934.6 | 192520.0 | 299181.0 | 184851.0 |
| slow-down | 0.8 | 1 | 373101.2 | 333126.7 | 614321.8 | 332563.0 |
| slow-down | 0.95 | 0.125 | 325805.7 | 390628.1 | 337722.8 | 342446.7 |
| slow-down | 0.95 | 0.5 | 387343.3 | 397498.9 | 553140.9 | 373187.8 |
| slow-down | 0.95 | 1 | 605004.2 | 577873.7 | 828136.4 | 616850.2 |
| recovery | 0.5 | 0.125 | 195464.1 | 165770.5 | 193293.0 | 188556.8 |
| recovery | 0.5 | 0.5 | 249923.4 | 189181.4 | 300098.2 | 227992.4 |
| recovery | 0.5 | 1 | 349065.6 | 328997.8 | 543406.8 | 306654.3 |
| recovery | 0.8 | 0.125 | 461044.0 | 693142.0 | 493281.3 | 439407.5 |
| recovery | 0.8 | 0.5 | 569528.0 | 659004.4 | 707164.9 | 530167.8 |
| recovery | 0.8 | 1 | 843564.8 | 738854.9 | 1075362.9 | 708861.9 |
| recovery | 0.95 | 0.125 | 1267953.4 | 1923787.0 | 1327576.6 | 1171467.9 |
| recovery | 0.95 | 0.5 | 1598353.6 | 1731890.5 | 1807294.0 | 1428144.0 |
| recovery | 0.95 | 1 | 1894699.0 | 1962873.1 | 1826893.9 | 1759598.3 |
| move | 0.5 | 0.125 | 195464.1 | 165770.5 | 193293.0 | 188556.8 |
| move | 0.5 | 0.5 | 249923.4 | 189181.4 | 300098.2 | 227992.4 |
| move | 0.5 | 1 | 349065.6 | 328997.8 | 543406.8 | 306654.3 |
| move | 0.8 | 0.125 | 461044.0 | 693142.0 | 493281.3 | 439407.5 |
| move | 0.8 | 0.5 | 569528.0 | 659004.4 | 707164.9 | 530167.8 |
| move | 0.8 | 1 | 843564.8 | 738854.9 | 1075362.9 | 708861.9 |
| move | 0.95 | 0.125 | 1267953.4 | 1923787.0 | 1327576.6 | 1171467.9 |
| move | 0.95 | 0.5 | 1598353.6 | 1731890.5 | 1815935.2 | 1428144.0 |
| move | 0.95 | 1 | 1894699.0 | 1962873.1 | 1826893.9 | 1759598.3 |

Each value is the mean wait in ns over the 500 requests after the change.

| Scenario | Load | Alpha | Learned expected delay | Learned weighted round-robin | Peak EWMA | Probed expected delay |
|---|---|---|---|---|---|---|
| slow-down | 0.5 | 0.125 | 149480.8 | 166141.6 | 160500.9 | 149234.1 |
| slow-down | 0.5 | 0.5 | 199194.1 | 185296.5 | 260131.8 | 181821.5 |
| slow-down | 0.5 | 1 | 362023.4 | 435496.8 | 539796.3 | 367708.1 |
| slow-down | 0.8 | 0.125 | 1229936.0 | 2680587.1 | 1363513.2 | 1208665.0 |
| slow-down | 0.8 | 0.5 | 1417580.3 | 1674953.0 | 1589908.4 | 1329840.8 |
| slow-down | 0.8 | 1 | 1720809.0 | 1595575.7 | 2234538.3 | 1639835.6 |
| slow-down | 0.95 | 0.125 | 2897163.9 | 5165713.6 | 2923658.0 | 2982705.5 |
| slow-down | 0.95 | 0.5 | 3121474.5 | 3193788.6 | 3617316.8 | 3157770.4 |
| slow-down | 0.95 | 1 | 3969063.5 | 4637019.2 | 4025525.9 | 3479990.5 |
| recovery | 0.5 | 0.125 | 162000.0 | 71741.6 | 158988.8 | 109085.2 |
| recovery | 0.5 | 0.5 | 215060.2 | 69309.1 | 148309.6 | 76314.3 |
| recovery | 0.5 | 1 | 382943.3 | 116101.2 | 500899.5 | 226146.6 |
| recovery | 0.8 | 0.125 | 502794.0 | 423470.3 | 344398.1 | 364432.6 |
| recovery | 0.8 | 0.5 | 385191.7 | 449141.4 | 605524.2 | 370999.3 |
| recovery | 0.8 | 1 | 673839.2 | 505781.6 | 1032258.2 | 586671.6 |
| recovery | 0.95 | 0.125 | 1092134.5 | 1046751.1 | 1064053.0 | 989349.8 |
| recovery | 0.95 | 0.5 | 1219402.8 | 924920.9 | 1542527.5 | 940116.9 |
| recovery | 0.95 | 1 | 1281607.1 | 1128231.3 | 1751732.1 | 1174950.3 |
| move | 0.5 | 0.125 | 560317.7 | 233811.5 | 245526.5 | 287651.8 |
| move | 0.5 | 0.5 | 518037.5 | 173743.0 | 231099.9 | 184943.9 |
| move | 0.5 | 1 | 628082.3 | 218545.8 | 539796.3 | 389352.1 |
| move | 0.8 | 0.125 | 1366011.8 | 3868158.1 | 1533416.4 | 1262833.9 |
| move | 0.8 | 0.5 | 1561048.1 | 2138515.5 | 1771686.0 | 1295094.5 |
| move | 0.8 | 1 | 2084096.5 | 2126656.3 | 2221368.4 | 1635697.4 |
| move | 0.95 | 0.125 | 3379158.9 | 7577574.7 | 3266443.3 | 3018836.9 |
| move | 0.95 | 0.5 | 3432607.0 | 3701474.1 | 4166914.2 | 3211519.4 |
| move | 0.95 | 1 | 3843813.3 | 3230621.1 | 4517595.8 | 3458249.2 |

- Before the change, a smaller alpha gives a shorter mean wait for learned
  expected delay and for peak EWMA in each of the 9 rows. After the
  change, that is true in 7 of the 9 rows for each of the two policies.
- After the change, learned expected delay has its shortest mean wait at
  the alpha 0.5 in 2 rows. These rows are `recovery` at the load 0.8 and
  `move` at the load 0.5. A smaller alpha forgets the old speeds more slowly.
- Probed expected delay has a shorter mean wait after the change than
  learned expected delay in 8 of the 9 rows at each alpha. At each alpha,
  it is shorter in each `recovery` and `move` row.
- Shortest queue waits less after the change than each learned policy, at
  each alpha, in each `slow-down` and `recovery` row.

Each value is the p99 sojourn time in ns over the 500 requests after the
change.

| Scenario | Load | Alpha | Learned expected delay | Learned weighted round-robin | Peak EWMA | Probed expected delay |
|---|---|---|---|---|---|---|
| slow-down | 0.5 | 0.125 | 3297418 | 6621164 | 3051499 | 5030168 |
| slow-down | 0.5 | 0.5 | 3347251 | 6621164 | 3665500 | 4783832 |
| slow-down | 0.5 | 1 | 4114626 | 13718500 | 5650625 | 4790500 |
| slow-down | 0.8 | 0.125 | 6694496 | 27383836 | 8405585 | 7234500 |
| slow-down | 0.8 | 0.5 | 7978126 | 19546621 | 8205206 | 7706209 |
| slow-down | 0.8 | 1 | 10274877 | 12465836 | 19852496 | 9471376 |
| slow-down | 0.95 | 0.125 | 12062749 | 47285160 | 14078492 | 11235500 |
| slow-down | 0.95 | 0.5 | 11901080 | 20036368 | 23335328 | 12144626 |
| slow-down | 0.95 | 1 | 14099791 | 35066613 | 22488672 | 18796164 |
| recovery | 0.5 | 0.125 | 2935043 | 2248417 | 2813209 | 2548168 |
| recovery | 0.5 | 0.5 | 3051499 | 2527083 | 2866584 | 2523500 |
| recovery | 0.5 | 1 | 4114626 | 3282250 | 4867623 | 3946418 |
| recovery | 0.8 | 0.125 | 3996706 | 3874250 | 3562126 | 3627124 |
| recovery | 0.8 | 0.5 | 3685625 | 3776666 | 4423418 | 3837750 |
| recovery | 0.8 | 1 | 5483999 | 4099873 | 6227459 | 4421458 |
| recovery | 0.95 | 0.125 | 5814667 | 4883292 | 4881751 | 4755624 |
| recovery | 0.95 | 0.5 | 7198334 | 5541126 | 7793375 | 5667334 |
| recovery | 0.95 | 1 | 6938250 | 5415251 | 8088497 | 6842916 |
| move | 0.5 | 0.125 | 5475792 | 7886500 | 5367168 | 5456496 |
| move | 0.5 | 0.5 | 5367168 | 6621164 | 3225541 | 4783832 |
| move | 0.5 | 1 | 5306875 | 7139668 | 5650625 | 4790500 |
| move | 0.8 | 0.125 | 7672000 | 36034796 | 8881126 | 7122792 |
| move | 0.8 | 0.5 | 7788584 | 22778832 | 11194167 | 7611668 |
| move | 0.8 | 1 | 9709585 | 20663276 | 13900083 | 9471376 |
| move | 0.95 | 0.125 | 13507328 | 65106656 | 16589332 | 11429500 |
| move | 0.95 | 0.5 | 12766286 | 21502621 | 20881336 | 14349164 |
| move | 0.95 | 1 | 12976752 | 21196012 | 32856832 | 18796164 |

- At the alpha 0.125, probed expected delay has a lower p99 after the
  change than learned expected delay in each `recovery` and `move` row.
  In 2 of the 3 `slow-down` rows, its p99 is higher. In each `slow-down`
  row at this alpha, it sends more requests to the slow replica after the
  change than learned expected delay.

## The stale estimate after a recovery

In `recovery`, replica 3 has the factor 4 before the change and 1 after
it. Each value is for learned expected delay, except the last column.
The estimates are the estimates of replica 3 in ns. The requests are the
requests to replica 3 after the change, without and with the probe.

| Load | Alpha | Estimate at the change | Estimate at the end | Requests after the change | Requests with the probe |
|---|---|---|---|---|---|
| 0.5 | 0.125 | 5030168 | 5030168 | 0 | 30 |
| 0.5 | 0.5 | 4790500 | 4790500 | 0 | 130 |
| 0.5 | 1 | 5030168 | 5030168 | 0 | 116 |
| 0.8 | 0.125 | 3704159 | 1043551 | 78 | 93 |
| 0.8 | 0.5 | 4222845 | 1055560 | 115 | 126 |
| 0.8 | 1 | 5030168 | 1256417 | 127 | 137 |
| 0.95 | 0.125 | 4060693 | 975240 | 88 | 99 |
| 0.95 | 0.5 | 4356153 | 990124 | 92 | 111 |
| 0.95 | 1 | 2471832 | 1098666 | 123 | 118 |

- At the load 0.5, learned expected delay sends no request to replica 3
  after it recovers, at each alpha. Its estimate at the end is the
  estimate at the change.
- With the probe, replica 3 gets 30, 130 and 116 requests after the
  change at the alphas 0.125, 0.5 and 1. Its estimate at the end is
  1110248, 1284571 and 1378709 ns. At the alpha 0.5, the mean wait
  after the change goes down from 215060.2 ns to 76314.3 ns.
- At the loads 0.8 and 0.95, learned expected delay sends 78 to 127
  requests to replica 3 after the change. Its estimate at the end is
  975240 to 1256417 ns.

## The balance after the move

On the scenario `move` at the load 0.5, replica 0 has the factor 4 after
the change, and replica 3 has the factor 1. Each value is for the 500
requests after the change. The reference policies have no alpha.

| Alpha | Policy | Mean wait after | Requests per replica after |
|---|---|---|---|
| - | stale-weighted-round-robin | 44368507.1 | 154 154 154 38 |
| - | shortest-queue | 223806.7 | 73 193 144 90 |
| - | stale-expected-delay | 848454.2 | 69 237 194 0 |
| - | current-expected-delay | 161117.8 | 0 215 178 107 |
| 0.125 | learned-expected-delay | 560317.7 | 12 229 222 37 |
| 0.125 | learned-weighted-round-robin | 233811.5 | 45 159 160 136 |
| 0.125 | peak-ewma | 245526.5 | 7 167 180 146 |
| 0.125 | probed-expected-delay | 287651.8 | 20 194 188 98 |
| 0.5 | learned-expected-delay | 518037.5 | 6 208 195 91 |
| 0.5 | learned-weighted-round-robin | 173743.0 | 45 147 164 144 |
| 0.5 | peak-ewma | 231099.9 | 3 169 177 151 |
| 0.5 | probed-expected-delay | 184943.9 | 13 177 141 169 |
| 1 | learned-expected-delay | 628082.3 | 10 174 200 116 |
| 1 | learned-weighted-round-robin | 218545.8 | 42 156 164 138 |
| 1 | peak-ewma | 539796.3 | 14 188 123 175 |
| 1 | probed-expected-delay | 389352.1 | 16 148 173 163 |

- Current expected delay sends no request to replica 0 after the change.
  Stale expected delay sends no request to replica 3, which is now fast.
- Stale weighted round-robin sends 154 requests to replica 0 after the
  change, and it waits 44368507.1 ns.
- At the alphas 0.125, 0.5 and 1, learned expected delay sends 12, 6 and
  10 requests to replica 0. It sends 37, 91 and 116 requests to replica 3.
- The change time is 312230000 ns, and the arrival span is 622170000 ns.

## What this changes for a load balancer

These results come from a model with recorded service times. Use them as
questions for a real test, not as a measurement:

1. Give the results before and after a change of speed, not only for the
   whole run. In this model, a smaller alpha gives a shorter mean wait
   for learned expected delay in each row before the change. After the
   change, that is not true in 2 rows.
2. Do not keep static weights after a change. In this model, stale
   weighted round-robin waits 13.17 to 275.38 times as long as current
   expected delay after a replica becomes slow.
3. Send some requests to each replica. In this model, learned expected
   delay sends no request to a recovered replica at the load 0.5, so its
   estimate does not move. A probe of each 50th request removes that
   stale estimate.
4. Compare a learned policy with shortest queue. In this model, shortest
   queue waits less after the change than each learned policy in each
   `slow-down` and `recovery` row.

Each factor of this model changes one time, at one instant. The balancer
sees each response at its finish, with the exact work time. A real
replica can slow down by degrees and change many times, and a real
balancer sees noisy times late. This model thus does not predict the
latency of vLLM behind a load balancer.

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
