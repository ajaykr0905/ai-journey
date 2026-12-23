# Replica speeds: dispatch to replicas of unequal speed

The replica dispatch lab gives each replica the same speed. A real fleet
often mixes fast and slow replicas, for example two hardware types or one
replica that shares its host. This lab shows how much a slow replica
changes the wait when the load balancer does not know its speed. It sends
the same open-loop arrivals to four fleets of four replicas with eight
policies, at three loads of each fleet.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 1000 requests gets one of them with a seeded uniform draw.
3. Each replica has a slowdown factor of 1, 2 or 4. A replica with the
   factor `f` serves a request in `f` times its service time.
4. For each fleet and load, it draws 1000 open-loop arrival times from
   seeded slots, with integers only.
5. It sends the arrivals to the replicas with each policy. Each replica
   serves its requests one at a time, first in, first out.
6. It gives the mean wait, the mean sojourn time and the percentiles of
   each policy, beside two split-queue model waits.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas
and their factors are a model. The service times are recorded values from
one Apple host. No NVIDIA GPU or vLLM ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.speeds_cli report \
  --config config/speeds.json \
  --output /tmp/speeds.json
PYTHONPATH=src python -m ai_journey.speeds_cli verify \
  --config config/speeds.json \
  --report /tmp/speeds.json
```

The parser uses the program name `ai-journey-speeds`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. It prints two lines for each row.
  The first line of a row gives the mean wait of each policy and of the
  two models. The second line gives the p99 sojourn time and the policy
  with the least mean sojourn time. Then it prints the seal last. With
  `--output`, it checks the report with the verifier and then writes the
  file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal, the counts and the number of rows with an unstable
  equal split.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals: the rule of the arrivals lab. Time is cut into slots of 10000
  ns. Each slot holds one arrival with the probability `p`, from one
  SHA-256 draw over the seed and the slot index.
- Fleet: each replica has an integer factor `f[r]` in `[1, 16]`. Its speed
  is `1 / f[r]`, and the capacity of the fleet is `C = sum(1 / f[r])`.
- Load: the slot probability for the load `rho` of the fleet is
  `rho * C * slot_ns / mean(S)`. The mean is the mean of the 24 samples.
- Service: request `i` gets the sample `u mod 24`, with `u` from SHA-256
  over the seed, the word `service` and `i`. A value above the largest
  multiple of 24 goes to the next attempt, so each sample is equally
  likely.
- Speeds: replica `r` serves request `i` in `s[i] * f[r]` ns. Request `i`
  starts at `max(a[i], finish[j])`, with `j` the request before it at the
  same replica.
- Weights: the weight of replica `r` is `lcm(f) / f[r]`, the smallest
  integers in the ratio of the speeds.
- Replica choice: the same draw with the word `replica`, the request index
  and the draw index, over the replica count or the sum of the weights.
- Percentiles: the nearest rank over the 1000 requests, as in the latency
  tails lab.

The eight policies:

- `random`: a seeded uniform replica.
- `round-robin`: replica `i mod n`.
- `weighted-random`: a seeded draw over the sum of the weights, and the
  first replica whose running sum of weights is above the draw.
- `weighted-round-robin`: the smooth weighted round-robin of nginx. For
  each request, each replica adds its weight to its current value. The
  request goes to the largest current value, and that value goes down by
  the sum of the weights.
- `shortest-queue`: the replica with the fewest requests in its queue or
  in service, and the lowest index on a tie.
- `shortest-expected-delay`: the replica with the least
  `(count + 1) * f[r]`, and the lowest index on a tie.
- `least-work`: the replica with the least work left, `max(0, free -
  a[i])`, and the lowest index on a tie. This policy knows each service
  time, but it does not add the work of the new request.
- `earliest-finish`: the replica with the least `max(0, free - a[i]) +
  s[i] * f[r]`, the time to the finish of the new request there.

The first two policies do not know the speeds. The next two know only the
speeds. Shortest queue counts requests but does not know the speeds.
Shortest expected delay knows the counts and the speeds. The last two
know each service time.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 1000 drawn service
times have a mean of 990435.5 ns. The squared coefficient of variation of
the samples is 0.1736, so the service times have a small spread. The
service times are the same as in the replica dispatch lab.

## The mean wait

Each value is the mean wait in ns over the 1000 requests.

| Fleet | Load | Random | Round-robin | Weighted random | Weighted round-robin | Shortest queue | Shortest expected delay | Least work | Earliest finish |
|---|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 509099.9 | 93870.7 | 509099.9 | 93870.7 | 90907.5 | 90907.5 | 53954.6 | 53954.6 |
| 1-1-1-1 | 0.8 | 1966968.4 | 621122.6 | 1966968.4 | 621122.6 | 542093.9 | 542093.9 | 439701.5 | 439701.5 |
| 1-1-1-1 | 0.95 | 4695808.8 | 1759501.7 | 4695808.8 | 1759501.7 | 1339341.0 | 1339341.0 | 1207742.8 | 1207742.8 |
| 1-1-1-2 | 0.5 | 1065713.6 | 508563.5 | 638017.3 | 127196.2 | 102599.2 | 193101.9 | 63279.8 | 112799.5 |
| 1-1-1-2 | 0.8 | 12463958.6 | 17960616.4 | 2644116.5 | 861775.4 | 671897.4 | 825944.2 | 595736.5 | 685610.8 |
| 1-1-1-2 | 0.95 | 19973384.0 | 25690393.7 | 5373798.7 | 1666816.0 | 1407362.0 | 1602704.5 | 1218267.1 | 1401094.2 |
| 1-1-2-2 | 0.5 | 1319473.5 | 347073.4 | 664309.2 | 125614.8 | 63327.1 | 297035.8 | 42996.7 | 208552.6 |
| 1-1-2-2 | 0.8 | 22180068.0 | 19330710.9 | 2713559.3 | 1073938.0 | 773209.9 | 1142484.8 | 702538.9 | 905473.2 |
| 1-1-2-2 | 0.95 | 37681235.1 | 35293582.5 | 5179916.1 | 2990867.1 | 2086849.7 | 2520696.9 | 1943247.5 | 2171669.8 |
| 1-1-1-4 | 0.5 | 36561574.0 | 49506933.0 | 640496.9 | 137214.1 | 103015.7 | 176588.5 | 67882.9 | 131492.0 |
| 1-1-1-4 | 0.8 | 62660604.2 | 78225657.8 | 2812617.5 | 939442.8 | 730443.6 | 1024742.1 | 590743.8 | 779030.6 |
| 1-1-1-4 | 0.95 | 70525198.1 | 86360631.5 | 5860381.2 | 2417826.6 | 1972148.7 | 2398205.3 | 1633538.6 | 1959035.4 |

- On the fleet 1-1-1-1, each policy that knows the speeds gives the run
  of its blind form. These rows are the 4-replica rows of the replica
  dispatch lab.
- Least work has the least mean wait in each of the 12 rows.
- In the 7 rows where the equal split puts a replica at a load of 1 or
  more, random and round-robin wait at least 3.7 times as long as
  weighted random.
- On the fleet 1-1-1-4 at the load 0.5, random waits 36561574.0 ns on
  average, and weighted random waits 640496.9 ns.
- Weighted round-robin waits less than weighted random in each of the 12
  rows.
- Shortest expected delay waits longer than shortest queue in each of the
  9 rows with a slow replica. In each of these rows, it also gives the
  slow replicas less busy time than shortest queue, so the fast replicas
  carry more of the work.

## The mean sojourn time

Each value is the mean of the wait plus the service time at the replica,
in ns.

| Fleet | Load | Random | Round-robin | Weighted random | Weighted round-robin | Shortest queue | Shortest expected delay | Least work | Earliest finish | Least mean sojourn |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 1499535.4 | 1084306.2 | 1499535.4 | 1084306.2 | 1081343.0 | 1081343.0 | 1044390.1 | 1044390.1 | least-work |
| 1-1-1-1 | 0.8 | 2957403.9 | 1611558.1 | 2957403.9 | 1611558.1 | 1532529.4 | 1532529.4 | 1430137.0 | 1430137.0 | least-work |
| 1-1-1-1 | 0.95 | 5686244.4 | 2749937.2 | 5686244.4 | 2749937.2 | 2329776.5 | 2329776.5 | 2198178.4 | 2198178.4 | least-work |
| 1-1-1-2 | 0.5 | 2281993.3 | 1754196.0 | 1763725.7 | 1258305.0 | 1187227.3 | 1200202.4 | 1154597.8 | 1125788.3 | earliest-finish |
| 1-1-1-2 | 0.8 | 13680238.2 | 19206248.9 | 3769824.8 | 1992884.2 | 1790030.1 | 1884518.0 | 1720264.7 | 1743049.5 | least-work |
| 1-1-1-2 | 0.95 | 21189663.7 | 26936026.1 | 6499507.0 | 2797924.7 | 2540210.9 | 2696715.9 | 2348540.1 | 2498275.1 | least-work |
| 1-1-2-2 | 0.5 | 2814304.3 | 1839737.6 | 1972661.2 | 1456758.4 | 1307032.1 | 1352186.0 | 1290363.4 | 1269214.6 | earliest-finish |
| 1-1-2-2 | 0.8 | 23674898.8 | 20823375.0 | 4021911.3 | 2405081.6 | 2070840.6 | 2355581.3 | 2011016.6 | 2116423.9 | least-work |
| 1-1-2-2 | 0.95 | 39176066.0 | 36786246.6 | 6488268.1 | 4322010.7 | 3407480.2 | 3792530.0 | 3262099.1 | 3446364.2 | least-work |
| 1-1-1-4 | 0.5 | 38229542.0 | 51262959.3 | 1866515.4 | 1344911.9 | 1292669.1 | 1167024.0 | 1259703.2 | 1124999.4 | earliest-finish |
| 1-1-1-4 | 0.8 | 64328572.1 | 79981684.0 | 4038636.0 | 2147140.6 | 1956709.8 | 2033764.7 | 1813772.7 | 1815547.5 | least-work |
| 1-1-1-4 | 0.95 | 72193166.0 | 88116657.7 | 7086399.7 | 3625524.3 | 3214954.0 | 3474274.4 | 2858063.5 | 3068324.0 | least-work |

- Least work has the least mean sojourn time in 9 rows. Earliest finish
  has it in the other 3 rows, at the load 0.5 on each fleet with a slow
  replica.
- In each of the 9 rows with a slow replica, earliest finish gives the
  slow replicas less busy time than least work. Least work can send a
  request to an idle slow replica, where the request does not wait but
  takes 2 or 4 times as long. Earliest finish adds that work, so it keeps
  the request on a fast replica that frees soon.
- At the loads 0.8 and 0.95, the fast replicas are busy more often. The
  work that least work sends to the slow replicas can then cut the wait
  of the requests after it.

## The p99 sojourn time

Each value is the p99 of the wait plus the service time at the replica,
in ns.

| Fleet | Load | Random | Round-robin | Weighted random | Weighted round-robin | Shortest queue | Shortest expected delay | Least work | Earliest finish |
|---|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 4195915 | 2342334 | 4195915 | 2342334 | 2567083 | 2567083 | 1985875 | 1985875 |
| 1-1-1-1 | 0.8 | 11189876 | 5377123 | 11189876 | 5377123 | 4542541 | 4542541 | 4101624 | 4101624 |
| 1-1-1-1 | 0.95 | 23195710 | 8834247 | 23195710 | 8834247 | 6627914 | 6627914 | 6183413 | 6183413 |
| 1-1-1-2 | 0.5 | 11252412 | 8421330 | 6618418 | 3353082 | 3492334 | 3158918 | 3192416 | 2652000 |
| 1-1-1-2 | 0.8 | 93376898 | 145774998 | 13860915 | 6871584 | 6594500 | 6026835 | 5182914 | 5324625 |
| 1-1-1-2 | 0.95 | 140195316 | 196154998 | 20562419 | 7460335 | 9006162 | 6974330 | 6125331 | 6236794 |
| 1-1-2-2 | 0.5 | 14685910 | 5918166 | 8500336 | 3492334 | 3492334 | 3310582 | 3492334 | 2880416 |
| 1-1-2-2 | 0.8 | 138567504 | 92041666 | 24546500 | 10678750 | 8473168 | 8292043 | 6945248 | 6957460 |
| 1-1-2-2 | 0.95 | 195594670 | 152024998 | 36910668 | 13035418 | 12857750 | 11638624 | 10409663 | 10458711 |
| 1-1-1-4 | 0.5 | 276420964 | 386039996 | 9496168 | 6317836 | 6621164 | 2992709 | 6317836 | 2693001 |
| 1-1-1-4 | 0.8 | 492816452 | 611449996 | 34556500 | 9323543 | 9764996 | 6715001 | 6984668 | 5850086 |
| 1-1-1-4 | 0.95 | 553556452 | 673179996 | 35754832 | 16189504 | 17617336 | 11156454 | 9346709 | 9914039 |

- On the fleet 1-1-1-4 at the load 0.5, random gives a p99 of 276420964
  ns, and earliest finish gives 2693001 ns.
- Earliest finish has the least p99 in 4 rows: at the load 0.5 on each
  fleet with a slow replica, and on the fleet 1-1-1-4 at the load 0.8.
  Least work has the least p99 in the other 8 rows.
- Shortest expected delay has a lower p99 than shortest queue in each of
  the 9 rows with a slow replica, and its mean wait is longer in each of
  them. Shortest queue sends a request to a slow replica when its count
  is low, and that request takes 2 or 4 times as long.

## The models

| Fleet | Load | Capacity | Weights | Slot probability | Equal split loads | Equal model | Weighted model |
|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 4/1 | 1 1 1 1 | 480000/23817583 | 0.500000 0.500000 0.500000 0.500000 | 582362.3 | 582362.3 |
| 1-1-1-1 | 0.8 | 4/1 | 1 1 1 1 | 768000/23817583 | 0.800000 0.800000 0.800000 0.800000 | 2329449.4 | 2329449.4 |
| 1-1-1-1 | 0.95 | 4/1 | 1 1 1 1 | 48000/1253557 | 0.950000 0.950000 0.950000 0.950000 | 11064884.5 | 11064884.5 |
| 1-1-1-2 | 0.5 | 7/2 | 2 2 2 1 | 420000/23817583 | 0.437500 0.437500 0.437500 0.875000 | 2377979.6 | 665557.0 |
| 1-1-1-2 | 0.8 | 7/2 | 2 2 2 1 | 672000/23817583 | 0.700000 0.700000 0.700000 1.400000 | unstable | 2662227.9 |
| 1-1-1-2 | 0.95 | 7/2 | 2 2 2 1 | 42000/1253557 | 0.831250 0.831250 0.831250 1.662500 | unstable | 12645582.3 |
| 1-1-2-2 | 0.5 | 3/1 | 2 2 1 1 | 360000/23817583 | 0.375000 0.375000 0.750000 0.750000 | 1921795.7 | 776483.1 |
| 1-1-2-2 | 0.8 | 3/1 | 2 2 1 1 | 576000/23817583 | 0.600000 0.600000 1.200000 1.200000 | unstable | 3105932.5 |
| 1-1-2-2 | 0.95 | 3/1 | 2 2 1 1 | 36000/1253557 | 0.712500 0.712500 1.425000 1.425000 | unstable | 14753179.3 |
| 1-1-1-4 | 0.5 | 13/4 | 4 4 4 1 | 390000/23817583 | 0.406250 0.406250 0.406250 1.625000 | unstable | 716753.7 |
| 1-1-1-4 | 0.8 | 13/4 | 4 4 4 1 | 624000/23817583 | 0.650000 0.650000 0.650000 2.600000 | unstable | 2867014.6 |
| 1-1-1-4 | 0.95 | 13/4 | 4 4 4 1 | 39000/1253557 | 0.771875 0.771875 0.771875 3.087500 | unstable | 13618319.4 |

- Equal model: the split of the random policy. Each replica gets a
  quarter of the requests, so replica `r` has the load
  `rho * C * f[r] / n`. A replica at a load of 1 or more has no steady
  state, and the model gives no wait for that row. The table shows it as
  unstable.
- Weighted model: the split of the weighted random policy. Each replica
  gets a share in the ratio of its speed, so each replica has the load of
  the fleet.
- In both models, a random split of Poisson arrivals gives each replica
  Poisson arrivals. Each replica is then an M/G/1 queue, and the
  Pollaczek-Khinchine formula gives its mean wait. The round-robin
  policies are not random splits, so the models do not apply to them.
- The equal split puts a replica at a load of 1 or more in 7 of the 12
  rows. On the fleet 1-1-1-4, that is true even at the load 0.5 of the
  fleet.
- On the fleet 1-1-1-1, both models give the split wait of the dispatch
  lab, 2329449.4 ns at the load 0.8.
- On the fleet 1-1-1-4 at the load 0.5, weighted random waits 640496.9
  ns, and the weighted model gives 716753.7 ns.
- At the load 0.95, 1000 requests do not reach the steady state. On the
  fleet 1-1-1-4, weighted random waits 5860381.2 ns, and the weighted
  model gives 13618319.4 ns.

## The balance on the fleet 1-1-1-4

On the fleet 1-1-1-4 at the load 0.5:

| Policy | Waited | Most at one replica | Requests per replica | Busy ns per replica |
|---|---|---|---|---|
| random | 528 | 77 | 233 256 277 234 | 235057867 250982282 278551212 903376612 |
| round-robin | 342 | 97 | 250 250 250 250 | 246521824 241685078 247031696 1020787664 |
| weighted-random | 495 | 6 | 294 306 325 75 | 281342950 303536996 327027898 314110680 |
| weighted-round-robin | 241 | 3 | 308 308 307 77 | 304258120 296715568 317041080 289682984 |
| shortest-queue | 143 | 3 | 402 325 210 63 | 405519615 320450574 198059371 265623816 |
| shortest-expected-delay | 243 | 3 | 428 349 223 0 | 428352810 342034576 220048128 0 |
| least-work | 160 | 3 | 398 324 214 64 | 397989236 317517240 207800791 268512988 |
| earliest-finish | 270 | 4 | 416 337 245 2 | 413316070 335558030 240537456 4095832 |

- Random and round-robin send about a quarter of the requests to the slow
  replica. Its busy time is longer than the arrival span of 622170000 ns,
  so its queue grows over the whole run.
- Weighted round-robin sends 77 requests to the slow replica, about 1 in
  13, as the weights 4, 4, 4 and 1 give.
- Shortest expected delay sends no request to the slow replica at this
  load. The slow replica gets a request only when each fast replica holds
  4 or more requests.
- Earliest finish sends 2 requests to the slow replica, and least work
  sends 64.

## What this changes for a load balancer

These results come from a model with recorded service times. Use them as
questions for a real test, not as a measurement:

1. Give the speed of each replica beside each result, not only the
   replica count. In this model, an equal split overloads a slow replica
   in 7 of the 12 rows, and the fleet load stays below 1 in each row.
2. Set the weights from a measured speed of each replica. A weighted
   split keeps each replica at the load of the fleet.
3. Give the mean and the tail together. In this model, shortest expected
   delay has a longer mean wait than shortest queue, but a lower p99.
4. Least work and earliest finish know each service time. A real load
   balancer does not, so treat them as a lower bound for a real policy.
5. Give the load beside the choice between least work and earliest
   finish. In this model, the policy with the least mean sojourn time
   changes with the load.

A real slow replica does not slow down each request by one fixed factor,
and a batching server does not serve one request at a time. This model
thus does not predict the latency of vLLM behind a load balancer.

## Evidence boundary

- `new_measurement` and `server_ran` are false.
- `replica_model`, `speed_factors_model` and `service_times_recorded` are
  true.
- `gpu_nvidia`, `vllm` and `production_claim` are false.

## Pinned seal

The report of `config/speeds.json` has the seal
`91064d62d97126f7cd57b74dd27d892fe1d87e9531350c162708158954be47db`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
