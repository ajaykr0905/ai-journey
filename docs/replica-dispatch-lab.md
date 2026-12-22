# Replica dispatch: how a load balancer policy changes the queue wait

The open-loop arrivals lab serves requests on one server. A real service
runs several replicas behind a load balancer, and the balancer picks one
replica for each request. This lab shows how much that choice changes the
wait. It sends the same open-loop arrivals to 1, 2, 4 and 8 replicas with
five dispatch policies. It also serves them in one central queue. Each
case runs at three loads of each replica.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 1000 requests gets one of them with a seeded uniform draw.
3. For each replica count and load, it draws 1000 open-loop arrival times
   from seeded slots, with integers only.
4. It sends the arrivals to the replicas with each policy. Each replica
   serves its requests one at a time, first in, first out.
5. It also serves the arrivals in one central queue with as many servers
   as replicas.
6. It gives the mean wait and the wait and sojourn percentiles of each
   policy, beside two model waits.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas
are a model. The service times are recorded values from one Apple host.
No NVIDIA GPU or vLLM ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.dispatch_cli report \
  --config config/dispatch.json \
  --output /tmp/dispatch.json
PYTHONPATH=src python -m ai_journey.dispatch_cli verify \
  --config config/dispatch.json \
  --report /tmp/dispatch.json
```

The parser uses the program name `ai-journey-dispatch`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. It prints two lines for each row. The
  first line of a row gives the mean wait of each policy, of the central
  queue and of the two models. The second line gives the p99 sojourn time.
  Then it prints one stale line for each read period of each row with two
  or more replicas, and the seal last. A stale line gives the mean wait
  and the largest herd of each stale and counted policy. With `--output`,
  it checks the report with the verifier and then writes the file. A
  refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal, the counts and the number of stale blocks.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals: the rule of the arrivals lab. Time is cut into slots of 10000
  ns. Each slot holds one arrival with the probability `p`, from one
  SHA-256 draw over the seed and the slot index.
- Load: with `n` replicas, the slot probability for the load `rho` of each
  replica is `rho * n * slot_ns / mean(S)`. The mean is the mean of the 24
  samples. Thus the offered traffic is `n * rho` erlangs.
- Service: request `i` gets the sample `u mod 24`, with `u` from SHA-256
  over the seed, the word `service` and `i`. A value above the largest
  multiple of 24 goes to the next attempt, so each sample is equally
  likely.
- Replica choice: the same draw with the word `replica`, the request index
  and the draw index, over the replica count.
- Dispatch: each replica is one FIFO server. Request `i` starts at
  `max(a[i], finish[j])`, with `j` the request before it at the same
  replica.
- Central queue: one FIFO queue for `n` servers. Request `i` starts at
  `max(a[i], f)`, with `f` the earliest time when a server is free.
- Board: the board reads the replicas at the times `b = k * refresh_ns`,
  with the read periods 100000, 1000000 and 10000000 ns. A request that
  arrives in `[b, b + refresh_ns)` sees the board of time `b`. For each
  replica, the board holds the count of the requests with `a < b` and
  `finish > b`, and the work left `max(0, free - b)`.
- Largest herd: the most requests that one read period sends to one
  replica.
- Percentiles: the nearest rank over the 1000 requests, as in the latency
  tails lab.

The five policies:

- `random`: a seeded uniform replica.
- `round-robin`: replica `i mod n`.
- `shortest-queue`: the replica with the fewest requests in its queue or
  in service, and the lowest index on a tie.
- `two-choices`: two different seeded replicas, and the one of the two
  with fewer requests. On a tie, the first.
- `least-work`: the replica whose work frees first, and the lowest index
  on a tie. This policy knows each service time.

The arrivals lab gives request `i` the sample `i mod 24`. Round-robin over
2, 4 or 8 replicas would then send the same few samples to each replica
every time, so this lab draws the samples.

The five stale and counted policies:

- `stale-shortest-queue`: the replica with the fewest requests on the
  board of the period, and the lowest index on a tie.
- `stale-two-choices`: the two choices of the request, and the one of the
  two with fewer requests on the board. On a tie, the first.
- `stale-least-work`: the replica with the least work left on the board,
  and the lowest index on a tie.
- `counted-shortest-queue`: as `stale-shortest-queue`, but each count adds
  the requests that the balancer sent to that replica in the period.
- `counted-two-choices`: as `stale-two-choices`, with the same added
  counts.

Each stale and counted policy runs only for 2, 4 and 8 replicas. With one
replica, every policy gives the same queue.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 1000 drawn service
times have a mean of 990435.5 ns. The squared coefficient of variation of
the samples is 0.1736, so the service times have a small spread. The p50,
p90 and p99 of the drawn service times are 1098666, 1579459 and 1746167
ns.

## The mean wait

Each value is the mean wait in ns over the 1000 requests.

| Replicas | Load | Random | Round-robin | Shortest queue | Two choices | Least work | Central queue |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 635281.4 | 635281.4 | 635281.4 | 635281.4 | 635281.4 | 635281.4 |
| 1 | 0.8 | 2236042.6 | 2236042.6 | 2236042.6 | 2236042.6 | 2236042.6 | 2236042.6 |
| 1 | 0.95 | 4353641.9 | 4353641.9 | 4353641.9 | 4353641.9 | 4353641.9 | 4353641.9 |
| 2 | 0.5 | 513321.6 | 201299.0 | 200611.3 | 197285.0 | 156680.0 | 156680.0 |
| 2 | 0.8 | 1933491.7 | 952290.5 | 865379.7 | 851885.0 | 785434.1 | 785434.1 |
| 2 | 0.95 | 6779753.2 | 4697873.7 | 4418179.1 | 4405460.4 | 4341148.3 | 4341148.3 |
| 4 | 0.5 | 509099.9 | 93870.7 | 90907.5 | 192264.2 | 53954.6 | 53954.6 |
| 4 | 0.8 | 1966968.4 | 621122.6 | 542093.9 | 730245.7 | 439701.5 | 439701.5 |
| 4 | 0.95 | 4695808.8 | 1759501.7 | 1339341.0 | 1662123.3 | 1207742.8 | 1207742.8 |
| 8 | 0.5 | 510196.5 | 30840.6 | 17936.5 | 163900.9 | 7877.4 | 7877.4 |
| 8 | 0.8 | 2194722.0 | 388249.5 | 267208.0 | 626687.3 | 208370.0 | 208370.0 |
| 8 | 0.95 | 6006794.3 | 2154786.1 | 1109225.7 | 1909619.3 | 835963.3 | 835963.3 |

- With one replica, each policy gives the same queue.
- In each of the 12 rows, the least-work policy gives each request the
  wait of the central queue. The server that frees first is the one with
  the least work left, so the two rules start each request at one time.
- The random split does not gain from more replicas. With 8 replicas at
  the load 0.8, the random split waits 2194722.0 ns on average, and the
  central queue waits 208370.0 ns.
- Shortest queue comes second to least work in each row with 4 or 8
  replicas. It counts the requests, but it does not know their service
  times.
- At the loads 0.5 and 0.8 with 4 or 8 replicas, round-robin waits less
  than two choices. At the load 0.95, two choices waits less. The service
  times have a small spread, so round-robin gives each replica a nearly
  even share of the work. Two choices looks at two replicas only, and it
  can send a request to a busy replica when another replica is idle.

## The p99 sojourn time

Each value is the p99 of the wait plus the service time, in ns.

| Replicas | Load | Random | Round-robin | Shortest queue | Two choices | Least work | Central queue |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 4977334 | 4977334 | 4977334 | 4977334 | 4977334 | 4977334 |
| 1 | 0.8 | 9921084 | 9921084 | 9921084 | 9921084 | 9921084 | 9921084 |
| 1 | 0.95 | 13549877 | 13549877 | 13549877 | 13549877 | 13549877 | 13549877 |
| 2 | 0.5 | 4464000 | 2941458 | 2848874 | 2848874 | 2561833 | 2561833 |
| 2 | 0.8 | 11570040 | 6757124 | 5656583 | 5561958 | 5333958 | 5333958 |
| 2 | 0.95 | 26296499 | 20481708 | 16021124 | 16298540 | 16358747 | 16358747 |
| 4 | 0.5 | 4195915 | 2342334 | 2567083 | 2887959 | 1985875 | 1985875 |
| 4 | 0.8 | 11189876 | 5377123 | 4542541 | 5005249 | 4101624 | 4101624 |
| 4 | 0.95 | 23195710 | 8834247 | 6627914 | 7166954 | 6183413 | 6183413 |
| 8 | 0.5 | 4272001 | 1793792 | 1746167 | 2767083 | 1746167 | 1746167 |
| 8 | 0.8 | 9095038 | 3685415 | 2979166 | 3902373 | 2712708 | 2712708 |
| 8 | 0.95 | 25825625 | 8342082 | 4932918 | 6347873 | 3973871 | 3973871 |

- At 8 replicas and the load 0.5, the least-work p99 is 1746167 ns, the
  largest service sample. Only 50 of 1000 requests wait.
- With 8 replicas at the load 0.95, the random split gives a p99 of
  25825625 ns, and least work gives 3973871 ns.
- Least work gives each request the least wait, but not always the least
  p99. At 2 replicas and the load 0.95, shortest queue has the lower p99.

## The models

| Replicas | Load | Slot probability | Erlangs | Erlang C | Split model | Central model | Most in central queue |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 120000/23817583 | 0.500000 | 0.500000 | 582362.3 | 582362.3 | 6 |
| 1 | 0.8 | 192000/23817583 | 0.800000 | 0.800000 | 2329449.4 | 2329449.4 | 13 |
| 1 | 0.95 | 12000/1253557 | 0.950000 | 0.950000 | 11064884.5 | 11064884.5 | 16 |
| 2 | 0.5 | 240000/23817583 | 1.000000 | 0.333333 | 582362.3 | 194120.8 | 6 |
| 2 | 0.8 | 384000/23817583 | 1.600000 | 0.711111 | 2329449.4 | 1035310.8 | 14 |
| 2 | 0.95 | 24000/1253557 | 1.900000 | 0.925641 | 11064884.5 | 5390584.8 | 34 |
| 4 | 0.5 | 480000/23817583 | 2.000000 | 0.173913 | 582362.3 | 50640.2 | 10 |
| 4 | 0.8 | 768000/23817583 | 3.200000 | 0.596432 | 2329449.4 | 434174.8 | 18 |
| 4 | 0.95 | 48000/1253557 | 3.800000 | 0.891419 | 11064884.5 | 2595644.3 | 27 |
| 8 | 0.5 | 960000/23817583 | 4.000000 | 0.059044 | 582362.3 | 8596.2 | 11 |
| 8 | 0.8 | 1536000/23817583 | 6.400000 | 0.457645 | 2329449.4 | 166572.0 | 21 |
| 8 | 0.95 | 96000/1253557 | 7.600000 | 0.844169 | 11064884.5 | 1229030.1 | 37 |

- Split model: a random split of Poisson arrivals gives each replica
  Poisson arrivals at the rate `lambda / n`. Each replica is then an M/G/1
  queue at the load `rho`, and the Pollaczek-Khinchine formula gives
  `E[W] = (lambda / n) * E[S**2] / (2 * (1 - rho))`. At the load 0.8, the
  split model gives 2329449.4 ns for each replica count.
- Central model: Erlang C gives the probability that a request waits in
  M/M/n. The Allen-Cunneen approximation multiplies the M/M/n mean wait
  by `(1 + cs**2) / 2` for the spread of the service times. This is an
  approximation, not an exact M/G/n result. With one server, both models
  give the M/G/1 wait of the arrivals lab.
- At 4 replicas and the load 0.8, the central queue waits 439701.5 ns.
  The Allen-Cunneen value is 434174.8 ns.
- At the load 0.95, 1000 requests do not reach the steady state. With one
  replica, the run waits 4353641.9 ns and the M/G/1 value is 11064884.5
  ns.

## The balance at 4 replicas

At 4 replicas and the load 0.8:

| Policy | Waited | Most at one replica | Requests per replica |
|---|---|---|---|
| random | 760 | 13 | 233 256 277 234 |
| round-robin | 604 | 7 | 250 250 250 250 |
| shortest-queue | 540 | 5 | 288 267 245 200 |
| two-choices | 644 | 6 | 247 249 245 259 |
| least-work | 581 | 5 | 276 265 240 219 |

- Round-robin gives each replica 250 requests, but a replica can still
  get several long requests in a row.
- Shortest queue and least work give replica 0 the most requests, because
  a tie goes to the lowest index. An even request count is not the goal.
  A short wait is the goal.
- Shortest queue has the fewest requests that wait, but least work has
  the lower mean wait.

## The stale board

Each value is the mean wait in ns over the 1000 requests. The read period
is in ns. The fresh policies of the tables above see the replicas at each
arrival.

| Replicas | Load | Read period | Stale shortest queue | Stale two choices | Stale least work | Counted shortest queue | Counted two choices |
|---|---|---|---|---|---|---|---|
| 2 | 0.5 | 100000 | 223566.5 | 210895.2 | 184357.1 | 200112.5 | 204587.7 |
| 2 | 0.5 | 1000000 | 445232.0 | 347830.5 | 415719.9 | 205910.7 | 222787.6 |
| 2 | 0.5 | 10000000 | 1587613.7 | 1361352.7 | 1587613.7 | 213020.6 | 258380.1 |
| 2 | 0.8 | 100000 | 902831.7 | 888869.8 | 822596.8 | 869582.2 | 860092.7 |
| 2 | 0.8 | 1000000 | 1138263.3 | 1032953.0 | 1102560.1 | 874658.5 | 871583.6 |
| 2 | 0.8 | 10000000 | 3768017.0 | 3608268.7 | 3754531.2 | 879708.9 | 955290.2 |
| 2 | 0.95 | 100000 | 4450936.1 | 4392313.8 | 4354401.4 | 4408601.7 | 4406094.1 |
| 2 | 0.95 | 1000000 | 4672940.9 | 4601924.5 | 4655641.2 | 4409407.6 | 4415321.1 |
| 2 | 0.95 | 10000000 | 7960594.5 | 7495744.1 | 7952128.8 | 4449960.3 | 4537330.3 |
| 4 | 0.5 | 100000 | 154958.2 | 209545.2 | 129010.0 | 97487.0 | 194583.7 |
| 4 | 0.5 | 1000000 | 765092.6 | 343409.1 | 758415.9 | 135171.0 | 221596.4 |
| 4 | 0.5 | 10000000 | 5327344.3 | 832079.1 | 5327344.3 | 108295.7 | 277989.8 |
| 4 | 0.8 | 100000 | 659521.7 | 748822.0 | 552488.9 | 553244.7 | 747935.0 |
| 4 | 0.8 | 1000000 | 1626850.3 | 990678.6 | 1591678.8 | 595439.0 | 781079.6 |
| 4 | 0.8 | 10000000 | 11435063.9 | 2652938.7 | 11435063.9 | 638134.8 | 877575.5 |
| 4 | 0.95 | 100000 | 1485763.4 | 1704613.3 | 1342315.3 | 1368770.1 | 1704942.4 |
| 4 | 0.95 | 1000000 | 2572010.4 | 1918209.3 | 2542674.1 | 1406648.0 | 1676142.7 |
| 4 | 0.95 | 10000000 | 15065007.9 | 4513193.8 | 15065007.9 | 1500066.5 | 1905119.8 |
| 8 | 0.5 | 100000 | 186750.5 | 186702.6 | 179718.2 | 21859.5 | 169166.8 |
| 8 | 0.5 | 1000000 | 1739222.4 | 310205.5 | 1739222.4 | 55990.8 | 184853.3 |
| 8 | 0.5 | 10000000 | 14725903.8 | 794387.9 | 14725903.8 | 44996.4 | 282488.7 |
| 8 | 0.8 | 100000 | 498280.7 | 634140.1 | 436770.6 | 288335.5 | 637841.9 |
| 8 | 0.8 | 1000000 | 2965728.3 | 778055.7 | 2949696.2 | 381194.6 | 639722.7 |
| 8 | 0.8 | 10000000 | 26310544.0 | 2465187.6 | 26310544.0 | 385397.2 | 787002.6 |
| 8 | 0.95 | 100000 | 1427071.3 | 1865131.4 | 1110934.6 | 1127727.5 | 1984177.1 |
| 8 | 0.95 | 1000000 | 4307450.4 | 2231941.0 | 4247046.6 | 1273470.8 | 2018645.6 |
| 8 | 0.95 | 10000000 | 34132721.2 | 4196881.4 | 34132721.2 | 1501089.4 | 2307517.0 |

- In each of the 27 lines, stale shortest queue waits more than the fresh
  shortest queue.
- With the read period 10000000 ns, stale shortest queue waits more than
  random in each of the 9 rows. At 8 replicas and the load 0.8, it waits
  26310544.0 ns on average, and random waits 2194722.0 ns.
- Counted shortest queue waits less than random in each of the 27 lines.
  At 8 replicas and the load 0.8 with the read period 10000000 ns, it
  waits 385397.2 ns.
- With the read period 10000000 ns, counted two choices waits less than
  stale two choices in each of the 9 rows.

## The largest herd

Each value is the most requests that one read period sends to one replica.

| Replicas | Load | Read period | Stale shortest queue | Stale two choices | Stale least work | Counted shortest queue | Counted two choices |
|---|---|---|---|---|---|---|---|
| 2 | 0.5 | 100000 | 3 | 3 | 3 | 2 | 2 |
| 2 | 0.5 | 1000000 | 6 | 6 | 6 | 3 | 3 |
| 2 | 0.5 | 10000000 | 18 | 18 | 18 | 10 | 9 |
| 2 | 0.8 | 100000 | 4 | 3 | 4 | 2 | 3 |
| 2 | 0.8 | 1000000 | 5 | 5 | 5 | 4 | 3 |
| 2 | 0.8 | 10000000 | 26 | 26 | 26 | 14 | 13 |
| 2 | 0.95 | 100000 | 4 | 4 | 4 | 2 | 3 |
| 2 | 0.95 | 1000000 | 7 | 7 | 7 | 4 | 4 |
| 2 | 0.95 | 10000000 | 30 | 30 | 30 | 15 | 15 |
| 4 | 0.5 | 100000 | 4 | 2 | 4 | 2 | 2 |
| 4 | 0.5 | 1000000 | 7 | 6 | 7 | 3 | 3 |
| 4 | 0.5 | 10000000 | 31 | 15 | 31 | 8 | 9 |
| 4 | 0.8 | 100000 | 4 | 3 | 4 | 2 | 2 |
| 4 | 0.8 | 1000000 | 9 | 7 | 9 | 3 | 4 |
| 4 | 0.8 | 10000000 | 49 | 28 | 49 | 14 | 13 |
| 4 | 0.95 | 100000 | 4 | 3 | 4 | 2 | 3 |
| 4 | 0.95 | 1000000 | 10 | 6 | 10 | 3 | 4 |
| 4 | 0.95 | 10000000 | 52 | 26 | 52 | 14 | 14 |
| 8 | 0.5 | 100000 | 4 | 3 | 4 | 2 | 2 |
| 8 | 0.5 | 1000000 | 10 | 5 | 10 | 2 | 3 |
| 8 | 0.5 | 10000000 | 57 | 14 | 57 | 8 | 9 |
| 8 | 0.8 | 100000 | 4 | 3 | 4 | 2 | 2 |
| 8 | 0.8 | 1000000 | 14 | 6 | 14 | 3 | 4 |
| 8 | 0.8 | 10000000 | 91 | 24 | 91 | 12 | 14 |
| 8 | 0.95 | 100000 | 4 | 4 | 4 | 2 | 3 |
| 8 | 0.95 | 1000000 | 17 | 7 | 17 | 3 | 5 |
| 8 | 0.95 | 10000000 | 102 | 28 | 102 | 14 | 14 |

- Stale shortest queue and stale least work have the same largest herd
  in each of the 27 lines. Each of the two sends all the requests of a
  period to one replica, because the board does not change in the period.
- At 8 replicas and the load 0.95 with the read period 10000000 ns, stale
  shortest queue sends 102 requests of one period to one replica. The
  largest herd of counted shortest queue is 15 or less in each line.

## What this changes for a load balancer

These results come from a model with recorded service times. Use them as
questions for a real test, not as a measurement:

1. Give the load of each replica beside each latency percentile, not only
   the request rate.
2. Compare the policy of the load balancer with a random split at the
   same load. A random split keeps the wait of one replica at that load.
3. Give the spread of the service times beside the result. This model has
   one small spread only, so it does not show how a large spread changes
   the order of the policies.
4. Near full load, send many more requests, or give the result as a value
   that is not a steady state.
5. Give the read period of the replica state beside each result of a
   queue-aware policy. In this model, a stale shortest queue with a read
   period of about 10 service times waits more than a random split.
6. Count the requests that the balancer sent since its last read. In this
   model, these counts keep the largest herd at 15 or less.

A batching server does not serve one request at a time. The stale board
of this model reads at fixed periods with no delay, and a real load
balancer reads at other times. This model thus does not predict the
latency of vLLM behind a load balancer.

## Evidence boundary

- `new_measurement` and `server_ran` are false.
- `replica_model` and `service_times_recorded` are true.
- `gpu_nvidia`, `vllm` and `production_claim` are false.

## Pinned seal

The report of `config/dispatch.json` has the seal
`684d8b7576bf1f8f4a32adbddf72ba78a03a99695167b65c96dedf59da759cf2`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
