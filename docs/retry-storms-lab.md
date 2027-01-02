# Retry storms: timeouts, retries and a fleet that stays overloaded

A client that gets no response within its timeout often sends the request
again. The replica does not know that the client gave up, so it still
does the work of the first attempt. Under a short overload, these retries
can add more work than the fleet can do. Then the fleet can stay
overloaded after the overload is gone. This is a metastable state. This
lab shows such a state in a model, and it compares four retry policies.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each request gets one of them with a seeded uniform draw.
3. It draws 3000 open-loop arrivals for a fleet of 4 equal replicas, for
   each of the base loads 0.22, 0.5 and 0.7.
4. It adds a pulse: each of the arrivals 1000 to 1059 brings 5 requests.
   So the load in the pulse is 5 times the base load, and each row has
   3240 requests.
5. The client has a timeout of 8 ms and sends up to 3 retries for each
   request. It sends the same requests with each of the 4 retry policies.
6. It gives each result for the whole run and for the phases before, in
   and after the pulse. It also gives the time to recover.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
the pulse, the client, its timeout and its retries are a model. The
service times come from a record of one Apple host. No NVIDIA GPU or
vLLM ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.retry_cli report \
  --config config/retry.json \
  --output /tmp/retry.json
PYTHONPATH=src python -m ai_journey.retry_cli verify \
  --config config/retry.json \
  --report /tmp/retry.json
```

The parser uses the program name `ai-journey-retry`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. It prints one line for each load and
  policy. The line gives the amplification, the success rate and the
  wasted share of the whole run and after the pulse, and the recovery
  time. Then it
  prints the seal last. With `--output`, it checks the report with the
  verifier and then writes the file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, policies and runs
  that recover.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

The pinned config `config/retry.json` gives the report seal
`f88727f1f479f74dac24adb9cf78e1a21f5e9ac9aac8a5def55d198fcbdfb901`.

## Rules

- Arrivals, service and percentiles: the rules of the replica dispatch
  lab. The percentiles are the nearest rank, as in the latency tails lab.
  The base load `rho` of a fleet of 4 equal replicas sets the slot
  probability `p = rho * 4 * slot_ns / mean(s)`.
- Pulse: the arrival `k` with `1000 <= k < 1060` brings 5 requests at
  `a[k]`. The pulse starts at `a[1000]` and ends at `E = a[1060]`.
- Fleet: at its send time `t`, each attempt goes to the replica with the
  fewest attempts that are not finished. On a tie, the lowest index wins.
  Each replica is one FIFO server. A retry of request `i` does the work
  `s[i]` again.
- Timeout: an attempt succeeds if `finish - t <= tau`, with `tau = 8 ms`.
  At `t + tau` the client abandons an attempt with no response. The
  replica has no cancel, so it still does the whole work, and the
  attempts behind it wait for that work.
- Events: the events run in the order of `(time, request, attempt,
  kind)`, and the send of an attempt comes before its timeout.
- Phases: a request is in the phase of its arrival, and all its attempts
  count in that phase.
- Recovery: find the first request after the pulse from which 100
  requests in a row succeed on their first try. The fleet recovers at
  the time of that request.
  The recovery time is that time minus `E`. If no such run of 100
  requests starts in the run, the recovery time is `none`.

The four retry policies, each with `k = 3`:

- `no-retry`: the client sends no retry. A request that times out fails.
- `immediate`: the client sends retry `j` at the timeout of attempt
  `j - 1`.
- `backoff`: the client sends retry `j` at the timeout plus a full-jitter
  delay. The delay is a seeded uniform integer in `[0, min(64 ms, 8 ms *
  2**(j - 1))]`.
- `budget`: the client sends the retry at the timeout, but only if
  `retries + 1 <= 0.1 * first_tries`, with the counts of the retries and
  the first tries sent so far. A refused retry is not sent, and the
  request fails.

The numbers:

- Amplification: attempts divided by requests. It is the work that the
  fleet gets for each request.
- Success rate: the requests with one attempt that succeeds, divided by
  the requests.
- Wasted work: the work of the attempts that timed out. The replica did
  this work, but no client used it. The wasted share is the wasted work
  divided by all the work.

## The service times

The 24 samples have a mean of 992399.3 ns. The first 3000 drawn service
times have a mean of 990269.8 ns, and the p99 of these draws is 1746167
ns. So the timeout of 8 ms is about 8 mean service times.

## The whole run

Each value is for the 3240 requests of a row.

| Load | Policy | Attempts | Amplification | Success rate | First-try successes | Wasted work ns | Wasted share | Recovery ns |
|---|---|---|---|---|---|---|---|---|
| 0.22 | no-retry | 3240 | 1.000 | 0.9204 | 2982 | 259922918 | 0.0811 | 14430000 |
| 0.22 | immediate | 7387 | 2.280 | 0.5787 | 1849 | 5429555805 | 0.7447 | 1311390000 |
| 0.22 | backoff | 7287 | 2.249 | 0.5907 | 1884 | 5291712594 | 0.7357 | 1277570000 |
| 0.22 | budget | 3377 | 1.042 | 0.9074 | 2938 | 439783829 | 0.1315 | 65320000 |
| 0.5 | no-retry | 3240 | 1.000 | 0.8833 | 2862 | 378461541 | 0.1180 | 68430000 |
| 0.5 | immediate | 9801 | 3.025 | 0.3250 | 1053 | 8641077532 | 0.8920 | none |
| 0.5 | backoff | 9801 | 3.025 | 0.3250 | 1053 | 8641077532 | 0.8920 | none |
| 0.5 | budget | 3400 | 1.049 | 0.8407 | 2720 | 659498653 | 0.1965 | 144300000 |
| 0.7 | no-retry | 3240 | 1.000 | 0.7867 | 2549 | 681377533 | 0.2125 | 156830000 |
| 0.7 | immediate | 9843 | 3.038 | 0.3207 | 1039 | 8702770520 | 0.8941 | none |
| 0.7 | backoff | 9843 | 3.038 | 0.3207 | 1039 | 8702770520 | 0.8941 | none |
| 0.7 | budget | 3467 | 1.070 | 0.6272 | 2029 | 1419092723 | 0.4132 | 342970000 |

- The pulse load is 1.1, 2.5 and 3.5 at the 3 base loads. If each request
  sends `k + 1 = 4` attempts, the load is 0.88, 2.0 and 2.8.
- No retry has the amplification 1.000 at each load, and the fleet
  recovers 14.43 ms, 68.43 ms and 156.83 ms after the pulse.
- Immediate retry has the amplification 2.280, 3.025 and 3.038. At the
  base loads 0.5 and 0.7 the fleet does not recover in the run. At 0.22 it
  recovers after 1311.39 ms, 90.88 times as long as with no retry.
- Backoff has the numbers of immediate retry at the base loads 0.5 and
  0.7. At 0.22 it recovers after 1277.57 ms. The jitter changes when a
  retry goes out, but not how many retries go out.
- The budget has the amplification 1.042, 1.049 and 1.070, below 1.1 at
  each load. The fleet recovers after 65.32 ms, 144.30 ms and 342.97 ms.
- The wasted share of immediate retry is 0.7447 to 0.8941. For the budget
  it is 0.1315 to 0.4132.
- No policy has a higher success rate than no retry in any row. In this
  model, a retry does the same work again on a full fleet. So it does not
  help a request that timed out.

## The phases

Each value is for the requests of one phase: the 300 requests of the
pulse, or the 1940 requests that arrive after the pulse. The retries of a
pulse request count in the pulse phase, also if they go out after the
pulse.

| Load | Policy | Phase | Attempts | Amplification | Success rate | Wasted share |
|---|---|---|---|---|---|---|
| 0.22 | no-retry | pulse | 300 | 1.000 | 0.2033 | 0.7910 |
| 0.22 | no-retry | after | 1940 | 1.000 | 0.9902 | 0.0106 |
| 0.22 | immediate | pulse | 1020 | 3.400 | 0.2000 | 0.9394 |
| 0.22 | immediate | after | 5367 | 2.766 | 0.4201 | 0.8467 |
| 0.22 | backoff | pulse | 1017 | 3.390 | 0.2033 | 0.9391 |
| 0.22 | backoff | after | 5270 | 2.716 | 0.4397 | 0.8363 |
| 0.22 | budget | pulse | 431 | 1.437 | 0.2000 | 0.8570 |
| 0.22 | budget | after | 1946 | 1.003 | 0.9691 | 0.0352 |
| 0.5 | no-retry | pulse | 300 | 1.000 | 0.1767 | 0.8168 |
| 0.5 | no-retry | after | 1940 | 1.000 | 0.9325 | 0.0685 |
| 0.5 | immediate | pulse | 1041 | 3.470 | 0.1767 | 0.9469 |
| 0.5 | immediate | after | 7760 | 4.000 | 0.0000 | 1.0000 |
| 0.5 | backoff | pulse | 1041 | 3.470 | 0.1767 | 0.9469 |
| 0.5 | backoff | after | 7760 | 4.000 | 0.0000 | 1.0000 |
| 0.5 | budget | pulse | 431 | 1.437 | 0.1767 | 0.8706 |
| 0.5 | budget | after | 1969 | 1.015 | 0.8613 | 0.1476 |
| 0.7 | no-retry | pulse | 300 | 1.000 | 0.1300 | 0.8677 |
| 0.7 | no-retry | after | 1940 | 1.000 | 0.7784 | 0.2188 |
| 0.7 | immediate | pulse | 1083 | 3.610 | 0.1300 | 0.9633 |
| 0.7 | immediate | after | 7760 | 4.000 | 0.0000 | 1.0000 |
| 0.7 | backoff | pulse | 1083 | 3.610 | 0.1300 | 0.9633 |
| 0.7 | backoff | after | 7760 | 4.000 | 0.0000 | 1.0000 |
| 0.7 | budget | pulse | 432 | 1.440 | 0.1300 | 0.9072 |
| 0.7 | budget | after | 2035 | 1.049 | 0.5119 | 0.5106 |

- Before the pulse, no policy sends a retry at any load, and each request
  succeeds.
- In the pulse, no policy has a higher success rate than no retry. Each
  success in the pulse is a first try: no retry of a pulse request
  succeeds, at any load and with any policy.
- After the pulse, the base load is 0.5 or 0.7 again, below 1. But with
  immediate retry or backoff, each of the 1940 requests sends 4 attempts,
  no request succeeds, and the wasted share is 1.0000. This is the
  metastable state: the retries alone keep the fleet overloaded.
- After the pulse, the budget has the amplification 1.003, 1.015 and
  1.049, and the success rate 0.9691, 0.8613 and 0.5119. No retry has the
  success rate 0.9902, 0.9325 and 0.7784.

## The latency after the pulse

Each value is a nearest-rank percentile of the latency of the requests
that arrive after the pulse and succeed. The latency runs from the first
send to the finish of the attempt that succeeds. So it includes the
timeouts and the delays of the retries. A cell is `none` if no request
succeeds.

| Load | Policy | p50 ns | p90 ns | p99 ns |
|---|---|---|---|---|
| 0.22 | no-retry | 991250 | 1579459 | 2098168 |
| 0.22 | immediate | 1098666 | 1655291 | 30101093 |
| 0.22 | backoff | 1098666 | 1655291 | 62838830 |
| 0.22 | budget | 991250 | 1579459 | 2098168 |
| 0.5 | no-retry | 1139708 | 1746167 | 3819914 |
| 0.5 | immediate | none | none | none |
| 0.5 | backoff | none | none | none |
| 0.5 | budget | 1139708 | 1746167 | 6232743 |
| 0.7 | no-retry | 1211874 | 2438958 | 5916550 |
| 0.7 | immediate | none | none | none |
| 0.7 | backoff | none | none | none |
| 0.7 | budget | 1256417 | 2437084 | 6974195 |

- At the base load 0.22, the p99 after the pulse is 2098168 ns with no
  retry and with the budget. It is 30101093 ns with immediate retry and
  62838830 ns with backoff. Some requests succeed only on a retry.
- At the base loads 0.5 and 0.7, immediate retry and backoff have no
  latency after the pulse, because no request succeeds.

## What the model leaves out

- The replicas have no cancel. A server that drops the work of an
  abandoned request, or a queue with a deadline, changes the results.
- A retry does the same work as its first try, and a replica has no
  cache, no batching and no limit on its queue.
- The client knows each timeout at once, and all the clients share one
  retry budget. Real clients keep one budget each.
- The balancer sees each attempt at once. A retry can go to the same
  replica as its first try.
- The service times are 24 recorded values from one Apple host. The
  pulse, the loads and the timeout are values of the config.

A real test needs a fleet of servers that runs the recorded service. It
also needs a load generator that sends open-loop arrivals with the pulse,
and clients with real timeouts and retries. Last, it needs server counters for the
attempts, the abandoned work and the queue length over time.
