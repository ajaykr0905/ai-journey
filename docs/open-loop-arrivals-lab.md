# Open-loop arrivals: the queue wait that a closed-loop test hides

The Day 87 load test is a closed loop. At concurrency 1, it sends a request
only when the last one returns, so no request waits in a queue. A real
client does not wait for the server. Requests arrive at their own times,
and when the server is busy, they wait. This lab shows that wait. It serves
open-loop arrivals with the recorded service times of the Day 87 run, at
four offered loads.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the end-to-end latencies of the CPU side at batch size 1 as
   the service times: 24 samples, used in order for 400 requests.
3. For each offered load, it draws 400 open-loop arrival times from seeded
   slots, with integers only.
4. It serves the arrivals in a queue with one server, first in, first out.
5. It gives the percentiles of the service time, the queue wait and the
   sojourn time, and the mean wait beside the M/G/1 formula.
6. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The queue is a
model. The service times are recorded values from one Apple host. No
NVIDIA GPU or vLLM ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.arrivals_cli report \
  --config config/arrivals.json \
  --output /tmp/arrivals.json
PYTHONPATH=src python -m ai_journey.arrivals_cli verify \
  --config config/arrivals.json \
  --report /tmp/arrivals.json
```

The parser uses the program name `ai-journey-arrivals`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. It prints three lines for each load,
  one fixed-concurrency line and the seal. The three lines of a load are
  the open-loop line, the closed-loop line and the connection sweep. With
  `--output`, it checks the report with the verifier and then writes the
  file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals: time is cut into slots of 10000 ns. Each slot holds one
  arrival with the probability `p`, from one SHA-256 draw over the seed
  and the slot index. The gaps are geometric, the discrete form of the
  exponential gaps of a Poisson process.
- Offered load: `rho = (p / slot_ns) * mean(S)`. The lab picks `p` so that
  `rho` is the declared load exactly.
- Queue: one server, first in, first out. Each request starts at its
  arrival or at the finish of the request before it, whichever is later.
  The wait is the start minus the arrival. The sojourn time is the wait
  plus the service time.
- M/G/1 mean wait: `lambda * mean(S**2) / (2 * (1 - rho))` for `rho < 1`.
  At `rho >= 1`, no steady state exists, and the report gives no value.
- Percentiles: the nearest rank, as in the latency tails lab. With 400
  samples, no percentile of this report is the maximum.
- Closed loop: the sender sends each request at its intended send time or
  at the previous response, whichever is later. The recorded latency is
  the response time minus the send. The corrected latency uses the
  intended send time: `corrected latency = response time - intended send
  time`.
- Connections: with `c` connections, a request leaves at its intended
  send time or at the response of the request `c` places before,
  whichever is later. The one server serves the requests in send order.
- Fixed concurrency: `c` connections and no send schedule. The server is
  busy from time 0, so request `i` finishes at the sum of the first
  `i + 1` service times.

All four loads use the same seed. A slot that holds an arrival at a low
load also holds one at a higher load, so the runs are coupled.

## Results

The mean service time is 993620.9 ns. `Waited` counts the requests with a
wait above zero. `Most in system` counts the requests in the system just
after an arrival, with that arrival. The waits are in nanoseconds.

| Load | Slot probability | Waited | Most in system | Mean wait | M/G/1 mean wait | Busy fraction |
|---|---|---|---|---|---|---|
| 0.5 | 2000000/397448369 | 194 | 5 | 511973.1 | 583290.1 | 0.501691 |
| 0.8 | 3200000/397448369 | 328 | 12 | 2376226.8 | 2333160.4 | 0.828341 |
| 0.95 | 3800000/397448369 | 374 | 20 | 4993858.1 | 11082511.9 | 0.947158 |
| 1.1 | 4400000/397448369 | 399 | 38 | 21200015.2 | none | 1.000000 |

The percentiles of the three times are in nanoseconds:

| Load | Percentile | Service | Wait | Sojourn |
|---|---|---|---|---|
| 0.5 | p50 | 991250 | 0 | 1314709 |
| 0.5 | p90 | 1579459 | 1645459 | 2783084 |
| 0.5 | p99 | 1746167 | 3137875 | 3958124 |
| 0.8 | p50 | 991250 | 1596291 | 2617041 |
| 0.8 | p90 | 1579459 | 5872250 | 6762167 |
| 0.8 | p99 | 1746167 | 10022125 | 11175459 |
| 0.95 | p50 | 991250 | 4049707 | 5113958 |
| 0.95 | p90 | 1579459 | 10196207 | 11375998 |
| 0.95 | p99 | 1746167 | 15124540 | 15913581 |
| 1.1 | p50 | 991250 | 22859371 | 23997580 |
| 1.1 | p90 | 1579459 | 28620329 | 29586370 |
| 1.1 | p99 | 1746167 | 33336453 | 34332453 |

Read the tables with these facts:

- The service percentiles are the same at each load. A closed-loop test
  at concurrency 1 sees these values only.
- At the load 0.5, 194 of 400 requests wait. The p99 sojourn time is
  3958124 ns, more than twice the p99 service time of 1746167 ns.
- At the load 0.8, the p99 sojourn time is 11175459 ns, more than six
  times the p99 service time. The simulated mean wait of 2376226.8 ns is
  near the M/G/1 value of 2333160.4 ns.
- At the load 0.95, the simulated mean wait is 4993858.1 ns, less than
  half of the M/G/1 value of 11082511.9 ns. Near full load, the queue
  needs many more than 400 requests to reach its steady state. Thus 400
  requests do not measure the steady-state wait at this load.
- At the load 1.1, the server cannot keep up. 399 of 400 requests wait,
  and the wait grows during the whole run.

## A closed-loop sender on the same schedule

A load test tool with one connection has an intended send time for each
request. In this lab, that time is the arrival time of the open-loop run.
The tool cannot send a request before the previous response arrives.
After a slow response, the next sends are late. The tool measures each
latency from its own late send, so it records the service time only.
This is coordinated omission. The tool leaves out the time that the
requests spent behind the slow one.

The corrected latency starts at the intended send time. With one server
and one connection, the corrected latency is the open-loop sojourn time.
The verifier uses this fact and gets the closed-loop numbers from its own
queue loop. The times are in nanoseconds:

| Load | Delayed sends | Sent by schedule end | Largest send lag | p99 recorded | p99 corrected | p99 hidden |
|---|---|---|---|---|---|---|
| 0.5 | 194 | 400 | 4125833 | 1746167 | 3958124 | 2211957 |
| 0.8 | 328 | 397 | 11035667 | 1746167 | 11175459 | 9429292 |
| 0.95 | 374 | 388 | 17029040 | 1746167 | 15913581 | 14167414 |
| 1.1 | 399 | 369 | 35269702 | 1746167 | 34332453 | 32586286 |

Read the table with these facts:

- `Delayed sends` counts the requests that left after their intended
  send time. It is the same count as `Waited`.
- `Sent by schedule end` counts the requests that left by the last
  intended send time. At the load 1.1, only 369 of 400 requests left on
  schedule. The tool sends less than the schedule asks for, and its
  latency report does not show this.
- `p99 hidden` is the p99 corrected latency minus the p99 recorded
  latency. It is a difference of two percentiles, not a percentile of the
  differences.
- At the load 0.95, the tool records a p99 of 1746167 ns. The p99 from
  the intended send time is 15913581 ns, more than nine times as large.

## More connections

A sender with more connections can have more requests in flight. It
sends a request when any connection is free. The server still finishes
each request at the same time, so the corrected latency does not change.
The sender records more of the wait, and it hides less. With `c`
connections, a request leaves at its intended time or at the response of
the request `c` places before. The verifier uses this formula.

The table gives the hidden p99 time in nanoseconds for each connection
count. `Most in system` is from the first table:

| Load | Most in system | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| 0.5 | 5 | 2211957 | 938457 | 19749 | 0 | 0 | 0 |
| 0.8 | 12 | 9429292 | 7989084 | 6003625 | 2111709 | 0 | 0 |
| 0.95 | 20 | 14167414 | 12727206 | 10156497 | 6759790 | 596916 | 0 |
| 1.1 | 38 | 32586286 | 31146078 | 28575369 | 25118495 | 17667953 | 2484084 |

- At the load 0.5, 8 connections hide nothing. When the connections are
  at least the most requests in the system, no send is late.
- At the load 1.1, 32 connections still hide 2484084 ns at p99. Above
  full load, the queue grows during the whole run. Thus the number of
  connections that hides nothing grows with the length of the run.

## Fixed concurrency

A fixed-concurrency test keeps the same number of requests in flight,
with no send schedule. Each connection sends its next request when its
response arrives. With one server, the server never waits for work. The
report runs this test with the same service times and connection counts
as the sweep above. The latencies are in nanoseconds:

| Connections | Requests per second | Mean latency | p99 latency |
|---|---|---|---|
| 1 | 1006.420 | 993620.9 | 1746167 |
| 2 | 1006.420 | 1985546.5 | 3186375 |
| 4 | 1006.420 | 3963332.3 | 5757084 |
| 8 | 1006.420 | 7876772.2 | 9213958 |
| 16 | 1006.420 | 15583338.8 | 16664500 |
| 32 | 1006.420 | 30544904.8 | 33031541 |

- The throughput is 1006.420 requests per second at each count. More
  connections do not make the server faster. They only add requests that
  wait.
- With 32 connections, the mean latency is 30544904.8 ns, near 32 times
  the mean service time. Little's law gives this value: the mean latency
  is the requests in flight divided by the throughput. The value is a
  little lower, because the first requests have fewer requests in front
  of them.
- A fixed-concurrency test thus sets its own load, and the server is
  always busy. Its latency shows the connection count, not the latency
  at a request rate.

## What this changes for a load test

A closed-loop load test reports the service time. When the real arrivals
do not wait for the server, the latency that a client sees includes the
queue wait. Near full load, that wait is much larger than the service
time. Use these steps for the real Day 87 load test with `vllm bench
serve`:

1. Run the test with a request rate, not only with a fixed concurrency.
   An open-loop rate shows the queue wait.
2. Give the offered load or the request rate beside each latency
   percentile.
3. Near full load, send many more requests, or give the result as a
   value that is not a steady state.
4. Keep the per-request send times and finish times, so that a test can
   split the latency into the wait and the service.
5. Measure each latency from the intended send time of the request, not
   from the time that the tool sent it. A tool that waits for each
   response hides the wait also when it follows a fixed rate.
6. When the tool has a fixed number of connections, give that number
   beside the result. Fewer connections than requests in the system hide
   part of the wait.

A batching server does not serve one request at a time. This model thus
does not predict the latency of vLLM. It shows only how a closed loop
hides the queue.

## Evidence boundary

- `new_measurement` and `server_ran` are false.
- `queue_model` and `service_times_recorded` are true.
- `gpu_nvidia`, `vllm` and `production_claim` are false.

## Pinned seal

The report of `config/arrivals.json` has the seal
`502af04cf3ec15e31ba710b8ae578d79a02377917aff87aed311067c4abce85f`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
