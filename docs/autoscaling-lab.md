# Autoscaling: a fleet that grows and shrinks with a warm-up delay

The earlier serving labs hold one arrival rate and one fleet size for the
whole run. A real fleet gets more traffic at some times of the day, and an
autoscaler adds replicas when the traffic goes up. A new replica does not
serve at once: it must start, load its weights and warm up. This lab puts
a step up and a step down in the offered load. It compares two static
fleets with autoscalers that have different thresholds and warm-up
delays.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each request gets one of them with a seeded uniform draw.
3. It draws open-loop arrivals in three steps, each 500 ms long. The
   offered load is 2 replicas of work in step 0, 6 in step 1 and 2 in
   step 2. This gives 5046 requests.
4. It sends the same requests to one central FIFO queue in front of each
   fleet. The static fleet `static-mean` has 4 replicas, near the mean
   load of 10/3. The static fleet `static-peak` has 8 replicas, above the
   peak load of 6.
5. Each autoscaler starts with 3 replicas. It checks its signal every
   10 ms and adds or removes one replica, between 2 and 10. It runs with
   each warm-up delay: 0, 10, 50 and 150 ms.
6. It gives each result for the whole run, for each step and for the
   100 ms window after the step up.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
the load steps, the warm-up delay and the autoscaler are a model. The
service times come from one recorded run on one Apple host. No NVIDIA GPU,
vLLM or Kubernetes ran for this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.scale_cli report \
  --config config/scale.json \
  --output /tmp/scale.json
PYTHONPATH=src python -m ai_journey.scale_cli verify \
  --config config/scale.json \
  --report /tmp/scale.json
```

The parser uses the program name `ai-journey-scale`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. For each row, it prints one line.
  The line gives the mean and p99 sojourn time, the p99 after the step
  up, the replica-seconds and the count of scale events. Then it prints
  the seal last. With `--output`, it checks the report with
  the verifier and then writes the file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, static fleets,
  autoscalers and warm-up delays.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

The pinned config gives the seal
`f848b2bec8a71ef3b3ed5f52e602044b95312e440d8c51bc81ebdf72b735d87c`.

## Rules

- Arrivals: slot `s` of 10000 ns holds an arrival with the SHA-256 draw
  of the arrivals lab. In a step with the offered load `a`, the slot
  probability is `p = a * slot_ns / mean(S)`.
- Service and percentiles: the rules of the replica speeds lab. The
  percentiles are the nearest rank, as in the latency tails lab.
- Fleet: each replica serves one request at a time. A free ready replica
  takes the next request of the FIFO queue at once, the replica with the
  lowest index first. At one time, the finishes go first, then the ends
  of warm-up, then the arrivals, then the dispatch, then the check.
- Signal: the provisioned replicas serve or warm up and do not drain. The
  `queue` signal is the requests in the system over the provisioned
  replicas. The `busy` signal is the replicas in service over the
  provisioned replicas.
- Move: a signal above `up` adds one replica, and a signal below `down`
  removes one. A move goes only inside the bounds 2 and 10, and only 20 ms
  or more after the last scale event.
- Warm-up: an added replica starts at the check, costs from that time and
  takes work only after the warm-up delay.
- Removal: the autoscaler removes the provisioned replica with the highest
  index. An idle or warming replica stops at once. A busy replica drains:
  it takes no new request and stops at the finish of its request.
- Cost: the replica-time of a run is the sum over the replicas of the
  time from the start to the stop. The run ends at the later of 1500 ms
  and the last finish.
- Window: the window after the step up holds the requests that arrive in
  the 100 ms after the start of step 1.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 5046 drawn service
times have a mean of 990223.8 ns. The p99 of the drawn service times is
1746167 ns.

## The static fleets

Each time is in ns.

| Fleet | Replicas | Mean sojourn | p99 sojourn | p99 after the step up | Replica-seconds |
|---|---|---|---|---|---|
| static-mean | 4 | 101270862.1 | 243562580 | 47596617 | 6.019 |
| static-peak | 8 | 1041600.3 | 2018168 | 2018168 | 12.003 |

| Fleet | Step | Offered | Requests | Mean sojourn | p99 sojourn |
|---|---|---|---|---|---|
| static-mean | 0 | 2/1 | 992 | 1045370.6 | 2024458 |
| static-mean | 1 | 6/1 | 3013 | 123250302.5 | 243002497 |
| static-mean | 2 | 2/1 | 1041 | 133162921.3 | 244726738 |
| static-peak | 0 | 2/1 | 992 | 991529.0 | 1746167 |
| static-peak | 1 | 6/1 | 3013 | 1075010.5 | 2090709 |
| static-peak | 2 | 2/1 | 1041 | 992614.9 | 1746167 |

- The fleet for the mean gets 6 replicas of work on 4 replicas in step 1,
  so its queue grows for the whole step. Its p99 sojourn time is 120.68 times the
  p99 of the fleet for the peak.
- The queue of the fleet for the mean stays in step 2: the requests of
  step 2 wait behind the requests of step 1.
- The fleet for the peak costs 1.99 times the replica-seconds of the fleet
  for the mean. Its p99 stays near the p99 of the service times.

## The autoscalers

The three autoscalers have these signals and thresholds:

- `queue-1` adds a replica when the queue signal is above 1 and removes
  one when it is below 0.25.
- `queue-3` adds a replica when the queue signal is above 3 and removes
  one when it is below 0.5.
- `busy-90` adds a replica when the busy signal is above 0.9 and removes
  one when it is below 0.5.

Each time is in ns, and each warm-up is in ms.

| Autoscaler | Warm-up | Mean sojourn | p99 sojourn | p99 after the step up | Replica-seconds | Scale ups | Scale downs | Most replicas |
|---|---|---|---|---|---|---|---|---|
| queue-1 | 0 | 1253843.6 | 5195208 | 5718042 | 9.141 | 14 | 14 | 10 |
| queue-1 | 10 | 1522545.5 | 7920165 | 8590415 | 9.131 | 15 | 15 | 10 |
| queue-1 | 50 | 3242475.4 | 22000589 | 22844042 | 9.261 | 15 | 15 | 10 |
| queue-1 | 150 | 11809063.2 | 52059086 | 47596617 | 9.861 | 14 | 14 | 10 |
| queue-3 | 0 | 4579138.2 | 29086128 | 29897288 | 6.401 | 17 | 18 | 9 |
| queue-3 | 10 | 5970895.8 | 35756461 | 36590253 | 6.882 | 19 | 20 | 10 |
| queue-3 | 50 | 12920045.4 | 61894958 | 62932746 | 7.339 | 19 | 19 | 10 |
| queue-3 | 150 | 3365869.0 | 17657336 | 3979914 | 8.973 | 19 | 20 | 10 |
| busy-90 | 0 | 1095616.8 | 2649418 | 2854000 | 8.531 | 26 | 26 | 10 |
| busy-90 | 10 | 1173093.0 | 3947625 | 3979914 | 8.531 | 26 | 26 | 10 |
| busy-90 | 50 | 34116836.8 | 88958126 | 84997995 | 7.530 | 21 | 20 | 10 |
| busy-90 | 150 | 94394043.1 | 179604157 | 105607078 | 6.920 | 12 | 12 | 8 |

- Each of the 12 autoscaled runs costs less than the fleet for the peak:
  from 53.3 to 82.2 percent of its replica-seconds.
- With no warm-up, `busy-90` has a p99 of 1.31 times the p99 of the fleet
  for the peak, for 71.1 percent of its replica-seconds.
- With no warm-up, `queue-3` costs 6.401 replica-seconds, near the 6.019
  of the fleet for the mean. Its p99 is 8.37 times lower than the p99 of
  the fleet for the mean.
- The high threshold of `queue-3` waits for a long queue before it adds a
  replica. With no warm-up, its p99 is 5.60 times the p99 of `queue-1`.
- Each autoscaled run adds and removes replicas many times: from 12 to
  26 scale ups. The random gaps of the arrivals move the signal above
  and below the thresholds in the low steps too.

## The warm-up delay and the tail after the step up

Each value is the p99 sojourn time in ns of the requests that arrive in
the 100 ms window after the step up.

| Autoscaler | 0 ms | 10 ms | 50 ms | 150 ms |
|---|---|---|---|---|
| queue-1 | 5718042 | 8590415 | 22844042 | 47596617 |
| queue-3 | 29897288 | 36590253 | 62932746 | 3979914 |
| busy-90 | 2854000 | 3979914 | 84997995 | 105607078 |

Each value is the count of provisioned replicas at the step up.

| Autoscaler | 0 ms | 10 ms | 50 ms | 150 ms |
|---|---|---|---|---|
| queue-1 | 5 | 5 | 5 | 5 |
| queue-3 | 2 | 2 | 2 | 9 |
| busy-90 | 6 | 6 | 2 | 3 |

Each value is the count of scale ups in the window after the step up.

| Autoscaler | 0 ms | 10 ms | 50 ms | 150 ms |
|---|---|---|---|---|
| queue-1 | 5 | 5 | 5 | 5 |
| queue-3 | 5 | 5 | 5 | 0 |
| busy-90 | 4 | 4 | 2 | 1 |

- For `queue-1` and `busy-90`, each longer warm-up gives a higher p99
  after the step up. From no warm-up to 150 ms, the p99 of `queue-1`
  goes up 8.32 times, and the p99 of `busy-90` goes up 37.00 times.
- The autoscaler sees the queue at the next check, but the new replica
  serves only after its warm-up. During the warm-up, the queue of the high
  step grows on the replicas that are ready.
- With a warm-up of 150 ms, `queue-1` has the window numbers of the
  fleet for the mean, except the replica-time. The warm-up is longer than
  the window, so no replica that it adds after the step up serves in the
  window.
- The busy signal counts a warming replica as provisioned, but a warming
  replica is never in service. With one warming replica of 5, the busy
  signal is at most 0.8, below the threshold 0.9. Thus a long warm-up
  stops `busy-90` from adding more replicas until the warm-up ends.
- `queue-3` with a warm-up of 150 ms is the exception: it has the lowest
  p99 after the step up of its row. In step 0, near 300 ms, a short burst
  put its queue signal above 3. Its new replicas did not serve for the
  150 ms of the warm-up. Thus it added a replica every 20 ms from 300 to
  440 ms. It had
  9 replicas at the step up. This comes from the timing of one
  burst, not from the long warm-up.

## What the model leaves out

The lab is a model of an autoscaler on a central queue, not a test of a
real autoscaler. A real replica does not serve at full speed at the end
of a fixed warm-up, and its warm-up time changes from start to start. A
real load balancer does not hold one central queue. A real autoscaler,
such as the Kubernetes Horizontal Pod Autoscaler, reads metrics that are
seconds old. It can also add more than one replica at a time.

A real test needs a fleet of servers that start from cold and a load
generator that sends the same steps. It needs the measured start time,
queue and latency of each replica. It also needs many seeds of the arrivals,
because one burst can change the result of one run, as with `queue-3`.
