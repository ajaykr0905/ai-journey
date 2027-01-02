# Hedged requests: a second copy after a delay

The replica speeds lab gives each replica a slowdown factor. A request
that goes to a slow or busy replica has a long sojourn time, and the
p99 of the fleet comes from those requests. A hedged request sends a
second copy to another replica when the first copy has not finished
after a hedge delay. The first response wins. The copy can cut the
tail, but each copy adds work to the fleet. This lab shows where the
hedge cuts the p99 and where the extra work makes the wait longer.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 1000 requests gets one of them with a seeded uniform draw. The
   copy of each request gets a second draw of its own.
3. It uses the four fleets of the replica speeds lab: 1-1-1-1, 1-1-1-2,
   1-1-2-2 and 1-1-1-4. For each fleet and load, it draws the 1000
   open-loop arrivals of that lab.
4. The primary copy of each request goes to the replica of the weighted
   random policy, so each replica has the load of the fleet.
5. It sends the requests with no hedge. The p50, p90 and p95 of those
   sojourn times are the three hedge delays.
6. For each delay, it sends the same requests with the two modes of the
   other copy: `cancel` and `no-cancel`.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
their factors, the hedge and the balancer are a model. The service times
are recorded values from one Apple host. No NVIDIA GPU or vLLM ran for
this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.hedge_cli report \
  --config config/hedge.json \
  --output /tmp/hedge.json
PYTHONPATH=src python -m ai_journey.hedge_cli verify \
  --config config/hedge.json \
  --report /tmp/hedge.json
```

The parser uses the program name `ai-journey-hedge`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. For each row, it prints one line
  with the p99 sojourn time of no hedge and of each hedged run. The line
  also gives the extra work of each hedged run. Then it prints the seal last. With
  `--output`, it checks the report with the verifier and then writes the
  file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, delays and modes.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals, service, fleets and percentiles: the rules of the replica
  speeds lab. The percentiles are the nearest rank, as in the latency
  tails lab.
- Primary: request `i` goes to the replica of the weighted random policy.
  On replica `r` it takes `s[i] * f[r]` ns.
- Delay: the delay of the percentile `q` is the nearest-rank `q`
  percentile of the sojourn times with no hedge, on the same arrivals and
  fleet.
- Hedge: at `a[i] + d`, if no copy of request `i` has finished, the copy
  goes to the replica, other than the primary, with the least work left.
  The work left is the rest of the copy in service plus the work of each
  copy in the queue. The copy takes `h[i] * f[r]` ns, with `h[i]` its own
  draw.
- Response: the sojourn time ends at the first finish of a copy. The wait
  is the start of that copy minus the arrival.
- Modes: `cancel` takes the other copy out of its queue, or stops it in
  service at the response. `no-cancel` lets the other copy run to its end.
- Order: at one time, the finishes come first by replica, then the
  arrivals, then the hedge checks, each by request. A copy that finishes
  at `a[i] + d` stops the hedge.
- Work: `hedge_rate` is the share of the requests that sent a copy.
  `busy_ns` is the work that each replica did, with the part of a stopped
  copy up to its stop. `extra_work` is the busy time of the fleet over the
  busy time with no hedge, minus 1.

## Hedge delays

Each delay comes from the run with no hedge on the same fleet and load.
The delays are in ns.

| Fleet | Load | Capacity | p50 delay | p90 delay | p95 delay |
|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 4/1 | 1301250 | 2748291 | 3218664 |
| 1-1-1-1 | 0.8 | 4/1 | 2209916 | 6001625 | 8005040 |
| 1-1-1-1 | 0.95 | 4/1 | 3923747 | 12614996 | 18894832 |
| 1-1-1-2 | 0.5 | 7/2 | 1378709 | 3386082 | 4212918 |
| 1-1-1-2 | 0.8 | 7/2 | 2778459 | 8186254 | 10580002 |
| 1-1-1-2 | 0.95 | 7/2 | 4933915 | 14130586 | 16226667 |
| 1-1-2-2 | 0.5 | 3/1 | 1545250 | 3554000 | 4572291 |
| 1-1-2-2 | 0.8 | 3/1 | 2697082 | 7391498 | 12049748 |
| 1-1-2-2 | 0.95 | 3/1 | 4601457 | 12018366 | 19878330 |
| 1-1-1-4 | 0.5 | 13/4 | 1378709 | 3597083 | 5025668 |
| 1-1-1-4 | 0.8 | 13/4 | 2515501 | 7043789 | 11172792 |
| 1-1-1-4 | 0.95 | 13/4 | 5058666 | 14541320 | 18221071 |

Each delay is longer than the one before it in each row, and each
delay grows with the load. At the loads 0.5 and 0.8, a slow replica in the
fleet makes each delay longer. At the load 0.95, the p95 delay of
1-1-1-2 and 1-1-1-4 is shorter than the p95 delay of 1-1-1-1.

## Sojourn times

Each hedged run has the name of its delay and its mode. The mean sojourn
times are in ns.

| Fleet | Load | No hedge | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | p95 cancel | p95 no-cancel |
|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 1499535.4 | 1422529.7 | 7123186.7 | 1497571.6 | 1722521.2 | 1493890.7 | 1636281.7 |
| 1-1-1-1 | 0.8 | 2957403.9 | 2693755.9 | 87361298.6 | 2709379.4 | 58180664.5 | 2793178.4 | 3184174.1 |
| 1-1-1-1 | 0.95 | 5686244.4 | 6327611.1 | 102478506.8 | 5445316.4 | 10149685.3 | 5566412.0 | 5872130.5 |
| 1-1-1-2 | 0.5 | 1763725.7 | 1595508.3 | 7241819.4 | 1700082.3 | 1851821.8 | 1723992.5 | 1796639.6 |
| 1-1-1-2 | 0.8 | 3769824.8 | 3233929.5 | 96350469.9 | 3299817.0 | 8605881.1 | 3613491.1 | 6249154.2 |
| 1-1-1-2 | 0.95 | 6499507.0 | 5814988.7 | 118062828.7 | 6300317.3 | 10909619.6 | 6414463.3 | 8036542.6 |
| 1-1-2-2 | 0.5 | 1972661.2 | 1746804.8 | 5208545.4 | 1879997.8 | 1966350.3 | 1906147.5 | 1950927.0 |
| 1-1-2-2 | 0.8 | 4021911.3 | 4194591.8 | 120357980.5 | 3617897.0 | 15331137.1 | 3754346.2 | 6103797.2 |
| 1-1-2-2 | 0.95 | 6488268.1 | 7174537.8 | 146591096.9 | 6402497.3 | 14366541.3 | 6411158.5 | 8059072.6 |
| 1-1-1-4 | 0.5 | 1866515.4 | 1545863.9 | 5344370.6 | 1731143.1 | 1794896.6 | 1784509.2 | 1825398.3 |
| 1-1-1-4 | 0.8 | 4038636.0 | 3852154.1 | 108543968.4 | 3484766.9 | 10102430.1 | 3678389.5 | 7213727.1 |
| 1-1-1-4 | 0.95 | 7086399.7 | 6871544.2 | 114933246.2 | 6558936.1 | 10830360.8 | 6600850.0 | 7915837.8 |

The p99 sojourn times are in ns.

| Fleet | Load | No hedge | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | p95 cancel | p95 no-cancel |
|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 4195915 | 3296333 | 19239334 | 3858041 | 4497789 | 3910000 | 4393039 |
| 1-1-1-1 | 0.8 | 11189876 | 7835497 | 182047585 | 8041291 | 145443211 | 9028457 | 10074793 |
| 1-1-1-1 | 0.95 | 23195710 | 11954498 | 218301857 | 16105664 | 48897417 | 19667415 | 20841710 |
| 1-1-1-2 | 0.5 | 6618418 | 3645960 | 17744784 | 4673291 | 5351958 | 5287918 | 5469335 |
| 1-1-1-2 | 0.8 | 13860915 | 8938667 | 203513107 | 9677459 | 49415833 | 12271378 | 33961166 |
| 1-1-1-2 | 0.95 | 20562419 | 12187959 | 246608144 | 16993295 | 47504332 | 18879711 | 24198914 |
| 1-1-2-2 | 0.5 | 8500336 | 3920584 | 13021495 | 5214416 | 5375998 | 5940750 | 6062541 |
| 1-1-2-2 | 0.8 | 24546500 | 11781418 | 244490059 | 11856088 | 78184652 | 15501335 | 24020378 |
| 1-1-2-2 | 0.95 | 36910668 | 19358329 | 302814399 | 22220375 | 78763125 | 28121665 | 36910668 |
| 1-1-1-4 | 0.5 | 9496168 | 3299542 | 12800705 | 5126167 | 5207125 | 6272459 | 6282085 |
| 1-1-1-4 | 0.8 | 34556500 | 10684629 | 225769146 | 11439874 | 59172958 | 15155252 | 42260123 |
| 1-1-1-4 | 0.95 | 35754832 | 19058867 | 259736434 | 19582984 | 52894328 | 21843292 | 35754832 |

- With `cancel`, each delay cuts the p99 of each row. The largest cut is
  on 1-1-1-4 at the load 0.8: the p50 delay takes the p99 from 34556500 ns
  to 10684629 ns. On 1-1-1-1 at the load 0.5, it takes the p99 from
  4195915 ns to 3296333 ns.
- With `cancel`, the p50 delay makes the mean sojourn time longer in
  three rows: 1-1-1-1 at 0.95 and 1-1-2-2 at 0.8 and 0.95. The p99 is
  shorter in those rows.
- With `no-cancel`, the p50 delay makes the p99 of each row longer. On
  1-1-1-1 at the load 0.8, the p99 goes from 11189876 ns to 182047585 ns.
- With `no-cancel`, the p95 delay does not change the p99 of 1-1-2-2 and
  1-1-1-4 at the load 0.95.

## Hedge rate and extra work

The hedge rate is the share of the requests that sent a copy.

| Fleet | Load | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | p95 cancel | p95 no-cancel |
|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 0.518 | 0.869 | 0.100 | 0.170 | 0.046 | 0.094 |
| 1-1-1-1 | 0.8 | 0.578 | 0.974 | 0.060 | 0.828 | 0.028 | 0.052 |
| 1-1-1-1 | 0.95 | 0.828 | 0.929 | 0.087 | 0.248 | 0.036 | 0.050 |
| 1-1-1-2 | 0.5 | 0.539 | 0.917 | 0.094 | 0.127 | 0.046 | 0.055 |
| 1-1-1-2 | 0.8 | 0.522 | 0.963 | 0.047 | 0.245 | 0.035 | 0.176 |
| 1-1-1-2 | 0.95 | 0.625 | 0.941 | 0.073 | 0.243 | 0.039 | 0.123 |
| 1-1-2-2 | 0.5 | 0.538 | 0.878 | 0.100 | 0.118 | 0.043 | 0.052 |
| 1-1-2-2 | 0.8 | 0.655 | 0.984 | 0.103 | 0.329 | 0.031 | 0.142 |
| 1-1-2-2 | 0.95 | 0.613 | 0.974 | 0.134 | 0.266 | 0.031 | 0.114 |
| 1-1-1-4 | 0.5 | 0.533 | 0.894 | 0.096 | 0.107 | 0.044 | 0.050 |
| 1-1-1-4 | 0.8 | 0.616 | 0.979 | 0.109 | 0.271 | 0.039 | 0.200 |
| 1-1-1-4 | 0.95 | 0.611 | 0.900 | 0.096 | 0.222 | 0.050 | 0.092 |

The extra work is the busy time of the fleet over the busy time with no
hedge, minus 1.

| Fleet | Load | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | p95 cancel | p95 no-cancel |
|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 0.1715 | 0.8963 | 0.0342 | 0.1739 | 0.0151 | 0.0972 |
| 1-1-1-1 | 0.8 | 0.1342 | 1.0025 | 0.0199 | 0.8438 | 0.0092 | 0.0515 |
| 1-1-1-1 | 0.95 | 0.0831 | 0.9547 | 0.0131 | 0.2461 | 0.0069 | 0.0486 |
| 1-1-1-2 | 0.5 | 0.1634 | 0.9603 | 0.0226 | 0.1330 | 0.0051 | 0.0550 |
| 1-1-1-2 | 0.8 | 0.1180 | 1.0055 | 0.0033 | 0.2482 | 0.0036 | 0.1831 |
| 1-1-1-2 | 0.95 | 0.0827 | 0.9813 | 0.0077 | 0.2430 | 0.0041 | 0.1257 |
| 1-1-2-2 | 0.5 | 0.1560 | 0.9184 | 0.0267 | 0.1193 | 0.0114 | 0.0521 |
| 1-1-2-2 | 0.8 | 0.1359 | 1.0338 | 0.0125 | 0.3289 | 0.0027 | 0.1372 |
| 1-1-2-2 | 0.95 | 0.0769 | 1.0199 | 0.0078 | 0.2682 | -0.0002 | 0.1112 |
| 1-1-1-4 | 0.5 | 0.0834 | 0.9116 | 0.0048 | 0.1012 | -0.0009 | 0.0442 |
| 1-1-1-4 | 0.8 | 0.0970 | 1.0033 | -0.0028 | 0.2435 | -0.0096 | 0.1727 |
| 1-1-1-4 | 0.95 | 0.0687 | 0.9153 | -0.0044 | 0.2013 | -0.0111 | 0.0769 |

The mean waits are in ns.

| Fleet | Load | No hedge | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | p95 cancel | p95 no-cancel |
|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 509099.9 | 498439.4 | 6212980.0 | 516051.3 | 740794.9 | 508004.1 | 653533.9 |
| 1-1-1-1 | 0.8 | 1966968.4 | 1760812.4 | 86380377.8 | 1727268.8 | 57190229.0 | 1809619.6 | 2202001.3 |
| 1-1-1-1 | 0.95 | 4695808.8 | 5371424.8 | 101488071.3 | 4464298.8 | 9159249.8 | 4581042.9 | 4885791.5 |
| 1-1-1-2 | 0.5 | 638017.3 | 616855.0 | 6277174.7 | 609813.5 | 762311.4 | 625477.8 | 700094.8 |
| 1-1-1-2 | 0.8 | 2644116.5 | 2191392.7 | 95275814.3 | 2186919.0 | 7494817.8 | 2495113.4 | 5131713.6 |
| 1-1-1-2 | 0.95 | 5373798.7 | 4743964.8 | 116942497.4 | 5187196.8 | 9787775.0 | 5295410.4 | 6912541.3 |
| 1-1-2-2 | 0.5 | 664309.2 | 671483.2 | 4152589.6 | 616264.6 | 717565.1 | 623955.6 | 668885.8 |
| 1-1-2-2 | 0.8 | 2713559.3 | 2998878.3 | 119134026.7 | 2349458.7 | 14034791.9 | 2460887.2 | 4824295.5 |
| 1-1-2-2 | 0.95 | 5179916.1 | 5945392.4 | 145287859.3 | 5132758.7 | 13069960.4 | 5125711.6 | 6767146.6 |
| 1-1-1-4 | 0.5 | 640496.9 | 583364.7 | 4407915.2 | 685094.5 | 761434.9 | 656504.7 | 717904.7 |
| 1-1-1-4 | 0.8 | 2812617.5 | 2849240.5 | 107530565.0 | 2336065.5 | 8948870.5 | 2503807.1 | 6045848.3 |
| 1-1-1-4 | 0.95 | 5860381.2 | 5773684.0 | 113767656.9 | 5399381.1 | 9635195.4 | 5426159.1 | 6744173.3 |

- With `cancel`, the extra work is at most 0.1715, on 1-1-1-1 at the
  load 0.5 with the p50 delay. It is below 0 in six runs on 1-1-2-2 and
  1-1-1-4. There, a copy on a fast replica stops a primary on a slow
  replica, so the fleet does less work than with no hedge.
- With `no-cancel`, the p50 delay sends a copy for 0.869 to 0.984 of the
  requests and adds 0.8963 to 1.0338 of extra work. At the loads 0.8 and
  0.95, that work is more than the capacity of the fleet. So the queues
  grow to the end of the run. On 1-1-1-1 at the load 0.8, the mean wait
  goes from 1966968.4 ns to 86380377.8 ns.
- The extra work feeds the hedge. On 1-1-1-1 at the load 0.8, the p90
  delay sends a copy for 0.060 of the requests with `cancel`. With
  `no-cancel`, it sends a copy for 0.828 of them. The extra work makes
  more requests reach the delay.

## What the lab is a model of

The lab is a model of hedged requests on a FIFO fleet with a balancer
that knows the work left at each replica. A cancel stops the other copy
at once and costs nothing. The copy takes an independent draw of the
service time. A real test needs real replicas with their own service
time tails and a real cancel path with its delay and cost. It also needs
a measured p99 and busy time for each delay and mode.

## Seal

The pinned config gives the seal
`e93a498f074a5839124b283b2216d93690169691328f00b1f6bc2fe68dc828a6`.
