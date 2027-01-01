# Priority classes: interactive and batch requests in one queue

The earlier labs send one class of requests. A real serving fleet often
has two: interactive requests, where a user waits for the answer, and
batch requests, where a job can wait. This lab sends both classes to one
central queue in front of four identical replicas. It compares the FIFO
order with the strict priority of the interactive class and with a
weighted fair share of the starts between the classes.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 2000 requests gets one of them with a seeded uniform draw.
3. For each load, it draws the 2000 open-loop arrivals of the replica
   speeds lab for the fleet 1-1-1-1.
4. For each interactive share of 20, 50 and 80 percent, it gives each
   request a class with a seeded draw. The class does not change the
   service time of the request.
5. It sends the same requests with the policies `fifo`, `strict` and
   `weighted` with the weights 2, 4 and 8.
6. It gives the mean wait, the percentiles of the wait and the longest
   wait of each class, and it checks the conservation law.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
the classes, the queue and the policies are a model. The service times
come from recorded values of one Apple host. No NVIDIA GPU or vLLM ran for
this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.priority_cli report \
  --config config/priority.json \
  --output /tmp/priority.json
PYTHONPATH=src python -m ai_journey.priority_cli verify \
  --config config/priority.json \
  --report /tmp/priority.json
```

The parser uses the program name `ai-journey-priority`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. For each row, it prints one line
  for each class. Each line gives the mean wait and the p99 wait of each
  policy. Then it prints one
  conservation line, and it prints the seal last. With `--output`, it
  checks the report with the verifier and then writes the file. A refused
  output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, shares, policies
  and rows where the law holds.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals, service and percentiles: the rules of the replica speeds lab.
  The percentiles are the nearest rank, as in the latency tails lab.
- Class: request `i` takes a seeded draw `u[i]` in `[0, 100)`. It is
  interactive when `u[i] < share`. The draw does not use the share, so
  each interactive request at the share 20 is also interactive at 50 and
  at 80.
- Queue: each class has one FIFO line. When a replica frees, the policy
  picks the line whose head starts. No replica is idle while a request
  waits, and no request stops before its end.

The three policies:

- `fifo`: the head that arrived first, over both classes. It is the
  central FCFS queue of the replica dispatch lab.
- `strict`: the interactive head when an interactive request waits. A
  batch request starts only when no interactive request waits.
- `weighted` with the weight `w`: when both classes wait, the smooth
  weighted round-robin of nginx with the weights `w` and 1 picks the
  class. Of each `w + 1` starts when both classes wait, `w` are
  interactive and one is batch. When one class waits, it takes that class.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 2000 drawn service
times have a mean of 987432.5 ns. The interactive share of the 2000
requests is 359, 1019 and 1616 requests for the shares 20, 50 and 80.

## FIFO and strict priority

Each value is the mean wait in ns of the requests of one class.

| Load | Share | Class | FIFO | Strict |
|---|---|---|---|---|
| 0.5 | 20 | interactive | 60297.6 | 37887.6 |
| 0.5 | 20 | batch | 46963.9 | 52439.6 |
| 0.5 | 50 | interactive | 49087.7 | 34479.7 |
| 0.5 | 50 | batch | 49637.4 | 64336.9 |
| 0.5 | 80 | interactive | 51694.1 | 45418.1 |
| 0.5 | 80 | batch | 39523.1 | 66306.1 |
| 0.8 | 20 | interactive | 475431.6 | 145397.1 |
| 0.8 | 20 | batch | 476044.6 | 551010.9 |
| 0.8 | 50 | interactive | 456570.9 | 169289.5 |
| 0.8 | 50 | batch | 496048.3 | 792237.1 |
| 0.8 | 80 | interactive | 469536.9 | 258121.7 |
| 0.8 | 80 | batch | 502858.1 | 1466116.9 |
| 0.95 | 20 | interactive | 1347549.1 | 207901.7 |
| 0.95 | 20 | batch | 1464234.3 | 1732056.8 |
| 0.95 | 50 | interactive | 1441439.5 | 322336.5 |
| 0.95 | 50 | batch | 1445210.8 | 2634725.9 |
| 0.95 | 80 | interactive | 1432610.5 | 543543.0 |
| 0.95 | 80 | batch | 1488229.6 | 5377654.8 |

Each value is the p99 wait in ns of the requests of one class.

| Load | Share | Class | FIFO | Strict |
|---|---|---|---|---|
| 0.5 | 20 | interactive | 937542 | 719959 |
| 0.5 | 20 | batch | 853584 | 1026167 |
| 0.5 | 50 | interactive | 860375 | 719708 |
| 0.5 | 50 | batch | 861250 | 1264582 |
| 0.5 | 80 | interactive | 861250 | 781250 |
| 0.5 | 80 | batch | 785291 | 1497166 |
| 0.8 | 20 | interactive | 2965040 | 791209 |
| 0.8 | 20 | batch | 3000418 | 3712045 |
| 0.8 | 50 | interactive | 2971457 | 948916 |
| 0.8 | 50 | batch | 3027457 | 5185623 |
| 0.8 | 80 | interactive | 2989415 | 1712000 |
| 0.8 | 80 | batch | 3035707 | 12624835 |
| 0.95 | 20 | interactive | 5198789 | 922166 |
| 0.95 | 20 | batch | 5290746 | 5962120 |
| 0.95 | 50 | interactive | 5260912 | 1453126 |
| 0.95 | 50 | batch | 5326749 | 9659667 |
| 0.95 | 80 | interactive | 5287371 | 2290209 |
| 0.95 | 80 | batch | 5326749 | 22647660 |

In each of the 9 rows, strict priority gives the interactive class a
shorter mean wait than FIFO. In each row, it gives the batch class a
longer mean wait. The cost to the batch class grows with the load and
with the interactive share. At the load 0.95 and the share 80, the strict
batch p99 wait is 22647660 ns. The FIFO value is 5326749 ns, so strict
priority waits 4.25 times as long. At the load 0.95, the strict batch p99
wait is 5962120 ns at the share 20. It is 9659667 ns at the share 50 and
22647660 ns at the share 80.
This is the starvation of the batch class: a batch head waits while new
interactive requests arrive and start before it.

## Weighted fair sharing

Each value is the mean wait in ns of the requests of one class.

| Load | Share | Class | Weighted 2 | Weighted 4 | Weighted 8 |
|---|---|---|---|---|---|
| 0.5 | 20 | interactive | 47536.0 | 44470.3 | 41158.4 |
| 0.5 | 20 | batch | 50861.5 | 51250.0 | 52222.5 |
| 0.5 | 50 | interactive | 42089.6 | 39753.7 | 36917.7 |
| 0.5 | 50 | batch | 56743.7 | 58944.4 | 62090.2 |
| 0.5 | 80 | interactive | 50705.3 | 49905.0 | 47645.0 |
| 0.5 | 80 | batch | 43287.5 | 47090.4 | 57284.1 |
| 0.8 | 20 | interactive | 209129.6 | 171617.2 | 165469.5 |
| 0.8 | 20 | batch | 536409.9 | 542989.9 | 546854.1 |
| 0.8 | 50 | interactive | 273813.3 | 221769.0 | 191969.9 |
| 0.8 | 50 | batch | 686921.4 | 737142.7 | 768453.9 |
| 0.8 | 80 | interactive | 484581.8 | 413492.6 | 335674.6 |
| 0.8 | 80 | batch | 435582.5 | 747348.1 | 1079930.6 |
| 0.95 | 20 | interactive | 325296.0 | 267739.7 | 232850.0 |
| 0.95 | 20 | batch | 1700030.5 | 1715298.2 | 1723348.9 |
| 0.95 | 50 | interactive | 718279.4 | 474419.7 | 390502.7 |
| 0.95 | 50 | batch | 2209355.3 | 2475315.0 | 2563598.7 |
| 0.95 | 80 | interactive | 1566241.6 | 1261269.3 | 811258.2 |
| 0.95 | 80 | batch | 915949.6 | 2239310.3 | 4198597.3 |

Each value is the p99 wait in ns of the requests of one class.

| Load | Share | Class | Weighted 2 | Weighted 4 | Weighted 8 |
|---|---|---|---|---|---|
| 0.5 | 20 | interactive | 925000 | 864709 | 824709 |
| 0.5 | 20 | batch | 998083 | 998083 | 1026167 |
| 0.5 | 50 | interactive | 781250 | 765958 | 760208 |
| 0.5 | 50 | batch | 1115291 | 1255000 | 1096167 |
| 0.5 | 80 | interactive | 853584 | 839459 | 788334 |
| 0.5 | 80 | batch | 874083 | 964083 | 1217542 |
| 0.8 | 20 | interactive | 983957 | 905333 | 815958 |
| 0.8 | 20 | batch | 3733498 | 3809875 | 3714500 |
| 0.8 | 50 | interactive | 1532545 | 1182333 | 1020832 |
| 0.8 | 50 | batch | 4999248 | 4918583 | 5166208 |
| 0.8 | 80 | interactive | 3425832 | 2878540 | 2229375 |
| 0.8 | 80 | batch | 2253293 | 4121999 | 10417001 |
| 0.95 | 20 | interactive | 1128000 | 1071501 | 1028744 |
| 0.95 | 20 | batch | 5959250 | 5983834 | 5965375 |
| 0.95 | 50 | interactive | 3191706 | 1994165 | 1638583 |
| 0.95 | 50 | batch | 8591412 | 9221955 | 9559208 |
| 0.95 | 80 | interactive | 6154157 | 4880251 | 3383334 |
| 0.95 | 80 | batch | 4366080 | 10850961 | 18780754 |

Each value is the longest wait in ns of a batch request.

| Load | Share | FIFO | Strict | Weighted 2 | Weighted 4 | Weighted 8 |
|---|---|---|---|---|---|---|
| 0.5 | 20 | 1468168 | 1468374 | 1626125 | 1626125 | 1468374 |
| 0.5 | 50 | 1468168 | 1935583 | 1676000 | 1897083 | 1897083 |
| 0.5 | 80 | 1384166 | 2146667 | 1578168 | 1940791 | 1895252 |
| 0.8 | 20 | 3447708 | 4291915 | 4201956 | 4058956 | 4176916 |
| 0.8 | 50 | 3447708 | 6158249 | 5860748 | 6091875 | 5966457 |
| 0.8 | 80 | 3294874 | 12989293 | 2488584 | 5073957 | 12102163 |
| 0.95 | 20 | 5786208 | 6764416 | 6930665 | 6863288 | 6931500 |
| 0.95 | 50 | 5786208 | 10788913 | 9762331 | 10474168 | 10597667 |
| 0.95 | 80 | 5786208 | 23577125 | 4739504 | 11526368 | 21650372 |

In each of the 9 rows, the interactive mean wait goes up as the weight
goes down. Strict priority has the shortest interactive mean wait, then
the weights 8, 4 and 2. The weight sets the interactive part of the
starts when both classes wait to `w / (w + 1)`. With the weight 2, this
part is 2/3, below the interactive share 80. Thus at the loads 0.8 and
0.95 with the share 80, the weight 2 gives the interactive class a longer
mean wait than FIFO.

The weight bounds the starvation of the batch class. At the load 0.95 and
the share 80, the batch p99 wait is 22647660 ns with strict priority. It
is 18780754 ns with the weight 8, 10850961 ns with the weight 4 and
4366080 ns with the weight 2. The longest batch wait goes from 23577125 ns
with strict priority to 4739504 ns with the weight 2. Strict priority has
no such bound: a batch head waits while an interactive request waits.

## The conservation law

Kleinrock's conservation law applies to a queue that does not preempt a
request and is not idle while a request waits. When the service time does
not depend on the class, the sum of `rho_c * W_c` over the classes is the
same for each order of service. Here `rho_c` is the load of class `c`
and `W_c` is its mean wait. A priority policy can only move wait from one
class to the other class.

The report uses the total service time `work_c` of each class for
`rho_c`. Thus the load-weighted mean wait of a run is `sum_c work_c *
W_c / sum_c work_c`. The spread of a row is the largest gap between two
policies, divided by the FIFO value. The law holds in a row when the
spread is at most the tolerance 0.05 of the config.

Each value is the load-weighted mean wait in ns of one policy.

| Load | Share | FIFO | Strict | Weighted 2 | Weighted 4 | Weighted 8 | Spread | Holds |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 20 | 49341.8 | 49844.5 | 50268.5 | 50041.0 | 50249.4 | 0.0188 | yes |
| 0.5 | 50 | 49359.0 | 49219.4 | 49323.9 | 49227.6 | 49344.7 | 0.0028 | yes |
| 0.5 | 80 | 49387.7 | 49376.5 | 49299.6 | 49371.6 | 49471.7 | 0.0035 | yes |
| 0.8 | 20 | 475935.3 | 478674.9 | 478043.7 | 476760.3 | 478839.0 | 0.0061 | yes |
| 0.8 | 50 | 476059.8 | 476821.5 | 477753.3 | 476194.7 | 476564.1 | 0.0036 | yes |
| 0.8 | 80 | 475851.5 | 487043.3 | 475296.2 | 476760.1 | 476715.1 | 0.0247 | yes |
| 0.95 | 20 | 1443425.0 | 1460243.3 | 1454864.3 | 1457144.7 | 1457537.6 | 0.0117 | yes |
| 0.95 | 50 | 1443301.3 | 1463899.0 | 1454382.2 | 1462206.2 | 1463299.9 | 0.0143 | yes |
| 0.95 | 80 | 1443150.6 | 1459633.2 | 1443007.8 | 1446613.3 | 1453177.2 | 0.0115 | yes |

The law holds in each of the 9 rows. The spread goes from 0.0028 to
0.0247. The class waits move much more. At the load 0.95 and the share
80, strict priority gives the batch class 3.61 times the FIFO mean wait.
The spread is the noise of one seeded run of 2000 requests, because the
law is a statement about long-run means. Each policy sends the same
requests with the same service times, but a new order of service gives
each replica a new sequence of requests.

## What the lab is a model of

The lab is a model of one non-preemptive central queue with two classes in
front of four identical replicas. It is not a test of a server. The model
has these limits:

- Each replica serves one request at a time, and no request stops before
  its end. A real inference server runs a batch of requests on one
  replica, and a real scheduler can preempt a request.
- The class of a request does not change its service time. In a real
  fleet, a batch request often has a longer prompt or a longer output.
  Then the conservation law does not apply in this form.
- The queue knows the class of each request at its arrival, and it has no
  delay and no failure.
- The service times are 24 recorded values of the CPU side of one Apple
  host. No GPU ran for this lab.

A real test needs a server that accepts a class with each request, such as
a priority field. It needs a load generator that sends the two classes at
the declared shares and loads. It needs a record of the queue wait of
each request from the server log. It also needs the real service times of each
class, and several runs for each setting to measure the run-to-run noise.

## The seal

The report of `config/priority.json` has the seal
`f1291b7b21319ebedeeb9417967ed43c49f7c0098b02ab71a852ca59225ee9c4`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
