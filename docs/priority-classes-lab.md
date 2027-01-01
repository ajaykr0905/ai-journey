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

The parser uses the program name `ai-journey-priority`. From a source
checkout, the commands run the module.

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
