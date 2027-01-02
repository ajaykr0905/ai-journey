# Load shedding: admission control above the fleet capacity

The labs before this one keep the offered load of the fleet below 1, so
each queue has a steady state. A real service also gets more requests
than it can serve. A retry storm, a batch job or a launch can push the
offered load above 1. Then a fleet that admits each request builds a
queue that grows with no bound. This lab sends open-loop arrivals to a
fleet of four equal replicas at offered loads from 0.7 to 1.3. It
compares a fleet that admits all requests with fleets that reject some
requests at arrival.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 2000 requests gets one of them with a seeded uniform draw.
3. For each offered load, it draws the 2000 open-loop arrivals with the
   slot probability `p = rho * n * slot_ns / mean(S)` for `n = 4`.
4. The balancer sends request `i` to replica `i mod 4`. The admission
   policy then admits or rejects the request.
5. It sends the same requests with seven policies. They are admit all,
   a bounded queue with the bounds 2, 4 and 8, and a global limit of 8 and
   16 requests. The last is a wait limit with the SLO of 5 ms.
6. It gives the results for the whole run and for the early and the late
   half of the requests.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
the balancer and the admission policies are a model. The service times
come from recorded values of one Apple host. No NVIDIA GPU or vLLM ran for
this lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.shed_cli report \
  --config config/shed.json \
  --output /tmp/shed.json
PYTHONPATH=src python -m ai_journey.shed_cli verify \
  --config config/shed.json \
  --report /tmp/shed.json
```

The parser uses the program name `ai-journey-shed`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module. The pinned config
gives the seal
`e7b356dc4dc23c84f8881daad7e0e7ea430ae84ff72d5392933cd036dc4517bf`.

- `report` builds the sealed report. For each load, it prints three
  lines: the reject rates, the goodputs and the p99 sojourn times. Each
  line has one value for each policy. Then it prints the seal last. With
  `--output`, it runs the verifier on the report and then writes the file.
  A refused output prints no line.
- `verify` rebuilds each number of a report file with code of its own and
  compares the canonical bytes. A report file that is not canonical JSON
  fails. A pass prints one line with the seal and the counts.

## The numbers

- The reject rate is the rejected requests divided by the 2000 requests.
- The sojourn time of an admitted request is its wait plus its service
  time. The mean and the p99 use only the admitted requests.
- The goodput counts the admitted requests that finish within the SLO. It
  is a count per second over the span of the run, from the first arrival
  to the end. A rejected request and a late request add nothing to it.
- The early half holds requests 0 to 999 and the late half holds requests
  1000 to 1999. When the late p99 is much larger than the early p99, the
  queue grows during the run.

## Admit all: the collapse above a load of 1

| Load | Reject rate | Goodput per s | Mean sojourn ms | p99 sojourn ms | Early p99 ms | Late p99 ms |
|---|---|---|---|---|---|---|
| 0.7 | 0.0000 | 2786.0 | 1.35 | 3.82 | 4.26 | 3.01 |
| 0.8 | 0.0000 | 3153.1 | 1.70 | 5.73 | 5.38 | 6.04 |
| 0.9 | 0.0000 | 3266.3 | 2.38 | 7.83 | 5.69 | 8.25 |
| 1.0 | 0.0000 | 1896.8 | 5.78 | 16.16 | 9.55 | 17.63 |
| 1.1 | 0.0000 | 414.2 | 21.29 | 47.07 | 26.53 | 47.54 |
| 1.2 | 0.0000 | 231.8 | 39.57 | 83.05 | 45.24 | 83.95 |
| 1.3 | 0.0000 | 169.9 | 54.27 | 110.86 | 58.82 | 111.99 |

Below a load of 1, admit-all keeps most requests within the SLO. At a
load of 1 and above, each replica gets more work than it can do, and the
queue grows with each request. The late p99 is then about twice the early
p99, so a longer run gives a larger tail, with no limit. At 1.3, the
p99 sojourn time is more than 20 times the SLO, and the goodput is about
5% of the goodput at 0.9. The fleet does the work of each request, but
almost each answer comes too late to count.

## A bounded queue at each replica

The bounded queue with the bound `B` rejects a request when its replica
holds `B` requests, in its queue or in service. An admitted request waits
for at most `B - 1` requests and the one in service. Thus its sojourn
time is at most `B * max(S)` at each load, with `max(S) = 1.75 ms`.

| Load | Policy | Limit | Reject rate | Goodput per s | Mean sojourn ms | p99 sojourn ms | Max sojourn ms |
|---|---|---|---|---|---|---|---|
| 0.7 | bounded-queue | 2 | 0.0415 | 2675.7 | 1.19 | 2.68 | 3.27 |
| 0.7 | bounded-queue | 4 | 0.0015 | 2786.0 | 1.33 | 3.68 | 5.73 |
| 0.7 | bounded-queue | 8 | 0.0000 | 2786.0 | 1.35 | 3.82 | 5.73 |
| 0.8 | bounded-queue | 2 | 0.0755 | 2988.3 | 1.24 | 2.67 | 3.17 |
| 0.8 | bounded-queue | 4 | 0.0085 | 3201.6 | 1.57 | 3.98 | 5.38 |
| 0.8 | bounded-queue | 8 | 0.0000 | 3153.1 | 1.70 | 5.73 | 6.63 |
| 0.9 | bounded-queue | 2 | 0.1075 | 3203.9 | 1.29 | 2.71 | 3.37 |
| 0.9 | bounded-queue | 4 | 0.0240 | 3483.0 | 1.84 | 4.68 | 5.69 |
| 0.9 | bounded-queue | 8 | 0.0020 | 3334.4 | 2.29 | 7.49 | 8.61 |
| 1.0 | bounded-queue | 2 | 0.1550 | 3368.7 | 1.35 | 2.79 | 3.38 |
| 1.0 | bounded-queue | 4 | 0.0550 | 3728.3 | 2.23 | 4.86 | 5.99 |
| 1.0 | bounded-queue | 8 | 0.0215 | 2805.7 | 3.69 | 9.34 | 10.34 |
| 1.1 | bounded-queue | 2 | 0.1965 | 3507.5 | 1.38 | 2.84 | 3.31 |
| 1.1 | bounded-queue | 4 | 0.1070 | 3830.6 | 2.55 | 5.28 | 6.06 |
| 1.1 | bounded-queue | 8 | 0.0740 | 1765.2 | 5.22 | 9.80 | 11.43 |
| 1.2 | bounded-queue | 2 | 0.2390 | 3623.0 | 1.43 | 2.86 | 3.25 |
| 1.2 | bounded-queue | 4 | 0.1645 | 3883.1 | 2.81 | 5.34 | 6.02 |
| 1.2 | bounded-queue | 8 | 0.1415 | 802.4 | 6.34 | 9.60 | 10.28 |
| 1.3 | bounded-queue | 2 | 0.2830 | 3699.8 | 1.48 | 2.90 | 3.31 |
| 1.3 | bounded-queue | 4 | 0.2200 | 3902.8 | 3.04 | 5.35 | 5.96 |
| 1.3 | bounded-queue | 8 | 0.2050 | 577.7 | 6.74 | 9.97 | 11.27 |

The bound keeps the tail of the admitted requests finite at each load.
With the bound 4, the p99 sojourn time stays below 5.4 ms at each load.
At 1.3, its goodput is about 23 times the goodput of admit-all. The price
is the reject rate: 22% of the requests at 1.3. To keep each replica
below full load, a load of 1.3 needs a reject rate of at least 1 - 1 /
1.3. That is about 23%, and each bound rejects near that share or more.

The size of the bound is a trade. The bound 2 rejects 4% of the requests
at 0.7, where the fleet has spare capacity. The bound 8 admits requests
that wait up to 11 ms. Above a load of 1, most of them miss the SLO. Its
goodput at 1.3 is thus lower than the goodput of the bound 4.

## A global limit and a wait limit

The global limit with the limit `L` rejects a request when the whole
fleet holds `L` requests. It does not look at the replica of the
request. The wait limit estimates the wait of a request as the time until
its replica finishes the work that it holds. It rejects the request when
that wait plus the mean service time passes the SLO. In this model the
replica reports its exact backlog. Thus each admitted sojourn is at most
`D - mean(S) + max(S)`, about 5.75 ms.

| Load | Policy | Limit | Reject rate | Goodput per s | Mean sojourn ms | p99 sojourn ms | Max sojourn ms |
|---|---|---|---|---|---|---|---|
| 0.7 | global-limit | 8 | 0.0225 | 2728.8 | 1.25 | 2.99 | 4.47 |
| 0.7 | global-limit | 16 | 0.0000 | 2786.0 | 1.35 | 3.82 | 5.73 |
| 0.7 | wait-limit | 5000000 | 0.0005 | 2790.2 | 1.33 | 3.64 | 4.75 |
| 0.8 | global-limit | 8 | 0.0550 | 3054.6 | 1.37 | 3.50 | 4.84 |
| 0.8 | global-limit | 16 | 0.0055 | 3179.0 | 1.62 | 5.11 | 6.18 |
| 0.8 | wait-limit | 5000000 | 0.0050 | 3208.1 | 1.62 | 4.54 | 5.56 |
| 0.9 | global-limit | 8 | 0.0925 | 3250.2 | 1.49 | 4.13 | 4.96 |
| 0.9 | global-limit | 16 | 0.0150 | 3436.4 | 2.01 | 5.50 | 7.15 |
| 0.9 | wait-limit | 5000000 | 0.0150 | 3486.6 | 1.98 | 5.03 | 5.50 |
| 1.0 | global-limit | 8 | 0.1455 | 3388.9 | 1.59 | 3.96 | 6.03 |
| 1.0 | global-limit | 16 | 0.0590 | 3438.6 | 2.54 | 6.96 | 8.42 |
| 1.0 | wait-limit | 5000000 | 0.0425 | 3732.3 | 2.54 | 5.19 | 5.72 |
| 1.1 | global-limit | 8 | 0.2085 | 3444.2 | 1.68 | 4.50 | 5.91 |
| 1.1 | global-limit | 16 | 0.1175 | 3329.4 | 3.00 | 8.30 | 9.79 |
| 1.1 | wait-limit | 5000000 | 0.0885 | 3802.2 | 3.09 | 5.29 | 5.61 |
| 1.2 | global-limit | 8 | 0.2690 | 3437.3 | 1.81 | 5.16 | 7.27 |
| 1.2 | global-limit | 16 | 0.1800 | 3082.8 | 3.35 | 8.81 | 9.99 |
| 1.2 | wait-limit | 5000000 | 0.1570 | 3632.0 | 3.69 | 5.44 | 5.73 |
| 1.3 | global-limit | 8 | 0.3255 | 3404.2 | 1.88 | 5.32 | 6.38 |
| 1.3 | global-limit | 16 | 0.2395 | 2992.4 | 3.53 | 10.77 | 12.84 |
| 1.3 | wait-limit | 5000000 | 0.2110 | 3577.3 | 3.88 | 5.55 | 5.67 |

The global limit 8 rejects 33% of the requests at 1.3, more than each
bounded queue. It rejects a request at an empty replica when other
replicas hold the requests. The global limit 16 lets one replica hold
more than its share. Its p99 at 1.3 is 10.77 ms, more than twice the SLO.

The wait limit keeps each admitted sojourn below 5.75 ms at each load.
At 1.3 it rejects 21% of the requests and gets a goodput of 3577.3 per
second. In this run the bounded queue with the bound 4 gets the highest
goodput at 1.3, 3902.8 per second.

## What the model leaves out

- A rejected request gets no retry. Real clients retry, and a retry adds
  load when the fleet is already full.
- The arrivals are open-loop. They do not slow down when the fleet
  rejects requests.
- A reject costs no time. A real reject uses some CPU and network.
- The wait limit sees the exact backlog of each replica. A real balancer
  sees an old or a partial estimate.
- The service times are 24 recorded values from one host, in a model of
  four equal replicas.

A real test needs a server fleet that runs with a real admission limit.
It needs clients that retry and a load generator that pushes the offered
load above the capacity. It also needs the measured reject rate, goodput and
sojourn tail at each load, from more than one host.
