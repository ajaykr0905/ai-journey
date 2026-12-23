# Learned speeds: a load balancer that learns the replica speeds

The replica speeds lab gives the load balancer the slowdown factor of each
replica. A real load balancer does not know the factors. It sees only the
responses. This lab shows how close a balancer comes to the speed-aware
policies when it learns an estimate of each replica from the responses. It
uses the fleets, the loads and the arrivals of the speeds lab, with three
learned policies and three values of the EWMA factor alpha.

The lab does these steps:

1. It reads the recorded Day 87 report and checks it with the Day 87
   verifier.
2. It takes the 24 end-to-end latencies of the CPU side at batch size 1.
   Each of 1000 requests gets one of them with a seeded uniform draw.
3. Each replica has a slowdown factor of 1, 2 or 4, as in the speeds lab.
   The balancer does not know the factors.
4. For each fleet and load, it draws the 1000 open-loop arrival times of
   the speeds lab.
5. It sends the arrivals with four reference policies of the speeds lab.
   Then it sends them with each learned policy, for each alpha.
6. Each response gives the balancer the work time of the request and its
   response time. The balancer moves its estimate of that replica.
7. It seals one report, and an independent verifier checks the report.

The lab makes no new measurement, and no server ran for it. The replicas,
their factors and the balancer are a model. The service times are
recorded values from one Apple host. No NVIDIA GPU or vLLM ran for this
lab.

## Commands

```bash
PYTHONPATH=src python -m ai_journey.learned_cli report \
  --config config/learned.json \
  --output /tmp/learned.json
PYTHONPATH=src python -m ai_journey.learned_cli verify \
  --config config/learned.json \
  --report /tmp/learned.json
```

The parser uses the program name `ai-journey-learned`. An install of the
package adds a console script of that name, and it runs the same commands.
From a source checkout, the commands run the module.

- `report` builds the sealed report. For each row, it prints one
  reference line with the mean wait of each reference policy. Then it
  prints one learned line for each alpha, with the mean wait and the p99
  sojourn time of each learned policy. Then it prints the seal last. With
  `--output`, it checks the report with the verifier and then writes the
  file. A refused output prints no line.
- `verify` checks a report file against the config and the source report.
  It rebuilds each number with code of its own and compares the canonical
  bytes. A report file that is not canonical JSON fails. A pass prints one
  line with the seal and the counts of rows, requests, alphas and
  policies.

The exit code is 0 for a pass and 1 for a report that fails its check. It
is 2 for bad input or a file that the command cannot read, and 130 for an
interrupt.

## Rules

- Arrivals, fleet, load, service and speeds: the rules of the replica
  speeds lab. Replica `r` serves request `i` in `work[i] = s[i] * f[r]`
  ns, one request at a time, first in, first out.
- Response: the response of request `j` gives the work time `work[j]`
  that its replica reports and the response time `finish[j] - a[j]`. At
  the arrival `a[i]`, the balancer has the responses with
  `finish[j] <= a[i]`, in the order of the finish and then of `j`.
- Estimate: the first value `v` of replica `r` sets `e[r] = v`. Each
  later value sets `e[r] = e[r] + round(alpha * (v - e[r]))`, with round
  half to even, so each estimate is an integer.
- Peak estimate: a value above the estimate sets `e[r] = v` at once. A
  lower value moves the estimate at the rate `alpha`.
- Prior: a replica with no response takes the mean of the known
  estimates, or 1 when no replica has one.
- Percentiles: the nearest rank over the 1000 requests, as in the latency
  tails lab.

The three learned policies:

- `learned-expected-delay`: the replica with the least
  `(c[r] + 1) * e[r]`, with `c[r]` the requests in its queue or in
  service and `e[r]` the EWMA of its work times. The lowest index wins a
  tie. With the factors in place of `e`, this is shortest expected delay.
- `learned-weighted-round-robin`: the smooth weighted round-robin of
  nginx with the weight `max(1, round(10**6 * min(e) / e[r]))`. The
  weights change after each response, and the current values keep their
  state.
- `peak-ewma`: the replica with the least `(c[r] + 1) * e[r]`, with
  `e[r]` the peak EWMA of its response times. Here the decay counts
  responses, not time. A response time holds the wait, so this estimate
  grows with the queue of a replica as well as with its factor.

The four reference policies are `round-robin`, `weighted-round-robin`,
`shortest-queue` and `shortest-expected-delay` of the speeds lab. Round-
robin and shortest queue do not know the factors. The other two know
them.

## The service times

The 24 samples have a mean of 992399.3 ns, and the 1000 drawn service
times have a mean of 990435.5 ns. The service times are the same as in
the replica speeds lab.

## The reference policies

Each value is the mean wait in ns over the 1000 requests. These are the
numbers of the speeds lab for the same arrivals.

| Fleet | Load | Round-robin | Weighted round-robin | Shortest queue | Shortest expected delay |
|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 93870.7 | 93870.7 | 90907.5 | 90907.5 |
| 1-1-1-1 | 0.8 | 621122.6 | 621122.6 | 542093.9 | 542093.9 |
| 1-1-1-1 | 0.95 | 1759501.7 | 1759501.7 | 1339341.0 | 1339341.0 |
| 1-1-1-2 | 0.5 | 508563.5 | 127196.2 | 102599.2 | 193101.9 |
| 1-1-1-2 | 0.8 | 17960616.4 | 861775.4 | 671897.4 | 825944.2 |
| 1-1-1-2 | 0.95 | 25690393.7 | 1666816.0 | 1407362.0 | 1602704.5 |
| 1-1-2-2 | 0.5 | 347073.4 | 125614.8 | 63327.1 | 297035.8 |
| 1-1-2-2 | 0.8 | 19330710.9 | 1073938.0 | 773209.9 | 1142484.8 |
| 1-1-2-2 | 0.95 | 35293582.5 | 2990867.1 | 2086849.7 | 2520696.9 |
| 1-1-1-4 | 0.5 | 49506933.0 | 137214.1 | 103015.7 | 176588.5 |
| 1-1-1-4 | 0.8 | 78225657.8 | 939442.8 | 730443.6 | 1024742.1 |
| 1-1-1-4 | 0.95 | 86360631.5 | 2417826.6 | 1972148.7 | 2398205.3 |

Each value is the p99 sojourn time in ns.

| Fleet | Load | Round-robin | Weighted round-robin | Shortest queue | Shortest expected delay |
|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 2342334 | 2342334 | 2567083 | 2567083 |
| 1-1-1-1 | 0.8 | 5377123 | 5377123 | 4542541 | 4542541 |
| 1-1-1-1 | 0.95 | 8834247 | 8834247 | 6627914 | 6627914 |
| 1-1-1-2 | 0.5 | 8421330 | 3353082 | 3492334 | 3158918 |
| 1-1-1-2 | 0.8 | 145774998 | 6871584 | 6594500 | 6026835 |
| 1-1-1-2 | 0.95 | 196154998 | 7460335 | 9006162 | 6974330 |
| 1-1-2-2 | 0.5 | 5918166 | 3492334 | 3492334 | 3310582 |
| 1-1-2-2 | 0.8 | 92041666 | 10678750 | 8473168 | 8292043 |
| 1-1-2-2 | 0.95 | 152024998 | 13035418 | 12857750 | 11638624 |
| 1-1-1-4 | 0.5 | 386039996 | 6317836 | 6621164 | 2992709 |
| 1-1-1-4 | 0.8 | 611449996 | 9323543 | 9764996 | 6715001 |
| 1-1-1-4 | 0.95 | 673179996 | 16189504 | 17617336 | 11156454 |

## The mean wait of the learned policies

Each value is the mean wait in ns over the 1000 requests.

| Fleet | Load | Alpha | Learned expected delay | Learned weighted round-robin | Peak EWMA |
|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 0.125 | 91146.4 | 104880.7 | 101999.5 |
| 1-1-1-1 | 0.5 | 0.5 | 125831.2 | 125487.0 | 208941.3 |
| 1-1-1-1 | 0.5 | 1 | 299857.9 | 202040.8 | 404070.7 |
| 1-1-1-1 | 0.8 | 0.125 | 542667.5 | 618059.8 | 594235.4 |
| 1-1-1-1 | 0.8 | 0.5 | 618417.1 | 655299.4 | 924791.3 |
| 1-1-1-1 | 0.8 | 1 | 914630.6 | 909440.1 | 1548842.2 |
| 1-1-1-1 | 0.95 | 0.125 | 1390935.7 | 1569970.1 | 1401943.2 |
| 1-1-1-1 | 0.95 | 0.5 | 1487465.0 | 1564153.0 | 1769235.3 |
| 1-1-1-1 | 0.95 | 1 | 1816418.2 | 1717994.9 | 2534713.1 |
| 1-1-1-2 | 0.5 | 0.125 | 168776.0 | 145127.8 | 162834.9 |
| 1-1-1-2 | 0.5 | 0.5 | 237897.2 | 169903.0 | 294144.9 |
| 1-1-1-2 | 0.5 | 1 | 379929.5 | 218116.3 | 706894.9 |
| 1-1-1-2 | 0.8 | 0.125 | 726614.7 | 865755.3 | 760599.8 |
| 1-1-1-2 | 0.8 | 0.5 | 914343.8 | 815142.1 | 1150525.1 |
| 1-1-1-2 | 0.8 | 1 | 1146670.7 | 1034211.6 | 1573440.8 |
| 1-1-1-2 | 0.95 | 0.125 | 1519798.6 | 1792890.9 | 1494509.3 |
| 1-1-1-2 | 0.95 | 0.5 | 1601728.6 | 1627503.7 | 1983686.4 |
| 1-1-1-2 | 0.95 | 1 | 1932529.2 | 2133441.1 | 2717166.3 |
| 1-1-2-2 | 0.5 | 0.125 | 224928.8 | 133139.3 | 133405.5 |
| 1-1-2-2 | 0.5 | 0.5 | 245827.5 | 146666.2 | 288651.4 |
| 1-1-2-2 | 0.5 | 1 | 458781.9 | 221620.0 | 627231.9 |
| 1-1-2-2 | 0.8 | 0.125 | 980750.0 | 1023990.6 | 973135.4 |
| 1-1-2-2 | 0.8 | 0.5 | 1168493.3 | 1131569.2 | 1454868.4 |
| 1-1-2-2 | 0.8 | 1 | 1432086.5 | 1309593.4 | 2223092.8 |
| 1-1-2-2 | 0.95 | 0.125 | 2362258.6 | 2511166.7 | 2234117.5 |
| 1-1-2-2 | 0.95 | 0.5 | 2626699.2 | 2394529.0 | 2620982.9 |
| 1-1-2-2 | 0.95 | 1 | 2757161.8 | 2768640.9 | 4210985.4 |
| 1-1-1-4 | 0.5 | 0.125 | 178732.1 | 151428.2 | 179908.6 |
| 1-1-1-4 | 0.5 | 0.5 | 232491.8 | 176482.3 | 266600.6 |
| 1-1-1-4 | 0.5 | 1 | 366004.5 | 288373.9 | 570674.1 |
| 1-1-1-4 | 0.8 | 0.125 | 846892.5 | 952349.7 | 933565.3 |
| 1-1-1-4 | 0.8 | 0.5 | 1051884.7 | 937221.5 | 1093359.4 |
| 1-1-1-4 | 0.8 | 1 | 1407917.9 | 1119742.9 | 1473345.3 |
| 1-1-1-4 | 0.95 | 0.125 | 2315724.7 | 2588704.6 | 2214384.1 |
| 1-1-1-4 | 0.95 | 0.5 | 2523305.5 | 2361874.7 | 2804238.9 |
| 1-1-1-4 | 0.95 | 1 | 2934273.6 | 2953939.4 | 3511343.1 |

- A smaller alpha gives a shorter mean wait for learned expected delay
  and for peak EWMA in each of the 12 rows. For learned weighted
  round-robin, that is not true in 6 rows.
- Learned expected delay at the alpha 1 waits 1.17 to 3.29 times as long
  as at the alpha 0.125. For peak EWMA, the range is 1.58 to 4.70.
- At the alpha 1, peak EWMA has the longest mean wait of the three
  learned policies in each of the 12 rows. With the alpha 1, each
  estimate is the last value only.
- Shortest queue waits less than each learned policy, at each alpha, in
  each of the 12 rows.
- At the alpha 0.125, learned expected delay waits less than shortest
  expected delay in 8 of the 9 rows with a slow replica. The estimates
  are not the exact factors, so the two policies do not make the same
  choices. On the fleet 1-1-1-4 at the load 0.5, learned expected delay
  waits 178732.1 ns, and shortest expected delay waits 176588.5 ns.
- On the fleet 1-1-1-1, learned expected delay at the alpha 0.125 waits
  at most 1.04 times as long as shortest queue.

## The p99 sojourn time of the learned policies

Each value is the p99 of the wait plus the service time at the replica,
in ns.

| Fleet | Load | Alpha | Learned expected delay | Learned weighted round-robin | Peak EWMA |
|---|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 0.125 | 2567083 | 2306375 | 2596251 |
| 1-1-1-1 | 0.5 | 0.5 | 2739208 | 2477874 | 3208875 |
| 1-1-1-1 | 0.5 | 1 | 3991293 | 3122792 | 3901543 |
| 1-1-1-1 | 0.8 | 0.125 | 4559083 | 4778917 | 4828833 |
| 1-1-1-1 | 0.8 | 0.5 | 4553293 | 5049125 | 5754625 |
| 1-1-1-1 | 0.8 | 1 | 5948706 | 6854166 | 8802039 |
| 1-1-1-1 | 0.95 | 0.125 | 6809000 | 7303625 | 7811000 |
| 1-1-1-1 | 0.95 | 0.5 | 7820498 | 7875079 | 8428664 |
| 1-1-1-1 | 0.95 | 1 | 8782708 | 7682458 | 10252915 |
| 1-1-1-2 | 0.5 | 0.125 | 3310582 | 3492334 | 3225583 |
| 1-1-1-2 | 0.5 | 0.5 | 3573251 | 3827334 | 3763207 |
| 1-1-1-2 | 0.5 | 1 | 4568458 | 3596749 | 5993374 |
| 1-1-1-2 | 0.8 | 0.125 | 6041626 | 6445291 | 6184544 |
| 1-1-1-2 | 0.8 | 0.5 | 6723836 | 6417166 | 7299124 |
| 1-1-1-2 | 0.8 | 1 | 7436915 | 9071834 | 9989501 |
| 1-1-1-2 | 0.95 | 0.125 | 7316916 | 10586412 | 8070252 |
| 1-1-1-2 | 0.95 | 0.5 | 7858577 | 7217500 | 10613918 |
| 1-1-1-2 | 0.95 | 1 | 9971416 | 13963000 | 15869248 |
| 1-1-2-2 | 0.5 | 0.125 | 3310582 | 3742332 | 3492334 |
| 1-1-2-2 | 0.5 | 0.5 | 3492334 | 3793582 | 4081916 |
| 1-1-2-2 | 0.5 | 1 | 4999041 | 4340998 | 6123750 |
| 1-1-2-2 | 0.8 | 0.125 | 7008583 | 7758585 | 7716664 |
| 1-1-2-2 | 0.8 | 0.5 | 7801914 | 8653414 | 10325498 |
| 1-1-2-2 | 0.8 | 1 | 9386252 | 9651666 | 14217500 |
| 1-1-2-2 | 0.95 | 0.125 | 11882582 | 13067412 | 13621578 |
| 1-1-2-2 | 0.95 | 0.5 | 12930918 | 11045912 | 16671172 |
| 1-1-2-2 | 0.95 | 1 | 15923498 | 15819336 | 18812332 |
| 1-1-1-4 | 0.5 | 0.125 | 2992709 | 5760832 | 3226249 |
| 1-1-1-4 | 0.5 | 0.5 | 3171458 | 6495004 | 3698417 |
| 1-1-1-4 | 0.5 | 1 | 4114626 | 6952496 | 5157333 |
| 1-1-1-4 | 0.8 | 0.125 | 6719375 | 9975672 | 7646832 |
| 1-1-1-4 | 0.8 | 0.5 | 6977334 | 9401676 | 8153664 |
| 1-1-1-4 | 0.8 | 1 | 8940167 | 10587496 | 8670832 |
| 1-1-1-4 | 0.95 | 0.125 | 10985914 | 18195668 | 13471789 |
| 1-1-1-4 | 0.95 | 0.5 | 11631706 | 17257336 | 17006996 |
| 1-1-1-4 | 0.95 | 1 | 12995080 | 25357664 | 37966168 |

- At the alpha 0.125, learned expected delay has the least p99 of the
  three learned policies in 10 of the 12 rows.
- At the alpha 0.125, learned expected delay has a lower p99 than
  shortest queue in each of the 9 rows with a slow replica. The speeds
  lab shows the same result for shortest expected delay.

## The estimates

Each value is the last estimate of each replica in ns, at the alpha
0.125, after the balancer has each response.

| Fleet | Load | Learned expected delay | Learned weighted round-robin | Peak EWMA |
|---|---|---|---|---|
| 1-1-1-1 | 0.5 | 1109590 998307 1094853 894096 | 1009137 833527 1036964 1018522 | 1363423 1782453 1197625 2003584 |
| 1-1-1-1 | 0.8 | 973425 1049986 1007053 897425 | 1003871 1004558 887855 1005437 | 4953261 4814916 4986260 4285619 |
| 1-1-1-1 | 0.95 | 931824 1122877 938556 954890 | 958018 943293 1003012 990117 | 3046642 3012638 3635551 4253454 |
| 1-1-1-2 | 0.5 | 1190828 924195 939526 1657764 | 898591 1059340 1020247 1878212 | 1197625 1838909 1302750 2727068 |
| 1-1-1-2 | 0.8 | 966160 941965 1069447 2045047 | 971109 882388 1080333 1915284 | 3776535 2933068 2484842 6639456 |
| 1-1-1-2 | 0.95 | 948525 938501 1027501 1919611 | 899863 998896 920945 2217755 | 3573875 4222529 6152542 7351080 |
| 1-1-2-2 | 0.5 | 1000362 1003910 1827991 2268648 | 1002248 1001432 1848752 2015983 | 1312571 1508321 2757418 3178840 |
| 1-1-2-2 | 0.8 | 996550 1081556 1758249 1830526 | 916557 1093484 1924752 1852693 | 1833299 1593906 2426200 2504990 |
| 1-1-2-2 | 0.95 | 993788 891810 2124459 1947900 | 945279 954119 1802210 2170076 | 6539647 6646914 9389512 12013084 |
| 1-1-1-4 | 0.5 | 989357 912915 1097671 5030168 | 971458 1026538 954109 4134731 | 1569898 1197625 2187667 6513622 |
| 1-1-1-4 | 0.8 | 1045354 1041922 893468 3694917 | 1005715 884425 1066114 4151081 | 3631702 3197647 4078322 11531427 |
| 1-1-1-4 | 0.95 | 1017470 929883 946937 4259664 | 973624 1056960 957182 3153775 | 8207339 13435284 7836077 28221660 |

- In each of the 9 rows with a slow replica, each learned policy puts
  each slow replica above each fast replica.
- The peak estimates hold the wait. At each alpha in each of the 12
  rows, their sum is above the sum of the work estimates of learned
  expected delay.

## The balance on the fleet 1-1-1-4

On the fleet 1-1-1-4 at the load 0.5:

| Alpha | Policy | Waited | Most at one replica | Requests per replica | Busy ns per replica |
|---|---|---|---|---|---|
| 0.125 | learned-expected-delay | 245 | 4 | 324 332 343 1 | 324257073 328836363 336084536 5030168 |
| 0.125 | learned-weighted-round-robin | 239 | 3 | 303 305 315 77 | 305514492 302748489 301905665 321067472 |
| 0.125 | peak-ewma | 250 | 4 | 339 346 310 5 | 332103739 347975069 303874707 25927996 |
| 0.5 | learned-expected-delay | 283 | 4 | 318 347 334 1 | 322074533 334227826 332935530 4790500 |
| 0.5 | learned-weighted-round-robin | 262 | 4 | 310 295 314 81 | 304900910 301435951 305311442 315148844 |
| 0.5 | peak-ewma | 323 | 4 | 339 334 320 7 | 325871077 335866863 321013948 30734504 |
| 1 | learned-expected-delay | 381 | 5 | 304 354 341 1 | 311618362 343729283 333830327 5030168 |
| 1 | learned-weighted-round-robin | 297 | 4 | 307 300 306 87 | 300530845 302568755 303847332 333954328 |
| 1 | peak-ewma | 505 | 6 | 370 354 254 22 | 362047950 356338038 250194568 87419832 |

- Learned expected delay sends 1 request to the slow replica at each
  alpha. Shortest expected delay sends no request there at this load.
- Learned weighted round-robin sends 77, 81 and 87 requests to the slow
  replica at the alphas 0.125, 0.5 and 1. Weighted round-robin with the
  factor weights sends 77.
- Peak EWMA sends 5, 7 and 22 requests to the slow replica.
- The arrival span is 622170000 ns.

## What this changes for a load balancer

These results come from a model with recorded service times. Use them as
questions for a real test, not as a measurement:

1. Give the alpha beside each result of a learned policy. In this model,
   the mean wait of learned expected delay and of peak EWMA goes up with
   the alpha in each of the 12 rows.
2. Do not use the last response only. In this model, peak EWMA with the
   alpha 1 has the longest mean wait of the learned policies in each row.
3. Compare a learned policy with shortest queue as well as with the
   speed-aware policies. In this model, shortest queue waits less than
   each learned policy in each row.
4. Give the mean and the tail together. In this model, learned expected
   delay at the alpha 0.125 has a longer mean wait than shortest queue.
   On each fleet with a slow replica, its p99 is lower.

The balancer of this model sees each response at its finish, with no
delay, and each replica reports its exact work time. A real balancer
sees the responses late and measures noisy times. This model thus does
not predict the latency of vLLM behind a load balancer.

## Evidence boundary

- `new_measurement` and `server_ran` are false.
- `replica_model`, `speed_factors_model`, `balancer_model` and
  `service_times_recorded` are true.
- `gpu_nvidia`, `vllm` and `production_claim` are false.

## Pinned seal

The report of `config/learned.json` has the seal
`f9b770f947e1408539fec174152f4223d046bba558eaa92b71d7d7511b02b19b`. The
seal is the SHA-256 of the canonical JSON of the report without its
`report_sha256` field. It finds drift and changes. It is not a signature.
