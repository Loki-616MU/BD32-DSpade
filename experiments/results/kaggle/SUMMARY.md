**Datasets as used in the study**

| Dataset | Nodes | Edges | Fraud nodes | Fraud edges | Unlabelled nodes | Time steps |
|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 200,338 | 2,010,344 | 600 | 9,144 | 0 | 168 |
| PaySim | 9,073,881 | 6,362,604 | 16,351 | 8,197 | 0 | 743 |
| Elliptic | 203,769 | 234,355 | 4,545 | 8,145 | 157,205 | 49 |

**Reproduction of Spade on one machine: static re-peeling against incremental peeling**

| Dataset | Scheme | Edges | Static peel (ms) | Inc., batch 1 (us/edge) | Inc., batch 1,000 (us/edge) | Speed-up, batch 1 | Speed-up, batch 100 | Speed-up, batch 10,000 | Density difference to static |
|---|---|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | DG | 2,009,309 | 938 | 677.7 | 136.5 | 1,384 | 37 | 2.3 | 0 |
| UPI-like (synthetic) | DW | 2,009,309 | 907 | 1,196.1 | 93.4 | 758 | 45 | 3.3 | 2e-12 |
| UPI-like (synthetic) | FD | 2,009,309 | 930 | 138.5 | 110.9 | 6,715 | 46 | 2.7 | 9e-13 |
| PaySim | DG | 6,356,343 | 6,463 | 83,710.3 | 88.8 | 77 | 79 | 51.3 | 3e-08 |
| PaySim | DW | 6,356,343 | 12,080 | 150,324.6 | 308.1 | 80 | 41 | 34.7 | 2e-16 |
| PaySim | FD | 6,356,343 | 7,592 | 115,538.4 | 169.6 | 66 | 46 | 40.0 | 1e-14 |
| Elliptic | DG | 233,919 | 122 | 319.0 | 2.2 | 384 | 112 | 14.0 | 0 |
| Elliptic | DW | 233,919 | 120 | 313.4 | 2.1 | 383 | 108 | 13.7 | 0 |
| Elliptic | FD | 233,919 | 139 | 332.6 | 2.4 | 417 | 108 | 14.8 | 3e-16 |

Speed-up = time of one static re-peeling / time of one incremental batch. Density difference = largest relative difference between the density of the incremental and of the static peeling order (ties may be broken differently).

**Error against exact peeling for different budgets (k = 4, affinity partitioner, FD weights)**

| Dataset | Budget B | Density ratio, mean | Density ratio, worst batch | Certified ratio, mean | Batches covered | Candidates | Records exchanged per batch |
|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 16 | 0.678 | 0.225 | 0.046 | 0 % | 64 | 570 |
| UPI-like (synthetic) | 64 | 0.879 | 0.314 | 0.207 | 2 % | 256 | 3,739 |
| UPI-like (synthetic) | 256 | 0.991 | 0.695 | 0.410 | 15 % | 1,024 | 20,866 |
| UPI-like (synthetic) | 512 | 1.017 | 0.836 | 0.514 | 20 % | 2,048 | 42,630 |
| UPI-like (synthetic) | 1,024 | 1.022 | 0.935 | 0.611 | 29 % | 4,096 | 83,239 |
| UPI-like (synthetic) | 2,048 | 1.005 | 0.985 | 0.689 | 41 % | 8,192 | 157,541 |
| UPI-like (synthetic) | 4,096 | 1.000 | 1.000 | 0.720 | 80 % | 16,384 | 291,416 |
| PaySim | 16 | 1.001 | 1.000 | 0.548 | 0 % | 64 | 379 |
| PaySim | 64 | 1.001 | 1.000 | 0.595 | 0 % | 256 | 1,433 |
| PaySim | 256 | 1.001 | 1.000 | 0.595 | 0 % | 1,024 | 5,647 |
| PaySim | 512 | 1.001 | 1.000 | 0.595 | 0 % | 2,048 | 11,267 |
| PaySim | 1,024 | 1.001 | 1.000 | 0.595 | 0 % | 4,096 | 22,506 |
| PaySim | 2,048 | 1.001 | 1.000 | 0.595 | 0 % | 8,192 | 44,984 |
| PaySim | 4,096 | 1.001 | 1.000 | 0.595 | 0 % | 16,384 | 89,940 |
| Elliptic | 16 | 0.428 | 0.193 | 0.185 | 0 % | 64 | 417 |
| Elliptic | 64 | 0.892 | 0.706 | 0.463 | 10 % | 256 | 2,191 |
| Elliptic | 256 | 1.000 | 1.000 | 0.733 | 54 % | 1,024 | 8,667 |
| Elliptic | 512 | 1.000 | 1.000 | 0.733 | 100 % | 2,048 | 16,132 |
| Elliptic | 1,024 | 1.000 | 1.000 | 0.733 | 100 % | 4,096 | 29,989 |
| Elliptic | 2,048 | 1.000 | 1.000 | 0.733 | 100 % | 8,153 | 55,841 |
| Elliptic | 4,096 | 1.000 | 1.000 | 0.733 | 100 % | 16,016 | 104,056 |

Density ratio = g(DSpade) / g(exact peeling). Certified ratio = g(DSpade) / upper bound, computed online.

**Effect of the number of partitions and of the boundary round (B = 512, affinity partitioner)**

| Dataset | k | Cut edges | Ratio with boundary round, mean | worst batch | Ratio, local sets only, mean | worst batch |
|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 1 | 0.0 % | 1.000 | 1.000 | - | - |
| UPI-like (synthetic) | 2 | 43.7 % | 1.011 | 0.817 | 0.443 | 0.212 |
| UPI-like (synthetic) | 4 | 65.5 % | 1.017 | 0.836 | 0.521 | 0.200 |
| UPI-like (synthetic) | 8 | 76.8 % | 1.017 | 0.901 | 0.463 | 0.168 |
| UPI-like (synthetic) | 16 | 82.4 % | 1.009 | 0.971 | 0.388 | 0.196 |
| PaySim | 1 | 0.0 % | 1.000 | 1.000 | - | - |
| PaySim | 2 | 0.0 % | 1.019 | 1.000 | 1.019 | 1.000 |
| PaySim | 4 | 0.1 % | 1.001 | 1.000 | 1.001 | 1.000 |
| PaySim | 8 | 0.1 % | 1.001 | 1.000 | 1.001 | 1.000 |
| PaySim | 16 | 0.1 % | 1.003 | 1.001 | 1.003 | 1.001 |
| Elliptic | 1 | 0.0 % | 1.000 | 1.000 | - | - |
| Elliptic | 2 | 15.9 % | 1.000 | 1.000 | 0.498 | 0.399 |
| Elliptic | 4 | 24.0 % | 1.000 | 1.000 | 0.277 | 0.193 |
| Elliptic | 8 | 27.8 % | 1.000 | 1.000 | 0.235 | 0.168 |
| Elliptic | 16 | 29.7 % | 1.000 | 1.000 | 0.261 | 0.199 |

**Partition-aware placement against hash placement (k = 4)**

| Dataset | Budget B | Partitioner | Cut edges | Density ratio, mean | worst batch | Certified ratio |
|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 64 | affinity | 65.5 % | 0.879 | 0.314 | 0.207 |
| UPI-like (synthetic) | 64 | hash | 75.0 % | 0.852 | 0.269 | 0.170 |
| UPI-like (synthetic) | 512 | affinity | 65.5 % | 1.017 | 0.836 | 0.514 |
| UPI-like (synthetic) | 512 | hash | 75.0 % | 1.002 | 0.717 | 0.485 |
| UPI-like (synthetic) | 2,048 | affinity | 65.5 % | 1.005 | 0.985 | 0.689 |
| UPI-like (synthetic) | 2,048 | hash | 75.0 % | 1.007 | 0.978 | 0.674 |
| PaySim | 64 | affinity | 0.1 % | 1.001 | 1.000 | 0.595 |
| PaySim | 64 | hash | 75.0 % | 0.252 | 0.251 | 0.007 |
| PaySim | 512 | affinity | 0.1 % | 1.001 | 1.000 | 0.595 |
| PaySim | 512 | hash | 75.0 % | 0.252 | 0.251 | 0.009 |
| PaySim | 2,048 | affinity | 0.1 % | 1.001 | 1.000 | 0.595 |
| PaySim | 2,048 | hash | 75.0 % | 0.507 | 0.255 | 0.025 |
| Elliptic | 64 | affinity | 24.0 % | 0.892 | 0.706 | 0.463 |
| Elliptic | 64 | hash | 74.9 % | 0.454 | 0.091 | 0.217 |
| Elliptic | 512 | affinity | 24.0 % | 1.000 | 1.000 | 0.733 |
| Elliptic | 512 | hash | 74.9 % | 0.999 | 0.987 | 0.714 |
| Elliptic | 2,048 | affinity | 24.0 % | 1.000 | 1.000 | 0.733 |
| Elliptic | 2,048 | hash | 74.9 % | 1.000 | 1.000 | 0.733 |

**Checks of the proved bounds on all measured batches**

| Check | Count | Expected |
|---|---|---|
| Rows with an exact-peeling reference | 2,214 |  |
| g(DSpade) > upper bound (Theorems 2 and 5.1) | 0 | must be 0 |
| g(exact peeling) > upper bound (Theorem 5.1) | 0 | must be 0 |
| covered, yet g(DSpade) < g(exact)/2 (Theorem 5.2, Corollary 6) | 0 | must be 0 |
| g(DSpade) > 2 g(exact peeling) (Corollary 6) | 0 | must be 0 |
| g(exact) - g(DSpade) > upper bound - g(DSpade) (Corollary 6) | 0 | must be 0 |
| g(DSpade) < g(exact)/2 - chi-bar, local sets only (Theorem 3) | 0 | must be 0 |
| candidates > k x B (Theorem 7) | 0 | must be 0 |
| candidate pair records > candidates x (candidates - 1) (Theorem 7) | 0 | must be 0 |
| routing records > 4 x batch edges (Theorem 7) | 0 | must be 0 |
| k = 1: density differs from exact peeling by more than 0.01 % | 0 | must be 0 |

**Update latency per micro-batch in milliseconds (k = 4, B = 512, FD weights)**

| Dataset | Batch (edges) | Edges before | Static re-peel | Incremental, one machine | DSpade, partitions in turn | DSpade, partitions in parallel | DSpade on Spark (local) | Static / DSpade parallel |
|---|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 100 | 1,005,272 | 498 | 12.1 | 51.5 | 26.3 | 502 | 18.9 |
| UPI-like (synthetic) | 1,000 | 1,006,172 | 538 | 46.8 | 53.9 | 26.4 | 469 | 20.4 |
| UPI-like (synthetic) | 10,000 | 1,015,172 | 588 | 213 | 83.0 | 37.8 | 505 | 15.6 |
| UPI-like (synthetic) | 100,000 | 1,105,172 | 907 | 630 | 224 | 95.1 | 794 | 9.5 |
| PaySim | 100 | 3,181,402 | 3,918 | 179 | 301 | 60.2 | 902 | 65.1 |
| PaySim | 1,000 | 3,182,302 | 3,957 | 181 | 307 | 61.6 | 1,015 | 64.2 |
| PaySim | 10,000 | 3,191,302 | 4,177 | 197 | 331 | 68.1 | 1,317 | 61.3 |
| PaySim | 100,000 | 3,281,302 | 7,148 | 398 | 680 | 167 | 2,147 | 42.9 |
| Elliptic | 100 | 117,277 | 74.0 | 2.50 | 12.3 | 6.19 | 369 | 12.0 |
| Elliptic | 1,000 | 118,177 | 84.2 | 3.91 | 13.8 | 6.65 | 411 | 12.7 |
| Elliptic | 10,000 | 127,177 | 128 | 12.0 | 23.4 | 10.4 | 619 | 12.3 |

'In turn' is the measured time of the whole batch on one core. 'In parallel' adds the routing, the slowest partition of each round and the coordinator: the time with one core per partition.

**Scalability with graph size and partitions (UPI-like graphs, batches of 10,000 edges, times in ms)**

| Edges | Nodes | k | Static re-peel | Incremental, one machine | DSpade, in turn | DSpade, in parallel | Local work, all partitions | Slowest partition |
|---|---|---|---|---|---|---|---|---|
| 1,005,286 | 100,135 | 1 | 323 | 278 | 205 | 205 | 192 | 192 |
| 1,005,286 | 100,135 | 2 | 323 | 289 | 79.6 | 50.3 | 50.9 | 29.4 |
| 1,005,286 | 100,135 | 4 | 323 | 280 | 78.4 | 39.5 | 28.2 | 10.5 |
| 1,005,286 | 100,135 | 8 | 323 | 277 | 112 | 50.6 | 20.3 | 3.79 |
| 2,010,035 | 200,467 | 1 | 739 | 283 | 443 | 442 | 428 | 428 |
| 2,010,035 | 200,467 | 2 | 739 | 281 | 125 | 81.7 | 94.5 | 58.6 |
| 2,010,035 | 200,467 | 4 | 739 | 277 | 105 | 46.4 | 47.7 | 13.8 |
| 2,010,035 | 200,467 | 8 | 739 | 285 | 139 | 57.2 | 31.4 | 5.80 |
| 5,025,596 | 501,190 | 1 | 2,571 | 508 | 534 | 534 | 515 | 515 |
| 5,025,596 | 501,190 | 2 | 2,571 | 581 | 230 | 126 | 195 | 100 |
| 5,025,596 | 501,190 | 4 | 2,571 | 499 | 160 | 70.6 | 90.2 | 30.5 |
| 5,025,596 | 501,190 | 8 | 2,571 | 491 | 189 | 74.8 | 56.7 | 11.1 |
| 10,051,828 | 1,001,703 | 1 | 5,576 | 826 | 1,069 | 876 | 855 | 855 |
| 10,051,828 | 1,001,703 | 2 | 5,576 | 824 | 410 | 235 | 377 | 207 |
| 10,051,828 | 1,001,703 | 4 | 5,576 | 905 | 245 | 103 | 177 | 61.5 |
| 10,051,828 | 1,001,703 | 8 | 5,576 | 938 | 250 | 91.7 | 107 | 26.6 |

**Spark backend: time per batch against the number of cores (local mode, k = 4)**

| Edges | Cores | Batch (s) | Round 1 wall time (s) | Speed-up |
|---|---|---|---|---|
| 2,010,035 | 1 | 0.981 | 0.574 | 1.00 |
| 2,010,035 | 2 | 0.619 | 0.362 | 1.59 |
| 2,010,035 | 4 | 0.480 | 0.262 | 2.04 |

**Static distributed baseline on GraphFrames against exact peeling and DSpade (UPI-like graphs, FD weights)**

| Edges | Method | Seconds | Density | Density / exact | Set size | Rounds |
|---|---|---|---|---|---|---|
| 101,965 | Exact peeling, one machine (ours, numba) | 0.02 | 7.057 | 1.000 | 343 | - |
| 101,965 | DSpade, whole graph as one batch | 0.07 | 7.057 | 1.000 | 343 | - |
| 101,965 | GraphFrames, Bahmani et al., eps = 0.5 | 13.28 | 6.580 | 0.932 | 159 | 5 |
| 101,965 | GraphFrames, Bahmani et al., eps = 0.1 | 8.02 | 6.626 | 0.939 | 540 | 6 |
| 1,005,295 | Exact peeling, one machine (ours, numba) | 0.30 | 9.630 | 1.000 | 24 | - |
| 1,005,295 | DSpade, whole graph as one batch | 0.56 | 9.741 | 1.012 | 59 | - |
| 1,005,295 | GraphFrames, Bahmani et al., eps = 0.5 | 13.97 | 7.748 | 0.805 | 111 | 6 |
| 1,005,295 | GraphFrames, Bahmani et al., eps = 0.1 | 13.71 | 8.764 | 0.910 | 103 | 7 |

**Detection quality of the reported communities (best top-m per row; communities of at most 200 accounts)**

| Dataset | Scheme | Method | F1 | Precision | Recall | top-m | Accounts flagged |
|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | DG | Exact peeling | 0.817 | 0.799 | 0.835 | 25 | 627 |
| UPI-like (synthetic) | DG | DSpade, B = 512 | 0.000 | 0.000 | 0.000 | 1 | 42 |
| UPI-like (synthetic) | DG | DSpade, B = 2,048 | 0.040 | 0.236 | 0.022 | 6 | 55 |
| UPI-like (synthetic) | DG | DSpade, B = 8,192 | 0.832 | 0.832 | 0.832 | 25 | 600 |
| UPI-like (synthetic) | DW | Exact peeling | 0.000 | 0.000 | 0.000 | 1 | 39 |
| UPI-like (synthetic) | DW | DSpade, B = 512 | 0.003 | 0.010 | 0.002 | 25 | 103 |
| UPI-like (synthetic) | DW | DSpade, B = 2,048 | 0.161 | 0.589 | 0.093 | 6 | 95 |
| UPI-like (synthetic) | DW | DSpade, B = 8,192 | 0.016 | 0.114 | 0.008 | 3 | 44 |
| UPI-like (synthetic) | FD | Exact peeling | 0.857 | 0.788 | 0.940 | 25 | 716 |
| UPI-like (synthetic) | FD | DSpade, B = 512 | 0.000 | 0.000 | 0.000 | 1 | 80 |
| UPI-like (synthetic) | FD | DSpade, B = 2,048 | 0.287 | 0.534 | 0.197 | 12 | 221 |
| UPI-like (synthetic) | FD | DSpade, B = 8,192 | 0.894 | 0.848 | 0.945 | 25 | 669 |
| PaySim | DG | Exact peeling | 0.000 | 0.000 | 0.000 | 1 | 121 |
| PaySim | DG | DSpade, B = 512 | 0.000 | 0.075 | 0.000 | 25 | 53 |
| PaySim | DG | DSpade, B = 2,048 | 0.000 | 0.000 | 0.000 | 1 | 5 |
| PaySim | DG | DSpade, B = 8,192 | 0.000 | 0.000 | 0.000 | 1 | 6 |
| PaySim | DW | Exact peeling | 0.000 | 0.013 | 0.000 | 12 | 76 |
| PaySim | DW | DSpade, B = 512 | 0.000 | 0.013 | 0.000 | 12 | 76 |
| PaySim | DW | DSpade, B = 2,048 | 0.000 | 0.013 | 0.000 | 12 | 76 |
| PaySim | DW | DSpade, B = 8,192 | 0.000 | 0.013 | 0.000 | 12 | 76 |
| PaySim | FD | Exact peeling | 0.000 | 0.008 | 0.000 | 25 | 257 |
| PaySim | FD | DSpade, B = 512 | 0.006 | 1.000 | 0.003 | 25 | 50 |
| PaySim | FD | DSpade, B = 2,048 | 0.000 | 0.000 | 0.000 | 1 | 2 |
| PaySim | FD | DSpade, B = 8,192 | 0.000 | 0.000 | 0.000 | 1 | 3 |
| Elliptic | DG | Exact peeling | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DG | DSpade, B = 512 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DG | DSpade, B = 2,048 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DG | DSpade, B = 8,192 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DW | Exact peeling | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DW | DSpade, B = 512 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DW | DSpade, B = 2,048 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | DW | DSpade, B = 8,192 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | FD | Exact peeling | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | FD | DSpade, B = 512 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | FD | DSpade, B = 2,048 | 0.000 | 0.000 | 0.000 | 1 | 86 |
| Elliptic | FD | DSpade, B = 8,192 | 0.000 | 0.000 | 0.000 | 1 | 86 |

**Structured Streaming job, end to end (file source, foreachBatch, k = 4, B = 4,096, FD weights)**

| Dataset | Micro-batches | Edges per batch | Batch, mean (s) | Batch, p95 (s) | DSpade part (s) | Alert sink (ms) | Alerts written | Sink | F1 at the end |
|---|---|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 51 | 39,418 | 1.064 | 1.309 | 0.948 | 11.9 | 1,275 | MongoAlertSink | 0.876 |
| PaySim | 51 | 124,756 | 2.560 | 3.824 | 2.429 | 9.9 | 945 | MongoAlertSink | 0.000 |
| Elliptic | 51 | 4,595 | 0.673 | 1.217 | 0.623 | 13.6 | 1,275 | MongoAlertSink | 0.000 |

**Supervised detectors without and with peeling features (test split, fraud class)**

| Task | Model | Features | Number of features | F1 (mean ± sd) | Precision | Recall | PR-AUC | Fit (s) | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| UPI-like | xgboost | degree | 4 | 0.973 ± 0.003 | 0.991 | 0.956 | 0.985 | 1.4 | 5 |
| UPI-like | xgboost | degree+peel | 19 | 0.981 ± 0.010 | 0.986 | 0.975 | 0.992 | 0.6 | 5 |
| UPI-like | xgboost | peel_only | 15 | 0.974 ± 0.006 | 0.971 | 0.978 | 0.991 | 0.3 | 5 |
| Elliptic | xgboost | local | 93 | 0.760 ± 0.015 | 0.851 | 0.689 | 0.775 | 1.2 | 5 |
| Elliptic | xgboost | local+peel | 105 | 0.773 ± 0.018 | 0.886 | 0.688 | 0.777 | 1.5 | 5 |
| Elliptic | xgboost | all | 165 | 0.741 ± 0.020 | 0.747 | 0.736 | 0.789 | 2.1 | 5 |
| Elliptic | xgboost | all+peel | 177 | 0.727 ± 0.008 | 0.715 | 0.740 | 0.788 | 2.7 | 5 |
| Elliptic | xgboost | peel_only | 12 | 0.148 ± 0.011 | 0.089 | 0.535 | 0.102 | 0.2 | 5 |
| Elliptic | mlp | all | 165 | 0.524 ± 0.018 | 0.501 | 0.551 | 0.353 | 15.7 | 5 |
| Elliptic | mlp | all+peel | 177 | 0.522 ± 0.019 | 0.461 | 0.602 | 0.340 | 15.7 | 5 |
| Elliptic | graphsage | all | 165 | 0.555 ± 0.041 | 0.538 | 0.580 | 0.544 | 64.6 | 5 |
| Elliptic | graphsage | all+peel | 177 | 0.563 ± 0.026 | 0.536 | 0.593 | 0.567 | 65.7 | 5 |
| PaySim | xgboost | tx | 4 | 0.455 ± 0.010 | 0.741 | 0.329 | 0.462 | 1.7 | 3 |
| PaySim | xgboost | tx+peel | 28 | 0.524 ± 0.057 | 0.721 | 0.412 | 0.575 | 5.2 | 3 |
| PaySim | xgboost | tx+balance | 8 | 0.947 ± 0.000 | 0.937 | 0.957 | 0.991 | 7.7 | 3 |
| PaySim | xgboost | tx+balance+peel | 32 | 0.934 ± 0.001 | 0.939 | 0.930 | 0.987 | 11.5 | 3 |
