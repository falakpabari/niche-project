# Step 5: optimal-transport mapping of held-out cells onto the spatial graph (SNU21)

Run: `bash run_step5.sh`, `bash run_step5_final.sh` (`src/07_ot_mapping.py`, report tables by `src/08_step5_report.py`). Results: `results/step5_ot_011612f9.csv` (balanced runs, all 5 repeats), `results/step5_ot_d69dc255.csv` (unbalanced runs: screening on repeat 0, confirmation on repeats 1 to 4); figures `figures/step5_vs_alpha.png`, `figures/step5_r2_vs_entropy.png`. Primary metrics, as requested: R² of the composition (Delaunay-50 graph) and neighbor hit rate; cosine is no longer in the headline tables (it stays in the CSVs). Everything ran on the CPU VM; `falak-pabari-cll-a` was not used.

## Finding (with the noise ceiling attached)
Composition of a myeloid cell's neighborhood can be predicted from its expression alone, up to a ceiling set by the noise of a six-neighbor composition. That ceiling is R² of about 0.41 for the held-out tiles of SNU21 (Spearman-Brown reliability 0.411 ± 0.095; a radius-75 composition predicts the Delaunay-50 one with R² 0.437, see `STEP5B_REPORT.md`). Measured against it:
- **Fused Gromov-Wasserstein OT recovers 61% of the attainable signal** (hierarchical, alpha 0.1, epsilon 0.1, landmark-side tau 0.1: R² 0.243 ± 0.033 over five spatial-block holdouts), against **66% for kNN regression** on expression (R² 0.270) and 63% for kNN on the same 6,000 landmarks. The difference between OT and kNN regression (R² about 0.015, about 4 points of ceiling; hit rate +0.0007 in OT's favor) is small relative to the spread between holdouts.
- **Balanced OT recovers only 45%** (best config of the specified grid, R² 0.183); relaxing the landmark side of the marginal (unbalanced transport) is what lifts OT to the kNN level.
- **The spatial-structure term contributes nothing**: alpha near zero (no structure) is as good as alpha 0.1; shortest-path structure is no better than Euclidean; on random-cell holdout the coordinate-recovery positive control fails (alpha 0.5 recovers location worse than alpha 0.02); and moscot's own solver reproduces the same plans and errors, so this is a property of the data.
- **Under random-cell holdout the same pattern holds at higher levels** (kNN 84%, OT 73% of the ceiling).
- **On the SIMVI spatial-shift target** (ceiling 0.84), kNN regression reaches R² 0.50 (59% of the ceiling) and the OT mapping, with the config chosen on composition and not retuned, 0.36 (43%) in the block regime (random regime: 0.65 and 0.53; see `STEP5B_REPORT.md`), so OT is further below kNN regression on this smoother latent target than on composition.
- The targets stated for this step (R² above 0.27 and hit rate above 0.009) were set from the kNN floor measured with all training cells (0.270 and 0.0091), which is 66% of the ceiling; matching kNN regression was therefore the realistic best case for an expression-only mapping, and OT reached it to within noise, not above it.

## Summary (as first written, before the ceiling analysis)
- **Targets (R² above 0.27 and neighbor hit rate above 0.009) were not both met.** The best confirmed config (hierarchical fused GW, alpha 0.1, epsilon 0.1, landmark-side tau 0.1) reaches R² 0.239 ± 0.036 and hit rate 0.0100 ± 0.0027 on the four repeats that were not used to choose it; on the repeat used for selection it reaches 0.261 and 0.0100. The hit-rate target is met; the R² target is not.
- **kNN regression is the real floor and OT does not beat it on R².** On the same 6,000 landmarks kNN regression gets R² 0.259 ± 0.060 and hit rate 0.0093 ± 0.0024 over the five repeats (0.270 and 0.0091 with all training cells, step 4). Paired over the five repeats, the best OT config is -0.015 ± 0.029 in R² (better on 1 of 5 repeats) and +0.0007 ± 0.0006 in hit rate (better on 4 of 5). That is a small hit-rate edge and a small R² deficit, both within the spread between repeats.
- **The structure (Gromov-Wasserstein) term does not help.** R² is best when its weight alpha is small, an ablation to alpha = 0.02 (nearly pure unbalanced entropic Wasserstein on expression) gives the same R² as alpha = 0.1, and shortest-path structure on the Delaunay-50 graph is no better than Euclidean coordinates.
- **What did help:** relaxing the landmark side of the marginal (unbalanced transport, tau 0.1 to 0.25) raised R² from 0.19 to 0.26 on repeat 0, and moderate entropic smoothing (epsilon 0.1) beat sharp plans (epsilon 0.01) on R².
- **Runtime was never an issue:** every solve took 15 to 121 s (median about 30 s); nothing came near the 30-minute line.

## What was run
- **Solver.** Fused Gromov-Wasserstein with OTT-JAX 0.6, which is the solver backend of moscot (moscot 0.5.2 is installed). moscot's `MappingProblem` was not used for the solves because in 0.5.2 it accepts only coordinate-based structure (no precomputed shortest-path matrix) and its marginal arguments follow an orientation that is awkward to control; using OTT-JAX directly gives identical code for every structure type. No numerical comparison against moscot was run.
- **Problem.** Source = held-out myeloid cells (about 7,000 to 7,900, spatial-block holdouts identical to step 4: same seeds, same tiles); target = 6,000 randomly chosen training cells ("landmarks", a different random draw per repeat), which carry their true compositions. Mapping onto all 27,000 training cells was projected at about 40 minutes per solve on this CPU and was not run. Expression space: Harmony-aligned PCA (30 components), as in step 4. Linear term: squared Euclidean distance in that space. Source structure: Euclidean distance between held-out cells in that space. Target structure: either Euclidean distance between landmark coordinates, or shortest paths on the Delaunay-50 graph built without cells in held-out tiles (distances are uncapped; the 1.2% of landmark pairs that are unreachable on the graph are set to 1.3 x the largest finite distance).
- **Parameters.** alpha = weight of the structure term, so the cost is alpha x GW + (1 - alpha) x linear; each cost matrix is divided by its mean; epsilon applies to that convex cost (solver epsilon = epsilon / alpha; a first version without this scaling gave plans whose sharpness depended on alpha, see Notes). Outer iterations capped at 30. Balanced means tau = 1 on both sides; unbalanced keeps the held-out side fully conserved (tau_a = 1) and relaxes the landmark side to tau_b = tau.
- **Hierarchical (niches first, then cells).** Stage 1 maps held-out cells onto 300 spatial metacells (KMeans on landmark coordinates, allocated across the k = 4 consensus niches); the niche mass of each cell is the sum over metacells in each niche. Stage 2 solves one problem per niche, between the held-out cells with niche mass of at least 0.1 (weighted by that mass) and the landmarks of that niche; rows are recombined with the stage-1 niche masses. **Flat** = a single problem between all held-out cells and all landmarks.
- **Prediction.** For each held-out cell, composition = transport-row-weighted mean landmark composition (rows normalized); location = row-weighted mean landmark coordinates (the same barycentre definition as the step 4 baselines); niche = argmax of mass per niche. Neighbor hit rate, R² and niche metrics are computed exactly as in step 4.
- **Reference floors** (kNN regression with the 15 nearest landmarks in the Harmony space) were computed on the same landmarks and splits.

## 1. The specified small grid, 5 repeats (balanced)
alpha in {0.3, 0.5, 0.7}, epsilon in {0.01, 0.1}, structure in {Euclidean, Delaunay-50 shortest path}, hierarchical and flat; mean ± sd over 5 repeats, sorted by R². "plan entropy" is the mean entropy of the transport rows (the kNN reference uses 15 neighbors, 2.7 nats).
| method | structure | alpha | epsilon | R² (Delaunay-50) | neighbor hit rate | plan entropy (nats) | niche acc / macro-F1 (k=4) | s per solve | converged |
|---|---|---|---|---|---|---|---|---|---|
| hier | euclid | 0.3 | 0.1 | 0.183 ± 0.054 | 0.0084 ± 0.0025 | 7.2 | 0.64 / 0.37 | 30 | 100% |
| flat | euclid | 0.3 | 0.1 | 0.182 ± 0.052 | 0.0087 ± 0.0019 | 7.5 | 0.64 / 0.36 | 20 | 100% |
| hier | spath | 0.3 | 0.1 | 0.178 ± 0.053 | 0.0082 ± 0.0022 | 7.2 | 0.64 / 0.37 | 31 | 100% |
| flat | spath | 0.3 | 0.1 | 0.178 ± 0.051 | 0.0083 ± 0.0021 | 7.5 | 0.64 / 0.35 | 20 | 100% |
| hier | euclid | 0.5 | 0.1 | 0.170 ± 0.047 | 0.0085 ± 0.0024 | 7.6 | 0.64 / 0.34 | 30 | 100% |
| flat | euclid | 0.5 | 0.1 | 0.163 ± 0.047 | 0.0085 ± 0.0022 | 7.9 | 0.64 / 0.33 | 18 | 100% |
| hier | spath | 0.5 | 0.1 | 0.156 ± 0.043 | 0.0079 ± 0.0021 | 7.6 | 0.64 / 0.33 | 31 | 100% |
| flat | spath | 0.5 | 0.1 | 0.150 ± 0.043 | 0.0079 ± 0.0018 | 7.8 | 0.63 / 0.31 | 19 | 100% |
| hier | euclid | 0.7 | 0.1 | 0.139 ± 0.043 | 0.0081 ± 0.0023 | 8.0 | 0.63 / 0.30 | 29 | 100% |
| flat | euclid | 0.7 | 0.1 | 0.125 ± 0.044 | 0.0082 ± 0.0021 | 8.2 | 0.63 / 0.29 | 17 | 100% |
| hier | spath | 0.7 | 0.1 | 0.116 ± 0.032 | 0.0072 ± 0.0017 | 8.0 | 0.63 / 0.27 | 35 | 100% |
| flat | spath | 0.7 | 0.1 | 0.103 ± 0.032 | 0.0076 ± 0.0017 | 8.2 | 0.63 / 0.27 | 21 | 100% |
| flat | euclid | 0.7 | 0.01 | 0.102 ± 0.109 | 0.0083 ± 0.0022 | 3.9 | 0.63 / 0.42 | 46 | 100% |
| flat | spath | 0.7 | 0.01 | 0.079 ± 0.101 | 0.0076 ± 0.0019 | 4.0 | 0.62 / 0.40 | 84 | 60% |
| hier | euclid | 0.7 | 0.01 | 0.067 ± 0.112 | 0.0076 ± 0.0020 | 3.5 | 0.61 / 0.42 | 38 | 40% |
| hier | spath | 0.7 | 0.01 | 0.044 ± 0.102 | 0.0070 ± 0.0016 | 3.6 | 0.60 / 0.41 | 65 | 0% |
| flat | euclid | 0.5 | 0.01 | 0.036 ± 0.128 | 0.0071 ± 0.0017 | 2.7 | 0.61 / 0.41 | 63 | 100% |
| flat | spath | 0.5 | 0.01 | 0.016 ± 0.128 | 0.0065 ± 0.0012 | 2.7 | 0.61 / 0.40 | 64 | 100% |
| hier | euclid | 0.5 | 0.01 | -0.012 ± 0.135 | 0.0068 ± 0.0015 | 2.3 | 0.60 / 0.42 | 42 | 40% |
| hier | spath | 0.5 | 0.01 | -0.028 ± 0.133 | 0.0060 ± 0.0013 | 2.3 | 0.59 / 0.42 | 55 | 20% |
| flat | euclid | 0.3 | 0.01 | -0.029 ± 0.144 | 0.0063 ± 0.0013 | 2.0 | 0.60 / 0.41 | 75 | 80% |
| flat | spath | 0.3 | 0.01 | -0.038 ± 0.146 | 0.0062 ± 0.0008 | 2.0 | 0.60 / 0.40 | 76 | 80% |
| hier | euclid | 0.3 | 0.01 | -0.075 ± 0.154 | 0.0062 ± 0.0011 | 1.7 | 0.59 / 0.43 | 53 | 40% |
| hier | spath | 0.3 | 0.01 | -0.081 ± 0.153 | 0.0061 ± 0.0012 | 1.7 | 0.59 / 0.42 | 45 | 40% |

Floors for comparison: kNN regression, all training cells (step 4): R² 0.270 ± 0.062, hit 0.0091 ± 0.0023; kNN regression on the landmarks: R² 0.259 ± 0.060, hit 0.0093 ± 0.0024; nearest centroid (step 4): R² 0.039 ± 0.162.
Reading: no balanced config gets near the targets (best R² 0.183 ± 0.054, best hit rate 0.0087 ± 0.0019). Epsilon 0.1 beats 0.01 on R² (sharp plans, 1.7 to 3.9 nats of entropy, are noisy), and R² falls as alpha rises. At epsilon 0.01 the hit rate is higher for large alpha. Hierarchical and flat are within about 0.01 of each other in R². 18% of all solves did not reach the convergence threshold in 30 iterations, almost all at epsilon of 0.01 or smaller.

## 2. Expanded screening on repeat 0
Beyond the small grid, repeat 0 only (50 balanced settings x 2 methods = 100 solves: alpha in {0.1, 0.3, 0.5, 0.7, 0.9}, epsilon in {0.001, 0.01, 0.1, 0.3, 1.0}, both structures, both methods; epsilon 0.3 and 1.0 go beyond the specified 1e-3 to 1e-1), then unbalanced configs (tau 0.5, 0.9, then 0.25, 0.1, 0.05). **Selection of the finalists below used repeat 0 only.**
Balanced, Euclidean structure, mean of hierarchical and flat. R² by alpha (rows) and epsilon (columns):
| alpha | 0.001 | 0.01 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|---|
| 0.1 | -0.304 | -0.086 | 0.182 | 0.13 | 0.028 |
| 0.3 | -0.292 | -0.039 | 0.179 | 0.11 | 0.015 |
| 0.5 | -0.283 | 0.024 | 0.169 | 0.082 | 0.001 |
| 0.7 | -0.27 | 0.093 | 0.14 | 0.049 | -0.015 |
| 0.9 | -0.21 | 0.13 | 0.068 | 0.008 | -0.031 |

Neighbor hit rate:
| alpha | 0.001 | 0.01 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|---|
| 0.1 | 0.0062 | 0.0056 | 0.0083 | 0.0085 | 0.0067 |
| 0.3 | 0.0059 | 0.006 | 0.0083 | 0.0084 | 0.0064 |
| 0.5 | 0.0066 | 0.0069 | 0.0087 | 0.008 | 0.0065 |
| 0.7 | 0.0073 | 0.0088 | 0.0082 | 0.0072 | 0.0064 |
| 0.9 | 0.0086 | 0.0093 | 0.0072 | 0.0074 | 0.0067 |

Unbalanced (tau on the landmark side), epsilon 0.1, Euclidean, repeat 0:
| tau | hier α=0.1 R² | hier α=0.3 R² | flat α=0.1 R² | flat α=0.3 R² | hier α=0.1 hit | hier α=0.3 hit | flat α=0.1 hit | flat α=0.3 hit |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.262 | - | 0.249 | - | 0.0102 | - | 0.0103 | - |
| 0.1 | 0.261 | 0.254 | 0.248 | 0.233 | 0.0100 | 0.0099 | 0.0101 | 0.0098 |
| 0.25 | 0.257 | 0.251 | 0.245 | 0.230 | 0.0096 | 0.0095 | 0.0101 | 0.0100 |
| 0.5 | 0.247 | 0.242 | 0.235 | 0.221 | 0.0094 | 0.0095 | 0.0095 | 0.0095 |
| 0.9 | 0.207 | 0.203 | 0.197 | 0.187 | 0.0082 | 0.0082 | 0.0092 | 0.0091 |
| 1.0 | 0.186 | 0.187 | 0.177 | 0.171 | 0.0082 | 0.0078 | 0.0084 | 0.0088 |

R² is highest at epsilon 0.1 and falls on both sides (too sharp: noisy matches; too smooth: composition regresses to the mean). Hit rate prefers sharper plans (epsilon 0.01), so R² and hit rate pull in opposite directions in epsilon, and no balanced config wins both. `figures/step5_r2_vs_entropy.png` shows R² against plan entropy for all repeat-0 configs: OT configs peak around R² 0.26 at 6 to 7 nats, whereas kNN regression reaches 0.275 at 2.7 nats.
Top 14 configs on repeat 0:
| method | structure | alpha | epsilon | tau | R² | hit rate | plan entropy | niche acc (k=4) | s |
|---|---|---|---|---|---|---|---|---|---|
| hier | euclid | 0.1 | 0.1 | 0.05 | 0.262 | 0.0102 | 6.5 | 0.79 | 28 |
| hier | euclid | 0.05 | 0.1 | 0.1 | 0.261 | 0.0103 | 6.4 | 0.79 | 27 |
| hier | euclid | 0.02 | 0.1 | 0.1 | 0.261 | 0.0105 | 6.4 | 0.79 | 40 |
| hier | euclid | 0.1 | 0.1 | 0.1 | 0.261 | 0.0100 | 6.5 | 0.79 | 27 |
| hier | euclid | 0.1 | 0.1 | 0.25 | 0.257 | 0.0096 | 6.6 | 0.79 | 40 |
| hier | euclid | 0.3 | 0.1 | 0.1 | 0.254 | 0.0099 | 6.9 | 0.80 | 31 |
| flat | euclid | 0.02 | 0.1 | 0.1 | 0.251 | 0.0101 | 6.8 | 0.81 | 17 |
| hier | euclid | 0.3 | 0.1 | 0.25 | 0.251 | 0.0095 | 7.0 | 0.80 | 31 |
| flat | euclid | 0.05 | 0.1 | 0.1 | 0.250 | 0.0102 | 6.9 | 0.81 | 15 |
| flat | euclid | 0.1 | 0.1 | 0.05 | 0.249 | 0.0103 | 7.0 | 0.81 | 15 |
| flat | euclid | 0.1 | 0.1 | 0.1 | 0.248 | 0.0101 | 7.0 | 0.81 | 15 |
| hier | euclid | 0.1 | 0.1 | 0.5 | 0.247 | 0.0094 | 6.7 | 0.77 | 33 |
| flat | euclid | 0.1 | 0.1 | 0.25 | 0.245 | 0.0101 | 7.0 | 0.81 | 17 |
| hier | euclid | 0.3 | 0.1 | 0.5 | 0.242 | 0.0095 | 7.1 | 0.79 | 35 |

## 3. Confirmation on the four repeats not used for selection
Four configs chosen on repeat 0 (all epsilon 0.1, Euclidean) were run on repeats 1 to 4:
| method | alpha | epsilon | tau (landmark side) | R² repeat 0 (selection) | R² repeats 1-4 (confirmation) | hit repeat 0 | hit repeats 1-4 | both targets on repeats 1-4? |
|---|---|---|---|---|---|---|---|---|
| hier | 0.1 | 0.1 | 0.1 | 0.261 | 0.239 ± 0.036 | 0.0100 | 0.0100 ± 0.0027 | no |
| hier | 0.1 | 0.1 | 0.25 | 0.257 | 0.237 ± 0.035 | 0.0096 | 0.0099 ± 0.0027 | no |
| hier | 0.3 | 0.1 | 0.1 | 0.254 | 0.221 ± 0.024 | 0.0099 | 0.0095 ± 0.0027 | no |
| hier | 0.3 | 0.1 | 0.25 | 0.251 | 0.219 ± 0.024 | 0.0095 | 0.0095 ± 0.0028 | no |
| flat | 0.1 | 0.1 | 0.1 | 0.248 | 0.228 ± 0.027 | 0.0101 | 0.0098 ± 0.0030 | no |
| flat | 0.1 | 0.1 | 0.25 | 0.245 | 0.229 ± 0.028 | 0.0101 | 0.0098 ± 0.0030 | no |
| flat | 0.3 | 0.1 | 0.1 | 0.233 | 0.205 ± 0.022 | 0.0098 | 0.0094 ± 0.0028 | no |
| flat | 0.3 | 0.1 | 0.25 | 0.230 | 0.206 ± 0.023 | 0.0100 | 0.0093 ± 0.0027 | no |
| kNN regression, same landmarks | | | | 0.275 | 0.255 ± 0.069 | 0.0098 | 0.0092 ± 0.0027 | |

Every finalist exceeds 0.009 in hit rate on repeats 1 to 4, but kNN regression on the same landmarks already scores 0.0092 there, so that target is not a margin over the floor. No finalist reaches R² 0.27 (best 0.239 on repeats 1 to 4; kNN on the landmarks gets 0.255). Paired over the five repeats, hierarchical (alpha 0.1, epsilon 0.1, tau 0.1) minus kNN on the landmarks: R² -0.015 ± 0.029 (OT better in 1 of 5 repeats), hit rate +0.0007 ± 0.0006 (4 of 5), niche accuracy at k = 4 -0.016 ± 0.017, niche macro-F1 -0.020 ± 0.027; flat: R² -0.026 ± 0.039, hit +0.0005 ± 0.0006 (4 of 5), macro-F1 -0.089 ± 0.052 (0 of 5).

## 4. Does the structure term matter?
Ablation on repeat 0 (epsilon 0.1, tau 0.1, Euclidean; alpha = 0.3 and 0.1 are from the screening):
| method | alpha | R² | hit rate | plan entropy |
|---|---|---|---|---|
| flat | 0.02 | 0.251 | 0.0101 | 6.8 |
| flat | 0.05 | 0.250 | 0.0102 | 6.9 |
| flat | 0.1 | 0.248 | 0.0101 | 7.0 |
| flat | 0.3 | 0.233 | 0.0098 | 7.3 |
| hier | 0.02 | 0.261 | 0.0105 | 6.4 |
| hier | 0.05 | 0.261 | 0.0103 | 6.4 |
| hier | 0.1 | 0.261 | 0.0100 | 6.5 |
| hier | 0.3 | 0.254 | 0.0099 | 6.9 |

R² and hit rate are flat or slightly better as alpha goes to 0.02, i.e. toward no structure term. Euclidean versus shortest-path structure (balanced, epsilon 0.1, R² on repeat 0; shortest paths are never better):
```
structure     euclid  spath
method alpha               
flat   0.1     0.177  0.176
       0.3     0.171  0.165
       0.5     0.158  0.148
       0.7     0.127  0.111
       0.9     0.066  0.046
hier   0.1     0.186  0.185
       0.3     0.187  0.179
       0.5     0.179  0.163
       0.7     0.153  0.128
       0.9     0.071  0.042
```
So in this within-section holdout the spatial structure of the landmarks adds nothing beyond expression similarity.

## 5. Runtime and memory per config
Per-solve seconds are in the first table (about 17 to 21 s flat and 30 s hierarchical at epsilon 0.1, 45 to 84 s flat and 37 to 65 s hierarchical at epsilon 0.01, up to 121 s at epsilon 0.001; shortest-path structure costs the same per solve but needs about 4 minutes per repeat to compute the distances). 298 OT solves in total, maximum 121 s per solve. Peak resident memory reached 16.6 GB in the longest single process (it grows with the number of solves in one process; fresh processes peak at 10 to 13 GB). The VM has about 200 GB; I treated the earlier 16 GB limit as a limit for the local machine, which no longer applies, but note the number.

## Not run
Diffusion-distance structure (t = 1, 5, 10 on the radius-50 graph); shortest-path structure with unbalanced transport; tau below 1 on the held-out side; the full 27,000-cell target set; leave-one-patient-out (step 6); a numerical comparison with moscot's `MappingProblem`; repeats 1 to 4 of the expanded balanced screen.

## Notes and caveats
- Selection used repeat 0 and the four confirmation repeats use different tiles of the same section, so the confirmation is not independent across patients; step 6 tests other patients.
- Differences between OT and kNN regression (R² about 0.015 to 0.03, hit rate 0.0005) are small relative to the spread between repeats (sd 0.03 to 0.06 in R², 0.0025 in hit rate).
- Early development runs used a version in which epsilon was not rescaled by alpha; plan sharpness then varied with alpha (mean row entropy 0.3 to 5 nats at the same epsilon), which is why the results above use the convex-cost definition. Those exploratory results are not reported.
- Hit rate and R² are measured on a held-out tile set whose cell mix differs from the landmarks', which is why relaxing the landmark marginal helps; the balanced problem forces every landmark to receive equal mass.


## Addendum (2026-11-05): update with 100-epoch SIMVI and the MLP encoder
With the 100-epoch SIMVI target the shift ceiling is 0.80 / 0.82 (block / random). kNN recovers 60% / 77% of it and OT 44% / 63%; on composition OT is 59% / 73% of the ceiling against kNN 66% / 84%, so OT is below kNN, not equal to it. (The earlier "61%" is the mean of per-repeat fractions, 61% ± 9%; the ratio of mean R² to mean ceiling is 59%, and kNN is 66% by the ratio of means. Fractions in STEP7 and the proposal use the ratio of means throughout.) The structure term still adds nothing (positive control fails; moscot agrees). An MLP encoder reaches 83% / 88% of the shift ceiling. Details: `STEP7_REPORT.md`; figure `figures/ceiling_validation.pdf`.
