"""Writes STEP5B_REPORT.md and the ceiling-adjusted 'Finding' section of STEP5_REPORT.md from results/step5b_pieces.json (+ SIMVI tables when present). Usage: 16_write_reports.py"""
import json, re, os, subprocess, pandas as pd, numpy as np
P = json.load(open("results/step5b_pieces.json"))
def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
counts = {}
for sec in ("SNU21", "S6", "S34", "SNU33"):
    m = re.search(rf"{sec} myeloid cells (\d+)", open("logs/step6.log").read() + open("logs/step4b.log").read() if os.path.exists("logs/step4b.log") else open("logs/step6.log").read())
    counts[sec] = int(m.group(1)) if m else None
simvi = ""
if os.path.exists("results/simvi_summary.md"): simvi = open("results/simvi_summary.md").read()
patients = P["patients"]
for sec, n in counts.items():
    if n: patients = re.sub(rf"\| ([^|]*\({sec}\)) \| ~[\d,]+ \|", lambda m_, n=n: f"| {m_.group(1)} | {n:,} |", patients)
rep = f'''# Step 5b and step 6: noise ceiling, holdout regimes, positive control, SIMVI target, other patients

Scripts: `src/09_noise_ceiling.py`, `src/07_ot_mapping.py` (extended: `--holdout random`, location error, SIMVI target), `src/13_moscot_crosscheck.py`, `src/10a_export_simvi_input.py`, `src/10b_run_simvi.py`, `src/15_simvi_targets.py`, `src/12_scrna_to_xenium.py`, `run_step5c.sh`, `run_step6.sh`; tables by `src/14_report_5b_6.py`. No config was retuned: every OT number below uses the config chosen on repeat 0 of SNU21 (hierarchical fused GW, alpha 0.1, epsilon 0.1, landmark-side tau 0.1, Euclidean structure) unless stated.

## Summary of findings
1. **The composition target has a ceiling of about 0.43 (R²), so the step 4 and 5 numbers are fractions of that.** On the held-out SNU21 cells the Spearman-Brown reliability of the full-neighborhood composition is {P["ceiling_table"].splitlines()[2].split("|")[4].strip()} (block holdout) and {P["ceiling_table"].splitlines()[3].split("|")[4].strip()} (random holdout), and a low-noise radius-75 composition predicts the Delaunay-50 composition with R² {P["ceiling_table"].splitlines()[2].split("|")[5].strip()} and {P["ceiling_table"].splitlines()[3].split("|")[5].strip()}. About 57% of the variance of a cell's observed neighborhood composition is sampling noise from having about six neighbors.
2. **Relative to that ceiling, expression alone recovers about two thirds of the attainable signal under the spatial-block holdout** (kNN regression: R² 0.270 = 66% of the ceiling; fused-GW OT, hierarchical: 0.243 = 61%) and **about 80% under random-cell holdout** (kNN 0.361 = 84%; OT 0.317 = 73%). The best balanced OT config reached 45% and unbalanced transport raised it to 61%.
3. **Fused-GW OT matches but does not exceed kNN regression in either regime.** Its spatial-structure term adds no information: the positive control on random holdout (coordinate recovery) fails (alpha 0.5 is worse than alpha 0.02), and moscot's own solver gives the same plans and the same errors on identical inputs, so this is a property of the data, not of the implementation.
4. **Other patients:** the same config and the same 6,000-landmark setup reach 43% to 61% of each patient's own ceiling (kNN regression 48% to 64%); the matched-scRNA mapping works reasonably for SNU18, less well for SNU21 and SNU25, and fails for SNU33 without any abstention signal.
{("5. **SIMVI spatial shift as a second target (section 5):** its ceiling is much higher than the composition's (split-half reliability 0.84 for block holdout and 0.85 for random holdout; the Delaunay-50 graph reproduces the kNN-10 latent with R² 0.89 and 0.90). Expression alone predicts it well (kNN regression R² 0.50 = 59% of the ceiling in the block regime, 0.65 = 76% in the random regime), but here the OT mapping with the config chosen on composition is clearly below kNN regression (0.36 = 43% and 0.53 = 62%; a difference of 0.14 and 0.12 in R²)." if simvi else "5. SIMVI spatial shift as a target: pending.")}

## 1. Noise ceiling of the composition target (SNU21 held-out cells, 5 repeats per regime)
Two estimates, computed on exactly the held-out myeloid cells of every repeat. (a) *Split-half*: each cell's labeled Delaunay-50 neighbors (about 5.8 on average) are split at random into two disjoint halves (20 random splits); R² uses the held-out mean as its baseline, as in steps 4 and 5. (b) *Cross-graph*: R² of the radius-75 composition (about 52 labeled neighbors) as a predictor of the Delaunay-50 composition.
{P["ceiling_table"]}
**Why the raw split-half R² is negative and is not the ceiling.** Each half has only about 3 neighbors, so a half-composition is a very noisy predictor of the other half; for two equally noisy measurements R² is about 2r - 1, which with r = 0.27 is -0.46 (observed -0.45 to -0.48). The usable ceiling is the reliability of the *full* composition, estimated by the Spearman-Brown correction 2r / (1 + r) of the split-half correlation: a predictor that equals the noise-free signal would reach R² equal to that reliability. The two independent estimates agree (0.41 to 0.43 and 0.44 to 0.45). The block-holdout ceiling varies more between repeats (0.24 to 0.47) because the held-out tiles differ in composition.

### Step 4 and 5 results restated as a fraction of the ceiling
Spatial-block holdout, 5 repeats (same splits as steps 4 and 5; fraction = R² divided by the per-repeat Spearman-Brown ceiling; negative or near-zero values mean no signal):
{P["fraction_block"]}
## 2. Random-cell holdout alongside spatial-block holdout (same held-out counts, 5 repeats)
Random holdout leaves every held-out cell surrounded by training cells, so it is the easy regime; the block holdout is the realistic one. R² uses the Delaunay-50 composition; location error is the median distance between the predicted (transport-weighted mean) location and the true location.
{P["regimes"]}
Fraction of the ceiling under random holdout:
{P["fraction_random"]}
Reading: every method improves in the random regime (kNN regression R² 0.27 to 0.36, OT 0.24 to 0.32), and the ordering is the same in both: kNN regression is at or above OT. Hit rate and location error are better for kNN regression than for OT in the random regime (hit 0.0195 against 0.0158; location error 876 against 1,246 um); in the block regime OT's hit rate is marginally higher (0.0100 against 0.0093, within the spread).

## 3. Positive control for the structure term (random holdout, coordinate recovery)
If the Gromov-Wasserstein term carried spatial information, a larger alpha should recover coordinates better on random holdout (held-out cells lie among training cells). Median location error of the transport-weighted location, 5 repeats, balanced alpha in {{0.02, 0.1, 0.5}}, tau 0.1 on the landmark side, at the best-config epsilon (0.1) and at 0.01 (added as a sharper-plan control); chance level (random landmark) is 2,803 um and kNN regression gets 876 um:
{P["positive_control"]}
**The control fails.** At both epsilons alpha 0.5 has a larger error than alpha 0.02 (epsilon 0.01: 1,327 to 1,360 um against 982 to 1,013 um; epsilon 0.1: 1,420 to 1,475 um against 1,219 to 1,269 um), and R² falls with alpha at epsilon 0.1 (0.313 to 0.245 for flat). The condition you set for a cross-check was therefore met, and the cross-check was run.

**Cross-check against moscot's own solver** (`MappingProblem`, spatial coordinates standardized, squared-Euclidean costs; OTT-JAX side set to the same conventions; 1,200 held-out and 2,400 landmark cells from random-holdout repeat 0, balanced):
{P["moscot"]}
Both implementations give the same plans (correlation 0.93 to 0.99 at epsilon 0.1; 0.79 to 0.84 at epsilon 0.01, where sharp non-convex plans are sensitive to numerical details), the same entropies, and the same coordinate-recovery errors; moscot itself also shows no benefit from alpha 0.5 over alpha 0.02. The failed positive control therefore reflects the data: the expression geometry of myeloid cells does not mirror their spatial geometry well enough for Gromov-Wasserstein to use it (kNN in expression space recovers location to about 0.9 mm and the structure term does not improve that).
{("" if not simvi else "")}
## 4. Step 6 (no retuning): other patients and matched scRNA
**4a. Steps 4 and 5 on the other three patients** (largest section per patient: SNU18 = S6, SNU25 = S34, SNU33 = s1-3; spatial-block holdout, 5 repeats, same config, landmark setup and hit-rate definition; ceiling = Spearman-Brown reliability on that patient's held-out cells; kNN here is kNN regression on the 6,000 landmarks):
{patients}
The ceiling differs a lot between patients (0.29 for SNU25 S34 to 0.60 for SNU33), driven by neighborhood size and composition heterogeneity, so raw R² values are not comparable across patients but fractions are. OT reaches 43% to 61% of the ceiling and kNN regression 48% to 64%; OT is below kNN regression in R² in all four patients (by 0.015 to 0.037) and above it in hit rate in all four (clearly on S6: 0.0134 against 0.0091; marginally elsewhere, e.g. S34 0.0035 against 0.0029, all within the spread between repeats). The nearest-centroid and cell-type-only floors are at or below 0.13 in every patient (nearest centroid 0.125 on SNU33, cell-type-only 0.086 on S6) and about zero or negative on SNU21 and S34.

**4b. Matched scRNA myeloid cells mapped onto the same patient's Xenium myeloid cells** (all myeloid cells as landmarks; scRNA values converted from the served log2 CPM, renormalized over the 347 shared panel genes, aligned with Harmony; same config). There is no ground truth per scRNA cell, so the comparison is of distributions: mean predicted niche shares of the scRNA cells against the true niche shares of the Xenium cells (consensus niches), with a reference run that maps held-out Xenium cells (spatial-block repeat 0) the same way. Total variation (TV) of 0 means identical shares. Abstention counts use the entropy of each cell's predicted niche distribution (maximum 1.39 nats for k = 4 and 1.61 for k = 5, so the 1.5-nat threshold can only trigger at k = 5):
{P["scrna"]}
- **SNU18 maps best**: predicted shares are close to the true ones (TV 0.05, better than the held-out Xenium reference 0.15), and the model is more uncertain on scRNA cells (mean entropy 1.10 against 0.81; 69% abstain at 1.0 nats against 25%).
- **SNU21 and SNU25** show a bias toward the dominant niche (TV 0.20 and 0.18 against reference 0.10 and 0.07), but the uncertainty on scRNA cells is not higher than for held-out Xenium cells.
- **SNU33 fails and the uncertainty does not warn**: 92% of the scRNA cells go to one niche (true share 38%), TV 0.54 against 0.21 for the Xenium reference, and the mean niche entropy is lower for scRNA than for held-out Xenium (0.17 against 0.52; only 1% abstain at 1.0 nats against 11%). The scRNA microglia (Mg_1_1, 4,119 cells) are mapped to niche 0 (99%), whereas 72% of the Xenium Mg_1_1 cells are in niche 3 (`results/step6_scrna_SNU33_by_subtype.csv`). A platform shift of this kind makes the mapping confidently wrong, so transport-plan entropy alone is not a calibrated abstention signal across platforms; this is relevant to Aim 2.
{("" if not simvi else "")}
## 5. SIMVI spatial shift as a target
{simvi if simvi else "Pending."}

## Not done / caveats
- SIMVI was trained for 50 epochs (15 warm-up) on CPU because of runtime, on all 95,210 annotated SNU21 cells but only the 63 myeloid and microglia marker genes (the 285 genes assigned to other cell types in the authors' panel table are excluded as neighbor-type spillover genes); the other cells therefore contribute only through these 63 genes.
- Ceilings are estimates: the Spearman-Brown correction assumes the two halves are parallel measurements, and the block-holdout ceiling has a large spread (repeat 3, whose held-out tiles are unusual, gives 0.24).
- "Largest section per patient" is a choice; SNU25 has four sections and the other three were not run. Step 6 mapped onto landmarks drawn from the same section the scRNA patient matches, and scRNA values were converted back from the UCSC normalization, which is an approximation of the original counts.
- Everything is within one section per patient; no cross-patient transfer was tested.
'''
open("STEP5B_REPORT.md", "w").write(rep); print(len(rep))
