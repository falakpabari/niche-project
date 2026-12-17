"""Write numbers_extra.tex and macro_map_extra.txt: patient labels, design constants and dataset counts.

Complements report_numbers.py (which writes numbers.tex). No macro here repeats a name in numbers.tex.
Values are what prints in the text; LaTeX is allowed. Fails loudly when a file or value is missing.
"""
import json
import os
import re
import sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAT = ["SNU18", "SNU21", "SNU25", "SNU33"]
SUF = ["Eighteen", "Twentyone", "Twentyfive", "Thirtythree"]
MACROS, GROUP = {}, {}
DC = "design constant (fixed in the code of niche/ and the notebooks/)"


def path(p):
    q = os.path.join(ROOT, p)
    if not os.path.isfile(q):
        raise FileNotFoundError(q)
    return q


def csv(p, **kw):
    return pd.read_csv(path(p), **kw)


def reg(group, name, value, src):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError("macro name must be letters only: " + name)
    if name in MACROS:
        raise ValueError("duplicate macro " + name)
    MACROS[name] = (str(value), src)
    GROUP[name] = group


def const(name, value, where, group="design constants"):
    reg(group, name, value, "%s :: %s" % (DC, where))


def I(x):
    return "{:,}".format(int(round(float(x))))


def N(x):
    return "%d" % int(round(float(x)))


# ---- 1. patient and section labels
cp = csv("results/scrna_counterpart.csv")
assert list(cp["patient"]) == PAT, list(cp["patient"])
for s, p in zip(SUF, PAT):
    reg("labels", "patient" + s, p, "results/scrna_counterpart.csv :: patient column, in the order of report_numbers.py PAT")
cfg = yaml.safe_load(open(path("config.yaml")))
secs = cfg["data"]["sections"]
CFG = "config.yaml :: "
for key, name in [("S1", "One"), ("S2", "Two"), ("S5", "Five"), ("S34", "Thirtyfour")]:
    if key not in secs:
        raise KeyError(key)
    assert secs[key]["patient"] == "SNU25", key
    reg("labels", "section%sLabel" % name, secs[key]["sample"], CFG + "data.sections.%s.sample (section of SNU25)" % key)

# ---- 2. design constants
diag = csv("results/predictability_diagnostic.csv").set_index("dataset")
reg("design constants", "nTypes", N(diag.loc["GBM (Xenium)", "n_types"]), "results/predictability_diagnostic.csv :: n_types of GBM (Xenium)")
reg("design constants", "edgeCapUm", N(cfg["graph"]["long_edge_um"]), CFG + "graph.long_edge_um (= delaunay_50 default setting)")
const("ringInnerUm", 50, "niche/context.py rings(), r_in=50, r_mid=100, r_out=200; the code uses an annulus within 100 um plus a ring 100-200 um, the text says 50 to 100")
const("ringMidUm", 100, "niche/context.py rings(), r_mid=100")
const("ringOuterUm", 200, "niche/context.py rings(), r_out=200")
h = cfg["step4"]["holdout"]
reg("design constants", "gridSize", N(h["grid"]), CFG + "step4.holdout.grid")
reg("design constants", "holdoutPercent", N(100 * h["fraction"]), CFG + "step4.holdout.fraction x 100")
reg("design constants", "nRepeats", N(h["repeats"]), CFG + "step4.holdout.repeats")
const("hiddenOne", 256, "niche/model.py make_head, first hidden layer")
const("hiddenTwo", 128, "niche/model.py make_head, second hidden layer")
const("dropoutRate", "0.1", "niche/model.py make_head, nn.Dropout(0.1)")
const("learningRate", r"\ensuremath{5\times10^{-4}}", "niche/model.py train_dm, lr=5e-4")
const("weightDecay", r"\ensuremath{10^{-4}}", "niche/model.py train_dm, weight_decay=1e-4")
const("batchSize", 128, "niche/model.py train_dm, rng.choice(fit, 128)")
const("flagPercentile", 10, "notebooks/06_context.ipynb, np.percentile(own_v0, 10) on validation cells")
const("simDraws", 500, "notebooks/09_assumption_checks.ipynb, nsim = 500")
lc = csv("results/learning_curve.csv")
sizes = sorted(set(lc["n"]))
GRID = [(50, "Fifty"), (200, "TwoHundred"), (1000, "Thousand"), (5000, "FiveThousand"), (20000, "TwentyThousand")]
for n, w in GRID:
    if n not in sizes:
        raise ValueError("learning-curve size %d not in CSV: %s" % (n, sizes))
    reg("design constants", "trainSize" + w, N(n), "results/learning_curve.csv :: values of column n")
const("calibrationCells", 200, "notebooks/04_paired_cells.ipynb, calibrated_200_paired (n_paired=200)")
const("surveyPercentTen", 10, "notebooks/06_context.ipynb, RATES = [1.0, 0.10, 0.03, 0.01]")
const("surveyPercentThree", 3, "notebooks/06_context.ipynb, RATES")
const("surveyPercentOne", 1, "notebooks/06_context.ipynb, RATES")
const("kNeighborsFifteen", 15, "niche/graph.py knn_adjacency, k=15")
const("kNeighborsFifty", 50, "notebooks/07_population_graph.ipynb (neighbor-mean variant, k = 50)")
gs = json.load(open(path("results/gene_sets.json")))
reg("design constants", "stateGeneCount", N(len(gs["state63"])), "results/gene_sets.json :: length of state63")
pred = open(path("docs/PREREGISTRATION_SEAAD.md")).read()
m = re.search(r"within (\d+) points", pred)
if not m:
    raise ValueError("threshold line not found in PREREGISTRATION_SEAAD.md")
reg("design constants", "preregLossPoints", m.group(1), "docs/PREREGISTRATION_SEAAD.md :: 'Holds' threshold line (within N points)")
const("logScale", r"\ensuremath{10^{4}}", "niche/data.py, normalize_total(target_sum=1e4), counts per 10,000 before log1p")
tm = json.load(open(path("results/dm_baseline_time.json")))
reg("design constants", "fitSeconds", N(tm["dm_train_seconds_fold0"]), "results/dm_baseline_time.json :: dm_train_seconds_fold0, rounded")
const("nSplits", 20, "niche/ceiling.py split-half ceiling, nsplit: int = 20")

# ---- 3. dataset table
D = "datasets"
reg(D, "gbmPatients", N(len({v["patient"] for v in secs.values()})), CFG + "distinct patient over data.sections")
reg(D, "gbmSections", N(len(secs)), CFG + "number of data.sections")
ns = csv("results/nsclc_section_info.csv")
reg(D, "lungSections", N(len(ns)), "results/nsclc_section_info.csv :: row count")
reg(D, "lungFocalCells", I(ns["n_focal"].sum()), "results/nsclc_section_info.csv :: sum n_focal")
bs = csv("results/brain_section_info.csv")
reg(D, "brainAnimals", N(bs["animal"].nunique()), "results/brain_section_info.csv :: distinct animal")
reg(D, "brainSections", N(len(bs)), "results/brain_section_info.csv :: row count")
reg(D, "brainFocalCells", I(bs["n_focal"].sum()), "results/brain_section_info.csv :: sum n_focal")
br = csv("results/breast_section_info.csv")
reg(D, "breastSections", N(len(br)), "results/breast_section_info.csv :: row count")
reg(D, "breastFocalCells", I(br["n_focal"].sum()), "results/breast_section_info.csv :: sum n_focal")


def nb_out(p):
    nb = json.load(open(path(p)))
    return " ".join("".join(o["text"]) if isinstance(o.get("text"), list) else str(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))


bo = nb_out("notebooks/08_external_datasets.ipynb")
a = re.search(r"scFFPE cells \(>= 2,000 UMI\): (\d+)", bo)
b = re.search(r"scFFPE myeloid cells selected .*?: (\d+);", bo)
if not (a and b):
    raise ValueError("scFFPE counts not found in 08_external_datasets.ipynb output")
reg(D, "breastScffpeCells", I(a.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'scFFPE cells (>= 2,000 UMI)' (barcodes with at least 2,000 UMIs; no CSV holds it)")
reg(D, "breastScffpeMyeloid", I(b.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'scFFPE myeloid cells selected' (label transfer, at least 60% myeloid neighbors; no CSV holds it)")
so = nb_out("notebooks/08_external_datasets.ipynb")
g = re.search(r"cells \d+ genes (\d+) types \[[^\]]*\] \| unlabelled", so)  # the SEA-AD line; the merged notebook also prints the mouse-brain line
if not g:
    raise ValueError("SEA-AD gene count not found in 08_external_datasets.ipynb output")
reg(D, "seaadGenes", N(g.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'cells ... genes ... types' of the SEA-AD section (no CSV holds it)")

# ---- write
# totals over the four patients, from the macros that report_numbers.py wrote
_nums = {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(os.path.join(HERE, "numbers.tex")).read())}
for _name, _stem in (("gbmFocalCells", "myeloidCells"), ("gbmScrnaCells", "scrnaCells")):
    _tot = sum(int(_nums[_stem + s].replace(",", "")) for s in ("Eighteen", "Twentyone", "Twentyfive", "Thirtythree"))
    reg(D, _name, "{:,}".format(_tot), "sum of \\%sEighteen..Thirtythree in numbers.tex (results/delaunay_checks.csv; results/scrna_counterpart.csv)" % _stem)

# derived gaps used in the Discussion
_loss = float(_nums["seaadLayerLoss"]); _thr = float(MACROS["preregLossPoints"][0])
reg(D, "seaadLayerOverThreshold", "{:.1f}".format(_loss - _thr), "seaadLayerLoss minus preregLossPoints (results/seaad_layers_per_donor.csv; PREREGISTRATION_SEAAD.md)")
for _s, _n in (("Twentyone", "SNU21"), ("Thirtythree", "SNU33")):
    reg(D, "popGainLopo" + _s, str(int(_nums["neighborMeanFifty" + _s]) - int(_nums["dmLopo" + _s])), "neighborMeanFifty%s minus dmLopo%s (results/population_context_lopo_table.csv; results/context_summary.csv)" % (_s, _s))

reg(D, "seaadLayerDonorsWithin", str(int(_nums["seaadDonors"]) - int(_nums["seaadLayerDonorsOverFifteen"])), "seaadDonors minus seaadLayerDonorsOverFifteen (results/seaad_layers_per_donor.csv)")
_fl = csv("results/flow_vs_mlp.csv")
_fl = _fl[(_fl["regime"] == "block") & (_fl["n"].astype(str) == "all")]
reg(D, "flowBlockAll", str(int(round(100 * _fl["flow_fraction"].mean()))), "results/flow_vs_mlp.csv :: normalizing flow on compositions, block holdout, all cells, mean flow_fraction x 100")

with open(os.path.join(HERE, "numbers.tex")) as f:
    existing = set(re.findall(r"\\newcommand\{\\(\w+)\}", f.read()))
clash = sorted(set(MACROS) & existing)
if clash:
    sys.exit("names already in numbers.tex: %s" % clash)
names = sorted(MACROS)
with open(os.path.join(HERE, "numbers_extra.tex"), "w") as f:
    f.write("% generated by report_numbers_extra.py; do not edit\n")
    for n in names:
        f.write("\\newcommand{\\%s}{%s}\n" % (n, MACROS[n][0]))
with open(os.path.join(HERE, "macro_map_extra.txt"), "w") as f:
    for n in names:
        f.write("\\%s = %s | %s\n" % (n, MACROS[n][0], MACROS[n][1]))
print("%d extra macros written" % len(MACROS))
for g_ in sorted(set(GROUP.values())):
    print("  %s: %d" % (g_, sum(1 for n in GROUP if GROUP[n] == g_)))
print("sources that are only a design constant:")
for n in names:
    if MACROS[n][1].startswith(DC):
        print("  \\%s" % n)
