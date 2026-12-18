"""Extra runs on SNU21 (items 1 and 2), same setup as 15_f_items.py (ridge alpha 1.0, lowfrac controls, block holdout 5x5 tiles 20 percent,
repeats 0..4 x seeds 0,1,2, contrast score = contrast r / split-half ceiling of the same metric on the same held-out cells, models a additive,
b +squares, c +squares+pairs; gene sets 63 / 285; fold value = mean over seeds, spread = sd over the 5 folds).
Item 1: nuclear-only vs depth-matched whole-cell vs full whole-cell counts (4480 procedure: whole-cell counts thinned per cell by a multivariate
hypergeometric draw, rng seed 0, to that cell's nuclear transcript total; log2 CPM computed AFTER thinning/selection, over the 347 genes shared with the 4480 counts).
Item 2: per-gene held-out R2 gain of c over b on the full 348 panel (R2 vs held-cell mean, per gene, per fold, 348 genes, mean over seeds then folds).
Usage: python scripts/16_extra_runs.py [--items 1,2] [--counts PATH to snu21_myeloid_counts.npz] [--meta PATH xenium_meta.csv] [--genes PATH genes.txt]"""
import os, sys, argparse, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
from spatialkit.holdout import holdout_block
ap = argparse.ArgumentParser(); ap.add_argument("--items", default="1,2"); ap.add_argument("--counts", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--genes", required=True)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--cellchat-dir", default=None, help="dir with interaction.csv and complex.csv exported from CellChatDB.human.rda (item 3)"); args = ap.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]; NREP = 5; MIN_HELD = 30; NT = ("myeloid", "microglia"); DESIGNS = ["a_additive", "b_squares", "c_squares_pairs"]; ALPHA = 1.0; CTRL = "lowfrac"; P = "SNU21"
OUT = HERE / "results/final"; FIG = HERE / "figures"; OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True); T0 = time.time()
INPUT = Path(os.environ.get("SPATIAL_INPUT", HERE / "data/spatial_input_myeloid.h5ad"))
if not INPUT.exists(): INPUT = HERE / "work/spatial_input_myeloid.h5ad"
A_full_genes = None
A_all = ad.read_h5ad(INPUT); A_all = A_all[(A_all.obs.patient.astype(str) == P).values].copy()   # SNU21 only; holdouts are drawn per patient section so this is equivalent
genes = np.array(A_all.var_names); types = list(A_all.uns["neighbor_types"]); nm = [i for i, t in enumerate(types) if t not in NT]
g63 = pd.read_csv(HERE / "results/spatial_input/myeloid_state_63_genes.csv")["gene"].tolist(); g285 = pd.read_csv(HERE / "results/spatial_input/spillover_full_285_genes.csv")["gene"].tolist()
keepmask = (A_all.obs[f"pert_{CTRL}"] != "drop").values; A = A_all[keepmask]; lab = A.obs[f"pert_{CTRL}"].astype(str).values
F = A.obsm["neighbor_fractions"][:, nm]; sec = A_all.obs["section"].astype(str).values; xy = A_all.obsm["spatial"]
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
def products(F): n = F.shape[1]; return np.stack([F[:, i] * F[:, j] for i in range(n) for j in range(i + 1, n)], 1)
def design(F, name): return F if name == "a_additive" else np.c_[F, F ** 2] if name == "b_squares" else np.c_[F, F ** 2, products(F)]
def effects(Y, lab, labels): c = Y[lab == "NTC"].mean(0); return np.stack([Y[lab == l].mean(0) - c for l in labels])
def flat_r(a, b): a = a.ravel(); b = b.ravel(); ok = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[ok], b[ok])[0, 1]) if a[ok].std() > 1e-12 and b[ok].std() > 1e-12 else float("nan")
def cen(E): return E - E.mean(0, keepdims=True)
def ceilings(Yh, labh, labels, rng, gsel, n=20):
    rp = {g: [] for g in gsel}; rc = {g: [] for g in gsel}
    for _ in range(n):
        half = rng.random(len(labh)) < 0.5; E1 = effects(Yh[half], labh[half], labels); E2 = effects(Yh[~half], labh[~half], labels)
        for g, m in gsel.items(): rp[g].append(flat_r(E1[:, m], E2[:, m])); rc[g].append(flat_r(cen(E1[:, m]), cen(E2[:, m])))
    sb = lambda v: 2 * np.mean(v) / (1 + np.mean(v)); return {g: (sb(rc[g]), sb(rp[g])) for g in gsel}
def folds():  # (rep, seed, train, held) over kept cells, exactly as 15_f_items.py (single patient)
    for seed in SEEDS:
        for rep in range(NREP):
            held_all = holdout_block(xy, rep, grid=5, fraction=0.2, seed=seed)  # one section (SNU21)
            assert len(set(sec)) == 1
            held = held_all[keepmask]; yield rep, seed, ~held, held

if "1" in args.items:
    m = pd.read_csv(args.meta); cg = open(args.genes).read().split(); z = np.load(args.counts); ALL, NUC = z["all"].astype(np.float64), z["nuc"].astype(np.float64)
    cid = pd.Index(m.cell_id.astype(str)); r = cid.get_indexer(A_all.obs["cell_id"].astype(str).values); gi = pd.Index(cg).get_indexer(genes)
    print(f"cells: Sherlock SNU21 {A_all.n_obs}, in 4480 meta {int((r >= 0).sum())}, 4480 meta {len(m)}; genes: Sherlock {len(genes)}, matched {int((gi >= 0).sum())}, missing {list(genes[gi < 0])}", flush=True)
    assert (r >= 0).all(); gsel = np.where(gi >= 0)[0]; cols = gi[gsel]; gn = genes[gsel]
    ALL = ALL[r][:, cols]; NUC = NUC[r][:, cols]; Xs = A_all.X; Xs = Xs.toarray() if hasattr(Xs, "toarray") else np.asarray(Xs)
    print("whole-cell counts equal Sherlock input on matched genes:", float((Xs[:, gsel] == ALL).mean()), flush=True)
    n_nuc = NUC.sum(1); rng = np.random.default_rng(0); THIN = np.stack([rng.multivariate_hypergeometric(a.astype(np.int64), int(k)) for a, k in zip(ALL, n_nuc)]).astype(np.float64); assert np.allclose(THIN.sum(1), n_nuc)
    print(f"median counts/cell whole {np.median(ALL.sum(1)):.0f} nuclear {np.median(n_nuc):.0f}; cells with 0 nuclear counts {int((n_nuc == 0).sum())}", flush=True)
    MATS = {"nuclear": NUC, "wholecell_depthmatched": THIN, "wholecell_full": ALL}; GS = {"my63": np.isin(gn, g63), "non285": np.isin(gn, g285)}; print("gene set sizes in the matched 347:", {k: int(v.sum()) for k, v in GS.items()}, flush=True)
    rows = []
    for mn, M in MATS.items():
        Yall = lcpm(M)[keepmask]
        for rep, seed, train, held in folds():
            labh = lab[held]; nh = pd.Series(labh).value_counts(); keep = [l for l in nh.index if l != "NTC" and nh[l] >= MIN_HELD]
            Yh = Yall[held]; Eo = effects(Yh, labh, keep); cl = ceilings(Yh, labh, keep, np.random.default_rng(rep + 1000 * seed), GS)
            for dn in DESIGNS:
                X = design(F, dn); Pm = Ridge(alpha=ALPHA).fit(X[train], Yall[train]).predict(X[held]); Ep = effects(Pm, labh, keep)
                for g, mk in GS.items():
                    rc = flat_r(cen(Ep[:, mk]), cen(Eo[:, mk])); rp = flat_r(Ep[:, mk], Eo[:, mk]); cc, cp = cl[g]
                    rows.append(dict(matrix=mn, gene_set=g, design=dn, fold=rep, seed=seed, r_contrast=rc, ceiling_contrast=cc, frac_contrast=rc / cc, r_pooled=rp, ceiling_pooled=cp, frac_pooled=rp / cp))
        print(f"[{time.time() - T0:.0f}s] item 1 {mn} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(HERE / "work/f_nuclear_raw.csv", index=False)
    W = R.groupby(["matrix", "gene_set", "design", "fold"])[["frac_contrast", "frac_pooled", "r_contrast", "ceiling_contrast"]].mean().reset_index()
    out = []
    for (mn, g), d in W.groupby(["matrix", "gene_set"]):
        P_ = {dn: d[d.design == dn].sort_values("fold") for dn in DESIGNS}
        for dn, lo in [("a_additive", None), ("b_squares", "a_additive"), ("c_squares_pairs", "b_squares")]:
            v = P_[dn].frac_contrast.values; gv = v - P_[lo].frac_contrast.values if lo else np.full(len(v), np.nan)
            out.append(dict(gene_set=g, matrix=mn, model=dn, fraction_of_ceiling_mean=v.mean(), fraction_of_ceiling_sd=v.std(ddof=1), pairwise_gain_definition=("none" if not lo else f"{dn} minus {lo}"),
                            pairwise_gain_mean=np.nanmean(gv) if lo else np.nan, pairwise_gain_sd=gv.std(ddof=1) if lo else np.nan, n_folds_positive=int((gv > 0).sum()) if lo else np.nan, n_folds=len(v),
                            r_contrast_mean=P_[dn].r_contrast.mean(), ceiling_contrast_mean=P_[dn].ceiling_contrast.mean(), fraction_pooled_mean=d[d.design == dn].frac_pooled.mean()))
    pd.DataFrame(out).sort_values(["gene_set", "matrix", "model"]).to_csv(OUT / "f_nuclear.csv", index=False); print(pd.DataFrame(out).round(4).to_string(), flush=True)

if "2" in args.items:
    Xs = A.X; Y = lcpm(Xs.toarray().astype(np.float64) if hasattr(Xs, "toarray") else np.asarray(Xs, np.float64)); dl = []
    def r2g(Yh, Pm): sst = ((Yh - Yh.mean(0)) ** 2).sum(0); return 1 - ((Yh - Pm) ** 2).sum(0) / np.maximum(sst, 1e-12)
    byrep = {rep: [] for rep in range(NREP)}
    for rep, seed, train, held in folds():
        r = {}
        for dn in ["b_squares", "c_squares_pairs"]: X = design(F, dn); r[dn] = r2g(Y[held], Ridge(alpha=ALPHA).fit(X[train], Y[train]).predict(X[held]))
        byrep[rep].append(np.c_[r["b_squares"], r["c_squares_pairs"]])
    Rr = np.stack([np.mean(byrep[rep], 0) for rep in range(NREP)])   # fold x gene x (b, c)
    D = Rr[:, :, 1] - Rr[:, :, 0]; df = pd.DataFrame(dict(gene=genes, delta_r2_mean=D.mean(0), delta_r2_sd=D.std(0, ddof=1), r2_squares_mean=Rr[:, :, 0].mean(0), r2_squares_pairs_mean=Rr[:, :, 1].mean(0), n_folds_positive=(D > 0).sum(0), in_63=np.isin(genes, g63)))
    df = df.sort_values("delta_r2_mean", ascending=False).reset_index(drop=True); df["rank"] = np.arange(1, len(df) + 1); df.to_csv(OUT / "interaction_genes.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = df.head(15)[::-1]; fig, ax = plt.subplots(figsize=(7, 5)); c = np.where(t.in_63, "#0072B2", "#E69F00")
    ax.barh(t.gene, t.delta_r2_mean, xerr=t.delta_r2_sd, color=c, capsize=2, ecolor="k")
    ax.set_xlabel("held-out R$^2$ (+squares+pairs) minus R$^2$ (+squares)\nmean +- sd over 5 folds"); ax.axvline(0, color="k", lw=0.8)
    from matplotlib.patches import Patch; ax.legend(handles=[Patch(color="#0072B2", label="in 63 myeloid-state set"), Patch(color="#E69F00", label="not in 63 set")], loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "interaction_genes.png", dpi=150); plt.close(fig)
    print(df.head(15).round(5).to_string(), "\ntop15 in 63:", int(df.head(15).in_63.sum()), "| total in 63", int(df.in_63.sum()), "| genes with mean delta>0", int((df.delta_r2_mean > 0).sum()), flush=True)

if "3" in args.items:
    D = Path(args.cellchat_dir); inter = pd.read_csv(D / "interaction.csv", index_col=0); cx = pd.read_csv(D / "complex.csv", index_col=0).fillna("")
    subs = {str(k): [str(x) for x in r if str(x) != ""] for k, r in cx.iterrows()}; units = lambda n: subs.get(str(n), [str(n)])
    panel = set(genes) | {"CEACAM8"}; panel = set(pd.read_csv(HERE / "results/eda/myeloid_detection_fraction_per_gene.csv", index_col=0).index) if (HERE / "results/eda/myeloid_detection_fraction_per_gene.csv").exists() else set(genes)
    my = set(g63); recs = []
    for name, r in inter.iterrows():
        lu, ru = units(r["ligand"]), units(r["receptor"])
        if all(g in panel for g in lu) and all(g in panel for g in ru):
            recs.append(dict(interaction=name, ligand=r["ligand"], receptor=r["receptor"], ligand_genes="+".join(lu), receptor_genes="+".join(ru), annotation=r["annotation"], pathway=r["pathway_name"],
                             ligand_in_63=any(g in my for g in lu), receptor_in_63=any(g in my for g in ru), involves_myeloid_gene=any(g in my for g in lu + ru)))
    L = pd.DataFrame(recs); L.to_csv(OUT / "lr_pairs.csv", index=False)
    print("interactions in DB", len(inter), "complete pairs", len(L), "involving 63 myeloid-state gene", int(L.involves_myeloid_gene.sum()), "unique ligand genes", len({g for x in L.ligand_genes for g in x.split("+")}), "unique receptor genes", len({g for x in L.receptor_genes for g in x.split("+")}), "version values", inter["version"].unique()[:5] if "version" in inter else None)
print("DONE", time.time() - T0)
