"""Builds STEP5_REPORT.md and figures from results/step5_ot_*.csv and results/step4_baselines_*.csv. Usage: 08_step5_report.py <main.csv> <tau.csv> <step4.csv>"""
import sys, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
main, taucsv, s4csv = sys.argv[1:4]
M = pd.read_csv(main); M["tau"] = M["tau"].fillna(1.0) if "tau" in M else 1.0; T = pd.read_csv(taucsv); S4 = pd.read_csv(s4csv)
A = pd.concat([M, T]).drop_duplicates(subset=["repeat", "method", "alpha", "epsilon", "structure", "tau", "graph", "k", "metric"])
def wide(d):
    d = d[((d.metric == "r2") & (d.graph == "delaunay_50")) | (d.metric.isin(["neighbor_hit_rate", "neighbor_hit_rate_argmax", "row_entropy_mean", "seconds", "converged", "peak_rss_gb"])) | ((d.metric.isin(["niche_accuracy", "niche_macro_f1"])) & (d.k == 4))]
    d = d.assign(m=d.metric.where(~d.metric.isin(["niche_accuracy", "niche_macro_f1"]), d.metric + "_k4"))
    return d.pivot_table(index=["repeat", "method", "structure", "alpha", "epsilon", "tau"], columns="m", values="value").reset_index()
W = wide(A); OT = W[W.method.isin(["hier", "flat"])]
def ms(x, p=3): return f"{x.mean():.{p}f} ± {x.std():.{p}f}"
tg = dict(r2=0.27, hit=0.009)
# --- step-4 floors (full training set)
s4 = S4[(S4["mode"] == "exclude")]
def f4(m, met, g="delaunay_50"): x = s4[(s4.method == m) & (s4.metric == met) & (s4.graph == g)].value; return ms(x, 4 if met == "neighbor_hit_rate" else 3)
def f4k(m, met, k=4): x = s4[(s4.method == m) & (s4.metric == met) & (s4.k == k)].value; return ms(x)
knnL = W[W.method == "knn-regression-landmarks"].drop_duplicates("repeat")
# --- Table 1: specified small grid (balanced), 5 repeats
sm = OT[(OT.tau == 1.0) & OT.alpha.isin([.3, .5, .7]) & OT.epsilon.isin([.01, .1]) & OT.structure.isin(["euclid", "spath"])]
g1 = sm.groupby(["method", "structure", "alpha", "epsilon"]).agg(n=("repeat", "nunique"), r2=("r2", "mean"), r2s=("r2", "std"), hit=("neighbor_hit_rate", "mean"), hits=("neighbor_hit_rate", "std"), sec=("seconds", "mean"), ent=("row_entropy_mean", "mean"), acc=("niche_accuracy_k4", "mean"), f1=("niche_macro_f1_k4", "mean"), conv=("converged", "mean")).reset_index().sort_values("r2", ascending=False)
t1 = "| method | structure | alpha | epsilon | R² (Delaunay-50) | neighbor hit rate | plan entropy (nats) | niche acc / macro-F1 (k=4) | s per solve | converged |\n|---|---|---|---|---|---|---|---|---|---|\n"
for r in g1.itertuples(): t1 += f"| {r.method} | {r.structure} | {r.alpha} | {r.epsilon} | {r.r2:.3f} ± {r.r2s:.3f} | {r.hit:.4f} ± {r.hits:.4f} | {r.ent:.1f} | {r.acc:.2f} / {r.f1:.2f} | {r.sec:.0f} | {r.conv:.0%} |\n"
# --- Table 2: finalists on 5 repeats (repeat 0 = selection, repeats 1-4 = held-out confirmation)
fin_cfg = [(a, e, s, t) for a, e, s, t in [(0.1, 0.1, "euclid", 0.1), (0.1, 0.1, "euclid", 0.25), (0.3, 0.1, "euclid", 0.1), (0.3, 0.1, "euclid", 0.25)]]
t2 = "| method | alpha | epsilon | tau (landmark side) | R² repeat 0 (selection) | R² repeats 1-4 (confirmation) | hit repeat 0 | hit repeats 1-4 | both targets on repeats 1-4? |\n|---|---|---|---|---|---|---|---|---|\n"
fin_rows = []
for meth in ["hier", "flat"]:
    for a, e, s, t in fin_cfg:
        x = OT[(OT.method == meth) & (OT.alpha == a) & (OT.epsilon == e) & (OT.structure == s) & (OT.tau == t)]
        if x.empty: continue
        r0, rc = x[x.repeat == 0], x[x.repeat > 0]
        if rc.empty: continue
        ok = (rc.r2.mean() > tg["r2"]) and (rc.neighbor_hit_rate.mean() > tg["hit"]); fin_rows.append((meth, a, e, t, r0.r2.mean(), rc.r2.mean(), r0.neighbor_hit_rate.mean(), rc.neighbor_hit_rate.mean(), rc.r2.std(), rc.neighbor_hit_rate.std()))
        t2 += f"| {meth} | {a} | {e} | {t} | {r0.r2.mean():.3f} | {rc.r2.mean():.3f} ± {rc.r2.std():.3f} | {r0.neighbor_hit_rate.mean():.4f} | {rc.neighbor_hit_rate.mean():.4f} ± {rc.neighbor_hit_rate.std():.4f} | {'yes' if ok else 'no'} |\n"
kc = knnL[knnL.repeat > 0]; k0 = knnL[knnL.repeat == 0]
t2 += f"| kNN regression, same landmarks | | | | {k0.r2.mean():.3f} | {kc.r2.mean():.3f} ± {kc.r2.std():.3f} | {k0.neighbor_hit_rate.mean():.4f} | {kc.neighbor_hit_rate.mean():.4f} ± {kc.neighbor_hit_rate.std():.4f} | |\n"
# --- Table 3: repeat-0 screening (balanced expand + unbalanced + ablation): top 12
r0 = OT[OT.repeat == 0]; top = r0.sort_values("r2", ascending=False).head(14)
t3 = "| method | structure | alpha | epsilon | tau | R² | hit rate | plan entropy | niche acc (k=4) | s |\n|---|---|---|---|---|---|---|---|---|---|\n" + "".join(f"| {r.method} | {r.structure} | {r.alpha} | {r.epsilon} | {r.tau} | {r.r2:.3f} | {r.neighbor_hit_rate:.4f} | {r.row_entropy_mean:.1f} | {r.niche_accuracy_k4:.2f} | {r.seconds:.0f} |\n" for r in top.itertuples())
# --- effect summaries (repeat 0)
eff = lambda col, sub: sub.groupby(col)[["r2", "neighbor_hit_rate"]].mean().round(4)
bal = r0[(r0.tau == 1.0) & (r0.structure == "euclid")]
pe = bal.pivot_table(index="alpha", columns="epsilon", values="r2").round(3); ph = bal.pivot_table(index="alpha", columns="epsilon", values="neighbor_hit_rate").round(4)
md = lambda df: "| " + df.index.name + " | " + " | ".join(str(c) for c in df.columns) + " |\n|---|" + "---|" * len(df.columns) + "\n" + "".join(f"| {i} | " + " | ".join(f"{v}" for v in row) + " |\n" for i, row in df.iterrows())
tauk = r0[(r0.structure == "euclid") & (r0.epsilon == 0.1) & r0.alpha.isin([.1, .3])].pivot_table(index="tau", columns=["method", "alpha"], values=["r2", "neighbor_hit_rate"]).round(4)
tau_tab = "| tau | " + " | ".join(f"{m} α={a} R²" for m, a in [("hier", .1), ("hier", .3), ("flat", .1), ("flat", .3)]) + " | " + " | ".join(f"{m} α={a} hit" for m, a in [("hier", .1), ("hier", .3), ("flat", .1), ("flat", .3)]) + " |\n|---|---|---|---|---|---|---|---|---|\n"
for t in sorted(r0.tau.unique()):
    row = []
    for met in ["r2", "neighbor_hit_rate"]:
        for m, a in [("hier", .1), ("hier", .3), ("flat", .1), ("flat", .3)]:
            x = r0[(r0.method == m) & (r0.alpha == a) & (r0.epsilon == 0.1) & (r0.structure == "euclid") & (r0.tau == t)][met]
            row.append(f"{x.mean():.3f}" if met == "r2" and len(x) else (f"{x.mean():.4f}" if len(x) else "-"))
    tau_tab += f"| {t} | " + " | ".join(row) + " |\n"
abl = r0[(r0.epsilon == 0.1) & (r0.structure == "euclid") & (r0.tau == 0.1)].sort_values(["method", "alpha"])
t_abl = "| method | alpha | R² | hit rate | plan entropy |\n|---|---|---|---|---|\n" + "".join(f"| {r.method} | {r.alpha} | {r.r2:.3f} | {r.neighbor_hit_rate:.4f} | {r.row_entropy_mean:.1f} |\n" for r in abl.itertuples())
sp = bal[bal.epsilon == 0.1]; 
struct_cmp = OT[(OT.repeat == 0) & (OT.tau == 1.0) & (OT.epsilon.isin([.1])) & OT.alpha.isin([.1, .3, .5, .7, .9])].pivot_table(index=["method", "alpha"], columns="structure", values="r2").round(3)
# --- figures
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); cols = {0.01: "#12306b", 0.1: "#d95f02"}
for ax, met, title in [(axs[0], "r2", "R² of composition (Delaunay-50)"), (axs[1], "neighbor_hit_rate", "neighbor hit rate")]:
    for ep, ls in [(0.01, "-"), (0.1, "--")]:
        for st, mk in [("euclid", "o"), ("spath", "s")]:
            y = sm[(sm.epsilon == ep) & (sm.structure == st) & (sm.method == "hier")].groupby("alpha")[met].mean(); ax.plot(y.index, y.values, ls, marker=mk, color=cols[ep], label=f"hier, eps={ep}, {st}", ms=4)
    ax.axhline(tg["r2"] if met == "r2" else tg["hit"], color="#999999", lw=1, ls=":"); ax.set_xlabel("alpha (weight of the structure term)"); ax.set_title(title, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig("figures/step5_vs_alpha.png", dpi=130); fig.savefig("figures/step5_vs_alpha.pdf"); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.2, 4.4)); sc_ = {1.0: "#999999", 0.9: "#7570b3", 0.5: "#d95f02", 0.25: "#1b9e77", 0.1: "#12306b", 0.05: "#e7298a"}
for t, d in r0.groupby("tau"): ax.scatter(d.row_entropy_mean, d.r2, s=14, c=sc_.get(t, "k"), label=f"OT tau={t}", alpha=.8)
kk = knnL[knnL.repeat == 0]; ax.scatter(kk.row_entropy_mean, kk.r2, marker="*", s=140, c="k", label="kNN regression (same landmarks)"); ax.axhline(tg["r2"], color="#999999", lw=1, ls=":")
ax.set_xlabel("mean entropy of transport rows (nats)"); ax.set_ylabel("R² of composition (repeat 0)"); ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("figures/step5_r2_vs_entropy.png", dpi=130); fig.savefig("figures/step5_r2_vs_entropy.pdf"); plt.close(fig)
# --- print pieces for assembling the markdown by hand
out = dict(t1=t1, t2=t2, t3=t3, pe=md(pe), ph=md(ph), tau_tab=tau_tab, t_abl=t_abl, struct_cmp=struct_cmp.to_string(), floors=f"kNN full-training (step 4): R² {f4('knn-regression','r2')}, hit {f4('knn-regression','neighbor_hit_rate','all')}; nearest centroid R² {f4('nearest-centroid','r2')}; landmarks kNN 5 repeats: R² {ms(knnL.r2)}, hit {ms(knnL.neighbor_hit_rate,4)}, acc4 {ms(knnL.niche_accuracy_k4)}, f1 {ms(knnL.niche_macro_f1_k4)}; step4 nearest-centroid acc {f4k('nearest-centroid','niche_accuracy')} f1 {f4k('nearest-centroid','niche_macro_f1')}; step4 knn acc {f4k('knn-regression','niche_accuracy')} f1 {f4k('knn-regression','niche_macro_f1')}",
           run=dict(max_sec=float(OT.seconds.max()), max_rss=float(W.peak_rss_gb.max()), nonconv=float((OT.converged < 1).mean()), n_solves=int(len(OT))))
import json; json.dump(out, open("results/step5_report_pieces.json", "w"), indent=1, default=str); print(json.dumps(out["run"])); print(out["floors"])
