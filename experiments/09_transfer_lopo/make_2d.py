from nbtools import build
cells = [
("md", """# STEP 9 2d: is the Dirichlet-multinomial gain over the MLP real?

Paired-by-fold differences (DM head minus MLP), same folds and paired draws, from `results_r2b_vs_mlp_flow.csv`. Five folds per setting, so the Wilcoxon signed-rank test has a smallest possible two-sided p of 0.0625 (exact test, n = 5) and cannot reach 0.05; the paired t test and the sign count are the usable evidence, and with five folds both are weak. Primary quantity: fraction of the composition ceiling; R2 and Spearman are shown too."""),
("code", """import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon
m = pd.read_csv("results_r2b_vs_mlp_flow.csv"); m["n"] = m.n.astype(str)
rows = []
for regime in ["block", "random"]:
    for n in ["1000", "all"]:
        g = m[(m.regime == regime) & (m.n == n)].sort_values("fold")
        for metric in ["fraction", "r2", "spearman"]:
            d = (g["dm_" + metric] - g["mlp_" + metric]).values
            t = ttest_rel(g["dm_" + metric], g["mlp_" + metric]); w = wilcoxon(g["dm_" + metric], g["mlp_" + metric])
            rows.append(dict(regime=regime, n=n, metric=metric, diffs=" ".join("%+.3f" % x for x in d), mean_diff=d.mean(), sd_diff=d.std(ddof=1), dm_higher_in=int((d > 0).sum()), t_stat=t.statistic, t_p=t.pvalue, wilcoxon_p=w.pvalue))
res = pd.DataFrame(rows); res.to_csv("results_r2d_significance.csv", index=False)
pd.set_option("display.width", 220); print(res.round(4).to_string(index=False))"""),
("code", """f = res[res.metric == "fraction"].set_index(["regime", "n"])
for (regime, n), r in f.iterrows():
    print("%-6s n = %-4s: per-fold differences in fraction %s | mean %+.3f | DM higher in %d of 5 folds | paired t = %.2f, p = %.3f | Wilcoxon p = %.4f" % (regime, n, r.diffs, r.mean_diff, r.dm_higher_in, r.t_stat, r.t_p, r.wilcoxon_p))
r = f.loc[("block", "all")]
print(); print("Does the n = all block gain survive? DM is higher in %d of 5 folds by %+.3f on average (paired t p = %.3f, Wilcoxon p = %.4f)%s." % (r.dm_higher_in, r.mean_diff, r.t_p, r.wilcoxon_p, " and the sign is consistent but the test is not significant at 0.05" if r.dm_higher_in == 5 and r.t_p >= 0.05 else (" and it is significant at 0.05 by the paired t test" if r.t_p < 0.05 else ", with an inconsistent sign across folds")))"""),
]
build("step9_r2d_significance.ipynb", cells)
