import pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
res = pd.read_csv("results_h1.csv"); r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
T = res.groupby(["unseen", "source", "variant"]).lopo.mean().unstack(["source", "variant"]); T.insert(0, "G0b oracle rings", g0b.lopo); T.insert(0, "R1 LOPO", b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction); T.columns = [c if isinstance(c, str) else "%s: %s" % c for c in T.columns]; T.to_csv("results_h1_table.csv")
print("(b) true axes and (c) predicted axes as context, DM head LOPO fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
print("Spearman LOPO:"); S = res.groupby(["unseen", "source", "variant"]).sp_lopo.mean().unstack(["source", "variant"]); S.columns = ["%s: %s" % c for c in S.columns]; S.insert(0, "R1", b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman); print(S.round(3).to_string()); print()
sd = res.groupby(["unseen", "source", "variant"]).lopo.std().unstack(["source", "variant"]); sd.columns = ["%s: %s" % c for c in sd.columns]; print("sd over repeats:"); print(sd.round(3).to_string())
