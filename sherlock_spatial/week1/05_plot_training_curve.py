"""Plot a SHERLOCK training curve (ELBO per epoch; validated ATE and R2 at validation epochs) from the tqdm progress lines in a run log.
usage: python 05_plot_training_curve.py <logfile> <out.png> <title> [validate_every]"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
log, out, title = sys.argv[1], sys.argv[2], sys.argv[3]; VE = int(sys.argv[4]) if len(sys.argv) > 4 else 10
txt = Path(log).read_text(errors="ignore").replace("\r", "\n")
pat = re.compile(r"Epochs:\s+\d+%\|[^|]*\|\s+(\d+)/(\d+)\s+\[[^\]]*?(?:,\s*[\d.]+s/it)?,\s*(.*?)\]")
recs = {}
for m in pat.finditer(txt):
    ep = int(m.group(1)); kv = dict(re.findall(r"(\w+)=([-\w.+]+)", m.group(3)))
    if "ELBO" in kv: recs[ep] = {k: float(v) for k, v in kv.items() if re.fullmatch(r"-?[\d.]+(e[-+]?\d+)?|nan", v)}
df = pd.DataFrame.from_dict(recs, orient="index").sort_index(); df.index.name = "epoch"; df.to_csv(Path(out).with_suffix(".csv"))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(df.index, df["ELBO"]); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training ELBO (negative; lower is better)"); ax[0].set_title(title, fontsize=9)
v = df[[i % VE == 0 for i in df.index]] if len(df) else df
for c, a in (("ATE", ax[1]), ("R2_p", ax[2]), ("R2_ntc", ax[2])):
    if c in v: a.plot(v.index, v[c], "o-", label=c)
ax[1].set_xlabel("epoch (validation)"); ax[1].set_ylabel("validation ATE metric"); ax[2].set_xlabel("epoch (validation)"); ax[2].set_ylabel("validation R2"); ax[2].legend()
plt.tight_layout(); plt.savefig(out, dpi=150); print("epochs parsed:", len(df), "| last validated:", v.tail(1).to_dict("records"))
