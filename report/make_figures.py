"""Draw the within-patient baselines panel of Figure 1 from numbers.tex."""
import os
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
n = {
    m.group(1): float(m.group(2)) * (-1 if "ensuremath" in m.group(0) else 1)
    for m in re.finditer(
        r"\\newcommand\{\\(\w+)\}\{(?:\\ensuremath\{-\})?(-?[\d.]+)\}", open(os.path.join(HERE, "numbers.tex")).read()
    )
}
rows = [
    ("DM head", "dmBlockTwentyone"),
    ("MLP", "mlpTwentyone"),
    ("ENVI", "enviTwentyone"),
    ("ridge", "ridgeTwentyone"),
    ("kNN", "knnTwentyone"),
    ("Tangram", "tangramTwentyone"),
    ("OT", "otCompositionBlockTwentyone"),
    ("floor", "floorTwentyone"),
]
fig, ax = plt.subplots(figsize=(3.2, 2.6), dpi=300)
ax.barh([r[0] for r in rows][::-1], [n[r[1]] for r in rows][::-1], color="#1f4e8c")
ax.set_xlabel("% of noise ceiling, SNU21, block holdout", fontsize=8)
ax.tick_params(labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "within_patient_baselines.png"))
