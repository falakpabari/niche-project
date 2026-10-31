#!/bin/bash
W=/mnt/disks/gse311112/niche_transfer; P=$W/env/bin/python
$P -m pip install --upgrade pip 2>&1 | tail -1
for pkg in pyyaml pyarrow leidenalg harmonypy squidpy scvi-tools moscot pybanksy cellcharter; do
  echo "=== $(date) $pkg"; $P -m pip install "$pkg" 2>&1 | tail -3
done
echo "=== freeze"; $P -m pip freeze > $W/logs/niche_transfer_pip_freeze.txt
$P - <<'PY'
import importlib
for m in ["scanpy","anndata","squidpy","moscot","scvi","harmonypy","banksy","cellcharter","leidenalg","yaml","jax","pyarrow"]:
    try:
        mod=importlib.import_module(m); print("OK  ",m,getattr(mod,"__version__",""))
    except Exception as e: print("FAIL",m,type(e).__name__,str(e)[:120])
PY
echo "=== ALL DONE $(date)"
