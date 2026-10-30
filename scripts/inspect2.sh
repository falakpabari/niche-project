#!/bin/bash
W=/mnt/disks/gse311112/niche_transfer; Z=$W/data/zenodo_17622242; X=$W/data/extracted
for s in S1 S2 S5; do
  mkdir -p $X/$s; f=$(ls $Z/$s.tar*gz)
  (cd $X/$s && tar xzf "$f" --wildcards '*outs_10x/cells.csv.gz' '*outs_10x/cell_feature_matrix.h5' '*outs_10x/minorCelltype.csv' '*outs_10x/experiment.xenium' '*outs_10x/gene_panel.json' '*outs_10x/metrics_summary.csv' && echo "done $s" >> $W/logs/extract2.log) &
done
wait; echo EXTRACT_ALL_DONE >> $W/logs/extract2.log
$W/env/bin/python - > $W/logs/inspect2.log 2>&1 <<'PY'
import pandas as pd, numpy as np, h5py, json, glob, os
X="/mnt/disks/gse311112/niche_transfer/data/extracted"
panels={}
rows=[]
for s in ["S1","S2","S5","S6","SNU21"]:
    base=glob.glob(f"{X}/{s}/*outs_10x")+glob.glob(f"{X}/{s}/{s}")
    b=base[0]
    cells=pd.read_csv(f"{b}/cells.csv.gz")
    exp=json.load(open(f"{b}/experiment.xenium"))
    f=h5py.File(f"{b}/cell_feature_matrix.h5")
    ft=np.array([x.decode() for x in f['matrix/features/name']]); ty=np.array([x.decode() for x in f['matrix/features/feature_type']])
    genes=ft[ty=="Gene Expression"]; panels[s]=set(genes)
    xr=(cells.x_centroid.min(),cells.x_centroid.max()); yr=(cells.y_centroid.min(),cells.y_centroid.max())
    lab=os.path.exists(f"{b}/minorCelltype.csv")
    rows.append(dict(sec=s,region=exp.get("region_name"),run=exp.get("run_name"),n_cells=len(cells),n_genes=len(genes),
        x_um=round(xr[1]-xr[0]),y_um=round(yr[1]-yr[0]),minorCelltype=lab,pixel=exp.get("pixel_size")))
print(pd.DataFrame(rows).to_string())
allg=set.intersection(*panels.values()); print("shared genes across sections:",len(allg), {k:len(v) for k,v in panels.items()})
tot=sum(r["n_cells"] for r in rows); print("total cells",tot)
for s in ["S2","S6"]:
    b=glob.glob(f"{X}/{s}/*outs_10x")[0]
    l=pd.read_csv(f"{b}/minorCelltype.csv",index_col=0)
    print("\n",s,"minorCelltype cols",l.shape); print(list(l.columns))
    amax=l.idxmax(axis=1); print(amax.value_counts().to_string())
PY
echo INSPECT2_DONE >> $W/logs/inspect2.log
