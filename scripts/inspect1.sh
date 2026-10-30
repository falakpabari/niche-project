#!/bin/bash
W=/mnt/disks/gse311112/niche_transfer; Z=$W/data/zenodo_17622242; X=$W/data/extracted; mkdir -p $X/S6 $X/SNU21
cd $X/S6 && tar xzf "$Z/S6.tar Pranali.gz" --wildcards 'outs_10x/cells.csv.gz' 'outs_10x/cells.csv' 'outs_10x/minorCelltype.csv' 'outs_10x/cell_feature_matrix.h5' 'outs_10x/experiment.xenium' 'outs_10x/aux_outputs/fov_locations.json'
cd $X/SNU21 && tar xzf "$Z/SNU21.tar pranali.gz" --wildcards './SNU21/cells.csv.gz' './SNU21/cell_feature_matrix.h5' './SNU21/gene_panel.json' './SNU21/experiment.xenium'
echo EXTRACTED; find $X -type f | xargs ls -la
$W/env/bin/python - <<'PY'
import pandas as pd, h5py, json, glob
X="/mnt/disks/gse311112/niche_transfer/data/extracted"
for d,c,h in [("S6","S6/outs_10x/cells.csv.gz","S6/outs_10x/cell_feature_matrix.h5"),("SNU21","SNU21/SNU21/cells.csv.gz","SNU21/SNU21/cell_feature_matrix.h5")]:
    df=pd.read_csv(f"{X}/{c}"); print("\n==",d,"cells",df.shape); print(df.columns.tolist()); print(df.head(2).to_string())
    f=h5py.File(f"{X}/{h}"); print(list(f.keys()), list(f['matrix'].keys())); print("matrix shape",f['matrix/shape'][:], "n_features",len(f['matrix/features/name']))
    print("feature types",set(x.decode() for x in f['matrix/features/feature_type'][:]))
    print("first genes",[x.decode() for x in f['matrix/features/name'][:6]])
    print("data dtype",f['matrix/data'].dtype, "max",f['matrix/data'][:1000].max())
l=pd.read_csv(f"{X}/S6/outs_10x/minorCelltype.csv"); print("\n== minorCelltype",l.shape); print(l.head(3).to_string())
for col in l.columns[1:3]: print(l[col].value_counts().head(40).to_string())
print(open(f"{X}/S6/outs_10x/experiment.xenium").read()[:600])
PY
