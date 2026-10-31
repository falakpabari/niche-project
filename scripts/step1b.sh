#!/bin/bash
W=/mnt/disks/gse311112/niche_transfer; mkdir -p $W/data/source_data $W/logs; cd $W/data/source_data
L=$W/logs/step1b.log; exec > $L 2>&1
echo "# download source data records"; date
curl -sS -L -C - -o sd_18093125.tar.gz https://zenodo.org/api/records/18093125/files/source_data_files.tar.gz/content
curl -sS -L -C - -o sd_21929980.tar.xz https://zenodo.org/api/records/21929980/files/source_data_files.tar.xz/content
ls -la
echo "# list 18093125"; tar tzvf sd_18093125.tar.gz | awk '{print $3, $6}' | head -80
echo "# list 21929980"; tar tJvf sd_21929980.tar.xz | awk '{print $3, $6}' | head -80
echo "# TSKGA clone"; cd $W && [ -d TSKGA ] || git clone --depth 1 https://github.com/nameetas/TSKGA.git
echo "# SNU21 section check"
$W/env/bin/python - <<'PY'
import pandas as pd, numpy as np
c=pd.read_csv("/mnt/disks/gse311112/niche_transfer/data/extracted/SNU21/SNU21/cells.csv.gz")
print("columns",c.columns.tolist())
x,y=c.x_centroid.values,c.y_centroid.values
print("x",x.min(),x.max(),"y",y.min(),y.max())
for name,v in [("x",x),("y",y)]:
    h,e=np.histogram(v,bins=np.arange(v.min(),v.max()+100,100))
    empty=np.where(h<5)[0]
    # runs of near-empty 100um bins
    runs=[];s=None
    for i in range(len(h)):
        if h[i]<5 and s is None: s=i
        if h[i]>=5 and s is not None: runs.append((e[s],e[i],i-s)); s=None
    print(name,"empty bands (start,end,n100um bins):",[(round(a),round(b),n) for a,b,n in runs if n>=2])
# 2D connected tissue components on coarse grid
from scipy import ndimage
H,xe,ye=np.histogram2d(x,y,bins=[np.arange(x.min(),x.max()+200,200),np.arange(y.min(),y.max()+200,200)])
lab,n=ndimage.label(ndimage.binary_dilation(H>=3,iterations=2)); print("tissue blobs (200um grid, dilated):",n)
sz=ndimage.sum(H,lab,range(1,n+1)); 
for i in np.argsort(-sz)[:8]:
    xs,ys=np.where(lab==i+1); print(f" blob {i+1}: cells {int(sz[i])}, x {xe[xs.min()]:.0f}-{xe[xs.max()+1]:.0f}, y {ye[ys.min()]:.0f}-{ye[ys.max()+1]:.0f}")
PY
echo "# cellranger / refs / sra tools"
ls ~/cellranger_install 2>/dev/null | head; ~/cellranger_install/*/cellranger --version 2>/dev/null | head -2; find / -maxdepth 6 \( -name 'refdata-gex*' -o -name 'refdata-cellranger*' -o -name 'Probe_Set*' -o -name 'Chromium_Human_Transcriptome_Probe_Set*' \) 2>/dev/null | head; ls ~/miniconda3/envs/sra-tools/bin | grep -E 'prefetch|fasterq|sratools' | head -3
nproc; free -g | sed -n 2p; df -h $W | tail -1
echo STEP1B_DONE; date
