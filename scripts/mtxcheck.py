import gzip, numpy as np, pandas as pd
D="/mnt/disks/gse311112/niche_transfer/data/ucsc_scrna"
with gzip.open(D+"/matrix.mtx.gz","rt") as f:
    hdr=[next(f) for _ in range(3)]; print("".join(hdr).strip())
    vals=[]; 
    for i,l in enumerate(f):
        vals.append(float(l.split()[2]))
        if i>=2_000_000: break
v=np.array(vals); print("first 2M nonzeros: all integer:",bool(np.all(v==np.round(v))),"min",v.min(),"max",v.max(),"mean",v.mean().round(3),"frac==1",(v==1).mean().round(3))
meta=pd.read_csv(D+"/meta.tsv",sep="\t",low_memory=False); print("meta rows",len(meta),"| nCount_RNA median",meta.nCount_RNA.median())
print(pd.Series(v[:20]).tolist())
print("features head:",pd.read_csv(D+"/features.tsv.gz",sep="\t",header=None).head(3).values.tolist())
print("barcodes head:",pd.read_csv(D+"/barcodes.tsv.gz",sep="\t",header=None).head(2)[0].tolist())
