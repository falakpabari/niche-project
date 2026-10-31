import pandas as pd, numpy as np, glob
X="/mnt/disks/gse311112/niche_transfer/data/extracted"
for s in ["S2","S6"]:
    b=glob.glob(f"{X}/{s}/*outs_10x")[0]
    l=pd.read_csv(f"{b}/minorCelltype.csv",index_col=0)
    sc=[c for c in l.columns if c not in("max","minorcelltype")]
    S=l[sc].apply(pd.to_numeric,errors="coerce")
    arg_all=S.idxmax(axis=1); arg12=S[sc[:12]].idxmax(axis=1)
    print(f"\n== {s}: {len(sc)} score cols; value range {S.min().min():.2f}..{S.max().max():.2f}")
    print("minorcelltype == argmax over first 12 cols:",(arg12==l['minorcelltype']).mean().round(4),
          "| == argmax over all:",(arg_all==l['minorcelltype']).mean().round(4))
    print("'max' col == row max over all scores:",np.isclose(pd.to_numeric(l['max'],errors='coerce'),S.max(axis=1)).mean().round(4),
          "| over first 12:",np.isclose(pd.to_numeric(l['max'],errors='coerce'),S[sc[:12]].max(axis=1)).mean().round(4))
    vc=arg_all.value_counts()
    my=vc[[i for i in vc.index if i.startswith(("Mg","Mac","Mono","DC","FBMC","Granulo"))]]
    print("argmax-all: n classes",len(vc),"| myeloid-like:\n",my.to_string(),"\nmyeloid total",int(my.sum()),"of",len(l))
