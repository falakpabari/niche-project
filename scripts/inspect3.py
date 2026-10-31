import pandas as pd, glob
X="/mnt/disks/gse311112/niche_transfer/data/extracted"
for s in ["S2","S6"]:
    b=glob.glob(f"{X}/{s}/*outs_10x")[0]
    l=pd.read_csv(f"{b}/minorCelltype.csv",index_col=0)
    cells=pd.read_csv(f"{b}/cells.csv.gz")
    inter=cells.cell_id.isin(l.index).sum()
    print(f"\n== {s}: label rows {len(l)}, cells {len(cells)}, cells with a label {inter}, dup ids {l.index.duplicated().sum()}")
    vc=l["minorcelltype"].value_counts(dropna=False)
    print("n label classes",len(vc)); 
    my=vc[[i for i in vc.index if isinstance(i,str) and i.startswith(("Mg","Mac","Mono","DC","Granulo"))]]
    print("myeloid-like:\n",my.to_string(), "\nmyeloid total",int(my.sum()))
    print("top 12 overall:\n",vc.head(12).to_string())
