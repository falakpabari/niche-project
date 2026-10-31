import pandas as pd, numpy as np, glob
W="/mnt/disks/gse311112/niche_transfer"; X=W+"/data/extracted"
m=pd.read_csv(W+"/data/source_data/source_data_files/xenium_4samples_meta.data.csv",low_memory=False)
m=m.rename(columns={"Unnamed: 0":"uid"})
print("total",len(m)); print(m.groupby(["core_info","sample"]).size().to_string())
# match to local sections
cells={}
for s,p in [("S1","S1/outs_10x"),("S2","S2/outs_10x"),("S5","S5/outs_10x"),("S6","S6/outs_10x"),("EGFR-4","SNU21/SNU21")]:
    c=pd.read_csv(f"{X}/{p}/cells.csv.gz"); cells[s]=c.set_index("cell_id")
    sub=m[m["sample"]==s]; hit=sub.bc.isin(c.cell_id).mean()
    print(f"{s}: authors' annotated cells {len(sub)}, found in local cells.csv: {hit:.3f}; local section cells {len(c)}")
# coordinate relation for S6
s=m[m["sample"]=="S6"].head(3); print(s[["bc","x1","x2","y1","y2"]]); print(cells["S6"].loc[s.bc,["x_centroid","y_centroid"]])
# myeloid + microglia counts by sample (authors' labels)
my=m[m.major.isin(["myeloid","microglia"])]
print("\nmyeloid+microglia (authors) by patient/sample:"); print(my.groupby(["core_info","sample"]).size().to_string())
print("\nsubtypes:"); print(my.celltype.value_counts().to_string())
# compare authors' labels vs score argmax for S2/S6
for s,p in [("S2","S2/outs_10x"),("S6","S6/outs_10x")]:
    l=pd.read_csv(f"{X}/{p}/minorCelltype.csv",index_col=0); sc=[c for c in l.columns if c not in("max","minorcelltype")]
    am=l[sc].apply(pd.to_numeric,errors="coerce").idxmax(axis=1)
    a=m[m["sample"]==s].set_index("bc").celltype; j=pd.concat([a,am.rename("argmax")],axis=1,join="inner")
    print(f"\n{s}: overlap {len(j)}; authors celltype == argmax(58 scores): {(j.celltype==j.argmax).mean():.3f}")
