import pandas as pd, glob, os
W="/mnt/disks/gse311112/niche_transfer"; D=W+"/data/source_data"
os.system(f"cd {D} && tar xJf sd_21929980.tar.xz source_data_files/xenium_4samples_meta.data.csv source_data_files/xenium_all_samples_metadata.csv source_data_files/SNU21_AF.csv source_data_files/SNU33_AF.csv && echo extracted")
for f in ["xenium_all_samples_metadata.csv","xenium_4samples_meta.data.csv"]:
    p=f"{D}/source_data_files/{f}"
    d=pd.read_csv(p,low_memory=False)
    print(f"\n== {f}: {d.shape}"); print(d.columns.tolist()); print(d.head(2).T.head(30).to_string()[:1500])
    for c in d.columns:
        if d[c].dtype==object and 1<d[c].nunique()<80: print(f"-- {c}: {d[c].nunique()} levels\n", d[c].value_counts().head(25).to_string()[:900])
