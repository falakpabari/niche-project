# Characterize the unannotated cells in the SNU21 archive vs the authors' annotated EGFR-4 cells
import pandas as pd, numpy as np, h5py, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
W="/mnt/disks/gse311112/niche_transfer"; X=W+"/data/extracted/SNU21/SNU21"
c=pd.read_csv(X+"/cells.csv.gz")
m=pd.read_csv(W+"/data/source_data/source_data_files/xenium_4samples_meta.data.csv",low_memory=False)
m=m[m["sample"]=="EGFR-4"]
c["annotated"]=c.cell_id.isin(set(m.bc))
f=h5py.File(X+"/cell_feature_matrix.h5"); g=f["matrix"]
ty=np.array([x.decode() for x in g["features/feature_type"]]); isg=(ty=="Gene Expression")
M=sp.csc_matrix((g["data"][:],g["indices"][:],g["indptr"][:]),shape=tuple(g["shape"][:]))
bc=np.array([x.decode() for x in g["barcodes"]]); assert (bc==c.cell_id.values).all()
Mg=M[isg,:]; c["gene_counts"]=np.asarray(Mg.sum(0)).ravel(); c["n_genes"]=np.diff(Mg.tocsc().indptr)
out=[]
for k,d in c.groupby("annotated"):
    q=lambda s:s.quantile([.05,.25,.5,.75,.95]).round(1).tolist()
    out.append(f"annotated={k}: n={len(d)}  gene_counts q05/25/50/75/95={q(d.gene_counts)}  n_genes={q(d.n_genes)}  cell_area med={d.cell_area.median():.1f}  nucleus_area med={d.nucleus_area.median():.1f}  frac gene_counts<10: {(d.gene_counts<10).mean():.3f}  <20: {(d.gene_counts<20).mean():.3f}  unassigned/total ctrl frac={((d.control_probe_counts+d.control_codeword_counts)/d.total_counts.clip(lower=1)).mean():.4f}")
print("\n".join(out))
a=c[c.annotated]; u=c[~c.annotated]
print("annotated bbox x",a.x_centroid.min().round(),a.x_centroid.max().round(),"y",a.y_centroid.min().round(),a.y_centroid.max().round())
inbox=((u.x_centroid.between(a.x_centroid.min(),a.x_centroid.max()))&(u.y_centroid.between(a.y_centroid.min(),a.y_centroid.max())))
print("unannotated cells inside annotated bbox:",inbox.sum(),f"({inbox.mean():.3f})")
# local annotated fraction in 200um bins
bx=np.floor(c.x_centroid/200).astype(int); by=np.floor(c.y_centroid/200).astype(int); c["bin"]=bx.astype(str)+"_"+by.astype(str)
fr=c.groupby("bin").annotated.agg(["mean","size"]); mixed=fr[(fr["mean"]>0.05)&(fr["mean"]<0.95)&(fr["size"]>=20)]
print("200um bins: total",len(fr),"| mostly annotated(>=0.95):",(fr["mean"]>=0.95).sum(),"| mixed(0.05-0.95):",len(mixed),"| unannotated(<=0.05):",(fr["mean"]<=0.05).sum())
# distance of unannotated cells to nearest annotated
d,_=cKDTree(a[["x_centroid","y_centroid"]].values).query(u[["x_centroid","y_centroid"]].values)
print("dist unannotated->nearest annotated (um) q05/25/50/75/95:",np.quantile(d,[.05,.25,.5,.75,.95]).round(1).tolist(),"| frac within 50um:",(d<=50).mean().round(3))
# quick labelability: kNN on log-normalized expression (annotated -> unannotated), looking at confidence
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import TruncatedSVD
Z=Mg.T.tocsr().astype(np.float32); Z=sp.diags(1/np.maximum(np.asarray(Z.sum(1)).ravel(),1)*1e3)@Z; Z.data=np.log1p(Z.data)
Zs=TruncatedSVD(30,random_state=0).fit_transform(Z)
lab=m.set_index("bc").major.reindex(c.cell_id).values; ia=np.where(c.annotated&pd.notna(lab))[0]; iu=np.where(~c.annotated)[0]
rng=np.random.default_rng(0); tr=rng.choice(ia,min(60000,len(ia)),replace=False)
knn=KNeighborsClassifier(15,n_jobs=16).fit(Zs[tr],lab[tr])
# held-out accuracy among annotated, then confidence on unannotated
te=np.setdiff1d(ia,tr)[:20000]; print("kNN major-type accuracy on held-out annotated:",(knn.predict(Zs[te])==lab[te]).mean().round(3))
pu=knn.predict_proba(Zs[iu]); pa=knn.predict_proba(Zs[te])
print("max-prob median: annotated",np.median(pa.max(1)).round(3),"| unannotated",np.median(pu.max(1)).round(3))
print("predicted major types for unannotated:\n",pd.Series(knn.classes_[pu.argmax(1)]).value_counts(normalize=True).round(3).head(12).to_string())
fig,ax=plt.subplots(1,3,figsize=(18,7))
s=c.sample(150000,random_state=0)
for k,col in [(False,"#cccccc"),(True,"#12306b")]:
    d_=s[s.annotated==k]; ax[0].scatter(d_.x_centroid,d_.y_centroid,s=0.3,c=col,label="annotated" if k else "unannotated",rasterized=True)
ax[0].set_aspect("equal"); ax[0].invert_yaxis(); ax[0].legend(markerscale=15); ax[0].set_title("SNU21 archive: spatial")
for k,col in [(False,"#999999"),(True,"#12306b")]:
    ax[1].hist(np.log10(c[c.annotated==k].gene_counts.clip(lower=1)),bins=60,alpha=.6,color=col,density=True,label="annotated" if k else "unannotated")
ax[1].set_xlabel("log10 gene counts per cell"); ax[1].legend()
for k,col in [(False,"#999999"),(True,"#12306b")]:
    ax[2].hist(c[c.annotated==k].n_genes,bins=60,alpha=.6,color=col,density=True)
ax[2].set_xlabel("genes detected per cell")
for a_ in ax[1:]: a_.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig(W+"/figures/snu21_annotated_vs_unannotated.png",dpi=110); fig.savefig(W+"/figures/snu21_annotated_vs_unannotated.pdf")
print("CHAR_DONE")
