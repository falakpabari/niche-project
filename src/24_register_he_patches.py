"""Register the SNU21 H&E (Zenodo 20483420, SNU21.tiff) to the Xenium frame and build the paper's patch features (runs in lynx_env).
Registration: least-squares affine map from Xenium centroids (um) to image pixels, fitted on the authors' per-cell bounding-box centers (x1, x2, y1, y2 of the per-cell table, which are in this image's pixel frame), robustly refitted;
QC: residuals, implied pixel size, and the Spearman correlation between cell density and hematoxylin-like darkness on a 100 um grid.
Patches (breast/annotation.py extract_patches, P = 32): image at 1 um per pixel in the Xenium frame (so a 32 x 32 patch spans 32 um, as when the paper feeds Xenium um coordinates in as pixel indices), per-channel standardization over the whole image,
reflect-padded 32 x 32 window centered on each cell, flattened to 3 x 32 x 32 = 3072 features. Output: data/lynx/he_patches_P32.npy (float32, rows in obs.csv order), he_registration.json, figures/he_registration_qc.png"""
import os, json, numpy as np, pandas as pd, tifffile, cv2, time
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R0 = "/mnt/disks/gse311112/niche_transfer"; D = f"{R0}/data/lynx"; T = f"{R0}/data/zenodo_20483420/SNU21.tiff"; P = 32
obs = pd.read_csv(f"{D}/obs.csv", index_col=0); meta = pd.read_csv(f"{R0}/data/source_data/source_data_files/xenium_4samples_meta.data.csv", low_memory=False)
meta = meta[meta["sample"] == "EGFR-4"].set_index("bc").reindex(obs.index); assert meta.x1.notna().all()
um = obs[["x", "y"]].to_numpy(); px = np.c_[(meta.x1 + meta.x2) / 2, (meta.y1 + meta.y2) / 2]; A1 = np.c_[um, np.ones(len(um))]
keep = np.ones(len(um), bool)
for it in range(4):
    coef, *_ = np.linalg.lstsq(A1[keep], px[keep], rcond=None); res = px - A1 @ coef; mag = np.linalg.norm(res, axis=1); mad = np.median(np.abs(mag[keep] - np.median(mag[keep]))); keep = mag < np.median(mag) + 4 * 1.4826 * mad
M = coef.T; scale = np.sqrt(abs(np.linalg.det(M[:, :2]))); theta = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
reg = dict(affine_um_to_px=M.tolist(), px_per_um=float(scale), um_per_px=float(1 / scale), rotation_deg=float(theta), n_cells=int(len(um)), n_inliers=int(keep.sum()), residual_px_median=float(np.median(mag)), residual_px_p95=float(np.quantile(mag, 0.95)),
           residual_um_median=float(np.median(mag) / scale), residual_um_p95=float(np.quantile(mag, 0.95) / scale), det_sign=float(np.sign(np.linalg.det(M[:, :2]))))
print("registration:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in reg.items() if k != "affine_um_to_px"}, flush=True)
# image at pyramid level 2, warped to a 1 um/px grid in the Xenium frame
t0 = time.time(); img = tifffile.imread(T, series=0, level=2); lvl_scale = 4.0; print("level-2 image", img.shape, f"{time.time()-t0:.0f}s", flush=True)
x0, y0 = np.floor(um.min(0)).astype(int) - 40; W_, H_ = int(np.ceil(um[:, 0].max())) + 40 - x0, int(np.ceil(um[:, 1].max())) + 40 - y0
# dst (u, v) in 1 um grid -> um = (u + x0, v + y0) -> px (full res) = M [um, 1] -> level-2 px = / 4 ; cv2 wants the dst->src map with WARP_INVERSE_MAP
Mw = np.zeros((2, 3)); Mw[:, :2] = M[:, :2] / lvl_scale; Mw[:, 2] = (M[:, :2] @ np.array([x0, y0]) + M[:, 2]) / lvl_scale
warp = cv2.warpAffine(img, Mw, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT); del img
print("warped H&E", warp.shape, flush=True); np.save(f"{D}/he_1um_xenium_frame.npy", warp)
# QC: cell density vs darkness on a 100 um grid
gray = cv2.cvtColor(warp, cv2.COLOR_RGB2GRAY).astype(np.float32); dark = 255 - gray; g = 100; gx = ((um[:, 0] - x0) // g).astype(int); gy = ((um[:, 1] - y0) // g).astype(int)
cnt = np.zeros((gy.max() + 1, gx.max() + 1)); np.add.at(cnt, (gy, gx), 1); dk = np.zeros_like(cnt)
for i in range(cnt.shape[0]):
    for j in range(cnt.shape[1]): dk[i, j] = dark[i * g:(i + 1) * g, j * g:(j + 1) * g].mean() if cnt[i, j] > 0 else np.nan
m = ~np.isnan(dk); rho, p = spearmanr(cnt[m], dk[m]); reg["qc_spearman_cell_density_vs_darkness"] = float(rho); reg["qc_n_grid_squares"] = int(m.sum())
# control: same statistic with the image shifted by 300 um (should be near the null)
sh = []
for dx in (300, -300):
    dks = np.zeros_like(cnt)
    for i in range(cnt.shape[0]):
        for j in range(cnt.shape[1]):
            if cnt[i, j] > 0:
                jj = j + dx // g; dks[i, j] = dark[i * g:(i + 1) * g, jj * g:(jj + 1) * g].mean() if 0 <= jj * g and (jj + 1) * g <= dark.shape[1] else np.nan
    mm = ~np.isnan(dks); sh.append(float(spearmanr(cnt[mm], dks[mm])[0]))
reg["qc_spearman_shifted_300um"] = sh; print("QC density vs darkness: rho", round(rho, 3), "shifted controls", [round(s, 3) for s in sh], flush=True)
# patches
a = warp.astype(np.float32).transpose(2, 0, 1); mean = a.mean((1, 2))[:, None, None]; std = a.std((1, 2))[:, None, None]; a = (a - mean) / std; pad = P // 2; ap = np.pad(a, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
cu = np.round(um[:, 0] - x0).astype(int); cv_ = np.round(um[:, 1] - y0).astype(int); patches = np.empty((len(um), 3 * P * P), np.float32)
for i, (x, y) in enumerate(zip(cu, cv_)): patches[i] = ap[:, y + pad - pad: y + pad + pad, x + pad - pad: x + pad + pad].reshape(-1)
np.save(f"{D}/he_patches_P32.npy", patches); reg["patch_size"] = P; reg["image_um_per_px_patch_frame"] = 1.0; reg["channel_mean"] = mean.ravel().tolist(); reg["channel_std"] = std.ravel().tolist()
json.dump(reg, open(f"{D}/he_registration.json", "w"), indent=1); print("patches", patches.shape, "mean", float(patches.mean()), "std", float(patches.std()), flush=True)
# figure: overlay
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); sm = cv2.resize(warp, (W_ // 8, H_ // 8), interpolation=cv2.INTER_AREA); ax[0].imshow(sm, extent=[x0, x0 + W_, y0 + H_, y0]); ax[0].scatter(um[::40, 0], um[::40, 1], s=0.2, c="#12306b", alpha=0.6); ax[0].set_title("H&E warped to the Xenium frame (1 um/px) with cell centroids", fontsize=9)
ax[1].scatter(cnt[m], dk[m], s=3, c="#12306b", alpha=0.5); ax[1].set_xlabel("Xenium cells per 100 um square"); ax[1].set_ylabel("H&E darkness (255 - gray)"); ax[1].set_title(f"Spearman rho = {rho:.2f} (image shifted 300 um: {sh[0]:.2f}, {sh[1]:.2f})", fontsize=9)
for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); os.makedirs(f"{R0}/repo/figures", exist_ok=True); fig.savefig(f"{R0}/repo/figures/he_registration_qc.png", dpi=140); fig.savefig(f"{R0}/repo/figures/he_registration_qc.pdf"); print("REGISTRATION_DONE", flush=True)
