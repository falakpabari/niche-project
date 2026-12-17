"""Evaluation: block holdout and tiling, scoring as fraction of ceiling, conformal flags, distribution agreement, within-patient and leave-one-out loops."""

import time
import numpy as np, scipy.sparse as sp, torch
from scipy.stats import spearmanr

from niche.baselines import floor_predict, knn_predict, ridge_predict, tangram_predict
from niche.ceiling import split_half_ceiling
from niche.context import rings
from niche.graph import adjacency, neighbor_counts
from niche.model import (
    alpha_of,
    dm_logpmf,
    n_val,
    predict_dm,
    predict_softmax,
    stats,
    train_dm,
    train_head,
    zs,
)

H = dict(grid=5, fraction=0.2, repeats=5, seed=0)
N0 = 6.0


def tile_ids(xy: np.ndarray, G: int) -> np.ndarray:
    return np.minimum(
        ((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1
    ) * G + np.minimum(
        ((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1
    )


def holdout_block(xy: np.ndarray, rep: int, Hh: dict = H) -> np.ndarray:
    G = Hh["grid"]
    t_ = tile_ids(xy, G)
    rng = np.random.default_rng(Hh["seed"] + rep)
    held = np.zeros(len(xy), bool)
    for t in rng.permutation(G**2):
        if (t_ == t).sum() == 0:
            continue
        held |= t_ == t
        if held.mean() >= Hh["fraction"]:
            break
    return held


def holdout_random(xy, rep, H):
    k = int(holdout_block(xy, rep, H).sum())
    h = np.zeros(len(xy), bool)
    h[np.random.default_rng(500 + rep).choice(len(xy), k, replace=False)] = True
    return h


def r2(y: np.ndarray, p_: np.ndarray):
    return 1 - ((y - p_) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


# float-returning r2 used by the src/ scripts (the notebooks keep the unwrapped r2, whose float32 type shows up in their CSVs)


def r2_float(Y: np.ndarray, Yh: np.ndarray) -> float:
    return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def spearman_mean(p_: np.ndarray, y: np.ndarray) -> float:
    return float(
        np.nanmean(
            [
                spearmanr(p_[:, j], y[:, j]).correlation
                for j in range(y.shape[1])
                if p_[:, j].std() > 1e-9 and y[:, j].std() > 1e-9
            ]
        )
    )


def score(pred: np.ndarray, y: np.ndarray, ceil: float) -> dict:
    return dict(
        r2=r2(y, pred), fraction=r2(y, pred) / ceil, spearman=spearman_mean(pred, y)
    )


def own_score(alpha):
    phat = alpha / alpha.sum(1, keepdim=True)
    return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()


def evaluate(net, Zte, y, ceil, val_scores):
    with torch.no_grad():
        a = alpha_of(net(torch.tensor(Zte)))
        pred = (a / a.sum(1, keepdim=True)).numpy()
        s = -own_score(a)
    thr = np.percentile(val_scores, 90)
    return dict(
        r2=r2(y, pred),
        fraction=r2(y, pred) / ceil,
        spearman=spearman_mean(pred, y),
        false_alarm=float((s > thr).mean()),
    )


def val_unconf(net, Zv):
    with torch.no_grad():
        return -own_score(alpha_of(net(torch.tensor(Zv))))


def agree(pred, ref, sub_p=None, sub_r=None):
    """Per-dimension Wasserstein-1 and mean difference of predicted vs reference values, also within shared subtypes."""
    from scipy.stats import wasserstein_distance as wd

    sd = ref.std(0)
    ok = sd > 1e-6
    sd = np.where(
        ok, sd, 1.0
    )  # constant reference columns have no scale: left out of the normalized means (STEP9 audit)
    w = np.array([wd(pred[:, j], ref[:, j]) for j in range(pred.shape[1])])
    md = pred.mean(0) - ref.mean(0)
    out = dict(
        w1_mean=float(w.mean()),
        w1norm_sub_mean=float((w / sd)[ok].mean()),
        absmd_mean=float(np.abs(md).mean()),
        absmdnorm_sub_mean=float((np.abs(md) / sd)[ok].mean()),
        w1_dims=";".join(f"{x:.4f}" for x in w),
        md_dims=";".join(f"{x:.4f}" for x in md),
    )
    if sub_p is not None:
        ts = [
            t
            for t in set(sub_p) & set(sub_r)
            if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10
        ]
        if ts:
            wts = np.array([(sub_p == t).sum() for t in ts], float)
            wts /= wts.sum()
            ws = np.array(
                [
                    [
                        wd(pred[sub_p == t][:, j], ref[sub_r == t][:, j])
                        for j in range(pred.shape[1])
                    ]
                    for t in ts
                ]
            )
            ms = np.array(
                [pred[sub_p == t].mean(0) - ref[sub_r == t].mean(0) for t in ts]
            )
            out.update(
                w1_subnorm_sub_mean=float((wts[:, None] * ws / sd).sum(0)[ok].mean()),
                absmd_subnorm_sub_mean=float(
                    (wts[:, None] * np.abs(ms) / sd).sum(0)[ok].mean()
                ),
                sub_share=float(np.mean([(sub_p == t).mean() for t in ts]) * len(ts)),
            )
    return out


def run_within(S, rep_list=range(5)):
    """S: dict of arrays for one section: X (focal, normalized genes), Y (composition), C (counts), N, sub, hold (n, 5), ceil (list of 5), name"""
    rows = []
    for rep in rep_list:
        t0 = time.time()
        te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]
        tr = np.where(~S["hold"][:, rep] & (S["N"] >= 1))[0]
        o = np.random.default_rng(1000 + rep).permutation(tr)
        nv = n_val(len(tr))
        val, fit = o[:nv], o[nv:]
        ce = S["ceil"][rep]
        mu, sd = stats(S["X"][tr])
        Z = torch.tensor(zs(S["X"], mu, sd))
        net = train_dm(Z, torch.tensor(S["C"]), torch.tensor(S["N"]), fit, val, rep)
        res = {"DM head": predict_dm(net, zs(S["X"][te], mu, sd))}
        res["kNN regression"] = knn_predict(
            S["X"][tr], S["Y"][tr], S["X"][te], seed=rep
        )
        perm = np.random.default_rng(1000 + rep).permutation(len(tr))
        res["ridge"], _ = ridge_predict(
            S["X"][tr], S["Y"][tr], S["X"][te], perm[nv:], perm[:nv]
        )
        res["subtype-mean floor"] = floor_predict(
            S["sub"][tr], S["Y"][tr], S["sub"][te]
        )
        for m, p in res.items():
            rows.append(
                dict(
                    setting="within sample",
                    model=m,
                    sample=S["name"],
                    repeat=rep,
                    n_test=len(te),
                    n_train=len(tr),
                    **score(p, S["Y"][te], ce),
                )
            )
        print(
            S["name"],
            rep,
            {m: round(r["fraction"], 3) for m, r in zip(res, rows[-4:])},
            "%.0fs" % (time.time() - t0),
            flush=True,
        )
    return rows


def run_loso(groups, label, use_ctx, rep_list=range(5)):
    """groups: dict group name -> list of section dicts S (X, Y, C, N, hold, ceil, name, ctx (n, 2K)). Train on all other groups' sections (all focal cells with N >= 1), test on each held-out section's held tiles."""
    rows = []
    for g, secs in groups.items():
        others = [s for h, ss in groups.items() if h != g for s in ss]

        def feat(S):
            return (
                np.hstack([S["X"], S["ctx"]]).astype(np.float32) if use_ctx else S["X"]
            )

        Xo = np.vstack([feat(s)[s["N"] >= 1] for s in others])
        Co = np.vstack([s["C"][s["N"] >= 1] for s in others])
        No = np.concatenate([s["N"][s["N"] >= 1] for s in others])
        for rep in rep_list:
            t0 = time.time()
            o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo))
            nv = n_val(len(Xo))
            val, fit = o[:nv], o[nv:]
            mu, sd = stats(Xo[fit])
            net = train_dm(
                torch.tensor(zs(Xo, mu, sd)),
                torch.tensor(Co),
                torch.tensor(No),
                fit,
                val,
                rep,
            )
            for S in secs:
                te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]
                p = predict_dm(net, zs(feat(S)[te], mu, sd))
                rows.append(
                    dict(
                        setting=label,
                        model="DM head",
                        sample=S["name"],
                        group=g,
                        repeat=rep,
                        n_test=len(te),
                        n_train=len(Xo),
                        **score(p, S["Y"][te], S["ceil"][rep]),
                    )
                )
            print(
                label,
                g,
                rep,
                {r["sample"]: round(r["fraction"], 3) for r in rows[-len(secs) :]},
                "%.0fs" % (time.time() - t0),
                flush=True,
            )
    return rows


def run_within_extra(
    S,
    models=("MLP (MSE)", "multinomial head", "Tangram-style mapping"),
    rep_list=range(5),
    tangram_reps=range(5),
):
    rows = []
    for rep in rep_list:
        t0 = time.time()
        te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]
        tr = np.where(~S["hold"][:, rep] & (S["N"] >= 1))[0]
        o = np.random.default_rng(1000 + rep).permutation(tr)
        nv = n_val(len(tr))
        val, fit = o[:nv], o[nv:]
        ce = S["ceil"][rep]
        mu, sd = stats(S["X"][tr])
        Z = torch.tensor(zs(S["X"], mu, sd))
        C, N, Y = torch.tensor(S["C"]), torch.tensor(S["N"]), torch.tensor(S["Y"])
        res = {}
        secs = {}
        for name, kind in (("MLP (MSE)", "mse"), ("multinomial head", "mult")):
            if name in models:
                t1 = time.time()
                net = train_head(Z, C, N, Y, fit, val, rep, kind)
                res[name] = predict_softmax(net, zs(S["X"][te], mu, sd))
                secs[name] = time.time() - t1
        if "Tangram-style mapping" in models and rep in tangram_reps:
            t1 = time.time()
            res["Tangram-style mapping"] = tangram_predict(
                zs(S["X"][te], mu, sd), zs(S["X"][tr], mu, sd), S["Y"][tr], rep
            )
            secs["Tangram-style mapping"] = time.time() - t1
        for m, p in res.items():
            rows.append(
                dict(
                    setting="within sample",
                    model=m,
                    sample=S["name"],
                    repeat=rep,
                    n_test=len(te),
                    n_train=len(tr),
                    seconds=secs[m],
                    **score(p, S["Y"][te], ce),
                )
            )
        print(
            S["name"],
            rep,
            {m: round(r["fraction"], 3) for m, r in zip(res, rows[-len(res) :])},
            "%.0fs" % (time.time() - t0),
            flush=True,
        )
    return rows


def run_loso_extra(
    groups,
    models=(
        "MLP (MSE)",
        "multinomial head",
        "kNN regression",
        "ridge",
        "subtype-mean floor",
        "Tangram-style mapping",
    ),
    rep_list=range(5),
    tangram_reps=range(5),
):
    rows = []
    for g, secs_ in groups.items():
        others = [s for h, ss in groups.items() if h != g for s in ss]
        keep = lambda s: s["N"] >= 1
        Xo = np.vstack([s["X"][keep(s)] for s in others])
        Co = np.vstack([s["C"][keep(s)] for s in others])
        No = np.concatenate([s["N"][keep(s)] for s in others])
        Yo = np.vstack([s["Y"][keep(s)] for s in others])
        So = np.concatenate([s["sub"][keep(s)] for s in others])
        for rep in rep_list:
            t0 = time.time()
            o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo))
            nv = n_val(len(Xo))
            val, fit = o[:nv], o[nv:]
            mu, sd = stats(Xo[fit])
            Z = torch.tensor(zs(Xo, mu, sd))
            C, N, Y = torch.tensor(Co), torch.tensor(No), torch.tensor(Yo)
            nets = {}
            secs = {}
            for name, kind in (("MLP (MSE)", "mse"), ("multinomial head", "mult")):
                if name in models:
                    t1 = time.time()
                    nets[name] = train_head(Z, C, N, Y, fit, val, rep, kind)
                    secs[name] = time.time() - t1
            for S in secs_:
                te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]
                Xte = S["X"][te]
                yte = S["Y"][te]
                ce = S["ceil"][rep]
                res = {}
                for name in nets:
                    res[name] = predict_softmax(nets[name], zs(Xte, mu, sd))
                if "kNN regression" in models:
                    t1 = time.time()
                    res["kNN regression"] = knn_predict(Xo, Yo, Xte, seed=rep)
                    secs["kNN regression"] = time.time() - t1
                if "ridge" in models:
                    t1 = time.time()
                    perm = np.random.default_rng(1000 * rep + 7).permutation(len(Xo))
                    res["ridge"], _ = ridge_predict(
                        Xo[perm],
                        Yo[perm],
                        Xte,
                        np.arange(len(Xo))[nv:],
                        np.arange(len(Xo))[:nv],
                    )
                    secs["ridge"] = time.time() - t1
                if "subtype-mean floor" in models:
                    res["subtype-mean floor"] = floor_predict(So, Yo, S["sub"][te])
                    secs["subtype-mean floor"] = 0.0
                if "Tangram-style mapping" in models and rep in tangram_reps:
                    t1 = time.time()
                    res["Tangram-style mapping"] = tangram_predict(
                        zs(Xte, mu, sd), zs(Xo, mu, sd), Yo, rep
                    )
                    secs["Tangram-style mapping"] = time.time() - t1
                for m, p in res.items():
                    rows.append(
                        dict(
                            setting="LOSO",
                            model=m,
                            sample=S["name"],
                            group=g,
                            repeat=rep,
                            n_test=len(te),
                            n_train=len(Xo),
                            seconds=secs.get(m, 0.0),
                            **score(p, yte, ce),
                        )
                    )
            print(
                "LOSO",
                g,
                rep,
                {
                    (r["sample"][-6:], r["model"][:6]): round(r["fraction"], 2)
                    for r in rows[-len(secs_) * len(models) :][:6]
                },
                "%.0fs" % (time.time() - t0),
                flush=True,
            )
    return rows


def build_section(
    name, xy, X, code, fine, focal_mask, K, cap, hold_seed_xy=None, with_rings=True
):
    """xy (um), X normalized expression of all cells of the section (n, genes), code coarse label code (-1 unlabelled), fine = fine label strings, focal_mask bool. Returns the section dict used by run_within and run_loso."""
    focal = np.where(focal_mask)[0]
    A, ne = adjacency(xy, cap)
    C = neighbor_counts(A, code, focal, K)
    N = C.sum(1)
    Y = C / np.maximum(N[:, None], 1)
    hold = np.stack([holdout_block(xy[focal], r) for r in range(H["repeats"])], 1)
    ceil = split_half_ceiling(A, code, focal, K, hold & (N[:, None] >= 0))
    ann, rg = (
        rings(xy, A, code, focal, K)
        if with_rings
        else (
            np.zeros((len(focal), K), np.float32),
            np.zeros((len(focal), K), np.float32),
        )
    )
    return dict(
        name=name,
        X=(X[focal].toarray() if sp.issparse(X) else X[focal]).astype(np.float32),
        Y=Y.astype(np.float32),
        C=C,
        N=N.astype(np.float32),
        sub=fine[focal],
        hold=hold,
        ceil=ceil,
        ctx=np.hstack([ann, rg]).astype(np.float32),
        n_cells=len(xy),
        n_focal=len(focal),
        mean_degree=float(2 * ne / len(xy)),
        focal_degree=float(np.asarray(A[focal].sum(1)).mean()),
        mean_labelled_neighbors=float(N.mean()),
        share_N0=float((N < 1).mean()),
        cap_um=cap,
        ann_cells=float(np.mean([(r > 0).sum() for r in ann])),
    )


def fit_within(U, X, rep):
    "DM head within patient, one block repeat; same fold, validation draw and early stopping for every input set"
    te = np.where(U["hold"][:, rep])[0]
    tr = np.where(~U["hold"][:, rep])[0]
    o = np.random.default_rng(1000 + rep).permutation(tr)
    nv = n_val(len(tr))
    mu, sd = stats(X[tr])
    Z = torch.tensor(zs(X, mu, sd))
    net = train_dm(Z, torch.tensor(U["C"]), torch.tensor(U["N"]), o[nv:], o[:nv], rep)
    pred = predict_dm(net, zs(X[te], mu, sd))
    Y = U["C"][te] / U["N"][te][:, None]
    return te, pred, r2(Y, pred), spearman_mean(pred, Y)
