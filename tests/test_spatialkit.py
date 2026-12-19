"""spatialkit tests (identical file in sherlock-spatial and niche-project): python -m pytest tests/test_spatialkit.py"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, pytest

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import spatialkit as sk
from spatialkit import (build_graph, delaunay_edges, adjacency, neighbor_composition, neighbor_counts, tile_ids, holdout_block, holdout_random, block_folds, leave_one_group_out,
                        reliability, ceiling, split_half_ceiling, split_half_reliability, half_rho, flat_r, cen)

TOY = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 4], [1000, 1000.5]], float)   # square with an interior point, plus one far outlier


# ---------------- graph
def test_delaunay_toy_and_cap():
    A, D = build_graph(TOY, "delaunay_50")
    assert (A != A.T).nnz == 0 and A.diagonal().sum() == 0
    deg = np.diff(A.indptr); assert deg[4] == 4 and deg[5] == 0           # interior point touches the 4 corners; outlier edges are longer than the 50 um cap
    assert A.nnz == 16                                                    # 4 square sides + 4 spokes, both directions
    E, L = delaunay_edges(TOY); assert (E[:, 0] < E[:, 1]).all() and len(E) == len(set(map(tuple, E)))
    A2, ne = adjacency(TOY, 50); assert ne == 8 and A2.dtype == np.float32 and (A2 != A.astype(np.float32)).nnz == 0
    assert build_graph(TOY, "delaunay_")[0].nnz > A.nnz                   # no cap keeps the outlier edges
    Ar, _ = build_graph(TOY, "radius_8"); assert Ar[4].nnz == 4 and Ar[0].nnz == 1   # 4 spokes ~6.4 um; corner 0 reaches only the interior point
    Ak, _ = build_graph(TOY, "knn_2"); assert (np.diff(Ak.indptr) == 2).all()


def test_adjacency_equals_legacy_inline_graph():
    # the two inline Delaunay-cap adjacencies this module replaced (niche.graph.adjacency, scripts/08_seaad.adjacency) built exactly this matrix
    import scipy.sparse as sp
    from scipy.spatial import Delaunay
    xy = np.random.default_rng(5).uniform(0, 400, (500, 2)); S = Delaunay(xy).simplices; E = np.unique(np.sort(np.vstack([S[:, [0, 1]], S[:, [1, 2]], S[:, [0, 2]]]), 1), axis=0)
    E = E[np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis=1) <= 50.0]; n = len(xy); A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    B, ne = adjacency(xy, 50.0); assert ne == len(E) and (A != B).nnz == 0
    assert (build_graph(xy, "delaunay_50")[0].astype(np.float32) != A).nnz == 0


# ---------------- composition
def test_composition_exclude_and_count():
    A, _ = build_graph(TOY, "delaunay_50"); lab = np.array([0, 0, 1, -1, -1, -1])   # interior point (4) has neighbors with labels 0, 0, 1, -1
    F, deg = neighbor_composition(A, lab, 2, cells=[4]); assert deg[0] == 3 and np.allclose(F[0], [2 / 3, 1 / 3])
    Fc, degc = neighbor_composition(A, lab, 2, cells=[4], mode="count"); assert Fc.shape == (1, 3) and np.allclose(Fc[0], [.5, .25, .25]) and degc[0] == 4
    F0, d0 = neighbor_composition(A, lab, 2, cells=[5]); assert d0[0] == 0 and (F0 == 0).all()   # isolated cell: zero row
    C = neighbor_counts(A, lab, np.array([4]), 2); assert C.dtype == np.float32 and C.tolist() == [[2, 1]]


# ---------------- holdout
@pytest.fixture(scope="module")
def xy():
    return np.random.default_rng(1).uniform(0, 1000, (4000, 2))

def test_tiles_partition(xy):
    t = tile_ids(xy, 5); assert t.shape == (len(xy),) and t.min() >= 0 and t.max() <= 24 and len(np.unique(t)) == 25   # every cell in exactly one of the 5x5 tiles

def test_block_holdout_disjoint_exhaustive(xy):
    t = tile_ids(xy, 5); F = block_folds(xy, repeats=5)
    assert F.shape == (len(xy), 5)
    for r in range(5):
        h = F[:, r]; assert h.mean() >= 0.2 and h.mean() < 0.2 + 0.1       # held out until >= 20 percent
        assert np.array_equal(h, holdout_block(xy, r))                    # deterministic
        for tile in np.unique(t): assert len(set(h[t == tile])) == 1      # whole tiles only
        tr = ~h; assert (h & tr).sum() == 0 and (h | tr).all()            # train/test disjoint and exhaustive
    assert not np.array_equal(F[:, 0], F[:, 1])
    hr = holdout_random(xy, 2); assert hr.sum() == F[:, 2].sum() and not np.array_equal(hr, F[:, 2])

def test_holdout_tiles_and_reference_frame(xy):
    h, tiles = sk.holdout_tiles(xy, 1); t = tile_ids(xy, 5); assert np.array_equal(h, holdout_block(xy, 1)) and np.array_equal(np.unique(t[h]), np.sort(tiles)) and len(set(tiles)) == len(tiles)
    assert np.array_equal(tile_ids(xy, 5, ref=xy), t)                      # reference frame = own bounding box: same tiles
    far = np.array([[-50.0, -50.0], [2000.0, 2000.0]]); assert tile_ids(far, 5, ref=xy).tolist() == [0, 24]   # outside points clip to the corner tiles


def test_leave_one_group_out():
    g = np.array(list("aabbbcccc")); seen = np.zeros(len(g), int)
    for name, tr, te in leave_one_group_out(g):
        assert (tr & te).sum() == 0 and (tr | te).all() and set(g[te]) == {name}; seen += te
    assert (seen == 1).all()                                              # every cell is tested exactly once


# ---------------- ceiling formulas
def test_ceiling_formulas():
    assert reliability(0.5) == pytest.approx(2 / 3) and ceiling(0.5, "r2") == pytest.approx(2 / 3) and ceiling(0.5, "r") == pytest.approx(np.sqrt(2 / 3))
    assert ceiling(0.5, "r", legacy=True) == pytest.approx(2 / 3)         # legacy: reliability for every score type
    assert np.isnan(ceiling(0.0)) and np.isnan(ceiling(-0.2, "r"))
    v = ceiling(np.array([0.2, 0.5, 1.0]), "r"); assert np.allclose(v, np.sqrt([1 / 3, 2 / 3, 1.0]))
    with pytest.raises(ValueError): ceiling(0.5, "rho")
    assert sk.ceiling_bound(0.3) == ceiling(0.3, "r") and sk.bound_from_reliability(reliability(0.3)) == pytest.approx(ceiling(0.3, "r"))


def _contrast_data(nl=40, n_l=400, n_ntc=4000, g=20, sigma=12.0, seed=0):
    rng = np.random.default_rng(seed); E = cen(rng.normal(0, 1, (nl, g)))           # true label effects, unit signal variance
    l = np.r_[np.repeat(np.arange(nl), n_l), np.full(n_ntc, nl)]
    Y = np.vstack([E[np.repeat(np.arange(nl), n_l)], np.zeros((n_ntc, g))]) + rng.normal(0, sigma, (len(l), g))
    Eo = np.stack([Y[l == i].mean(0) - Y[l == nl].mean(0) for i in range(nl)]); return Y, l, nl, E, Eo, sigma ** 2 * (1 / n_l + 1 / n_ntc)

def test_matched_ceiling_known_noise_and_perfect_predictor():
    Y, l, nl, E, Eo, ve = _contrast_data(); g = Y.shape[1]; GS = {"all": np.ones(g, bool)}
    rc, rp = half_rho(Y, l, nl, np.random.default_rng(0), GS, n_half=20)["all"]
    true_rel = 1.0 / (1.0 + ve)                                                  # signal variance 1, noise variance of the full-sample effect = ve
    assert reliability(rc) == pytest.approx(true_rel, abs=0.03)                  # split-half + Spearman-Brown recovers the known reliability
    # perfect predictor (the true effects, no extra noise) against the observed effects
    r = flat_r(cen(E), cen(Eo)); R2 = 1 - ((cen(Eo) - cen(E)) ** 2).sum() / (cen(Eo) ** 2).sum()
    assert r / ceiling(rc, "r") == pytest.approx(1.0, abs=0.06)                  # correlation score / sqrt(reliability)
    assert R2 / ceiling(rc, "r2") == pytest.approx(1.0, abs=0.06)                # R2 score / reliability
    assert R2 == pytest.approx(r ** 2, abs=0.02) and r == pytest.approx(np.sqrt(true_rel), abs=0.03)
    assert r / ceiling(rc, "r", legacy=True) > 1.05                              # the mismatched pairing (r / reliability) overshoots 1: the case the matching removes


def test_composition_split_half_ceiling_known_signal():
    # cells whose neighbors are drawn from a cell-specific type distribution p_i: halves share p_i, so rho > 0 and the matched ceilings order as sqrt(rel) > rel
    rng = np.random.default_rng(3); n, K, m = 3000, 4, 10; P = rng.dirichlet(np.ones(K) * 0.6, n)
    nbr = [np.arange(i * m, (i + 1) * m) for i in range(n)]; labels = np.concatenate([rng.choice(K, size=m, p=P[i]) for i in range(n)])
    out = split_half_ceiling(nbr, labels, K, n_splits=5, seed=0); assert 0 < out["r"] < 1 and out["spearman_brown"] == pytest.approx(2 * out["r"] / (1 + out["r"])) and out["n_cells"] == n
    o_split = split_half_ceiling(nbr, labels, K, n_splits=5, seed=0, order="split"); assert abs(o_split["r"] - out["r"]) < 0.05   # same estimator, other draw order
    holds = np.stack([rng.random(n) < 0.3 for _ in range(3)], 1)
    c2 = split_half_reliability(nbr, labels, K, holds, n_splits=5, seed=0, dtype=np.float64, score="r2"); cr = split_half_reliability(nbr, labels, K, holds, n_splits=5, seed=0, dtype=np.float64, score="r")
    assert len(c2) == 3 and all(np.sqrt(a) == pytest.approx(b) for a, b in zip(c2, cr)) and all(b > a for a, b in zip(c2, cr))


# ---------------- vendored copy / manifest
def test_manifest_matches_files():
    pkg = Path(sk.__file__).resolve().parent; man = json.load(open(pkg / "SPATIALKIT_VERSION"))
    assert man["version"] == sk.__version__
    bad = [f for f, h in man["sha256"].items() if hashlib.sha256((pkg / f).read_bytes()).hexdigest() != h]
    assert not bad, "spatialkit files differ from SPATIALKIT_VERSION (drifted copy, or run `python spatialkit/_manifest.py`): %s" % bad

@pytest.mark.skipif("SPATIALKIT_SRC" not in os.environ, reason="set SPATIALKIT_SRC to the sherlock-spatial/spatialkit directory to compare a vendored copy with the source")
def test_copy_equals_source():
    pkg = Path(sk.__file__).resolve().parent; src = Path(os.environ["SPATIALKIT_SRC"])
    assert (pkg / "SPATIALKIT_VERSION").read_bytes() == (src / "SPATIALKIT_VERSION").read_bytes()
