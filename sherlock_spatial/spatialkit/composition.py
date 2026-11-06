"""Neighborhood composition: for each cell, the fraction of its graph neighbors of each cell type. mode='exclude' (the 4480 reporting default) drops neighbors without an
annotation (label < 0) and renormalizes over annotated neighbors; cells with no annotated neighbor get a zero row and degree 0."""
import numpy as np, scipy.sparse as sp

def neighbor_composition(A, labels, n_types, cells=None, mode="exclude"):
    """A: CSR adjacency; labels: int array (-1 = unannotated); returns (fractions [len(cells) x n_types], annotated-neighbor counts)."""
    labels = np.asarray(labels); cells = np.arange(A.shape[0]) if cells is None else np.asarray(cells)
    ok = labels >= 0; T = sp.csr_matrix((np.ones(ok.sum()), (np.where(ok)[0], labels[ok])), shape=(len(labels), n_types))
    C = (A[cells] @ T).toarray(); deg = C.sum(1)
    if mode == "count":    # unannotated neighbors counted as one extra 'unlabeled' column
        U = np.asarray(A[cells] @ (~ok).astype(float)).ravel(); C = np.c_[C, U]; deg = C.sum(1)
    return C / np.maximum(deg[:, None], 1), deg
