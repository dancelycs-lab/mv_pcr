"""Maximum signed coverage with sparse updates and exact one-site replacement."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def incidence(i, j, v, n, p):
    # Positive and negative columns are distinct even for the same ray.
    A = csr_matrix((np.ones(len(i), dtype=np.int32), (i, j)), shape=(p, n))
    if A.nnz and A.data.max() != 1:
        raise ValueError("duplicate edge")
    return A, v


def objective(interact, p, tol, mode):
    i, j, d, n = interact
    valid = abs(d) <= tol
    if mode == "hits":
        return incidence(i[valid], j[valid], np.ones(n), n, p)
    if mode != "front":
        raise ValueError(mode)
    eligible = d <= tol
    early = d < -tol
    return incidence(
        np.r_[i[eligible], i[early]],
        np.r_[j[eligible], j[early] + n],
        np.r_[np.ones(n), -np.ones(n)],
        2 * n,
        p,
    )


def euclidean(x, r):
    tree = cKDTree(x)
    edges = tree.sparse_distance_matrix(tree, r, output_type="coo_matrix")
    return incidence(edges.row, edges.col, np.ones(len(x)), len(x), len(x))


def select(A, sign, k, passes=1, check=False):
    # gain[j] is exact even for currently selected rows. Only the columns
    # whose counts cross zero require an update.
    trans = A.T.tocsr()
    counts = np.zeros(A.shape[1], dtype=np.int32)
    gain = A @ sign
    taken = np.zeros(len(gain), bool)

    def move(j, d):
        ids = A.indices[A.indptr[j] : A.indptr[j + 1]]
        counts[ids] += d
        flips = ids[counts[ids] == int(d > 0)]
        for f in flips:
            cols = trans.indices[trans.indptr[f] : trans.indptr[f + 1]]
            gain[cols] -= d * sign[f]
        taken[j] = d > 0
        if check:
            assert counts.min() >= 0
            np.testing.assert_array_equal(gain, A @ (sign * (counts == 0)))

    def best():
        return np.argmax(np.where(taken, -np.inf, gain))

    ids = []
    for _ in range(k):
        j = best()
        ids.append(j)
        move(j, 1)
    before = sign[counts > 0].sum()
    initial = np.array(ids)
    for _ in range(passes):
        for pos, j in enumerate(ids):
            move(j, -1)
            a = best()
            if gain[a] <= gain[j]:
                a = j
            ids[pos] = a
            move(a, 1)
    final = sign[counts > 0].sum()
    assert final >= before and taken.sum() == k
    return initial, np.array(ids), before, final


def fps(p, k):
    dist = np.full(len(p), np.inf)
    j = np.argmin(np.sum((p - p.mean(0)) ** 2, axis=1))
    out = []
    for _ in range(k):
        out.append(j)
        q = p - p[j]
        dist = np.minimum(dist, np.einsum("ij,ij->i", q, q))
        j = dist.argmax()
    return np.array(out)


def protected(A, sign, p, seed, passes=1, verify=False):
    """One-site exchanges preserving the seed net's covering and packing radii."""
    tree = cKDTree(p)
    ids = seed.copy()
    core = cKDTree(p[ids])
    rho = core.query(p)[0].max()
    delta = core.query(p[ids], k=2)[0][:, 1].min()
    assert 0 < rho <= delta + 1e-7
    # Columns = observed points within rho or strictly inside the delta exclusion ball.
    edges = tree.sparse_distance_matrix(tree, max(rho, delta) + 1.0e-7, output_type="coo_matrix")

    def matrix(valid):
        return csr_matrix(
            (np.ones(valid.sum(), np.int32), (edges.row[valid], edges.col[valid])),
            shape=(len(p), len(p)),
        )

    C = matrix(edges.data <= rho + 1.0e-7)
    P = matrix(edges.data < delta - 1.0e-7)

    def neighbors(M, j):
        return M.indices[M.indptr[j] : M.indptr[j + 1]]

    def totals(M):
        return M[ids].sum(axis=0).A1

    hits, cover, excluded = map(totals, [A, C, P])
    initial = sign[hits > 0].sum()
    # Cached marginal gains, updated only on first insertion or last removal.
    rev = A.T.tocsr()
    gain = A @ (sign * (hits == 0))

    def update(j, d):
        c = neighbors(A, j)
        hits[c] += d
        cover[neighbors(C, j)] += d
        excluded[neighbors(P, j)] += d
        for f in c[hits[c] == int(d > 0)]:
            gain[neighbors(rev, f)] -= d * sign[f]

    for _ in range(passes):
        for pos, j in enumerate(ids):
            update(j, -1)
            cells = neighbors(C, j)
            orphan = cells[cover[cells] == 0]
            # Each omitted seed is itself an orphan when rho < delta.
            if len(orphan):
                feas = neighbors(C, orphan[0])
                feas = feas[(excluded[feas] == 0) & (gain[feas] > gain[j])]
                if len(feas) and len(orphan) > 1:
                    valid = C[feas][:, orphan].getnnz(axis=1) == len(orphan)
                    feas = feas[valid]
            else:
                feas = np.flatnonzero((excluded == 0) & (gain > gain[j]))
            a = feas[gain[feas].argmax()] if len(feas) else j
            ids[pos] = a
            update(a, 1)
            if verify:
                assert min(cover) >= 1 and max(excluded[ids]) == 1
                np.testing.assert_array_equal(gain, A @ (sign * (hits == 0)))
    new = cKDTree(p[ids])
    end = sign[hits > 0].sum()
    new_rho = new.query(p)[0].max()
    new_delta = new.query(p[ids], k=2)[0][:, 1].min()
    assert new_rho <= rho + 1.0e-6 and new_delta >= delta - 1.0e-6 and end >= initial
    return ids, dict(
        start_correct=initial,
        end_correct=end,
        rho=rho,
        end_rho=new_rho,
        delta=delta,
        end_delta=new_delta,
        changed=(ids != seed).sum(),
    )
