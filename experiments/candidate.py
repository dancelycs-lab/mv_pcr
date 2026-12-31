"""Block exchanges with independent interpolation witnesses. No test observations consumed."""

from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d
from rig import interactions, samples, scene_mesh
from signed import fps, objective, protected


class Witness:
    def __init__(self, p, n, r, t):
        self.p, self.n, self.r, self.t = p, n, r, t
        self.tree = cKDTree(p)
        self.samples = p.astype("f")
        self.count = 0

    def __call__(self, idx):
        self.count += 1
        p, n, r, t = self.p, self.n, self.r, self.t
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p[idx]))
        cloud.normals = o3d.utility.Vector3dVector(n[idx])
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            cloud, o3d.utility.DoubleVector([r, 2 * r, 4 * r])
        )
        if not len(mesh.triangles):
            return 0.0
        dist = (
            scene_mesh(mesh.vertices, mesh.triangles)
            .compute_distance(self.samples, nthreads=2)
            .numpy()
        )
        # Bounded support for both distance directions. No sampled ground truth.
        recall = np.mean(np.maximum(0.0, 1.0 - (dist / (2 * t)) ** 2), dtype="d")
        a, b, c = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        # Symmetric three-point quadrature, with a tangential support limit.
        q = np.stack([a, b, c]) * 0.5 + (a + b + c) / 6
        d, i = self.tree.query(q)
        error = np.abs(np.einsum("ijk,ijk->ij", q - p[i], n[i]))
        support = np.maximum(0.0, 1.0 - (error / (2 * t)) ** 2) * (d <= r)
        prec = np.average(support.mean(0), weights=area)
        return 2 * prec * recall / max(1.0e-12, prec + recall)


def blocks(A, sign, p, n, seed, r=150.0, t=20.0, verify=False):
    # Every accepted state is feasible in the original FPS net.
    geom = Witness(p, n, r, t)
    start = best = geom(seed)
    ids = seed.copy()
    trg, info = protected(A, sign, p, seed)

    def count(x):
        return sign[A[x].getnnz(axis=0) > 0].sum()

    f0 = f = count(ids)
    initial, final = info["rho"], info["delta"]
    accepted = 0
    changed = np.flatnonzero(trg != ids)

    def search(pos):
        nonlocal ids, best, f, accepted
        if not len(pos):
            return
        trial = ids.copy()
        trial[pos] = trg[pos]
        score = count(trial)
        if score > f:
            tree = cKDTree(p[trial])
            if (
                tree.query(p[trial], k=2)[0][:, 1].min() >= final - 1.0e-7
                and tree.query(p)[0].max() <= initial + 1.0e-7
            ):
                v = geom(trial)
                if v >= best:
                    accepted += 1
                    ids, best, f = trial, v, score
                    return
        if len(pos) > 1:
            mid = len(pos) // 2
            search(pos[:mid])
            search(pos[mid:])

    # Small groups avoid cancellation between local surface improvements and damage.
    for j in range(0, len(changed), 8):
        search(changed[j : j + 8])
    assert best >= start and f >= f0
    return ids, dict(
        train_witness=best,
        seed_witness=start,
        accepted=accepted,
        mesh_evals=geom.count,
        changed=(seed != ids).sum(),
        start_count=f0,
        end_count=f,
        rho=initial,
        delta=final,
    )


def solve(train, k, mode):
    t0 = perf_counter()
    p, n = samples(train)
    seed = fps(p, k)
    inter = interactions(train, p, n, 150.0)
    A, s = objective(inter, len(p), 20.0, "front")
    idx, info = blocks(A, s, p, n, seed)
    yield mode, p[idx], n[idx], dict(sec=perf_counter() - t0, **info)
