"""First-hit and ball-pivoting metrics, with distances in millimetres."""

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from rig import interactions, scene_mesh


def scores(views, p, n, r, tol):
    _, j, d, m = interactions(views, p, n, r)
    z = np.full(m, np.inf)
    np.minimum.at(z, j, d)
    ok = abs(z) <= tol
    per = np.split(ok, np.cumsum([len(x) for _, x, _ in views])[:-1])
    points = np.vstack([x for _, x, _ in views])
    dist = cKDTree(p).query(points)[0]
    return dict(
        correct=ok.mean(),
        early=(z < -tol).mean(),
        miss=np.isinf(z).mean(),
        late=((z > tol) & np.isfinite(z)).mean(),
        worst=min(a.mean() for a in per),
        mean_mm=dist.mean(),
        p95_mm=np.quantile(dist, 0.95),
    )


def quality(p, n, r, tol, gt, obs):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    pc.normals = o3d.utility.Vector3dVector(n)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pc, o3d.utility.DoubleVector([r, 2 * r, 4 * r])
    )
    if not len(mesh.triangles):
        return dict(triangles=0, precision=0.0, recall=0.0, f1=0.0)
    approx = scene_mesh(mesh.vertices, mesh.triangles)
    o3d.utility.random.seed(4001)
    samples = np.asarray(mesh.sample_points_uniformly(20000).points).astype("f")
    a = gt.compute_distance(samples, nthreads=2).numpy()
    b = approx.compute_distance(obs, nthreads=2).numpy()
    P = (a <= tol).mean()
    R = (b <= tol).mean()
    return dict(
        triangles=len(mesh.triangles),
        precision=P,
        recall=R,
        f1=2 * P * R / max(P + R, 1e-12),
        precision_mean_mm=a.mean(),
        recall_mean_mm=b.mean(),
    )
