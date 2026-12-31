"""Multi-view depth observations for local geometry tests. All distances in millimetres."""

import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d
import scene_io as reader
from scene_io import DATA


def scene_mesh(vertices, faces):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(
        np.ascontiguousarray(vertices, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.uint32),
    )
    return scene


def rig(name):
    if name.startswith("plate"):
        # Thin slab observed from both sides.
        thickness = int(name[5:])
        mesh = o3d.geometry.TriangleMesh.create_box(1400.0, float(thickness), 950.0)
        mesh.translate(-mesh.get_center())
        scene = scene_mesh(mesh.vertices, mesh.triangles)
        cameras = [
            (np.array([x, s * 1250.0, z]), np.zeros(3))
            for x, z in [(-420, 0), (-205, 80), (0, 0), (225, -80), (420, 0)]
            for s in [-1, 1]
        ]
        return scene, cameras[0:2] + cameras[4:6] + cameras[8:], cameras[2:4] + cameras[6:8]
    if name.startswith("fold"):
        a = np.deg2rad(int(name[4:]) / 2)
        verts = np.array(
            [
                [x * 800 * np.cos(a), -abs(x) * 800 * np.sin(a), z]
                for x in [-1, 0, 1]
                for z in [-520, 520]
            ]
        )
        scene = scene_mesh(verts, [[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
        cams = [
            (np.array([x, -1630.0, z]), np.array([0, -220.0, 0]))
            for x, z in [(-390, 0), (-180, 140), (0, 0), (150, -140), (390, 0)]
        ]
        return scene, cams[::2], cams[1::2]
    vertices, tri = reader.geometry(DATA / "Replica-Dateset" / name / "mesh.ply")
    scene = scene_mesh(vertices, tri)
    low, high = np.percentile(vertices, [1, 99], axis=0)
    # Find a clear horizontal baseline near room center using mesh clearance only.
    p = (low + high) / 2
    grid = p + np.array([[x, y, 0] for x in [-700, 0, 700] for y in [-700, 0, 700]])
    offsets = np.array([[x, 0, 0] for x in np.linspace(-480, 480, 9)])
    opts = grid[:, None] + offsets
    dist = scene.compute_distance(opts.astype("f")).numpy()
    center = grid[dist.min(1).argmax()]
    cams = [(center + off, center + np.array([0, 2200, -500.0])) for off in offsets]
    return scene, cams[::2], cams[1::2]


def cloud(scene, cam, shape, noise, rng):
    origin, target = cam
    h, w = shape
    v, u = np.indices(shape)
    z = target - origin
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    dirs = z + ((u + 0.5 - w / 2)[..., None] * x + (v + 0.5 - h / 2)[..., None] * y) / (0.62 * w)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(origin, dirs.shape), dirs], axis=-1)
    gt = scene.cast_rays(rays.astype("f"), nthreads=2)["t_hit"].numpy().astype(float)
    ok = np.isfinite(gt) & (gt > 150) & (gt < 8000)
    gt = np.where(ok, gt, 0)
    point = origin + dirs * (gt + rng.normal(0, noise, shape))[..., None]

    # One-sided finite differences avoid crossing most depth steps.
    def tangent(axis):
        delta = []
        for sign in [-1, 1]:
            d = np.roll(point, -sign, axis=axis) - point
            length = np.linalg.norm(d, axis=-1)
            length[~np.roll(ok, -sign, axis=axis)] = np.inf
            if axis == 0:
                length[-1 if sign == 1 else 0, :] = np.inf
            else:
                length[:, -1 if sign == 1 else 0] = np.inf
            delta.append((sign * d, length))
        # Keep the depth ray, but reject its normal if either axis has no valid neighbor.
        (left, dl), (right, dr) = delta
        t = np.where((dl < dr)[..., None], left, right)
        t[~np.isfinite(np.minimum(dl, dr))] = 0.0
        return t

    normals = np.cross(tangent(1), tangent(0))
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    normals[(normals * dirs).sum(-1) > 0] *= -1
    return origin, point[ok], normals[ok]


def generate(name, noise, seed=204):
    scene, train, test = rig(name)
    rng = np.random.default_rng(seed)
    return [cloud(scene, c, (36, 48), noise, rng) for c in train], [
        cloud(scene, c, (60, 80), 0.0, rng) for c in test
    ]


def samples(views):
    p = np.vstack([x for _, x, _ in views])
    n = np.vstack([n for _, _, n in views])
    keep = np.linalg.norm(n, axis=1) > 0.99
    return p[keep], n[keep]


def interactions(views, p, n, r):
    """Sparse, two-sided ray/disk intersections. Positive offset is behind the observation."""
    rows, cols, depth = [], [], []
    start = 0
    for origin, x, _ in views:
        ray = x - origin
        distance = np.linalg.norm(ray, axis=1)
        ray /= distance[:, None]
        delta = p - origin
        length = np.linalg.norm(delta, axis=1)
        # Exact angular bound for the bounding sphere, including grazing rays.
        radii = 2 * np.sin(0.5 * np.arcsin(np.minimum(1, r / length)))
        radii[length <= r] = 2.01
        neighbors = cKDTree(ray).query_ball_point(delta / length[:, None], radii + 1e-10)
        i = np.repeat(np.arange(len(p)), [len(v) for v in neighbors])
        j = np.concatenate(neighbors).astype(int)
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        denom = dot(n[i], ray[j])
        t = dot(n[i], delta[i]) / np.where(abs(denom) > 1.0e-9, denom, np.inf)
        offset = ray[j] * t[:, None] - delta[i]
        ok = (t > 0) & (dot(offset, offset) <= r * r)
        rows.append(i[ok])
        cols.append(j[ok] + start)
        depth.append(t[ok] - distance[j[ok]])
        start += len(x)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(depth), start
