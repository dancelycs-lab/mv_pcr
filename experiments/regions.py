"""Independent local geometry diagnostics from held-out surfaces, not prediction masks."""

from zipfile import ZipFile
import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from compare import EXT
from compare import manifest, OUT, DATA, sensor
from rig import rig, cloud, samples, interactions
from public import PUBLIC, infer
from analyze import groupname
import scene_io as reader


def adjacent(valid, depth, x=None, n=None):
    edge = np.zeros(valid.shape, bool)
    fold = np.zeros_like(edge)
    for axis in [0, 1]:
        a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        ok = valid[a] & valid[b]
        jump = ok & (abs(depth[a] - depth[b]) > 150)
        edge[a] |= jump
        edge[b] |= jump
        if x is not None:
            kink = (
                ok
                & (np.linalg.norm(x[a] - x[b], axis=-1) < 70)
                & (abs((n[a] * n[b]).sum(2)) < np.cos(np.pi / 4))
            )
            fold[a] |= kink
            fold[b] |= kink
    return edge, fold


def reference(gt, cam, shape=(120, 160)):
    h, w = shape
    o, x, _ = cloud(gt, cam, shape, 0.0, np.random.default_rng(1))
    direction = cam[1] - o
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    frame = np.stack([right, np.cross(direction, right), direction])
    c = (x - o) @ frame.T
    u, v = np.rint(c[:, :2] * 0.62 * w / c[:, 2:] + [w / 2 - 0.5, h / 2 - 0.5]).astype(int).T
    ok = np.zeros(shape, bool)
    ok[v, u] = True
    assert ok.sum() == len(x)
    ray = x - o
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    q = np.column_stack([np.broadcast_to(o, x.shape), ray]).astype("f")
    g = gt.cast_rays(q, nthreads=2)
    n = g["primitive_normals"].numpy().astype(float)
    depth = np.zeros(shape)
    points = np.zeros((*shape, 3))
    normals = points.copy()
    points[v, u] = x
    normals[v, u] = n
    depth[v, u] = c[:, 2]
    edge, fold = adjacent(ok, depth, points, normals)
    near = np.zeros(len(x), bool)
    for sign in [-1, 1]:
        r = np.column_stack([x + 2 * sign * n, sign * n]).astype("f")
        hit = gt.cast_rays(r, nthreads=2)
        t = hit["t_hit"].numpy() + 2
        n2 = hit["primitive_normals"].numpy()
        near |= (t >= 10) & (t <= 80) & (abs((n * n2).sum(1)) >= np.cos(np.deg2rad(25)))
    return (
        (o, x, n),
        dict(edge=edge[v, u], fold=fold[v, u] & ~edge[v, u], parallel=near),
        (depth, v, u),
    )


def real_masks(row):
    ds = row.dataset
    fs = DATA / (
        "RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip"
        if ds == "rgbd"
        else f"3RScan/{row.unit}/sequence.zip"
    )
    masks = []
    with ZipFile(fs) as z:
        if ds == "rgbd":
            files = sorted(
                f for f in z.namelist() if f.startswith(f"RGBDScenesV2/data/{row.unit}/depth_")
            )
            num = len(files)
        else:
            num = reader.info(z)[0]
        for i in reader.frame_indices(row, num)[1::2]:
            fn = files[i] if ds == "rgbd" else f"frame-{i:06d}.depth.pgm"
            d = cv2.imdecode(np.frombuffer(z.read(fn), np.uint8), -1).astype("d")[4:-4:8, 4:-4:8]
            ok = (d > 0) & (d < 65535)
            masks.append(adjacent(ok, d)[0][ok])
    return dict(edge=np.concatenate(masks))


def measure(views, regions, y, n, r=150, tol=20):
    _, j, d, m = interactions(views, y, n, r)
    first = np.full(m, np.inf)
    np.minimum.at(first, j, d)
    dist = cKDTree(y).query(np.vstack([q for o, q, b in views]))[0]
    records = []
    for name, mask in regions.items():
        assert len(mask) == len(first)
        good = np.abs(first[mask]) <= tol
        records.append(
            dict(
                region=name,
                rays=int(mask.sum()),
                correct=good.mean() if len(good) else np.nan,
                early=(first[mask] < -tol).mean() if len(good) else np.nan,
                mean_mm=dist[mask].mean() if len(good) else np.nan,
            )
        )
    return records, first


def run():
    rows = []
    root = OUT / "confirm" / "400"
    for ds, name, row in manifest("confirm"):
        if ds == "replica":
            gt, _, te = rig(name)
            results = [reference(gt, c) for c in te]
            views = [a[0] for a in results]
            regions = {key: np.concatenate([a[1][key] for a in results]) for key in results[0][1]}
            z, v, u = results[1][2]
            images = dict(depth=z)
            for key, mask in results[1][1].items():
                im = np.zeros(z.shape, bool)
                im[v, u] = mask
                images[key] = im
        else:
            views = sensor(row)[1]
            regions = real_masks(row)
        for noise in [0, 2] if ds == "replica" else [0]:
            for sub in ["public", "blocks"]:
                with np.load(root / sub / f"{name}_{noise}.npz") as raw:
                    for method in raw.files:
                        y = raw[method]
                        stats, err = measure(views, regions, y[:, :3], y[:, 3:])
                        for r in stats:
                            rows.append(
                                dict(
                                    dataset=ds,
                                    scene=name,
                                    group=groupname(name),
                                    noise=noise,
                                    method=method,
                                    **r,
                                )
                            )
                        if ds == "replica" and noise == 2:
                            start = len(views[0][1])
                            im = np.full(z.shape, np.nan)
                            im[v, u] = err[start : start + len(v)]
                            images[method] = im
        if ds == "replica":
            np.savez_compressed(EXT / (name + "_views.npz"), **images)
        print(name, {k: int(m.sum()) for k, m in regions.items()}, flush=True)
        pd.DataFrame(rows).to_csv(EXT / "regions.csv", index=False)
    t = pd.DataFrame(rows)
    a = (
        t.groupby(["dataset", "method", "region", "group"])[["correct", "early", "mean_mm"]]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
    )
    a.to_csv(EXT / "regions_summary.csv")
    print(a.correct.unstack(1).round(4))


def controlled():
    rows = []
    for name in ["plate20", "plate40", "plate80", "fold45", "fold90", "fold120"]:
        gt, tr, te = rig(name)
        views = [cloud(gt, c, (120, 160), 0.0, np.random.default_rng(1)) for c in te]
        q = np.vstack([x for _, x, _ in views])
        if name.startswith("plate"):
            side = int(name[5:]) / 2
            masks = {"face1": abs(q[:, 1] - side) < 0.1, "face2": abs(q[:, 1] + side) < 0.1}
        else:
            masks = {"crease": np.hypot(q[:, 0], q[:, 1]) <= 50}
        for noise in [0, 2]:
            rng = np.random.default_rng(204)
            train = [cloud(gt, c, (36, 48), noise, rng) for c in tr]
            p, n = samples(train)
            for mode in PUBLIC + ["blocks"]:
                if mode == "blocks":
                    # Use the frozen mechanism, with the controlled-scene scale.
                    from candidate import blocks
                    from signed import fps, objective

                    A, s = objective(interactions(train, p, n, 110.0), len(p), 8.0, "front")
                    idx, _ = blocks(A, s, p, n, fps(p, 200), 110.0, 8.0)
                    y, b = p[idx], n[idx]
                else:
                    y, b, _, _ = infer(mode, p, n, 200)
                assert len(y) == 200
                stats, err = measure(views, masks, y, b, 110, 8)
                rows.append(
                    dict(
                        scene=name,
                        noise=noise,
                        method=mode,
                        region="thin" if len(masks) == 2 else "crease",
                        correct=min(s["correct"] for s in stats),
                        mean_mm=max(s["mean_mm"] for s in stats),
                        counts=sum(s["rays"] for s in stats),
                    )
                )
        print(name, flush=True)
        pd.DataFrame(rows).to_csv(EXT / "shapes.csv", index=False)
    t = pd.DataFrame(rows)
    assert t.correct.notna().all()
    s = t.groupby(["method", "region"])[["correct", "mean_mm"]].mean()
    s.to_csv(EXT / "shapes_summary.csv")
    print(s.correct.unstack().round(4))


if __name__ == "__main__":
    import sys

    if "shapes" in sys.argv:
        controlled()
    else:
        run()
