"""Render manuscript illustrations directly from geometry and saved selections."""

import numpy as np
import open3d as o3d
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from paper_panels import HITS
from recent import ROOT, SEEDS
from regions import reference
from compare import OUT, inputs
from rig import scene_mesh, interactions, samples, rig

ORIGINAL = dict(
    gt="Reference",
    fps="FPS",
    wse="WSE",
    wlop="WLOP",
    wpd="WPD",
    fusion="Fusion",
    lds="LDS-Hilbert",
    blocks="Proposed",
)


def render(gt, c):
    o, t = c
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=float(2 * np.rad2deg(np.arctan(0.5 / 0.62))),
        center=t.astype("f"),
        eye=o.astype("f"),
        up=np.array([0, 0, 1], dtype="f"),
        width_px=640,
        height_px=480,
    )
    raw = rays.numpy()
    # Match the camera frame of the numerical test exactly.
    h, w = 480, 640
    z = t - o
    z /= np.linalg.norm(z)
    a = np.cross(z, [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    v, u = np.indices((h, w))
    d = z + ((u + 0.5 - w / 2)[..., None] * a + (v + 0.5 - h / 2)[..., None] * b) / (0.62 * w)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    raw[..., 3:] = d
    q = gt.cast_rays(rays, nthreads=2)
    depth = q["t_hit"].numpy()
    normal = q["primitive_normals"].numpy().copy()
    normal[(normal * d).sum(2) > 0] *= -1
    source = -z - 0.5 * a - 0.7 * b
    diffuse = np.clip(normal @ (source / np.linalg.norm(source)), 0, 1)
    sky = np.clip(-normal @ b, 0.0, 1.0)
    sh = 0.22 + 0.66 * diffuse + 0.12 * sky
    intensity = np.clip(sh[..., None] * [0.93, 0.97, 1.0], 0, 1)
    intensity[(depth < 150) | (depth > 8000)] = [0.07, 0.11, 0.15]
    return intensity, depth

LABELS = dict(
    list(ORIGINAL.items())[:-1],
    flash="FlashFPS",
    mfcm_u="MFCM-U",
    vpfs="VPFS",
    vpfs_r="VPFS-R",
    blocks="Ours",
)

DEST = OUT.parents[1] / "results/figures"
DEST.mkdir(exist_ok=True, parents=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "font.size": 9,
        "mathtext.fontset": "stix",
    }
)
colors = HITS
CACHE = OUT.parents[1] / "results/figures/cache"
CACHE.mkdir(parents=True, exist_ok=True)


def draw(fig, name):
    fig.savefig(DEST / (name + ".pdf"), bbox_inches="tight", pad_inches=0.02, dpi=350)
    plt.close(fig)


def mesh(z):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(z[:, :3]))
    pc.normals = o3d.utility.Vector3dVector(z[:, 3:])
    b = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pc, o3d.utility.DoubleVector([150.0, 300.0, 600.0])
    )
    return np.asarray(b.vertices).copy(), np.asarray(b.triangles).copy()


def arrays(name, k, noise=2, ds="replica"):
    a = {}
    for group in ("blocks", "public"):
        with np.load(OUT / f"confirm/{k}/{group}/{name}_{noise}.npz") as z:
            a.update({m: z[m] for m in z.files})
    with np.load(ROOT / ds / f"{name}_{noise}_{k}.npz") as z:
        for method in ("flash", "mfcm_u"):
            a[method] = z[f"{method}_{SEEDS[0]}"]
    with np.load(ROOT.parent / "progressive" / ds / f"{name}_{noise}_{k}.npz") as z:
        for method in ("vpfs", "vpfs_r"):
            a[method] = z[f"{method}_{SEEDS[0]}"]
    return a


def errors(arr, view, zvu, r=150):
    depth, v, u = zvu
    _, j, d, m = interactions([view], arr[:, :3], arr[:, 3:], r)
    err = np.full(m, np.inf)
    np.minimum.at(err, j, d)
    cls = np.select([err < -20, np.isinf(err), err > 20], [1, 3, 2], 0)
    image = np.ones((*depth.shape, 3))
    image[v, u] = np.array([matplotlib.colors.to_rgb(c) for c in colors])[cls]
    return image, 100 * (cls == 0).mean()


def teaser(name="office_3"):
    """Per-view diagnostics on a common reference surface. No reference in selection."""
    import pandas as pd
    from matplotlib.patches import Rectangle
    from signed import objective, select

    tr, _, gt = list(inputs("replica", name, None))[1][1:]
    p, n = samples(tr)
    mat, sign = objective(interactions(tr, p, n, 150), len(p), 20, "front")
    idx = select(mat, sign, 400)[1]
    data = arrays(name, 400)
    data["unconstrained"] = np.c_[p[idx], n[idx]]
    cam = rig(name)[2][1]
    (o, x, normal), _, (depth, v, u) = reference(gt, cam, (360, 480))
    mask = depth > 0
    direction = x - o
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    normal[(normal * direction).sum(1) > 0] *= -1
    light = np.array([-0.5, -0.79, 1.35])
    light /= np.linalg.norm(light)
    lum = (
        0.37 + 0.52 * np.clip(normal @ light, 0, 1) + 0.11 * np.maximum(0, normal[:, 2])
    )

    # The same grey clay reference and illumination are used in both rows.
    def paint(colors, contrast=1.0):
        image = np.ones((*mask.shape, 3))
        image[v, u] = np.clip((1 - contrast * (1 - lum[:, None])) * colors, 0, 1)
        return image

    base = np.array([0.99, 0.99, 0.99])
    loss = np.array([0.98, 0.135, 0.08])
    palette = np.array([matplotlib.colors.to_rgb(c) for c in HITS])
    # Use the same Euclidean ray range as the first-hit test, in metres.
    ranges = np.linalg.norm(x - o, axis=1) / 1000
    lo, hi = np.floor(10 * ranges.min()) / 10, np.ceil(10 * ranges.max()) / 10
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "range_gray", ["#191919", "#f1f1f1"]
    )
    range_image = np.ones_like(paint(base))
    range_image[v, u] = cmap((ranges - lo) / (hi - lo))[:, :3]

    # Place the key below both rows without changing the aspect of the views.
    height = 2.62 * 72
    footer = 14
    width = 7.05 * 72
    fig = plt.figure(figsize=(width / 72, (height + footer) / 72))

    def ycoord(y):
        return (y * height + footer) / (height + footer)

    rows = []
    labels = {
        "ref": "Reference",
        "wpd": "WPD (2025)",
        "flash": "FlashFPS (2026)",
        "mfcm_u": "MFCM-U (2026)",
        "blocks": "Ours",
    }

    def label(x, y, s, **kw):
        fig.text(x, ycoord(y), s, ha="center", va="center", **kw)

    # Evaluate the internal ablation on the same rays for the ablation section.
    for j, m in enumerate([*labels, "unconstrained"]):
        left = 0.002 + j * 0.2
        if m in labels:
            label(left + 0.097, 0.966, labels[m], fontsize=9.35, weight="bold")
        if j == 0:
            images = [paint(base), range_image]
        else:
            z = data[m]
            assert z.shape == (400, 6) and len(np.unique(z[:, :3], axis=0)) == 400
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(z[:, :3]))
            pc.normals = o3d.utility.Vector3dVector(z[:, 3:])
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pc, o3d.utility.DoubleVector([150.0, 300.0, 600.0])
            )
            dist = (
                scene_mesh(mesh.vertices, mesh.triangles)
                .compute_distance(x.astype("f"), nthreads=2)
                .numpy()
            )
            supported = dist <= 20
            expected = np.full(len(x), np.inf)
            # Small batches limit memory while retaining all valid reference rays.
            for a in range(0, len(x), 16000):
                chunk = slice(a, a + 16000)
                _, i, d, _ = interactions(
                    [(o, x[chunk], normal[chunk])], z[:, :3], z[:, 3:], 150.0
                )
                np.minimum.at(expected[chunk], i, d)
            classes = np.select(
                [expected < -20, np.isinf(expected), expected > 20], [1, 3, 2], 0
            )
            rows.append(
                dict(
                    scene=name,
                    view=2,
                    noise_mm=2,
                    points=400,
                    method=m,
                    seed=SEEDS[0] if m in ["flash", "mfcm_u"] else None,
                    valid=len(x),
                    recovered=int(supported.sum()),
                    correct=int((classes == 0).sum()),
                    recall=100 * supported.mean(),
                    accuracy=100 * (classes == 0).mean(),
                )
            )
            if m not in labels:
                ablation = rows.pop()
                continue
            images = [
                paint(np.where(supported[:, None], base, loss)),
                paint(palette[classes], 0.14),
            ]
        for r, image in enumerate(images):
            y = 0.538 - r * 0.468
            ax = fig.add_axes([left, ycoord(y), 0.194, 0.391 * height / (height + footer)])
            ax.axis("off")
            ax.imshow(image, interpolation="none")
    for r, metric in enumerate(["recall", "accuracy"]):
        best = max(row[metric] for row in rows)
        y = 0.538 - r * 0.468
        for j, row in enumerate(rows, 1):
            left = 0.002 + j * 0.2
            value = row[metric]
            label(
                left + 0.097,
                y - 0.033,
                f"{value:.1f}%",
                fontsize=9.0,
                weight="bold" if value == best else "normal",
            )

    label(0.099, 0.5, "Mesh recall", fontsize=9, weight="bold")
    label(0.099, 0.037, "First-hit accuracy", fontsize=9, weight="bold")

    # One horizontal key. Positions and swatch sizes are in typographic points.
    key_y = 5 / (height + footer)

    def text_at(x, text, bold=False):
        fig.text(
            x / width, key_y, text, ha="left", va="center", fontsize=8.6,
            weight="bold" if bold else "normal",
        )

    def key(x, color, text):
        fig.add_artist(
            Rectangle(
                (x / width, key_y - 3.2 / (height + footer)),
                6.4 / width, 6.4 / (height + footer),
                transform=fig.transFigure, facecolor=color, edgecolor="none",
            )
        )
        text_at(x + 9.4, text)

    text_at(4, "Range (m)", True)
    text_at(46, f"{lo:.1f}")
    scale = fig.add_axes([60 / width, key_y - 2.7 / (height + footer),
                          38 / width, 5.4 / (height + footer)])
    scale.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto",
                 interpolation="none")
    scale.set_axis_off()
    text_at(101, f"{hi:.1f}")
    text_at(133, "Mesh", True)
    key(160, "#bdbdbd", "Within 20 mm")
    key(228, loss, "Beyond 20 mm")
    text_at(311, "First hit", True)
    for pos, color, term in zip(
        [349, 395, 435, 471], palette, ["Correct", "Early", "Late", "Miss"]
    ):
        key(pos, color, term)
    scores = pd.DataFrame(rows)
    folder = ROOT.parent / "progressive"
    scores.to_csv(folder / "teaser.csv", index=False)
    pd.DataFrame([ablation, rows[-1]]).to_csv(
        folder / "teaser_ablation.csv", index=False
    )
    print(scores.to_string(index=False))
    draw(fig, "Fig1")


def prepare_gallery():

    name = "apartment_1"
    gt, _, te = rig(name)
    cam = te[1]
    img, ref_depth = render(gt, cam)
    data = arrays(name, 800)
    import pandas as pd

    scores = (
        pd.concat(
            [
                pd.read_csv(ROOT.parent / "extension/budgets.csv"),
                pd.read_csv(ROOT.parent / "progressive/runs.csv", low_memory=False)
                .query("seed==1701 and dataset=='replica'")
                .assign(noise=lambda x: x.noise.astype(int)),
                pd.read_csv(ROOT / "runs.csv").query(
                    "seed==1701"
                ),
            ]
        )
        .query("scene==@name and noise==2 and budget==800")
        .set_index("method")
        .f1
    )
    assert len(scores) == 11
    record = ROOT.parent / "progressive/mesh_gallery.csv"
    if record.exists():
        frozen = pd.read_csv(record, index_col=0).f1
        np.testing.assert_allclose(scores.loc[frozen.index], frozen, atol=1.0e-10)
    else:
        scores.to_csv(record)
    views = {"ref_depth": ref_depth, "gt": img}
    for m in LABELS:
        if m == "gt":
            continue
        vertices, faces = mesh(data[m])
        np.testing.assert_allclose(vertices, data[m][:, :3])
        views[m], views[m + "_depth"] = render(scene_mesh(vertices, faces), cam)
    np.savez_compressed(CACHE / "render.npz", **views)
    print("Apartment 1 geometry and 11 F1 scores checked", flush=True)


def measured(ds):
    from compare import manifest, sensor, DATA
    import scene_io as reader
    from zipfile import ZipFile
    import cv2

    # Select a representative overlap using the full unselected input, never the output scores.
    from scipy.spatial import cKDTree
    import pandas as pd

    candidates = []
    for dataset, name, row in manifest("confirm"):
        if dataset != ds:
            continue
        train, test = sensor(row)
        tree = cKDTree(samples(train)[0])
        v = test[1]
        overlap = (tree.query(v[1])[0] <= 150).mean()
        candidates.append((overlap, name, v, row))
    candidates.sort(key=lambda t: t[:2])
    _, name, view, row = candidates[len(candidates) // 2]
    record = ROOT.parent / f"audit/{ds}_views.csv"
    if record.exists():
        assert name == pd.read_csv(record).query("selected").scene.item()
    else:
        pd.DataFrame(
            [dict(scene=n, overlap=f, selected=n == name) for f, n, _, _ in candidates]
        ).to_csv(record, index=False)
    rgbd = ds == "rgbd"
    path = DATA / (
        "RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip"
        if rgbd
        else f"3RScan/{name}/sequence.zip"
    )
    with ZipFile(path) as z:
        if rgbd:
            files = sorted(
                f
                for f in z.namelist()
                if f.startswith(f"RGBDScenesV2/data/{name}/depth_")
            )
            count = len(files)
        else:
            count = reader.info(z)[0]
        i = reader.frame_indices(row, count)[3]
        fn = files[i] if rgbd else f"frame-{i:06d}.depth.pgm"
        d = cv2.imdecode(np.frombuffer(z.read(fn), np.uint8), -1).astype(float)[
            4:-4:8, 4:-4:8
        ]
    ok = (d > 0) & (d < 65535)
    assert ok.sum() == len(view[1])
    d[~ok] = np.nan
    lo, hi = np.nanpercentile(d, [1, 99])
    img = plt.get_cmap("gray_r")(np.clip((d - lo) / (hi - lo), 0, 1))
    img[~ok] = 1.0
    return name, view, (d, *np.where(ok)), img, arrays(name, 400, 0, ds)


def prepare_scenes():
    import pandas as pd

    rows = []
    panels = {}
    for i, (ds, scene, label) in enumerate(
        [
            ("replica", "office_4", "Office 4"),
            ("replica", "apartment_0", "Apt. 0"),
            ("rgbd", None, "RGB-D"),
            ("sixth", None, "3RScan"),
        ]
    ):
        if ds == "replica":
            name = scene
            gt, _, te = rig(name)
            cam = te[1]
            view, _, zvu = reference(gt, cam)
            data = arrays(name, 400)
            img = render(gt, cam)[0]
        else:
            name, view, zvu, img, data = measured(ds)
        panels[f"{i}_gt"] = np.rint(255 * img[..., :3]).astype("uint8")
        for m in list(LABELS)[1:]:
            im, acc = errors(data[m], view, zvu)
            panels[f"{i}_{m}"] = np.rint(255 * im).astype("uint8")
            rows.append(dict(dataset=ds, scene=name, method=m, accuracy=acc))
        print("First-hit maps:", name, flush=True)
    record = ROOT.parent / "progressive/view_gallery.csv"
    table = pd.DataFrame(rows)
    if record.exists():
        pd.testing.assert_frame_equal(table, pd.read_csv(record), rtol=1.0e-10)
    else:
        table.to_csv(record, index=False)
    np.savez_compressed(CACHE / "maps.npz", **panels)


def gallery():
    from paper_panels import gallery as plot_gallery

    prepare_gallery()
    plot_gallery()


def scenes():
    from paper_panels import scenes as plot_scenes

    prepare_scenes()
    plot_scenes()


if __name__ == "__main__":
    teaser()
    gallery()
    scenes()
