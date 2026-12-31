"""Plot a two-layer ray example and groupwise ablation effects as vector graphics."""

import numpy as np
import pandas as pd
from compare import OUT
from paper_panels import Sheet, RED, BLUE, INK

def compute_group_maps():
    """Replay the frozen 400-point ablation and evaluate one shared held-out camera."""
    from block_test import simpler
    from compare import evaluate
    from paper_panels import CACHE, DATA
    from regions import reference
    from rig import rig, cloud, samples, interactions, scene_mesh
    from signed import fps, protected, objective
    from gallery import mesh

    name = "hotel_0"
    noise, camera = 2, 1
    truth, train, test = rig(name)
    rng = np.random.default_rng(204)
    views = [cloud(truth, c, (36, 48), noise, rng) for c in train]
    held = [cloud(truth, c, (60, 80), 0.0, rng) for c in test]
    p, n = samples(views)
    A, sign = objective(interactions(views, p, n, 150), len(p), 20, "front")
    seed = fps(p, 400)
    proposal, info = protected(A, sign, p, seed)
    sets = {}
    for key, size in [("unsplit", 8), ("single", 1)]:
        idx, _ = simpler(p, n, seed, proposal, A, sign, info, size)
        sets[key] = np.c_[p[idx], n[idx]]
    directory = OUT / "confirm/400/blocks"
    with np.load(directory / f"{name}_{noise}.npz") as saved:
        sets["blocks"] = saved["blocks"]
    records = pd.concat(
        [pd.read_csv(OUT / "blocking.csv"), pd.read_csv(directory / f"{name}.csv")]
    )
    records = records[(records.scene == name) & (records.noise == noise)].set_index(
        "method"
    )
    (o, x, normals), _, (depth, v, u) = reference(truth, test[camera], (480, 640))
    ray = x - o
    normals[(ray * normals).sum(1) > 0] *= -1
    light = np.array([-0.5, -0.79, 1.35])
    light /= np.linalg.norm(light)
    luma = (
        0.32
        + 0.57 * np.clip(normals @ light, 0, 1)
        + 0.11 * np.maximum(0, normals[:, 2])
    )
    shade = np.ones(depth.shape, np.uint8) * 255
    shade[v, u] = np.rint(255 * luma).astype(np.uint8)
    layers = dict(shade=shade, valid=depth > 0)
    rows = []
    for key, z in sets.items():
        stats = evaluate(z[:, :3], z[:, 3:], truth, held)
        for field in ("correct", "recall", "f1"):
            np.testing.assert_allclose(stats[field], records.loc[key, field], atol=1e-7)
        surface = scene_mesh(*mesh(z))
        covered = surface.compute_distance(x.astype("f"), nthreads=2).numpy() <= 20
        error = np.full(len(x), np.inf)
        for begin in range(0, len(x), 16000):
            sel = slice(begin, begin + 16000)
            _, ii, diff, _ = interactions(
                [(o, x[sel], normals[sel])], z[:, :3], z[:, 3:], 150.0
            )
            np.minimum.at(error[sel], ii, diff)
        correct = np.abs(error) <= 20
        masks = np.zeros((2, *depth.shape), bool)
        masks[:, v, u] = np.stack([correct, covered])
        layers[key] = masks
        rows.append(
            dict(
                scene=name,
                view=camera + 1,
                noise_mm=noise,
                points=400,
                method=key,
                valid=len(x),
                correct=correct.sum(),
                covered=covered.sum(),
                accuracy=correct.mean() * 100,
                recall=covered.mean() * 100,
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE / "group_maps.npz", **layers)
    df.to_csv(DATA / "group_maps.csv", index=False)


def plot_group_maps():
    """Display per-ray transitions, using the same unsplit prediction in both columns."""
    from paper_panels import CACHE, DATA
    from matplotlib.colors import to_rgb

    keys = ("single", "blocks")
    labels = ("Single exchange", "Recursive splitting")
    metrics = ("First-hit accuracy", "Mesh recall")
    counts = ("correct", "covered")
    gain, loss = "#004cd0", "#d91808"
    sheet = Sheet(248, 224)
    stats = pd.read_csv(DATA / "group_maps.csv", index_col="method")
    with np.load(CACHE / "group_maps.npz") as maps:
        base, valid = maps["unsplit"], maps["valid"]
        size = int(valid.sum())
        assert size == 480 * 640 and (stats.valid == size).all()
        shade = maps["shade"].astype(float) / 255
        for j, key in enumerate(keys):
            left = 13 + j * 119
            sheet.text(left + 57.5, 5.25, labels[j], 9.65, True)
            for i, field in enumerate(counts):
                top = 12.5 + i * 100
                if not j:
                    sheet.fig.text(
                        5.5 / 248,
                        1 - (top + 43.125) / 224,
                        metrics[i],
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=8.65,
                        weight="bold",
                    )
                mask = maps[key][i]
                plus = valid & mask & ~base[i]
                minus = valid & ~mask & base[i]
                up, down = int(plus.sum()), int(minus.sum())
                assert up - down == stats.loc[key, field] - stats.loc["unsplit", field]
                image = np.repeat(shade[..., None], 3, axis=-1)
                image[plus] = to_rgb(gain)
                image[minus] = to_rgb(loss)
                sheet.image(left, top, 115, 86.25, np.uint8(np.rint(image * 255)))
                line = top + 92.3
                sheet.text(left + 1, line, f"+{up:,}", 8.7, True, gain, ha="left")
                sheet.text(left + 39, line, f"−{down:,}", 8.7, True, loss, ha="left")
                net = 100 * (up - down) / size
                sheet.text(
                    left + 114,
                    line,
                    f"{net:+.2f} pp",
                    8.75,
                    stats.loc[key, field] == stats[field].max(),
                    ha="right",
                )
    for x, c, label in [
        (15, gain, "Recovered"),
        (92, loss, "Lost"),
        (146, "#999999", "Unchanged"),
    ]:
        sheet.rect(x, 214.9, 6.1, 6.1, c)
        sheet.text(x + 9, 218, label, 8.65, ha="left")
    sheet.export("Fig11")


def effect():
    compute_group_maps()
    plot_group_maps()


def fold():
    """Plot first-hit range residuals along a cross section of the 120-degree fold."""
    from normal_study import normal_consensus
    from rig import rig, cloud, samples, interactions
    from signed import fps

    gt, train, _ = rig("fold120")
    rng = np.random.default_rng(204)
    views = [cloud(gt, c, (36, 48), 2, rng) for c in train]
    radius, tau = 110.0, 8.0
    p, n = samples(views)
    q, m = samples(normal_consensus(views, radius, tau))
    np.testing.assert_array_equal(q, p)
    idx = fps(p, 200)
    centers = p[idx]

    # Parameterize by the lateral coordinate on the reference mesh. Both
    # normal estimates use the same camera and rays, including x=0 exactly.
    origin = train[1][0]
    x = np.linspace(-100, 100, 801)
    target = np.column_stack((x, -np.sqrt(3) * np.abs(x), np.zeros_like(x)))
    ranges = np.linalg.norm(target - origin, axis=1)
    rays = (target - origin) / ranges[:, None]
    bundle = np.column_stack((np.broadcast_to(origin, rays.shape), rays))
    ref = gt.cast_rays(bundle.astype("f"), nthreads=2)["t_hit"].numpy()
    np.testing.assert_allclose(ranges, ref, atol=0.001, rtol=0)

    def first_hit(normals):
        _, row, offset, count = interactions(
            [(origin, target, None)], centers, normals[idx], radius
        )
        first = np.full(count, np.inf)
        np.minimum.at(first, row, offset)
        assert np.isfinite(first).all(), "Missing hits require separate markers"
        return first

    raw, fit = first_hit(n), first_hit(m)
    mid = x.size // 2
    np.testing.assert_allclose([raw[mid], fit[mid]], [-51.925449, 0.101639], atol=1e-5)
    early = np.flatnonzero(raw < -tau)
    assert np.all(np.diff(early) == 1) and np.max(np.abs(fit)) <= tau
    for name, values in (("Finite differences", raw), ("Plane fit", fit)):
        early = x[values < -tau]
        print(name, "crease, min, max:", values[mid], values.min(), values.max(),
              "outside tolerance:", np.count_nonzero(abs(values) > tau),
              "early span:", (early.min(), early.max()) if early.size else None)

    sheet = Sheet(252, 119)
    ax = sheet.axes(26, 2, 219, 97)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-60, 17)
    ax.set_xticks(np.arange(-100, 101, 50))
    ax.set_yticks([-60, -40, -20, -8, 0, 8])
    ax.set_xlabel(r"Lateral position $x$ (mm)", fontsize=8.2, labelpad=1)
    ax.set_ylabel("First-hit error (mm)", fontsize=8.2, labelpad=1)
    ax.tick_params(labelsize=7.6, direction="in", pad=1.4, length=1.8, width=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", pad=2.4)
    ax.axhspan(-tau, tau, color="#eeeeee", ec="none", zorder=0)
    for level in (-tau, tau):
        ax.axhline(level, lw=.5, color="#868686", ls=(0, (3, 2)))
    ax.axvline(0, lw=.55, color="#888888", ls=(0, (1.6, 2.1)))
    ax.axhline(0, lw=.45, color="#999999")
    for values, color, style, name in [
        (raw, RED, "-", "Finite differences"),
        (fit, BLUE, (0, (4, 1.6)), "Plane fit"),
    ]:
        ax.plot(x, values, lw=1.15, color=color, ls=style, label=name)
        ax.plot(0, values[mid], "o", ms=4, mfc=color, mec="white", mew=.65, zorder=5)
    ax.legend(loc="lower left", frameon=False, fontsize=8.1, handlelength=1.7,
              handletextpad=.4, labelspacing=.2, borderaxespad=.3)
    for values, xy in [(raw, (32, -47)), (fit, (32, 12.2))]:
        ax.annotate(f"{values[mid]:+.1f} mm".replace("-", "−"), (0, values[mid]),
                    xytext=xy, fontsize=8.0, ha="left", va="center", color=INK,
                    arrowprops=dict(arrowstyle="-", color="#353535", lw=.55,
                                    connectionstyle="angle,angleA=180,angleB=37",
                                    shrinkA=2, shrinkB=2))
    sheet.export("Fig10")


if __name__ == "__main__":
    effect()
    fold()
