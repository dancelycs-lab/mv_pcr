"""Export the six manuscript tables directly from experimental measurements."""

from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
ROOT = RESULTS / "progressive"
BASE = RESULTS / "audit"
OUT = RESULTS / "comparison"
LABELS = {
    "fps": "FPS", "wse": "WSE", "wlop": "WLOP", "wpd": "WPD", "fusion": "Fusion",
    "lds": "LDS-Hilbert", "flash": "FlashFPS", "mfcm_u": "MFCM-U",
    "vpfs": "VPFS", "vpfs_r": "VPFS-R", "blocks": "Ours",
}


def noise_scores():
    """Recover the two Replica conditions underlying the 400-point means."""
    files = ["extension/budgets.csv", "2026/runs.csv", "progressive/runs.csv"]
    runs = pd.concat(
        [pd.read_csv(ROOT.parent / path, low_memory=False) for path in files],
        ignore_index=True,
    ).query("dataset == 'replica' and budget == 400").copy()
    runs["noise"] = runs.noise.astype(int)
    assert set(runs.noise) == {0, 2}
    keys = ["method", "noise", "group", "scene"]
    assert not runs.duplicated(keys + ["seed"]).any()
    scenes = runs.groupby(keys)[["correct", "f1"]].mean()
    assert scenes.notna().all().all()
    assert scenes.groupby(level=["method", "noise"]).size().eq(12).all()
    groups = scenes.groupby(level=["method", "noise", "group"]).mean()
    assert groups.groupby(level=["method", "noise"]).size().eq(7).all()
    means = 100 * groups.groupby(level=["method", "noise"]).mean().unstack("noise")
    main = pd.read_csv(ROOT / "main_geometry.csv", index_col=0)
    assert set(means.index) == set(main.index)
    for metric, col in [("correct", "Depth400"), ("f1", "BP400")]:
        np.testing.assert_allclose(
            means[metric].mean(axis=1), main.loc[means.index, col], rtol=0, atol=1e-10
        )
    means.columns = [f"{metric}_{noise}" for metric, noise in means.columns]
    return means


def ablation():
    seed = pd.read_csv(BASE / "seed_summary.csv", index_col=0)
    for f in ["ablation_summary", "blocking_summary"]:
        x = pd.read_csv(OUT / (f + ".csv"), index_col=0)[["correct", "f1"]] * 100
        for m in x.index:
            if m not in seed.index:
                seed.loc[m, ["correct", "f1"]] = x.loc[m]
    control = pd.read_csv(ROOT / "confirm_bounds.csv", index_col=0)
    for label in ["fps_shared", "projected"]:
        seed.loc[label, ["correct", "f1"]] = control.loc[label, ["correct", "f1"]]
    order = [
        "fps",
        "unconstrained",
        "free",
        "cover",
        "pack",
        "no_gate",
        "no_first_hit",
        "single",
        "unsplit",
        "blocks",
        "wse",
        "wse_refined",
        "fps_shared",
        "projected",
    ]
    table = seed.loc[order, ["correct", "f1"]].copy()
    table.index = pd.Index([
        "FPS", "Ray objective alone", "Sweep, unconstrained", "Sweep, coverage only",
        "Sweep, separation only", "Sweep, both bounds", "Any valid hit", "Single exchange",
        "Unsplit blocks", "Full method", "WSE", "WSE + exchanges",
        "FPS + shared bounds", "Matched transfers",
    ], name="Selection rule")
    return table


def paired_checks():
    """Recompute the grouping sensitivity and the paired contrasts cited in Sec. V."""
    fields = ["correct", "f1"]
    raw = pd.concat([pd.read_csv(RESULTS / f, low_memory=False) for f in
                     ["extension/budgets.csv", "2026/runs.csv", "progressive/runs.csv"]])
    raw = raw.query("dataset=='replica' and budget==400").copy()
    assert set(raw.method) == set(LABELS)
    scenes = raw.groupby(["method", "group", "scene"])[fields].mean()
    assert len(scenes) == 12 * len(LABELS)
    equal = scenes.groupby(level="method").mean() * 100
    grouped = scenes.groupby(level=["method","group"]).mean().groupby(level="method").mean() * 100
    np.testing.assert_allclose(grouped, pd.read_csv(ROOT / "main_geometry.csv", index_col=0)
                               .loc[grouped.index, ["Depth400", "BP400"]], atol=1e-10, rtol=0)
    equal.join(grouped, lsuffix="_scene", rsuffix="_group").to_csv(ROOT / "weighting.csv")

    ablations = pd.concat([pd.read_csv(OUT / "ablation.csv"), pd.read_csv(OUT / "blocking.csv"),
                            raw.loc[raw.method == "blocks", ["scene","noise","method", *fields]]])
    ablations["group"] = ablations.scene.map(raw.set_index("scene").group.to_dict())
    assert ablations.group.notna().all()
    assert not ablations.duplicated(["method","scene","noise"]).any()
    assert ablations.groupby("method").size().eq(24).all()
    averages = ablations.groupby(["group","method"])[fields].mean()
    crease = pd.read_csv(ROOT / "groups.csv").query("dataset=='replica' and budget==400")
    crease = crease.pivot(index="group", columns="method", values="local_fold")
    draws = np.random.default_rng(204).integers(0, 7, (20000, 7))
    rows = []

    def contrast(metric, control, delta):
        values = 100 * delta.sort_index().to_numpy()
        assert len(values) == 7 and np.isfinite(values).all()
        lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        rows.append((metric, control, values.mean(), lo, hi, (values > 0).sum()))

    contrast("crease", "fps", crease.blocks - crease.fps)
    for field in fields:
        scores = averages[field].unstack()
        for control in ("single", "unsplit", "no_first_hit", "no_gate"):
            if (field, control) != ("f1", "no_gate"):  # Joint BP/SP contrasts use the same paired draws.
                contrast(field, control, scores.blocks - scores[control])
    pd.DataFrame(rows, columns=["metric", "control", "gain_pp", "lo", "hi", "wins"]).to_csv(
        BASE / "paired_controls.csv", index=False)


def export():
    dest = RESULTS / "tables"
    dest.mkdir(exist_ok=True)
    paired_checks()
    stats = pd.read_csv(ROOT / "summary.csv").query("dataset=='replica' and region=='all'")
    scaled = 100 * stats.pivot(index="method", columns="budget", values="scaled")
    scaled.columns = [f"area_{k}" for k in scaled.columns]
    interval = pd.read_csv(ROOT / "interval_summary.csv", index_col=0)
    stress = pd.read_csv(ROOT / "stress_summary.csv", header=[0, 1], index_col=0)
    stress.columns = ["_".join(c) for c in stress.columns]
    frames = {
        "1_main": pd.read_csv(ROOT / "main_geometry.csv", index_col=0),
        "2_radius": scaled.join(interval),
        "3_regions": pd.read_csv(ROOT / "regions.csv", index_col=0),
        "4_dense": pd.read_csv(ROOT / "dense.csv", index_col=0),
        "5_robustness": noise_scores().join(stress),
        "6_ablation": ablation(),
    }
    for (name, frame), dims in zip(frames.items(), [(11,9),(11,7),(11,7),(11,3),(11,14),(14,2)]):
        assert frame.shape == dims and np.isfinite(frame.to_numpy()).all(), name
        if name != "6_ablation":
            order = list(LABELS)
            if name != "1_main":
                order[1:3] = ["wlop", "wse"]
            frame = frame.loc[order].rename(index=LABELS)
        frame.to_csv(dest / f"{name}.csv", float_format="%.2f")
        print(name, frame.round(2), sep="\n")


if __name__ == "__main__":
    export()
