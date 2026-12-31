"""Run the experimental protocol from an independent source checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "experiments"
sys.path.insert(0, str(SRC))
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PAPER4_DATA"] = str(Path(os.getenv("PAPER4_DATA", ROOT / "data")).expanduser().resolve())


def stage(name, *args):
    print(f"Running {name}", *args, flush=True)
    subprocess.run([sys.executable, str(SRC / f"{name}.py"), *args], cwd=ROOT, check=True)


def example(quick):
    """One real Replica input, with independent evaluation on the four held-out views."""
    import numpy as np
    import pandas as pd
    from candidate import solve
    from compare import inputs, evaluate
    from rig import samples
    from tables import LABELS

    _, train, test, gt = list(inputs("replica", "office_3", None))[1]
    p, n = samples(train)
    if quick:
        from signed import fps
        idx = fps(p, 400)
        _, xyz, normals, _ = next(solve(train, 400, "blocks"))
        methods = [("fps", 0, p[idx], n[idx]), ("blocks", 0, xyz, normals)]
    else:
        from robustness import selections
        methods = selections(train, p, n)
    rows = []
    for method, seed, xyz, normals in methods:
        if not quick and method == "blocks":
            _, ref, ref_normals, _ = next(solve(train, 400, "blocks"))
            np.testing.assert_array_equal(xyz, ref)
            np.testing.assert_array_equal(normals, ref_normals)
        score = evaluate(xyz, normals, gt, test)
        rows.append(dict(method=method, seed=seed, depth=100*score["correct"], f1=100*score["f1"]))
    assert len(rows) == (2 if quick else 19)
    frame = pd.DataFrame(rows).groupby("method")[["depth", "f1"]].mean()
    frame = frame.loc[["fps", "blocks"] if quick else list(LABELS)].rename(index=LABELS)
    file = "quick.csv" if quick else "example.csv"
    frame.to_csv(ROOT / "results" / file, float_format="%.6f")
    print(frame.round(2))


def baseline():
    from compare import manifest
    replica = [name for ds, name, _ in manifest("confirm") if ds == "replica"]
    for mode in ("public", "blocks"):
        for split in ("dev", "confirm"):
            stage("compare", split, mode)
        stage("compare", "confirm", mode, "--k", "800", "--only", *replica)
    for name in ("transfer", "ablation", "analyze", "block_test", "verify", "budgets",
                 "regions"):
        stage(name)
    stage("regions", "shapes")
    for name in ("dense", "normal_study", "refit", "sensitivity", "footprint"):
        stage(name)


def comparisons():
    stage("recent", "0", "1")
    for name in ("recent_report", "acquisition", "intervals", "seed_control",
                 "support_reconstruction"):
        stage(name)
    stage("progressive", "0", "1")
    for split in ("dev", "confirm"):
        stage("bound_control", split, "0", "1")
    for name in ("progressive_report", "geometry_report", "tables"):
        stage(name)


def crop_figures():
    """Match the manuscript figure margins when TeX Live tools are available."""
    if shutil.which("pdfcrop"):
        for i in (1, 5, 6, 7, 11):
            pdf = ROOT / "results" / "figures" / f"Fig{i}.pdf"
            subprocess.run(["pdfcrop", str(pdf), str(pdf)], check=True, cwd=ROOT)


def main():
    phases = ("baseline", "comparisons", "robustness", "timing", "figures")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quick", "example", "all", *phases, "tables", "supplement"))
    parser.add_argument("--jobs", type=int, default=4, help="parallel robustness workers")
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        parser.error("Use a positive worker count and enable Python assertions.")
    if args.stage not in ("quick", "tables"):
        subprocess.run(["make", "all"], cwd=ROOT, check=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for phase in phases if args.stage == "all" else [args.stage]:
        if phase in ("quick", "example"):
            example(phase == "quick")
        elif phase == "baseline":
            baseline()
        elif phase == "comparisons":
            comparisons()
        elif phase == "robustness":
            stage("robustness", "--jobs", str(args.jobs))
            stage("robust_report")
        elif phase == "timing":
            stage("replay")
            stage("performance")
        elif phase == "supplement":
            for name in ("supplement_dense", "supplement_views", "supplement_cost", "supplement_tables"):
                stage(name)
        elif phase == "figures":
            for name in ("gallery", "recent_plots", "robust_figure", "radius_figure", "diagnostics"):
                stage(name)
            crop_figures()
        else:
            stage("tables")


if __name__ == "__main__":
    main()
