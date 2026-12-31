"""Independent transfer check. No output, parameter or score goes into the sampler."""

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree
from compare import OUT, manifest
from rig import cloud, rig, scene_mesh


def transfer(y, n, truth, obs):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(y))
    pc.normals = o3d.utility.Vector3dVector(n)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=5, n_threads=1)
    # Open trajectories have no ground truth in the extrapolated closing surface.
    # A common 300 mm support cutoff removes vertices far from any selected sample.
    d = cKDTree(y).query(np.asarray(mesh.vertices))[0]
    mesh.remove_vertices_by_mask(d > 300.0)
    if not len(mesh.triangles):
        return 0.0, 0.0, 0.0
    o3d.utility.random.seed(4001)
    q = np.asarray(mesh.sample_points_uniformly(20000).points).astype("f")
    precision = (truth.compute_distance(q, nthreads=2).numpy() <= 20.0).mean()
    recall = (
        scene_mesh(mesh.vertices, mesh.triangles).compute_distance(obs, nthreads=2).numpy() <= 20.0
    ).mean()
    return precision, recall, 2 * precision * recall / max(1.0e-12, precision + recall)


def main():
    rows = []
    folder = OUT / "confirm" / "400"
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        gt, _, te = rig(name)
        obs = np.vstack(
            [cloud(gt, c, (60, 80), 0.0, np.random.default_rng(0))[1] for c in te]
        ).astype("f")
        for noise in [0, 2]:
            for sub in ["public", "blocks"]:
                with np.load(folder / sub / f"{name}_{noise}.npz") as data:
                    for method in data.files:
                        p = data[method]
                        pr, re, f1 = transfer(p[:, :3], p[:, 3:], gt, obs)
                        rows.append(
                            dict(
                                scene=name,
                                noise=noise,
                                method=method,
                                precision=pr,
                                recall=re,
                                f1=f1,
                            )
                        )
        print(name, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "poisson.csv", index=False)
    df = pd.DataFrame(rows)
    df["group"] = df.scene.where(~df.scene.str.startswith("frl_"), "frl")
    print(
        df.groupby(["group", "method"])[["precision", "recall", "f1"]]
        .mean()
        .groupby(level=1)
        .mean()
    )


if __name__ == "__main__":
    main()
