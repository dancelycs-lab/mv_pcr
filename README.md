# Multi-View Point Cloud Resampling for First-Hit Accuracy and Surface Reconstruction

This package reproduces the six numerical tables and the experimental figures from registered depth observations. The reference implementation is in [candidate.py](experiments/candidate.py) and [signed.py](experiments/signed.py). The accelerated implementation is in [fast.py](experiments/fast.py). All distances are in millimetres.

## Input geometry

Each valid depth contributes a ray. A point is eligible for selection only if it has a valid one-sided difference on each image axis and a nondegenerate normal. At a boundary, pixels on the opposite edge are never neighbors. Candidate filtering does not remove observations from the ray objective. The Replica mesh determines the camera trajectory, renders the depth maps and supplies evaluation geometry. Selection uses only the input views.

Use a fresh results directory for this version. Earlier candidate sets at depth holes differ, and cached measurements from the earlier protocol cannot be mixed with this run.

## Quick start

Use Linux with Python 3.10. Run the commands from this directory in a clean environment.

```bash
python -m pip install -r requirements.txt
export PAPER4_DATA=/path/to/datasets
python run.py quick
```

The quick comparison requires only the Python packages and `Replica-Dateset/office_3/mesh.ply`. It runs FPS and the proposed method on the same five views with 2 mm range noise and 400 points. It evaluates four held-out views and writes `results/quick.csv`. This single scene has different scores from the dataset averages in Table I.

## Full comparison

The full build uses GNU Make, Git, GCC 13 with OpenMP, pkg-config, PCL 1.14, fmt 9, CGAL 5.6 and OpenCV 4 development headers. On Ubuntu 24.04 the relevant packages are `build-essential git pkg-config libpcl-dev libfmt-dev libcgal-dev libopencv-dev`. Set `CGAL_INCLUDE` if the directory containing `CGAL/` is outside the system include path.

The WPD adapter builds from the following two pinned Git checkouts. Existing checkouts can be reused by setting `WPD_EXTERNAL` to the absolute path of their parent directory with the same subdirectory names.

```bash
mkdir -p external
git clone https://github.com/vvvwo/Weighted-Poisson-disk-Resampling.git external/wpd
git -C external/wpd checkout --detach 1e7bdce35b4f0b5476feaf4439013ca9ad77cb2d
git clone https://github.com/cnr-isti-vclab/vcglib.git external/vcglib
git -C external/vcglib checkout --detach c3410d88322d43a84b312620bf372f14afaebf86
make -j2
python run.py example
```

VPFS uses the nonhierarchical measured-fragment variant with a random initial fragment and an active-cell cutoff of 0.75 times the largest cell radius. VPFS-R is the additional ray-weighted control. FlashFPS implements the first layer with 50% pruning. MFCM-U retains the first distinct draws up to the budget.

The build applies the same WPD exact-budget fix used in the experiments. When the candidate count equals the requested budget, the adapter accepts the new draw instead of retaining the previous one. Only the generated source in `build/` is patched.

The example runs all 11 methods on Office 3 and checks that both implementations of our method select identical coordinates and normals. It writes `results/example.csv`. The full experiment reads the paths below relative to `PAPER4_DATA`, which defaults to `./data`. Keep the original depth and pose archives intact. The Replica directory spelling follows the study archive.

```text
Replica-Dateset/<scene>/mesh.ply
RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip
3RScan/<scan ID>/sequence.zip
7Scenes/archives/unicorrn/7Scenes.zip
```

[scenes.csv](experiments/scenes.csv) lists the scenes, split, group, video and zero-based frame indices. The keys `sixth` and `seven` denote 3RScan and 7-Scenes. The controlled folds and plates are generated in memory.

```bash
python run.py all --jobs 4
```

The stages below can also be run in order. The job count controls only the perturbation experiment. Outputs stay under `build/` and `results/`. Completed scene files are reused by several stages. Use a fresh output directory when changing inputs or parameters. Python assertions must remain enabled.

| Command | Output |
| --- | --- |
| `python run.py baseline` | Public samplers, proposed method, budgets, geometric regions, dense inputs, Poisson reconstruction and ablations |
| `python run.py comparisons` | Seeded samplers, camera perturbations, support and spatial constraints, Tables I–VI in `results/tables/` |
| `python run.py robustness --jobs 4` | Matched noise, pose and view-count sweeps in `results/robustness/` |
| `python run.py timing` | Selection equivalence over 136 cases and CPU measurements in `results/extension/` |
| `python run.py figures` | Fig. 1 and Figs. 5–11 in `results/figures/` |
| `python run.py tables` | Re-export Tables I–VI from completed measurements |

## Supplementary material

After the full experiment, run `python run.py supplement`. This additional stage reads the saved selections and original datasets, checks the cell bounds on the six dense inputs, renders the held-out views and repeats the CPU benchmark for all methods. Outputs are in `results/supplementary/`. Tables S1–S7 correspond to `scenes.csv`, `lower.csv`, `omission.csv`, `support.csv`, `cpu.csv`, `bounds.csv` and `work.csv`, respectively. Figure scores are in `meshes.csv` and `maps.csv`. Per-run timings depend on the machine and system load.

## Reading the results

Table I reports depth accuracy, ball-pivoting F1 (BP), screened Poisson F1 (SP), covering radius and minimum separation. Tables II–VI cover disk area and interval stability, local geometry, dense scans, acquisition changes and ablations. Accuracy and F1 are percentages. Coverage and separation are in millimetres. The figures show individual views or scenes where indicated. Times New Roman and TeX Live’s `pdfcrop` are optional for matching the manuscript typography and margins.

The code uses `blocks` for our method, `sixth` for 3RScan and `lds` for LDS-Hilbert. FlashFPS, MFCM-U, VPFS and the camera-aware VPFS-R control use seeds 1701–1703. Numeric results average seeds within scenes. Figures use seed 1701. Replica averages give equal weight to seven groups, with the six FRL variants forming one group. Runtime and memory depend on the host.

The two Replica weighting schemes are compared in `results/progressive/weighting.csv`. The files `results/audit/paired_controls.csv` and `results/audit/support_reconstruction_intervals.csv` give paired effects for the controls and the two reconstruction algorithms. Differences use unrounded scores and are in percentage points.

The package includes the [cyCodeBase license](experiments/native/cy/LICENSE) and the [Fusion research-use license](experiments/native/fusion/LICENSE). WPD, VCG, other dependencies and datasets remain subject to their respective terms.
