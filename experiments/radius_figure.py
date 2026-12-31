"""Selection-radius study. Regenerate the withheld view with a fixed test radius."""

import numpy as np
import pandas as pd
from paper_panels import Sheet, BLUE, RED, ROOT
from compare import inputs, evaluate
from fast import incidence_fast
from rig import samples, rig, interactions
from candidate import blocks
from signed import fps
from regions import reference

SOURCE = ROOT / "results/extension/sensitivity.csv"
RADII = [100, 125, 150, 175, 200]
SHOW = [100, 150, 200]


def sweep():
    data = pd.read_csv(SOURCE).query("train_t == 20")
    index = pd.MultiIndex.from_product(
        [[f"{kind}_{i}" for kind in ("office", "room") for i in range(3)], RADII],
        names=["scene", "train_r"],
    )
    data = data.set_index(["scene", "train_r"]).sort_index()
    pd.testing.assert_index_equal(data.index, index)
    assert np.isfinite(data[["correct", "f1", "early"]]).all().all()
    means = data.groupby(level=1)[["correct", "f1", "early"]].mean()
    return data, 100 * means


def render(scene, data, width=640):
    _, train, test, gt = next(z for z in inputs("replica", scene, None) if z[0] == 2)
    p, n = samples(train)
    initial = fps(p, 400)
    cam = rig(scene)[2][1]
    (o, x, normal), _, (depth, v, u) = reference(gt, cam, (width * 3 // 4, width))
    normal[((x - o) * normal).sum(1) > 0] *= -1
    light = np.array([-0.5, -0.79, 1.35])
    light /= np.linalg.norm(light)
    gray = 0.37 + 0.52 * np.clip(normal @ light, 0, 1) + 0.11 * np.maximum(0, normal[:, 2])
    panels = []
    for radius in SHOW:
        A, sign = incidence_fast(train, p, n, radius, 20)
        idx, _ = blocks(A, sign, p, n, initial, radius, 20)
        scores = evaluate(p[idx], n[idx], gt, test, 150, 20)
        for key in ("correct", "f1", "early"):
            np.testing.assert_allclose(scores[key], data.loc[(scene, radius), key], rtol=0, atol=1e-6)
        _, row, offset, count = interactions([(o, x, None)], p[idx], n[idx], 150)
        err = np.full(count, np.inf)
        np.minimum.at(err, row, offset)
        image = np.ones((*depth.shape, 3))
        image[v, u] = gray[:, None]
        early = err < -20
        image[v[early], u[early]] = [0.9, 0.085, 0.025]
        panels.append(image)
        print(scene, radius, "early (%)", 100 * early.mean(), flush=True)
    return panels



def draw(panels, means):
    sheet = Sheet(252, 158)
    # The same crop in all panels, covering both chairs in Office 2.
    for j, (radius, image) in enumerate(zip(SHOW, panels, strict=True)):
        x = 85 * j
        sheet.text(x + 41, 6, rf"$r={radius}$ mm", 8.5)
        sheet.image(x, 11.5, 82, 61.5, image[156:432, 272:640])

    ax = sheet.axes(22, 76.5, 226, 63)
    ax.set_xlim(96, 204)
    ax.set_ylim(73.6, 83.6)
    ax.set_xticks(RADII)
    ax.set_yticks([74, 76, 78, 80])
    ax.tick_params(labelsize=7.6, direction="in", length=1.8, pad=1.4)
    ax.set_ylabel("Score (%)", fontsize=8.2, labelpad=1)
    ax.set_xlabel(r"Radius $r$ (mm)", fontsize=8.2, labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#bbbbbb", lw=0.42, ls=(0, (2, 2)))
    ax.axvline(150, ymax=0.81, color="#777777", lw=0.55, ls=(0, (3, 3)))
    ax.set_axisbelow(True)
    for key, label, color, marker, ls in [
        ("correct", "First-hit accuracy", BLUE, "o", "-"),
        ("f1", "Mesh F1", RED, "s", "--"),
    ]:
        ax.plot(RADII, means[key], marker=marker, color=color, label=label,
                markersize=3.8, linewidth=1.1, ls=ls, markeredgewidth=0.9,
                markerfacecolor="white" if key == "f1" else color)
        value = means.loc[150, key]
        ax.annotate(f"{value:.2f}", (150, value), xytext=(6, 2),
                    textcoords="offset points", fontsize=8.0, color=color)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.015), frameon=False,
              ncol=2, fontsize=8.1, handlelength=1.8, handletextpad=0.4,
              columnspacing=1.4, borderpad=0.25, borderaxespad=0)
    sheet.export("Fig9")


if __name__ == "__main__":
    data, means = sweep()
    draw(render("office_2", data), means)
