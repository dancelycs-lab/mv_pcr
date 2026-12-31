"""Aligned panels and physical type sizes for the eleven-method comparisons."""

from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/progressive"
CACHE = ROOT / "results/figures/cache"
DEST = ROOT / "results/figures"
DEST.mkdir(parents=True, exist_ok=True)
for font in (Path.home() / ".local/share/fonts/msttcorefonts").glob("Times*.TTF"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.3,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.65,
        "axes.unicode_minus": True,
    }
)
INK = "#121212"
BLUE = "#003fa5"
RED = "#c50013"
GOLD = "#d06500"
RULE = "#939393"
HITS = ["#0755ba", "#df2415", "#f59e00", "#22232b"]
NAMES = dict(
    fps="FPS",
    wse="WSE",
    wlop="WLOP",
    wpd="WPD",
    fusion="Fusion",
    lds="LDS-Hilbert",
    flash="FlashFPS",
    mfcm_u="MFCM-U",
    vpfs="VPFS",
    vpfs_r="VPFS-R",
    blocks="Ours",
)


class Sheet:
    """Coordinates in printer's points from top left."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 72, h / 72))

    def axes(self, x, y, w, h):
        return self.fig.add_axes(
            [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h]
        )

    def text(self, x, y, msg, sz=8.3, b=False, c=INK, ha="center"):
        self.fig.text(
            x / self.w,
            1 - y / self.h,
            msg,
            ha=ha,
            va="center",
            fontsize=sz,
            color=c,
            weight="bold" if b else "normal",
        )

    def line(self, x1, y1, x2, y2, color=RULE, lw=0.45):
        self.fig.add_artist(
            plt.Line2D(
                [x1 / self.w, x2 / self.w],
                [1 - y1 / self.h, 1 - y2 / self.h],
                transform=self.fig.transFigure,
                lw=lw,
                color=color,
                solid_capstyle="butt",
            )
        )

    def rect(self, x, y, w, h, c, fill=True, lw=0.75):
        self.fig.add_artist(
            Rectangle(
                (x / self.w, 1 - (y + h) / self.h),
                w / self.w,
                h / self.h,
                transform=self.fig.transFigure,
                facecolor=c if fill else "none",
                edgecolor="none" if fill else c,
                lw=lw,
                zorder=5,
            )
        )

    def image(self, x, y, w, h, im):
        a = self.axes(x, y, w, h)
        a.imshow(im, interpolation="none", aspect="auto")
        a.axis("off")

    def export(self, name):
        with TemporaryDirectory(dir=DEST) as folder:
            f = Path(folder) / (name + ".pdf")
            self.fig.savefig(f, dpi=550)
            f.replace(DEST / f.name)
        plt.close(self.fig)


def clay(g, m):
    """Identical transfer curve and depth edges. Blue denotes no rendered surface in range."""
    d = g["ref_depth" if m == "gt" else m + "_depth"]
    ok = np.isfinite(d) & (d >= 150) & (d <= 8000)
    # One-sided depth contours are on the far side of a discontinuity only.
    far = np.zeros_like(d, dtype=bool)
    for axis in (0, 1):
        for sign in (-1, 1):
            near = np.roll(d, sign, axis)
            far |= ok & (near + 70 < d) & np.roll(ok, sign, axis)
    far[[0, -1]] = False
    far[:, [0, -1]] = False
    v = g[m][..., 1]
    gray = np.clip((v - 0.19) * 1.26 + 0.12, 0.08, 0.99)
    col = gray[..., None] * np.array([0.97, 0.99, 1.0])
    col[far] *= 0.48
    col[~ok] = np.array([0.015, 0.152, 0.42])
    return np.rint(col * 255).astype("uint8")


def gallery():
    scores = pd.read_csv(DATA / "mesh_gallery.csv", index_col=0).f1
    assert set(scores.index) == set(NAMES)
    # Same region for every reconstruction. The inset never changes the score.
    dx, dy, dw, dh = 321, 236, 312, 102
    page = Sheet(506, 207)
    with np.load(CACHE / "render.npz") as g:
        for i, (m, title) in enumerate({"gt": "Reference", **NAMES}.items()):
            x, y = 1 + (i % 6) * 84.5, 1 + (i // 6) * 106
            best = m != "gt" and scores[m] == scores.max()
            if m == "gt":
                page.text(x + 41, y + 4, title, 8.6, True)
            else:
                page.text(x + 0.4, y + 4, title, 8.25, m == "blocks" or best, ha="left")
                page.text(
                    x + 81, y + 4, f"{100 * scores[m]:.2f}", 8.35, best, ha="right"
                )
            im = clay(g, m)
            page.image(x, y + 10, 81.6, 61.2, im)
            page.image(
                x, y + 72.7, 81.6, 81.6 * dh / dw, im[dy : dy + dh, dx : dx + dw]
            )
            if m == "gt":
                for cx, cy, w, h in [
                    (
                        x + 81.6 * dx / 640,
                        y + 10 + 81.6 * dy / 640,
                        81.6 * dw / 640,
                        81.6 * dh / 640,
                    ),
                    (x, y + 72.7, 81.6, 81.6 * dh / dw),
                ]:
                    page.rect(cx, cy, w, h, RED, False, 0.85)
    page.export("Fig5")


def scenes():
    score = pd.read_csv(DATA / "view_gallery.csv")
    names = list(score.scene.unique())
    assert len(names) == 4
    page = Sheet(506, 198)
    for j, title in enumerate(["Reference", *NAMES.values()]):
        page.text(21.4 + 42.15 * j, 5.3, title, 8.55 if title != "LDS-Hilbert" else 7.7, j in [0, 11])
    for i, (name, label) in enumerate(
        zip(names, ["Office 4", "Apt. 0", "RGB-D", "3RScan"])
    ):
        values = score[score.scene == name].set_index("method").accuracy
        assert set(values.index) == set(NAMES)
        y = 12 + 43 * i
        if i:
            page.line(1, y - 1.4, 505, y - 1.4, lw=0.3)
        with np.load(CACHE / "maps.npz") as images:
            for j, m in enumerate(["gt", *NAMES]):
                x = 1.12 + 42.15 * j
                im = images[f"{i}_{m}"]
                # Preserve the original pixel aspect and the invalid depth mask.
                h, w = im.shape[:2]
                scale = min(40.55 / w, 30.41 / h)
                if w < 120:
                    # Replicate pixels before PDF display to keep coarse measured rays discrete.
                    factor = int(np.ceil(180 / w))
                    im = np.repeat(np.repeat(im, factor, 0), factor, 1)
                page.image(
                    x + (40.55 - scale * w) / 2,
                    y + (30.41 - scale * h) / 2,
                    scale * w,
                    scale * h,
                    im,
                )
                if m == "gt":
                    page.text(x + 20.27, y + 35.9, label, 8.6, True)
                else:
                    best = values[m] == values.max()
                    page.text(x + 20.27, y + 35.9, f"{values[m]:.1f}", 9.2, best)
                    if best:
                        page.line(x + 8, y + 40.3, x + 32, y + 40.3, INK, 0.65)
    for x, c, t in zip(
        [103, 177, 237, 294, 352],
        HITS + ["white"],
        ["Correct", "Early", "Late", "Miss", "No reference"],
    ):
        page.rect(x, 187, 8, 7, c)
        if c == "white":
            page.rect(x, 187, 8, 7, INK, False, 0.6)
        page.text(x + 11, 190.5, t, 9.3, ha="left")
    page.export("Fig6")
