"""Fixed-radius performance at four point budgets on Replica."""

import pandas as pd
from paper_panels import Sheet, DATA, NAMES, INK, RED, BLUE, GOLD

K = [200, 400, 800, 1600]
GROUPS = [
    ("fps", "vpfs", "vpfs_r"),
    ("wse", "wlop", "wpd"),
    ("flash", "mfcm_u", "lds", "fusion"),
]
STYLE = [
    (BLUE, "s", "-"),
    (INK, "^", (0, (3, 1.7))),
    (GOLD, "D", (0, (1.5, 1.2))),
    ("#623293", "x", (0, (4, 1.4, 1, 1.4))),
]
MAIN = (RED, "o", "-")


def curves():
    values = pd.read_csv(DATA / "summary.csv").query(
        "dataset=='replica'"
    )
    assert not values.duplicated(["budget", "method"]).any()

    def table(metric):
        t = (
            values.pivot(index="method", columns="budget", values=metric).loc[
                list(NAMES), K
            ]
            * 100
        )
        assert t.notna().all().all()
        return t

    overview([table("correct"), table("f1")])


def overview(tables):
    # One legend per matched pair. Each metric has a common scale across rows.
    sheet = Sheet(249, 258)
    for x, title in [(68, "First-hit accuracy (%)"), (192, "Mesh F1 (%)")]:
        sheet.text(x, 5.5, title, 9.3, True)
    for row, group in enumerate(GROUPS):
        top = 29 + 75 * row
        methods = [*group, "blocks"]
        styles = STYLE[: len(group)] + [MAIN]
        for col, table in enumerate(tables):
            ax = sheet.axes(14 + col * 124, top, 106, 56)
            ax.set_xlim(-0.16, 3.24)
            ax.set_yticks([20, 40, 60, 80] if col == 0 else [40, 55, 70, 85])
            ax.set_ylim((16, 84) if col == 0 else (34, 87))
            ax.set_xticks(range(4), ["200", "400", "800", "1,600"])
            ax.tick_params(labelsize=8.1, pad=1.65, length=2, width=0.6)
            ax.tick_params(axis="x", labelbottom=row == 2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#aaa", lw=0.4, ls=(0, (2, 2)))
            ax.set_axisbelow(True)
            for name, (color, marker, ls) in zip(methods, styles):
                ax.plot(
                    range(4),
                    table.loc[name],
                    color=color,
                    marker=marker,
                    markersize=3.9,
                    ls=ls,
                    lw=1.3 if name == "blocks" else 0.95,
                    markeredgewidth=0.8,
                    markeredgecolor=color,
                    markerfacecolor=color if name == "blocks" else "white",
                    label=NAMES[name],
                )
            if col == 0:
                handles, labels = ax.get_legend_handles_labels()
        leg = sheet.fig.legend(
            handles,
            labels,
            ncol=len(methods),
            bbox_to_anchor=(0.5, 1 - (top - 10) / sheet.h),
            loc="center",
            fontsize=8.25,
            frameon=False,
            columnspacing=0.85 if row < 2 else 0.58,
            handlelength=1.42,
            handletextpad=0.28,
            borderpad=0,
        )
        leg.get_texts()[-1].set_weight("bold")
    sheet.text(124.5, 252.5, "Output points", 8.8)
    sheet.export("Fig7")


if __name__ == "__main__":
    curves()
