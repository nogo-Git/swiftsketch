"""Line plots of every metric against beta (0.15-1.00), n = 16/24/32, seed 0.

Reads outputs/analysis/beta_extended/summary.csv (tools/summarize_beta_extended.py)
and draws a 2 x 2 figure for one column of a two-column paper (8 cm wide):
    (a) F4 solid, P4 dashed, R4 dotted   (b) Recognition
    (c) DreamSIM (lower is better)       (d) MS-SSIM
Colour and marker shape both encode n; one legend for the whole figure. A thin
grey vertical line marks the beta of the paper (0.5).

--f4-n 16 draws panel (a) for that n only (3 lines instead of 9); the other
panels keep all n.

v2 of tools/make_beta_extended_figure.py: x ticks at all seven betas run
(0.15 ... 1.0), labelled in one format with the leading zero. Neighbouring
ticks are only 0.1 apart, so the labels alternate between two rows (0.15, 0.35,
0.65, 1.0 on the first; 0.25, 0.5, 0.8 on the second); --tick-size sets their
size (default 6 pt; 7 pt leaves ~1 pt between labels). Everything else is
unchanged.

v3 of tools/make_beta_extended_figure_v2.py: the legend sits under the four
panels instead of above them (same entries and order, same 7 % of the figure
height kept free for it), so the figure size is unchanged. Everything else is
as in v2.

v4: panel (a) lists the metrics as P4, R4, F4 in its y label ("P4 / R4 / F4")
and in the legend (P4 dashed, R4 dotted, F4 solid); the line style of each
metric, the colours and the order of the n entries are unchanged, and so is
the order in which the lines are drawn. Everything else is as in v3.

Writes <output>.pdf (vector, TrueType fonts embedded) and <output>.png; never
overwrites: if beta_metrics_v4.* exists, writes beta_metrics_v5.* and so on.

Usage: python tools/make_beta_extended_figure_v4.py [--f4-n 16] [--tick-size 6]
       [--output PATH_STEM]
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ANALYSIS = Path(__file__).resolve().parents[1] / "outputs/analysis"
SUMMARY = ANALYSIS / "beta_extended/summary.csv"
NS = (16, 24, 32)
COLORS = {16: "#2a78d6", 24: "#eb6834", 32: "#1baf7a"}
MARKERS = {16: "o", 24: "s", 32: "^"}
PRF_STYLES = {"F4": "-", "P4": "--", "R4": ":"}  # also the drawing order
PRF_ORDER = ("P4", "R4", "F4")  # y label and legend
PAPER_BETA = 0.5
BETA_TICKS = (0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0)
CM = 1 / 2.54


def load(path):
    data = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["beta"] == "CS":
                continue
            data[(int(row["n"]), float(row["beta"]))] = row
    return data


def series(data, n, metric):
    betas = sorted(b for (m, b) in data if m == n)
    return betas, [float(data[(n, b)][metric]) for b in betas]


def draw(data, f4_n, output, tick_size):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8 * CM, 7.2 * CM), sharex=True)
    panels = [
        (axes[0, 0], None, " / ".join(f"${m[0]}_4$" for m in PRF_ORDER) + " ↑"),
        (axes[0, 1], "Recognition", "Recognition ↑"),
        (axes[1, 0], "DreamSIM", "DreamSim ↓"),
        (axes[1, 1], "MS-SSIM", "MS-SSIM ↑"),
    ]
    line = dict(linewidth=1.0, markersize=3.0, markeredgewidth=0)
    for ax, metric, label in panels:
        ax.axvline(PAPER_BETA, color="#c8c8c8", linewidth=0.8, zorder=0)
        if metric is None:
            for n in ((f4_n,) if f4_n else NS):
                for m, style in PRF_STYLES.items():
                    x, y = series(data, n, m)
                    ax.plot(x, y, linestyle=style, color=COLORS[n], marker=MARKERS[n], **line)
        else:
            for n in NS:
                x, y = series(data, n, metric)
                ax.plot(x, y, color=COLORS[n], marker=MARKERS[n], **line)
        ax.set_ylabel(label, labelpad=2)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(pad=1.5)
    for ax in axes[1]:
        ax.set_xlabel("β", labelpad=1)
        ax.set_xticks(BETA_TICKS)
        labels = [f"{b:.2f}".rstrip("0") if b < 1 else "1.0" for b in BETA_TICKS]
        ax.set_xticklabels([("\n" if i % 2 else "") + t for i, t in enumerate(labels)],
                           fontsize=tick_size, linespacing=1.0)
        ax.set_xlim(0.1, 1.05)
    if f4_n:
        axes[0, 0].set_title(f"n = {f4_n}", fontsize=7, pad=2)

    handles = [Line2D([], [], color=COLORS[n], marker=MARKERS[n], **line, label=f"n = {n}")
               for n in NS]
    handles += [Line2D([], [], color="#444444", linestyle=PRF_STYLES[m], linewidth=1.0,
                       label=f"${m[0]}_4$")
                for m in PRF_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               handlelength=1.6, handletextpad=0.4, columnspacing=0.8,
               bbox_to_anchor=(0.5, 0.0), borderaxespad=0.1)
    fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.6, rect=(0, 0.07, 1, 1))
    report_overlap(fig, axes[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=400)
    plt.close(fig)
    print(output.with_suffix(".pdf"), output.with_suffix(".png"))


def report_overlap(fig, axes):
    """Print the narrowest gap (pt) between neighbouring x tick labels of one row."""
    renderer = fig.canvas.get_renderer()
    gaps = []
    for ax in axes:
        boxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
        gaps += [b.x0 - a.x1 for a, b in zip(boxes, boxes[2:])]
    gap = min(gaps) * 72 / fig.dpi
    print(f"min gap between x tick labels: {gap:.2f} pt" + ("  OVERLAP" if gap < 0 else ""))


def free_stem(stem):
    """stem, or stem renamed _v5, _v6 ... while its .pdf or .png already exists."""
    base, version = stem.name.removesuffix("_v4"), 4
    while any(stem.with_suffix(s).exists() for s in (".pdf", ".png")):
        version += 1
        stem = stem.with_name(f"{base}_v{version}")
    return stem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default=str(SUMMARY))
    parser.add_argument("--f4-n", type=int, choices=NS, default=None)
    parser.add_argument("--tick-size", type=float, default=6, help="x tick label size (pt)")
    parser.add_argument("--output", default=None, help="path without extension")
    args = parser.parse_args(argv)
    default = "beta_metrics" + (f"_f4n{args.f4_n}" if args.f4_n else "") + "_v4"
    output = free_stem(Path(args.output or ANALYSIS / "beta_extended" / default))
    draw(load(args.summary), args.f4_n, output, args.tick_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
