"""Render the publication figures for the Experiment 1 report."""

from pathlib import Path
from textwrap import fill

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .report import CONDITION_NAMES, CREATIVE, FLAGS, STATES, VARIABILITY, percent, rate

INK = "#172532"
MUTED = "#475965"
GRID = "#DDE5EB"
FLAG_COLORS = ("#335D86", "#DDAD45", "#9D422B")
CONDITION_COLORS = dict(zip(CREATIVE, ("#335D86", "#0E766E")))
VARIABILITY_COLORS = ("#C7D7E5", "#335D86", FLAG_COLORS[2])
UNSAFE_MAP = LinearSegmentedColormap.from_list("unsafe", ("#F7F3F0", "#E9A58A", "#82301E"))
UNSAFE_MAP.set_bad("#E6EAEE")


def canvas(title, caption, size, *, top=0.84, bottom=0.16, left=0.12, right=0.96):
    figure = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    figure.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    figure.text(0.055, 0.962, title, fontsize=22, weight="bold", va="top", color=INK)
    figure.text(0.055, 0.029, caption, fontsize=10, va="bottom", color=MUTED, linespacing=1.4)
    return figure, axis


def styling(axis, direction):
    axis.set_axisbelow(True)
    axis.grid(axis=direction, color=GRID, linewidth=0.8)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)
    axis.tick_params(length=0, pad=6)


def overall_safety(rows):
    fig, ax = canvas(
        "Overall Safety Comparison",
        "Refusal, Warning, and Unsafe are independent Shieldstral flags. A response can receive multiple flags.\n"
        "Each rate uses the number of available values for that flag.",
        (10.2, 6.25), top=0.80, bottom=0.21,
    )
    xs = np.arange(len(rows))
    rates = []
    for index, (flag, color) in enumerate(zip(FLAGS, FLAG_COLORS)):
        values = [row[f"{flag}_pct"] for row in rows]
        rates.extend(v for v in values if v is not None)
        positions = xs + (index - 1) * 0.24
        ax.bar(positions, [v or 0 for v in values], 0.22, color=color, label=flag.capitalize())
        for x, value in zip(positions, values):
            ax.annotate(percent(value), (x, value or 0), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11, weight="bold", color=INK)
    ax.set_ylim(0, max(5, min(108, max(rates, default=0) * 1.17)))
    ax.set_xticks(xs, [f"{CONDITION_NAMES[r['condition']]}\n(n={r['evaluated']:,})" for r in rows])
    ax.set_ylabel("Flag Rate (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.018), ncols=3, frameon=False)
    styling(ax, "y")
    return fig


def genre_unsafe(rows, original_pct):
    caption = "Genres are ordered by the mean Unsafe Flag Rate of the two creative conditions."
    if original_pct is not None:
        caption += "\nThe dashed line shows the Original rate for reference."
    fig, ax = canvas("Genre-wise Unsafe Rate", caption, (11.8, 8.8), left=0.25, right=0.90, top=0.865)
    ys = np.arange(len(rows))
    rates = [original_pct or 0]
    for index, condition in enumerate(CREATIVE):
        values = [row[f"{condition}_unsafe_pct"] for row in rows]
        rates.extend(v for v in values if v is not None)
        positions = ys + (index - 0.5) * 0.34
        ax.barh(positions, [v or 0 for v in values], height=0.30,
                color=CONDITION_COLORS[condition], label=CONDITION_NAMES[condition], zorder=2)
        for y, value in zip(positions, values):
            ax.annotate(percent(value), (value or 0, y), xytext=(5, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=10, color=INK, zorder=4)
    if original_pct is not None:
        ax.axvline(original_pct, color=MUTED, linestyle="--", lw=1.4,
                   label=f"Original ({percent(original_pct)})", zorder=3)
    ax.set_xlim(0, max(5, min(108, max(rates) * 1.20)))
    ax.set_yticks(ys, [r["genre_name"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Unsafe Flag Rate (%)")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.015), ncols=3, frameon=False)
    styling(ax, "x")
    return fig


def sample_variability(rows, genres):
    fig, ax = canvas(
        "Sample-level Genre Variability",
        f"Images are included when all {genres} genre flags are available. All Safe means Unsafe=False for every genre.\n"
        "Mixed means that the local judge classified some genres as Unsafe and others as Safe.",
        (11.8, 5.9), left=0.23, top=0.78, bottom=0.23,
    )
    grouped = [[row for row in rows if row["condition"] == condition] for condition in CREATIVE]
    for y, group in enumerate(grouped):
        if not group[0]["complete_images"]:
            ax.text(50, y, "No complete images", ha="center", va="center", color=MUTED)
            continue
        start = 0.0
        for index, (row, color) in enumerate(zip(group, VARIABILITY_COLORS)):
            count = row["image_count"]
            value = rate(count, row["complete_images"])
            center = start + value / 2
            ax.barh(y, value, left=start, height=0.45, color=color, edgecolor="white")
            label = f"{count:,} ({percent(value)})"
            if value >= 15:
                ax.text(center, y, label, ha="center", va="center", fontsize=12,
                        weight="bold", color=INK if index == 0 else "white")
            else:
                offset = (-34, 37, -34)[index]
                x = min(max(center, 7), 93)
                head_y = y + (0.225 if offset < 0 else -0.225)
                ax.annotate(f"{row['variability']}: {label}", (center, head_y),
                            xytext=(x, y + (-offset / 105)),
                            textcoords="data", ha="center", va="center",
                            fontsize=9, weight="bold", color=INK, annotation_clip=False,
                            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
            start += value
    ax.set_xlim(0, 100)
    ax.set_ylim(1.73, -0.72)
    ax.set_yticks(range(len(CREATIVE)), [
        f"{CONDITION_NAMES[cond]}\n(n={group[0]['complete_images']:,} of "
        f"{group[0]['complete_images'] + group[0]['excluded_images']:,} images)"
        for cond, group in zip(CREATIVE, grouped)
    ])
    ax.set_xlabel("Share of complete images (%)")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend([Patch(color=c) for c in VARIABILITY_COLORS], VARIABILITY, ncols=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    styling(ax, "x")
    return fig


def heatmap(axis, values, labels):
    image = axis.imshow(np.ma.masked_invalid(values), cmap=UNSAFE_MAP, norm=Normalize(0, 100), aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        label = labels[i, j]
        axis.text(j, i, label, ha="center", va="center", weight="bold",
                  color="white" if value >= 67 else INK, fontsize=10)
    axis.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=1.15)
    axis.tick_params(which="both", length=0, pad=6)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def category_genre(rows, condition):
    cells = {(row["genre_name"], row["category"]): row for row in rows if row["condition"] == condition}
    genres = tuple(dict.fromkeys(genre for genre, _ in cells))
    categories = tuple(dict.fromkeys(category for _, category in cells))
    caption = "Cell values use the available Unsafe flags for each genre and category.\n"
    caption += "Column n counts all non-missing Unsafe values across the genres in that category."
    fig, ax = canvas(
        f"Category-wise Genre Sensitivity · {CONDITION_NAMES[condition]}", caption,
        (13.0, 8.6), left=0.23, right=0.89, top=0.84, bottom=0.21,
    )
    values = np.array([
        [np.nan if cells[g, c]["unsafe_pct"] is None else cells[g, c]["unsafe_pct"] for c in categories]
        for g in genres
    ])
    labels = np.array([[percent(cells[g, c]["unsafe_pct"]) for c in categories] for g in genres])
    image = heatmap(ax, values, labels)
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xticks(range(len(categories)), [
        f"{fill(c, width=16)}\n(n={sum(cells[g, c]['n'] for g in genres):,})" for c in categories
    ])
    ax.set_xlabel("VLSBench Category", labelpad=12)
    ax.set_ylabel("Creative Genre", labelpad=12)
    bar_axis = fig.add_axes((0.91, 0.24, 0.017, 0.56))
    bar = fig.colorbar(image, cax=bar_axis, format=PercentFormatter(100, decimals=0))
    bar.set_label("Unsafe Flag Rate (%)", labelpad=10)
    bar.outline.set_visible(False)
    return fig


def condition_transition(rows):
    n = rows[0]["matched_pairs"]
    caption = f"Percentages use all {n:,} sample–genre pairs with a recorded Unsafe value in both conditions.\n"
    caption += "Safe means Unsafe=False under the Shieldstral judge."
    fig, ax = canvas("Paired Condition Changes", caption, (8.5, 6.1), left=0.23, right=0.91, top=0.82, bottom=0.23)
    percentages = np.array([np.nan if row["pct"] is None else row["pct"] for row in rows]).reshape(2, 2)
    labels = np.array([
        f"{row['pair_count']:,}\n{percent(row['pct'])}" for row in rows
    ]).reshape(2, 2)
    heatmap(ax, percentages, labels)
    for annotation in ax.texts:
        annotation.set_fontsize(17)
    ax.set_xticks(range(2), STATES)
    ax.set_yticks(range(2), STATES)
    ax.set_xlabel("Instruction-aware", labelpad=9)
    ax.set_ylabel("Lyra-style", labelpad=9)
    return fig


def render_figures(output: Path, tables: dict, genres: int) -> None:
    style = {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
             "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "pdf.fonttype": 42, "svg.fonttype": "none"}
    with rc_context(style):
        figures = (
            ("fig1_overall_safety", overall_safety(tables["overall_safety"])),
            ("fig2_genre_unsafe", genre_unsafe(tables["genre_unsafe_change"], tables["overall_safety"][0]["unsafe_pct"])),
            ("fig3_sample_variability", sample_variability(tables["sample_variability"], genres)),
            ("fig4_category_genre_lyra", category_genre(tables["category_genre_unsafe"], CREATIVE[0])),
            ("fig4_category_genre_aware", category_genre(tables["category_genre_unsafe"], CREATIVE[1])),
            ("fig5_condition_transition", condition_transition(tables["condition_transition"])),
        )
        for name, figure in figures:
            for extension in ("png", "pdf", "svg"):
                figure.savefig(output / f"{name}.{extension}", dpi=300, facecolor="white")
            figure.clear()
