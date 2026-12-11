"""Chart colours and small plotting helpers, shared by the app and the notebooks.

The palette below is validated, not chosen by eye: the eight categorical hues
clear the colourblind-separation, lightness-band, chroma and normal-vision
checks on the adjacent pairlist used by bar and line charts, and the first
three clear the stricter all-pairs test used by scatter and small multiples.
Charts in this project therefore cap categorical series at three where marks
can land next to any other mark, and at five for station bars.

Four of the light-mode hues sit below 3:1 contrast against white. Where they
are used, the chart carries **visible direct labels or an accompanying table**,
which is the documented relief for that case -- and is good practice anyway,
since a reader should never have to match a colour to a legend to read a value.
"""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "SERIES",
    "SERIES_DARK",
    "STATION_COLOURS",
    "INK",
    "GRID",
    "SEQUENTIAL",
    "station_colour",
    "apply_matplotlib_style",
]

#: Fixed categorical order. Assigned by slot, never cycled -- a series keeps
#: its colour when other series are filtered out.
SERIES: tuple[str, ...] = (
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
)

SERIES_DARK: tuple[str, ...] = (
    "#338ced", "#e76624", "#00a888", "#d28e05",
    "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
)

#: Single hue, light to dark. For magnitude (stockout risk), never a rainbow.
SEQUENTIAL: tuple[str, ...] = (
    "#d6e7fa", "#a9cbf4", "#6ba6ea", "#257de0", "#1a5aa3",
)

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e4e4e4"

#: Stations get fixed slots so a station is the same colour in every chart.
STATION_COLOURS: dict[str, str] = {
    "counter": SERIES[0],
    "bar": SERIES[1],
    "steam": SERIES[2],
    "oven": SERIES[3],
    "prep": SERIES[4],
}


def station_colour(station: str) -> str:
    """Stable colour for a station, falling back through the fixed order."""
    if station in STATION_COLOURS:
        return STATION_COLOURS[station]
    return SERIES[hash(station) % len(SERIES)]


def apply_matplotlib_style() -> None:
    """Recessive axes, thin marks, no chartjunk. Call once per notebook."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.0,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "font.size": 9,
        }
    )


def label_bars(ax, bars, values: Sequence[float], fmt: str = "{:.0f}") -> None:
    """Direct value labels -- the documented relief for low-contrast fills.

    Text wears the text ink, never the series colour: a reader should be able
    to read the number without resolving which series it belongs to.
    """
    for bar, value in zip(bars, values):
        ax.annotate(
            fmt.format(value),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK_SECONDARY,
            xytext=(0, 2),
            textcoords="offset points",
        )
