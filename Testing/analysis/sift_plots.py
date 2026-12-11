"""Draw and save plots of SIFT comparison data using NumPy and Matplotlib.

The comparison scripts use these functions for agreement, unpaired, CDF,
sorted, descriptor-bin and image heatmap plots; the interactive inspector
also uses the image and glyph helpers, and the explorer uses the pair
readers and the agreement panels. Coordinates have x increasing right
and y increasing down. A glyph is a circle of radius ``scale * sigma`` and
a radial line in the orientation direction.

The ``render_*`` functions save to the supplied path at 100 dpi, close the
figure after a successful save, and return the path unchanged. They do not
create parent directories. Reading, conversion, plotting and saving errors
propagate; a figure created before a failure is not explicitly closed.
"""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Callable
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator, FuncFormatter
from numpy.typing import ArrayLike, NDArray

# Colour-blind safe pair (Okabe-Ito): run a in orange, run b in blue.
COLOR_A = "#E69F00"
COLOR_B = "#0072B2"

# Colour-blind safe colours (Okabe-Ito) for several curves in one plot.
SERIES_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
                 "#D55E00", "#F0E442", "#000000"]

# The agreement levels of co-located pairs as in colocated.csv, lowest first,
# with a label and a colour (Okabe-Ito): vermillion where the orientation
# differs, reddish purple where only the descriptor differs, green where all
# agree.
LEVELS = ("position", "orientation", "descriptor")
LEVEL_LABELS = {"position": "orientation differs",
                "orientation": "only the descriptor differs",
                "descriptor": "orientation and descriptor agree"}
LEVEL_COLORS = {"position": "#D55E00", "orientation": "#CC79A7",
                "descriptor": "#009E73"}

# The pairs of a level split by best_at_position: "minor" where another
# keypoint at the same position agrees further. (class, level, minor, label),
# lowest first. Minor pairs are drawn hollow and hatched in the colour of
# their level.
PAIR_CLASSES = (
    ("orientation_differs", "position", False, "orientation differs"),
    ("orientation_differs_minor", "position", True,
     "orientation differs, another at the position agrees"),
    ("descriptor_differs", "orientation", False,
     "only the descriptor differs"),
    ("descriptor_differs_minor", "orientation", True,
     "only the descriptor differs, another at the position agrees"),
    ("agree", "descriptor", False, "orientation and descriptor agree"),
)


def pair_class(row: dict[str, str]) -> str:
    """Classify a co-located pair by agreement and best agreement at its position.

    Args:
        row: CSV row with an ``agreement`` level: ``"position"``,
            ``"orientation"``, or ``"descriptor"``. For the first two
            levels, optional ``best_at_position`` gives another agreement
            level; if absent, it defaults to ``agreement``.

    Returns:
        A name in ``PAIR_CLASSES``. ``"descriptor"`` always returns
        ``"agree"``, without inspecting ``best_at_position``. Otherwise,
        ``"position"`` returns ``"orientation_differs"`` and
        ``"orientation"`` returns ``"descriptor_differs"``. The suffix
        ``"_minor"`` is appended exactly when ``best_at_position`` is higher
        than ``agreement`` in the order position, orientation, descriptor.
        Equal or lower levels produce no suffix.

    Raises:
        KeyError: ``row`` lacks ``agreement``.
        ValueError: For a non-descriptor agreement, either the agreement or
            the supplied ``best_at_position`` is not a level in ``LEVELS``.
    """
    level = row["agreement"]
    if level == "descriptor":
        return "agree"
    name = "orientation_differs" if level == "position" else \
        "descriptor_differs"
    best = LEVELS.index(row.get("best_at_position", level))
    return name + "_minor" if best > LEVELS.index(level) else name


# Glyph radius in multiples of the keypoint's sigma.
GLYPH_SCALE = 3.0


def read_pgm(path: str | os.PathLike[str]) -> NDArray[Any]:
    """Read a P2 or P5 grayscale PGM image.

    Args:
        path: Path to the PGM file. The four header tokens may be separated
            by whitespace and comments beginning with ``#``.

    Returns:
        Array of shape ``(height, width)``. P2 samples are ``int32``;
        P5 samples are ``uint8`` when maxval is below 256 and big-endian
        unsigned 16-bit integers otherwise. Values are not rescaled.

    Raises:
        OSError: The file cannot be opened or read.
        ValueError: A header number or sample is invalid, the magic is not
            P2 or P5, or the data cannot fill the declared shape.

    Note:
        P5 pixel data starts one byte after the maxval token. Supply a
        complete, well-formed header: a truncated header is not rejected
        reliably.
    """
    with open(path, "rb") as f:
        raw = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while raw[pos:pos + 1].isspace():
            pos += 1
        if raw[pos:pos + 1] == b"#":
            while raw[pos:pos + 1] not in (b"\n", b"\r", b""):
                pos += 1
            continue
        start = pos
        while pos < len(raw) and not raw[pos:pos + 1].isspace():
            pos += 1
        tokens.append(raw[start:pos])
    magic = tokens[0]
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic == b"P5":
        dtype = np.uint8 if maxval < 256 else ">u2"
        data = np.frombuffer(raw, dtype=dtype, count=w * h, offset=pos + 1)
    elif magic == b"P2":
        data = np.array(raw[pos:].split()[:w * h], dtype=np.int32)
    else:
        raise ValueError(f"{path}: not a grey PGM ({magic!r})")
    return data.reshape(h, w)


def read_rows(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Read UTF-8 CSV rows using the first row as column names.

    Args:
        path: Path to a CSV file.

    Returns:
        Row dictionaries in file order as produced by ``csv.DictReader``.
        An empty file or a header with no records returns an empty list.

    Raises:
        OSError: The file cannot be opened or read.
        csv.Error: CSV parsing fails.
        UnicodeDecodeError: The file is not valid UTF-8.
    """
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# The columns of colocated.csv that the explorer and the pair inspector use,
# and "level" and "best", the agreement and best_at_position columns as
# indices into LEVELS.
PAIR_COLUMNS = ("a_x", "a_y", "a_sigma", "a_ori_deg",
                "b_x", "b_y", "b_sigma", "b_ori_deg",
                "pos_dist", "scale_ratio", "ori_diff_deg", "desc_dist")
PAIR_INDEX_COLUMNS = ("a_index", "b_index")
PAIRS_NPZ = "pairs.npz"


def pairs_from_csv(path: str | os.PathLike[str]) -> dict[str, NDArray[Any]]:
    """Convert co-located CSV rows to arrays used by the inspector and explorer.

    Args:
        path: CSV file containing every column in ``PAIR_COLUMNS`` and
            ``PAIR_INDEX_COLUMNS``, plus ``agreement`` and optionally
            ``best_at_position``.

    Returns:
        A dictionary of one-dimensional arrays in CSV row order.
        ``PAIR_COLUMNS`` are float32, index columns are int32, and ``level``
        and ``best`` are int32 indices into ``LEVELS`` (position=0,
        orientation=1, descriptor=2) of ``agreement`` and
        ``best_at_position``. ``best`` equals ``level`` in rows without
        ``best_at_position``. An empty CSV produces empty arrays for all
        keys.

    Raises:
        OSError: The file cannot be read.
        KeyError: A required column is missing from a data row.
        ValueError: A numeric cell is invalid or agreement or
            best_at_position is not a level.
    """
    rows = read_rows(path)
    out: dict[str, NDArray[Any]] = {
        c: np.array([float(r[c]) for r in rows], dtype=np.float32)
        for c in PAIR_COLUMNS
    }
    out.update({c: np.array([int(r[c]) for r in rows], dtype=np.int32)
                for c in PAIR_INDEX_COLUMNS})
    out["level"] = np.array([LEVELS.index(r["agreement"]) for r in rows],
                            dtype=np.int32)
    out["best"] = np.array([LEVELS.index(r.get("best_at_position",
                                               r["agreement"]))
                            for r in rows], dtype=np.int32)
    return out


def read_pairs(pair_dir: str | os.PathLike[str]) -> dict[str, NDArray[Any]]:
    """Read co-located pair arrays from a comparison directory.

    Args:
        pair_dir: Directory containing ``pairs.npz`` or ``colocated.csv``.

    Returns:
        When ``pairs.npz`` exists, all arrays in that archive keyed by their
        stored names, without schema validation. Otherwise, arrays converted
        from ``colocated.csv`` by :func:`pairs_from_csv`. The NPZ takes
        precedence even if the CSV is also present.

    Raises:
        OSError: A required file cannot be read.
        ValueError: The archive or CSV values cannot be decoded.
        KeyError: A required CSV column is missing.
    """
    npz = os.path.join(pair_dir, PAIRS_NPZ)
    if os.path.exists(npz):
        with np.load(npz) as data:
            return {k: data[k] for k in data.files}
    return pairs_from_csv(os.path.join(pair_dir, "colocated.csv"))


def glyphs(
    ax: Axes,
    xs: ArrayLike,
    ys: ArrayLike,
    sigmas: ArrayLike,
    oris_deg: ArrayLike,
    color: str,
    scale: float = GLYPH_SCALE,
    lw: float = 1.0,
    picker: object | None = None,
) -> tuple[PatchCollection, LineCollection]:
    """Add a circle and orientation line for each SIFT keypoint.

    Args:
        ax: Axes receiving the collections.
        xs: One-dimensional x coordinates.
        ys: Corresponding y coordinates.
        sigmas: Corresponding keypoint scales.
        oris_deg: Corresponding orientations in degrees.
        color: Matplotlib color for both collections.
        scale: Multiplier applied to each sigma to obtain the radius.
        lw: Line width for both collections.
        picker: Accepted for compatibility but currently unused.

    Returns:
        ``(circles, lines)`` as a ``PatchCollection`` and ``LineCollection``,
        already added to ``ax``. Each line ends at
        ``(x + radius * cos(angle), y + radius * sin(angle))``. Empty input
        creates empty collections.

    Raises:
        ValueError: Coordinates cannot be converted to floats or the arrays
            cannot be stacked together.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    r = np.asarray(sigmas, dtype=float) * scale
    t = np.radians(np.asarray(oris_deg, dtype=float))
    circles = PatchCollection([Circle((x, y), rr) for x, y, rr in zip(xs, ys, r)],
                              facecolor="none", edgecolor=color, linewidth=lw)
    ax.add_collection(circles)
    seg = np.stack([np.stack([xs, ys], axis=1),
                    np.stack([xs + r * np.cos(t), ys + r * np.sin(t)], axis=1)],
                   axis=1)
    lines = LineCollection(list(seg), colors=color, linewidths=lw)
    ax.add_collection(lines)
    return circles, lines


def show_image(ax: Axes, image: NDArray[Any]) -> None:
    """Display an image in grayscale with pixel-centered, downward y axes.

    Args:
        ax: Axes to modify.
        image: Image array accepted by ``imshow``, with height and width in
            the first two dimensions.

    Side Effects:
        Adds an image with nearest interpolation and fixed display limits
        0 and 255, sets x limits to ``(-0.5, width - 0.5)`` and y limits to
        ``(height - 0.5, -0.5)``, and removes both sets of ticks.
    """
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def figure_for(
    image: NDArray[Any], min_inches: float = 5.0, max_inches: float = 12.0
) -> Figure:
    """Create a figure sized from a two-dimensional image.

    Args:
        image: Array with shape ``(height, width)`` and nonzero long side.
        min_inches: Lower bound for the calculated long-side size.
        max_inches: Upper bound for the calculated long-side size.

    Returns:
        A new Matplotlib figure. The long-side size is
        ``min(max(max(width, height) / 100, min_inches), max_inches)``;
        dimensions follow the image aspect ratio, each with a 3-inch minimum.

    Raises:
        ValueError: The image shape does not unpack to height and width.
        ZeroDivisionError: Both image dimensions are zero.
    """
    h, w = image.shape
    inches = min(max(max(w, h) / 100.0, min_inches), max_inches)
    return plt.figure(figsize=(max(inches * w / max(w, h), 3),
                               max(inches * h / max(w, h), 3)))


def render_unpaired(
    pgm: str,
    pair_dir: str,
    out_png: str,
    label_a: str = "a",
    label_b: str = "b",
) -> str:
    """Save an image showing keypoints not co-located with the other run.

    Args:
        pgm: Input image path, passed to :func:`read_pgm`.
        pair_dir: Directory containing ``only_a.csv`` and ``only_b.csv``.
            Each data row must contain numeric ``x``, ``y``, ``sigma``, and
            ``ori_deg`` fields.
        out_png: Destination image path.
        label_a: Name shown with the count of unpaired a keypoints.
        label_b: Name shown with the count of unpaired b keypoints.

    Returns:
        ``out_png`` unchanged. Empty CSVs show a zero count and no glyphs
        for that run. Run a is orange and run b is blue.

    Raises:
        OSError: An input cannot be read or the output cannot be saved.
        KeyError: A required CSV field is absent.
        ValueError: An image or numeric CSV field is invalid.
    """
    image = read_pgm(pgm)
    only_a = read_rows(os.path.join(pair_dir, "only_a.csv"))
    only_b = read_rows(os.path.join(pair_dir, "only_b.csv"))
    fig = figure_for(image)
    ax = fig.add_axes(rect=(0, 0, 1, 0.92))
    show_image(ax, image)
    for rows, color in ((only_a, COLOR_A), (only_b, COLOR_B)):
        if rows:
            glyphs(ax, [float(r["x"]) for r in rows],
                   [float(r["y"]) for r in rows],
                   [float(r["sigma"]) for r in rows],
                   [float(r["ori_deg"]) for r in rows], color)
    fig.text(0.01, 0.99, f"only {label_a}: {len(only_a)}", color=COLOR_A,
             va="top", ha="left", fontsize=10, weight="bold")
    fig.text(0.99, 0.99, f"only {label_b}: {len(only_b)}", color=COLOR_B,
             va="top", ha="right", fontsize=10, weight="bold")
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def _ecdf(ax: Axes, values: ArrayLike, **kwargs: Any) -> None:
    """Add an empirical CDF step curve, or do nothing for empty values.

    Args:
        ax: Axes receiving the curve.
        values: One-dimensional values convertible to floats.
        **kwargs: Styling arguments forwarded to ``ax.step``.

    Side Effects:
        Sorts the values and draws a post-step curve whose x coordinates are
        ``[minimum, *sorted_values]`` and y coordinates are
        ``[0, 1/n, ..., 1]``. Repeated values remain repeated.

    Raises:
        ValueError: Values cannot be converted to floats.
    """
    v = np.sort(np.asarray(values, dtype=float))
    if v.size == 0:
        return
    y = np.arange(1, v.size + 1) / v.size
    ax.step(np.concatenate([[v[0]], v]), np.concatenate([[0.0], y]),
            where="post", **kwargs)


def log_axis(
    ax: Axes, which: Literal["x", "y"], bottom: float, top: float
) -> None:
    """Configure one axis with logarithmic limits, ticks and grid lines.

    Args:
        ax: Axes to modify.
        which: ``"x"`` or ``"y"``.
        bottom: Positive lower limit.
        top: Requested upper limit; raised to at least ``10 * bottom``.

    Side Effects:
        Sets the logarithmic scale and limits, labels powers of ten using
        positional formatting, and adds unlabeled minor ticks at 2 through 9
        times each power of ten. Both major and minor grid lines are enabled.
        Existing plotted data is not clipped by this function.

    Raises:
        ValueError: The logarithm of a nonpositive bound cannot be computed.
    """
    axis = ax.xaxis if which == "x" else ax.yaxis
    top = max(top, 10 * bottom)
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(bottom, top)
    decades = range(math.floor(math.log10(bottom)),
                    math.ceil(math.log10(top)) + 1)
    axis.set_major_locator(FixedLocator([10.0 ** k for k in decades]))
    axis.set_minor_locator(FixedLocator(
        [m * 10.0 ** k for k in decades for m in range(2, 10)]))
    axis.set_major_formatter(FuncFormatter(
        lambda v, _: np.format_float_positional(v, trim="-")))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.grid(True, which="major", axis=which, alpha=0.5)
    ax.grid(True, which="minor", axis=which, alpha=0.2)


def class_of_levels(level: ArrayLike, best: ArrayLike) -> NDArray[Any]:
    """Classify co-located pairs given as arrays of agreement levels.

    The array counterpart of :func:`pair_class`, for the ``level`` and
    ``best`` arrays of :func:`read_pairs`.

    Args:
        level: Indices into ``LEVELS`` of each pair's agreement.
        best: Indices into ``LEVELS`` of the best agreement at each pair's
            position, broadcastable against ``level``.

    Returns:
        A string array of :data:`PAIR_CLASSES` names in the broadcast shape.
        Pairs at the highest level are ``"agree"`` regardless of ``best``;
        others are ``"orientation_differs"`` (level 0) or
        ``"descriptor_differs"``, with ``"_minor"`` appended exactly when
        ``best`` is higher than ``level``.

    Raises:
        ValueError: The arrays cannot be broadcast together.
    """
    level = np.asarray(level)
    best = np.asarray(best)
    names = np.where(level == 0, "orientation_differs", "descriptor_differs")
    names = np.where(best > level, np.char.add(names, "_minor"), names)
    return np.where(level == len(LEVELS) - 1, "agree", names)


def agreement_scatter(
    ax: Axes,
    rot: ArrayLike,
    desc: ArrayLike,
    cls: ArrayLike,
    ori_tolerance: float = 2.0,
    desc_tolerance: float = 12.0,
) -> None:
    """Draw co-located pairs by rotation difference and descriptor distance.

    Args:
        ax: Axes to draw into.
        rot: Rotation difference of each pair in degrees; the absolute value
            is plotted.
        desc: Descriptor L2 distance of each pair.
        cls: :data:`PAIR_CLASSES` name of each pair, as returned by
            :func:`pair_class` or :func:`class_of_levels`.
        ori_tolerance: Orientation threshold in degrees, drawn vertically.
        desc_tolerance: Descriptor L2 threshold, drawn horizontally up to
            the orientation threshold.

    Side Effects:
        Plots one series per pair class, hollow for minor classes, with
        absolute rotation clipped to [0.01, 180] and descriptor distance
        clipped to [0.1, 1.2 * max(10 * desc_tolerance, distances)] on
        logarithmic axes. Adds the tolerance lines, a label for each region
        a tester can conclude from, axis labels and a legend. Empty inputs
        are supported.

    Raises:
        ValueError: The inputs have different lengths or a plot limit is
            invalid.
    """
    rot, desc, cls = np.abs(np.asarray(rot)), np.asarray(desc), \
        np.asarray(cls)
    rot_lo, desc_lo = 0.01, 0.1
    desc_hi = 1.2 * max([10 * desc_tolerance, *desc])
    for name, lv, minor, label in PAIR_CLASSES:
        sel = cls == name
        ax.plot(np.clip(rot[sel], rot_lo, 180.0),
                np.clip(desc[sel], desc_lo, desc_hi),
                "o" if minor else ".", markersize=3.5 if minor else 3,
                alpha=0.7, color=LEVEL_COLORS[lv],
                markerfacecolor="none" if minor else LEVEL_COLORS[lv],
                markeredgewidth=0.7, label=f"{label} ({int(sel.sum())})")
    log_axis(ax, "x", rot_lo, 180.0)
    log_axis(ax, "y", desc_lo, desc_hi)
    ax.axvline(ori_tolerance, color="grey", linewidth=0.8)
    ax.plot([rot_lo, ori_tolerance], [desc_tolerance, desc_tolerance],
            color="grey", linewidth=0.8)
    box = {"boxstyle": "round", "facecolor": "white", "alpha": 0.8,
           "edgecolor": "none"}
    ax.text(ori_tolerance * 1.15, desc_hi / 1.3,
            "orientation differs:\ndescriptor cannot be judged",
            fontsize=8, va="top", bbox=box)
    ax.text(rot_lo * 1.15, desc_hi / 1.3,
            "same orientation,\ndescriptor differs:\nsuspect descriptor",
            fontsize=8, va="top", bbox=box)
    ax.text(rot_lo * 1.15, desc_lo * 1.3, "all agree", fontsize=8,
            va="bottom", bbox=box)
    ax.set_xlabel(f"|rotation difference| (deg), below {rot_lo:g} at "
                  f"{rot_lo:g}; tolerance {ori_tolerance:g}")
    ax.set_ylabel(f"descriptor distance (L2), below {desc_lo:g} at "
                  f"{desc_lo:g}; tolerance {desc_tolerance:g}")
    ax.legend(fontsize=8, loc="lower right", framealpha=1)


def agreement_bars(
    ax: Axes, counts: dict[str, int], legend: bool = True
) -> None:
    """Draw stacked bars of the keypoints of both runs by pair class.

    Args:
        ax: Axes to draw into.
        counts: Integer counts with keys ``a``, ``b``, ``only_a``,
            ``only_b``, ``orientation_differs``,
            ``orientation_differs_minor``, ``descriptor_differs``,
            ``descriptor_differs_minor`` and ``similar_descriptor``, as
            produced by ``match_stats``.
        legend: Whether to add a legend below the axes.

    Side Effects:
        Stacks unpaired and the five pair-class counts for each run, the
        minor counts split off ``orientation_differs`` and
        ``descriptor_differs`` and drawn hatched. Segment numbers appear only
        when their width is at least 6% of ``max(a, b, 1)``. Sets the y tick
        labels and the x label.

    Raises:
        KeyError: A required count is missing.
    """
    c = counts
    n = {"orientation_differs_minor": c["orientation_differs_minor"],
         "orientation_differs": c["orientation_differs"]
         - c["orientation_differs_minor"],
         "descriptor_differs_minor": c["descriptor_differs_minor"],
         "descriptor_differs": c["descriptor_differs"]
         - c["descriptor_differs_minor"],
         "agree": c["similar_descriptor"]}
    segments = [("unpaired", "#BBBBBB", False, c["only_a"], c["only_b"])] + \
        [(label, LEVEL_COLORS[lv], minor, n[name], n[name])
         for name, lv, minor, label in PAIR_CLASSES]
    left_edge = np.zeros(2)
    # Numbers only on segments wide enough for them.
    min_labelled = 0.06 * max(c["a"], c["b"], 1)
    for label, color, minor, n_a, n_b in segments:
        widths = np.array([n_a, n_b], dtype=float)
        ax.barh([1, 0], widths, left=left_edge, label=label,
                color="white" if minor else color, edgecolor=color,
                hatch="////" if minor else None, linewidth=0)
        for y, w, x in zip((1, 0), widths, left_edge):
            if w >= min_labelled:
                ax.text(x + w / 2, y, str(int(w)), ha="center",
                        va="center", fontsize=8)
        left_edge += widths
    ax.set_yticks([1, 0], [f"a ({c['a']})", f"b ({c['b']})"])
    ax.set_xlabel("keypoints")
    if legend:
        ax.legend(fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False)


def render_agreement(
    out_png: str,
    title: str,
    rows: dict[str, list[dict[str, str]]],
    counts: dict[str, int],
    ori_tolerance: float = 2.0,
    desc_tolerance: float = 12.0,
) -> str:
    """Save a scatter plot of pair differences and stacked keypoint counts.

    Pairs are split into the :data:`PAIR_CLASSES`. A pair is minor when
    another keypoint at the same position agrees further (a minor problem);
    minor pairs are drawn hollow in the scatter plot and hatched in the
    stacked bars, in the colour of their level.

    Args:
        out_png: Destination image path.
        title: Figure title.
        rows: ``match_stats.read_rows``-shaped mapping. ``colocated`` rows
            require numeric ``ori_diff_deg`` and ``desc_dist`` and an
            ``agreement`` string, and may have a ``best_at_position``
            string (see :func:`pair_class`).
        counts: Integer counts with keys ``a``, ``b``, ``only_a``,
            ``only_b``, ``orientation_differs``,
            ``orientation_differs_minor``, ``descriptor_differs``,
            ``descriptor_differs_minor`` and ``similar_descriptor``.
        ori_tolerance: Orientation threshold in degrees, drawn vertically.
        desc_tolerance: Descriptor L2 threshold, drawn horizontally up to
            the orientation threshold.

    Returns:
        ``out_png`` unchanged. The left panel is drawn by
        :func:`agreement_scatter` and the right panel by
        :func:`agreement_bars`. Empty co-located rows are supported.

    Raises:
        KeyError: A required mapping key or row column is missing.
        ValueError: A numeric row value or plot limit is invalid.
        OSError: The output cannot be saved.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [3, 2]})
    pairs = rows["colocated"]
    agreement_scatter(left, [float(r["ori_diff_deg"]) for r in pairs],
                      [float(r["desc_dist"]) for r in pairs],
                      [pair_class(r) for r in pairs],
                      ori_tolerance, desc_tolerance)
    left.set_title("Co-located pairs: rotation and descriptor difference",
                   fontsize=10)
    agreement_bars(right, counts)
    right.set_title("Keypoints by agreement level", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def render_cdfs(
    out_png: str,
    title: str,
    series: list[tuple[str, dict[str, list[dict[str, str]]]]],
    pair_radius: float = 1.0,
) -> str:
    """Save empirical CDFs of descriptor and nearest-neighbor distances.

    Args:
        out_png: Destination image path.
        title: Figure title.
        series: ``(label, rows)`` pairs. Each rows mapping contains
            ``same_orientation`` and ``colocated`` rows with numeric
            ``desc_dist``, and ``nn_a`` and ``nn_b`` rows with numeric
            ``pos_dist``.
        pair_radius: Position of the vertical reference line in pixels.

    Returns:
        ``out_png`` unchanged. Descriptor curves are solid for
        same-orientation pairs and dashed for all co-located pairs.
        Nearest-neighbor curves are solid for a and dashed for b; their
        distances are floored at 0.01 and their x axis is logarithmic.
        The upper bound is 1.2 times the largest raw nearest-neighbor
        distance, or 1.2 when no such rows exist, subject to the minimum
        range imposed by :func:`log_axis`. Colors cycle through
        ``SERIES_COLORS``; labels are prefixed only for multiple series.
        Empty series or row lists produce no corresponding curves.

    Raises:
        KeyError: A required mapping key or row column is missing.
        ValueError: A distance is not numeric.
        OSError: The output cannot be saved.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, (label, rows) in enumerate(series):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        prefix = f"{label}: " if len(series) > 1 else ""
        same = rows["same_orientation"]
        _ecdf(left, [float(r["desc_dist"]) for r in same],
              color=color, label=f"{prefix}same orientation ({len(same)})")
        _ecdf(left, [float(r["desc_dist"]) for r in rows["colocated"]],
              color=color, linestyle="--",
              label=f"{prefix}all co-located ({len(rows['colocated'])})")
        _ecdf(right, [max(float(r["pos_dist"]), 0.01) for r in rows["nn_a"]],
              color=color, label=f"{prefix}a in b ({len(rows['nn_a'])})")
        _ecdf(right, [max(float(r["pos_dist"]), 0.01) for r in rows["nn_b"]],
              color=color, linestyle="--",
              label=f"{prefix}b in a ({len(rows['nn_b'])})")
    left.set_title("Descriptor distance (L2) of co-located keypoints",
                   fontsize=10)
    left.set_xlabel("descriptor distance (L2)")
    right.set_title("Pixel distance to the most similar descriptor",
                    fontsize=10)
    right.set_xlabel("pixel distance (px), below 0.01 drawn at 0.01")
    log_axis(right, "x", 0.01, 1.2 * max(
        [float(r["pos_dist"]) for _, rows in series
         for r in rows["nn_a"] + rows["nn_b"]], default=1.0))
    right.axvline(pair_radius, color="grey", linewidth=0.8)
    for ax in (left, right):
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("share of keypoints")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


# The plots of differences from the 2021 comparison scripts, redone on the
# pair files: sorted.png, descriptor_bins.png and image_heatmap.png.

DESC_BINS_CSV = "desc_bins.csv"

# Diverging colour map for b - a: orange where a is larger, a neutral grey at
# 0, blue where b is larger, like the glyph colours of the two runs.
DIVERGING = LinearSegmentedColormap.from_list(
    "a_grey_b", [COLOR_A, "#e8e8e8", COLOR_B])


def read_desc_bins(
    pair_dir: str | os.PathLike[str],
) -> dict[str, tuple[int, NDArray[Any], NDArray[Any]]] | None:
    """Read descriptor-element sums from ``desc_bins.csv``.

    Args:
        pair_dir: Directory potentially containing ``desc_bins.csv``.

    Returns:
        ``None`` if the file is absent; otherwise a mapping from subset to
        ``(pairs, sum_diff, sum_abs_diff)``. Both sums are float arrays of
        length 128 initialized to zero. Each row sets its element index and
        replaces the subset's pair count; repeated elements and counts use
        the last row. An existing CSV without data rows returns ``{}``.

    Raises:
        OSError: The file cannot be read.
        KeyError: A row lacks ``subset``, ``element``, ``pairs``,
            ``sum_diff``, or ``sum_abs_diff``.
        ValueError: A numeric field cannot be converted.
        IndexError: An element index is outside NumPy's valid range for 128
            elements; negative indices follow NumPy indexing rules.
    """
    path = os.path.join(pair_dir, DESC_BINS_CSV)
    if not os.path.exists(path):
        return None
    out = {}
    for r in read_rows(path):
        _, s, a = out.setdefault(
            r["subset"], [0, np.zeros(128), np.zeros(128)])
        i = int(r["element"])
        out[r["subset"]][0] = int(r["pairs"])
        s[i] = float(r["sum_diff"])
        a[i] = float(r["sum_abs_diff"])
    return {k: tuple(v) for k, v in out.items()}


def merge_desc_bins(
    bins_list: list[dict[str, tuple[int, NDArray[Any], NDArray[Any]]] | None],
) -> dict[str, tuple[int, NDArray[Any], NDArray[Any]]] | None:
    """Sum descriptor-bin data across images.

    Args:
        bins_list: Per-image mappings from :func:`read_desc_bins`, including
            optional ``None`` or empty mappings.

    Returns:
        ``None`` when all entries are empty or ``None``. Otherwise, a new
        mapping with the first nonempty mapping's keys. Each value contains
        the sum of pair counts, signed sums and absolute sums for that key.
        Keys present only in later mappings are ignored.

    Raises:
        KeyError: A later nonempty mapping lacks a key from the first.
        ValueError: Array shapes cannot be broadcast for addition.
    """
    nonempty_bins = [b for b in bins_list if b]
    if not nonempty_bins:
        return None
    return {k: (sum(b[k][0] for b in nonempty_bins),
                np.asarray(sum(b[k][1] for b in nonempty_bins)),
                np.asarray(sum(b[k][2] for b in nonempty_bins)))
            for k in nonempty_bins[0]}


def _sorted_panel(
    ax: Axes,
    values: ArrayLike,
    bottom: float,
    top: float,
    ylabel: str,
    title: str,
    **kwargs: Any,
) -> NDArray[Any]:
    """Plot sorted values on a logarithmic y axis.

    Args:
        ax: Axes to modify.
        values: One-dimensional values convertible to floats.
        bottom: Positive lower y limit and clipping bound.
        top: Upper clipping bound and requested axis limit.
        ylabel: Y-axis label.
        title: Panel title.
        **kwargs: Styling arguments forwarded to ``ax.plot``.

    Returns:
        Sorted, unclipped float array. The drawn values are clipped to
        ``[bottom, top]`` and plotted at x positions 1 through n; empty
        input draws an empty line and sets x limits to ``(0, 1)``.

    Raises:
        ValueError: Values or logarithmic bounds are invalid.
    """
    v = np.sort(np.asarray(values, dtype=float))
    ax.plot(np.arange(1, len(v) + 1), np.clip(v, bottom, top), **kwargs)
    log_axis(ax, "y", bottom, top)
    ax.set_xlim(0, max(len(v), 1))
    ax.set_xlabel("keypoints, sorted by the value")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    return v


def render_sorted(
    out_png: str,
    title: str,
    rows: dict[str, list[dict[str, str]]],
) -> str:
    """Save sorted nearest-descriptor and co-located difference plots.

    Args:
        out_png: Destination image path.
        title: Figure title.
        rows: Mapping with ``nn_a`` rows containing numeric ``desc_dist``
            and ``second_desc_dist``, and ``colocated`` rows containing
            numeric ``pos_dist`` and ``ori_diff_deg``.

    Returns:
        ``out_png`` unchanged. The first panel plots both descriptor
        distances in stable ascending order of best distance, clipping below
        1 and above 1.2 times the maximum of 1, all best distances and finite
        second distances. The other panels independently sort co-located
        pixel distances and absolute rotation differences, clipping them to
        their displayed logarithmic ranges. Empty row lists are supported.

    Raises:
        KeyError: A required mapping key or row column is missing.
        ValueError: A numeric row value or plot limit is invalid.
        OSError: The output cannot be saved.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    nn = rows["nn_a"]
    best = np.array([float(r["desc_dist"]) for r in nn])
    second = np.array([float(r["second_desc_dist"]) for r in nn])
    order = np.argsort(best, kind="stable")
    # 1.0 also stands for empty arrays.
    top = 1.2 * max([1.0, *second[np.isfinite(second)], *best])
    ax = axes[0]
    x = np.arange(1, len(nn) + 1)
    ax.plot(x, np.clip(second[order], 1.0, top), ".", markersize=1.5,
            color=COLOR_A, label="second most similar")
    ax.plot(x, np.clip(best[order], 1.0, top), color=COLOR_B, linewidth=2,
            label="most similar")
    log_axis(ax, "y", 1.0, top)
    ax.set_xlim(0, max(len(nn), 1))
    ax.set_xlabel("keypoints of a, sorted by the most similar")
    ax.set_ylabel("descriptor distance (L2), below 1 at 1")
    ax.set_title("Most similar descriptors in b", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right", framealpha=1)
    pairs = rows["colocated"]
    # Co-located keypoints are mostly at the same position up to float
    # rounding, hence the much lower end than elsewhere.
    _sorted_panel(axes[1], [float(r["pos_dist"]) for r in pairs], 1e-5,
                  1.2 * max([float(r["pos_dist"]) for r in pairs],
                            default=1.0),
                  "pixel distance (px), below 0.00001 at 0.00001",
                  "Pixel distance of the co-located pairs", color="#333333",
                  linewidth=2)
    _sorted_panel(axes[2], [abs(float(r["ori_diff_deg"])) for r in pairs],
                  0.01, 180.0, "rotation difference (deg), below 0.01 at 0.01",
                  "Rotation difference of the co-located pairs",
                  color="#333333", linewidth=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def _bin_grids(values: ArrayLike) -> NDArray[Any]:
    """Reshape 128 descriptor elements into eight 4-by-4 grids.

    Args:
        values: Array-like containing exactly 128 values convertible to
            floats, in VLFeat element order.

    Returns:
        Float array of shape ``(8, 4, 4)`` where
        ``result[bin, row, column]`` is the input element at
        ``32 * row + 8 * column + bin``.

    Raises:
        ValueError: Values cannot be converted or reshaped to 128 elements.
    """
    return np.asarray(values, dtype=float).reshape(4, 4, 8).transpose(2, 0, 1)


def render_desc_bins(
    out_png: str,
    title: str,
    bins: dict[str, tuple[int, NDArray[Any], NDArray[Any]]],
) -> str:
    """Save 4-by-4 descriptor difference heatmaps for eight orientations.

    Args:
        out_png: Destination image path.
        title: Figure title.
        bins: Mapping as returned by :func:`read_desc_bins`. The
            ``same_orientation`` and ``colocated`` entries each contain a
            pair count and signed and absolute sum arrays of length 128.

    Returns:
        ``out_png`` unchanged. The three rows show mean absolute difference
        for same-orientation pairs, mean signed difference for those pairs,
        and mean absolute difference for all co-located pairs. Sums are
        divided by ``max(pairs, 1)``. Missing subsets use zero counts and
        arrays. The signed color scale is symmetric about zero; each row's
        color limit has a minimum magnitude of 1e-6.

    Raises:
        ValueError: A sum cannot be reshaped into 128 descriptor elements.
        OSError: The output cannot be saved.
    """
    rows = [("same_orientation", "abs", "same orientation, mean |b - a|"),
            ("same_orientation", "signed", "same orientation, mean b - a"),
            ("colocated", "abs", "all co-located, mean |b - a|")]
    fig, axes = plt.subplots(len(rows), 8, figsize=(15, 6.2))
    for k, (subset, kind, label) in enumerate(rows):
        pairs, s, a = bins.get(subset, (0, np.zeros(128), np.zeros(128)))
        mean = (s if kind == "signed" else a) / max(pairs, 1)
        grids = _bin_grids(mean)
        if kind == "signed":
            lim = max(float(np.abs(grids).max()), 1e-6)
            cmap, vmin, vmax = DIVERGING, -lim, lim
        else:
            cmap, vmin, vmax = "Blues", 0.0, max(float(grids.max()), 1e-6)
        for b in range(8):
            ax = axes[k, b]
            im = ax.imshow(grids[b], cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_title(f"bin {b} ({b * 45}°)", fontsize=9)
            if b == 0:
                ax.set_ylabel(f"{label}\n{pairs} pairs", fontsize=8)
        fig.colorbar(im, ax=list(axes[k]), fraction=0.015, pad=0.01)
    fig.suptitle(f"{title}\nDescriptor differences per orientation bin over "
                 "the 4 x 4 cells (byte units)", fontsize=11)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def heatmap_cell(width: int, height: int) -> int:
    """Calculate the square heatmap cell size in pixels.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        ``max(4, int(round(max(width, height) / 32)))``. Python's usual
        round-to-even behavior applies at half-integer values.
    """
    return max(4, round(max(width, height) / 32))


def _cell_stat(
    idx: NDArray[Any],
    values: ArrayLike,
    ncells: int,
    stat: Callable[[NDArray[Any]], float],
) -> NDArray[Any]:
    """Apply a statistic to values grouped by flattened cell index.

    Args:
        idx: One-dimensional integer cell indices aligned with ``values``.
        values: One-dimensional values to group.
        ncells: Number of output cells.
        stat: Callable receiving each nonempty cell's values and returning a
            scalar suitable for a float array.

    Returns:
        Float array of length ``ncells`` with each occupied cell set to
        ``stat`` of its values and unoccupied cells set to NaN. Values within
        each group retain their input order. Empty input yields all NaNs.

    Raises:
        IndexError: Indices are out of range or values do not align with idx.
        ValueError: A result cannot be assigned to the float array.
    """
    grid = np.full(ncells, np.nan)
    order = np.argsort(idx, kind="stable")
    cells, starts = np.unique(idx[order], return_index=True)
    for c, part in zip(cells, np.split(np.asarray(values)[order], starts[1:])):
        grid[c] = stat(part)
    return grid


def _log_colorbar(
    fig: Figure, im: AxesImage, ax: Axes, vmin: float, vmax: float
) -> None:
    """Add a horizontal logarithmic colorbar with power-of-ten ticks.

    Args:
        fig: Figure receiving the colorbar.
        im: Image providing the color mapping.
        ax: Axes associated with the colorbar.
        vmin: Positive lower bound for tick selection.
        vmax: Positive upper bound for tick selection.

    Side Effects:
        Adds a horizontal colorbar and labels only powers of ten within the
        inclusive bounds, using general-format numeric labels.

    Raises:
        ValueError: A bound is nonpositive.
    """
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                       orientation="horizontal")
    ticks = [10.0 ** k for k in range(math.floor(math.log10(vmin)),
                                      math.ceil(math.log10(vmax)) + 1)
             if vmin <= 10.0 ** k <= vmax]
    bar.set_ticks(ticks)
    bar.set_ticklabels([f"{t:g}" for t in ticks])


def render_image_heatmap(
    pgm: str,
    pairs: dict[str, NDArray[Any]],
    out_png: str,
    title: str = "",
) -> str:
    """Save per-cell pair statistics overlaid on the input image.

    Args:
        pgm: Input image path, passed to :func:`read_pgm`.
        pairs: Aligned one-dimensional arrays from :func:`read_pairs`,
            containing ``a_x``, ``a_y``, ``level``, ``ori_diff_deg`` and
            ``desc_dist``.
        out_png: Destination image path.
        title: Text prepended to the figure title.

    Returns:
        ``out_png`` unchanged. Positions are assigned by floor division by
        :func:`heatmap_cell` and clipped to the image's cell grid. The three
        panels show the fraction with ``level == 0``, the 90th percentile of
        absolute rotation difference, and the 90th percentile of descriptor
        distance. Empty cells remain NaN. Rotation uses a logarithmic color
        scale from 0.01 to 180; descriptor distance uses one from 1 to
        ``max(10, all descriptor distances)``. Values are clipped to each
        displayed scale. An empty set of pairs produces empty cells.

    Raises:
        OSError: The image cannot be read or output cannot be saved.
        KeyError: A required pair array is absent.
        ValueError: Image or array shapes, or numeric plot data, are invalid.
    """
    image = read_pgm(pgm)
    h, w = image.shape
    cell = heatmap_cell(w, h)
    nx, ny = -(-w // cell), -(-h // cell)
    cx = np.clip((pairs["a_x"] // cell).astype(int), 0, nx - 1)
    cy = np.clip((pairs["a_y"] // cell).astype(int), 0, ny - 1)
    idx = cy * nx + cx
    rot = np.abs(pairs["ori_diff_deg"])
    desc = pairs["desc_dist"]

    def p90(v: NDArray[Any]) -> float:
        """Return the NumPy 0.9 quantile of a nonempty cell's values."""
        return np.quantile(v, 0.9)

    panels = [
        (_cell_stat(idx, pairs["level"] == 0, nx * ny, np.mean), None,
         0.0, 1.0, "share of pairs whose orientation differs"),
        (_cell_stat(idx, rot, nx * ny, p90), "log", 0.01, 180.0,
         "rotation difference (deg), 90th percentile"),
        (_cell_stat(idx, desc, nx * ny, p90), "log", 1.0,
         max([10.0, *desc]),
         "descriptor distance (L2), 90th percentile")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6 * h / w + 1.6),
                             layout="constrained")
    for ax, (grid, scale, vmin, vmax, label) in zip(axes, panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, alpha=0.5,
                  extent=(0, w, h, 0))
        norm = LogNorm(vmin, vmax) if scale == "log" else None
        im = ax.imshow(np.clip(grid.reshape(ny, nx), vmin, vmax),
                       cmap="Blues", norm=norm,
                       vmin=None if norm else vmin, vmax=None if norm else vmax,
                       extent=(0, nx * cell, ny * cell, 0), alpha=0.85,
                       interpolation="nearest")
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=10)
        if norm:
            _log_colorbar(fig, im, ax, vmin, vmax)
        else:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                         orientation="horizontal")
    fig.suptitle(f"{title}\nco-located pairs in cells of {cell} x {cell} px",
                 fontsize=11)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png
