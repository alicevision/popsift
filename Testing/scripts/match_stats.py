"""Statistics and reports from the pair files of popsift-compareSiftFiles.

For every image, popsift-compareSiftFiles --pair-dir writes colocated.csv,
only_a.csv and only_b.csv, where a is the run under test and b the reference,
and desc_nn_a.csv / desc_nn_b.csv, the descriptor nearest neighbour of every
keypoint of a in b and of b in a. This module turns them into statistics per
image and for a whole image set, and writes summary.csv, summary.json and
report.md. It decides nothing: pass/fail limits are applied by the caller
(see check_limits).

Keypoints of a and b are paired by position and scale only (co-located).
Every co-located pair then reaches one of three agreement levels, which tell
a tester where two implementations or parameter sets part ways:

    position    = co-located, but the orientations differ by more than
                  ORI_TOLERANCE_DEG: the orientation computation differs, and
                  nothing can be concluded about the descriptor extraction
    orientation = also the same orientation, but the descriptors differ by
                  more than DESC_TOLERANCE_L2: a strong hint at a difference
                  in the descriptor extraction
    descriptor  = also a similar descriptor

and the three indicators are

    recall    = co-located / keypoints of b   (pyramid, DoG and extrema
    precision = co-located / keypoints of a    detection agree)
    orientation agreement = same orientation / co-located
    descriptor agreement  = similar descriptor / same orientation
    descriptor distance = L2 distance of two 128-value descriptors in byte
                units (0-255 per value)
    nearest-descriptor agreement a (b) = share of the co-located keypoints
                of a (b) whose most similar descriptor in the other run is
                their co-located keypoint; anything below 1 means that the
                most similar descriptor belongs to a keypoint somewhere else
    nearest descriptor in place a (b) = keypoints of a (b) whose most similar
                descriptor in the other run belongs to a keypoint within the
                pairing radius max(1 px, 0.5 sigma); "distinctive" ones also
                pass Lowe's ratio test, most similar < 0.8 * second most
                similar descriptor distance

Metric names carry their unit: _px pixels, _deg degrees, _l2 descriptor
distance.

Standard library only, Python 3.8 or newer.

The public data flow is ``read_rows`` -> ``image_stats`` -> ``set_stats``.
Statistics dictionaries contain ``counts``, agreement ratios, ``metrics``,
and the private ``_rows`` used when pooling images. A zero denominator gives
``None`` for the corresponding ratio. ``write_report`` writes CSV, JSON, and
Markdown representations of the image entries and pooled set statistics.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import os
from collections.abc import Callable
from typing import Any

# The tolerances of the agreement levels, passed to popsift-compareSiftFiles:
# a co-located pair has the same orientation if the orientations differ by at
# most ORI_TOLERANCE_DEG, and also a similar descriptor if the descriptor
# distance is at most DESC_TOLERANCE_L2. 12 is a little more than sqrt(128):
# every one of the 128 byte values may differ by 1.
ORI_TOLERANCE_DEG = 2.0
DESC_TOLERANCE_L2 = 12.0

# The agreement levels in the agreement column of colocated.csv, lowest
# first. Every level includes the ones before it.
LEVELS = ("position", "orientation", "descriptor")

# The pairing radius, max(PAIR_RADIUS_MIN_PX, PAIR_RADIUS_SIGMA * sigma),
# as popsift-compareSiftFiles uses it by default, and Lowe's ratio.
PAIR_RADIUS_MIN_PX = 1.0
PAIR_RADIUS_SIGMA = 0.5
LOWE_RATIO = 0.8

# The files of a pair folder, by source name.
SOURCES = {
    "colocated": "colocated.csv",
    "nn_a": "desc_nn_a.csv",
    "nn_b": "desc_nn_b.csv",
}

_DESC_EDGES = [0, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, math.inf]
_NN_POS_EDGES = [0, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 500, math.inf]

# Quantities as named in summary.json and summary.csv, with their unit in the
# name (px: pixels, deg: degrees, l2: L2 distance of descriptors in byte
# units): the source rows ("same_orientation" is a subset of "colocated"),
# the column, a label for readers and the histogram bin edges.
METRICS = {
    "pos_dist_px": (
        "colocated",
        "pos_dist",
        "pixel distance (px)",
        [0, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, math.inf],
    ),
    "dx_px": (
        "colocated",
        "dx",
        "offset x, b - a (px)",
        [-math.inf, -1, -0.5, -0.1, -0.01, 0.01, 0.1, 0.5, 1, math.inf],
    ),
    "dy_px": (
        "colocated",
        "dy",
        "offset y, b - a (px)",
        [-math.inf, -1, -0.5, -0.1, -0.01, 0.01, 0.1, 0.5, 1, math.inf],
    ),
    "scale_ratio": (
        "colocated",
        "scale_ratio",
        "scale ratio (b/a)",
        [0, 0.8, 0.9, 0.95, 0.99, 1.01, 1.05, 1.1, 1.25, math.inf],
    ),
    "ori_diff_deg": (
        "colocated",
        "ori_diff_deg",
        "rotation difference, b - a (deg)",
        [-180, -45, -10, -5, -1, -0.1, 0.1, 1, 5, 10, 45, 180],
    ),
    "abs_ori_diff_deg": (
        "colocated",
        "ori_diff_deg",
        "|rotation difference| (deg)",
        [0, 0.1, 0.5, 1, 2, 5, 10, 20, 45, 90, 180],
    ),
    "desc_dist_l2": ("colocated", "desc_dist", "descriptor distance (L2)", _DESC_EDGES),
    "same_ori_desc_dist_l2": (
        "same_orientation",
        "desc_dist",
        "descriptor distance (L2), same orientation",
        _DESC_EDGES,
    ),
    "nn_a_pos_dist_px": (
        "nn_a",
        "pos_dist",
        "a to the most similar descriptor in b: pixel distance (px)",
        _NN_POS_EDGES,
    ),
    "nn_b_pos_dist_px": (
        "nn_b",
        "pos_dist",
        "b to the most similar descriptor in a: pixel distance (px)",
        _NN_POS_EDGES,
    ),
    "nn_a_desc_dist_l2": (
        "nn_a",
        "desc_dist",
        "a to the most similar descriptor in b: descriptor distance (L2)",
        _DESC_EDGES,
    ),
    "nn_b_desc_dist_l2": (
        "nn_b",
        "desc_dist",
        "b to the most similar descriptor in a: descriptor distance (L2)",
        _DESC_EDGES,
    ),
}

QUANTILES = (("median", 0.5), ("p90", 0.9), ("p99", 0.99))


def read_csv(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Read a CSV file as dictionaries whose values are strings.

    Args:
        path: CSV file path. The file must have a header row.

    Returns:
        One dictionary per data row, keyed by the CSV header names. An empty
        file with a header returns an empty list.

    Raises:
        OSError: The file cannot be opened or read.
        csv.Error: The file contains malformed CSV data.
    """
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_rows(pair_dir: str | os.PathLike[str]) -> dict[str, list[dict[str, str]]]:
    """Read pair CSVs and derive the orientation and descriptor subsets.

    ``colocated.csv`` is required. Missing ``desc_nn_a.csv`` or
    ``desc_nn_b.csv`` files are represented by empty lists. The two derived
    lists preserve the order of ``colocated.csv``.

    Args:
        pair_dir: Directory containing the comparison CSV files.

    Returns:
        A mapping with ``colocated``, ``nn_a``, ``nn_b``,
        ``same_orientation``, and ``similar_descriptor`` row lists.
        ``same_orientation`` includes every co-located row whose
        ``agreement`` is not ``"position"``; ``similar_descriptor`` includes
        only rows whose agreement is ``"descriptor"``.

    Raises:
        OSError: A required CSV cannot be opened or read.
        csv.Error: A CSV file contains malformed data.
    """
    rows = {}
    for source, name in SOURCES.items():
        path = os.path.join(pair_dir, name)
        rows[source] = (
            read_csv(path) if source == "colocated" or os.path.exists(path) else []
        )
    rows["same_orientation"] = [
        r for r in rows["colocated"] if r["agreement"] != "position"
    ]
    rows["similar_descriptor"] = [
        r for r in rows["colocated"] if r["agreement"] == "descriptor"
    ]
    return rows


def metric_values(rows: dict[str, list[dict[str, str]]], key: str) -> list[float]:
    """Extract the numeric samples for one metric.

    Args:
        rows: Mapping returned by :func:`read_rows`.
        key: Name in ``METRICS``.

    Returns:
        Floating-point values from the metric's source rows. The
        ``abs_ori_diff_deg`` metric returns absolute values; other metrics
        retain their CSV sign and order.

    Raises:
        KeyError: ``key`` or a required source/column is absent.
        ValueError: A selected CSV cell is not a valid float.
    """
    source, column = METRICS[key][0], METRICS[key][1]
    values = [float(r[column]) for r in rows[source]]
    if key == "abs_ori_diff_deg":
        values = [abs(x) for x in values]
    return values


def _nn_agreement(nn_rows: list[dict[str, str]]) -> tuple[float | None, int]:
    """Measure nearest-neighbour identity agreement among paired queries.

    Rows with a negative ``colocated_index`` are excluded. The comparison
    between ``n_index`` and ``colocated_index`` is an exact string comparison,
    as both fields come from the CSV reader.

    Args:
        nn_rows: Rows from one descriptor-nearest-neighbour CSV.

    Returns:
        ``(agreement, paired_count)``. Agreement is the share of retained rows
        where the nearest-neighbour index equals the co-located index; when
        no rows are retained, returns ``(None, 0)``.

    Raises:
        KeyError: A required CSV column is missing.
        ValueError: ``colocated_index`` is not an integer.
    """
    paired = [r for r in nn_rows if int(r["colocated_index"]) >= 0]
    if not paired:
        return None, 0
    agree = sum(1 for r in paired if r["n_index"] == r["colocated_index"])
    return agree / len(paired), len(paired)


def _nn_in_place(nn_rows: list[dict[str, str]]) -> tuple[int, int]:
    """Count nearest neighbours inside the pairing radius and ratio test.

    A row is in place when ``pos_dist <= max(PAIR_RADIUS_MIN_PX,
    PAIR_RADIUS_SIGMA * q_sigma)``. It is distinctive when its descriptor
    distance is strictly less than ``LOWE_RATIO * second_desc_dist``.

    Args:
        nn_rows: Rows from one descriptor-nearest-neighbour CSV.

    Returns:
        ``(in_place_count, distinctive_count)``. The second count is a subset
        of the first.

    Raises:
        KeyError: A required CSV column is missing.
        ValueError: A required numeric CSV cell cannot be parsed.
    """
    in_place = [
        r
        for r in nn_rows
        if float(r["pos_dist"])
        <= max(PAIR_RADIUS_MIN_PX, PAIR_RADIUS_SIGMA * float(r["q_sigma"]))
    ]
    distinctive = sum(
        1
        for r in in_place
        if float(r["desc_dist"]) < LOWE_RATIO * float(r["second_desc_dist"])
    )
    return len(in_place), distinctive


def _merge_rows(per_image: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Concatenate each image's source rows without changing their order.

    Args:
        per_image: Statistics dictionaries produced by :func:`image_stats`.

    Returns:
        A mapping from source name to the concatenated rows stored under each
        image's private ``_rows`` key. Sources absent from every image are
        omitted.
    """
    merged = {}
    for s in per_image:
        for source, rows in s["_rows"].items():
            merged.setdefault(source, []).extend(rows)
    return merged


def _quantile(sorted_values: list[float], q: float) -> float | None:
    """Compute a linearly interpolated quantile from ascending values.

    Args:
        sorted_values: Values sorted in non-decreasing order.
        q: Quantile fraction in the inclusive range 0 to 1.

    Returns:
        ``None`` for an empty list. Otherwise interpolates between adjacent
        ranks using position ``(n - 1) * q``; endpoints return the minimum
        and maximum.

    ``q`` is expected to be between 0 and 1; it is not validated.
    """
    if not sorted_values:
        return None
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def describe(values: list[float], edges: list[float]) -> dict[str, Any]:
    """Calculate distribution statistics and a histogram.

    Histogram bin ``i`` covers ``edges[i] <= value < edges[i + 1]``; the
    final bin also includes its upper edge. Samples outside the edge range
    are not counted. Edges are assumed to be ascending and are not validated.
    Edges are expected to contain at least two boundaries. They are not
    validated; malformed edge lists may produce an empty histogram or raise
    ``IndexError`` while binning values.

    Args:
        values: Numeric samples. Input order is not significant.
        edges: Ordered histogram boundaries.

    Returns:
        A dictionary with ``n``, ``mean``, ``median``, ``p90``, ``p99``,
        ``min``, ``max``, and ``histogram``. For no samples, the count is zero
        and all six statistics are ``None``. ``histogram`` contains JSON-safe
        ``edges`` and a ``counts`` list with one entry per adjacent edge pair.
        Infinite edges are encoded as ``"inf"`` and ``"-inf"``.

    Raises:
        IndexError: Binning values with fewer than two edges can index a
            missing final edge or histogram bin.
    """
    v = sorted(values)
    out = {"n": len(v)}
    if v:
        out["mean"] = sum(v) / len(v)
        for name, q in QUANTILES:
            out[name] = _quantile(v, q)
        out["min"] = v[0]
        out["max"] = v[-1]
    else:
        out.update({k: None for k in ("mean", "median", "p90", "p99", "min", "max")})
    # Bin i holds edges[i] <= x < edges[i + 1], the last bin also its upper
    # edge. Values outside the edges are not counted.
    counts = [0] * (len(edges) - 1)
    for x in v:
        i = bisect.bisect_right(edges, x) - 1
        if x == edges[-1]:
            i = len(counts) - 1
        if 0 <= i < len(counts):
            counts[i] += 1
    out["histogram"] = {"edges": [_json_num(e) for e in edges], "counts": counts}
    return out


def _json_num(x: float) -> str | float:
    """Convert infinities to JSON strings while preserving finite numbers.

    Args:
        x: Numeric histogram edge.

    Returns:
        ``"inf"`` or ``"-inf"`` for positive or negative infinity;
        otherwise the original number.
    """
    if x == math.inf:
        return "inf"
    if x == -math.inf:
        return "-inf"
    return x


def image_stats(pair_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Compute statistics for one comparison's pair directory.

    Requires ``colocated.csv``, ``only_a.csv``, and ``only_b.csv``.
    Nearest-neighbour CSVs are optional and treated as empty when absent.

    Args:
        pair_dir: Directory written by ``popsift-compareSiftFiles
            --pair-dir`` for one image comparison.

    Returns:
        The statistics mapping described by :func:`_stats`, including source
        rows under ``_rows`` for later pooling.

    Raises:
        OSError: A required CSV cannot be read.
        csv.Error: A CSV file contains malformed data.
        KeyError: A required CSV column is missing.
        ValueError: A required numeric CSV cell cannot be parsed.
    """
    rows = read_rows(pair_dir)
    only_a = read_csv(os.path.join(pair_dir, "only_a.csv"))
    only_b = read_csv(os.path.join(pair_dir, "only_b.csv"))
    return _stats(
        rows, len(rows["colocated"]) + len(only_a), len(rows["colocated"]) + len(only_b)
    )


def _share(part: int, whole: int) -> float | None:
    """Divide two counts, representing an empty denominator as ``None``.

    Args:
        part: Numerator count.
        whole: Denominator count.

    Returns:
        The floating-point ratio, or ``None`` when ``whole`` is zero.
    """
    return part / whole if whole else None


def _minor(rows: dict[str, list[dict[str, str]]], level: str) -> int:
    """Count the co-located pairs of a level that are only a minor problem.

    Agreement levels are ordered from least to most agreement:
    ``"position"``, ``"orientation"``, then ``"descriptor"``. A row is
    counted when its ``"agreement"`` equals ``level`` and its
    ``"best_at_position"`` value is later in that order. Each matching row
    contributes one to the count.

    Args:
        rows: Mapping containing a ``"colocated"`` list of row mappings.
            Every row must have an ``"agreement"`` value. Rows whose
            agreement equals ``level`` must also have a valid
            ``"best_at_position"`` value.
        level: Agreement level to count. Must be one of ``"position"``,
            ``"orientation"``, or ``"descriptor"``.

    Returns:
        Number of rows at ``level`` whose ``"best_at_position"`` value
        indicates that another pair agrees,

    Raises:
        KeyError: ``rows`` lacks ``"colocated"``, a row lacks
            ``"agreement"``, or a matching row lacks ``"best_at_position"``.
        ValueError: ``level`` is invalid, or a matching row's
            ``"best_at_position"`` value is invalid.
    """
    rank = LEVELS.index(level)
    return sum(
        1
        for r in rows["colocated"]
        if r["agreement"] == level and LEVELS.index(r["best_at_position"]) > rank
    )


def _stats(rows: dict[str, list[dict[str, str]]], n_a: int, n_b: int) -> dict[str, Any]:
    """Build the common statistics structure from source rows and totals.

    Args:
        rows: ``read_rows``-style source mapping, including ``colocated``,
            ``same_orientation``, ``similar_descriptor``, ``nn_a``, and
            ``nn_b``.
        n_a: Total keypoints in run A, including unpaired keypoints.
        n_b: Total keypoints in run B, including unpaired keypoints.

    Returns:
        A mapping with integer ``counts``, four agreement ratios
        (``recall``, ``precision``, ``ori_agreement``, ``desc_agreement``),
        nearest-neighbour agreement ratios, per-metric distributions, and
        source rows under the private ``_rows`` key. Ratios with zero
        denominators are ``None``.
    """
    n_c = len(rows["colocated"])
    n_o = len(rows["same_orientation"])
    n_d = len(rows["similar_descriptor"])
    agree_a, _ = _nn_agreement(rows["nn_a"])
    agree_b, _ = _nn_agreement(rows["nn_b"])
    in_place_a, distinctive_a = _nn_in_place(rows["nn_a"])
    in_place_b, distinctive_b = _nn_in_place(rows["nn_b"])
    return {
        "counts": {
            "a": n_a,
            "b": n_b,
            "colocated": n_c,
            "only_a": n_a - n_c,
            "only_b": n_b - n_c,
            "same_orientation": n_o,
            "similar_descriptor": n_d,
            "orientation_differs": n_c - n_o,
            "descriptor_differs": n_o - n_d,
            "orientation_differs_minor": _minor(rows, "position"),
            "descriptor_differs_minor": _minor(rows, "orientation"),
            "nn_in_place_a": in_place_a,
            "nn_distinctive_a": distinctive_a,
            "nn_in_place_b": in_place_b,
            "nn_distinctive_b": distinctive_b,
        },
        "recall": _share(n_c, n_b),
        "precision": _share(n_c, n_a),
        "ori_agreement": _share(n_o, n_c),
        "desc_agreement": _share(n_d, n_o),
        "nn_agreement_a": agree_a,
        "nn_agreement_b": agree_b,
        "metrics": {
            k: describe(metric_values(rows, k), METRICS[k][3]) for k in METRICS
        },
        "_rows": rows,
    }


def set_stats(per_image: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool image statistics and report the spread of per-image measures.

    Pooled counts and metric distributions are computed from concatenated
    source rows. The ``per_image_spread`` section instead reports the minimum,
    median, and maximum of each image-level ratio or selected median metric,
    omitting ``None`` values.

    Args:
        per_image: Non-empty list of :func:`image_stats` results.

    Returns:
        The common statistics mapping with ``images`` and
        ``per_image_spread`` added. Each spread has ``min``, ``median``, and
        ``max`` fields; all are ``None`` when that measure is undefined for
        every image.
    """
    n_a = sum(s["counts"]["a"] for s in per_image)
    n_b = sum(s["counts"]["b"] for s in per_image)
    total = _stats(_merge_rows(per_image), n_a, n_b)

    def spread(
        getter: Callable[[dict[str, Any]], float | None],
    ) -> dict[str, float | None]:
        """Return the min, median, and max of defined image-level values."""
        values = sorted(x for x in (getter(s) for s in per_image) if x is not None)
        if not values:
            return {"min": None, "median": None, "max": None}
        return {"min": values[0], "median": _quantile(values, 0.5), "max": values[-1]}

    total["images"] = len(per_image)
    total["per_image_spread"] = {
        "recall": spread(lambda s: s["recall"]),
        "precision": spread(lambda s: s["precision"]),
        "ori_agreement": spread(lambda s: s["ori_agreement"]),
        "desc_agreement": spread(lambda s: s["desc_agreement"]),
        "nn_agreement_a": spread(lambda s: s["nn_agreement_a"]),
        "nn_agreement_b": spread(lambda s: s["nn_agreement_b"]),
        **{
            f"{k}_median": spread(lambda s, k=k: s["metrics"][k]["median"])
            for k in (
                "pos_dist_px",
                "abs_ori_diff_deg",
                "desc_dist_l2",
                "same_ori_desc_dist_l2",
            )
        },
    }
    return total


def check_limits(
    stats: dict[str, Any],
    min_recall: float | None = None,
    min_precision: float | None = None,
    min_ori_agreement: float | None = None,
    min_desc_agreement: float | None = None,
    max_desc_dist: float | None = None,
    min_nn_agreement: float | None = None,
) -> list[str]:
    """Returns the list of limits an image (or set) violates.

    ``None`` or a negative threshold disables that check; zero is an active
    threshold. Checks with an undefined statistic (``None``) are skipped.
    A value equal to its threshold passes: minimum checks fail only below the
    threshold, and the maximum-distance check fails only above it.
    The descriptor-distance threshold applies to the median L2 distance of
    same-orientation pairs. Nearest-neighbour agreement is checked for both
    directions.

    Args:
        stats: Result from :func:`image_stats` or :func:`set_stats`.
        min_recall: Minimum co-location share of run B's keypoints.
        min_precision: Minimum co-location share of run A's keypoints.
        min_ori_agreement: Minimum share of co-located pairs within the
            orientation tolerance.
        min_desc_agreement: Minimum share of same-orientation pairs within
            the descriptor tolerance.
        max_desc_dist: Maximum median descriptor distance for
            same-orientation pairs.
        min_nn_agreement: Minimum nearest-descriptor identity share in both
            A-to-B and B-to-A directions.

    Returns:
        Human-readable failure messages in check order: recall, precision,
        orientation, descriptor agreement, descriptor distance, then
        nearest-neighbour agreement for A and B. Returns an empty list when
        no enabled check is violated.

    Raises:
        KeyError: ``stats`` does not have the required statistics structure.
    """
    problems = []

    def on(limit):
        """Return whether a threshold is active (non-negative)."""
        return limit is not None and limit >= 0

    if on(min_recall) and stats["recall"] is not None and stats["recall"] < min_recall:
        problems.append(f"recall {stats['recall']:.3f} < {min_recall}")
    if (
        on(min_precision)
        and stats["precision"] is not None
        and stats["precision"] < min_precision
    ):
        problems.append(f"precision {stats['precision']:.3f} < {min_precision}")
    for key, limit, label in (
        ("ori_agreement", min_ori_agreement, "orientation agreement"),
        ("desc_agreement", min_desc_agreement, "descriptor agreement"),
    ):
        if on(limit) and stats[key] is not None and stats[key] < limit:
            problems.append(f"{label} {stats[key]:.3f} < {limit}")
    median = stats["metrics"]["same_ori_desc_dist_l2"]["median"]
    if on(max_desc_dist) and median is not None and median > max_desc_dist:
        problems.append(
            f"median descriptor distance (L2) with the same "
            f"orientation {median:.3f} > {max_desc_dist}"
        )
    for side in ("a", "b"):
        agree = stats[f"nn_agreement_{side}"]
        if on(min_nn_agreement) and agree is not None and agree < min_nn_agreement:
            problems.append(
                f"nearest-descriptor agreement {side} {agree:.3f} < {min_nn_agreement}"
            )
    return problems


# --- formatting ---------------------------------------------------------------


def _fmt(x: float | None, digits: int = 3) -> str:
    """Format a statistic for display, using a dash for undefined values.

    Args:
        x: Numeric value or ``None``.
        digits: Decimal places for non-integer values.

    Returns:
        ``"-"`` for ``None``, an integer without decimal places for integer
        inputs, or a fixed-point value with ``digits`` decimal places.
    """
    if x is None:
        return "-"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{digits}f}"


def one_line(stats: dict[str, Any]) -> str:
    """Render a concise console summary of image or set statistics.

    Args:
        stats: Result from :func:`image_stats` or :func:`set_stats`.

    Returns:
        One line containing the keypoint counts, co-location and agreement
        ratios, and selected median distances.

    Raises:
        KeyError: ``stats`` does not have the required statistics structure.
    """
    c = stats["counts"]
    m = stats["metrics"]
    return (
        f"{c['a']} vs {c['b']} keypoints, {c['colocated']} co-located "
        f"(recall {_fmt(stats['recall'])}, precision "
        f"{_fmt(stats['precision'])}), {c['same_orientation']} with the "
        f"same orientation ({_fmt(stats['ori_agreement'])}), "
        f"{c['similar_descriptor']} also with a similar descriptor "
        f"({_fmt(stats['desc_agreement'])}); median pixel distance "
        f"{_fmt(m['pos_dist_px']['median'])} px, median |rotation| "
        f"{_fmt(m['abs_ori_diff_deg']['median'], 2)} deg, median "
        f"descriptor distance (L2) {_fmt(m['desc_dist_l2']['median'], 2)} "
        f"(same orientation "
        f"{_fmt(m['same_ori_desc_dist_l2']['median'], 2)}), "
        f"nearest-descriptor agreement "
        f"{_fmt(stats['nn_agreement_a'])} / "
        f"{_fmt(stats['nn_agreement_b'])}"
    )


_CSV_METRICS = (
    "pos_dist_px",
    "abs_ori_diff_deg",
    "ori_diff_deg",
    "scale_ratio",
    "desc_dist_l2",
    "same_ori_desc_dist_l2",
    "nn_a_pos_dist_px",
    "nn_b_pos_dist_px",
)

CSV_COLUMNS = [
    "image",
    "keypoints_a",
    "keypoints_b",
    "colocated",
    "same_orientation",
    "similar_descriptor",
    "orientation_differs_minor",
    "descriptor_differs_minor",
    "recall",
    "precision",
    "ori_agreement",
    "desc_agreement",
    "nn_agreement_a",
    "nn_agreement_b",
] + [f"{k}_{q}" for k in _CSV_METRICS for q in ("mean", "median", "p90", "max")]


def _csv_row(name: str, stats: dict[str, Any]) -> list[str | int]:
    """Convert one image or set result to the summary CSV column order.

    Args:
        name: Image label, or ``"(set)"`` for the pooled row.
        stats: Result from :func:`image_stats` or :func:`set_stats`.

    Returns:
        Cell values matching :data:`CSV_COLUMNS`; ratios and measurements
        are formatted to four decimal places, with undefined values as
        ``"-"``.
    """
    c = stats["counts"]
    row = [
        name,
        c["a"],
        c["b"],
        c["colocated"],
        c["same_orientation"],
        c["similar_descriptor"],
        c["orientation_differs_minor"],
        c["descriptor_differs_minor"],
        _fmt(stats["recall"], 4),
        _fmt(stats["precision"], 4),
        _fmt(stats["ori_agreement"], 4),
        _fmt(stats["desc_agreement"], 4),
        _fmt(stats["nn_agreement_a"], 4),
        _fmt(stats["nn_agreement_b"], 4),
    ]
    for k in _CSV_METRICS:
        for q in ("mean", "median", "p90", "max"):
            row.append(_fmt(stats["metrics"][k][q], 4))
    return row


def _public(stats: dict[str, Any]) -> dict[str, Any]:
    """Return statistics without private underscore-prefixed fields.

    Args:
        stats: Statistics mapping, usually from :func:`image_stats` or
            :func:`set_stats`.

    Returns:
        A shallow copy containing only keys that do not start with ``"_"``.
    """
    return {k: v for k, v in stats.items() if not k.startswith("_")}


def write_report(
    report_dir: str,
    run_a: str,
    run_b: str,
    set_name: str,
    images: list[dict[str, Any]],
    total: dict[str, Any],
    runs: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Writes summary.csv, summary.json and report.md into report_dir.

    Args:
        report_dir: Destination directory. It is created if needed; existing
            report files with the same names are overwritten.
        run_a: Label for the first run in the comparison.
        run_b: Label for the second run in the comparison.
        set_name: Image-set label included in the JSON and Markdown reports.
        images: One entry per reported image. Each entry must contain
            ``name`` (display label), ``input`` (source image path),
            ``pair_dir`` (comparison CSV directory), and ``stats``
            (:func:`image_stats` result).
        total: Pooled statistics, normally from :func:`set_stats` over the
            image entries' ``stats`` values.
        runs: Optional ``run.json`` manifests of the stores of a and b, as
            ``{"a": ..., "b": ...}``. They are written to the JSON summary
            without their ``image_sets`` (``null`` when not given) and, when
            both are given, as a table of runs in the Markdown report.

    Side Effects:
        Creates or updates ``summary.csv``, ``summary.json``, and
        ``report.md`` in ``report_dir``. Paths in the JSON image entries are
        relative to the report directory.

    Raises:
        OSError: The directory or any report file cannot be created or
            written.
        KeyError: An image entry or statistics mapping is missing a required
            key.
    """
    os.makedirs(report_dir, exist_ok=True)

    with open(
        os.path.join(report_dir, "summary.csv"), "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for im in images:
            w.writerow(_csv_row(im["name"], im["stats"]))
        w.writerow(_csv_row("(set)", total))

    summary = {
        "run_a": run_a,
        "run_b": run_b,
        "runs": _runs(runs),
        "set": set_name,
        "tolerances": {
            "ori_tolerance_deg": ORI_TOLERANCE_DEG,
            "desc_tolerance_l2": DESC_TOLERANCE_L2,
        },
        "definitions": {
            "colocated": f"a keypoint of run_a and one of run_b at most "
            f"max({PAIR_RADIUS_MIN_PX:g} px, "
            f"{PAIR_RADIUS_SIGMA:g} sigma) apart, with scales "
            f"within a factor 1.5; paired one to one, closest "
            f"first, by position and scale only",
            "same_orientation": f"co-located pairs whose orientations "
            f"differ by at most {ORI_TOLERANCE_DEG:g} deg",
            "similar_descriptor": f"pairs with the same orientation whose "
            f"descriptor distance (L2) is at most "
            f"{DESC_TOLERANCE_L2:g}",
            "orientation_differs": "co-located pairs without the same "
            "orientation: the orientation computation "
            "differs; nothing can be concluded about "
            "the descriptor extraction",
            "descriptor_differs": "pairs with the same orientation without "
            "a similar descriptor: a strong hint at a "
            "difference in the descriptor extraction",
            "orientation_differs_minor": "those of orientation_differs "
            "where another pair at the same position (keypoint of run_a) "
            "has the same orientation: a minor problem",
            "descriptor_differs_minor": "those of descriptor_differs where "
            "another pair at the same position has a similar descriptor: "
            "a minor problem",
            "recall": "co-located / keypoints of run_b",
            "precision": "co-located / keypoints of run_a",
            "ori_agreement": "same orientation / co-located",
            "desc_agreement": "similar descriptor / same orientation",
            "pos_dist_px": "distance between the centres of two keypoints "
            "in pixels of the input image",
            "ori_diff_deg": "orientation of b minus orientation of a, "
            "wrapped to [-180, 180) degrees",
            "desc_dist_l2": "L2 (Euclidean) distance between two 128-value "
            "descriptors, in byte units (0-255 per value)",
            "nn_agreement_a": "nearest-descriptor agreement: share of the "
            "co-located keypoints of run_a whose most "
            "similar descriptor in run_b is their "
            "co-located keypoint",
            "nn_agreement_b": "the same for run_b in run_a",
            "nn_in_place_a": "keypoints of run_a whose most similar "
            "descriptor in run_b belongs to a keypoint "
            "within the pairing radius",
            "nn_distinctive_a": f"those of nn_in_place_a that also pass "
            f"Lowe's ratio test: most similar < "
            f"{LOWE_RATIO:g} * second most similar "
            f"descriptor distance",
            "nn_in_place_b": "the same for run_b in run_a",
            "nn_distinctive_b": "the same for run_b in run_a",
        },
        "set_stats": _public(total),
        "images": [
            {
                "name": im["name"],
                "input": os.path.relpath(im["input"], report_dir),
                "pair_dir": os.path.relpath(im["pair_dir"], report_dir),
                **_public(im["stats"]),
            }
            for im in images
        ],
    }
    with open(os.path.join(report_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    with open(os.path.join(report_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(report_dir, run_a, run_b, set_name, images, total, runs))


def _agreement_table(stats: dict[str, Any]) -> list[str]:
    """Format the agreement-level counts and ratios as Markdown rows.

    Args:
        stats: Image or pooled set statistics.

    Returns:
        A list of Markdown table lines, including its header and one row for
        each agreement interpretation.

    Raises:
        KeyError: ``stats`` lacks a count or ratio used in the table.
    """
    c = stats["counts"]
    return [
        "| Agreement | pairs | share | what it tells |",
        "| --- | ---: | ---: | --- |",
        (
            f"| position and scale (co-located) | {c['colocated']} | "
            f"recall {_fmt(stats['recall'])}, precision "
            f"{_fmt(stats['precision'])} | pyramid, DoG and extrema detection |"
        ),
        (
            f"| also orientation (<= {ORI_TOLERANCE_DEG:g} deg) | "
            f"{c['same_orientation']} | {_fmt(stats['ori_agreement'])} of "
            f"co-located | orientation computation |"
        ),
        (
            f"| also descriptor (L2 <= {DESC_TOLERANCE_L2:g}) | "
            f"{c['similar_descriptor']} | {_fmt(stats['desc_agreement'])} of "
            f"same orientation | descriptor extraction |"
        ),
        (
            f"| orientation differs, no agreement at this position | "
            f"{c['orientation_differs'] - c['orientation_differs_minor']} | | "
            f"orientation computation differs; descriptor extraction cannot be "
            f"judged |"
        ),
        (
            f"| orientation differs, other orientations agree | "
            f"{c['orientation_differs_minor']} | | minor: an orientation of "
            f"only one run |"
        ),
        (
            f"| same orientation, all descriptors at this position differ | "
            f"{c['descriptor_differs'] - c['descriptor_differs_minor']} | | "
            f"suspect the descriptor extraction |"
        ),
        (
            f"| same orientation, this descriptor does not match, others "
            f"match at this position | {c['descriptor_differs_minor']} | | "
            f"minor |"
        ),
    ]


def _runs(runs: dict[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """Return the run manifests without their list of image sets.

    The image sets a store holds say nothing about this report.

    Args:
        runs: Optional manifests keyed by ``"a"`` and ``"b"``; a manifest
            may be ``None``.

    Returns:
        ``None`` for no or empty ``runs``; otherwise a copy per side
        without ``image_sets``, a missing manifest becoming an empty mapping.
    """
    if not runs:
        return None
    return {
        side: {k: v for k, v in (m or {}).items() if k != "image_sets"}
        for side, m in runs.items()
    }


def _runs_markdown(runs: dict[str, dict[str, Any]]) -> list[str]:
    """Format the manifests of the runs a and b as a Markdown table.

    Args:
        runs: Manifests keyed by ``"a"`` and ``"b"``.

    Returns:
        Markdown lines with a ``Runs`` heading and one row per manifest
        field that either run has, followed by one row per ``build`` entry
        of either run, and a blank line.

    Raises:
        KeyError: ``runs`` lacks ``"a"`` or ``"b"``.
    """
    out = ["## Runs", "", "| | a | b |", "| --- | --- | --- |"]
    keys = (
        "label",
        "name",
        "tool",
        "configuration",
        "version",
        "device",
        "host",
        "created",
        "command",
    )
    a, b = runs["a"], runs["b"]
    for k in keys:
        if a.get(k) or b.get(k):
            out.append(f"| {k} | {_cell(a.get(k))} | {_cell(b.get(k))} |")
    build = sorted(set(a.get("build") or {}) | set(b.get("build") or {}))
    for k in build:
        va, vb = (m.get("build", {}).get(k) for m in (a, b))
        out.append(f"| {k} | {_cell(va)} | {_cell(vb)} |")
    out.append("")
    return out


def _cell(value: Any) -> str:
    """Format a manifest value as a Markdown table cell.

    Args:
        value: Any manifest value.

    Returns:
        ``"-"`` for ``None`` or an empty string; otherwise the value as
        inline code with ``|`` escaped.
    """
    if value is None or value == "":
        return "-"
    return f"`{value}`".replace("|", "\\|")


def _markdown(
    report_dir: str,
    run_a: str,
    run_b: str,
    set_name: str,
    images: list[dict[str, Any]],
    total: dict[str, Any],
    runs: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Build the detailed Markdown report for a comparison.

    Args:
        report_dir: Directory used to check for optional plot files.
        run_a: Label for the first run.
        run_b: Label for the second run.
        set_name: Image-set label.
        images: Image entries with ``name``, ``input``, ``pair_dir``, and
            ``stats`` keys.
        total: Pooled set statistics from :func:`set_stats`.
        runs: Optional manifests of the stores of a and b; when both are
            given, the report gets a table of the runs.

    Returns:
        Markdown text with a set summary, an optional table of the runs,
        metric table, per-image spread, optional links for plots present in
        ``report_dir``, and an image summary table.

    Raises:
        KeyError: An image entry or statistics mapping lacks a required key.
    """
    out = [f"# {run_a} vs {run_b} on {set_name}", ""]
    out.append(
        f"a = `{run_a}`, b = `{run_b}`. Keypoints are paired by "
        "position and scale only (co-located). Recall = co-located / "
        "keypoints of b, precision = co-located / keypoints of a. A "
        "co-located pair has the same orientation if the orientations "
        f"differ by at most {ORI_TOLERANCE_DEG:g} deg, and also a "
        "similar descriptor if the descriptor distance (L2) is at "
        f"most {DESC_TOLERANCE_L2:g}. Only pairs with the same "
        "orientation say something about the descriptor extraction. "
        "Rotation difference is b - a. Descriptor distance is the L2 "
        "distance of the 128 descriptor values in byte units (0-255). "
        "Nearest-descriptor agreement a = share of the co-located "
        "keypoints of a whose most similar descriptor in b is their "
        "co-located keypoint (b likewise)."
    )
    out.append("")
    if runs and runs.get("a") and runs.get("b"):
        out.extend(_runs_markdown(runs))
    out.append("## Set")
    out.append("")
    out.append(f"{total['images']} images. " + one_line(total) + ".")
    out.append("")
    out.extend(_agreement_table(total))
    out.append("")
    out.append("| Quantity | mean | median | p90 | p99 | max |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k, (_, _, label, _) in METRICS.items():
        m = total["metrics"][k]
        label = label.replace("|", "\\|")
        out.append(
            f"| {label} | {_fmt(m['mean'])} | {_fmt(m['median'])} | "
            f"{_fmt(m['p90'])} | {_fmt(m['p99'])} | {_fmt(m['max'])} |"
        )
    out.append("")
    sp = total["per_image_spread"]
    out.append("Spread over images (min / median / max):")
    out.append("")
    for k, label in (
        ("recall", "recall"),
        ("precision", "precision"),
        ("ori_agreement", "orientation agreement"),
        ("desc_agreement", "descriptor agreement"),
        ("nn_agreement_a", "nearest-descriptor agreement a"),
        ("nn_agreement_b", "nearest-descriptor agreement b"),
        ("pos_dist_px_median", "median pixel distance (px)"),
        ("abs_ori_diff_deg_median", "median |rotation difference| (deg)"),
        ("desc_dist_l2_median", "median descriptor distance (L2)"),
        (
            "same_ori_desc_dist_l2_median",
            "median descriptor distance (L2), same orientation",
        ),
    ):
        s = sp[k]
        out.append(
            f"- {label}: {_fmt(s['min'])} / {_fmt(s['median'])} / {_fmt(s['max'])}"
        )
    out.append("")
    for png, alt in (
        ("agreement.png", "Agreement levels"),
        ("cdf.png", "Cumulative distributions"),
        ("sorted.png", "Sorted differences"),
        ("descriptor_bins.png", "Descriptor differences per bin"),
    ):
        if os.path.exists(os.path.join(report_dir, png)):
            out.append(f"![{alt}]({png})")
            out.append("")
    out.append("## Images")
    out.append("")
    out.append(
        "| Image | a | b | co-located | recall | precision | "
        "same ori. | ori. agreement | similar desc. | "
        "desc. agreement | ori. differs (minor) | "
        "desc. differs (minor) | median pixel dist. (px) | "
        "median \\|rot\\| (deg) | mean rot (deg) | "
        "median desc. dist. (L2), same ori. | "
        "nearest-desc. agreement a | nearest-desc. agreement b |"
    )
    out.append("| --- " + "| ---: " * 17 + "|")
    for im in images:
        s = im["stats"]
        c = s["counts"]
        m = s["metrics"]
        out.append(
            f"| {im['name']} | {c['a']} | {c['b']} | "
            f"{c['colocated']} | "
            f"{_fmt(s['recall'])} | {_fmt(s['precision'])} | "
            f"{c['same_orientation']} | "
            f"{_fmt(s['ori_agreement'])} | "
            f"{c['similar_descriptor']} | "
            f"{_fmt(s['desc_agreement'])} | "
            f"{c['orientation_differs']} "
            f"({c['orientation_differs_minor']}) | "
            f"{c['descriptor_differs']} "
            f"({c['descriptor_differs_minor']}) | "
            f"{_fmt(m['pos_dist_px']['median'])} | "
            f"{_fmt(m['abs_ori_diff_deg']['median'], 2)} | "
            f"{_fmt(m['ori_diff_deg']['mean'], 2)} | "
            f"{_fmt(m['same_ori_desc_dist_l2']['median'], 2)} | "
            f"{_fmt(s['nn_agreement_a'])} | "
            f"{_fmt(s['nn_agreement_b'])} |"
        )
    out.append("")
    return "\n".join(out)
