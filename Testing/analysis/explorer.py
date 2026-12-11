#!/usr/bin/env python3
"""Explore comparisons of SIFT runs, e.g. PopSift and VLFeat, image by image.

    explorer.py [<data dir>]

<data dir> holds report_<a>__vs__<b> folders: the data/ folder of an explorer
package (the default when explorer.py sits in one), or the work dir of a
comparison run, e.g. <build>/Testing/run.

    left            image sets (one per report) and their images; click to
                    select, up/down arrow keys step through the images,
                    page up/down through the sets
    tabs            Image: key figures and distributions of one image
                    Agreement: the co-located pairs of the image by
                    rotation difference and descriptor distance, coloured
                    by agreement level, as in agreement.png; zoom and pan
                    with the toolbar
                    Sorted: the sorted differences of the image and the set
                    Heatmaps: differences by place in the image and by
                    descriptor bin
                    Set: key figures and plots of the whole set
                    Glossary: what the terms mean
                    (Sorted, Heatmaps and Set use the right column too)
    right           keypoints that only one side found; the button opens
                    the pair inspector for the image in its own window

Needs numpy and matplotlib (requirements.txt). glossary.md explains the terms.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.widgets import Button, RadioButtons
from numpy.typing import NDArray

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import inspect_matches as im  # noqa: E402
import sift_plots as sp  # noqa: E402

TABS = ("Image", "Agreement", "Sorted", "Heatmaps", "Set",
        "Glossary")
# Tabs that use the right column too.
WIDE_TABS = ("Sorted", "Heatmaps", "Set")
BACKGROUND = "#f4f4f2"
SELECTED = "#dbe9f7"
MUTED = "#666666"


def fmt(x: float | None, digits: int = 3, unit: str = "") -> str:
    """Format a value with fixed decimals and a unit, or a dash for none.

    Args:
        x: Value or ``None``.
        digits: Decimal places.
        unit: Text appended to the number, such as ``" px"``.

    Returns:
        ``"-"`` for ``None``; otherwise the fixed-point value and ``unit``.
    """
    return "-" if x is None else f"{x:.{digits}f}{unit}"


def share(n: int | None, of: int) -> str:
    """Format a count with its percentage of a total, e.g. "74894 (99.1%)".

    Args:
        n: Count, or ``None`` when the statistic is absent.
        of: Total that ``n`` is a share of.

    Returns:
        ``"-"`` for ``None``, the count alone when ``of`` is 0, or the count
        followed by its percentage of ``of`` with one decimal.
    """
    if n is None:
        return "-"
    return f"{n} ({100 * n / of:.1f}%)" if of else f"{n}"


def pct(n: int, of: int) -> str:
    """Format a count as a percentage of a total.

    Args:
        n: Count.
        of: Total.

    Returns:
        The percentage with one decimal and a ``%`` sign, or ``"-"`` when
        ``of`` is 0.
    """
    return f"{100 * n / of:.1f}%" if of else "-"


def colocated_pct(stats: dict[str, Any]) -> str:
    """Format co-located keypoints as a share of the keypoints of a.

    Args:
        stats: Image or set statistics with ``counts`` of ``colocated`` and
            ``a``.

    Returns:
        The share in percent as a string.

    Raises:
        KeyError: A required count is missing.
    """
    c = stats["counts"]
    return pct(c["colocated"], c["a"])


def agree_pct(stats: dict[str, Any]) -> str:
    """Format the co-located pairs where everything agrees as their share.

    Args:
        stats: Image or set statistics with ``counts`` of
            ``similar_descriptor`` and ``colocated``.

    Returns:
        The share of co-located pairs whose orientation and descriptor
        agree, as formatted by :func:`pct`.

    Raises:
        KeyError: A required count is missing.
    """
    c = stats["counts"]
    return pct(c["similar_descriptor"], c["colocated"])


class Report:
    """One ``report_<a>__vs__<b>`` folder and its ``summary.json``.

    Args:
        path: The report folder.

    Attributes:
        dir: The report folder.
        summary: Decoded ``summary.json``.
        images: Per-image entries of the summary.
        set: Label of the image set.
        run_a: Name of the run under test.
        run_b: Name of the reference run.
        label_a: Label of run a for readers: ``label`` of its manifest in
            the summary's ``runs``, else ``run_a``.
        label_b: Label of run b, likewise.
        ori_tolerance: Orientation tolerance in degrees from the summary,
            2.0 when the summary has none.
        desc_tolerance: Descriptor L2 tolerance from the summary, 12.0 when
            the summary has none.
    """

    def __init__(self, path: str) -> None:
        """Read the report's summary.

        Args:
            path: The report folder.

        Raises:
            OSError: ``summary.json`` cannot be read.
            json.JSONDecodeError: ``summary.json`` is not valid JSON.
            KeyError: The summary lacks ``images``, ``set``, ``run_a`` or
                ``run_b``.
        """
        self.dir = path
        with open(os.path.join(path, "summary.json"), encoding="utf-8") as f:
            self.summary = json.load(f)
        self.images = self.summary["images"]
        self.set = self.summary["set"]
        self.run_a = self.summary["run_a"]
        self.run_b = self.summary["run_b"]
        runs = self.summary.get("runs") or {}
        # How the runs are called for readers: their labels from run.json.
        self.label_a = (runs.get("a") or {}).get("label") or self.run_a
        self.label_b = (runs.get("b") or {}).get("label") or self.run_b
        tol = self.summary.get("tolerances", {})
        self.ori_tolerance = tol.get("ori_tolerance_deg", 2.0)
        self.desc_tolerance = tol.get("desc_tolerance_l2", 12.0)

    def path(self, rel: str) -> str:
        """Resolve a path of the summary relative to the report folder.

        Args:
            rel: Path relative to the report folder.

        Returns:
            The joined and normalized path.
        """
        return os.path.normpath(os.path.join(self.dir, rel))

    def runs(self) -> str:
        """Return the runs of the report for the list of image sets.

        Returns:
            ``"<label a> vs <label b>"``.
        """
        return f"{self.label_a} vs {self.label_b}"


def find_reports(data_dir: str) -> list[Report]:
    """Find the reports below a data directory.

    Args:
        data_dir: Directory searched recursively for
            ``report_*/summary.json``.

    Returns:
        The reports, sorted by their folder path. The list is empty when
        there are none.

    Raises:
        OSError: A summary cannot be read.
        json.JSONDecodeError: A summary is not valid JSON.
        KeyError: A summary lacks a required key.
    """
    paths = sorted(os.path.dirname(p) for p in glob.glob(
        os.path.join(data_dir, "**", "report_*", "summary.json"),
        recursive=True))
    return [Report(p) for p in paths]


def glossary_text() -> str:
    """Return the text of ``glossary.md`` next to this script as plain text.

    Returns:
        The glossary without its title line and without Markdown bold and
        code marks, or a note when the file is missing.

    Raises:
        OSError: The file exists but cannot be read.
    """
    path = os.path.join(HERE, "glossary.md")
    if not os.path.exists(path):
        return "glossary.md is missing."
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"^# .*\n+", "", text)
    return text.replace("**", "").replace("`", "")


class Explorer:
    """The explorer window: image sets, images and tabs of their statistics.

    Args:
        data_dir: Directory with ``report_*`` folders.

    Attributes:
        reports: Reports found below ``data_dir``.
        several_pairs: Whether the reports compare more than one run pair,
            so that the set list notes the runs under each set.
        r: Index of the selected report.
        i: Index of the selected image of that report.
        tab: Name of the shown tab, one of :data:`TABS`.
        content: Axes of the shown tab, removed when the tab is redrawn.
        viewers: Open pair inspectors, kept from garbage collection.
        pairs: Co-located pair arrays of the selected image, from
            :func:`sift_plots.read_pairs`.
        fig: Matplotlib figure of the window.
    """
    def __init__(self, data_dir: str) -> None:
        """Find the reports, create the window and select the first image.

        Args:
            data_dir: Directory with ``report_*`` folders.

        Raises:
            SystemExit: No report is found below ``data_dir``.
            OSError: A summary or pair file cannot be read.
            KeyError: A summary or pair file lacks a required field.
        """
        self.reports = find_reports(data_dir)
        if not self.reports:
            raise SystemExit(f"no report_*/summary.json below {data_dir}")
        self.several_pairs = len({(r.run_a, r.run_b)
                                  for r in self.reports}) > 1
        self.r = 0          # selected report
        self.i = 0          # selected image
        self.tab = TABS[0]
        self.content = []   # axes of the current tab
        self.viewers = []   # open inspectors, kept from garbage collection
        self.pairs: dict[str, NDArray[Any]] = {}

        self.fig = plt.figure(figsize=(16, 10), facecolor=BACKGROUND)
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title("PopSift comparison explorer")
        self.header = self.fig.text(0.01, 0.965, "", fontsize=15,
                                    weight="bold")
        self.subheader = self.fig.text(0.01, 0.94, "", fontsize=10,
                                       color=MUTED)
        self.ax_sets = self.panel((0.01, 0.50, 0.19, 0.42))
        self.ax_images = self.panel((0.01, 0.03, 0.19, 0.45))
        self.tab_buttons = []
        for k, name in enumerate(TABS):
            b = Button(self.fig.add_axes((0.215 + k * 0.129, 0.885, 0.124,
                                          0.035)), name)
            b.on_clicked(lambda _, n=name: self.set_tab(n))
            self.tab_buttons.append(b)
        self.ax_unpaired = self.fig.add_axes((0.655, 0.27, 0.335, 0.60))
        inspector_text = self.fig.text(
            0.655, 0.235, "Open the pair inspector for pairs that differ in",
            fontsize=9)
        self.radio = RadioButtons(self.fig.add_axes((0.655, 0.10, 0.335,
                                                     0.12)),
                                  list(im.MODES), active=1)
        self.open_btn = Button(self.fig.add_axes((0.655, 0.03, 0.335, 0.055)),
                               "Open pair inspector for this image",
                               color=SELECTED)
        self.open_btn.on_clicked(lambda _: self.open_viewer())
        self.right_column = [self.ax_unpaired, inspector_text,
                             self.radio.ax, self.open_btn.ax]
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.select(0, 0)

    def panel(self, rect: tuple[float, float, float, float]) -> Axes:
        """Add axes for text and lists: unit limits, no ticks, white.

        Args:
            rect: ``(left, bottom, width, height)`` in figure coordinates.

        Returns:
            The new axes.
        """
        ax = self.fig.add_axes(rect)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("white")
        return ax

    # --- selection -----------------------------------------------------------

    @property
    def report(self) -> Report:
        """The selected report."""
        return self.reports[self.r]

    @property
    def entry(self) -> dict[str, Any]:
        """The summary entry of the selected image."""
        return self.report.images[self.i]

    def select(self, r: int, i: int) -> None:
        """Select an image of a report, load its pairs and redraw.

        Args:
            r: Report index; it wraps around.
            i: Image index in that report; it wraps around.

        Raises:
            OSError: The pair file cannot be read.
            KeyError: A pair file lacks a required column.
        """
        self.r = r % len(self.reports)
        self.i = i % len(self.report.images)
        self.pairs = sp.read_pairs(self.pair_dir)
        self.draw()

    @property
    def pair_dir(self) -> str:
        """The pair directory of the selected image."""
        return self.report.path(self.entry["pair_dir"])

    def on_click(self, event: MouseEvent) -> None:
        """Select the set or image under a click in one of the two lists.

        Args:
            event: Matplotlib button-press event. Clicks outside the lists
                or below their last row are ignored.
        """
        for ax, count, pick in (
                (self.ax_sets, len(self.reports),
                 lambda k: self.select(k, 0)),
                (self.ax_images, len(self.report.images),
                 lambda k: self.select(self.r, k))):
            if event.inaxes is ax and event.ydata is not None:
                k = int((0.9 - event.ydata) / self.row_height(count) + 0.5)
                if 0 <= k < count:
                    pick(k)

    def on_key(self, event: KeyEvent) -> None:
        """Step through the images with up/down, the sets with page up/down.

        Args:
            event: Matplotlib key-press event. Other keys are ignored.
        """
        if event.key == "down":
            self.select(self.r, self.i + 1)
        elif event.key == "up":
            self.select(self.r, self.i - 1)
        elif event.key == "pagedown":
            self.select(self.r + 1, 0)
        elif event.key == "pageup":
            self.select(self.r - 1, 0)

    def set_tab(self, name: str) -> None:
        """Show a tab.

        Args:
            name: Tab name, one of :data:`TABS`.
        """
        self.tab = name
        self.draw()

    def open_viewer(self) -> None:
        """Open the pair inspector for the selected image in its own window.

        The inspector starts in the mode selected with the radio buttons.

        Raises:
            OSError: The report, image or pair data cannot be read.
        """
        viewer = im.Viewer(self.report.dir, self.i, self.radio.value_selected)
        self.viewers.append(viewer)
        viewer.fig.show()

    # --- drawing -------------------------------------------------------------

    @staticmethod
    def row_height(count: int) -> float:
        """Return the height of one list row in axes coordinates.

        Args:
            count: Number of rows in the list.

        Returns:
            The share of the list height per row, at most 0.08.
        """
        return min(0.08, 0.85 / max(count, 1))

    def draw_list(
        self,
        ax: Axes,
        title: str,
        columns: str,
        rows: list[str],
        selected: int,
        notes: list[str] | None = None,
    ) -> None:
        """Draw a list with a title, a column header and a selected row.

        Args:
            ax: Axes of the list, cleared first.
            title: List title.
            columns: Column header in monospace, aligned with the rows.
            rows: Preformatted monospace rows.
            selected: Index of the highlighted row.
            notes: Optional note per row, drawn muted in a second line and
                cut to 56 characters; ``None`` draws no notes.
        """
        ax.clear()
        self.panel_style(ax)
        h = self.row_height(len(rows))
        ax.text(0.03, 0.96, title, fontsize=12, weight="bold", va="center")
        ax.text(0.03, 0.915, columns, fontsize=8, color=MUTED,
                family="monospace", va="center")
        for k, row in enumerate(rows):
            y = 0.9 - (k + 0.5) * h
            if k == selected:
                ax.axhspan(y - h / 2, y + h / 2, 0.01, 0.99, color=SELECTED)
            note = notes[k] if notes else None
            ax.text(0.03, y + (0.2 * h if note else 0), row,
                    fontsize=min(8.5, 300 * h), va="center",
                    family="monospace")
            if note:
                ax.text(0.05, y - 0.25 * h, note[:56],
                        fontsize=min(7, 200 * h), va="center", color=MUTED)

    @staticmethod
    def panel_style(ax: Axes) -> None:
        """Give axes unit limits and no ticks, for text panels.

        Args:
            ax: Axes to modify.
        """
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])

    def draw(self) -> None:
        """Redraw the headers, both lists, the tab buttons and the shown tab.

        The right column (unpaired keypoints and the inspector controls) is
        shown only for tabs not in :data:`WIDE_TABS`.

        Raises:
            KeyError: A summary entry lacks a required field.
            OSError: A plot or glossary file cannot be read.
        """
        rep = self.report
        self.header.set_text("PopSift comparison explorer")
        self.subheader.set_text(
            f"a: {rep.label_a}   ·   b (reference): {rep.label_b}   ·   "
            f"{len(self.reports)} image set(s)   ·   descriptor distances "
            "are L2, in byte units")
        self.draw_list(
            self.ax_sets, "Image sets",
            "set              images co-loc.   agree",
            [f"{r.set[:16]:<16} {len(r.images):>6} "
             f"{colocated_pct(r.summary['set_stats']):>7} "
             f"{agree_pct(r.summary['set_stats']):>7}"
             for r in self.reports], self.r,
            [r.runs() for r in self.reports] if self.several_pairs
            else None)
        self.draw_list(
            self.ax_images, f"Images of {rep.set}",
            "image           a      b co-loc.   agree",
            [f"{os.path.splitext(e['name'])[0][:10]:<10} "
             f"{e['counts']['a']:>6} {e['counts']['b']:>6} "
             f"{colocated_pct(e):>7} "
             f"{agree_pct(e):>7}"
             for e in rep.images], self.i)
        for b, name in zip(self.tab_buttons, TABS):
            b.color = "#2b2b2b" if name == self.tab else "white"
            b.hovercolor = b.color
            b.ax.set_facecolor(b.color)
            b.label.set_color("white" if name == self.tab else "#333333")
        for ax in self.content:
            self.fig.delaxes(ax)
        self.content = []
        {"Image": self.draw_image_tab,
         "Agreement": self.draw_agreement_tab,
         "Sorted": self.draw_sorted_tab,
         "Heatmaps": self.draw_heatmaps_tab,
         "Set": self.draw_set_tab,
         "Glossary": self.draw_glossary_tab}[self.tab]()
        for artist in self.right_column:
            artist.set_visible(self.tab not in WIDE_TABS)
        if self.tab not in WIDE_TABS:
            self.draw_unpaired()
        self.fig.canvas.draw_idle()

    def add(self, rect: tuple[float, float, float, float], **kwargs: Any) -> Axes:
        """Add axes that belong to the shown tab.

        Args:
            rect: ``(left, bottom, width, height)`` in figure coordinates.
            **kwargs: Passed to :meth:`matplotlib.figure.Figure.add_axes`.

        Returns:
            The new axes, removed when the tab is redrawn.
        """
        ax = self.fig.add_axes(rect, **kwargs)
        self.content.append(ax)
        return ax

    def tiles(self, ax: Axes, title: str, stats: dict[str, Any], top: float = 0.95) -> None:
        """Draw the key figures of an image or a set as tiles with a legend.

        Args:
            ax: Text panel to draw into.
            title: Panel title.
            stats: Image entry or set statistics with ``counts``,
                ``metrics`` and ``nn_agreement_a``.
            top: Vertical position of the title in axes coordinates.

        Raises:
            KeyError: ``stats`` lacks a required count or metric.
        """
        rep = self.report
        c = stats["counts"]
        m = stats["metrics"]
        minor = c["orientation_differs_minor"] + c["descriptor_differs_minor"]
        values = [
            ("keypoints of a", f"{c['a']}"),
            ("keypoints of b", f"{c['b']}"),
            ("co-located, share of a", share(c["colocated"], c["a"])),
            ("same orientation, of co-located",
             share(c["same_orientation"], c["colocated"])),
            ("similar descriptor, of same orient.",
             share(c["similar_descriptor"], c["same_orientation"])),
            ("differs, minor, of co-located", share(minor, c["colocated"])),
            ("nearest descriptor in place", share(c.get("nn_in_place_a"),
                                                  c["a"])),
            ("... and passes Lowe's 0.8 ratio test",
             share(c.get("nn_distinctive_a"), c["a"])),
            ("nearest-descriptor agreement", fmt(stats["nn_agreement_a"])),
            ("pixel distance, median", fmt(m["pos_dist_px"]["median"], 3,
                                           " px")),
            ("rotation difference, median",
             fmt(m["abs_ori_diff_deg"]["median"], 2, "°")),
            ("descr. dist. (L2), same orient., median",
             fmt(m["same_ori_desc_dist_l2"]["median"], 2)),
        ]
        ax.text(0.03, top, title, fontsize=12, weight="bold", va="top")
        ax.text(0.03, top - 0.07,
                f"co-located: a keypoint of b at most max(1 px, 0.5 sigma) "
                f"away with a scale within a factor 1.5;\n"
                f"   paired one to one, closest first\n"
                f"same orientation: rotation difference at most "
                f"{rep.ori_tolerance:g}°; similar descriptor: also a "
                f"descriptor\n   distance (L2) of at most "
                f"{rep.desc_tolerance:g}. Minor: the orientation or "
                f"descriptor differs, but\n   another keypoint at the same "
                f"position agrees further\n"
                f"nearest descriptor in place: the most similar "
                f"descriptor of b belongs to a keypoint\n"
                f"   within the pairing radius; nearest-descriptor "
                f"agreement: it is the co-located one",
                fontsize=7.5, color=MUTED, va="top", linespacing=1.3)
        for k, (label, value) in enumerate(values):
            x = 0.03 + (k % 3) * 0.33
            y = top - 0.47 - (k // 3) * 0.135
            ax.text(x, y + 0.045, label, fontsize=8, color=MUTED)
            ax.text(x, y - 0.025, value, fontsize=12, weight="bold")

    def draw_image_tab(self) -> None:
        """Draw the Image tab: key figures and the distributions of the image.

        The two distributions are the cumulative shares of the co-located
        pairs by rotation difference and by descriptor distance, on
        logarithmic axes with the tolerances and the 50%, 90% and 99%
        quantiles marked.
        """
        e = self.entry
        rep = self.report
        box = self.add((0.215, 0.47, 0.43, 0.40))
        self.panel_style(box)
        self.tiles(box, f"{rep.set} / {e['name']}", e)
        panel = self.add((0.215, 0.03, 0.43, 0.42))
        self.panel_style(panel)
        panel.text(0.03, 0.97, "How close are the co-located keypoints?",
                   fontsize=11, weight="bold", va="top")
        m = self.pairs
        for k, (values, label, bottom, top, tolerance) in enumerate((
                (np.abs(m["ori_diff_deg"]), "rotation difference (deg)",
                 0.01, 180.0, rep.ori_tolerance),
                (m["desc_dist"], "descriptor distance (L2)", 1.0,
                 1.2 * max([10 * rep.desc_tolerance, *m["desc_dist"]]),
                 rep.desc_tolerance))):
            ax = self.add((0.255 + k * 0.205, 0.09, 0.165, 0.30))
            v = np.sort(values)
            ax.axvline(tolerance, color="grey", linewidth=0.8)
            if len(v):
                # Values outside the axis are drawn at its ends.
                ax.plot(np.clip(v, bottom, top),
                        np.arange(1, len(v) + 1) / len(v), color="#333333")
                for q in (0.5, 0.9, 0.99):
                    x = float(np.quantile(v, q))
                    ax.axhline(q, color="#bbbbbb", linewidth=0.6)
                    ax.annotate(f"{int(q * 100)}%: {x:.2f}",
                                (min(max(x, bottom), top), q), xytext=(4, -10),
                                textcoords="offset points", fontsize=7)
            sp.log_axis(ax, "x", bottom, top)
            ax.set_ylim(0, 1.01)
            ax.set_xlabel(f"{label}, below {bottom:g} at {bottom:g}")
            ax.set_title(f"grey line: tolerance {tolerance:g}", fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            if k == 0:
                ax.set_ylabel("share of co-located pairs")

    def draw_agreement_tab(self) -> None:
        """Draw the Agreement tab: the pairs of the image by agreement level.

        Draws :func:`sift_plots.agreement_scatter` with the correlation of
        the logarithms of rotation difference and descriptor distance in the
        title, and :func:`sift_plots.agreement_bars` below it. Pair files
        without ``best`` are drawn without minor pairs.
        """
        rep, e, m = self.report, self.entry, self.pairs
        ax = self.add((0.26, 0.31, 0.38, 0.52))
        sp.agreement_scatter(ax, m["ori_diff_deg"], m["desc_dist"],
                             sp.class_of_levels(m["level"],
                                                m.get("best", m["level"])),
                             rep.ori_tolerance, rep.desc_tolerance)
        rot = np.abs(m["ori_diff_deg"])
        if len(rot) > 1 and rot.std() > 0 and m["desc_dist"].std() > 0:
            r = np.corrcoef(np.log1p(rot), np.log1p(m["desc_dist"]))[0, 1]
            note = (f"\nA rotated keypoint has a rotated descriptor; "
                    f"correlation of the logarithms: {r:.2f}")
        else:
            note = ""
        ax.set_title(f"{rep.set} / {e['name']}: {len(rot)} co-located pairs"
                     f"{note}", fontsize=10)
        bars = self.add((0.26, 0.06, 0.38, 0.13))
        sp.agreement_bars(bars, e["counts"], legend=False)
        bars.set_title("Keypoints by agreement level: unpaired (grey), then "
                       "as in the legend above,\nminor ones hatched",
                       fontsize=9)

    def show_png(self, rect: tuple[float, float, float, float], path: str) -> Axes:
        """Show a PNG file of the comparison in the shown tab.

        Args:
            rect: ``(left, bottom, width, height)`` in figure coordinates.
            path: PNG file. A note is shown instead when it is missing.

        Returns:
            The new axes.

        Raises:
            OSError: The file exists but cannot be read.
        """
        ax = self.add(rect)
        ax.set_xticks([])
        ax.set_yticks([])
        if os.path.exists(path):
            ax.imshow(plt.imread(path))
        else:
            ax.set_facecolor("white")
            ax.text(0.5, 0.5, f"no {os.path.basename(path)} here; it comes "
                    "with the plots of a newer comparison run", ha="center",
                    transform=ax.transAxes)
        return ax

    def draw_sorted_tab(self) -> None:
        """Draw the Sorted tab: ``sorted.png`` of the image and of the set."""
        self.show_png((0.215, 0.455, 0.775, 0.415),
                      os.path.join(self.pair_dir, "sorted.png"))
        self.show_png((0.215, 0.03, 0.775, 0.415),
                      os.path.join(self.report.dir, "sorted.png"))

    def draw_heatmaps_tab(self) -> None:
        """Draw the Heatmaps tab: the image and descriptor-bin heatmaps."""
        self.show_png((0.215, 0.44, 0.775, 0.43),
                      os.path.join(self.pair_dir, "image_heatmap.png"))
        self.show_png((0.215, 0.03, 0.775, 0.40),
                      os.path.join(self.pair_dir, "descriptor_bins.png"))

    def draw_set_tab(self) -> None:
        """Draw the Set tab: key figures, ``cdf.png`` and ``agreement.png``."""
        rep = self.report
        box = self.add((0.215, 0.47, 0.43, 0.40))
        self.panel_style(box)
        self.tiles(box, f"{rep.set}: {len(rep.images)} image(s)",
                   rep.summary["set_stats"])
        self.show_png((0.655, 0.47, 0.335, 0.40),
                      os.path.join(rep.dir, "cdf.png"))
        self.show_png((0.215, 0.03, 0.775, 0.42),
                      os.path.join(rep.dir, "agreement.png"))

    def draw_glossary_tab(self) -> None:
        """Draw the Glossary tab from :func:`glossary_text`."""
        ax = self.add((0.215, 0.03, 0.43, 0.84))
        self.panel_style(ax)
        ax.text(0.03, 0.98, glossary_text(), fontsize=7.5, va="top",
                wrap=True)

    def draw_unpaired(self) -> None:
        """Draw ``unpaired.png`` of the image in the right column.

        The title gives the number of keypoints that only one side found; a
        note replaces the image when the file is missing.
        """
        ax = self.ax_unpaired
        ax.clear()
        ax.set_xticks([])
        ax.set_yticks([])
        e = self.entry
        png = os.path.join(self.pair_dir, "unpaired.png")
        c = e["counts"]
        ax.set_title(f"Keypoints found by only one side: "
                     f"{c['only_a']} only in a (orange), "
                     f"{c['only_b']} only in b (blue)",
                     fontsize=9)
        if os.path.exists(png):
            ax.imshow(plt.imread(png))
        else:
            ax.text(0.5, 0.5, "no unpaired.png", ha="center",
                    transform=ax.transAxes)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and open the explorer, or save one view.

    Args:
        argv: Optional arguments excluding the executable name. ``None``
            reads from the process command line.

    CLI options:
        ``data_dir`` is the folder with the ``report_*`` folders and
        defaults to ``data/`` next to this script. ``--save`` writes the
        window to a PNG file and exits instead of showing it; ``--set``,
        ``--image`` and ``--tab`` choose the saved view.

    Returns:
        0 after the window was closed or the PNG was saved.

    Raises:
        SystemExit: ``argparse`` exits for invalid arguments or ``--help``,
            or no report is found.
        OSError: A report, pair, plot or output file cannot be accessed.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    default = os.path.join(HERE, "data")
    parser.add_argument("data_dir", nargs="?", default=default,
                        help="folder with report_* folders (default: data/ "
                             "next to this script)")
    parser.add_argument("--save", metavar="PNG",
                        help="write the window to a PNG file and exit "
                             "(with --set, --image and --tab)")
    parser.add_argument("--set", type=int, default=0,
                        help="with --save: index of the image set")
    parser.add_argument("--image", type=int, default=0,
                        help="with --save: index of the image")
    parser.add_argument("--tab", choices=TABS, default=TABS[0],
                        help="with --save: the tab")
    args = parser.parse_args(argv)
    if args.save:
        matplotlib.use("Agg")
    explorer = Explorer(args.data_dir)
    if args.save:
        explorer.tab = args.tab
        explorer.select(args.set, args.image)
        explorer.fig.savefig(args.save, dpi=100,
                             facecolor=explorer.fig.get_facecolor())
        return 0
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
