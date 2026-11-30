#!/usr/bin/env python3
"""Interactive view of co-located keypoints that differ, per image of a report.

    inspect_matches.py <report dir>

<report dir> is a report_<a>__vs__<b> folder written by popsift_compare.py or
compare_paramsets.py. The window shows one input image. Every co-located
pair (same position and scale) whose difference exceeds the slider value is
drawn with both glyphs (run a in orange, run b in blue) and a line joining
their centres.

    slider          threshold: pixels, degrees or descriptor distance (L2)
    mode buttons    pixel distance / rotation / descriptor distance
    < and >         previous / next image (also the left and right arrow keys)
    click           prints the values of the nearest drawn pair

The co-located pairs come from colocated.csv, or from pairs.npz in the
explorer package.

Needs numpy and matplotlib (Testing/analysis/requirements.txt).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.widgets import Button, RadioButtons, Slider
from numpy.typing import NDArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sift_plots as sp  # noqa: E402

# Mode label: the colocated.csv column, slider range and start value, and how
# the title names the threshold.
MODES = {
    "pixel dist. (px)": ("pos_dist", 0.0, 5.0, 0.5, "{:.2f} px in pixel distance"),
    "rotation (deg)": ("ori_diff_deg", 0.0, 180.0, 2.0,
                       "{:.1f} deg in rotation"),
    "descr. dist. (L2)": ("desc_dist", 0.0, 200.0, 20.0,
                          "{:.1f} in descriptor distance (L2)"),
}


class Viewer:
    """Display and interactively inspect one report image at a time.

    The report's ``summary.json`` supplies ``images``, ``run_a`` and
    ``run_b``. Each image entry supplies ``name``, ``input`` and
    ``pair_dir``; the latter two are resolved against the report directory.
    Initialization creates the Matplotlib figure and controls, connects their
    callbacks, loads the selected image and pairs, and draws them.

    Attributes:
        summary: Parsed report JSON.
        report_dir: Directory containing ``summary.json``.
        images: Image entries in report order.
        index: Index of the current image.
        mode: Selected key from ``MODES``.
        drawn: Indices of pairs selected by the latest draw, or ``None``
            before the first draw.
        fig: Matplotlib figure.
        ax: Axes containing the image and pair glyphs.
        slider: Difference-threshold control.
        radio: Mode-selection control.
        prev_btn: Previous-image button.
        next_btn: Next-image button.
        image: Current image array, initialized by :meth:`load`.
        m: Current pair arrays, initialized by :meth:`load`.
    """

    def __init__(self, report_dir: str, index: int = 0, mode: str | None = None) -> None:
        """Create the controls and load the initial report image.

        Args:
            report_dir: Path to the report directory.
            index: Initial image index; normal Python indexing applies.
            mode: Mode label in ``MODES``. An absent or unknown label
                selects the first mode, pixel distance.

        Raises:
            OSError: The report, image or pair data cannot be read.
            json.JSONDecodeError: The summary is not valid JSON.
            KeyError: Required summary, image or pair fields are missing.
            IndexError: The initial index is outside the image list.
            SystemExit: The report's image list is empty.
            ValueError: Image or pair data cannot be parsed.
        """
        with open(os.path.join(report_dir, "summary.json"),
                  encoding="utf-8") as f:
            self.summary: dict[str, Any] = json.load(f)
        self.report_dir: str = report_dir
        self.images: list[dict[str, Any]] = self.summary["images"]
        if not self.images:
            raise SystemExit(f"{report_dir}: the report has no images")
        self.index: int = index
        self.mode: str = mode if mode in MODES else next(iter(MODES))
        self.drawn: NDArray[np.intp] | None = None  # indices of the pairs currently drawn, for clicks

        self.fig: Figure = plt.figure(figsize=(10, 8))
        self.ax: Axes = self.fig.add_axes((0.05, 0.16, 0.9, 0.78))
        _, lo, hi, init, _ = MODES[self.mode]
        self.slider: Slider = Slider(self.fig.add_axes((0.42, 0.06, 0.45, 0.03)),
                                     "threshold", lo, hi, valinit=init)
        self.radio: RadioButtons = RadioButtons(self.fig.add_axes((0.02, 0.01, 0.22, 0.12)),
                                                list(MODES), active=list(MODES).index(self.mode))
        self.prev_btn: Button = Button(self.fig.add_axes((0.42, 0.01, 0.06, 0.04)), "<")
        self.next_btn: Button = Button(self.fig.add_axes((0.49, 0.01, 0.06, 0.04)), ">")

        self.slider.on_changed(lambda _: self.draw())
        self.radio.on_clicked(self.set_mode)
        self.prev_btn.on_clicked(lambda _: self.step(-1))
        self.next_btn.on_clicked(lambda _: self.step(+1))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.load()

    def path(self, rel: str) -> str:
        """Resolve a report path using ``os.path.join`` and ``normpath``.

        Args:
            rel: Path from the report directory; an absolute path replaces
                the directory according to ``os.path.join``.

        Returns:
            The normalized joined path, without checking that it exists.
        """
        return os.path.normpath(os.path.join(self.report_dir, rel))

    def load(self) -> None:
        """Load the image and pair arrays at the current index, then redraw.

        The current entry's ``input`` and ``pair_dir`` paths are resolved by
        :meth:`path`; :func:`sift_plots.read_pairs` prefers a present NPZ
        archive to the CSV. Loading or drawing failures propagate.

        Raises:
            IndexError: The current index is outside the image list.
            KeyError: A required entry or pair field is missing.
            OSError: An input file cannot be read.
            ValueError: An image or pair value is invalid.
        """
        entry = self.images[self.index]
        self.image: NDArray[Any] = sp.read_pgm(self.path(entry["input"]))
        self.m: dict[str, NDArray[Any]] = sp.read_pairs(self.path(entry["pair_dir"]))
        self.draw()

    def set_mode(self, label) -> None:
        """Select a mode and reset the slider to that mode's initial value.

        Args:
            label: A key in ``MODES``. Pixel distance uses range 0 to 5
                and starts at 0.5; rotation uses 0 to 180 and starts at 2;
                descriptor distance uses 0 to 200 and starts at 20.

        Side Effects:
            Updates ``mode``, slider bounds and axes limits, then sets the
            slider value; its registered change callback redraws the image.

        Raises:
            KeyError: The label is not a key in ``MODES``. ``mode`` has
                already been assigned when this occurs.
        """
        self.mode = label
        _, lo, hi, init, _ = MODES[label]
        self.slider.valmin, self.slider.valmax = lo, hi
        self.slider.ax.set_xlim(lo, hi)
        self.slider.set_val(init)  # redraws

    def step(self, delta: int) -> None:
        """Move by a signed number of images, wrapping around, and reload.

        Args:
            delta: Signed number of positions to advance.

        Side Effects:
            Sets ``index`` to ``(index + delta) % len(images)`` and calls
            :meth:`load`. Errors from loading and drawing propagate.
        """
        self.index = (self.index + delta) % len(self.images)
        self.load()

    def on_key(self, event: KeyEvent) -> None:
        """Navigate on left or right arrow key events.

        Args:
            event: Matplotlib key event. ``"right"`` steps by one and
                ``"left"`` steps by minus one; other keys do nothing.

        Raises:
            OSError: The newly selected image or pair data cannot be read.
        """
        if event.key == "right":
            self.step(+1)
        elif event.key == "left":
            self.step(-1)

    def values(self) -> NDArray[Any]:
        """Return the current mode's per-pair comparison values.

        Returns:
            The ``pos_dist`` or ``desc_dist`` array unchanged for the
            corresponding mode; for rotation, the absolute value of
            ``ori_diff_deg`` as a new NumPy array.

        Raises:
            KeyError: The current mode or its pair array is missing.
        """
        key = MODES[self.mode][0]
        v = self.m[key]
        return np.abs(v) if key == "ori_diff_deg" else v

    def draw(self) -> None:
        """Redraw the current image and pairs strictly above the threshold.

        Side Effects:
            Clears ``ax``, displays the image and stores selected indices
            in ``drawn`` in original order. For each selected pair, draws
            b's blue and a's orange glyphs and a white line between their
            centers. The title includes the image position and name, selected
            and total counts, formatted threshold and run names. Requests a
            canvas redraw. With no selected pairs, only the image and title
            are shown.

        Raises:
            KeyError: A required mode, pair array, image entry or run name
                is missing.
            ValueError: Pair arrays are incompatible with drawing.
        """
        ax = self.ax
        ax.clear()
        sp.show_image(ax, self.image)
        thr = self.slider.val
        m = self.m
        self.drawn = np.nonzero(self.values() > thr)[0]
        d = self.drawn
        if len(d):
            for side, color in (("b", sp.COLOR_B), ("a", sp.COLOR_A)):
                sp.glyphs(ax, m[f"{side}_x"][d], m[f"{side}_y"][d],
                          m[f"{side}_sigma"][d], m[f"{side}_ori_deg"][d],
                          color)
            ax.add_collection(LineCollection(
                list(np.stack([np.stack([m["a_x"][d], m["a_y"][d]], axis=1),
                               np.stack([m["b_x"][d], m["b_y"][d]], axis=1)],
                              axis=1)),
                colors="white", linewidths=0.8))
        entry = self.images[self.index]
        ax.set_title(f"[{self.index + 1}/{len(self.images)}] {entry['name']}: "
                     f"{len(d)} of {len(m['a_x'])} co-located pairs differ by "
                     f"more than {MODES[self.mode][4].format(thr)}\n"
                     f"{self.summary['run_a']} (orange) vs "
                     f"{self.summary['run_b']} (blue)", fontsize=10)
        self.fig.canvas.draw_idle()

    def on_click(self, event: MouseEvent) -> None:
        """Print the drawn pair closest to a click in image coordinates.

        Args:
            event: Matplotlib mouse event. It must be in ``ax`` and have
                numeric ``xdata`` and ``ydata`` for a selection to occur.

        Side Effects:
            If no pairs are drawn or the event is outside ``ax``, does
            nothing. Otherwise selects the minimum Euclidean distance to
            run a's position, breaking ties by the first drawn index, and
            prints every pair array's value as ``key=value`` with ``:g``
            formatting, comma-separated in mapping order, then flushes stdout.

        Raises:
            TypeError: An in-axes event has missing or nonnumeric coordinates.
            IndexError: Pair arrays do not contain the selected index.
        """
        if event.inaxes is not self.ax or self.drawn is None \
                or not len(self.drawn):
            return
        m, d = self.m, self.drawn
        best = d[np.argmin(np.hypot(m["a_x"][d] - event.xdata,
                                    m["a_y"][d] - event.ydata))]
        print(", ".join(f"{k}={m[k][best]:g}" for k in m), flush=True)


def main(argv: list[str] | None = None) -> int:
    """Parse a report directory, open its viewer and show the GUI.

    Args:
        argv: Command-line arguments excluding the program name, or ``None``
            to use ``sys.argv[1:]``. Exactly one positional ``report_dir``
            is required; standard argparse help is available.

    Returns:
        0 after ``plt.show()`` returns.

    Raises:
        SystemExit: Argument parsing fails, help is requested, or the report
            contains no images.
        OSError: The report, image or pair data cannot be read.
        ValueError: Report image or pair data is invalid.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    parser.add_argument("report_dir", help="a report_<a>__vs__<b> folder")
    args = parser.parse_args(argv)
    Viewer(args.report_dir)
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
