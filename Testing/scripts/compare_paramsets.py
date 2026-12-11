#!/usr/bin/env python3
"""Compare several PopSift parameter sets with each other, by hand.

This collects every parameter set with collect_run.py into a result store
(see Testing/scripts/README.md), then compares every pair of sets (loop vs
grid, loop vs igrid, ...), or every set against one --baseline, and prints
a table of the three agreement levels of the co-located
keypoints (position and scale, also orientation, also descriptor) with
position, rotation and descriptor differences (see match_stats.py). Each pair also
gets a report folder per image set, as with popsift_compare.py.
Meant for developers, not used by CTest.

    compare_paramsets.py --build build --sets loop,grid,igrid,notile \\
                         --images oxford/boat
    compare_paramsets.py --build build --sets popsift-vlfeat,loop \\
                         --baseline vlfeat --images handcrafted

Sets are defined in Testing/paramsets.json; 'vlfeat' runs VLFeat's sift CLI.
A set can carry overrides, e.g. loop@gauss-mode=vlfeat. Images are a
configured image set or a folder.

The ``--build`` directory must contain the CMake-generated
``popsift-testing-config.json``. Each set is collected once per image set
into the store of its name, below ``--stores`` or the build's stores
directory; comparisons are made for every requested pair.
Per-image results and set-level reports are written under
``<work-dir>/<image-set>/``. The tool reports failures but does not apply
statistics-based pass/fail thresholds.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import collect_run
import match_stats
import popsift_compare as pc
import result_store as rs


def _split(text: str) -> list[str]:
    """Split a comma-separated argument and discard empty trimmed items.

    Args:
        text: Input string, such as ``"loop, grid,,vlfeat"``.

    Returns:
        Non-empty tokens with surrounding whitespace removed, preserving
        their input order.
    """
    return [s for s in (t.strip() for t in text.split(",")) if s]


def _pairs_and_specs(
    parser: argparse.ArgumentParser,
    sets: list[str],
    baseline: str | None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Select comparison pairs and the run specs that must be executed.

    With a baseline, each remaining set is paired against the baseline in
    the order supplied; any occurrence equal to the baseline is removed
    before the baseline is appended to the run list. Without a baseline,
    every two-set combination is returned in input order.

    Args:
        parser: Argument parser used to report invalid input.
        sets: Requested parameter-set names, in execution/display order.
        baseline: Optional name to compare each other set against.

    Returns:
        ``(pairs, specs)``. Each pair is ``(run_a, run_b)``. Without a
        baseline, specs is the original list, including any duplicates. With
        a baseline, its occurrences are removed from the supplied list and
        one baseline entry is appended.

    Raises:
        SystemExit: ``parser.error`` exits when fewer than two sets are
            supplied without a baseline.
    """
    if baseline:
        sets = [s for s in sets if s != baseline]
        return [(s, baseline) for s in sets], sets + [baseline]
    if len(sets) < 2:
        parser.error("give at least two sets, or a --baseline")
    return list(itertools.combinations(sets, 2)), sets


class Collector:
    """Collect every set into its store, then compare pairs image by image.

    Args:
        tools: Decoded CMake tools configuration.
        specs: All configuration names required by ``pairs``.
        pairs: Ordered run pairs to compare on each image.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.

    Attributes:
        tools: Tools configuration used for collecting and comparing.
        specs: Configurations to collect once per image set.
        pairs: Ordered pairs to compare.
        stores: Stores directory override, or ``None``.
        results: Mapping from each pair to report entries for successful
            comparisons. Each entry has ``name``, ``input``, ``pair_dir``,
            and ``stats`` keys.
        counts: Mapping from spec to feature counts for successful runs.
        failures: Human-readable run, skip, or comparison failure messages.
    """

    def __init__(
        self,
        tools: dict[str, Any],
        specs: list[str],
        pairs: list[tuple[str, str]],
        stores: str | None,
    ) -> None:
        """Initialize empty per-pair results and per-spec count lists.

        Args:
            tools: Decoded CMake tools configuration.
            specs: Configurations to collect.
            pairs: Ordered pairs to compare.
            stores: Optional stores directory override.
        """
        self.tools = tools
        self.specs = specs
        self.pairs = pairs
        self.stores = stores
        # pair -> list of report entries, one per image
        self.results = {p: [] for p in pairs}
        self.counts = {s: [] for s in specs}
        self.failures = []

    def image_set(self, images: str, work_dir: str) -> None:
        """Collect every configuration on one image set, then compare its images.

        Each configuration is collected by :class:`collect_run.Collector`
        into its store, replacing an earlier store of another run. Then every
        image directly contained in the set is delegated to :meth:`image`.
        Subdirectories are not recursively traversed.

        Args:
            images: Configured set label or direct directory path.
            work_dir: Root for the per-set output directory.

        Side Effects:
            Runs extractors and comparisons, writes stores, prints progress,
            and populates this collector's ``counts``, ``results``, and
            ``failures``.

        Raises:
            pc.CompareError: The image set or a configuration cannot be
                resolved, a store holds another run, or the set contains no
                supported PGM/PPM images.
            OSError: Input files, stores, or work directories cannot be
                accessed.
        """
        found = {}
        for spec in self.specs:
            collector = collect_run.Collector(
                self.tools, spec, stores=self.stores, replace=True
            )
            for rel, r in collector.collect(images).items():
                if r is None:
                    self.failures.append(f"{images}: {rel}: {spec} failed")
                elif r is pc.SKIP:
                    self.failures.append(
                        f"{images}: {rel}: {spec} skipped, no usable GPU"
                    )
                else:
                    self.counts[spec].append(r)
            found[spec] = rs.Store.open(collector.path)
        imgset = pc.ImageSet(self.tools, images, work_dir)
        files = imgset.files()
        for index, src in enumerate(files, 1):
            rel = imgset.rel(src)
            print(
                f"\n==================== [{index}/{len(files)}] "
                f"{imgset.name}: {rel} ====================",
                flush=True,
            )
            self.image(imgset, src, found)

    def image(self, imgset: pc.ImageSet, src: str, found: dict[str, rs.Store]) -> None:
        """Compare every configured pair on one image.

        A pair is compared only when both stores have features for the
        image. Comparisons without statistics are recorded in ``failures``.

        Args:
            imgset: Resolved image-set context.
            src: Source image file.
            found: Store of each configuration.

        Side Effects:
            Prepares an 8-bit PGM, runs comparisons, and updates this
            collector's state.

        Raises:
            pc.CompareError: Input conversion or the comparison executable
                cannot be used.
            OSError: Image, store, or comparison artifacts cannot be
                accessed.
        """
        rel = imgset.rel(src)
        label = f"{imgset.name}: {rel}"
        image_dir = imgset.image_dir(src)
        pgm = collect_run.prepare_input(src, image_dir)
        for a, b in self.pairs:
            if not all(pc.availability(found[s], imgset.name, rel)[0] for s in (a, b)):
                continue
            res = pc.compare_features(
                self.tools,
                found[a],
                found[b],
                image_dir,
                rel,
                imgset.name,
                -1.0,
                imgset.allow_empty(src),
            )
            if res.stats is None:
                self.failures.append(f"{label}: comparing {a} with {b} failed")
            else:
                self.results[(a, b)].append(
                    {
                        "name": f"{imgset.name}/{rel}",
                        "input": pgm,
                        "pair_dir": res.pair_dir,
                        "stats": res.stats,
                    }
                )


def _print_counts(specs: list[str], counts: dict[str, list[int]]) -> None:
    """Print successful feature counts and their per-spec means.

    Args:
        specs: Run names in display order.
        counts: Mapping from run name to successful per-image feature counts.

    Side Effects:
        Writes the table to standard output. Specs with no successful runs
        display ``-`` for the mean.
    """
    print("\nKeypoints per image (mean):")
    for s in specs:
        c = counts[s]
        mean = f"{sum(c) / len(c):.0f}" if c else "-"
        print(f"  {s:24} {mean:>8}   ({len(c)} image(s))")


def _pair_line(pair: str, label_w: int, total: dict[str, Any]) -> str:
    """Format the pooled metrics for one run pair.

    Args:
        pair: Display label, normally ``"run_a vs run_b"``.
        label_w: Minimum left-column width.
        total: Pooled statistics from :func:`match_stats.set_stats`.

    Returns:
        One fixed-width row containing agreement ratios and selected median
        distances.

    Raises:
        KeyError: ``total`` lacks a required metric or ratio.
    """
    m = total["metrics"]
    f = match_stats._fmt
    return (
        f"  {pair:{label_w}}  {f(total['recall']):>7} "
        f"{f(total['precision']):>7} "
        f"{f(total['ori_agreement']):>7} "
        f"{f(total['desc_agreement']):>8} "
        f"{f(m['pos_dist_px']['median']):>8} "
        f"{f(m['abs_ori_diff_deg']['median'], 2):>9} "
        f"{f(m['ori_diff_deg']['mean'], 2):>8} "
        f"{f(m['desc_dist_l2']['median'], 2):>8} "
        f"{f(m['same_ori_desc_dist_l2']['median'], 2):>8} "
        f"{f(total['nn_agreement_a']):>8} "
        f"{f(total['nn_agreement_b']):>8}"
    )


def _summarize(
    pairs: list[tuple[str, str]],
    results: dict[tuple[str, str], list[dict[str, Any]]],
    work_dir: str,
    images: str,
) -> None:
    """Print the pooled pair table and write reports for successful pairs.

    Pairs without entries are shown as ``(no results)`` and have no report.
    For each pair with entries, statistics are pooled and a report is
    written. If plotting support is available, pair plots and a combined CDF
    for multiple successful pairs are also written.

    Args:
        pairs: Ordered run pairs to summarize; must be non-empty.
        results: Report entries grouped by ordered pair.
        work_dir: Root where pair report directories are created.
        images: Display label for the image selection.

    Side Effects:
        Prints the summary and explanation, writes CSV/JSON/Markdown reports,
        and writes optional plots.

    Raises:
        OSError: Report or plot output cannot be written.
        KeyError: A pair or report entry lacks expected result data.
        ValueError: No pairs are supplied, since the table width cannot be
            computed.
    """
    print(
        "\nCo-located keypoints of A vs B, pooled over all images "
        "(recall = co-located/B, precision = co-located/A; rotation "
        "is B - A):"
    )
    label_w = max(len(f"{a} vs {b}") for a, b in pairs)
    print(
        f"  {'':{label_w}}  {'recall':>7} {'precis.':>7} "
        f"{'ori agr':>7} {'desc agr':>8} "
        f"{'med px':>8} {'med |rot|':>9} {'mean rot':>8} "
        f"{'med desc':>8} {'same ori':>8} {'agree a':>8} "
        f"{'agree b':>8}"
    )
    plotting = pc.load_plotting()
    series = []
    for a, b in pairs:
        entries = results[(a, b)]
        pair = f"{a} vs {b}"
        if not entries:
            print(f"  {pair:{label_w}}  (no results)")
            continue
        total = match_stats.set_stats([e["stats"] for e in entries])
        print(_pair_line(pair, label_w, total))
        report_dir = os.path.join(
            work_dir, f"report_{pc.safe_name(a)}__vs__{pc.safe_name(b)}"
        )
        if plotting is not None:
            os.makedirs(report_dir, exist_ok=True)
            plotting.render_agreement(
                os.path.join(report_dir, "agreement.png"),
                f"{pair} on {images}",
                total["_rows"],
                total["counts"],
                **pc.AGREEMENT_TOLERANCES,
            )
            plotting.render_cdfs(
                os.path.join(report_dir, "cdf.png"),
                f"{pair} on {images}",
                [(pair, total["_rows"])],
            )
            series.append((pair, total["_rows"]))
        match_stats.write_report(report_dir, a, b, images, entries, total)
    print(
        "  (ori agr: share of co-located pairs with the same "
        f"orientation, at most {match_stats.ORI_TOLERANCE_DEG:g} deg "
        "apart;\n   desc agr: share of those with a similar "
        "descriptor, descriptor distance (L2) at most "
        f"{match_stats.DESC_TOLERANCE_L2:g};\n   med px: median "
        "pixel distance; med desc: median descriptor distance (L2);\n"
        "   same ori: the same for pairs with the same orientation;\n"
        "   agree: nearest-descriptor agreement, the share of "
        "co-located keypoints whose most\n   similar descriptor in the "
        "other run is their co-located keypoint)"
    )
    print(f"\nReports: {work_dir}/report_<A>__vs__<B>/report.md")
    if len(series) > 1 and plotting is not None:
        out = os.path.join(work_dir, "cdf_all_pairs.png")
        plotting.render_cdfs(out, f"All pairs on {images}", series)
        print(f"All pairs in one plot: {out}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and compare parameter-set combinations.

    Args:
        argv: Optional arguments excluding the executable name. ``None``
            reads from the process command line.

    CLI options:
        ``--build`` is required and identifies the configured CMake build.
        ``--sets`` is a comma-separated list of parameter sets; it is
        required unless ``--list`` is used. ``--baseline`` compares every
        other requested set against the named baseline instead of making
        all combinations. ``--images`` selects comma-separated configured
        image sets or folders and defaults to ``handcrafted``.
        ``--work-dir`` overrides the output root, which otherwise defaults
        to ``<absolute build>/Testing/paramset-runs``. ``--stores``
        overrides where the result stores are collected, which otherwise
        is the build's ``stores_dir``. ``--list`` prints
        configured parameter and image sets without running comparisons.

    Returns:
        0 after successful listing or when no run/comparison failures were
        recorded; 1 when a handled configuration error or any run/comparison
        failure occurs. Invalid CLI arguments exit through ``argparse``.

    Raises:
        SystemExit: ``argparse`` exits for invalid arguments or ``--help``.

    Side Effects:
        Loads the generated tools configuration, executes configured tools,
        prints summaries, and writes per-image and per-pair report files.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(__doc__.split("\n\n")[1:]),
    )
    parser.add_argument("--build", required=True, help="the CMake build directory")
    parser.add_argument("--sets", help="comma-separated parameter sets to compare")
    parser.add_argument(
        "--baseline",
        help="compare every set against this one instead of "
        "comparing all pairs, e.g. vlfeat",
    )
    parser.add_argument(
        "--images",
        default="handcrafted",
        help="comma-separated image sets or folders (default: %(default)s)",
    )
    parser.add_argument(
        "--work-dir", help="where outputs go (default: <build>/Testing/paramset-runs)"
    )
    parser.add_argument(
        "--stores",
        help="where collect_run.py puts the result stores "
        "(default: stores_dir of the build)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the parameter sets and image sets, and exit",
    )
    args = parser.parse_args(argv)

    try:
        tools = pc.load_tools(pc.find_tools_file(args.build))
        if args.list:
            pc.print_list(tools)
            return 0
        if not args.sets:
            parser.error("--sets is required (or use --list)")
        pairs, specs = _pairs_and_specs(parser, _split(args.sets), args.baseline)
        collect_run.check_binaries(tools, ["compare_sift_files"])
        work_dir = args.work_dir or os.path.join(
            os.path.abspath(args.build), "Testing", "paramset-runs"
        )

        collector = Collector(tools, specs, pairs, args.stores)
        for images in dict.fromkeys(
            s for arg in _split(args.images) for s in rs.expand_images(tools, arg)
        ):
            collector.image_set(images, work_dir)

        print("\n==================== Summary ====================")
        print(f"Outputs: {work_dir}")
        _print_counts(specs, collector.counts)
        _summarize(pairs, collector.results, work_dir, args.images)
        if collector.failures:
            print("\nProblems:")
            for f in collector.failures:
                print("  " + f)
            return 1
        return 0
    except pc.CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
