#!/usr/bin/env python3
"""Compare two SIFT runs on every image of a test image set.

A run is a result store: the features of one SIFT tool with one
configuration on image sets, which collect_run.py or any other tool wrote
(see Testing/scripts/README.md). It is named by its name in the stores dir,
e.g. atan2-fast+popsift-vlfeat, or by its path. A run can also be given as a
configuration, 'vlfeat' (VLFeat's sift CLI) or a parameter set from
Testing/paramsets.json; collect_run.py then collects it into the store of
that name first, unless --no-collect is given.

For every image, the features of both stores are sorted, and
popsift-compareSiftFiles compares the first run against the second: it pairs
their keypoints by position and scale (co-located), rates every pair as
agreeing in position only, also in orientation, or also in the descriptor,
and writes colocated.csv, only_a.csv and only_b.csv, plus the descriptor
nearest neighbour of every keypoint in the other run (desc_nn_a.csv,
desc_nn_b.csv) into <work dir>/<set>/<image>/<a>__vs__<b>/. Every command
is printed, and each image ends with a one-line verdict. A report with
statistics per image and for the set (summary.csv, summary.json, report.md)
is written to <work dir>/<set>/report_<a>__vs__<b>/. With numpy and
matplotlib installed, each image and the report also get agreement.png,
cdf.png, sorted.png and descriptor_bins.png, and each image unpaired.png and
image_heatmap.png.

Nothing fails on the statistics unless limits are given (--min-recall,
--min-precision, --min-ori-agreement, --min-desc-agreement, --max-desc-dist,
--min-nn-agreement); without them an image only fails if a run crashes, or
exactly one run finds no features. A store without the image set fails; an
image that an earlier store lacks is reported and not compared.

The paths to the binaries, the parameter sets, the image sets and the
stores dir come from the popsift-testing-config.json file that CMake writes
into the build directory.

    popsift_compare.py --tools <build>/popsift-testing-config.json \\
                       --images handcrafted popsift-vlfeat vlfeat
    popsift_compare.py --tools <build>/popsift-testing-config.json \\
                       --images oxford/boat atan2-fast+popsift-vlfeat vlfeat

--image limits this to one image. --step does one step of it, which is how
the CTest tests use the script: 'run' collects one configuration on one
image (with collect_run.py), 'compare' compares two stores on one image, and
'report' writes the set report from the images compared so far.

PopSift runs need a GPU; popsift-gpu-probe tells whether there is one. The
exit code is 0 if every image passed, 77 if nothing could be done for lack
of a GPU, and 1 otherwise.

The generated tools JSON has paths for ``popsift_demo``, ``compare_sift_files``,
``gpu_probe``, ``vlfeat_sift``, ``paramsets``, ``work_dir``, and ``stores_dir``,
plus an ``image_sets`` mapping from set labels to folders. Commands are passed
directly to subprocesses without a shell. Runs are read from result stores;
per-image comparison artifacts are stored below the work directory; set reports
aggregate only comparisons that produced pair statistics.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import collect_run
import match_stats
import result_store as rs

_ANALYSIS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"
)

# Shared with collect_run.py and compare_paramsets.py.
CompareError = rs.TestingError
SKIP = collect_run.SKIP
safe_name = rs.safe_name
load_tools = rs.load_tools
find_tools_file = rs.find_tools_file
print_list = collect_run.print_list

# The line popsift-compareSiftFiles prints to stderr at the end.
AVG_DIST_RE = re.compile(r"Average best-match descriptor distance:\s*(\S+)")


def run_command(
    cmd: list[str], cwd: str | os.PathLike[str], log_path: str | os.PathLike[str]
) -> tuple[int, str, float]:
    """Run a command through :func:`collect_run.run_command`.

    Args:
        cmd: Executable followed by its arguments.
        cwd: Working directory of the process.
        log_path: File receiving the combined stdout and stderr text.

    Returns:
        ``(returncode, output, seconds)`` as returned by
        :func:`collect_run.run_command`.

    Raises:
        CompareError: The executable cannot be started.
        OSError: The log cannot be written.
    """
    return collect_run.run_command(cmd, cwd, log_path)


# --- runs ---------------------------------------------------------------------


def resolve_store(tools: dict[str, Any], spec: str, stores: str) -> rs.Store:
    """Open the result store of a run name or path.

    Args:
        tools: Decoded CMake tools configuration.
        spec: Path of a store, or the name of a store in ``stores``.
        stores: Directory holding the named stores.

    Returns:
        The opened store.

    Raises:
        CompareError: No store exists for ``spec``, or its manifest is
            invalid. The message hints at collecting the run first when
            ``spec`` is a configuration name.
    """
    store = rs.find_store(spec, stores)
    if store is None:
        hint = (
            " A configuration name collects the run first, unless "
            "--no-collect is given."
            if collect_run.is_configuration(tools, spec)
            else ""
        )
        raise CompareError(
            f"no store '{spec}': neither a folder with "
            f"{rs.MANIFEST} nor a store in {stores}.{hint}"
        )
    return store


def check_set(store: rs.Store, imgset: ImageSet) -> None:
    """Fail unless a store has results for an image set.

    Args:
        store: Result store of one run.
        imgset: Resolved image-set context.

    Raises:
        CompareError: The store has no folder for the image set's label.
    """
    if not store.has_set(imgset.name):
        raise CompareError(
            f"the store {store.path} has no results for the image set '{imgset.name}'"
        )


def compare_features(
    tools: dict[str, Any],
    a: rs.Store,
    b: rs.Store,
    image_dir: str,
    rel: str,
    set_name: str,
    max_avg_dist: float,
    allow_empty: bool = False,
) -> CompareResult:
    """Compare the features of one image in two result stores.

    Both feature files are read from the stores, written sorted into the
    pair directory as ``features_a.sift`` and ``features_b.sift``, and
    compared with ``popsift-compareSiftFiles``. Pair files of an earlier
    comparison are removed first.

    Args:
        tools: Decoded CMake tools configuration containing
            ``compare_sift_files``.
        a: Store of the run under test.
        b: Store of the reference run.
        image_dir: Per-image work directory.
        rel: Image path relative to its set.
        set_name: Label of the image set in the stores.
        max_avg_dist: Descriptor-distance gate forwarded to the comparison
            executable; negative disables it.
        allow_empty: Accept two runs that both found no features.

    Returns:
        The comparison status, average best-match distance, pair directory,
        and statistics. A missing or invalid feature file gives a failed
        result without statistics; the reason is printed.

    Side Effects:
        Creates the pair directory, writes sorted features, the comparison
        outputs and ``log.txt``, and prints the command and any ``FAIL``
        lines of its output.

    Raises:
        CompareError: The comparison executable cannot be started.
        OSError: Feature or comparison files cannot be accessed.
    """
    outdir = clear_compare_dir(image_dir, a.name, b.name)
    print(f"-- compare {a.name} against {b.name}", flush=True)
    sorted_files = []
    for side, store in (("a", a), ("b", b)):
        dest = os.path.join(outdir, f"features_{side}{rs.FEATURES}")
        try:
            lines = rs.read_features(store.file(set_name, rel))
        except CompareError as e:
            print(f"   {e}", flush=True)
            return CompareResult(False, None, outdir, None)
        rs.write_sorted(lines, dest)
        sorted_files.append(dest)
    cmd = (
        [
            tools["compare_sift_files"],
            "--max-avg-dist",
            str(max_avg_dist),
            "-o",
            os.path.join(outdir, "comparison.txt"),
            "-d",
            os.path.join(outdir, "descriptor-distances.txt"),
            "--pair-dir",
            outdir,
            "--ori-tolerance-deg",
            str(match_stats.ORI_TOLERANCE_DEG),
            "--desc-tolerance",
            str(match_stats.DESC_TOLERANCE_L2),
        ]
        + (["--allow-empty"] if allow_empty else [])
        + sorted_files
    )
    code, output, _ = run_command(cmd, outdir, os.path.join(outdir, "log.txt"))
    match = AVG_DIST_RE.search(output)
    avg = float(match.group(1)) if match else None
    for line in output.splitlines():
        if line.startswith("FAIL"):
            print("   " + line, flush=True)
    stats = None
    if os.path.exists(os.path.join(outdir, "colocated.csv")):
        stats = match_stats.image_stats(outdir)
    return CompareResult(code == 0, avg, outdir, stats)


def availability(store: rs.Store, set_name: str, rel: str) -> tuple[bool, str]:
    """Tell whether a store has features for one image.

    Args:
        store: Result store of one run.
        set_name: Label of the image set in the store.
        rel: Image path relative to its set.

    Returns:
        ``(True, "")`` when the feature file exists. Otherwise ``False``
        and a reason that starts with ``"skipped"`` when the run was skipped
        for lack of a GPU, or says that the image is not in the store.

    Raises:
        OSError: A skip marker exists but cannot be read.
    """
    if os.path.exists(store.file(set_name, rel)):
        return True, ""
    reason = store.skipped(set_name, rel)
    if reason is not None:
        return False, f"skipped in {store.name}: {reason}"
    return False, f"not in {store.name}"


# The tolerances of the agreement levels, for the plots.
AGREEMENT_TOLERANCES = {
    "ori_tolerance": match_stats.ORI_TOLERANCE_DEG,
    "desc_tolerance": match_stats.DESC_TOLERANCE_L2,
}

# The files of popsift-compareSiftFiles --pair-dir.
PAIR_FILES = (
    "colocated.csv",
    "only_a.csv",
    "only_b.csv",
    "desc_nn_a.csv",
    "desc_nn_b.csv",
)


def compare_dir(
    image_dir: str | os.PathLike[str],
    spec_a: str,
    spec_b: str,
) -> str:
    """Return the directory used for one pairwise comparison.

    Args:
        image_dir: Per-image work directory.
        spec_a: First run name.
        spec_b: Second run name.

    Returns:
        ``image_dir/safe_name(spec_a)__vs__safe_name(spec_b)``.
    """
    return os.path.join(image_dir, f"{safe_name(spec_a)}__vs__{safe_name(spec_b)}")


def clear_compare_dir(
    image_dir: str | os.PathLike[str],
    spec_a: str,
    spec_b: str,
) -> str:
    """Creates compare_dir() and removes the pair files of an earlier
    comparison, which the set report would otherwise pick up.

    Only the filenames in :data:`PAIR_FILES` are removed; logs, text outputs,
    and other files in the directory are retained.

    Args:
        image_dir: Per-image work directory.
        spec_a: First run name.
        spec_b: Second run name.

    Returns:
        The created or existing pair directory.

    Side Effects:
        Creates the pair directory and removes any existing known pair CSVs.

    Raises:
        OSError: The directory cannot be created or a pair file cannot be
            removed.
    """
    outdir = compare_dir(image_dir, spec_a, spec_b)
    os.makedirs(outdir, exist_ok=True)
    for name in PAIR_FILES:
        if os.path.exists(os.path.join(outdir, name)):
            os.remove(os.path.join(outdir, name))
    return outdir


class CompareResult:
    """Outcome and artifacts from one invocation of the comparison tool.

    Attributes:
        passed: Whether the comparison executable exited with code 0.
        avg: Parsed average best-match descriptor distance, or ``None`` if
            the expected output line was absent.
        pair_dir: Directory containing comparison artifacts.
        stats: Per-image statistics when ``colocated.csv`` exists; otherwise
            ``None``.
    """

    def __init__(
        self,
        passed: bool,
        avg: float | None,
        pair_dir: str,
        stats: dict[str, Any] | None,
    ) -> None:
        """Store the comparison status and its available outputs.

        Args:
            passed: Whether the comparison executable exited successfully.
            avg: Parsed average descriptor distance, or ``None`` if absent.
            pair_dir: Directory containing comparison artifacts.
            stats: Parsed statistics, or ``None`` if pair statistics were
                not generated.
        """
        self.passed = passed  # the compare tool succeeded
        self.avg = avg  # average best-match descriptor distance
        self.pair_dir = pair_dir  # colocated.csv, only_a.csv, only_b.csv
        self.stats = stats  # match_stats.image_stats(), or None


def load_plotting() -> Any | None:
    """Load optional plot helpers from ``Testing/analysis``.

    The module is imported lazily so statistics and comparisons work without
    NumPy or Matplotlib.

    Returns:
        The imported ``sift_plots`` module, or ``None`` if an import raises
        :class:`ImportError`.

    Side Effects:
        Adds the analysis directory to ``sys.path`` when absent and selects
        Matplotlib's non-interactive ``Agg`` backend.
    """
    if _ANALYSIS_DIR not in sys.path:
        sys.path.insert(0, _ANALYSIS_DIR)
    try:
        import matplotlib

        matplotlib.use("Agg")  # only files are written, never a window
        import sift_plots
    except ImportError:
        return None
    return sift_plots


# --- one image set ------------------------------------------------------------


class ImageSet(rs.ImageSet):
    """Resolved image set with the directories of its comparisons.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured set label or direct directory path.
        work_dir: Root directory for generated artifacts.

    Attributes:
        name: Label returned by :func:`result_store.resolve_images`.
        folder: Resolved image-set directory.
        dir: Sanitized image-set work directory under ``work_dir``.
        expectations: Per-image expectations loaded from that set.
    """

    def __init__(self, tools: dict[str, Any], images: str, work_dir: str) -> None:
        """Resolve the selected image set and its output directory.

        Args:
            tools: Decoded tools configuration containing ``image_sets``.
            images: Configured image-set label or existing folder.
            work_dir: Root directory for generated artifacts.

        Raises:
            CompareError: ``images`` is neither a configured set nor a folder.
        """
        super().__init__(tools, images)
        self.dir = os.path.join(work_dir, safe_name(self.name.replace("/", "_")))

    def image_dir(self, src: str) -> str:
        """Return the work directory named for one image's relative path.

        Args:
            src: Image path under :attr:`folder`.

        Returns:
            Path below :attr:`dir`; the image extension is removed and
            unsafe characters are replaced.
        """
        return os.path.join(self.dir, safe_name(os.path.splitext(self.rel(src))[0]))

    def report_dir(self, run_a: str, run_b: str) -> str:
        """Return the set-level report directory for an ordered run pair.

        Args:
            run_a: First run name.
            run_b: Second run name.

        Returns:
            Path under :attr:`dir` named ``report_<a>__vs__<b>`` after
            sanitizing each run name.
        """
        return os.path.join(
            self.dir, f"report_{safe_name(run_a)}__vs__{safe_name(run_b)}"
        )


def compare_image(
    tools: dict[str, Any],
    imgset: ImageSet,
    src: str,
    a: rs.Store,
    b: rs.Store,
    max_avg_dist: float,
    limits: dict[str, float],
    plotting: Any | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Compare two result stores on one image and print its verdict.

    A limit failure or a failed comparison executable makes ``passed`` false.
    Statistics and an entry are produced only when the comparison tool
    generated ``colocated.csv``. Optional plots are rendered only when a
    plotting module is supplied; they are labelled with the stores' labels.

    Args:
        tools: Decoded CMake tools configuration.
        imgset: Resolved image-set context.
        src: Source image path.
        a: Store of the run under test.
        b: Store of the reference run.
        max_avg_dist: Descriptor-distance gate forwarded to the comparison
            executable; negative disables it.
        limits: Keyword arguments accepted by :func:`match_stats.check_limits`.
        plotting: Optional ``sift_plots`` module, or ``None`` to skip plots.

    Returns:
        ``(entry, passed)``. ``entry`` is ``None`` without statistics;
        otherwise it has ``name``, ``input``, ``pair_dir``, and ``stats``.

    Side Effects:
        Converts the input image when needed, runs the comparison, prints the
        verdict and any violated limits, and optionally writes plots.

    Raises:
        CompareError: The input image is malformed or the comparison
            executable cannot be started.
        OSError: Comparison or plot artifacts cannot be read or written.
        KeyError: The statistics or plotting module lacks expected fields
            or functions.
    """
    rel = imgset.rel(src)
    image_dir = imgset.image_dir(src)
    pgm = collect_run.prepare_input(src, image_dir)
    res = compare_features(
        tools, a, b, image_dir, rel, imgset.name, max_avg_dist, imgset.allow_empty(src)
    )
    problems = []
    entry = None
    if res.stats is not None:
        problems = match_stats.check_limits(res.stats, **limits)
        entry = {
            "name": rel,
            "input": pgm,
            "pair_dir": res.pair_dir,
            "stats": res.stats,
        }
        if plotting is not None:
            plotting.render_unpaired(
                pgm,
                res.pair_dir,
                os.path.join(res.pair_dir, "unpaired.png"),
                label_a=a.label,
                label_b=b.label,
            )
            title = f"{rel}: a = {a.label}, b = {b.label}"
            plotting.render_agreement(
                os.path.join(res.pair_dir, "agreement.png"),
                title,
                res.stats["_rows"],
                res.stats["counts"],
                **AGREEMENT_TOLERANCES,
            )
            plotting.render_cdfs(
                os.path.join(res.pair_dir, "cdf.png"),
                title,
                [(rel, res.stats["_rows"])],
            )
            render_differences(
                plotting,
                res.pair_dir,
                title,
                res.stats["_rows"],
                [plotting.read_desc_bins(res.pair_dir)],
            )
            plotting.render_image_heatmap(
                pgm,
                plotting.read_pairs(res.pair_dir),
                os.path.join(res.pair_dir, "image_heatmap.png"),
                title,
            )
    passed = res.passed and not problems
    verdict = "PASSED" if passed else "FAILED"
    detail = match_stats.one_line(res.stats) if res.stats else "no statistics"
    print(f"{verdict} {rel}: {detail}")
    for p in problems:
        print(f"   limit: {p}")
    if not passed:
        print(f"   details: {res.pair_dir}")
    return entry, passed


def render_differences(
    plotting: Any,
    out_dir: str,
    title: str,
    rows: dict[str, list[dict[str, str]]],
    desc_bins: list[Any],
) -> None:
    """Write sorted-difference plots and an optional descriptor-bin plot.

    Args:
        plotting: Plotting helper module implementing the called methods.
        out_dir: Destination directory.
        title: Plot title.
        rows: Pair rows from :func:`match_stats.read_rows`.
        desc_bins: Descriptor-bin data returned by the plot helper's
            ``read_desc_bins`` function, usually one entry per image.

    Side Effects:
        Writes ``sorted.png`` and writes ``descriptor_bins.png`` only when
        merging ``desc_bins`` yields data.

    Raises:
        OSError: A plot cannot be written.
        AttributeError: The plotting module does not provide the required
            functions.
    """
    plotting.render_sorted(os.path.join(out_dir, "sorted.png"), title, rows)
    bins = plotting.merge_desc_bins(desc_bins)
    if bins:
        plotting.render_desc_bins(
            os.path.join(out_dir, "descriptor_bins.png"), title, bins
        )


def write_set_report(
    imgset: ImageSet,
    run_a: str,
    run_b: str,
    reported: list[dict[str, Any]],
    plotting: Any | None,
    runs: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Aggregate reported images, optionally plot, and write the set report.

    Args:
        imgset: Resolved image-set context.
        run_a: First run name.
        run_b: Second run name.
        reported: Non-empty image entries, each containing ``name``,
            ``input``, ``pair_dir``, and per-image ``stats``.
        plotting: Optional plotting helper module; ``None`` disables plots.
        runs: Optional manifests of the stores of a and b, as returned by
            :func:`manifests`, for the report's table of runs.

    Side Effects:
        Writes the set report files and optional aggregate plots, then prints
        a one-line set summary and report location.

    Raises:
        OSError: Report or plot files cannot be written.
        KeyError: A reported image entry or statistic lacks a required key.
    """
    report_dir = imgset.report_dir(run_a, run_b)
    total = match_stats.set_stats([r["stats"] for r in reported])
    if plotting is not None:
        os.makedirs(report_dir, exist_ok=True)
        title = f"{imgset.name}, {len(reported)} image(s): a = {run_a}, b = {run_b}"
        plotting.render_agreement(
            os.path.join(report_dir, "agreement.png"),
            title,
            total["_rows"],
            total["counts"],
            **AGREEMENT_TOLERANCES,
        )
        plotting.render_cdfs(
            os.path.join(report_dir, "cdf.png"), title, [(imgset.name, total["_rows"])]
        )
        render_differences(
            plotting,
            report_dir,
            title,
            total["_rows"],
            [plotting.read_desc_bins(r["pair_dir"]) for r in reported],
        )
    match_stats.write_report(
        report_dir, run_a, run_b, imgset.name, reported, total, runs
    )
    print(f"Set: {match_stats.one_line(total)}")
    print(f"Report: {report_dir}/report.md (also summary.csv, summary.json)")


def plotting_or_note(plots: bool) -> Any | None:
    """Load plotting helpers when requested and explain their absence.

    Args:
        plots: Whether the caller intends to write plots.

    Returns:
        The plotting module when enabled and available; otherwise ``None``.

    Side Effects:
        Prints an installation note if plots were requested but optional
        dependencies are unavailable.
    """
    plotting = load_plotting() if plots else None
    if plots and plotting is None:
        print(
            "Note: install numpy and matplotlib (Testing/analysis/"
            "requirements.txt) to get the plots."
        )
    return plotting


def manifests(a: rs.Store, b: rs.Store) -> dict[str, dict[str, Any]]:
    """Return the manifests of two stores in the shape the report expects.

    Args:
        a: Store of the run under test.
        b: Store of the reference run.

    Returns:
        ``{"a": a.manifest, "b": b.manifest}``.
    """
    return {"a": a.manifest, "b": b.manifest}


def collect_or_open(
    tools: dict[str, Any],
    specs: list[str],
    images: str,
    stores: str,
    collect: bool,
    only: str | None,
) -> tuple[list[rs.Store], set[str]]:
    """Return the stores of the given runs, collecting configurations first.

    A configuration name (``"vlfeat"`` or a parameter set) is collected by
    :class:`collect_run.Collector` into the store of that name, replacing
    an earlier store of another run, unless ``collect`` is false. Every
    other spec must name an existing store. A spec given twice is collected
    once.

    Args:
        tools: Decoded CMake tools configuration.
        specs: Store names, store paths, or configuration names.
        images: Image-set label or folder to collect.
        stores: Directory holding the named stores.
        collect: Whether configuration names are collected.
        only: Optional image key; only that image is collected.

    Returns:
        ``(stores, fresh)``: the stores in the order of ``specs``, and the
        names of the stores collected by this call.

    Side Effects:
        Runs the SIFT tools of collected configurations and writes their
        stores.

    Raises:
        CompareError: A configuration, binary, image, or store is invalid
            or missing.
        OSError: Input or store files cannot be accessed.
    """
    found = {}
    fresh = set()
    for spec in dict.fromkeys(specs):
        if collect and collect_run.is_configuration(tools, spec):
            collector = collect_run.Collector(tools, spec, stores=stores, replace=True)
            collector.collect(images, only)
            found[spec] = rs.Store.open(collector.path)
            fresh.add(found[spec].name)
        else:
            found[spec] = resolve_store(tools, spec, stores)
    return [found[s] for s in specs], fresh


def compare_one_image(
    tools: dict[str, Any],
    imgset: ImageSet,
    src: str,
    a: rs.Store,
    b: rs.Store,
    fresh: set[str],
    max_avg_dist: float,
    limits: dict[str, float],
    plotting: Any | None,
) -> tuple[str, dict[str, Any] | None]:
    """Compare two stores on one image of a set and classify the outcome.

    An image that either store skipped for lack of a GPU is skipped. An
    image missing from a store that this invocation collected failed; one
    missing from an earlier store is only reported as not compared.

    Args:
        tools: Decoded CMake tools configuration.
        imgset: Resolved image-set context.
        src: Source image path.
        a: Store of the run under test.
        b: Store of the reference run.
        fresh: Names of the stores collected by this invocation.
        max_avg_dist: Descriptor-distance gate forwarded to the comparison
            executable; negative disables it.
        limits: Keyword arguments accepted by :func:`match_stats.check_limits`.
        plotting: Optional ``sift_plots`` module, or ``None`` to skip plots.

    Returns:
        ``(outcome, entry)``. ``outcome`` is ``"passed"``, ``"failed"``,
        ``"skipped"``, or ``"missing"``; ``entry`` is the report entry from
        :func:`compare_image`, or ``None``.

    Side Effects:
        Runs the comparison, prints the verdict, and optionally writes plots.

    Raises:
        OSError: Comparison or plot artifacts cannot be read or written.
    """
    rel = imgset.rel(src)
    why = [w for ok, w in (availability(s, imgset.name, rel) for s in (a, b)) if not ok]
    if any(w.startswith("skipped") for w in why):
        print(f"SKIPPED {rel}: {'; '.join(why)}")
        return "skipped", None
    if why:
        # A run of this invocation that left no features failed; an
        # image missing from an earlier store is only reported.
        if {a.name, b.name} & fresh:
            print(f"FAILED {rel}: a run did not produce features ({'; '.join(why)})")
            return "failed", None
        print(f"NOT COMPARED {rel}: {'; '.join(why)}")
        return "missing", None
    try:
        entry, passed = compare_image(
            tools, imgset, src, a, b, max_avg_dist, limits, plotting
        )
    except CompareError as e:
        print(f"FAILED {rel}: {e}")
        return "failed", None
    return ("passed" if passed else "failed"), entry


def print_set_summary(
    imgset: ImageSet, count: int, outcomes: dict[str, list[str]]
) -> int:
    """Print how the images of a set went and return the exit status.

    Args:
        imgset: Resolved image-set context.
        count: Number of images attempted.
        outcomes: Relative image paths keyed by ``"failed"``,
            ``"skipped"``, and ``"missing"`` (other keys are ignored).

    Returns:
        1 if an image failed, or if no image was compared and none was
        skipped; :data:`SKIP` if no image was compared and some were skipped
        for lack of a GPU; 0 otherwise.
    """
    failed, skipped, missing = (outcomes[k] for k in ("failed", "skipped", "missing"))
    done = count - len(skipped) - len(missing)
    if done:
        print(
            f"{done - len(failed)} of {done} image(s) passed"
            + (f", {len(skipped)} skipped for lack of a GPU" if skipped else "")
            + (f", {len(missing)} not in the stores" if missing else "")
        )
    elif skipped:
        print(f"All {len(skipped)} image(s) skipped for lack of a GPU")
    for rel in failed:
        print(f"  failed: {rel}")
    for rel in missing:
        print(f"  not in the stores: {rel}")
    if failed:
        print(f"Details are in the per-image folders under {imgset.dir}")
        return 1
    if not done:
        return SKIP if skipped else 1
    return 0


def compare_image_set(
    tools: dict[str, Any],
    images: str,
    run_a: str,
    run_b: str,
    work_dir: str,
    max_avg_dist: float,
    limits: dict[str, float] | None = None,
    plots: bool = True,
    only: str | None = None,
    stores: str | None = None,
    collect: bool = True,
) -> int:
    """Compare two runs over an image set, then report the set.

    Runs given as configurations are collected into their stores first,
    unless ``collect`` is false. Each image is compared independently; see
    :func:`compare_one_image` for the outcomes. A set report is written if
    at least one image produced statistics.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set label or direct image directory.
        run_a: Store or configuration of the run under test.
        run_b: Store or configuration of the reference run.
        work_dir: Root for image and report artifacts.
        max_avg_dist: Descriptor-distance threshold forwarded to the compare
            executable; negative disables it.
        limits: Optional mapping of keyword thresholds for
            :func:`match_stats.check_limits`.
        plots: Whether to attempt optional plots.
        only: Optional image key. When supplied, only its unique match is
            collected and compared.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.
        collect: Whether configuration names are collected first.

    Returns:
        The exit status of :func:`print_set_summary`.

    Side Effects:
        Runs configured binaries, prints progress and a summary, and writes
        stores, per-image and set-level artifacts.

    Raises:
        CompareError: The image set, a run, a required executable, or the
            selected image is invalid or unavailable, or a store lacks the
            image set.
        OSError: Input or output files cannot be accessed.
    """
    stores = rs.stores_dir(tools, stores)
    imgset = ImageSet(tools, images, work_dir)
    collect_run.check_binaries(tools, ["compare_sift_files"])
    files = [imgset.find(only)] if only else imgset.files()
    (a, b), fresh = collect_or_open(
        tools, [run_a, run_b], images, stores, collect, only
    )
    for store in (a, b):
        check_set(store, imgset)
    print(
        f"\nComparing {a.name} against {b.name} on {len(files)} image(s) "
        f"of '{imgset.name}' in {imgset.folder}"
    )
    print(f"Stores: {a.path}, {b.path}")
    print(f"Work directory: {imgset.dir}")
    plotting = plotting_or_note(plots)

    outcomes = {"passed": [], "failed": [], "skipped": [], "missing": []}
    reported = []
    for index, src in enumerate(files, 1):
        rel = imgset.rel(src)
        print(
            f"\n==================== [{index}/{len(files)}] {rel} ====================",
            flush=True,
        )
        outcome, entry = compare_one_image(
            tools, imgset, src, a, b, fresh, max_avg_dist, limits or {}, plotting
        )
        outcomes[outcome].append(rel)
        if entry is not None:
            reported.append(entry)

    print("\n==================== Summary ====================")
    if reported:
        write_set_report(imgset, a.name, b.name, reported, plotting, manifests(a, b))
    return print_set_summary(imgset, len(files), outcomes)


# --- single steps, one CTest test each ----------------------------------------


def step_run(
    tools: dict[str, Any],
    images: str,
    key: str,
    spec: str,
    stores: str | None,
) -> int:
    """Collect one configuration on one image with :mod:`collect_run`.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set label or direct image directory.
        key: Unique image key accepted by :meth:`ImageSet.find`.
        spec: ``"vlfeat"`` or a concrete parameter-set name.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.

    Returns:
        The exit status of :func:`collect_run.summarize`: 0 on success, 1 if
        the run fails, or :data:`SKIP` when a PopSift run cannot use a GPU.

    Side Effects:
        Runs the SIFT tool, writes the image's result into the store of
        ``spec``, and prints its status.

    Raises:
        CompareError: The image, configuration, or required executable is
            invalid, or the store holds another run.
        OSError: Image or store files cannot be accessed.
    """
    collector = collect_run.Collector(tools, spec, stores=stores, replace=True)
    return collect_run.summarize(collector.collect(images, key))


def step_compare(
    tools: dict[str, Any],
    images: str,
    key: str,
    run_a: str,
    run_b: str,
    work_dir: str,
    max_avg_dist: float,
    limits: dict[str, float],
    plots: bool,
    stores: str | None,
) -> int:
    """Compare two existing result stores on one selected image.

    This step does not collect features; both runs must name existing
    stores. A skip marker for the image in either store returns
    :data:`SKIP`.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set label or direct image directory.
        key: Unique image key accepted by :meth:`ImageSet.find`.
        run_a: Store of the run under test.
        run_b: Store of the reference run.
        work_dir: Root for generated artifacts.
        max_avg_dist: Descriptor-distance threshold forwarded to the compare
            executable; negative disables it.
        limits: Thresholds passed to :func:`match_stats.check_limits`.
        plots: Whether to attempt optional plots.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.

    Returns:
        0 when comparison passes, 1 when it fails or an image is missing
        from a store, or :data:`SKIP` when a run skipped the image.

    Side Effects:
        Clears old pair CSVs, invokes the comparison executable, prints the
        verdict, and writes outputs.

    Raises:
        CompareError: The image, a store, or the comparison executable is
            unavailable.
        OSError: Store files or comparison artifacts cannot be accessed.
    """
    stores = rs.stores_dir(tools, stores)
    imgset = ImageSet(tools, images, work_dir)
    collect_run.check_binaries(tools, ["compare_sift_files"])
    src = imgset.find(key)
    rel = imgset.rel(src)
    a, b = (resolve_store(tools, s, stores) for s in (run_a, run_b))
    print(f"Comparing {a.name} against {b.name} on {rel} of '{imgset.name}'")
    clear_compare_dir(imgset.image_dir(src), a.name, b.name)
    for store in (a, b):
        ok, why = availability(store, imgset.name, rel)
        if not ok and why.startswith("skipped"):
            print(f"SKIPPED {rel}: {why}")
            return SKIP
        if not ok:
            print(f"FAILED {rel}: {why}; the run failed or did not run")
            return 1
    try:
        _, passed = compare_image(
            tools, imgset, src, a, b, max_avg_dist, limits, plotting_or_note(plots)
        )
    except CompareError as e:
        print(f"FAILED {rel}: {e}")
        return 1
    return 0 if passed else 1


def step_report(
    tools: dict[str, Any],
    images: str,
    run_a: str,
    run_b: str,
    work_dir: str,
    plots: bool,
    stores: str | None,
) -> int:
    """Write a report from pair comparisons already present on disk.

    No run or comparison is started. Only images with an existing
    ``colocated.csv`` are included. Missing images are reported but do not
    independently cause failure. The report lists the runs' manifests when
    both stores exist.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set label or direct image directory.
        run_a: Store of the first run, used to form comparison paths.
        run_b: Store of the second run, used to form comparison paths.
        work_dir: Root for generated artifacts.
        plots: Whether to attempt optional plots.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.

    Returns:
        0 when a report is written, or :data:`SKIP` when the set has no
        images or no image has a completed comparison.

    Side Effects:
        Reads existing pair CSVs, prints missing comparisons, and writes the
        set report and optional plots.

    Raises:
        CompareError: The image-set name cannot be resolved or a store's
            manifest is invalid.
        OSError: Files cannot be read or report artifacts cannot be written.
    """
    stores = rs.stores_dir(tools, stores)
    imgset = ImageSet(tools, images, work_dir)
    files = rs.find_images(imgset.folder)
    if not files:
        # The images were removed after configure.
        print(f"SKIPPED: no images in {imgset.folder}")
        return SKIP
    found = [rs.find_store(s, stores) for s in (run_a, run_b)]
    names = [f.name if f else safe_name(s) for f, s in zip(found, (run_a, run_b))]
    reported = []
    missing = []
    for src in files:
        image_dir = imgset.image_dir(src)
        pair_dir = compare_dir(image_dir, *names)
        if not os.path.exists(os.path.join(pair_dir, "colocated.csv")):
            missing.append(imgset.rel(src))
            continue
        reported.append(
            {
                "name": imgset.rel(src),
                "input": collect_run.input_path(src, image_dir),
                "pair_dir": pair_dir,
                "stats": match_stats.image_stats(pair_dir),
            }
        )
    print(
        f"Report of {names[0]} against {names[1]} on '{imgset.name}': "
        f"{len(reported)} compared image(s)"
    )
    for rel in missing:
        print(f"  not compared: {rel}")
    if not reported:
        print("SKIPPED: no image of the set was compared")
        return SKIP
    store_a, store_b = found
    runs = manifests(store_a, store_b) if store_a and store_b else None
    write_set_report(imgset, *names, reported, plotting_or_note(plots), runs)
    return 0


def make_parser() -> argparse.ArgumentParser:
    """Build the command-line parser of the script.

    Returns:
        A parser for the options described in :func:`main`.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Runs are result stores (a name in the stores dir or a "
        "path), or configurations: 'vlfeat' or a parameter set from "
        "Testing/paramsets.json, optionally with overrides such as "
        "loop@gauss-mode=vlfeat, which collect_run.py collects first.",
    )
    parser.add_argument(
        "--tools",
        required=True,
        help="popsift-testing-config.json from the build directory",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the parameter sets and image sets, and exit",
    )
    parser.add_argument(
        "--images",
        help="a configured image set (e.g. handcrafted, "
        "oxford/boat), the start of the labels of "
        "several (oxford, compared one after the "
        "other), or a folder of .pgm/.ppm files",
    )
    parser.add_argument(
        "--image",
        help="only this image of the set: its path in the "
        "set, with or without extension",
    )
    parser.add_argument(
        "--step",
        choices=("run", "compare", "report"),
        help="do one step only: 'run' one configuration on "
        "--image (with collect_run.py), 'compare' the "
        "stores a and b on --image, or 'report' on the "
        "compared images of the set. Default: all of "
        "them",
    )
    parser.add_argument(
        "--stores",
        help="where the result stores are (default: stores_dir from --tools)",
    )
    parser.add_argument(
        "--no-collect",
        action="store_true",
        help="use the existing stores of configurations "
        "instead of collecting them again",
    )
    parser.add_argument(
        "--work-dir", help="where outputs go (default: work_dir from --tools)"
    )
    parser.add_argument(
        "--max-avg-dist",
        type=float,
        default=-1.0,
        help="fail an image whose average best-match descriptor "
        "distance exceeds this; negative only reports "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=-1.0,
        help="fail an image where fewer than this share of "
        "run_b's keypoints are co-located with one of "
        "run_a (negative: off)",
    )
    parser.add_argument(
        "--min-precision",
        type=float,
        default=-1.0,
        help="fail an image where fewer than this share of "
        "run_a's keypoints are co-located with one of "
        "run_b (negative: off)",
    )
    parser.add_argument(
        "--min-ori-agreement",
        type=float,
        default=-1.0,
        help="fail an image where fewer than this share of "
        "the co-located pairs have the same orientation "
        "(negative: off)",
    )
    parser.add_argument(
        "--min-desc-agreement",
        type=float,
        default=-1.0,
        help="fail an image where fewer than this share of "
        "the pairs with the same orientation have a "
        "similar descriptor (negative: off)",
    )
    parser.add_argument(
        "--max-desc-dist",
        type=float,
        default=-1.0,
        help="fail an image whose median descriptor distance "
        "of the pairs with the same orientation exceeds "
        "this (negative: off)",
    )
    parser.add_argument(
        "--min-nn-agreement",
        type=float,
        default=-1.0,
        help="fail an image where fewer than this share of "
        "the co-located keypoints of either run have "
        "their co-located keypoint as descriptor "
        "nearest neighbour (negative: off)",
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="do not write the plots"
    )
    parser.add_argument(
        "runs",
        nargs="*",
        metavar="run",
        help="the run under test (a) and the reference it is "
        "compared with (b); only one run with --step run",
    )
    return parser


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Check the argument combinations that ``argparse`` cannot check.

    Args:
        parser: Parser used to report errors.
        args: Parsed arguments.

    Raises:
        SystemExit: Through ``parser.error`` when ``--images`` is missing,
            the number of runs does not fit ``--step``, or ``--step run`` or
            ``--step compare`` lacks ``--image``.
    """
    if not args.images:
        parser.error("--images is required (or use --list)")
    wanted = 1 if args.step == "run" else 2
    if len(args.runs) != wanted:
        got = ", ".join(f"'{r}'" for r in args.runs) or "none"
        parser.error(
            f"expected {wanted} run(s) at the end of the command, got "
            f"{len(args.runs)}: {got}. "
            + (
                "The run under test (a) comes first, the reference (b) "
                "second; each is a store (a name in the stores dir or a "
                "path) or a configuration. "
                if wanted == 2
                else ""
            )
            + "Options such as --stores, --work-dir and --images take a "
            "value of their own, so a run given right after one of them "
            "is taken as its value."
        )
    if args.step in ("run", "compare") and not args.image:
        parser.error(f"--step {args.step} needs --image")


def limits_of(args: argparse.Namespace) -> dict[str, float]:
    """Return the pass/fail limits of the parsed arguments.

    Args:
        args: Parsed arguments.

    Returns:
        Keyword arguments for :func:`match_stats.check_limits`.
    """
    return {
        "min_recall": args.min_recall,
        "min_precision": args.min_precision,
        "min_ori_agreement": args.min_ori_agreement,
        "min_desc_agreement": args.min_desc_agreement,
        "max_desc_dist": args.max_desc_dist,
        "min_nn_agreement": args.min_nn_agreement,
    }


def run_step(
    tools: dict[str, Any], images: str, args: argparse.Namespace, work_dir: str
) -> int:
    """Run the single step ``args.step`` on one image set.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set label or direct image directory.
        args: Parsed arguments, already checked by :func:`check_args`.
        work_dir: Root for generated artifacts.

    Returns:
        The exit status of :func:`step_run`, :func:`step_compare`, or
        :func:`step_report`.

    Raises:
        CompareError: The step's configuration or inputs are invalid.
        OSError: Files cannot be accessed.
    """
    plots = not args.no_plots
    if args.step == "run":
        return step_run(tools, images, args.image, args.runs[0], args.stores)
    if args.step == "compare":
        return step_compare(
            tools,
            images,
            args.image,
            *args.runs,
            work_dir,
            args.max_avg_dist,
            limits_of(args),
            plots,
            args.stores,
        )
    return step_report(tools, images, *args.runs, work_dir, plots, args.stores)


def compare_sets(
    tools: dict[str, Any],
    image_sets: list[str],
    args: argparse.Namespace,
    work_dir: str,
) -> int:
    """Compare the runs on every image set, one after the other.

    Args:
        tools: Decoded CMake tools configuration.
        image_sets: Image-set labels or folders, as returned by
            :func:`result_store.expand_images`.
        args: Parsed arguments, already checked by :func:`check_args`.
        work_dir: Root for generated artifacts.

    Returns:
        1 if any set failed, :data:`SKIP` if every set was skipped, or 0.

    Side Effects:
        Runs :func:`compare_image_set` for each set and, for several sets,
        prints a verdict per set.

    Raises:
        CompareError: A set, run, or store is invalid or unavailable.
        OSError: Files cannot be accessed.
    """
    codes = [
        compare_image_set(
            tools,
            images,
            *args.runs,
            work_dir,
            args.max_avg_dist,
            limits_of(args),
            not args.no_plots,
            args.image,
            args.stores,
            not args.no_collect,
        )
        for images in image_sets
    ]
    if len(image_sets) > 1:
        print("\n==================== All sets ====================")
        for images, code in zip(image_sets, codes):
            verdict = {0: "PASSED", SKIP: "SKIPPED"}.get(code, "FAILED")
            print(f"{verdict} {images}")
    if any(c not in (0, SKIP) for c in codes):
        return 1
    return SKIP if all(c == SKIP for c in codes) else 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run listing, one-step, or full comparisons.

    Args:
        argv: Optional argument vector excluding the program name. ``None``
            reads arguments from the process command line.

    CLI options:
        ``--tools`` is required. ``--list`` displays configured parameter
        and image sets and exits. Otherwise ``--images`` and run names are
        required: the full workflow and ``compare``/``report`` steps take
        two runs, while ``run`` takes one configuration. Runs are result
        stores (a name in the stores directory or a path) or configurations,
        which are collected first unless ``--no-collect`` is given.
        ``--images`` may name several sets by a label prefix; ``--image``
        and ``--step`` need a single set. ``--image`` selects one image and
        is required for ``run`` and ``compare`` steps. ``--stores`` and
        ``--work-dir`` override the configured directories. The
        ``--max-avg-dist`` and ``--min-*``/``--max-desc-dist`` options
        configure comparison gates; negative values disable gates.
        ``--no-plots`` disables optional plotting.

    Returns:
        Process status: 0 for success, 77 when the work is skipped because
        no GPU is available, or 1 for an operational/comparison failure.

    Raises:
        SystemExit: ``argparse`` uses this for invalid or incomplete command
            lines and for ``--help``.

    Side Effects:
        Loads configuration, collects runs, invokes comparison tools, prints
        messages, and writes outputs according to the selected CLI mode.
    """
    parser = make_parser()
    args = parser.parse_intermixed_args(argv)
    try:
        if args.list:
            print_list(load_tools(args.tools))
            return 0
        check_args(parser, args)
        tools = load_tools(args.tools)
        image_sets = list(dict.fromkeys(rs.expand_images(tools, args.images)))
        if (args.step or args.image) and len(image_sets) != 1:
            parser.error(
                f"--step and --image need a single image set, not "
                f"{', '.join(image_sets)}"
            )
        work_dir = args.work_dir or tools.get("work_dir") or os.getcwd()
        if args.step:
            return run_step(tools, image_sets[0], args, work_dir)
        return compare_sets(tools, image_sets, args, work_dir)
    except CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
