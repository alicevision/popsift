#!/usr/bin/env python3
"""Compare two SIFT runs on every image of a test image set.

A run is either 'vlfeat' (VLFeat's sift CLI) or the name of a parameter set
from Testing/paramsets.json, which is passed to popsift-demo.

For every image, both runs get their own work directory
(<work dir>/<set>/<image>/<run>/). The outputs are sorted, and
popsift-compareSiftFiles compares the first run against the second: it pairs
their keypoints by position and scale (co-located), rates every pair as
agreeing in position only, also in orientation, or also in the descriptor,
and writes colocated.csv, only_a.csv and only_b.csv, plus the descriptor
nearest neighbour of every keypoint in the other run (desc_nn_a.csv,
desc_nn_b.csv). Every command is printed, and each image ends with a
one-line verdict. A report with statistics per image and for the set
(summary.csv, summary.json, report.md) is written to
<work dir>/<set>/report_<a>__vs__<b>/. With numpy and matplotlib installed,
each image and the report also get agreement.png, cdf.png, sorted.png and
descriptor_bins.png, and each image unpaired.png and image_heatmap.png.

Nothing fails on the statistics unless limits are given (--min-recall,
--min-precision, --min-ori-agreement, --min-desc-agreement, --max-desc-dist,
--min-nn-agreement); without them an image only fails if a run crashes, or
exactly one run finds no features.

The paths to the binaries, the parameter sets and the image sets come from
the popsift-testing-config.json file that CMake writes into the build directory.

    popsift_compare.py --tools <build>/popsift-testing-config.json \\
                       --images handcrafted popsift-vlfeat vlfeat

--image limits this to one image. --step does one step of it, which is how
the CTest tests use the script: 'run' runs one run on one image, 'compare'
compares the earlier runs of one image, and 'report' writes the set report
from the images compared so far.

PopSift runs need a GPU; popsift-gpu-probe tells whether there is one. The
exit code is 0 if every image passed, 77 if nothing could be done for lack
of a GPU, and 1 otherwise.

The generated tools JSON has paths for ``popsift_demo``, ``compare_sift_files``,
``gpu_probe``, ``vlfeat_sift``, ``paramsets``, and ``work_dir``, plus an
``image_sets`` mapping from set names to folders. Commands are passed directly
to subprocesses without a shell. Per-image run and comparison artifacts are
stored below the work directory; set reports aggregate only comparisons that
produced pair statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import re

# Runs the configured test binaries, never through a shell.
import subprocess  # nosec B404
import sys
import time
from collections.abc import Iterable
from typing import Any, Literal

import match_stats

_ANALYSIS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"
)

IMAGE_EXTENSIONS = (".pgm", ".ppm")

# Written by CMake into the build directory (Testing/CMakeLists.txt).
TOOLS_FILE = "popsift-testing-config.json"

# The line popsift-compareSiftFiles prints to stderr at the end.
AVG_DIST_RE = re.compile(r"Average best-match descriptor distance:\s*(\S+)")


class CompareError(Exception):
    """A configuration, input, or executable problem blocking comparison.

    Command-line entry points display this exception as an error and return a
    non-zero status. It represents expected operational failures; malformed
    data may also raise the underlying parsing exception.
    """


# --- configuration ------------------------------------------------------------


def load_tools(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load and minimally validate the CMake-generated tools JSON.

    Args:
        path: Path to ``popsift-testing-config.json``.

    Returns:
        The decoded JSON object, including paths and the ``image_sets``
        mapping. Required keys are checked for presence, not for value types
        or whether the referenced files exist.

    Raises:
        CompareError: The file cannot be read or one or more required keys
            are absent.
        json.JSONDecodeError: The file is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as f:
            tools = json.load(f)
    except OSError as e:
        raise CompareError(
            f"cannot read {path}: {e.strerror}. "
            "It is written when CMake configures with "
            "-DPopSift_BUILD_TESTING=ON."
        )
    for key in (
        "popsift_demo",
        "compare_sift_files",
        "vlfeat_sift",
        "paramsets",
        "image_sets",
    ):
        if key not in tools:
            raise CompareError(f"{path} has no '{key}'")
    return tools


def find_tools_file(build_dir: str | os.PathLike[str]) -> str:
    """Locate the generated tools configuration in a build directory.

    Args:
        build_dir: CMake binary directory.

    Returns:
        The joined path to ``popsift-testing-config.json``.

    Raises:
        CompareError: The configuration file does not exist.
    """
    path = os.path.join(build_dir, TOOLS_FILE)
    if not os.path.exists(path):
        raise CompareError(
            f"no {TOOLS_FILE} in {build_dir}. Configure that "
            "build with -DPopSift_BUILD_TESTING=ON first."
        )
    return path


def print_list(tools: dict[str, Any]) -> None:
    """Print configured concrete parameter sets and image sets.

    Abstract parameter sets are omitted; ``vlfeat`` is printed as a built-in
    run name even if its executable is not configured.

    Args:
        tools: Decoded tools configuration with ``paramsets`` and
            ``image_sets`` entries.

    Side Effects:
        Writes the formatted lists to standard output.

    Raises:
        OSError: The parameter-set JSON cannot be read.
        json.JSONDecodeError: The parameter-set file is invalid JSON.
        KeyError: The configuration lacks an expected key.
    """
    paramsets = load_paramsets(tools["paramsets"])
    print("Parameter sets (Testing/paramsets.json):")
    print(f"  {'vlfeat':18} VLFeat's sift CLI")
    for name, entry in sorted(paramsets.items()):
        if not entry.get("abstract"):
            print(f"  {name:18} {entry.get('description', '')}")
    print("Image sets:")
    for name, folder in sorted(tools["image_sets"].items()):
        print(f"  {name:18} {folder}")


def load_paramsets(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Load parameter-set definitions, excluding private entries.

    Args:
        path: Path to ``paramsets.json``.

    Returns:
        Mapping of names not beginning with ``_`` to their JSON definitions.
        Definitions are not otherwise validated here.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: The file is not valid JSON.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {name: entry for name, entry in data.items() if not name.startswith("_")}


def _option_name(arg: str) -> str:
    """Return the option key from a ``--name`` or ``--name=value`` token.

    Args:
        arg: One command-line option token beginning with ``--``.

    Returns:
        The name without leading dashes or any ``=value`` suffix.

    Raises:
        CompareError: ``arg`` does not start with ``--``.
    """
    if not arg.startswith("--"):
        raise CompareError(
            f"parameter sets must use --name or --name=value, not '{arg}'"
        )
    return arg[2:].split("=", 1)[0]


def resolve_paramset(paramsets: dict[str, dict[str, Any]], spec: str) -> list[str]:
    """Resolve a parameter-set name, inherited arguments, and overrides.

    A spec is ``name`` optionally followed by ``@override`` segments.
    Inherited or local arguments with the same option name are replaced by
    the later value while retaining dictionary insertion order. An override
    beginning with ``!`` removes that option; other overrides are emitted as
    ``--name`` or ``--name=value`` tokens.

    Args:
        paramsets: Definitions from :func:`load_paramsets`.
        spec: Set name, optionally with ``@name=value`` or ``@!name``
            overrides.

    Returns:
        Final argument tokens in inherited-then-local-then-override order.

    Raises:
        CompareError: The set is absent or abstract, an inherited base does
            not exist, inheritance cycles, or an argument is not a ``--``
            option.
        KeyError: A definition lacks a required field or has an unexpected
            shape.
    """
    name, *overrides = spec.split("@")
    if name not in paramsets or paramsets[name].get("abstract"):
        known = ", ".join(
            sorted(n for n, e in paramsets.items() if not e.get("abstract"))
        )
        raise CompareError(
            f"unknown parameter set '{name}'. Known sets: vlfeat, {known}"
        )

    def collect(n: str, seen: frozenset[str]) -> dict[str, str]:
        """Resolve a set and its ancestors, detecting inheritance cycles."""
        if n in seen:
            raise CompareError(f"parameter set '{n}' inherits from itself")
        entry = paramsets.get(n)
        if entry is None:
            raise CompareError(f"parameter set base '{n}' does not exist")
        options = collect(entry["base"], seen | {n}) if "base" in entry else {}
        for arg in entry.get("args", []):
            options[_option_name(arg)] = arg
        return options

    options = collect(name, frozenset())
    for o in overrides:
        if o.startswith("!"):
            options.pop(o[1:], None)
        else:
            options[_option_name("--" + o)] = "--" + o
    return list(options.values())


def resolve_images(tools: dict[str, Any], name_or_dir: str) -> tuple[str, str]:
    """Resolve an image-set name or folder to a display name and path.

    Configured names take precedence over filesystem paths. A direct folder
    is accepted; its subfolders are not searched by this function.

    Args:
        tools: Tools configuration containing ``image_sets``.
        name_or_dir: Configured set name or existing directory path.

    Returns:
        ``(name, folder)``. A configured name returns its configured path; a
        folder returns its basename after normalization.

    Raises:
        CompareError: The value is neither a configured set nor a directory.
    """
    sets = tools["image_sets"]
    if name_or_dir in sets:
        return name_or_dir, sets[name_or_dir]
    if os.path.isdir(name_or_dir):
        return os.path.basename(os.path.normpath(name_or_dir)), name_or_dir
    known = ", ".join(sorted(sets)) or "none"
    raise CompareError(
        f"'{name_or_dir}' is neither a configured image set "
        f"nor a folder. Configured sets: {known}. Others come "
        "from the folders below PopSift_TESTDATA_DIR, see "
        "Testing/datasets/README.md."
    )


def find_images(folder: str | os.PathLike[str]) -> list[str]:
    """List supported image files directly inside a folder.

    Matching is case-insensitive on the ``.pgm`` and ``.ppm`` extensions.
    Subdirectories are excluded and results are sorted lexicographically.

    Args:
        folder: Directory to inspect.

    Returns:
        Sorted file paths. An empty directory or one containing only
        unsupported files returns an empty list.

    Raises:
        OSError: The directory cannot be listed or a candidate cannot be
            inspected.
    """
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(folder, f))
    )


EXPECTATIONS_FILE = "expectations.json"


def load_expectations(folder: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Load per-image expectations from an image-set folder.

    The optional file has an ``images`` object keyed by image paths relative
    to the set folder. An entry may set ``allow_empty`` to true when both runs
    are permitted to produce zero features. Keys are normalized with
    ``os.path.normpath``.

    Args:
        folder: Image-set directory.

    Returns:
        Mapping from normalized relative image path to its expectation
        object. Returns an empty mapping when the file is absent.

    Raises:
        CompareError: The file cannot be read or decoded as JSON.
    """
    path = os.path.join(folder, EXPECTATIONS_FILE)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise CompareError(f"cannot read {path}: {e}")
    images = data.get("images", {})
    return {os.path.normpath(k): v for k, v in images.items()}


def safe_name(text: str) -> str:
    """Replace characters unsafe for generated path components with ``_``.

    ASCII letters, digits, dot, underscore, equals, plus, and hyphen are
    preserved. Each other character is replaced independently.

    Args:
        text: Name to sanitize.

    Returns:
        Sanitized string of the same length.
    """
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", text)


# --- images -------------------------------------------------------------------


def _read_pnm(path: str | os.PathLike[str]) -> tuple[str, int, int, int, list[int]]:
    """Read an ASCII or binary PGM/PPM image (PNM P2/P3/P5/P6).

    Args:
        path: PNM image file.

    Returns:
        Tuple ``(magic, width, height, maxval, samples)``. ``magic`` is one
        of ``P2``, ``P3``, ``P5``, or ``P6``; samples are row-major integer
        channel values, with one channel for PGM and three for PPM.

    Raises:
        OSError: The file cannot be read.
        CompareError: The header is truncated, the magic is unsupported, or
            fewer samples than the declared dimensions require are present.
        ValueError: A numeric header or ASCII sample token is invalid.
    """
    with open(path, "rb") as f:
        raw = f.read()
    tokens = []
    pos = 0
    while len(tokens) < 4:
        while pos < len(raw) and raw[pos : pos + 1].isspace():
            pos += 1
        if raw[pos : pos + 1] == b"#":
            while pos < len(raw) and raw[pos : pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while (
            pos < len(raw)
            and not raw[pos : pos + 1].isspace()
            and raw[pos : pos + 1] != b"#"
        ):
            pos += 1
        if start == pos:
            raise CompareError(f"{path}: truncated PNM header")
        tokens.append(raw[start:pos])
    magic = tokens[0].decode("ascii", "replace")
    if magic not in ("P2", "P3", "P5", "P6"):
        raise CompareError(f"{path}: not a PGM or PPM file ({magic})")
    width, height, maxval = (int(t) for t in tokens[1:])
    channels = 3 if magic in ("P3", "P6") else 1
    count = width * height * channels
    if magic in ("P5", "P6"):
        pos += 1  # the single whitespace after maxval
        if maxval < 256:
            data = list(raw[pos : pos + count])
        else:
            b = raw[pos : pos + 2 * count]
            data = [(b[i] << 8) | b[i + 1] for i in range(0, len(b), 2)]
    else:
        data = [int(t) for t in raw[pos:].split()[:count]]
    if len(data) != count:
        raise CompareError(f"{path}: expected {count} samples, found {len(data)}")
    return magic, width, height, maxval, data


def to_gray_pgm(src: str | os.PathLike[str], dest: str | os.PathLike[str]) -> None:
    """Writes src as an 8-bit binary PGM, the only input VLFeat's CLI reads.

    Colour is converted to Rec. 709 luma of the gamma-encoded values, rounded
    to the nearest integer. That is what ImageMagick 6's 'convert in.ppm
    out.pgm' does, which the old bash driver used, so results stay comparable.
    Both runs of a comparison always get the same converted file. If the
    grayscale sample values are rescaled only when the declared maximum is
    not 255. The destination is replaced after the temporary file is
    completely written.

    Args:
        src: PGM or PPM source image, in any supported P2/P3/P5/P6 encoding.
        dest: Destination path for the 8-bit binary P5 image.

    Side Effects:
        Writes a temporary sibling file and replaces ``dest`` with the
        converted image.

    Raises:
        OSError: The input cannot be read or the destination cannot be
            written.
        CompareError: The source is not a supported PGM/PPM or has invalid
            sample data.
        ValueError: A numeric PNM field is invalid or a sample cannot be
            represented as a byte.
    """
    magic, width, height, maxval, data = _read_pnm(src)
    if magic in ("P3", "P6"):
        r, g, b = data[0::3], data[1::3], data[2::3]
        data = [
            int(0.212656 * x + 0.715158 * y + 0.072186 * z + 0.5)
            for x, y, z in zip(r, g, b)
        ]
    if maxval != 255:
        data = [(v * 255 + maxval // 2) // maxval for v in data]
    tmp = f"{dest}.{os.getpid()}.tmp"  # runs of one image may convert at once
    with open(tmp, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(bytes(data))
    os.replace(tmp, dest)


def input_path(src: str, image_dir: str | os.PathLike[str]) -> str:
    """Choose the source PGM or converted PGM path for a run.

    A ``.pgm`` file is reused only when its first 64 bytes identify a binary
    P5 image with maxval 255. Other formats, including ASCII PGM and all PPM
    files, use ``input.pgm`` in ``image_dir``.

    Args:
        src: Source image path.
        image_dir: Per-image work directory for the converted input.

    Returns:
        ``src`` when it is a recognized 8-bit binary PGM; otherwise the path
        to ``image_dir/input.pgm``.

    Raises:
        OSError: A candidate PGM cannot be opened for inspection.
    """
    if src.lower().endswith(".pgm"):
        with open(src, "rb") as f:
            head = f.read(64)
        # P5 with maxval 255 is used as it is.
        fields = re.sub(rb"#[^\n]*\n", b" ", head).split()
        if len(fields) >= 4 and fields[0] == b"P5" and fields[3] == b"255":
            return src
    return os.path.join(image_dir, "input.pgm")


def prepare_input(src: str, image_dir: str | os.PathLike[str]) -> str:
    """Return a run-ready PGM, converting the source when necessary.

    A converted image is reused if it exists and is at least as new as the
    source. Otherwise it is regenerated.

    Args:
        src: Source PGM or PPM path.
        image_dir: Per-image work directory.

    Returns:
        Path to the original PGM or the converted ``input.pgm``.

    Raises:
        OSError: A source, cached destination, or output cannot be accessed.
        CompareError: The source PNM is malformed or unsupported.
    """
    dest = input_path(src, image_dir)
    if dest != src and (
        not os.path.exists(dest) or os.path.getmtime(dest) < os.path.getmtime(src)
    ):
        print(f"-- Converting {os.path.basename(src)} to an 8-bit PGM", flush=True)
        to_gray_pgm(src, dest)
    return dest


# --- running ------------------------------------------------------------------


def run_command(
    cmd: list[str],
    cwd: str | os.PathLike[str],
    log_path: str | os.PathLike[str],
) -> tuple[int, str, float]:
    """Execute a command without a shell and save combined output.

    Args:
        cmd: Executable and its argument tokens. Must not be empty.
        cwd: Working directory for the child process.
        log_path: Destination for combined stdout and stderr.

    Returns:
        ``(return_code, decoded_output, elapsed_seconds)``. Output is decoded
        as UTF-8 with replacement for invalid bytes.

    Side Effects:
        Prints the command and writes its output to ``log_path``.

    Raises:
        CompareError: The executable cannot be started.
        OSError: The log file cannot be written.
        IndexError: ``cmd`` is empty; subprocess creation requires an
            executable token.
    """
    print("   " + " ".join(_quote(c) for c in cmd), flush=True)
    start = time.monotonic()
    try:
        # cmd is a binary from popsift-testing-config.json with arguments
        # built here, run without a shell.
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,  # nosec B603
            stderr=subprocess.STDOUT,
            check=False,
        )
    except OSError as e:
        raise CompareError(f"cannot run {cmd[0]}: {e.strerror}")
    seconds = time.monotonic() - start
    output = proc.stdout.decode("utf-8", "replace")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(output)
    return proc.returncode, output, seconds


def _quote(text: str) -> str:
    """Wrap a command token in double quotes for readable console output.

    This is display-only; it is not shell escaping and is never used to
    construct the executed command.

    Args:
        text: Argument token.

    Returns:
        Quoted text if it contains a space or is empty; otherwise unchanged.
    """
    return f'"{text}"' if (" " in text or text == "") else text


def sort_features(src: str | os.PathLike[str], dest: str | os.PathLike[str]) -> int:
    """Sort nonblank feature records by their first whitespace-separated field.

    Blank lines are discarded. Rows whose first field is not a number sort
    before valid rows, ordered by their original full line; valid rows sort
    by numeric first field and then by full line. Rows are not otherwise
    validated.

    Args:
        src: Text feature file.
        dest: Destination for the sorted, nonblank lines.

    Returns:
        Number of nonblank lines written.

    Side Effects:
        Creates or overwrites ``dest``.

    Raises:
        OSError: The source cannot be read or destination cannot be written.
    """
    with open(src, encoding="utf-8", errors="replace") as f:
        lines = [line for line in f if line.strip()]

    def key(line: str) -> tuple[float, str]:
        """Return the numeric-x sort key, placing malformed rows first."""
        try:
            return (float(line.split()[0]), line)
        except ValueError:
            return (float("-inf"), line)

    lines.sort(key=key)
    with open(dest, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return len(lines)


class RunResult:
    """Paths and measurements for one successful feature-extraction run.

    Attributes:
        spec: Parameter-set name or ``"vlfeat"``.
        features: Path to the sorted feature file used by comparisons.
        count: Number of nonblank feature records.
        seconds: Run duration in seconds, or ``None`` for a loaded prior run
            whose elapsed time was not recorded.
        workdir: Directory containing the run outputs and log.
    """

    def __init__(
        self,
        spec: str,
        features: str,
        count: int,
        seconds: float | None,
        workdir: str,
    ) -> None:
        """Store the successful run's files, count, timing, and identity.

        Args:
            spec: Parameter-set name or ``"vlfeat"``.
            features: Sorted feature-file path.
            count: Number of nonblank feature records.
            seconds: Elapsed run time, or ``None`` for a loaded prior run.
            workdir: Directory containing the run artifacts.
        """
        self.spec = spec
        self.features = features  # sorted feature file
        self.count = count  # number of features
        self.seconds = seconds
        self.workdir = workdir


SORTED_FEATURES = "features-sorted.txt"
SKIPPED_MARKER = "skipped.txt"


def run_dir(image_dir: str | os.PathLike[str], spec: str) -> str:
    """Return the sanitized per-run directory below an image directory.

    Args:
        image_dir: Per-image work directory.
        spec: Parameter-set or reference-run name.

    Returns:
        ``image_dir/safe_name(spec)``.
    """
    return os.path.join(image_dir, safe_name(spec))


def load_run(spec: str, image_dir: str | os.PathLike[str]) -> RunResult | None:
    """Load metadata for a completed run already present on disk.

    The run is considered available when its sorted feature file exists.
    Feature count is recomputed from its nonblank lines; the duration is
    unknown and therefore ``None``.

    Args:
        spec: Run name.
        image_dir: Per-image work directory.

    Returns:
        A :class:`RunResult`, or ``None`` when the sorted feature file is
        absent.

    Raises:
        OSError: The feature file exists but cannot be read.
    """
    workdir = run_dir(image_dir, spec)
    path = os.path.join(workdir, SORTED_FEATURES)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        count = sum(1 for line in f if line.strip())
    return RunResult(spec, path, count, None, workdir)


class Runner:
    """Run configured feature extractors and compare their output.

    A runner caches run results by ``(spec, pgm)`` and caches the GPU probe
    result for its lifetime. Each invocation writes under the per-image
    directory passed to :meth:`run` or :meth:`compare`.

    Args:
        tools: Decoded CMake tools configuration. It must include paths for
            each executable used and a ``paramsets`` path.

    Attributes:
        tools: The executable and data configuration.
        paramsets: Loaded parameter-set definitions.
    """

    def __init__(self, tools: dict[str, Any]) -> None:
        """Initialize the configured runner and empty result caches.

        Args:
            tools: Decoded CMake tools configuration. It must include the
                parameter-set path; executable paths are validated by
                :meth:`check`.
        """
        self.tools = tools
        self.paramsets = load_paramsets(tools["paramsets"])
        self._cache = {}
        self._gpu = None

    def check(self, specs: Iterable[str], compare: bool = True) -> None:
        """Validate all executable paths needed by the requested operations.

        For each non-VLFeat spec, also validates the parameter-set name and
        requires both the PopSift demo and GPU probe. When ``compare`` is
        true, the comparison executable is required even if ``specs`` is
        empty.

        Args:
            specs: Run names to validate.
            compare: Whether comparison executable availability is required.

        Raises:
            CompareError: A run name is invalid or a required executable
                does not exist. The exception includes a suggested CMake
                build target.
        """
        needed = {"compare_sift_files"} if compare else set()
        for spec in specs:
            if spec == "vlfeat":
                needed.add("vlfeat_sift")
            else:
                resolve_paramset(self.paramsets, spec)
                needed.update(("popsift_demo", "gpu_probe"))
        hints = {
            "vlfeat_sift": "cmake --build <build> --target vlfeat_sift",
            "popsift_demo": "cmake --build <build> --target popsift-demo",
            "gpu_probe": "cmake --build <build> --target popsift-gpu-probe",
            "compare_sift_files": "cmake --build <build> --target popsift-compareSiftFiles",
        }
        for key in sorted(needed):
            path = self.tools.get(key, "")
            if not os.path.isfile(path):
                raise CompareError(
                    f"{path or key} does not exist. Build it with: {hints[key]}"
                )

    def gpu_available(self) -> tuple[bool, str]:
        """Run and cache the GPU probe result.

        Returns:
            ``(True, message)`` for exit code 0; ``(False, message)`` for the
            probe's skip exit code 77. The message is stripped of surrounding
            whitespace.

        Raises:
            CompareError: The probe cannot start or exits with a code other
                than 0 or 77.
        """
        if self._gpu is None:
            try:
                proc = subprocess.run(
                    [self.tools["gpu_probe"]],  # nosec B603
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            except OSError as e:
                raise CompareError(
                    f"cannot run {self.tools['gpu_probe']}: {e.strerror}"
                )
            message = proc.stdout.decode("utf-8", "replace").strip()
            if proc.returncode not in (0, SKIP):
                raise CompareError(
                    f"popsift-gpu-probe failed with exit code "
                    f"{proc.returncode}: {message}"
                )
            self._gpu = (proc.returncode == 0, message)
        return self._gpu

    def run(
        self,
        spec: str,
        pgm: str,
        image_dir: str,
    ) -> RunResult | None | Literal[77]:
        """Run a feature extractor on one ready-to-use PGM image.

        PopSift specs are skipped with :data:`SKIP` when the GPU probe says no
        usable GPU is available. VLFeat runs do not require a GPU. Before
        running, previous sorted-output and skip-marker files are removed so
        stale outputs cannot be treated as new results.

        Args:
            spec: ``"vlfeat"`` or a concrete parameter-set name.
            pgm: Input image path, expected to be 8-bit binary PGM.
            image_dir: Per-image directory in which run outputs are stored.

        Returns:
            :class:`RunResult` on success; ``None`` if the executable fails
            or produces no feature file; :data:`SKIP` if a PopSift run has no
            usable GPU. Results are cached for repeated ``(spec, pgm)`` calls
            on this runner.

        Side Effects:
            Creates the run directory, writes or removes run artifacts,
            prints progress, and starts the configured executable.

        Raises:
            CompareError: The GPU probe or run executable cannot be started.
            OSError: Work files cannot be created, removed, or written.
        """
        cache_key = (spec, pgm)
        if cache_key in self._cache:
            return self._cache[cache_key]
        workdir = run_dir(image_dir, spec)
        os.makedirs(workdir, exist_ok=True)
        # Nothing of an earlier run may be mistaken for this one's result.
        for name in (SORTED_FEATURES, SKIPPED_MARKER):
            if os.path.exists(os.path.join(workdir, name)):
                os.remove(os.path.join(workdir, name))
        print(f"-- {spec}", flush=True)
        if spec != "vlfeat":
            usable, message = self.gpu_available()
            if not usable:
                print(f"   skipped: {message}", flush=True)
                with open(
                    os.path.join(workdir, SKIPPED_MARKER), "w", encoding="utf-8"
                ) as f:
                    f.write(message + "\n")
                self._cache[cache_key] = SKIP
                return SKIP
        if spec == "vlfeat":
            raw = os.path.join(workdir, "vlfeat.sift")
            cmd = [self.tools["vlfeat_sift"], "--verbose", f"--output={raw}", pgm]
        else:
            raw = os.path.join(workdir, "output-features.txt")
            cmd = (
                [self.tools["popsift_demo"]]
                + resolve_paramset(self.paramsets, spec)
                + ["-i", pgm]
            )
        if os.path.exists(raw):
            os.remove(raw)
        code, output, seconds = run_command(
            cmd, workdir, os.path.join(workdir, "log.txt")
        )
        if code != 0 or not os.path.exists(raw):
            tail = "\n".join(output.splitlines()[-15:])
            result = None
            print(
                f"   failed with exit code {code}"
                + ("" if os.path.exists(raw) else ", no feature file")
                + (":\n" + tail if tail else ""),
                flush=True,
            )
        else:
            sorted_path = os.path.join(workdir, SORTED_FEATURES)
            count = sort_features(raw, sorted_path)
            print(f"   {count} features in {seconds:.2f}s", flush=True)
            result = RunResult(spec, sorted_path, count, seconds, workdir)
        self._cache[cache_key] = result
        return result

    def compare(
        self,
        a: RunResult,
        b: RunResult,
        image_dir: str,
        max_avg_dist: float,
        allow_empty: bool = False,
    ) -> CompareResult:
        """Compare two completed runs using ``popsift-compareSiftFiles``.

        The pair directory is cleared of known pair CSVs before the
        comparison. ``allow_empty`` is forwarded to the comparison tool;
        it permits both inputs to contain no features.

        Args:
            a: First run, treated as run A in all reported metrics.
            b: Second run, treated as run B.
            image_dir: Per-image work directory for comparison outputs.
            max_avg_dist: Descriptor-distance threshold forwarded to the
                comparison executable. A negative value disables the gate.
            allow_empty: Permit both runs to have zero features.

        Returns:
            :class:`CompareResult` with the process status, optional parsed
            average descriptor distance, output directory, and optional
            per-image statistics. Statistics are ``None`` if
            ``colocated.csv`` was not produced.

        Side Effects:
            Creates/clears the pair directory, writes comparison outputs and
            logs, and prints command output lines beginning with ``FAIL``.

        Raises:
            CompareError: The comparison executable cannot be started.
            OSError: The output directory or log cannot be written.
            OSError: Pair statistics exist but their CSV files cannot be
                read.
        """
        outdir = clear_compare_dir(image_dir, a.spec, b.spec)
        print(f"-- compare {a.spec} against {b.spec}", flush=True)
        cmd = (
            [
                self.tools["compare_sift_files"],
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
            + [a.features, b.features]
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

# Exit code of a step that could not run for lack of a GPU. CTest reports
# such tests as skipped (SKIP_RETURN_CODE).
SKIP = 77


class ImageSet:
    """Resolved image-set paths, expectations, and per-image directories.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured set name or direct directory path.
        work_dir: Root directory for generated artifacts.

    Attributes:
        name: Display name returned by :func:`resolve_images`.
        folder: Resolved image-set directory.
        dir: Sanitized image-set work directory under ``work_dir``.
        expectations: Per-image expectations loaded from that set.
    """

    def __init__(self, tools: dict[str, Any], images: str, work_dir: str) -> None:
        """Resolve the selected image set and its output directory.

        Args:
            tools: Decoded tools configuration containing ``image_sets``.
            images: Configured image-set name or existing folder.
            work_dir: Root directory for generated artifacts.

        Raises:
            CompareError: ``images`` is neither a configured set nor a folder.
        """
        self.name, self.folder = resolve_images(tools, images)
        self.dir = os.path.join(work_dir, safe_name(self.name.replace("/", "_")))
        self.expectations = load_expectations(self.folder)

    def files(self) -> list[str]:
        """Return sorted supported images or fail when the set is empty.

        Returns:
            Direct-child PGM and PPM paths in the set folder.

        Raises:
            CompareError: The folder contains no supported images.
            OSError: The folder cannot be listed.
        """
        files = find_images(self.folder)
        if not files:
            raise CompareError(f"no .pgm/.ppm images in {self.folder}")
        return files

    def find(self, key: str) -> str:
        """Find exactly one image by relative path or filename.

        The key may be the relative path with extension, relative path
        without extension, or basename without extension. Matching is exact
        and case-sensitive.

        Args:
            key: Relative path or image name.

        Returns:
            Absolute or folder-joined path of the unique matching image.

        Raises:
            CompareError: No image or more than one image matches.
            CompareError: The image set contains no supported images.
        """
        files = self.files()
        found = [
            f
            for f in files
            if key
            in (
                self.rel(f),
                os.path.splitext(self.rel(f))[0],
                os.path.splitext(os.path.basename(f))[0],
            )
        ]
        if len(found) != 1:
            what = "no image" if not found else "several images"
            raise CompareError(f"{what} named '{key}' in {self.folder}")
        return found[0]

    def rel(self, src: str) -> str:
        """Return ``src`` relative to this set's folder.

        Args:
            src: Image path under :attr:`folder`.

        Returns:
            Relative path string.
        """
        return os.path.relpath(src, self.folder)

    def image_dir(self, src: str) -> str:
        """Return the work directory named for one image's relative path.

        Args:
            src: Image path under :attr:`folder`.

        Returns:
            Path below :attr:`dir`; the image extension is removed and
            unsafe characters are replaced.
        """
        return os.path.join(self.dir, safe_name(os.path.splitext(self.rel(src))[0]))

    def allow_empty(self, src: str) -> bool:
        """Return whether expectations permit this image to have no features.

        Args:
            src: Image path under :attr:`folder`.

        Returns:
            Truth value of its normalized relative path's ``allow_empty``
            expectation. Missing entries and values evaluate to ``False``.
        """
        expect = self.expectations.get(os.path.normpath(self.rel(src)), {})
        return bool(expect.get("allow_empty"))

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
    runner: Runner,
    imgset: ImageSet,
    src: str,
    a: RunResult,
    b: RunResult,
    max_avg_dist: float,
    limits: dict[str, float],
    plotting: Any | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Compare two completed runs for one image and print its verdict.

    A limit failure or a failed comparison executable makes ``passed`` false.
    Statistics and an entry are produced only when the comparison tool
    generated ``colocated.csv``. Optional plots are rendered only when a
    plotting module is supplied.

    Args:
        runner: Runner used to invoke the comparison executable.
        imgset: Resolved image-set context.
        src: Source image path.
        a: Successful run A result.
        b: Successful run B result.
        max_avg_dist: Descriptor-distance gate forwarded to the comparison
            executable; negative disables it.
        limits: Keyword arguments accepted by :func:`match_stats.check_limits`.
        plotting: Optional ``sift_plots`` module, or ``None`` to skip plots.

    Returns:
        ``(entry, passed)``. ``entry`` is ``None`` without statistics;
        otherwise it has ``name``, ``input``, ``pair_dir``, and ``stats``.

    Side Effects:
        Runs the comparison, prints the verdict and any violated limits, and
        optionally writes plots.

    Raises:
        CompareError: The comparison executable cannot be started.
        OSError: Comparison or plot artifacts cannot be read or written.
        KeyError: The statistics or plotting module lacks expected fields
            or functions.
    """
    rel = imgset.rel(src)
    image_dir = imgset.image_dir(src)
    pgm = input_path(src, image_dir)
    res = runner.compare(a, b, image_dir, max_avg_dist, imgset.allow_empty(src))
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
                label_a=a.spec,
                label_b=b.spec,
            )
            title = f"{rel}: a = {a.spec}, b = {b.spec}"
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
    detail = (
        match_stats.one_line(res.stats)
        if res.stats
        else f"{a.count} vs {b.count} features"
    )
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
) -> None:
    """Aggregate reported images, optionally plot, and write the set report.

    Args:
        imgset: Resolved image-set context.
        run_a: First run name.
        run_b: Second run name.
        reported: Non-empty image entries, each containing ``name``,
            ``input``, ``pair_dir``, and per-image ``stats``.
        plotting: Optional plotting helper module; ``None`` disables plots.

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
    match_stats.write_report(report_dir, run_a, run_b, imgset.name, reported, total)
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
) -> int:
    """Run and compare two specs over an image set, then report the set.

    Each image is attempted independently. Failed images are accumulated;
    unavailable-GPU images are skipped. A set report is written if at least
    one image produced statistics.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set name or direct image directory.
        run_a: First run name.
        run_b: Second run name.
        work_dir: Root for image and report artifacts.
        max_avg_dist: Descriptor-distance threshold forwarded to the compare
            executable; negative disables it.
        limits: Optional mapping of keyword thresholds for
            :func:`match_stats.check_limits`.
        plots: Whether to attempt optional plots.
        only: Optional image key. When supplied, only its unique match is run.

    Returns:
        Exit status 1 if any processed image failed, :data:`SKIP` if all
        images were skipped for lack of a GPU, or 0 otherwise (including
        partial skips when at least one image was processed).

    Side Effects:
        Runs configured binaries, prints progress and a summary, and writes
        per-image and set-level artifacts under ``work_dir``.

    Raises:
        CompareError: The image set, run configuration, required executable,
            or selected image is invalid or unavailable.
        OSError: Input or output files cannot be accessed.
    """
    imgset = ImageSet(tools, images, work_dir)
    runner = Runner(tools)
    runner.check([run_a, run_b])
    files = [imgset.find(only)] if only else imgset.files()
    print(
        f"Comparing {run_a} against {run_b} on {len(files)} image(s) "
        f"of '{imgset.name}' in {imgset.folder}"
    )
    print(f"Work directory: {imgset.dir}")
    limits = limits or {}
    plotting = plotting_or_note(plots)

    failed = []
    skipped = []
    reported = []
    for index, src in enumerate(files, 1):
        rel = imgset.rel(src)
        print(
            f"\n==================== [{index}/{len(files)}] {rel} ====================",
            flush=True,
        )
        image_dir = imgset.image_dir(src)
        os.makedirs(image_dir, exist_ok=True)
        try:
            pgm = prepare_input(src, image_dir)
        except CompareError as e:
            print(f"FAILED {rel}: {e}")
            failed.append(rel)
            continue
        a = runner.run(run_a, pgm, image_dir)
        b = runner.run(run_b, pgm, image_dir)
        if a is SKIP or b is SKIP:
            print(f"SKIPPED {rel}: no usable GPU")
            skipped.append(rel)
            continue
        if a is None or b is None:
            print(f"FAILED {rel}: a run did not produce features (see {image_dir})")
            failed.append(rel)
            continue
        if isinstance(a, RunResult) and isinstance(b, RunResult):
            entry, passed = compare_image(
                runner, imgset, src, a, b, max_avg_dist, limits, plotting
            )
        else:
            continue
        if entry is not None:
            reported.append(entry)
        if not passed:
            failed.append(rel)

    print("\n==================== Summary ====================")
    if reported:
        write_set_report(imgset, run_a, run_b, reported, plotting)
    done = len(files) - len(skipped)
    if done:
        print(
            f"{done - len(failed)} of {done} image(s) passed"
            + (f", {len(skipped)} skipped for lack of a GPU" if skipped else "")
        )
    else:
        print(f"All {len(skipped)} image(s) skipped for lack of a GPU")
    for rel in failed:
        print(f"  failed: {rel}")
    if failed:
        print(f"Details are in the per-image folders under {imgset.dir}")
        return 1
    return SKIP if skipped and not done else 0


# --- single steps, one CTest test each ----------------------------------------


def step_run(
    tools: dict[str, Any],
    images: str,
    key: str,
    spec: str,
    work_dir: str,
) -> int:
    """Execute one run step for a selected image.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set name or direct image directory.
        key: Unique image key accepted by :meth:`ImageSet.find`.
        spec: ``"vlfeat"`` or a concrete parameter-set name.
        work_dir: Root for generated artifacts.

    Returns:
        0 on success, 1 if the run fails, or :data:`SKIP` when a PopSift
        run cannot use a GPU.

    Side Effects:
        Prepares the input, invokes the run executable, and prints its status.

    Raises:
        CompareError: The image, run spec, or required executable is invalid.
        OSError: Image or run artifacts cannot be accessed.
    """
    imgset = ImageSet(tools, images, work_dir)
    runner = Runner(tools)
    runner.check([spec], compare=False)
    src = imgset.find(key)
    rel = imgset.rel(src)
    image_dir = imgset.image_dir(src)
    os.makedirs(image_dir, exist_ok=True)
    print(f"Running {spec} on {rel} of '{imgset.name}'")
    print(f"Work directory: {run_dir(image_dir, spec)}")
    result = runner.run(spec, prepare_input(src, image_dir), image_dir)
    if isinstance(result, RunResult):
        print(
            f"PASSED {spec} on {rel}: {result.count} features in {result.seconds:.2f}s"
        )
        return 0
    if result is SKIP:
        print(f"SKIPPED {spec} on {rel}: no usable GPU")
        return SKIP
    print(
        f"FAILED {spec} on {rel}: no features written, see "
        f"{os.path.join(run_dir(image_dir, spec), 'log.txt')}"
    )
    return 1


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
) -> int:
    """Compare two previously completed runs for one selected image.

    This step does not rerun feature extraction. It requires the sorted
    feature files left by the two earlier run steps; a skip marker for either
    run returns :data:`SKIP`.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set name or direct image directory.
        key: Unique image key accepted by :meth:`ImageSet.find`.
        run_a: First prior run name.
        run_b: Second prior run name.
        work_dir: Root for generated artifacts.
        max_avg_dist: Descriptor-distance threshold forwarded to the compare
            executable; negative disables it.
        limits: Thresholds passed to :func:`match_stats.check_limits`.
        plots: Whether to attempt optional plots.

    Returns:
        0 when comparison passes, 1 when it fails or a prior run is missing,
        or :data:`SKIP` when a prior run was marked skipped.

    Side Effects:
        Clears old pair CSVs, invokes the comparison executable, prints the
        verdict, and writes outputs.

    Raises:
        CompareError: The image or comparison executable is unavailable.
        OSError: Prior run files or comparison artifacts cannot be accessed.
    """
    imgset = ImageSet(tools, images, work_dir)
    runner = Runner(tools)
    runner.check([], compare=True)
    src = imgset.find(key)
    rel = imgset.rel(src)
    image_dir = imgset.image_dir(src)
    print(f"Comparing {run_a} against {run_b} on {rel} of '{imgset.name}'")
    clear_compare_dir(image_dir, run_a, run_b)
    runs = []
    for spec in (run_a, run_b):
        run = load_run(spec, image_dir)
        if run is None:
            workdir = run_dir(image_dir, spec)
            if os.path.exists(os.path.join(workdir, SKIPPED_MARKER)):
                print(f"SKIPPED {rel}: the {spec} run was skipped for lack of a GPU")
                return SKIP
            print(
                f"FAILED {rel}: the {spec} run left no features in "
                f"{workdir}; it failed or did not run"
            )
            return 1
        runs.append(run)
    _, passed = compare_image(
        runner,
        imgset,
        src,
        runs[0],
        runs[1],
        max_avg_dist,
        limits,
        plotting_or_note(plots),
    )
    return 0 if passed else 1


def step_report(
    tools: dict[str, Any],
    images: str,
    run_a: str,
    run_b: str,
    work_dir: str,
    plots: bool,
) -> int:
    """Write a report from pair comparisons already present on disk.

    No run or comparison is started. Only images with an existing
    ``colocated.csv`` are included. Missing images are reported but do not
    independently cause failure.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured image-set name or direct image directory.
        run_a: First run name used to form comparison paths.
        run_b: Second run name used to form comparison paths.
        work_dir: Root for generated artifacts.
        plots: Whether to attempt optional plots.

    Returns:
        0 when a report is written, or :data:`SKIP` when the set has no
        images or no image has a completed comparison.

    Side Effects:
        Reads existing pair CSVs, prints missing comparisons, and writes the
        set report and optional plots.

    Raises:
        CompareError: The image-set name cannot be resolved.
        OSError: Files cannot be read or report artifacts cannot be written.
    """
    imgset = ImageSet(tools, images, work_dir)
    files = find_images(imgset.folder)
    if not files:
        # The images were removed after configure.
        print(f"SKIPPED: no images in {imgset.folder}")
        return SKIP
    reported = []
    missing = []
    for src in files:
        image_dir = imgset.image_dir(src)
        pair_dir = compare_dir(image_dir, run_a, run_b)
        if not os.path.exists(os.path.join(pair_dir, "colocated.csv")):
            missing.append(imgset.rel(src))
            continue
        reported.append(
            {
                "name": imgset.rel(src),
                "input": input_path(src, image_dir),
                "pair_dir": pair_dir,
                "stats": match_stats.image_stats(pair_dir),
            }
        )
    print(
        f"Report of {run_a} against {run_b} on '{imgset.name}': "
        f"{len(reported)} compared image(s)"
    )
    for rel in missing:
        print(f"  not compared: {rel}")
    if not reported:
        print("SKIPPED: no image of the set was compared")
        return SKIP
    write_set_report(imgset, run_a, run_b, reported, plotting_or_note(plots))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run listing, one-step, or full comparisons.

    Args:
        argv: Optional argument vector excluding the program name. ``None``
            reads arguments from the process command line.

    CLI options:
        ``--tools`` is required. ``--list`` displays configured parameter
        and image sets and exits. Otherwise ``--images`` and run names are
        required: the full workflow and ``compare``/``report`` steps take
        two run names, while ``run`` takes one. ``--image`` selects one
        image and is required for ``run`` and ``compare`` steps.
        ``--work-dir`` overrides the configured work directory. The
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
        Loads configuration, invokes run/comparison tools, prints messages,
        and writes outputs according to the selected CLI mode.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Runs are 'vlfeat' or a parameter set from Testing/paramsets.json, "
        "optionally with overrides such as loop@gauss-mode=vlfeat.",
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
        "oxford/boat) or a folder of .pgm/.ppm files",
    )
    parser.add_argument(
        "--image",
        help="only this image of the set: its path in the "
        "set, with or without extension",
    )
    parser.add_argument(
        "--step",
        choices=("run", "compare", "report"),
        help="do one step only: 'run' one run on --image, "
        "'compare' the earlier runs a and b of --image, "
        "or 'report' on the compared images of the set. "
        "Default: all of them",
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
    args = parser.parse_args(argv)

    if args.list:
        try:
            print_list(load_tools(args.tools))
        except CompareError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0
    if not args.images:
        parser.error("--images is required (or use --list)")
    wanted = 1 if args.step == "run" else 2
    if len(args.runs) != wanted:
        parser.error(f"expected {wanted} run(s), got {len(args.runs)}")
    if args.step in ("run", "compare") and not args.image:
        parser.error(f"--step {args.step} needs --image")

    try:
        tools = load_tools(args.tools)
        work_dir = args.work_dir or tools.get("work_dir") or os.getcwd()
        limits = {
            "min_recall": args.min_recall,
            "min_precision": args.min_precision,
            "min_ori_agreement": args.min_ori_agreement,
            "min_desc_agreement": args.min_desc_agreement,
            "max_desc_dist": args.max_desc_dist,
            "min_nn_agreement": args.min_nn_agreement,
        }
        plots = not args.no_plots
        if args.step == "run":
            return step_run(tools, args.images, args.image, args.runs[0], work_dir)
        if args.step == "compare":
            return step_compare(
                tools,
                args.images,
                args.image,
                *args.runs,
                work_dir,
                args.max_avg_dist,
                limits,
                plots,
            )
        if args.step == "report":
            return step_report(tools, args.images, *args.runs, work_dir, plots)
        return compare_image_set(
            tools,
            args.images,
            *args.runs,
            work_dir,
            args.max_avg_dist,
            limits,
            plots,
            args.image,
        )
    except CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
