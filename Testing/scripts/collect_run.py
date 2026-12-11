#!/usr/bin/env python3
"""Run one SIFT configuration on image sets and keep the results as a store.

A configuration is 'vlfeat' (VLFeat's sift CLI) or the name of a parameter
set from Testing/paramsets.json, which is passed to popsift-demo, optionally
with overrides such as loop@gauss-mode=vlfeat. The results go into the
result store <stores dir>/<run name>/, where the run name is
<prefix>+<configuration>, or the configuration alone without --prefix:

    collect_run.py --tools <build>/popsift-testing-config.json \\
                   --prefix atan2-fast --images handcrafted \\
                   --images oxford/boat popsift-vlfeat

writes <build>/Testing/stores/atan2-fast+popsift-vlfeat/. A store holds
run.json, which describes the run (tool, command, build options, GPU, host,
time), and per image <set>/<image stem>.sift with the keypoints and
descriptors, and <set>/<image stem>.log with the tool's output.
popsift_compare.py compares two stores; the store layout is described in
Testing/scripts/README.md, so that other SIFT tools can write stores too.

Collecting into an existing store adds or replaces images and image sets,
but only for the same run: a store of another configuration, command or
build is refused, or emptied first with --replace. The CTest tests and
popsift_compare.py use --replace for the stores they collect, so that a
reconfigured build does not fail on the stores of its earlier
configuration.

This is the only script that runs popsift-demo or VLFeat. PopSift runs need
a GPU; popsift-gpu-probe tells whether there is one. The exit code is 0 if
every image produced features, 77 if nothing could be done for lack of a
GPU, and 1 otherwise.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil

# Runs the configured test binaries, never through a shell.
import subprocess  # nosec B404
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import result_store as rs
from result_store import TestingError

# Exit code of a run that could not happen for lack of a GPU. CTest reports
# such tests as skipped (SKIP_RETURN_CODE).
SKIP = 77


# --- parameter sets ----------------------------------------------------------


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
        TestingError: A name contains
            :data:`result_store.PREFIX_SEPARATOR`, which separates prefixes
            from configurations in run names.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    paramsets = {
        name: entry for name, entry in data.items() if not name.startswith("_")
    }
    for name in paramsets:
        if rs.PREFIX_SEPARATOR in name:
            raise TestingError(
                f"{path}: the parameter set '{name}' contains "
                f"'{rs.PREFIX_SEPARATOR}', which separates "
                "prefixes from configurations in run names"
            )
    return paramsets


def print_list(tools: dict[str, Any]) -> None:
    """Print the configurations and image sets that the tools know about.

    The configurations are ``vlfeat``, printed as a built-in even if its
    executable is not configured, and the concrete parameter sets; abstract
    parameter sets are omitted.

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


def _option_name(arg: str) -> str:
    """Return the option key from a ``--name`` or ``--name=value`` token.

    Args:
        arg: One command-line option token beginning with ``--``.

    Returns:
        The name without leading dashes or any ``=value`` suffix.

    Raises:
        TestingError: ``arg`` does not start with ``--``.
    """
    if not arg.startswith("--"):
        raise TestingError(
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
        TestingError: The set is absent or abstract, an inherited base does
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
        raise TestingError(
            f"unknown parameter set '{name}'. Known sets: vlfeat, {known}"
        )

    def collect(n: str, seen: frozenset[str]) -> dict[str, str]:
        """Resolve a set and its ancestors, detecting inheritance cycles."""
        if n in seen:
            raise TestingError(f"parameter set '{n}' inherits from itself")
        entry = paramsets.get(n)
        if entry is None:
            raise TestingError(f"parameter set base '{n}' does not exist")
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


def is_configuration(tools: dict[str, Any], spec: str) -> bool:
    """Tell whether a run spec is a configuration this script can collect.

    Args:
        tools: Decoded CMake tools configuration with ``paramsets``.
        spec: Run spec from the command line.

    Returns:
        ``True`` for ``"vlfeat"`` and for a concrete parameter set, possibly
        with overrides. ``False`` for anything containing
        :data:`result_store.PREFIX_SEPARATOR` or a path separator, and for
        names that do not resolve to a parameter set.

    Raises:
        OSError: The parameter-set file cannot be read.
        json.JSONDecodeError: The parameter-set file is not valid JSON.
    """
    if spec == "vlfeat":
        return True
    if rs.PREFIX_SEPARATOR in spec or os.sep in spec:
        return False
    try:
        resolve_paramset(load_paramsets(tools["paramsets"]), spec)
    except TestingError:
        return False
    return True


# --- images ------------------------------------------------------------------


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
        TestingError: The header is truncated, the magic is unsupported, or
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
            raise TestingError(f"{path}: truncated PNM header")
        tokens.append(raw[start:pos])
    magic = tokens[0].decode("ascii", "replace")
    if magic not in ("P2", "P3", "P5", "P6"):
        raise TestingError(f"{path}: not a PGM or PPM file ({magic})")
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
        raise TestingError(f"{path}: expected {count} samples, found {len(data)}")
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
        TestingError: The source is not a supported PGM/PPM or has invalid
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
    source. Otherwise ``image_dir`` is created if needed and the image is
    regenerated.

    Args:
        src: Source PGM or PPM path.
        image_dir: Directory for the converted ``input.pgm``.

    Returns:
        Path to the original PGM or the converted ``input.pgm``.

    Raises:
        OSError: A source, cached destination, or output cannot be accessed.
        TestingError: The source PNM is malformed or unsupported.
    """
    dest = input_path(src, image_dir)
    if dest != src and (
        not os.path.exists(dest) or os.path.getmtime(dest) < os.path.getmtime(src)
    ):
        os.makedirs(image_dir, exist_ok=True)
        print(f"-- Converting {os.path.basename(src)} to an 8-bit PGM", flush=True)
        to_gray_pgm(src, dest)
    return dest


# --- running -----------------------------------------------------------------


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
        TestingError: The executable cannot be started.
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
        raise TestingError(f"cannot run {cmd[0]}: {e.strerror}")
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


HINTS = {
    "vlfeat_sift": "cmake --build <build> --target vlfeat_sift",
    "popsift_demo": "cmake --build <build> --target popsift-demo",
    "gpu_probe": "cmake --build <build> --target popsift-gpu-probe",
    "compare_sift_files": "cmake --build <build> --target popsift-compareSiftFiles",
}


def check_binaries(tools: dict[str, Any], keys: list[str]) -> None:
    """Fail early if a binary is missing, before any image is processed.

    Args:
        tools: Decoded CMake tools configuration.
        keys: Keys of the binaries in ``tools``, each one of :data:`HINTS`.

    Raises:
        TestingError: A binary is not configured or not a file; the message
            says how to build it.
    """
    for key in sorted(keys):
        path = tools.get(key, "")
        if not os.path.isfile(path):
            raise TestingError(
                f"{path or key} does not exist. Build it with: {HINTS[key]}"
            )


class Collector:
    """Run one configuration on images and write the results to a store.

    Args:
        tools: Decoded CMake tools configuration.
        configuration: ``"vlfeat"`` or a parameter set, optionally with
            overrides.
        prefix: Optional run-name prefix; see
            :func:`result_store.run_name`.
        label: Optional label of the run in reports and the explorer.
        stores: Optional stores directory overriding ``stores_dir`` of the
            configuration.
        replace: Whether a store of the same name that holds another run is
            emptied instead of refused.

    Attributes:
        tools: Decoded CMake tools configuration.
        configuration: The configuration that is run.
        name: Run name, also the name of the store.
        label: Run label, or ``None`` for the name.
        replace: Whether another run's store is replaced.
        stores: Resolved stores directory.
        path: Path of the store.
        args: popsift-demo arguments of the parameter set; empty for VLFeat.
    """

    def __init__(
        self,
        tools: dict[str, Any],
        configuration: str,
        prefix: str | None = None,
        label: str | None = None,
        stores: str | None = None,
        replace: bool = False,
    ) -> None:
        """Resolve the configuration and check that its binaries exist.

        Args:
            tools: Decoded CMake tools configuration.
            configuration: ``"vlfeat"`` or a parameter set, optionally with
                overrides.
            prefix: Optional run-name prefix.
            label: Optional label of the run.
            stores: Optional stores directory override.
            replace: Whether another run's store is replaced.

        Raises:
            TestingError: The prefix or configuration is invalid, or a
                required binary is missing.
            OSError: The parameter-set file cannot be read.
            json.JSONDecodeError: The parameter-set file is not valid JSON.
        """
        self.tools = tools
        self.configuration = configuration
        self.name = rs.run_name(configuration, prefix)
        self.label = label
        self.replace = replace
        self.stores = rs.stores_dir(tools, stores)
        self.path = os.path.join(self.stores, self.name)
        if configuration == "vlfeat":
            self.args = []
            check_binaries(tools, ["vlfeat_sift"])
        else:
            self.args = resolve_paramset(
                load_paramsets(tools["paramsets"]), configuration
            )
            check_binaries(tools, ["popsift_demo", "gpu_probe"])
        self._gpu = None

    def gpu_available(self) -> tuple[bool, str]:
        """Run popsift-gpu-probe once and remember its answer.

        Returns:
            ``(usable, message)``: whether the probe exited with 0, and its
            output.

        Raises:
            TestingError: The probe cannot be started, or exits with a code
                other than 0 or :data:`SKIP`.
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
                raise TestingError(
                    f"cannot run {self.tools['gpu_probe']}: {e.strerror}"
                )
            message = proc.stdout.decode("utf-8", "replace").strip()
            if proc.returncode not in (0, SKIP):
                raise TestingError(
                    f"popsift-gpu-probe failed with exit code "
                    f"{proc.returncode}: {message}"
                )
            self._gpu = (proc.returncode == 0, message)
        return self._gpu

    def command(self, pgm: str, output: str) -> list[str]:
        """Return the command that writes the features of an image.

        Args:
            pgm: Input image, an 8-bit binary PGM.
            output: Feature file in the command's working directory. Only
                VLFeat is told about it; popsift-demo always writes
                ``output-features.txt``.

        Returns:
            The executable followed by its arguments.
        """
        if self.configuration == "vlfeat":
            return [self.tools["vlfeat_sift"], "--verbose", f"--output={output}", pgm]
        return [self.tools["popsift_demo"]] + self.args + ["-i", pgm]

    def manifest(self, image_set: str) -> dict[str, Any]:
        """Return the ``run.json`` manifest of the store for this run.

        The manifest records the format, name, configuration, tool, command
        template, PopSift version and build options (none for VLFeat), host,
        creation time and image set, plus the label if given and the GPU of
        a PopSift run.

        Args:
            image_set: Label of the image set that is collected.

        Returns:
            The manifest.

        Raises:
            TestingError: The GPU probe of a PopSift run fails.
        """
        build = (
            {} if self.configuration == "vlfeat" else dict(self.tools.get("build", {}))
        )
        manifest = {
            "format": rs.FORMAT,
            "name": self.name,
            "configuration": self.configuration,
            "tool": "vlfeat sift" if self.configuration == "vlfeat" else "popsift-demo",
            "command": " ".join(_quote(c) for c in self.command("{image}", "{output}")),
            "version": build.pop("version", ""),
            "build": build,
            "host": platform.node(),
            "created": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "image_sets": [image_set],
        }
        if self.label:
            manifest["label"] = self.label
        if self.configuration != "vlfeat":
            manifest["device"] = self.gpu_available()[1]
        return manifest

    def image(self, store: rs.Store, imgset: rs.ImageSet, src: str) -> int | None:
        """Run on one image and write its features and log into the store.

        Earlier results of the image are removed first. Without a usable GPU,
        a PopSift run writes a skip marker instead. The tool runs in a
        temporary folder of the store, which is removed afterwards.

        Args:
            store: Store of this run.
            imgset: Image set of the image.
            src: Source image path.

        Returns:
            The number of features, ``None`` if the run failed or wrote an
            invalid feature file, or :data:`SKIP`.

        Raises:
            TestingError: The image cannot be converted, or the tool or GPU
                probe cannot be started.
            OSError: Store files cannot be written.
        """
        rel = imgset.rel(src)
        features = store.file(imgset.name, rel)
        log = store.file(imgset.name, rel, rs.LOG)
        skipped = store.file(imgset.name, rel, rs.SKIPPED)
        os.makedirs(os.path.dirname(features), exist_ok=True)
        # Nothing of an earlier run may be mistaken for this one's result.
        for path in (features, log, skipped):
            if os.path.exists(path):
                os.remove(path)
        print(f"-- {self.name}: {rel}", flush=True)
        if self.configuration != "vlfeat":
            usable, message = self.gpu_available()
            if not usable:
                print(f"   skipped: {message}", flush=True)
                with open(skipped, "w", encoding="utf-8") as f:
                    f.write(message + "\n")
                return SKIP
        pgm = prepare_input(
            src,
            os.path.join(
                self.stores,
                ".inputs",
                *imgset.name.split("/"),
                rs.safe_name(os.path.splitext(rel)[0]),
            ),
        )
        workdir = tempfile.mkdtemp(prefix=".run-", dir=store.path)
        try:
            raw = os.path.join(
                workdir,
                "vlfeat.sift"
                if self.configuration == "vlfeat"
                else "output-features.txt",
            )
            code, output, seconds = run_command(self.command(pgm, raw), workdir, log)
            if code != 0 or not os.path.exists(raw):
                tail = "\n".join(output.splitlines()[-15:])
                print(
                    f"   failed with exit code {code}"
                    + ("" if os.path.exists(raw) else ", no feature file")
                    + (":\n" + tail if tail else ""),
                    flush=True,
                )
                return None
            try:
                count = rs.write_sorted(rs.read_features(raw), features)
            except TestingError as e:
                print(f"   failed: {e}", flush=True)
                return None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        print(f"   {count} features in {seconds:.2f}s", flush=True)
        return count

    def collect(self, images: str, only: str | None = None) -> dict[str, int | None]:
        """Run on every image of an image set, or on one of them.

        Args:
            images: Configured image-set label or folder.
            only: Optional image key accepted by
                :meth:`result_store.ImageSet.find`.

        Returns:
            For each image path relative to the set, the result of
            :meth:`image`: a feature count, ``None``, or :data:`SKIP`.

        Raises:
            TestingError: The image set or image cannot be found, or the
                store holds another run and ``replace`` is not set.
            OSError: Images or store files cannot be accessed.
        """
        imgset = rs.ImageSet(self.tools, images)
        files = [imgset.find(only)] if only else imgset.files()
        store = rs.Store.create(
            self.path, self.manifest(imgset.name), imgset.name, self.replace
        )
        print(
            f"Collecting {self.name} on {len(files)} image(s) of "
            f"'{imgset.name}' into {store.path}",
            flush=True,
        )
        return {imgset.rel(src): self.image(store, imgset, src) for src in files}


def summarize(results: dict[str, int | None]) -> int:
    """Print how the images went and return the exit status.

    Args:
        results: Results of :meth:`Collector.collect`, keyed by image.

    Returns:
        1 if an image failed, :data:`SKIP` if all images were skipped for
        lack of a GPU, or 0 otherwise.
    """
    values = list(results.values())
    failed = [rel for rel, r in results.items() if r is None]
    skipped = sum(1 for r in values if r is SKIP)
    done = len(values) - skipped
    if done:
        print(
            f"{done - len(failed)} of {done} image(s) produced features"
            + (f", {skipped} skipped for lack of a GPU" if skipped else "")
        )
    else:
        print(f"All {skipped} image(s) skipped for lack of a GPU")
    for rel in failed:
        print(f"  failed: {rel}")
    if failed:
        return 1
    return SKIP if skipped and not done else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and collect one configuration into its store.

    Args:
        argv: Optional arguments excluding the executable name. ``None``
            reads from the process command line.

    CLI options:
        ``--tools`` is required. ``--list`` prints the parameter sets and
        image sets and exits. Otherwise the configuration and at least one
        ``--images`` are required; ``--images`` may be repeated and may
        name several sets by a label prefix. ``--image`` limits a single
        set to one image. ``--prefix`` and ``--label`` name the run,
        ``--stores`` overrides the stores directory, and ``--replace``
        replaces a store that holds another run.

    Returns:
        The exit status of :func:`summarize`, 0 after ``--list``, or 1 for
        a handled configuration error.

    Raises:
        SystemExit: ``argparse`` exits for invalid arguments or ``--help``.

    Side Effects:
        Runs the SIFT tool, writes the store and prints progress.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(__doc__.split("\n\n")[1:]),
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
        action="append",
        default=[],
        help="a configured image set (e.g. handcrafted, "
        "oxford/boat), the start of the labels of "
        "several (oxford), or a folder of .pgm/.ppm "
        "files; may be given several times",
    )
    parser.add_argument(
        "--image",
        help="only this image of the (single) set: its path "
        "in the set, with or without extension",
    )
    parser.add_argument("--prefix", help="the run name is <prefix>+<configuration>")
    parser.add_argument(
        "--label", help="how reports and the explorer call the run (default: its name)"
    )
    parser.add_argument(
        "--stores", help="where the stores are (default: stores_dir from --tools)"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="replace a store of the same name that holds "
        "another run (another configuration, command "
        "or build), instead of refusing it",
    )
    parser.add_argument(
        "configuration",
        nargs="?",
        help="'vlfeat' or a parameter set, optionally with "
        "overrides such as loop@gauss-mode=vlfeat",
    )
    args = parser.parse_intermixed_args(argv)

    try:
        tools = rs.load_tools(args.tools)
        if args.list:
            print_list(tools)
            return 0
        if not args.configuration or not args.images:
            parser.error("a configuration and --images are required (or use --list)")
        image_sets = [
            s for images in args.images for s in rs.expand_images(tools, images)
        ]
        if args.image and len(image_sets) != 1:
            parser.error(
                f"--image needs a single image set, not {', '.join(image_sets)}"
            )
        collector = Collector(
            tools,
            args.configuration,
            args.prefix,
            args.label,
            args.stores,
            args.replace,
        )
        results = {}
        for images in dict.fromkeys(image_sets):
            for rel, r in collector.collect(images, args.image).items():
                results[f"{images}: {rel}"] = r
        print(f"Store: {collector.path}")
        return summarize(results)
    except TestingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
