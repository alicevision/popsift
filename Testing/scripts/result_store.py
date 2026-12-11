"""Result stores: the SIFT results of one run, kept as files.

Any tool can write a store, and the comparison scripts read it.

A store holds the results of one run, that is one SIFT tool with one
configuration, on one or more image sets:

    <stores dir>/<run name>/
        run.json                    the manifest
        <set>/<image stem>.sift     one feature file per image
        <set>/<image stem>.log      optional: the tool's output for the image
        <set>/<image stem>.skipped  written by collect_run.py when a PopSift
                                    run was skipped for lack of a GPU

<set> is the label of the image set, e.g. handcrafted or oxford/boat (a
folder per part), and <image stem> the image's path in the set without its
extension. A feature file holds one keypoint per line with 132 numbers, as
VLFeat's sift CLI writes them: x, y, sigma, orientation (radians) and 128
descriptor values in VLFeat's order, scaled to bytes. See
Testing/scripts/README.md.

This module also holds what the scripts share about the build's
popsift-testing-config.json and the image sets.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
from collections.abc import Generator
from typing import Any

# Written by CMake into the build directory (Testing/CMakeLists.txt).
TOOLS_FILE = "popsift-testing-config.json"

IMAGE_EXTENSIONS = (".pgm", ".ppm")
EXPECTATIONS_FILE = "expectations.json"

FORMAT = "popsift-result-store/1"
MANIFEST = "run.json"
FEATURES = ".sift"
LOG = ".log"
SKIPPED = ".skipped"

# Separates the prefix from the configuration in a run name.
PREFIX_SEPARATOR = "+"

# Numbers per line of a feature file, and of the Oxford affine format that
# is recognised only to be rejected.
VALUES_PER_LINE = 132
OXFORD_VALUES_PER_LINE = 133


class TestingError(Exception):
    """A configuration, input, or executable problem blocking a run or comparison.

    Command-line entry points display this exception as an error and return a
    non-zero status. It represents expected operational failures; malformed
    data may also raise the underlying parsing exception.
    """


# --- the build's configuration -----------------------------------------------


def load_tools(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load and minimally validate the CMake-generated tools JSON.

    Args:
        path: Path to ``popsift-testing-config.json``.

    Returns:
        The decoded JSON object, including paths and the ``image_sets``
        mapping. Required keys are checked for presence, not for value types
        or whether the referenced files exist.

    Raises:
        TestingError: The file cannot be read or one or more required keys
            are absent.
        json.JSONDecodeError: The file is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as f:
            tools = json.load(f)
    except OSError as e:
        raise TestingError(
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
            raise TestingError(f"{path} has no '{key}'")
    return tools


def find_tools_file(build_dir: str | os.PathLike[str]) -> str:
    """Locate the generated tools configuration in a build directory.

    Args:
        build_dir: CMake binary directory.

    Returns:
        The joined path to ``popsift-testing-config.json``.

    Raises:
        TestingError: The configuration file does not exist.
    """
    path = os.path.join(build_dir, TOOLS_FILE)
    if not os.path.exists(path):
        raise TestingError(
            f"no {TOOLS_FILE} in {build_dir}. Configure that "
            "build with -DPopSift_BUILD_TESTING=ON first."
        )
    return path


def stores_dir(tools: dict[str, Any], override: str | None = None) -> str:
    """Return the directory that holds the result stores.

    Args:
        tools: Decoded CMake tools configuration.
        override: Optional directory, e.g. from ``--stores``.

    Returns:
        The absolute ``override`` if given; else ``stores_dir`` of the
        configuration if set; else ``stores/`` next to the configuration's
        ``work_dir``, or next to the current directory without one.
    """
    if override:
        return os.path.abspath(override)
    if tools.get("stores_dir"):
        return tools["stores_dir"]
    work_dir = tools.get("work_dir") or os.getcwd()
    return os.path.join(os.path.dirname(os.path.normpath(work_dir)), "stores")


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


# --- image sets --------------------------------------------------------------


def _configured_folder(tools: dict[str, Any], folder: str) -> str | None:
    """Return the label of the configured image set in a folder.

    Args:
        tools: Tools configuration containing ``image_sets``.
        folder: Directory path; symbolic links are resolved.

    Returns:
        The label of the first configured set whose folder is ``folder``,
        or ``None``.
    """
    real = os.path.realpath(folder)
    for label, path in tools["image_sets"].items():
        if os.path.realpath(path) == real:
            return label
    return None


def resolve_images(tools: dict[str, Any], name_or_dir: str) -> tuple[str, str]:
    """Resolve an image-set label or folder to a label and path.

    Configured labels take precedence over filesystem paths. The folder of a
    configured set gets that set's label, so its results land in the same
    place in every store. Another folder is accepted under its basename; its
    subfolders are not searched by this function.

    Args:
        tools: Tools configuration containing ``image_sets``.
        name_or_dir: Configured set label or existing directory path.

    Returns:
        ``(label, folder)``. A configured label, or the folder of a
        configured set, returns that label and its configured path; another
        folder returns its basename after normalization.

    Raises:
        TestingError: The value is neither a configured set nor a directory.
    """
    sets = tools["image_sets"]
    if name_or_dir in sets:
        return name_or_dir, sets[name_or_dir]
    if os.path.isdir(name_or_dir):
        label = _configured_folder(tools, name_or_dir)
        if label:
            return label, sets[label]
        return os.path.basename(os.path.normpath(name_or_dir)), name_or_dir
    known = ", ".join(sorted(sets)) or "none"
    raise TestingError(
        f"'{name_or_dir}' is neither a configured image set "
        f"nor a folder. Configured sets: {known}. Others come "
        "from the folders below PopSift_TESTDATA_DIR, see "
        "Testing/datasets/README.md."
    )


def expand_images(tools: dict[str, Any], name_or_dir: str) -> list[str]:
    """Return the image sets that an ``--images`` argument names.

    The argument may be a configured label; a label prefix such as
    ``oxford``, which names every configured set below it (``oxford/bark``,
    ``oxford/bikes``, ...); a folder, which is given the label of the
    configured set there, or the labels of the configured sets below it;
    or another folder, labelled by its name.

    Args:
        tools: Tools configuration containing ``image_sets``.
        name_or_dir: Label, label prefix, or folder.

    Returns:
        Sorted configured labels, or ``[name_or_dir]`` for a folder that
        holds no configured set.

    Side Effects:
        Prints which sets a folder argument stands for, or a note that it
        is not configured.

    Raises:
        TestingError: The argument names neither configured sets nor a
            folder.
    """
    sets = tools["image_sets"]
    prefix = name_or_dir.rstrip("/")
    labels = sorted(
        label for label in sets if label == prefix or label.startswith(prefix + "/")
    )
    if labels:
        return labels
    if os.path.isdir(name_or_dir):
        label = _configured_folder(tools, name_or_dir)
        if label:
            labels = [label]
        else:
            real = os.path.realpath(name_or_dir) + os.sep
            labels = sorted(
                label
                for label, path in sets.items()
                if os.path.realpath(path).startswith(real)
            )
        if labels:
            print(
                f"-- {name_or_dir}: the configured image set(s) {', '.join(labels)}",
                flush=True,
            )
            return labels
        print(
            f"-- {name_or_dir} is not a configured image set; its images "
            f"get the label '{resolve_images(tools, name_or_dir)[0]}'. "
            "Configure PopSift_TESTDATA_DIR to give sets the same labels "
            "in every build.",
            flush=True,
        )
        return [name_or_dir]
    resolve_images(tools, name_or_dir)  # raises with the known sets
    return [name_or_dir]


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
        TestingError: The file cannot be read or decoded as JSON.
    """
    path = os.path.join(folder, EXPECTATIONS_FILE)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise TestingError(f"cannot read {path}: {e}")
    images = data.get("images", {})
    return {os.path.normpath(k): v for k, v in images.items()}


class ImageSet:
    """Resolved images and expectations of a configured image set or folder.

    Args:
        tools: Decoded CMake tools configuration.
        images: Configured set label or direct directory path.

    Attributes:
        name: Label returned by :func:`resolve_images`.
        folder: Resolved image-set directory.
        expectations: Per-image expectations loaded from that set.
    """

    def __init__(self, tools: dict[str, Any], images: str) -> None:
        """Resolve the selected image set and load its expectations.

        Args:
            tools: Decoded tools configuration containing ``image_sets``.
            images: Configured image-set label or existing folder.

        Raises:
            TestingError: ``images`` is neither a configured set nor a
                folder, or its expectations cannot be read.
        """
        self.name, self.folder = resolve_images(tools, images)
        self.expectations = load_expectations(self.folder)

    def files(self) -> list[str]:
        """Return sorted supported images or fail when the set is empty.

        Returns:
            Direct-child PGM and PPM paths in the set folder.

        Raises:
            TestingError: The folder contains no supported images.
            OSError: The folder cannot be listed.
        """
        files = find_images(self.folder)
        if not files:
            raise TestingError(f"no .pgm/.ppm images in {self.folder}")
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
            TestingError: No image or more than one image matches.
            TestingError: The image set contains no supported images.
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
            raise TestingError(f"{what} named '{key}' in {self.folder}")
        return found[0]

    def rel(self, src: str) -> str:
        """Return ``src`` relative to this set's folder.

        Args:
            src: Image path under :attr:`folder`.

        Returns:
            Relative path string.
        """
        return os.path.relpath(src, self.folder)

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


# --- run names ---------------------------------------------------------------


def check_prefix(prefix: str) -> None:
    """Fail unless a prefix can start a run name.

    Args:
        prefix: Run-name prefix.

    Raises:
        TestingError: The prefix is empty, starts with ``.``, or contains
            characters other than letters, digits and ``._=-``.
    """
    if (
        not prefix
        or safe_name(prefix) != prefix
        or PREFIX_SEPARATOR in prefix
        or prefix.startswith(".")
    ):
        raise TestingError(
            f"the prefix '{prefix}' may only use letters, "
            "digits and ._=- and must not start with '.'"
        )


def run_name(configuration: str, prefix: str | None = None) -> str:
    """Return the name of a run, which is also the name of its store.

    Args:
        configuration: ``"vlfeat"`` or a parameter set with overrides.
        prefix: Optional prefix, checked by :func:`check_prefix`.

    Returns:
        ``<prefix>+<configuration>``, or the configuration alone, with
        :func:`safe_name` applied to the configuration.

    Raises:
        TestingError: The prefix is invalid.
    """
    name = safe_name(configuration)
    if prefix:
        check_prefix(prefix)
        return f"{prefix}{PREFIX_SEPARATOR}{name}"
    return name


# --- feature files -----------------------------------------------------------


def read_features(path: str | os.PathLike[str]) -> list[str]:
    """Read the keypoint lines of a feature file, without empty lines.

    Args:
        path: Feature file in VLFeat's format.

    Returns:
        The lines in file order, each ending with a newline.

    Raises:
        TestingError: A line is not :data:`VALUES_PER_LINE` numbers. The
            Oxford affine format, with :data:`OXFORD_VALUES_PER_LINE`
            numbers per line, is named as unsupported.
        OSError: The file cannot be read.
    """
    lines = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            try:
                [float(x) for x in fields]
            except ValueError:
                raise TestingError(f"{path}:{number}: not a line of numbers")
            if len(fields) == OXFORD_VALUES_PER_LINE:
                raise TestingError(
                    f"{path}:{number}: 133 numbers, the Oxford affine format "
                    "(x y a b c and 128 values). It has no orientation and "
                    "is not supported; convert it to VLFeat's format."
                )
            if len(fields) != VALUES_PER_LINE:
                raise TestingError(
                    f"{path}:{number}: {len(fields)} numbers, "
                    f"expected {VALUES_PER_LINE} (x y sigma "
                    "orientation and 128 descriptor values)"
                )
            lines.append(line if line.endswith("\n") else line + "\n")
    return lines


def write_sorted(lines: list[str], dest: str | os.PathLike[str]) -> int:
    """Write feature lines sorted like ``sort -n``: by x, then by the line.

    The file is written to a temporary name first and then replaces
    ``dest``.

    Args:
        lines: Keypoint lines, as returned by :func:`read_features`.
        dest: Destination file.

    Returns:
        The number of keypoints.

    Raises:
        OSError: The file cannot be written.
    """
    lines = sorted(lines, key=lambda line: (float(line.split()[0]), line))
    tmp = f"{dest}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(lines)
    os.replace(tmp, dest)
    return len(lines)


# --- stores ------------------------------------------------------------------


def write_json(path: str, data: dict[str, Any]) -> None:
    """Write JSON atomically, through a temporary file that replaces path.

    Args:
        path: Destination file.
        data: JSON-serializable mapping, written with an indent of 1.

    Raises:
        OSError: The file cannot be written.
        TypeError: ``data`` is not JSON-serializable.
    """
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(path: str, timeout: float = 120.0) -> Generator[None]:
    """Hold ``path + ".lock"`` while the block runs.

    CTest runs the images of a store in parallel, and each adds its set to
    the same ``run.json``.

    Args:
        path: File to lock.
        timeout: Seconds to wait for a lock that another process holds.

    Yields:
        Nothing; the lock file exists until the block ends.

    Raises:
        TestingError: The lock is held longer than ``timeout``.
        OSError: The lock file cannot be created or removed.
    """
    lock = path + ".lock"
    start = time.monotonic()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() - start > timeout:
                raise TestingError(
                    f"{lock} has been held for {timeout:g}s; "
                    "remove it if no run is active"
                )
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        os.remove(lock)


class Store:
    """The result store of one run.

    Args:
        path: Absolute path of the store.
        manifest: Decoded ``run.json``.

    Attributes:
        path: Absolute path of the store.
        manifest: Decoded ``run.json``.
    """

    def __init__(self, path: str, manifest: dict[str, Any]) -> None:
        """Wrap a store; use :meth:`open` or :meth:`create` to get one.

        Args:
            path: Absolute path of the store.
            manifest: Decoded ``run.json``.
        """
        self.path = path
        self.manifest = manifest

    @property
    def name(self) -> str:
        """The run name from the manifest."""
        return self.manifest["name"]

    @property
    def label(self) -> str:
        """The run label from the manifest, or the name without one."""
        return self.manifest.get("label") or self.name

    @classmethod
    def open(cls, path: str) -> Store:
        """Open an existing store and check its manifest.

        Args:
            path: Path of the store.

        Returns:
            The store, with an absolute path.

        Raises:
            TestingError: ``run.json`` cannot be read or parsed, its
                ``format`` is not :data:`FORMAT`, or its ``name`` is not a
                safe name.
        """
        manifest_path = os.path.join(path, MANIFEST)
        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
        except OSError as e:
            raise TestingError(f"cannot read {manifest_path}: {e.strerror}")
        except ValueError as e:
            raise TestingError(f"{manifest_path}: {e}")
        if manifest.get("format") != FORMAT:
            raise TestingError(f"{manifest_path}: 'format' is not '{FORMAT}'")
        name = manifest.get("name")
        if not name or safe_name(name) != name:
            raise TestingError(
                f"{manifest_path}: 'name' must be letters, digits and ._=+-"
            )
        return cls(os.path.abspath(path), manifest)

    @classmethod
    def create(
        cls,
        path: str,
        manifest: dict[str, Any],
        image_set: str,
        replace: bool = False,
    ) -> Store:
        """Create the store at path, or add an image set to the one there.

        A store of the same run gets the new manifest fields and the image
        set added to its ``image_sets``. A store of another run, whose
        manifest differs in one of the fields in :data:`SAME_RUN`, is
        refused, or emptied first with ``replace``. The manifest is updated
        under :func:`locked`.

        Args:
            path: Path of the store.
            manifest: Manifest of this run.
            image_set: Label of the image set that is added.
            replace: Whether to empty a store of another run.

        Returns:
            The store with its merged manifest.

        Raises:
            TestingError: The store holds another run and ``replace`` is
                not set, or its manifest is invalid.
            OSError: The store cannot be created, emptied or written.
        """
        os.makedirs(path, exist_ok=True)
        manifest_path = os.path.join(path, MANIFEST)
        with locked(manifest_path):
            other = None
            if os.path.exists(manifest_path):
                old = cls.open(path).manifest
                other = next(
                    (k for k in SAME_RUN if old.get(k) != manifest.get(k)), None
                )
                if other and not replace:
                    raise TestingError(
                        f"{path} holds another run: its '{other}' is "
                        f"{old.get(other)!r}, this run's "
                        f"{manifest.get(other)!r}. Use another --prefix or "
                        "--replace."
                    )
                if other:
                    print(
                        f"-- Replacing the store {path}: its '{other}' differs",
                        flush=True,
                    )
                    _empty(path, keep=os.path.basename(manifest_path) + ".lock")
            if os.path.exists(manifest_path) and not other:
                merged = dict(old)
                merged.update({k: v for k, v in manifest.items() if k != "image_sets"})
                sets = list(old.get("image_sets", []))
            else:
                merged = dict(manifest)
                sets = []
            if image_set not in sets:
                sets.append(image_set)
            merged["image_sets"] = sorted(sets)
            write_json(manifest_path, merged)
        return cls(os.path.abspath(path), merged)

    def has_set(self, set_name: str) -> bool:
        """Tell whether the store has a folder for an image set.

        Args:
            set_name: Image-set label.

        Returns:
            Whether ``<store>/<set>`` is a directory.
        """
        return os.path.isdir(os.path.join(self.path, *set_name.split("/")))

    def file(self, set_name: str, rel: str, ext: str = FEATURES) -> str:
        """Return the path of a file of one image in the store.

        Args:
            set_name: Image-set label; each ``/`` is a folder level.
            rel: Image path relative to its set.
            ext: File extension: :data:`FEATURES`, :data:`LOG` or
                :data:`SKIPPED`.

        Returns:
            ``<store>/<set>/<image stem><ext>``.
        """
        stem = os.path.splitext(os.path.normpath(rel))[0]
        return os.path.join(self.path, *set_name.split("/"), stem + ext)

    def skipped(self, set_name: str, rel: str) -> str | None:
        """Return why the run skipped an image, if it did.

        Args:
            set_name: Image-set label.
            rel: Image path relative to its set.

        Returns:
            The text of the skip marker, ``"skipped"`` if it is empty, or
            ``None`` without a marker.

        Raises:
            OSError: The marker exists but cannot be read.
        """
        path = self.file(set_name, rel, SKIPPED)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip() or "skipped"


# A store refuses a run whose manifest differs in one of these.
SAME_RUN = ("name", "configuration", "command", "build")


def _empty(path: str, keep: str) -> None:
    """Remove everything in a directory but one entry.

    Args:
        path: Directory to empty.
        keep: Name of the entry to keep, such as the lock file.

    Raises:
        OSError: An entry cannot be removed.
    """
    for entry in os.listdir(path):
        full = os.path.join(path, entry)
        if entry == keep:
            continue
        if os.path.isdir(full) and not os.path.islink(full):
            shutil.rmtree(full)
        else:
            os.remove(full)


def find_store(name_or_path: str, stores: str) -> Store | None:
    """Find the store at a path, or the store of that name.

    Args:
        name_or_path: Path of a store, or a name in ``stores``.
        stores: Directory holding the named stores.

    Returns:
        The opened store, or ``None`` if neither location has ``run.json``.

    Raises:
        TestingError: The manifest found is invalid.
    """
    for path in (name_or_path, os.path.join(stores, name_or_path)):
        if os.path.isfile(os.path.join(path, MANIFEST)):
            return Store.open(path)
    return None
