#!/usr/bin/env python3
"""Unit tests of result_store.py: run names, feature files and stores.

    test_result_store.py [-v]

Needs only the Python standard library; CTest runs it as scripts/result_store.
"""

import json
import os
import sys
import tempfile
import unittest
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import result_store as rs


def line(values: list[float]) -> str:
    """Format keypoint values as one line of a feature file.

    Args:
        values: Numbers of the line.

    Returns:
        The numbers in ``%g`` format, separated by spaces, with a newline.
    """
    return " ".join(f"{v:g}" for v in values) + "\n"


KEYPOINT = [10.5, 20.25, 2.0, 1.0] + [float(i % 256) for i in range(128)]


class RunNames(unittest.TestCase):
    """Run names: configuration, prefix and safe folder names."""

    def test_configuration_alone(self) -> None:
        """Verify that a run without prefix is named after its configuration."""
        self.assertEqual(rs.run_name("popsift-vlfeat"), "popsift-vlfeat")

    def test_prefix(self) -> None:
        """Verify that a prefix is joined to the configuration with ``+``."""
        self.assertEqual(
            rs.run_name("popsift-vlfeat", "atan2-fast"), "atan2-fast+popsift-vlfeat"
        )

    def test_overrides_are_made_safe(self) -> None:
        """Verify that ``@`` of overrides becomes ``_`` in the run name."""
        self.assertEqual(
            rs.run_name("loop@gauss-mode=vlfeat", "x"), "x+loop_gauss-mode=vlfeat"
        )

    def test_bad_prefixes(self) -> None:
        """Verify that prefixes with ``+``, spaces, ``/`` or a leading dot fail."""
        for prefix in ("a+b", "a b", ".hidden", "a/b"):
            with self.assertRaises(rs.TestingError, msg=prefix):
                rs.run_name("vlfeat", prefix)


class ImageSets(unittest.TestCase):
    """Expansion of ``--images`` arguments to image-set labels.

    Attributes:
        dir: Temporary directory with the folders ``oxford/boat``,
            ``oxford/graf`` and ``other``.
        tools: Tools configuration with the image sets ``oxford/boat``,
            ``oxford/graf`` and ``handcrafted`` in ``dir``.
    """

    def setUp(self) -> None:
        """Create the image-set folders and their tools configuration."""
        self.dir = tempfile.TemporaryDirectory()
        root = self.dir.name
        for name in ("oxford/boat", "oxford/graf", "other"):
            os.makedirs(os.path.join(root, name))
        self.tools = {
            "image_sets": {
                label: os.path.join(root, label)
                for label in ("oxford/boat", "oxford/graf", "handcrafted")
            }
        }

    def tearDown(self) -> None:
        """Remove the temporary directory."""
        self.dir.cleanup()

    def expand(self, arg: str) -> list[str]:
        """Expand an ``--images`` argument without printing.

        Args:
            arg: Label, label prefix or folder.

        Returns:
            The result of :func:`result_store.expand_images`.
        """
        with open(os.devnull, "w") as quiet:
            stdout, sys.stdout = sys.stdout, quiet
            try:
                return rs.expand_images(self.tools, arg)
            finally:
                sys.stdout = stdout

    def test_label(self) -> None:
        """Verify that a configured label names its set."""
        self.assertEqual(self.expand("oxford/boat"), ["oxford/boat"])

    def test_label_prefix(self) -> None:
        """Verify that a label prefix, with or without ``/``, names the sets below."""
        self.assertEqual(self.expand("oxford"), ["oxford/boat", "oxford/graf"])
        self.assertEqual(self.expand("oxford/"), ["oxford/boat", "oxford/graf"])

    def test_prefix_ends_at_a_slash(self) -> None:
        """Verify that a prefix must end at a ``/`` of the labels."""
        with self.assertRaises(rs.TestingError):
            self.expand("oxf")

    def test_folder_of_a_configured_set_gets_its_label(self) -> None:
        """Verify that the folder of a configured set gets that set's label."""
        folder = os.path.join(self.dir.name, "oxford", "boat")
        self.assertEqual(self.expand(folder), ["oxford/boat"])
        self.assertEqual(rs.resolve_images(self.tools, folder)[0], "oxford/boat")

    def test_folder_above_configured_sets(self) -> None:
        """Verify that a folder above configured sets names those sets."""
        self.assertEqual(
            self.expand(os.path.join(self.dir.name, "oxford")),
            ["oxford/boat", "oxford/graf"],
        )

    def test_other_folder_keeps_its_name(self) -> None:
        """Verify that an unconfigured folder is labelled by its name."""
        folder = os.path.join(self.dir.name, "other")
        self.assertEqual(self.expand(folder), [folder])
        self.assertEqual(rs.resolve_images(self.tools, folder)[0], "other")


class FeatureFiles(unittest.TestCase):
    """Reading and sorting feature files.

    Attributes:
        dir: Temporary directory.
        path: Feature file in ``dir`` that the tests write.
    """

    def setUp(self) -> None:
        """Create the temporary directory."""
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "f.sift")

    def tearDown(self) -> None:
        """Remove the temporary directory."""
        self.dir.cleanup()

    def write(self, text: str) -> None:
        """Write the feature file.

        Args:
            text: Content of the file.
        """
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_vlfeat_format(self) -> None:
        """Verify that lines of 132 numbers are read and empty lines skipped."""
        self.write(line(KEYPOINT) + "\n" + line([1.0] + KEYPOINT[1:]))
        self.assertEqual(len(rs.read_features(self.path)), 2)

    def test_empty_file_has_no_keypoints(self) -> None:
        """Verify that an empty file has no keypoints."""
        self.write("")
        self.assertEqual(rs.read_features(self.path), [])

    def test_oxford_format_is_rejected_by_name(self) -> None:
        """Verify that the Oxford affine format fails with its name."""
        self.write(line(KEYPOINT[:3] + [0.5, 0.0] + KEYPOINT[4:]))
        with self.assertRaisesRegex(rs.TestingError, "Oxford"):
            rs.read_features(self.path)

    def test_wrong_count(self) -> None:
        """Verify that a line with the wrong number of values fails."""
        self.write(line(KEYPOINT[:-1]))
        with self.assertRaisesRegex(rs.TestingError, "131 numbers"):
            rs.read_features(self.path)

    def test_not_numbers(self) -> None:
        """Verify that a line with a value that is not a number fails."""
        self.write("x " + line(KEYPOINT[1:]))
        with self.assertRaisesRegex(rs.TestingError, "not a line of numbers"):
            rs.read_features(self.path)

    def test_sorted_by_x(self) -> None:
        """Verify that :func:`result_store.write_sorted` sorts by x."""
        self.write(line([30.0] + KEYPOINT[1:]) + line(KEYPOINT))
        out = os.path.join(self.dir.name, "sorted.sift")
        rs.write_sorted(rs.read_features(self.path), out)
        with open(out, encoding="utf-8") as f:
            self.assertEqual([float(r.split()[0]) for r in f], [10.5, 30.0])


class Stores(unittest.TestCase):
    """Creating, extending, replacing and opening result stores.

    Attributes:
        dir: Temporary stores directory.
        path: Path of the store ``atan2-fast+popsift-vlfeat`` in ``dir``.
    """

    def setUp(self) -> None:
        """Create the temporary stores directory."""
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "atan2-fast+popsift-vlfeat")

    def tearDown(self) -> None:
        """Remove the temporary stores directory."""
        self.dir.cleanup()

    def manifest(self, **changes: Any) -> dict[str, Any]:
        """Return the manifest of a PopSift run, with changes.

        Args:
            **changes: Manifest fields to add or replace.

        Returns:
            The manifest.
        """
        m = {
            "format": rs.FORMAT,
            "name": "atan2-fast+popsift-vlfeat",
            "label": "fast atan2",
            "configuration": "popsift-vlfeat",
            "command": "popsift-demo -i {image}",
            "build": {"PopSift_TEST_WITH_VL_ATAN2": "ON"},
        }
        m.update(changes)
        return m

    def test_create_and_extend(self) -> None:
        """Verify that a second image set of the same run extends the store."""
        rs.Store.create(self.path, self.manifest(), "oxford/boat")
        store = rs.Store.create(self.path, self.manifest(), "handcrafted")
        self.assertEqual(store.manifest["image_sets"], ["handcrafted", "oxford/boat"])
        self.assertEqual(rs.Store.open(self.path).label, "fast atan2")

    def test_label_defaults_to_name(self) -> None:
        """Verify that a store without label is labelled by its name."""
        m = self.manifest()
        del m["label"]
        store = rs.Store.create(self.path, m, "handcrafted")
        self.assertEqual(store.label, store.name)

    def test_another_run_is_refused(self) -> None:
        """Verify that a store of another build is refused."""
        rs.Store.create(self.path, self.manifest(), "handcrafted")
        with self.assertRaisesRegex(rs.TestingError, "another run"):
            rs.Store.create(
                self.path,
                self.manifest(build={"PopSift_TEST_WITH_VL_ATAN2": "OFF"}),
                "handcrafted",
            )

    def test_another_run_replaces_with_replace(self) -> None:
        """Verify that ``replace`` empties the store of another run."""
        store = rs.Store.create(self.path, self.manifest(), "handcrafted")
        old = store.file("handcrafted", "box.pgm")
        os.makedirs(os.path.dirname(old))
        open(old, "w", encoding="utf-8").close()
        store = rs.Store.create(
            self.path,
            self.manifest(build={"PopSift_TEST_WITH_VL_ATAN2": "OFF"}),
            "oxford/boat",
            replace=True,
        )
        self.assertFalse(os.path.exists(old))
        self.assertEqual(store.manifest["image_sets"], ["oxford/boat"])

    def test_files_follow_the_set_label(self) -> None:
        """Verify that the folders of a store follow the image-set label."""
        store = rs.Store.create(self.path, self.manifest(), "oxford/boat")
        self.assertEqual(
            store.file("oxford/boat", "img1.ppm"),
            os.path.join(store.path, "oxford", "boat", "img1.sift"),
        )
        self.assertFalse(store.has_set("oxford/graf"))

    def test_foreign_store(self) -> None:
        """Verify that a store written by another tool is found and named."""
        os.makedirs(self.path)
        with open(os.path.join(self.path, rs.MANIFEST), "w", encoding="utf-8") as f:
            json.dump({"format": rs.FORMAT, "name": "other-tool"}, f)
        store = rs.find_store("atan2-fast+popsift-vlfeat", self.dir.name)
        if store is None:
            self.fail("the store is not found")
        self.assertEqual((store.name, store.label), ("other-tool", "other-tool"))
        self.assertIsNone(rs.find_store("missing", self.dir.name))

    def test_manifest_needs_format_and_name(self) -> None:
        """Verify that a manifest needs a format and a safe name."""
        os.makedirs(self.path)
        for manifest in (
            {"name": "x"},
            {"format": rs.FORMAT},
            {"format": rs.FORMAT, "name": "a b"},
        ):
            with open(os.path.join(self.path, rs.MANIFEST), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with self.assertRaises(rs.TestingError, msg=str(manifest)):
                rs.Store.open(self.path)


if __name__ == "__main__":
    unittest.main()
