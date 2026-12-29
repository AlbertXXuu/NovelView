"""Small offline checks for the public P12 entry points."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch
from PIL import Image

from novel_view.camera import parse_camera
from novel_view.p12 import weights
from novel_view.p12.__main__ import render


ROOT = Path(__file__).resolve().parents[1]


class PublicExamples(unittest.TestCase):
    def test_sample_cameras(self):
        for path, count in (("examples/p12/desk.json", 1), ("examples/p12/one.json", 1),
                            ("docs/p12/camera.json", 24)):
            with self.subTest(path=path):
                source, targets, poses = parse_camera((ROOT / path).read_bytes())
                self.assertEqual(source.shape, (3, 3))
                self.assertEqual(targets.shape, (count, 3, 3))
                self.assertEqual(poses.shape, (count, 4, 4))

    def test_midpoint_and_last_batch(self):
        # Float32 multiplication by 255 would turn the first value into exactly 0.5.
        # The stored float is just above the midpoint, so it should round up.
        source, targets, poses = parse_camera((ROOT / "docs/p12/camera.json").read_bytes())
        model = Mock()
        model.predict.side_effect = lambda image, *_: torch.full_like(image, 0.5 / 255)
        frames = render(model, Image.new("RGB", (1, 1)), source, targets[:9], poses[:9])
        self.assertEqual([call.args[0].size(0) for call in model.predict.call_args_list], [8, 1])
        self.assertEqual([frame.getpixel((0, 0)) for frame in frames], [(1, 1, 1)] * 9)

    def test_bad_archive_leaves_destination_available_for_retry(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            for name in weights.INDEX["archives"]:
                (path / name).write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Invalid archive"):
                weights.install(path / "model", offline=path)
            self.assertFalse((path / "model").exists())

    def test_existing_model_is_never_overwritten(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            data = path / next(iter(weights.FILES))
            data.write_bytes(b"local checkpoint")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                weights.install(path)
            self.assertEqual(data.read_bytes(), b"local checkpoint")
