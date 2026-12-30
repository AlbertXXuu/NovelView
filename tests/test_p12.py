"""Small offline checks for the public P12 entry points."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

from novel_view.camera import parse_camera
from novel_view.p12 import __main__ as cli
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


class PredictionExport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "desk"
        self.args = SimpleNamespace(output=self.output, threads=1, refit=None, weights=None,
                                    image=ROOT / "docs/p12/source.png",
                                    camera=ROOT / "examples/p12/desk.json")
        # Keep the real CLI, image encoders and filesystem, without downloading weights.
        self.enterContext(patch.object(cli, "verify"))
        self.enterContext(patch.object(cli, "ViewSynthesizer"))
        self.frames = [Image.new("RGB", (160, 120))]
        self.enterContext(patch.object(cli, "render", return_value=self.frames))
        self.enterContext(patch.object(torch, "set_num_threads"))
        self.enterContext(patch.object(torch, "set_default_device"))

    def test_failed_gif_can_retry_same_output(self):
        save = Image.Image.save

        def fail_gif(image, path, **kwargs):
            if path.name == "demo.gif":
                raise OSError("Injected write failure")
            save(image, path, **kwargs)

        with patch.object(Image.Image, "save", fail_gif):
            with self.assertRaisesRegex(OSError, "Injected write failure"):
                cli.run(self.args)
        self.assertEqual(list(self.root.iterdir()), [])
        cli.run(self.args)
        self.assertTrue((self.output / "manifest.json").is_file())
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_missing_frame_is_not_published(self):
        save = Image.Image.save

        def skip_frame(image, path, **kwargs):
            if path.name != "frame-000.png":
                save(image, path, **kwargs)

        with patch.object(Image.Image, "save", skip_frame):
            with self.assertRaises((OSError, ValueError)):
                cli.run(self.args)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_truncated_manifest_is_not_published(self):
        def truncate(path, text, encoding):
            return path.write_bytes(text[:12].encode(encoding))

        with patch.object(Path, "write_text", truncate):
            with self.assertRaises(ValueError):
                cli.run(self.args)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_coalesced_gif_preserves_pngs_and_pose_timing(self):
        self.args.camera = ROOT / "docs/p12/camera.json"
        self.frames *= 24
        cli.run(self.args)
        info = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(info["target_from_source"]), 24)
        self.assertEqual(len(info["frame_files"]), 24)
        self.assertEqual(len(list((self.output / "frames").glob("*.png"))), 24)
        self.assertEqual(info["gif_durations_ms"], [2400])

    def test_empty_directory_created_during_export_is_preserved(self):
        save = Image.Image.save

        def collide(image, path, **kwargs):
            if path.name == "demo.gif":
                self.output.mkdir()
            save(image, path, **kwargs)

        with patch.object(Image.Image, "save", collide):
            with self.assertRaises(FileExistsError):
                cli.run(self.args)
        self.assertEqual(list(self.root.iterdir()), [self.output])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_existing_output_is_untouched(self):
        self.output.mkdir()
        sentinel = self.output / "manifest.json"
        sentinel.write_bytes(b"existing result")
        with self.assertRaisesRegex(ValueError, "Choose a new output directory"):
            cli.run(self.args)
        self.assertEqual(list(self.output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"existing result")
