"""Generate novel-view RGB frames from one photo and a camera path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from .model.model import ViewSynthesizer


MODEL_DIR = Path(__file__).with_name("model")
CONFIG_SHA256 = "fa7ffbca306701930b7bc5b13df451bede2f7aef0cb4ca3e4487e583d90e1475"
WEIGHTS_SHA256 = "b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_camera(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    source = torch.as_tensor(data["source_intrinsics"], dtype=torch.float32)
    target = torch.as_tensor(data["target_intrinsics"], dtype=torch.float32)
    transforms = torch.as_tensor(data["target_from_source"], dtype=torch.float32)
    if transforms.shape == (4, 4):
        transforms = transforms.unsqueeze(0)
    if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[-2:] != (4, 4):
        raise ValueError("target_from_source needs a 4×4 matrix or a nonempty list of them.")
    if source.shape != (3, 3):
        raise ValueError("source_intrinsics needs one 3×3 matrix.")
    if target.shape == (3, 3):
        target = target.expand(len(transforms), -1, -1)
    if target.shape != (len(transforms), 3, 3):
        raise ValueError("target_intrinsics needs a 3×3 matrix for every pose, or one shared matrix.")
    for intrinsics in (source.unsqueeze(0), target):
        if (
            not torch.isfinite(intrinsics).all()
            or not (intrinsics[:, 0, 0] > 0).all()
            or not (intrinsics[:, 1, 1] > 0).all()
            or not torch.allclose(intrinsics[:, 2], intrinsics.new_tensor([0, 0, 1]).expand_as(intrinsics[:, 2]))
            or (torch.linalg.det(intrinsics).abs() <= 1e-12).any()
        ):
            raise ValueError("Intrinsics must be finite invertible pinhole camera matrices.")
    rotation = transforms[:, :3, :3]
    if (
        not torch.isfinite(transforms).all()
        or not torch.allclose(transforms[:, 3], transforms.new_tensor([0, 0, 0, 1]).expand_as(transforms[:, 3]))
        or not torch.allclose(rotation @ rotation.mT, torch.eye(3).expand_as(rotation), atol=1e-4)
        or not torch.allclose(torch.linalg.det(rotation), torch.ones(len(rotation)), atol=1e-4)
    ):
        raise ValueError("target_from_source must contain finite rigid transforms.")
    return source, target.contiguous(), transforms.contiguous()


def render_track(network, image, source_k, target_k, poses):
    width, height = image.size
    data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    source = data.reshape(height, width, 3).permute(2, 0, 1).float().div_(255).unsqueeze(0)
    pictures = []
    with torch.inference_mode():
        depth = network.estimate_depth(source)
        for index in range(0, len(poses), 8):
            batch_poses = poses[index:index + 8]
            count = len(batch_poses)
            pixels, _ = network.render(
                source.expand(count, -1, -1, -1),
                depth.expand(count, -1, -1),
                source_k.expand(count, -1, -1),
                target_k[index:index + count],
                batch_poses,
            )
            if not torch.isfinite(pixels).all():
                raise ValueError("The model produced nonfinite pixel values.")
            images = pixels.mul(255).round().byte().permute(0, 2, 3, 1)
            pictures.extend(Image.fromarray(view.numpy()) for view in images)
    return pictures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="One local RGB photo.")
    parser.add_argument("--camera", required=True, type=Path, help="Camera JSON for one pose or a path.")
    parser.add_argument("--output", required=True, type=Path, help="An empty or new output directory.")
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("NOVELVIEW_MODEL_DIR", MODEL_DIR),
                        help="Directory containing the frozen model.pt and depth_weights.pth.")
    parser.add_argument("--threads", type=int, default=1, help="Number of CPU threads, default 1.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty.")
    try:
        torch.set_default_device("cpu")
        torch.set_num_threads(args.threads)
        camera = load_camera(args.camera)
        with Image.open(args.image) as original:
            source_image = original.convert("RGB").resize((160, 120), Image.Resampling.BILINEAR)
        config = args.model_dir / "model.pt"
        weights = args.model_dir / "depth_weights.pth"
        if not config.is_file() or not weights.is_file():
            raise ValueError("Provide a model.pt and depth_weights.pth pair in --model-dir. See README.md.")
        if sha256(config) != CONFIG_SHA256 or sha256(weights) != WEIGHTS_SHA256:
            raise ValueError("The configuration or weight file SHA-256 differs from the frozen model.")
        started = perf_counter()
        model = ViewSynthesizer()
        model.load_model(config)
        load_seconds = perf_counter() - started
        started = perf_counter()
        frames = render_track(model.network, source_image, *camera)
        render_seconds = perf_counter() - started
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f"NovelView: {error}\n")

    frames_dir = args.output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=False)
    source_image.save(args.output / "source.png")
    frame_files = [f"frames/frame-{index:03d}.png" for index in range(len(frames))]
    for filename, frame in zip(frame_files, frames):
        frame.save(args.output / filename)
    frames[0].save(args.output / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=100, loop=0)
    source_k, target_k, transforms = camera
    manifest = {
        "format_version": 1,
        "source_image": "source.png",
        "input_sha256": sha256(args.image),
        "camera_input_sha256": sha256(args.camera),
        "frame_files": frame_files,
        "frame_duration_ms": 100,
        "size": [160, 120],
        "source_intrinsics": source_k.tolist(),
        "target_intrinsics": target_k.tolist(),
        "target_from_source": transforms.tolist(),
        "model_config_sha256": CONFIG_SHA256,
        "weights_sha256": WEIGHTS_SHA256,
        "cpu_threads": args.threads,
        "load_seconds": load_seconds,
        "render_seconds": render_seconds,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(frames)} frame(s); CPU load {load_seconds:.3f}s, render {render_seconds:.3f}s.")
    print(f"Frames, GIF and camera manifest: {args.output.resolve()}")


if __name__ == "__main__":
    main()
