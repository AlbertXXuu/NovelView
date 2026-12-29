"""Render NovelView P12 predictions from one RGB image and a camera track."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from ..camera import parse_camera
from .model import ViewSynthesizer
from .weights import DEFAULT, INDEX, digest, verify


def render(model, image, source_k, target_k, transforms):
    """Batch up to eight poses. Match the original full forward path on CPU."""
    rgb = np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1))
    frames = []
    with torch.no_grad():
        for i in range(0, len(transforms), 8):
            pose = transforms[i:i + 8].contiguous()
            batch = len(pose)
            source = torch.from_numpy(np.repeat(rgb[None], batch, axis=0).astype(np.float32) / 255.0)
            values = model.predict(source, source_k.repeat(batch, 1, 1),
                                   target_k[i:i + batch].contiguous(), pose)
            if values.shape != source.shape or not torch.isfinite(values).all():
                raise ValueError("Invalid RGB prediction.")
            if (values < 0).any() or (values > 1).any():
                raise ValueError("Predicted RGB must be in [0, 1].")
            # Round in float64 to preserve which side of an 8-bit midpoint a float32 value lies on.
            pixels = values.double().mul(255).round().to(torch.uint8)
            frames.extend(Image.fromarray(q.numpy()) for q in pixels.permute(0, 2, 3, 1))
    return frames


def run(args):
    if args.output.exists():
        raise ValueError("Choose a new output directory.")
    if args.threads < 1:
        raise ValueError("The CPU thread count must be positive.")
    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    image_bytes, camera_bytes = args.image.read_bytes(), args.camera.read_bytes()
    camera = parse_camera(camera_bytes)
    with Image.open(BytesIO(image_bytes)) as src:
        image = src.convert("RGB").resize((160, 120), Image.Resampling.BILINEAR)
    config = verify(args.weights)
    t0 = perf_counter()
    model = ViewSynthesizer()
    model.load_model(config)
    if args.refit:
        from .policy12 import Radiance
        state = torch.load(args.refit, weights_only=True, map_location="cpu")
        model.network.radiance = Radiance(state).eval()
    t1 = perf_counter()
    frames = render(model, image, *camera)
    t2 = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.output / "frames"
    folder.mkdir()
    image.save(args.output / "source.png")
    paths = []
    for i, frame in enumerate(frames):
        name = f"frames/frame-{i:03d}.png"
        frame.save(args.output / name)
        paths.append(name)
    frames[0].save(args.output / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=100, loop=0)
    # PNGs always preserve the original pose order, even if GIF frames coalesce.
    with Image.open(args.output / "demo.gif") as replay:
        times = []
        for i in range(replay.n_frames):
            replay.seek(i)
            times.append(replay.info["duration"])
    if sum(times) != 100 * len(paths):
        raise ValueError("Unexpected GIF duration.")
    source_k, target_k, poses = camera
    info = {
        "model": INDEX["tag"],
        "refit_sha256": digest(args.refit) if args.refit else None,
        "input_sha256": sha256(image_bytes).hexdigest(),
        "camera_input_sha256": sha256(camera_bytes).hexdigest(),
        "frame_files": paths,
        "frame_duration_ms": 100,
        "gif_durations_ms": times,
        "size": list(image.size),
        "source_intrinsics": source_k.tolist(),
        "target_intrinsics": target_k.tolist(),
        "target_from_source": poses.tolist(),
        "cpu_threads": args.threads,
        "load_seconds": t1 - t0,
        "render_seconds": t2 - t1,
    }
    (args.output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"P12: {len(paths)} frame(s), load {t1-t0:.3f}s, render {t2-t1:.3f}s. Output: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("examples/p12/source.png"))
    parser.add_argument("--camera", type=Path, default=Path("docs/p12/camera.json"))
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--refit", type=Path, help="Use a trusted local field from novel_view.p12.train.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"NovelView P12: {exc}\n")


if __name__ == "__main__":
    main()
