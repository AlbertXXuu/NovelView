"""Render NovelView P12 predictions from one RGB image and a camera track."""

import argparse
import errno
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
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


def _publish_new(staged, output):
    """Install the whole directory in one operation, even when exporters race."""
    if os.name == "nt":
        staged.rename(output)  # Windows rename refuses an existing destination.
        return

    # Ordinary POSIX rename can replace an empty directory, even after an
    # existence check. Require the OS's exclusive variant at the commit point.
    from ctypes import CDLL, c_char_p, c_int, c_uint, get_errno

    libc = CDLL(None, use_errno=True)
    source, destination = os.fsencode(staged), os.fsencode(output)
    if sys.platform == "linux" and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [c_int, c_char_p, c_int, c_char_p, c_uint]
        at_fdcwd, rename_noreplace = -100, 1
        result = rename(at_fdcwd, source, at_fdcwd, destination, rename_noreplace)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [c_char_p, c_char_p, c_uint]
        rename_excl = 4
        result = rename(source, destination, rename_excl)
    else:
        raise OSError(errno.ENOSYS, "Exclusive directory rename unavailable", str(output))
    if result:
        code = get_errno()
        raise OSError(code, os.strerror(code), str(output))


def _check_png(path, expected):
    with Image.open(path, formats=["PNG"]) as saved:
        if saved.size != expected.size or saved.mode != "RGB" or saved.tobytes() != expected.tobytes():
            raise ValueError(f"Invalid exported image: {path.name}")


def _write_export(staged, image, frames, info):
    (staged / "frames").mkdir(parents=True)
    image.save(staged / "source.png")
    for name, frame in zip(info["frame_files"], frames, strict=True):
        frame.save(staged / name)
    duration = info["frame_duration_ms"]
    frames[0].save(staged / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=duration, loop=0)

    # Decode every GIF frame. Identical poses can coalesce into longer frames.
    times = []
    with Image.open(staged / "demo.gif", formats=["GIF"]) as replay:
        for i in range(replay.n_frames):
            replay.seek(i)
            replay.load()
            if replay.size != image.size:
                raise ValueError("Unexpected GIF dimensions.")
            times.append(replay.info["duration"])
    if any(t <= 0 or t % duration for t in times) or sum(times) != duration * len(frames):
        raise ValueError("Unexpected GIF duration.")
    info["gif_durations_ms"] = times
    manifest = staged / "manifest.json"
    manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if json.loads(manifest.read_text(encoding="utf-8")) != info:
        raise ValueError("Unexpected export manifest.")
    _check_png(staged / "source.png", image)
    for name, frame in zip(info["frame_files"], frames, strict=True):
        _check_png(staged / name, frame)


def run(args):
    if os.path.lexists(args.output):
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
    source_k, target_k, poses = camera
    paths = [f"frames/frame-{i:03d}.png" for i in range(len(poses))]
    info = {
        "model": INDEX["tag"],
        "refit_sha256": digest(args.refit) if args.refit else None,
        "input_sha256": sha256(image_bytes).hexdigest(),
        "camera_input_sha256": sha256(camera_bytes).hexdigest(),
        "frame_files": paths,
        "frame_duration_ms": 100,
        "size": list(image.size),
        "source_intrinsics": source_k.tolist(),
        "target_intrinsics": target_k.tolist(),
        "target_from_source": poses.tolist(),
        "cpu_threads": args.threads,
        "load_seconds": t1 - t0,
        "render_seconds": t2 - t1,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".novelview-") as tmp:
        staged = Path(tmp) / "export"
        _write_export(staged, image, frames, info)
        _publish_new(staged, args.output)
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
