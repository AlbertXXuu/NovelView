"""Download and verify the four P12 archives, or install local copies offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

DEFAULT = Path("weights/p12")
INDEX = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
RELEASE = "https://github.com/AlbertXXuu/NovelView/releases/download/" + INDEX["tag"]
FILES = {k: v for pack in INDEX["archives"].values() for k, v in pack["files"].items()}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder):
    for name, checksum in FILES.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run python -m novel_view.p12.weights first.")
        if digest(path) != checksum:
            raise ValueError(f"Checksum mismatch for {path}. Install into a fresh directory.")
    return folder / "model.pt"


def install(folder, offline=None):
    if folder.exists():
        return verify(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".novelview-") as tmp:
        staging = Path(tmp) / "verified"
        staging.mkdir()

        def unpack(name):
            record = INDEX["archives"][name]
            if offline is not None:
                source = offline / name
            else:
                source = Path(tmp) / name
                print(f"Downloading {name} ...", flush=True)
                request = Request(f"{RELEASE}/{name}", headers={"User-Agent": "NovelView-P12"})
                with urlopen(request, timeout=120) as response, source.open("xb") as output:
                    shutil.copyfileobj(response, output)
            if source.stat().st_size != record["size"] or digest(source) != record["sha256"]:
                raise ValueError(f"Invalid archive {name}. Please download it again.")
            # The manifest specifies every output path. Never unpack arbitrary ZIP names.
            with ZipFile(source) as archive:
                for member in record["files"]:
                    with archive.open(member) as data, (staging / member).open("xb") as dest:
                        shutil.copyfileobj(data, dest)
                notices = staging / "licenses" / name.removesuffix(".zip")
                notices.mkdir(parents=True)
                for member in ("LICENSE-MIT.txt", "LICENSE-Apache-2.0.txt",
                               "LICENSE-torchvision.txt", "THIRD_PARTY.md"):
                    (notices / member).write_bytes(archive.read("licenses/" + member))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(unpack, INDEX["archives"]))
        verify(staging)
        if folder.exists():
            return verify(folder)
        staging.rename(folder)
    return folder / "model.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Use the four local ZIPs without network access.")
    parser.add_argument("--weights", type=Path, default=DEFAULT, help="Destination or existing verified directory.")
    parser.add_argument("--check", action="store_true", help="Verify an existing installation only.")
    args = parser.parse_args()
    try:
        if args.check:
            verify(args.weights)
        else:
            install(args.weights, args.from_dir)
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        parser.exit(1, f"NovelView: {exc}\n")
    print(f"Verified {len(FILES)} files in {args.weights}")


if __name__ == "__main__":
    main()
