"""Optional host-side download of hash-verified locked Linux serving wheels."""

from __future__ import annotations

import argparse
import hashlib
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename


def cache(architecture: str, destination: Path, check_only: bool = False) -> None:
    """Select CPython 3.11 wheels for one Linux target; retain lockfile SHA checks."""
    machine = "aarch64" if architecture == "arm64" else "x86_64"
    platforms = [f"manylinux_2_{minor}_{machine}" for minor in range(36, 16, -1)]
    platforms += [f"manylinux2014_{machine}", f"linux_{machine}"]
    tags = list(cpython_tags((3, 11), platforms=platforms))
    tags += list(compatible_tags((3, 11), platforms=platforms))
    rank = {tag: position for position, tag in enumerate(tags)}
    lock = tomllib.loads(Path("docker/runtime/uv.lock").read_text())
    selected = []
    for package in lock["package"]:
        if "virtual" in package["source"]:
            continue
        candidates = []
        for wheel in package.get("wheels", []):
            filename = unquote(urlparse(wheel["url"]).path.rsplit("/", 1)[-1])
            supported = parse_wheel_filename(filename)[3] & rank.keys()
            if supported:
                candidates.append(
                    (min(rank[tag] for tag in supported), filename, wheel)
                )
        if not candidates:
            raise ValueError(f"No locked {architecture} wheel for {package['name']}")
        selected.append(min(candidates, key=lambda item: item[0]))
    if check_only:
        print(f"Locked compatible wheels: {len(selected)} for {architecture}")
        return
    destination.mkdir(parents=True, exist_ok=True)

    def download(item: tuple) -> None:
        _, filename, wheel = item
        target = destination / filename
        expected = wheel["hash"].removeprefix("sha256:")
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected
        ):
            return
        temporary = target.with_suffix(".download")
        with (
            urllib.request.urlopen(wheel["url"], timeout=300) as response,
            temporary.open("wb") as stream,
        ):
            while part := response.read(1024 * 1024):
                stream.write(part)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            temporary.unlink()
            raise ValueError("Locked wheel checksum mismatch")
        temporary.replace(target)
        print("Verified", filename, flush=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(download, selected))
    print(f"Verified {len(selected)} wheels for {architecture}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("arm64", "amd64"), required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cache(args.arch, Path("docker/wheelhouse"), args.check_only)
