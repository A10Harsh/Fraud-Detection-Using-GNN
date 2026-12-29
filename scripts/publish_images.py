"""Stage and scan exact CPU images before publishing immutable GHCR references."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def digest(reference: str) -> str | None:
    """Resolve a remote manifest; registry errors must not authorize tag replacement."""
    result = subprocess.run(
        [
            "docker",
            "buildx",
            "imagetools",
            "inspect",
            reference,
            "--format",
            "{{json .Manifest}}",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        if any(
            term in result.stderr.lower() for term in ("not found", "manifest unknown")
        ):
            return None
        raise RuntimeError("Registry lookup failed; refusing to overwrite any tag")
    return json.loads(result.stdout)["digest"]


def scan(reference: str, report: Path, platform: str | None = None) -> None:
    """Apply the same vulnerability policy to the actual image about to be pushed."""
    from check_image_scan import check

    subprocess.run(
        [
            "trivy",
            "image",
            "--scanners",
            "vuln",
            "--severity",
            "HIGH,CRITICAL",
            "--ignore-unfixed=false",
            "--format",
            "json",
            "--output",
            str(report),
            *(["--platform", platform] if platform else []),
            reference,
        ],
        check=True,
    )
    check(report)


def stage(
    image: str, service: str, sha: str, directory: Path
) -> list[tuple[str, str | None]]:
    """Load each architecture locally, reusing existing immutable child tags."""
    staged = []
    for architecture in ("amd64", "arm64"):
        reference = f"{image}:sha-{sha}-{architecture}"
        existing = digest(reference)
        if existing:
            selected = image + "@" + existing
            subprocess.run(
                ["docker", "pull", "--platform", "linux/" + architecture, selected],
                check=True,
            )
        else:
            selected = reference
            subprocess.run(
                [
                    "docker",
                    "buildx",
                    "build",
                    "--platform",
                    "linux/" + architecture,
                    "--load",
                    "--provenance=false",
                    "--file",
                    f"docker/Dockerfile.{service}",
                    "--label",
                    "org.opencontainers.image.revision=" + sha,
                    "--label",
                    "org.opencontainers.image.source=https://github.com/"
                    + os.environ["GITHUB_REPOSITORY"].lower(),
                    "--tag",
                    reference,
                    ".",
                ],
                check=True,
            )
        scan(selected, directory / f"{service}-{architecture}.json")
        staged.append((reference, existing))
    return staged


def main() -> None:
    """Run only in the protected, CI-gated publishing job; no deployment is implied."""
    repository = os.environ["GITHUB_REPOSITORY"].lower()
    sha = os.environ["GITHUB_SHA"]
    release = os.getenv("RELEASE_TAG", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or (
        release and not re.fullmatch(r"v\d+\.\d+\.\d+", release)
    ):
        raise ValueError("Invalid immutable publishing reference")
    images = {
        service: f"ghcr.io/{repository}-{service}"
        for service in ("api", "dashboard", "mlflow")
    }
    existing = {
        service: digest(f"{image}:sha-{sha}") for service, image in images.items()
    }
    releases = {
        service: digest(image + ":" + release) if release else None
        for service, image in images.items()
    }
    for service, recorded in releases.items():
        if recorded is not None and recorded != existing[service]:
            raise RuntimeError("Release tag already exists with another digest")

    # Every missing manifest is built/scanned before the first registry mutation.
    # --load intentionally avoids a rebuild between inspection and push. Source
    # labels remain; signed attestations are a separate future supply-chain gate.
    with tempfile.TemporaryDirectory(prefix="fraud-publish-scan-") as temporary:
        # An immutable SHA may predate today's advisory database. Recheck both
        # architectures before reusing it for a new release alias.
        for service, recorded in existing.items():
            if recorded is not None:
                for architecture in ("amd64", "arm64"):
                    scan(
                        images[service] + "@" + recorded,
                        Path(temporary) / f"{service}-{architecture}.json",
                        "linux/" + architecture,
                    )
        staged = {
            service: stage(image, service, sha, Path(temporary))
            for service, image in images.items()
            if existing[service] is None
        }
        for service, children in staged.items():
            image = images[service]
            descriptors = []
            for reference, recorded in children:
                if recorded is None:
                    subprocess.run(["docker", "push", reference], check=True)
                    recorded = digest(reference)
                if recorded is None:
                    raise RuntimeError("Published child digest could not be verified")
                descriptors.append(image + "@" + recorded)
            subprocess.run(
                [
                    "docker",
                    "buildx",
                    "imagetools",
                    "create",
                    "--tag",
                    f"{image}:sha-{sha}",
                    *descriptors,
                ],
                check=True,
            )
            existing[service] = digest(f"{image}:sha-{sha}")
            if existing[service] is None:
                raise RuntimeError("Published manifest digest could not be verified")
        for service, image in images.items():
            if release and releases[service] is None:
                subprocess.run(
                    [
                        "docker",
                        "buildx",
                        "imagetools",
                        "create",
                        "--tag",
                        image + ":" + release,
                        image + "@" + existing[service],
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
