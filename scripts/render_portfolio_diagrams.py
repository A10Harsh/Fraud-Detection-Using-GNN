"""Render the five portfolio Mermaid sources with a shared, reproducible theme."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "docs/assets/diagrams"


def render(renderer: Path, browser: Path) -> None:
    """Render local sources only; neither browser nor project packages are installed.

    Use Mermaid CLI 11.12.0 and an existing Chromium browser. The browser path is
    a command argument so machine-specific locations never enter tracked assets.
    """
    if not renderer.is_file() or not browser.is_file():
        raise ValueError("Provide existing Mermaid CLI and Chromium executable paths")
    with tempfile.TemporaryDirectory(prefix="portfolio-render-") as directory:
        config = Path(directory) / "puppeteer.json"
        config.write_text(json.dumps({"executablePath": str(browser)}))
        for source in sorted(DIAGRAMS.glob("*.mmd")):
            subprocess.run(
                [
                    str(renderer),
                    "--input",
                    str(source),
                    "--output",
                    str(source.with_suffix(".svg")),
                    "--configFile",
                    str(DIAGRAMS / "mermaid-config.json"),
                    "--puppeteerConfigFile",
                    str(config),
                    "--backgroundColor",
                    "white",
                    "--width",
                    "1800",
                    "--svgId",
                    source.stem,
                ],
                check=True,
            )
    record_manifest(renderer, browser)


def record_manifest(renderer: Path, browser: Path) -> None:
    """Record local renderer versions and hashes without machine-specific paths."""
    files = sorted([*DIAGRAMS.glob("*.mmd"), *DIAGRAMS.glob("*.svg")])
    files.append(DIAGRAMS / "mermaid-config.json")
    manifest = {
        "mermaid_cli": subprocess.check_output(
            [str(renderer), "--version"], text=True
        ).strip(),
        "browser": subprocess.check_output(
            [str(browser), "--version"], text=True
        ).strip(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    (DIAGRAMS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--browser", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.renderer.resolve(), arguments.browser.resolve())
