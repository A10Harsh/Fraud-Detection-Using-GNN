"""Fail CI on critical or fixable high vulnerabilities; report all remaining highs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def check(path: Path) -> None:
    """Keep unfixed HIGH findings visible; they still require owner risk review."""
    report = json.loads(path.read_text())
    results = report.get("Results")
    if (
        report.get("SchemaVersion") != 2
        or not isinstance(results, list)
        or not any(
            isinstance(result, dict) and result.get("Class") in {"os-pkgs", "lang-pkgs"}
            for result in results
        )
    ):
        raise ValueError("Invalid Trivy report; refusing an empty scan result")
    findings = [
        item
        for result in report.get("Results", [])
        for item in result.get("Vulnerabilities", []) or []
        if item["Severity"] in {"HIGH", "CRITICAL"}
    ]
    blocked = [
        item
        for item in findings
        if item["Severity"] == "CRITICAL" or item.get("FixedVersion")
    ]
    print(f"{path}: {len(findings)} HIGH/CRITICAL findings, {len(blocked)} blocking")
    for item in findings:
        print(
            item["Severity"],
            item.get("VulnerabilityID", "unknown"),
            item.get("PkgName", "unknown"),
            item.get("InstalledVersion", "unknown"),
            "fixed=" + (item.get("FixedVersion") or "unavailable"),
        )
    if blocked:
        raise RuntimeError("Critical or fixable HIGH vulnerabilities block publishing")
    if findings:
        print("Unfixed HIGH findings remain OPEN; publishing requires owner review.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: check_image_scan.py REPORT.json [REPORT.json ...]")
    for argument in sys.argv[1:]:
        check(Path(argument))
