"""Check public portfolio links, evidence and assets without starting applications."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    """Hash files in bounded memory, including optional private checkpoints."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prose(path: Path) -> str:
    """Exclude fenced code so examples do not create false links or headings."""
    lines, fence = [], None
    for line in path.read_text().splitlines():
        match = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if match:
            if fence is None:
                fence = match[1][0]
            elif match[1][0] == fence:
                fence = None
        elif fence is None:
            lines.append(line)
    return "\n".join(lines)


def anchors(path: Path) -> set[str]:
    """Resolve the repository's ATX headings with GitHub-style duplicate suffixes."""
    counts: dict[str, int] = {}
    result = set()
    for line in prose(path).splitlines():
        if not re.match(r"^#{1,6} ", line):
            continue
        title = re.sub(r"[*`]", "", re.sub(r"^#+\s+", "", line)).lower().strip()
        name = "".join(c for c in title if c.isalnum() or c in " -_").replace(" ", "-")
        count = counts.get(name, 0)
        counts[name] = count + 1
        result.add(name + (f"-{count}" if count else ""))
    return result


def documentation() -> dict:
    """Reject missing, ignored, outside-repository or broken-anchor references."""
    eligible = set(
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    references = 0
    documents = [
        ROOT / "AGENTS.md",
        ROOT / "README.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    for path in documents:
        assert len(path.read_text().splitlines()) < 250, path
        text = prose(path)
        links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", text)
        links += re.findall(r'(?:href|src)="([^"]+)"', text)
        for link in links:
            if "://" in link or link.startswith(("mailto:", "data:")):
                continue
            target, _, fragment = unquote(link.strip("<>")).partition("#")
            selected = (path.parent / target).resolve() if target else path
            relative = str(selected.relative_to(ROOT))
            assert selected.exists(), (path, link, "missing")
            if selected.is_file():
                assert relative in eligible, (path, link, "ignored/untracked target")
            else:
                assert any(name.startswith(relative + "/") for name in eligible)
            if fragment and selected.suffix == ".md":
                assert fragment in anchors(selected), (path, link, "anchor")
            references += 1
    readme = (ROOT / "README.md").read_text()
    assert len(re.findall(r'<img src="docs/assets/screenshots/', readme)) == 4
    return {
        "markdown_files": len(documents),
        "relative_references": references,
        "readme_lines": len(readme.splitlines()),
        "readme_screenshots": 4,
    }


def assets() -> dict:
    """Verify editable diagrams, chart hashes and ten raw application captures."""
    base = ROOT / "docs/assets"
    diagrams = base / "diagrams"
    assert len(list(diagrams.glob("*.mmd"))) == len(list(diagrams.glob("*.svg"))) == 5
    for path in diagrams.glob("*.svg"):
        root = ET.parse(path).getroot()
        assert "viewBox" in root.attrib and "aria" in path.read_text()
        assert not root.findall(".//{*}script") and not root.findall(
            ".//{*}foreignObject"
        )
    diagram_manifest = json.loads((diagrams / "manifest.json").read_text())
    assert (
        digest(ROOT / "scripts/render_portfolio_diagrams.py")
        == diagram_manifest["generator_sha256"]
    )
    for name, expected in diagram_manifest["files"].items():
        assert digest(diagrams / name) == expected, name
    charts = base / "charts"
    chart_manifest = json.loads((charts / "manifest.json").read_text())
    assert digest(ROOT / chart_manifest["source"]) == chart_manifest["source_sha256"]
    assert (
        digest(ROOT / "scripts/build_portfolio_charts.py")
        == chart_manifest["generator_sha256"]
    )
    assert len(chart_manifest["outputs"]) == 10
    for name, expected in chart_manifest["outputs"].items():
        assert digest(charts / name) == expected, name
    captures = json.loads((base / "screenshots/manifest.json").read_text())
    assert len(captures["captures"]) == 10
    assert {r["file"] for r in captures["captures"] if "mode" not in r} == {
        "overview.png",
        "fraud-prediction.png",
        "transactions.png",
        "review-queue.png",
    }
    assert {r["mode"] for r in captures["captures"] if "mode" in r} == {
        "global",
        "transaction",
        "fraud",
        "entity",
        "community",
        "temporal",
    }
    for row in captures["captures"]:
        path = base / "screenshots" / row["file"]
        assert digest(path) == row["sha256"]
        assert struct.unpack(">II", path.read_bytes()[16:24]) == (2400, 1500)
        if "mode" in row:
            assert row["nodes"] > 0 and row["edges"] > 0
    for name, expected in captures["synthetic_inputs"].items():
        assert digest(base / "data" / name) == expected
    rows = []
    for name in captures["synthetic_inputs"]:
        with (base / "data" / name).open() as stream:
            rows.extend(csv.DictReader(stream))
    assert len(rows) == len({row["TransactionID"] for row in rows}) == 49
    assert all(
        int(row["TransactionID"]) >= 9_700_000_000 and "isFraud" not in row
        for row in rows
    )
    return {
        "editable_diagrams": 5,
        "chart_pairs": 5,
        "actual_screenshots": 10,
        "graph_modes": 6,
        "published_synthetic_rows": 49,
    }


def evidence(local: bool) -> dict:
    """Check populations and optionally reconcile local aggregate sources."""
    data = json.loads((ROOT / "docs/assets/data/portfolio-metrics.json").read_text())
    assert all(row["rows"] == 29527 for row in data["comparison"])
    assert data["heldout"]["rows"] == 88581
    assert data["capacity"][-1]["sustainable_under_target"] is False
    checked = 0
    if local:
        for source in data["sources"].values():
            assert digest(ROOT / source["path"]) == source["sha256"]
            checked += 1
        comparison = json.loads(
            (ROOT / data["sources"]["comparison"]["path"]).read_text()
        )
        for row in data["comparison"]:
            model = comparison["models"][row["model"]]
            assert row["calibration"] == model["selected_calibration"]
            assert row["threshold"] == model["selected_operating_point"]["threshold"]
            for key in row.keys() - {"model", "calibration", "threshold"}:
                assert row[key] == model["final_selected"][key]
        for name in ("before", "after"):
            original = json.loads((ROOT / data["sources"][name]["path"]).read_text())
            for public, source in zip(
                data["performance"][name]["sequential"],
                original["sequential"],
                strict=True,
            ):
                assert all(public[key] == source[key] for key in public)
            means = data["performance"][name]["batch256_stage_mean_ms"]
            assert all(
                value == original["stage_ms_by_batch"]["256"][key]["mean"]
                for key, value in means.items()
            )
            for public, source in zip(
                data["performance"][name]["concurrent"],
                original["concurrent"],
                strict=True,
            ):
                assert all(public[key] == source[key] for key in public)
        heldout = json.loads((ROOT / data["sources"]["heldout"]["path"]).read_text())
        assert all(
            value == heldout["metrics"][key] for key, value in data["heldout"].items()
        )
        capacity = json.loads((ROOT / data["sources"]["capacity"]["path"]).read_text())
        for public, source in zip(data["capacity"], capacity["sustained"], strict=True):
            assert all(public[key] == source[key] for key in public)
    return {"local_aggregate_sources_checked": checked}


def preservation(path: Path | None) -> dict:
    """Verify original implementation/locks, frozen artifacts and stash if requested."""
    if path is None:
        return {"private_baseline": "not requested"}
    baseline = json.loads(path.read_text())
    for name, expected in {**baseline["protected"], **baseline["frozen"]}.items():
        assert digest(ROOT / name) == expected, name
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    stash = subprocess.check_output(["git", "stash", "list"], cwd=ROOT, text=True)
    assert branch == baseline["branch"] and stash == baseline["stash"]
    return {
        "protected_files_unchanged": len(baseline["protected"]),
        "frozen_hashes_unchanged": len(baseline["frozen"]),
        "stash_preserved": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-evidence", action="store_true")
    parser.add_argument("--private-baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        **documentation(),
        **assets(),
        **evidence(args.local_evidence),
        **preservation(args.private_baseline),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
