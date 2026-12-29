"""Run an isolated frozen-E4 documentation demo; never attach existing databases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import httpx
from configure_compose import configure

from fraud_detection.dashboard.inputs import csv_bytes, parse_csv

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "docs/assets/data/demo-transactions.csv"


def records(contract: dict) -> list[dict]:
    """Invent 48 observations in 12 complete tied groups, without fraud labels."""
    rows = []
    for index in range(48):
        group, variant = divmod(index, 4)
        cluster = group % 3
        row = {name: None for name in contract["schema"]["properties"]}
        row.update(
            TransactionID=9_700_000_000 + index,
            TransactionDT=contract["history_offset"] + 1000 + group * 2000,
            TransactionAmt=[18.5, 125.0, 780.0, 2400.0][variant],
            identity_available=variant % 2 == 1,
            ProductCD=["W", "W", "C", "C"][variant],
            C1=[1.0, 3.0, 9.0, 18.0][variant],
            D1=[1.0, 2.0, 10.0, 25.0][variant],
            V13=[0.5, 2.0, 8.0, 16.0][variant],
            DeviceType="mobile" if variant % 2 else "desktop",
            card1=1000 if cluster == 0 else 9_000_001 + cluster,
            card2=200 + cluster,
            card3=150 + cluster,
            card4="visa" if cluster % 2 else "mastercard",
            card5=100 + cluster,
            card6="debit",
            addr1=800 + cluster,
            addr2=87,
            P_emaildomain=f"demo-{cluster}.example",
            R_emaildomain="merchant.example",
            DeviceInfo=f"synthetic-device-{cluster}",
            id_30=f"synthetic-os-{cluster}",
            id_31=f"synthetic-browser-{cluster}",
        )
        rows.append(row)
    return rows


def compose(project: str, state: Path) -> tuple[list[str], dict[str, str]]:
    """Restrict operations to a marked portfolio project and separate file secrets."""
    if not re.fullmatch(r"fraud-portfolio-[a-z0-9-]+", project):
        raise ValueError("Use a dedicated fraud-portfolio-* project name")
    environment = {
        **os.environ,
        "FRAUD_API_PORT": "31800",
        "FRAUD_DASHBOARD_PORT": "31851",
        "FRAUD_COMPOSE_SECRETS_DIR": str(state / "secrets"),
        "FRAUD_BUNDLE_PATH": str(ROOT / "artifacts/phase14/e4_inference_bundle.zip"),
    }
    command = [
        "docker",
        "compose",
        "--env-file",
        str(ROOT / ".env.compose.example"),
        "-p",
        project,
        "-f",
        str(ROOT / "compose.yaml"),
        "-f",
        str(ROOT / "compose.private.yaml"),
    ]
    return command, environment


def run(command: list[str], environment: dict[str, str], log: Path) -> None:
    """Keep Compose diagnostics private; credentials never become command arguments."""
    result = subprocess.run(command, env=environment, capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Portfolio Compose failed; inspect its private log")


def seed(state: Path) -> dict:
    """Submit the published invented scenario and verify an exact persisted retry."""
    key = (state / "secrets/api_key").read_text().removesuffix("\n")
    with httpx.Client(
        base_url="http://127.0.0.1:31800", headers={"X-API-Key": key}, timeout=60
    ) as client:
        information = client.get("/model")
        information.raise_for_status()
        assert information.json()["inference_mode"] == "e4"
        response = client.get("/dashboard/contract")
        response.raise_for_status()
        contract = response.json()
        if not CSV.exists():
            CSV.write_bytes(csv_bytes(records(contract)).replace(b"\r\n", b"\n"))
        body = {
            "transactions": parse_csv(CSV.read_bytes(), contract),
            "timestamps_complete": True,
        }
        identity = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        headers = {"Idempotency-Key": "portfolio-scenario-" + identity}
        result = client.post("/predictions/batch", json=body, headers=headers)
        result.raise_for_status()
        repeated = client.post("/predictions/batch", json=body, headers=headers)
        repeated.raise_for_status()
        assert result.json() == repeated.json()
        (state / "demo-response.json").write_text(
            json.dumps(result.json(), indent=2) + "\n"
        )
        deadline = time.monotonic() + 60
        while True:
            ready = client.get("/ready")
            ready.raise_for_status()
            if ready.json()["graph_pending_batches"] == 0:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Portfolio graph delivery did not drain")
            time.sleep(0.5)
        overview = client.get("/dashboard/overview")
        overview.raise_for_status()
        graph = client.get("/dashboard/graph/statistics")
        graph.raise_for_status()
        return {
            "inference_mode": "e4",
            "model_version": information.json()["version"],
            "threshold": contract["threshold"],
            "scenario_rows": len(body["transactions"]),
            "scored_transactions": overview.json()["transactions"],
            "review_recommendations": overview.json()["flagged_transactions"],
            "graph_nodes": graph.json()["nodes"],
            "graph_relationships": graph.json()["relationships"],
            "exact_retry_verified": True,
            "historical_import_executed": False,
            "input_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
        }


def main() -> None:
    """Start/seed or stop only the marked demonstration stack, retaining volumes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "seed", "stop"))
    parser.add_argument("--project", default="fraud-portfolio-e4")
    args = parser.parse_args()
    state = ROOT / "artifacts/portfolio/private" / args.project
    command, environment = compose(args.project, state)
    marker = state / "owner.json"
    if state.is_symlink() or marker.is_symlink():
        raise RuntimeError("Portfolio state must use regular owned paths")
    if marker.exists() and json.loads(marker.read_text()) != {"project": args.project}:
        raise RuntimeError("Portfolio project marker does not match")
    if args.action == "start":
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        state.chmod(0o700)
        if not marker.exists():
            existing = subprocess.check_output(
                [*command, "ps", "-a", "-q"], env=environment, text=True
            ).strip()
            if existing:
                raise RuntimeError(
                    "Unmarked project already exists; choose a fresh name"
                )
            marker.write_text(json.dumps({"project": args.project}) + "\n")
        configure(state / "secrets")
        run(
            [
                *command,
                "up",
                "-d",
                "--no-build",
                "--pull",
                "never",
                "--wait",
                "--wait-timeout",
                "300",
            ],
            environment,
            state / "startup.log",
        )
        print("E4 demo ready: http://127.0.0.1:31851 (API port 31800)")
    elif not marker.is_file() or json.loads(marker.read_text()) != {
        "project": args.project
    }:
        raise RuntimeError("This is not a marked portfolio project")
    if args.action in {"start", "seed"}:
        summary = seed(state)
        (state / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
    else:
        run([*command, "down", "--timeout", "45"], environment, state / "shutdown.log")
        print("Portfolio containers stopped; all named volumes retained.")


if __name__ == "__main__":
    main()
