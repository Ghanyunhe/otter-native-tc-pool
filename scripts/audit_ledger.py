#!/usr/bin/env python3
"""Read-only reconciliation of canonical accounting with guardian terminals."""
import argparse
import hashlib
import json
from pathlib import Path

LEDGER = Path("/hanv/hyh/projects/otterv2_migration_20261125/native_batch_20261127/raw/api-continuation/comparison-budget/ledger.json")


def reconcile(data):
    rows = []
    for entry in data["launches"]:
        path = Path(entry["label"]) / "guard.jsonl"
        terminal = None
        error = None
        try:
            events = [json.loads(line) for line in path.read_text().splitlines()]
            terminals = [item for item in events if item.get("event") == "terminal"]
            if len(terminals) != 1:
                raise ValueError("expected exactly one terminal")
            terminal = terminals[0]
        except (OSError, ValueError, TypeError) as exc:
            error = str(exc)
        reservation = terminal.get("reservation") if terminal else None
        if terminal and (not isinstance(reservation, dict) or reservation.get("id") != entry["id"]):
            error = "terminal reservation id mismatch or missing"
        rows.append({"id": entry["id"], "label": entry["label"],
                     "ledger_status": entry["status"], "charged_seconds": entry["charged_seconds"],
                     "terminal": terminal, "error": error})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = args.ledger.read_bytes()
    data = json.loads(raw)
    rows = reconcile(data)
    result = json.dumps({"ledger": str(args.ledger), "ledger_sha256": hashlib.sha256(raw).hexdigest(),
                         "limit_seconds": data["limit_seconds"], "launches": rows}, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
