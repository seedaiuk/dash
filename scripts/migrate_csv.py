#!/usr/bin/env python3
"""Migrate 7-Agent CSV event logs into the Obsidian vault as per-node markdown.

Reads CSV file(s) with the fixed 9-column layout (no header row expected;
a header row is auto-detected and skipped):

    DateTime, AgentNumber, AgentName, AgentNode, Event, EventValue,
    EventMetric, Status, Friction

Every row is routed into:

    logs/<AgentFolder>/<NodeFolder>/YYYY-MM-DD_HHMMSS_<slug>.md

using the canonical Agent/Node map in scripts/seven_agent.py. Rows whose
AgentName/AgentNode pair does not match the map cleanly are routed to
logs/Unclassified/ instead.

All CSV columns are written as YAML frontmatter, including flat top-level
`agent` and `node` fields, followed by a short markdown body.

Usage:
    python scripts/migrate_csv.py [INPUT_CSV_OR_DIR] [VAULT_ROOT]

Defaults:
    INPUT   = <SeedAI>/darren/data/log_master.csv  (resolved from seven_agent.DEFAULT_DATA)
    VAULT   = <Obsidian Vault>                     (resolved from seven_agent.DEFAULT_VAULT)
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from seven_agent import (
    CSV_COLUMNS,
    DEFAULT_DATA,
    DEFAULT_VAULT,
    body,
    classify,
    frontmatter,
    parse_datetime,
    render_page,
    unique_path,
)

HEADER_LIKES = {
    "datetime", "date", "agentnumber", "agent_name", "agentnode", "event",
    "eventvalue", "eventmetric", "status", "friction",
}


def iter_csv_files(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(input_path.rglob("*.csv"))
    return [input_path]


def read_rows(input_path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for csv_path in iter_csv_files(input_path):
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
            file_rows = [r for r in csv.reader(fh) if any(cell.strip() for cell in r)]
        if not file_rows:
            continue
        # Auto-detect and skip a header row.
        first = [c.strip().lower() for c in file_rows[0]]
        if first and first[0] in HEADER_LIKES:
            file_rows = file_rows[1:]
        rows.extend(file_rows)
        print(f"[read] {csv_path}: {len(file_rows)} data row(s)")
    return rows


def migrate(input_path: Path, vault_root: Path) -> dict:
    logs_root = vault_root / "logs"
    rows = read_rows(input_path)

    classified: Counter = Counter()
    unclassified_combos: Counter = Counter()
    written = 0

    for raw in rows:
        if len(raw) < len(CSV_COLUMNS):
            raw = raw + [""] * (len(CSV_COLUMNS) - len(raw))
        row = dict(zip(CSV_COLUMNS, raw[: len(CSV_COLUMNS)]))

        placement = classify(row["agent_name"], row["agent_node"])
        if placement is None:
            unclassified_combos[(row["agent_name"], row["agent_node"])] += 1
            continue

        agent_folder, node_folder = placement
        classified[(agent_folder, node_folder)] += 1

        stamp = parse_datetime(row["datetime"])
        target_dir = logs_root / agent_folder / node_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = unique_path(target_dir, filename_for(stamp, row["event"]))

        target_path.write_text(render_page(row), encoding="utf-8")
        written += 1

    # Unclassified output directory.
    unclassified_dir = logs_root / "Unclassified"
    if unclassified_combos:
        unclassified_dir.mkdir(parents=True, exist_ok=True)
        # Re-derive per-combo rows for stable, deterministic filenames.
        per_combo: dict[tuple[str, str], list[dict]] = {}
        # We only stored combos, not rows; rebuild rows cheaply from the source.
        for raw in rows:
            if len(raw) < len(CSV_COLUMNS):
                raw = raw + [""] * (len(CSV_COLUMNS) - len(raw))
            row = dict(zip(CSV_COLUMNS, raw[: len(CSV_COLUMNS)]))
            if classify(row["agent_name"], row["agent_node"]) is None:
                per_combo.setdefault((row["agent_name"], row["agent_node"]), []).append(row)

        for (agent_name, node_name), combo_rows in sorted(per_combo.items()):
            for idx, row in enumerate(combo_rows, start=1):
                stamp = parse_datetime(row["datetime"])
                base = filename_for(stamp, row["event"]) if row["event"] else f"{stamp:%Y-%m-%d_%H%M%S}_untitled.md"
                # Disambiguate same-combo same-timestamp rows by index.
                if idx > 1:
                    stem = base.removesuffix(".md")
                    base = f"{stem}_{idx}.md"
                target_path = unique_path(unclassified_dir, base)
                target_path.write_text(render_page(row), encoding="utf-8")
                written += 1

    return {
        "total": len(rows),
        "classified": classified,
        "unclassified_combos": unclassified_combos,
        "unclassified_count": sum(unclassified_combos.values()),
        "written": written,
    }


def main(argv: list[str]) -> int:
    input_path = Path(argv[0]) if len(argv) > 0 else DEFAULT_DATA
    vault_root = Path(argv[1]) if len(argv) > 1 else DEFAULT_VAULT

    if not input_path.exists():
        print(f"ERROR: input not found: {input_path}", file=sys.stderr)
        return 2

    result = migrate(input_path, vault_root)

    print("\n=== Migration summary ===")
    print(f"Total rows read:   {result['total']}")
    print(f"Files written:     {result['written']}")
    print(f"Unclassified rows: {result['unclassified_count']} -> logs/Unclassified/")
    print("\nMigrated rows per Agent/Node:")
    if not result["classified"]:
        print("  (none)")
    for (agent_folder, node_folder), count in sorted(result["classified"].items()):
        print(f"  logs/{agent_folder}/{node_folder}/  : {count}")

    if result["unclassified_count"]:
        print("\nUnclassified rows (agent / node -> count):")
        for (agent_name, node_name), count in sorted(result["unclassified_combos"].items()):
            print(f"  {agent_name!r} / {node_name!r} -> {count}")

    print(f"\nVault root: {vault_root}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
