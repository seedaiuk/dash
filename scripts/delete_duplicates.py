#!/usr/bin/env python3
"""Delete duplicate log entries, keeping the hyphenated filename version.

Scans logs/ for entries with identical (datetime, event, agent_name, agent_node)
and identical file content, then deletes the underscore-filename duplicate.
"""

import re
import sys
from pathlib import Path

VAULT = Path(__file__).resolve().parent.parent
LOGS = VAULT / "logs"


def parse_frontmatter(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return None, text
    fm_text = text[4:end]
    fields = {}
    for line in fm_text.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            fields[key.strip()] = val.strip().strip('"').strip("'")
    return fields, text


def main():
    all_md = sorted(LOGS.rglob("*.md"))
    groups = {}

    for path in all_md:
        fm, full_text = parse_frontmatter(path)
        if fm is None:
            continue
        key = (
            fm.get("datetime", ""),
            fm.get("event", ""),
            fm.get("agent_name", ""),
            fm.get("agent_node", ""),
        )
        groups.setdefault(key, []).append((path, full_text))

    to_delete = []
    kept = []

    for key, entries in groups.items():
        if len(entries) <= 1:
            continue
        # Verify all entries have identical content
        contents = [e[1] for e in entries]
        if len(set(contents)) != 1:
            print(f"SKIP (content differs): {key[0]} | {key[1]} | {key[2]}/{key[3]}")
            for p, _ in entries:
                print(f"  {p}")
            continue

        # Sort: keep hyphenated version, delete underscore version
        entries_sorted = sorted(entries, key=lambda e: ("_" in e[0].name, e[0].name))
        keep_path = entries_sorted[0][0]
        for path, _ in entries_sorted[1:]:
            to_delete.append(path)
        kept.append(keep_path)

    print(f"Duplicate groups: {len([g for g in groups.values() if len(g) > 1])}")
    print(f"Files to delete: {len(to_delete)}")
    print(f"Files to keep: {len(kept)}\n")

    for p in to_delete:
        print(f"DELETE: {p.relative_to(LOGS)}")

    if not to_delete:
        print("Nothing to delete.")
        return

    auto_confirm = len(sys.argv) > 1 and sys.argv[1] == "--yes"
    if not auto_confirm:
        response = input("\nProceed with deletion? (yes/no): ")
        if response.lower() != "yes":
            print("Aborted.")
            return

    for p in to_delete:
        p.unlink()
        print(f"Deleted: {p.relative_to(LOGS)}")

    print(f"\nDone. Deleted {len(to_delete)} duplicate files.")


if __name__ == "__main__":
    main()
