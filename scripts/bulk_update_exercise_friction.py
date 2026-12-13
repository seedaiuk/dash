#!/usr/bin/env python3
"""
bulk_update_exercise_friction.py — Re-log all Exercise entries with status=Success, friction=2.

Uses scripts/log_event.py (the sanctioned logger helper per Rule 1) rather than
manually editing .md files inside logs/.

Reads each existing Exercise entry's frontmatter (datetime, event, event_value,
event_metric) and re-logs it via log_event.py with the corrected values.
Creates new log files; old files with friction=1 are left untouched — delete
them separately if desired.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

EXERCISE_DIR = Path(r"C:\Projects\Obsidian Vault\logs\2_Biological\Exercise")
LOG_EVENT = Path(r"C:\Projects\dash\scripts\log_event.py")


def parse_frontmatter(path: Path) -> dict:
    """Extract YAML frontmatter key/values from a vault log .md file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"---\n(.*?)\n---", text, re.DOTALL)
    if not m:
        return {}
    fm: dict = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        fm[key.strip()] = value.strip().strip("'").strip('"')
    return fm


def main() -> None:
    files = sorted(EXERCISE_DIR.glob("*.md"))
    print(f"Found {len(files)} Exercise entries to re-log with status=Success, friction=2\n")

    for f in files:
        fm = parse_frontmatter(f)
        dt = fm.get("datetime", "")
        event = fm.get("event", "")
        event_value = fm.get("event_value", "")
        event_metric = fm.get("event_metric", "")

        if not dt or not event:
            print(f"SKIP {f.name}: missing datetime or event")
            continue

        cmd = [
            sys.executable, str(LOG_EVENT),
            "--agent", "Biological",
            "--node", "Exercise",
            "--event", event,
            "--agent-number", "2",
            "--datetime", dt,
            "--status", "Success",
            "--friction", "2",
        ]
        if event_value:
            cmd += ["--event-value", event_value]
        if event_metric:
            cmd += ["--event-metric", event_metric]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"OK   {dt} {event}")
        else:
            print(f"FAIL {dt} {event}: {result.stderr.strip()}")


if __name__ == "__main__":
    main()
