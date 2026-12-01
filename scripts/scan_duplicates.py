#!/usr/bin/env python3
"""Scan the 7-Agent vault for duplicate entries and other problems."""

import re
import sys
from pathlib import Path

VAULT = Path(__file__).resolve().parent.parent
LOGS = VAULT / "logs"

def parse_frontmatter(path: Path):
    """Extract YAML frontmatter fields from a log file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    fm_text = text[4:end]
    fields = {}
    for line in fm_text.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            fields[key.strip()] = val.strip().strip('"').strip("'")
    return fields

def main():
    problems = []
    seen = {}  # (datetime, event, agent_name, agent_node) -> [paths]
    invalid_pairs = []
    missing_frontmatter = []
    files_outside_map = []

    # Canonical agent/node map (from seven_agent.py)
    AGENT_NODES = {
        "Horizon": ["Logic Filter", "Goals", "Phase Transition"],
        "Environmental": ["Baseline", "Baseline Maintenance", "Relocation"],
        "Biological": ["Exercise", "Hydration", "Food", "Telemetry", "Hygiene", "Night Reset"],
        "Cognitive": ["System Heat", "Decision Fatigue", "Safe Mode", "7Agent", "Relaxation", "Entertainment"],
        "Financial": ["TradingAI", "Procurement", "Grocery Management"],
        "Pending": ["Task Sequencing", "Scheduling", "Queue"],
        "Social": ["Interpersonal", "Institutional"],
        "Temporal": ["Epochs", "Momentum"],
    }

    all_md = sorted(LOGS.rglob("*.md"))
    print(f"Scanning {len(all_md)} markdown files under logs/...\n")

    for path in all_md:
        rel = path.relative_to(LOGS)
        parts = rel.parts
        agent_folder = parts[0] if len(parts) > 1 else ""
        node_folder = parts[1] if len(parts) > 2 else ""

        fm = parse_frontmatter(path)
        if fm is None:
            missing_frontmatter.append(str(rel))
            continue

        agent_name = fm.get("agent_name", "")
        agent_node = fm.get("agent_node", "")
        datetime_val = fm.get("datetime", "")
        event = fm.get("event", "")

        # Check for invalid agent/node pairs
        valid_nodes = AGENT_NODES.get(agent_name, [])
        if agent_name not in AGENT_NODES:
            invalid_pairs.append((str(rel), agent_name, agent_node))
        elif agent_node not in valid_nodes:
            invalid_pairs.append((str(rel), agent_name, agent_node))

        # Check for logical duplicates
        key = (datetime_val, event, agent_name, agent_node)
        if key in seen:
            seen[key].append(str(rel))
        else:
            seen[key] = [str(rel)]

    # Report duplicates
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    print(f"=== DUPLICATE ENTRIES ({len(dups)} groups) ===")
    for key, paths in sorted(dups.items()):
        datetime_val, event, agent_name, agent_node = key
        print(f"\n  {datetime_val} | {agent_name}/{agent_node} | {event}")
        for p in paths:
            print(f"    - {p}")

    print(f"\n=== INVALID AGENT/NODE PAIRS ({len(invalid_pairs)}) ===")
    for rel, agent_name, agent_node in sorted(invalid_pairs):
        print(f"  {rel} | {agent_name}/{agent_node}")

    print(f"\n=== MISSING FRONTMATTER ({len(missing_frontmatter)}) ===")
    for rel in sorted(missing_frontmatter):
        print(f"  {rel}")

    if not dups and not invalid_pairs and not missing_frontmatter:
        print("\nNo problems found!")

if __name__ == "__main__":
    main()
