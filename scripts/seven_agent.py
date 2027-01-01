#!/usr/bin/env python3
"""Shared 7-Agent node map and log-file rendering helpers.

Single source of truth for the canonical Agent -> Node mapping. It mirrors
C:/Users/vivobook/Projects/SeedAI/core/docs/agents/agent_*.md and the vault's CLAUDE.md
guardrails, and is used by both scripts/migrate_csv.py and scripts/log_event.py
so the two can never diverge on what constitutes a valid Agent/Node pair.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import yaml

# Agent name -> (logs folder prefix, valid node names).
# Node names match the CSV AgentNode values exactly (spaces preserved).
AGENT_NODES: dict[str, tuple[str, list[str]]] = {
    "Horizon": ("0_Horizon", ["Logic Filter", "Goals", "Phase Transition"]),
    "Environmental": ("1_Environmental", ["Baseline", "Baseline Maintenance", "Relocation"]),
    "Biological": ("2_Biological", ["Exercise", "Hydration", "Food", "Telemetry", "Hygiene", "Night Reset"]),
    "Cognitive": ("3_Cognitive", ["System Heat", "Decision Fatigue", "Safe Mode", "7Agent", "Relaxation", "Entertainment"]),
    "Financial": ("4_Financial", ["TradingAI", "Procurement", "Grocery Management", "Revenue"]),
    "Pending": ("5_Pending", ["Task Sequencing", "Scheduling", "Queue"]),
    "Social": ("6_Social", ["Interpersonal", "Institutional"]),
    "Temporal": ("7_Temporal", ["Epochs", "Momentum"]),
}

VALID_AGENTS = sorted(AGENT_NODES)
# Canonical agent number derived from the folder prefix (0_Horizon, 1_Environmental, ...).
AGENT_NUMBERS = {name: int(folder.split("_", 1)[0]) for name, (folder, _) in AGENT_NODES.items()}

CSV_COLUMNS = [
    "datetime",
    "agent_number",
    "agent_name",
    "agent_node",
    "event",
    "event_value",
    "event_metric",
    "status",
    "friction",
]

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECTS_DIR = SCRIPTS_DIR.parent

DEFAULT_DATA = PROJECTS_DIR.parent / "SeedAI" / "darren" / "data" / "log_master.csv"
DEFAULT_VAULT = PROJECTS_DIR.parent / "Obsidian Vault"

DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")


def slugify(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "untitled"


def parse_datetime(value: str) -> datetime:
    value = (value or "").strip()
    for fmt in DATETIME_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return datetime.min


def filename_for(stamp: datetime, event: str) -> str:
    return f"{stamp:%Y-%m-%d_%H%M%S}_{slugify(event)}.md"


def unique_path(directory: Path, base_name: str) -> Path:
    """Return a non-colliding path, appending _2, _3, ... on collision."""
    candidate = directory / base_name
    if not candidate.exists():
        return candidate
    stem = base_name.removesuffix(".md")
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter}.md"
        if not candidate.exists():
            return candidate
        counter += 1


def classify(agent_name: str, agent_node: str) -> tuple[str, str] | None:
    """Return (agent_folder, node_folder) if the Agent/Node pair matches cleanly."""
    agent_name = (agent_name or "").strip()
    agent_node = (agent_node or "").strip()
    entry = AGENT_NODES.get(agent_name)
    if entry is None:
        return None
    agent_folder, valid_nodes = entry
    if agent_node not in valid_nodes:
        return None
    return agent_folder, agent_node


def frontmatter(row: dict) -> str:
    ordered = {
        "datetime": row["datetime"],
        "agent_number": row["agent_number"],
        "agent_name": row["agent_name"],
        "agent_node": row["agent_node"],
        "event": row["event"],
        "event_value": row["event_value"],
        "event_metric": row["event_metric"],
        "status": row["status"],
        "friction": row["friction"],
        # Flat top-level fields requested alongside the detailed columns.
        "agent": row["agent_name"],
        "node": row["agent_node"],
    }
    return yaml.safe_dump(ordered, sort_keys=False, default_flow_style=False, allow_unicode=True)


def body(row: dict) -> str:
    lines = [
        f"# Event: {row['event'] or '(untitled)'}",
        "",
        f"Logged **{row['datetime']}** by **Agent {row['agent_number']} – {row['agent_name']}** "
        f"› Node: **{row['agent_node'] or '(none)'}**",
        "",
        "- **Event:** {event}".format(event=row["event"] or "(none)"),
        "- **Agent/Node:** {agent} / {node}".format(agent=row["agent_name"], node=row["agent_node"] or "(none)"),
        "- **Value:** {value} {metric}".format(
            value=row["event_value"] or "—",
            metric=row["event_metric"] or "",
        ).rstrip(),
        "- **Status:** {status}".format(status=row["status"] or "—"),
        "- **Friction:** {friction} / 5".format(friction=row["friction"] or "—"),
        "",
        f"[[{row['agent_name']}]]",
        f"[[{row['agent_node'] or '(none)'}]]",
        "",
    ]
    return "\n".join(lines)


def render_page(row: dict) -> str:
    return "---\n" + frontmatter(row) + "---\n\n" + body(row)


def parse_friction(value: str) -> str:
    """Validate and return the friction field (integer 1-5)."""
    text = (value or "").strip()
    if text == "":
        return "1"
    try:
        iv = int(text)
    except ValueError as exc:
        raise ValueError(f"friction must be an integer 1-5, got {text!r}") from exc
    if not 1 <= iv <= 5:
        raise ValueError(f"friction must be between 1 and 5, got {iv}")
    return str(iv)
