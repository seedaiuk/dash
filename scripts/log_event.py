#!/usr/bin/env python3
"""Deterministic CLI to append a single 7-Agent event log to the vault.

Validates the Agent/Node pair against the canonical node map in
scripts/seven_agent.py and writes a properly formatted markdown file into
logs/<Agent>/<Node>/YYYY-MM-DD_HHMMSS_<slug>.md with YAML frontmatter.

Usage:
    python scripts/log_event.py --agent <Agent> --node <Node> --event <Event>
        [--agent-number N] [--datetime "YYYY-MM-DD HH:MM[:SS]"]
        [--event-value V] [--event-metric M] [--status S] [--friction 1-5]
        [--vault-root <path>]

Examples:
    python scripts/log_event.py --agent Biological --node Hydration --event Water \
        --event-value 1 --event-metric glass --friction 1
    python scripts/log_event.py --agent Cognitive --node "System Heat" \
        --event "Recovery Reset" --friction 5
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from seven_agent import (
    AGENT_NUMBERS,
    DEFAULT_VAULT,
    AGENT_NODES,
    body,
    classify,
    filename_for,
    frontmatter,
    parse_datetime,
    parse_friction,
    render_page,
    unique_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Append a validated 7-Agent event log to the vault.",
    )
    parser.add_argument("--agent", required=True, help="Agent name (e.g. Cognitive)")
    parser.add_argument("--node", required=True, help="Node name (e.g. \"System Heat\")")
    parser.add_argument("--event", required=True, help="Event name")
    parser.add_argument("--agent-number", default="", dest="agent_number",
                        help="Agent number (defaults to the map's position)")
    parser.add_argument("--datetime", default="",
                        help='Event datetime "YYYY-MM-DD HH:MM[:SS]" (default: now)')
    parser.add_argument("--event-value", default="", dest="event_value")
    parser.add_argument("--event-metric", default="", dest="event_metric")
    parser.add_argument("--status", default="Success")
    parser.add_argument("--friction", default="1", help="Friction 1-5 (default: 1)")
    parser.add_argument("--vault-root", default=str(DEFAULT_VAULT))
    return parser


def default_agent_number(agent_name: str) -> str:
    return str(AGENT_NUMBERS.get(agent_name, ""))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # ---- Validate Agent/Node pair -------------------------------------
    agent_name = args.agent.strip()
    agent_node = args.node.strip()
    placement = classify(agent_name, agent_node)
    if placement is None:
        valid_hint = ""
        if agent_name not in AGENT_NODES:
            valid_hint = f"\nValid agents: {', '.join(VALID_AGENTS)}"
        else:
            _, valid_nodes = AGENT_NODES[agent_name]
            valid_hint = f"\nValid nodes for {agent_name}: {', '.join(valid_nodes)}"
        print(
            f"ERROR: invalid Agent/Node pair: {agent_name!r} / {agent_node!r}{valid_hint}",
            file=sys.stderr,
        )
        return 2

    agent_folder, node_folder = placement

    # ---- Validate friction --------------------------------------------
    try:
        friction = parse_friction(args.friction)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # ---- Assemble row -------------------------------------------------
    stamp = parse_datetime(args.datetime) if args.datetime else datetime.now()
    row = {
        "datetime": args.datetime or stamp.strftime("%Y-%m-%d %H:%M"),
        "agent_number": args.agent_number or default_agent_number(agent_name),
        "agent_name": agent_name,
        "agent_node": agent_node,
        "event": args.event,
        "event_value": args.event_value,
        "event_metric": args.event_metric,
        "status": args.status,
        "friction": friction,
    }

    # ---- Write file ---------------------------------------------------
    vault_root = Path(args.vault_root)
    target_dir = vault_root / "logs" / agent_folder / node_folder
    target_dir.mkdir(parents=True, exist_ok=True)
    base = filename_for(stamp, row["event"]) if row["event"] else f"{stamp:%Y-%m-%d_%H%M%S}_untitled.md"
    target_path = unique_path(target_dir, base)
    target_path.write_text(render_page(row), encoding="utf-8")

    print(f"Wrote {target_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
