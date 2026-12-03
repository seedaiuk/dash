#!/usr/bin/env python3
r"""
dashboard.py — Generate a daily 7-Agent vault dashboard HTML report.

Scans all vault log files under logs/ and produces an HTML dashboard with:
  - Current phase assessment (Phases 0-4 per SeedAI phases.md)
  - Agent/node breakdown for the last 30 days
  - Friction trends and high-friction alerts
  - Recent entries (last 14 days)
  - Status distribution
  - Top events per agent

Usage:
    python scripts/dashboard.py

Output: C:\Users\vivobook\Documents\Obsidian Vault/dashboard.html
        (also written to C:\Users\vivobook\Desktop\dashboard.html for easy access)
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VAULT = Path(r"C:\Users\vivobook\Documents\Obsidian Vault")
LOGS = VAULT / "logs"
OUTPUT_HTML = VAULT / "dashboard.html"
OUTPUT_DESKTOP = Path(r"C:\Users\vivobook\Desktop\dashboard.html")

# Phase definitions per SeedAI phases.md
PHASES = [
    {"name": "Phase 0: Pre-System", "start": "2012-01-01", "end": "2026-02-28"},
    {"name": "Phase 1: Baseline & Deep Root", "start": "2026-03-01", "end": "2026-07-31"},
    {"name": "Phase 2: Load Test", "start": "2026-08-01", "end": "2026-09-30"},
    {"name": "Phase 3: Integration", "start": "2026-10-01", "end": "2026-11-30"},
    {"name": "Phase 4: Resilience", "start": "2026-12-01", "end": "2026-12-31"},
]

AGENT_COLORS = {
    "Horizon": "#0066cc",
    "Environmental": "#009933",
    "Biological": "#cc0000",
    "Cognitive": "#cc6600",
    "Financial": "#660099",
    "Pending": "#996600",
    "Social": "#006699",
    "Temporal": "#990066",
}


def load_entries() -> list[dict]:
    """Load all vault log entries with frontmatter parsed."""
    entries: list[dict] = []
    for f in LOGS.rglob("*.md"):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if not text.startswith("---\n"):
            continue
        end = text.find("\n---\n", 4)
        if end == -1:
            continue
        fm: dict = {}
        for line in text[4:end].splitlines():
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            fm[key.strip()] = value.strip().strip("'").strip('"')
        dt_str = fm.get("datetime", "")
        try:
            dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
        except Exception:
            continue
        entries.append({
            "datetime": dt,
            "date": dt_str[:10],
            "agent_number": fm.get("agent_number", ""),
            "agent_name": fm.get("agent_name", ""),
            "agent_node": fm.get("agent_node", ""),
            "event": fm.get("event", ""),
            "event_value": fm.get("event_value", ""),
            "event_metric": fm.get("event_metric", ""),
            "status": fm.get("status", ""),
            "friction": fm.get("friction", ""),
            "file": str(f.relative_to(VAULT)),
        })
    entries.sort(key=lambda e: e["datetime"])
    return entries


def assess_phase(entries: list[dict]) -> dict:
    """Assess current phase based on recent activity (last 30 days)."""
    if not entries:
        return {"name": "Unknown", "confidence": "low"}

    now = max(e["datetime"] for e in entries)
    cutoff_30d = now - timedelta(days=30)
    recent = [e for e in entries if e["datetime"] >= cutoff_30d]

    if not recent:
        return {"name": "Unknown (no recent activity)", "confidence": "low"}

    agent_counter = Counter(e["agent_name"] for e in recent)
    total = len(recent)

    # Phase signature matching
    # Phase 1: Biological dominant (>70%), Telemetry heavy
    bio_pct = agent_counter.get("Biological", 0) / total
    # Phase 2: Cognitive dominant with high YouTube/entertainment
    cog_pct = agent_counter.get("Cognitive", 0) / total
    # Phase 3: All agents active, Cognitive still dominant but Financial/Pending/Horizon present
    # Phase 4: Horizon dominant, low friction, maintenance mode

    horizon_pct = agent_counter.get("Horizon", 0) / total
    financial_pct = agent_counter.get("Financial", 0) / total
    pending_pct = agent_counter.get("Pending", 0) / total

    # Count high friction in recent
    high_friction = sum(1 for e in recent if e["friction"] and int(e["friction"]) >= 4)
    hf_pct = high_friction / total if total else 0

    # Friction avg for recent 30d
    frictions_recent = []
    for e in recent:
        try:
            frictions_recent.append(int(e["friction"]))
        except Exception:
            pass
    avg_friction_recent = sum(frictions_recent) / len(frictions_recent) if frictions_recent else 0

    # Determine phase
    phase = "Phase 3: Integration"
    confidence = "medium"

    # Count how many non-Cognitive agents have meaningful presence
    other_agents = sum(1 for a in ["Financial", "Pending", "Horizon", "Social", "Environmental", "Temporal"]
                       if agent_counter.get(a, 0) / total > 0.02)

    if bio_pct > 0.70:
        phase = "Phase 1: Baseline & Deep Root"
        confidence = "high"
    elif cog_pct > 0.60 and other_agents <= 1:
        phase = "Phase 2: Load Test"
        confidence = "high"
    elif cog_pct > 0.40 and other_agents >= 2 and avg_friction_recent < 2.0:
        phase = "Phase 3: Integration"
        confidence = "high"
    elif horizon_pct > 0.30 and hf_pct < 0.05 and total >= 20:
        phase = "Phase 4: Resilience"
        confidence = "medium"

    return {"name": phase, "confidence": confidence, "total_recent": total}


def friction_color(friction: str) -> str:
    try:
        f = int(friction)
    except Exception:
        return "#999999"
    if f >= 4:
        return "#cc0000"
    if f >= 3:
        return "#cc6600"
    if f >= 2:
        return "#cc9900"
    return "#009933"


def status_color(status: str) -> str:
    return {
        "Success": "#009933",
        "Partial": "#cc9900",
        "Fail": "#cc0000",
        "Warning": "#cc6600",
        "Active": "#0066cc",
    }.get(status, "#999999")


def build_html(entries: list[dict], phase_info: dict) -> str:
    now = max(e["datetime"] for e in entries) if entries else datetime.now()
    cutoff_30d = now - timedelta(days=30)
    cutoff_14d = now - timedelta(days=14)

    recent_30d = [e for e in entries if e["datetime"] >= cutoff_30d]
    recent_14d = [e for e in entries if e["datetime"] >= cutoff_14d]

    # Agent breakdown (30d)
    agent_30d = Counter(e["agent_name"] for e in recent_30d)
    node_30d = Counter(e["agent_node"] for e in recent_30d)

    # Status (30d)
    status_30d = Counter(e["status"] for e in recent_30d)

    # Friction stats (30d)
    frictions_30d = []
    for e in recent_30d:
        try:
            frictions_30d.append(int(e["friction"]))
        except Exception:
            pass
    avg_friction = sum(frictions_30d) / len(frictions_30d) if frictions_30d else 0
    high_friction_count = sum(1 for x in frictions_30d if x >= 4)

    # High friction alerts (30d)
    high_friction_entries = [e for e in recent_30d if e["friction"] and int(e["friction"]) >= 4]
    high_friction_entries.sort(key=lambda e: e["datetime"], reverse=True)

    # Recent entries (14d), newest first
    recent_14d_sorted = sorted(recent_14d, key=lambda e: e["datetime"], reverse=True)[:30]

    # Top events per agent (30d)
    agent_events: dict[str, Counter] = defaultdict(Counter)
    for e in recent_30d:
        agent_events[e["agent_name"]][e["event"]] += 1

    # Monthly trend (last 6 months)
    monthly: dict[str, int] = defaultdict(int)
    for e in recent_30d:
        monthly[e["date"][:7]] += 1

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>7-Agent Vault Dashboard</title>
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0a0a0a; color: #e0e0e0; padding: 20px; }}
    h1 {{ color: #00ff41; text-align: center; margin-bottom: 10px; }}
    h2 {{ color: #00ccff; border-bottom: 1px solid #333; padding-bottom: 5px; margin: 25px 0 15px 0; }}
    h3 {{ color: #ff9900; margin: 15px 0 8px 0; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    .phase-badge {{ display: inline-block; padding: 8px 16px; border-radius: 4px; font-weight: bold; margin-bottom: 20px; }}
    .phase-0 {{ background: #0066cc; color: white; }}
    .phase-1 {{ background: #009933; color: white; }}
    .phase-2 {{ background: #cc6600; color: white; }}
    .phase-3 {{ background: #660099; color: white; }}
    .phase-4 {{ background: #990066; color: white; }}
    .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 25px; }}
    .stat-card {{ background: #1a1a1a; border: 1px solid #333; border-radius: 6px; padding: 15px; }}
    .stat-value {{ font-size: 2em; font-weight: bold; color: #00ff41; }}
    .stat-label {{ color: #aaa; font-size: 0.9em; }}
    .agent-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 25px; }}
    .agent-item {{ background: #1a1a1a; border: 1px solid #333; border-radius: 6px; padding: 12px; text-align: center; }}
    .agent-count {{ font-size: 1.5em; font-weight: bold; }}
    .agent-name {{ color: #aaa; font-size: 0.85em; }}
    table {{ width: 100%; border-collapse: collapse; margin-bottom: 25px; }}
    th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #333; }}
    th {{ background: #1a1a1a; color: #00ff41; font-size: 0.9em; }}
    tr:hover {{ background: #1a1a1a; }}
    .friction-high {{ color: #cc0000; font-weight: bold; }}
    .friction-med {{ color: #cc9900; font-weight: bold; }}
    .friction-low {{ color: #009933; }}
    .status-success {{ color: #009933; }}
    .status-partial {{ color: #cc9900; }}
    .status-fail {{ color: #cc0000; }}
    .alert {{ background: #2a1a1a; border: 1px solid #cc0000; border-radius: 6px; padding: 15px; margin-bottom: 20px; }}
    .alert h3 {{ color: #ff6666; margin-top: 0; }}
    .generated {{ text-align: center; color: #666; font-size: 0.85em; margin-top: 30px; }}
    .phase-note {{ font-style: italic; color: #888; }}
</style>
</head>
<body>
<div class="container">
    <h1>7-Agent Vault Dashboard</h1>
    <div class="phase-badge phase-{phase_info['name'].split(':')[0].strip().replace('Phase ', '').lower()}">
        {phase_info['name']} — Confidence: {phase_info['confidence'].title()}
        <span class="phase-note">({phase_info.get('total_recent', 0)} entries in last 30 days)</span>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-value">{len(entries):,}</div>
            <div class="stat-label">Total Log Entries</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{len(recent_30d)}</div>
            <div class="stat-label">Entries (Last 30 Days)</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{avg_friction:.2f}</div>
            <div class="stat-label">Avg Friction (30d)</div>
        </div>
        <div class="stat-card">
            <div class="stat-value {'friction-high' if high_friction_count > 0 else 'friction-low'}">{high_friction_count}</div>
            <div class="stat-label">High Friction (≥4)</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{status_30d.get('Success', 0)}</div>
            <div class="stat-label">Success (30d)</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{status_30d.get('Partial', 0) + status_30d.get('Fail', 0)}</div>
            <div class="stat-label">Partial + Fail (30d)</div>
        </div>
    </div>

    <h2>Agent Breakdown (Last 30 Days)</h2>
    <div class="agent-grid">
"""

    for agent_name in ["Horizon", "Environmental", "Biological", "Cognitive", "Financial", "Pending", "Social", "Temporal"]:
        count = agent_30d.get(agent_name, 0)
        pct = count / len(recent_30d) * 100 if recent_30d else 0
        color = AGENT_COLORS.get(agent_name, "#666")
        html += f"""
        <div class="agent-item" style="border-left: 4px solid {color};">
            <div class="agent-count" style="color: {color};">{count}</div>
            <div class="agent-name">{agent_name}</div>
            <div style="font-size: 0.8em; color: #666;">{pct:.0f}%</div>
        </div>
"""

    html += f"""    </div>

    <h2>Top Nodes (Last 30 Days)</h2>
    <table>
        <tr><th>Agent</th><th>Node</th><th>Entries</th></tr>
"""
    for node, count in node_30d.most_common(12):
        # Find agent for this node
        agent_for_node = ""
        for e in recent_30d:
            if e["agent_node"] == node:
                agent_for_node = e["agent_name"]
                break
        html += f"<tr><td>{agent_for_node}</td><td>{node}</td><td>{count}</td></tr>"

    html += """    </table>

    <h2>Monthly Entry Trend (Last 6 Months)</h2>
    <table>
        <tr><th>Month</th><th>Entries</th></tr>
"""
    for month in sorted(monthly.keys())[-6:]:
        html += f"<tr><td>{month}</td><td>{monthly[month]}</td></tr>"

    html += """    </table>

    <h2>Recent Entries (Last 14 Days, Newest First)</h2>
    <table>
        <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Status</th><th>Friction</th></tr>
"""
    for e in recent_14d_sorted:
        dt_str = e["datetime"].strftime("%Y-%m-%d %H:%M")
        agent_node = f"{e['agent_name']} / {e['agent_node']}"
        event = e["event"]
        if len(event) > 80:
            event = event[:77] + "..."
        status_class = f"status-{e['status'].lower()}"
        friction_val = e["friction"]
        friction_class = "friction-high" if friction_val and int(friction_val) >= 4 else "friction-low" if friction_val else ""
        html += f"""
        <tr>
            <td>{dt_str}</td>
            <td>{agent_node}</td>
            <td>{event}</td>
            <td class="{status_class}">{e['status']}</td>
            <td class="{friction_class}">{friction_val}</td>
        </tr>
"""

    if high_friction_entries:
        html += """
    <div class="alert">
        <h3>⚠ High Friction Alerts (Last 30 Days)</h3>
        <table>
            <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Friction</th></tr>
"""
        for e in high_friction_entries[:15]:
            dt_str = e["datetime"].strftime("%Y-%m-%d %H:%M")
            agent_node = f"{e['agent_name']} / {e['agent_node']}"
            event = e["event"]
            if len(event) > 80:
                event = event[:77] + "..."
            html += f"""
            <tr>
                <td>{dt_str}</td>
                <td>{agent_node}</td>
                <td>{event}</td>
                <td class="friction-high">{e['friction']}</td>
            </tr>
"""
        html += """        </table>
    </div>
"""

    html += f"""
    <div class="generated">
        Generated: {now.strftime('%Y-%m-%d %H:%M')} | Source: Obsidian Vault logs/
        <br>Run <code>python scripts/dashboard.py</code> to refresh daily.
    </div>
</div>
</body>
</html>
"""
    return html


def main() -> None:
    entries = load_entries()
    print(f"Loaded {len(entries)} vault entries")

    phase_info = assess_phase(entries)
    print(f"Assessed phase: {phase_info['name']} (confidence: {phase_info['confidence']})")

    html = build_html(entries, phase_info)

    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Written: {OUTPUT_HTML}")

    try:
        OUTPUT_DESKTOP.write_text(html, encoding="utf-8")
        print(f"Written: {OUTPUT_DESKTOP}")
    except Exception as exc:
        print(f"Could not write to Desktop: {exc}")


if __name__ == "__main__":
    main()
