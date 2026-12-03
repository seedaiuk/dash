#!/usr/bin/env python3
r"""
dashboard.py — Generate a daily 7-Agent predictive dashboard HTML report.

Scans all vault log files under logs/ and produces an HTML dashboard based on
the predictive model in H:/Shared drives/SeedAI/core/docs/predictive.md:

  - Probability Matrix (Bayesian-smoothed trend risk per agent/node)
  - Acute circuit-breakers (Agent 2/3 friction >= 4, BPM > 95)
  - Threshold breaches (friction >= 4, Status == Fail/Partial)
  - Goal tracking (Agent 0: Horizon / Goals node)
  - Phase assessment (0-4 per SeedAI phases.md)
  - Recent entries and high-friction alerts

Usage:
    python scripts/dashboard.py

Output: C:\Users\vivobook\Documents\Obsidian Vault\dashboard.html
        (also written to C:\Users\vivobook\Desktop\dashboard.html)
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

# User-stated phase override (set this to your current phase)
# Options: "Phase 0: Pre-System", "Phase 1: Baseline & Deep Root",
#          "Phase 2: Load Test", "Phase 3: Integration", "Phase 4: Resilience"
USER_STATED_PHASE = "Phase 2: Load Test (end)"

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

# Predictive model thresholds per predictive.md
FRICTION_HIGH = 4
STATUS_FAIL = "Fail"
STATUS_PARTIAL = "Partial"
GLOBAL_BASELINE_FAILURE = 0.16  # 16% prior per predictive.md
PSEUDOCOUNT_WEIGHT = 5  # k = 5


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


def bayesian_smooth(rate: float, n: int, prior: float = GLOBAL_BASELINE_FAILURE,
                    k: int = PSEUDOCOUNT_WEIGHT) -> float:
    """Bayesian-smoothed rate per predictive.md: (rate * n + prior * k) / (n + k)."""
    return (rate * n + prior * k) / (n + k)


def risk_status(smoothed: float) -> str:
    """Per predictive.md: CRITICAL >=75%, ELEVATED >=40%, WATCH >=20%, MAINTAIN <20%."""
    if smoothed >= 0.75:
        return "CRITICAL"
    if smoothed >= 0.40:
        return "ELEVATED"
    if smoothed >= 0.20:
        return "WATCH"
    return "MAINTAIN"


def risk_color(status: str) -> str:
    return {
        "CRITICAL": "#cc0000",
        "ELEVATED": "#cc6600",
        "WATCH": "#cc9900",
        "MAINTAIN": "#009933",
    }.get(status, "#999999")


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

    bio_pct = agent_counter.get("Biological", 0) / total
    cog_pct = agent_counter.get("Cognitive", 0) / total
    horizon_pct = agent_counter.get("Horizon", 0) / total
    financial_pct = agent_counter.get("Financial", 0) / total
    pending_pct = agent_counter.get("Pending", 0) / total

    other_agents = sum(1 for a in ["Financial", "Pending", "Horizon", "Social",
                                    "Environmental", "Temporal"]
                       if agent_counter.get(a, 0) / total > 0.02)

    frictions_recent = []
    for e in recent:
        try:
            frictions_recent.append(int(e["friction"]))
        except Exception:
            pass
    avg_friction_recent = sum(frictions_recent) / len(frictions_recent) if frictions_recent else 0
    hf_pct = sum(1 for x in frictions_recent if x >= 4) / len(frictions_recent) if frictions_recent else 0

    # Phase determination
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
    else:
        phase = "Phase 2: Load Test"
        confidence = "medium"

    # User-stated phase takes precedence over data-driven assessment
    if USER_STATED_PHASE:
        return {"name": USER_STATED_PHASE, "confidence": "user-stated", "total_recent": total}

    return {"name": phase, "confidence": confidence, "total_recent": total}


def compute_probability_matrix(entries: list[dict]) -> list[dict]:
    """Per predictive.md Step 2-3: Group by (agent, node), compute smoothed failure rate."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in entries:
        key = (e["agent_number"], e["agent_name"], e["agent_node"])
        groups[key].append(e)

    matrix = []
    for (agent_num, agent_name, agent_node), rows in groups.items():
        n = len(rows)
        fails = sum(1 for e in rows if e["status"] == STATUS_FAIL)
        partials = sum(1 for e in rows if e["status"] == STATUS_PARTIAL)
        high_friction = sum(1 for e in rows if e["friction"] and int(e["friction"]) >= FRICTION_HIGH)

        # Failure rate = (Fail + Partial) / n per predictive.md threshold logic
        failure_count = fails + partials
        raw_rate = failure_count / n if n else 0
        smoothed = bayesian_smooth(raw_rate, n)
        status = risk_status(smoothed)

        # Confidence tier per predictive.md Step 5
        if n < 5:
            confidence = "low"
        elif n < 20:
            confidence = "medium"
        else:
            confidence = "high"

        matrix.append({
            "agent_number": agent_num,
            "agent_name": agent_name,
            "agent_node": agent_node,
            "n": n,
            "fails": fails,
            "partials": partials,
            "high_friction": high_friction,
            "raw_rate": raw_rate,
            "smoothed": smoothed,
            "status": status,
            "confidence": confidence,
        })

    # Sort by smoothed probability descending per predictive.md Step 5
    matrix.sort(key=lambda x: x["smoothed"], reverse=True)
    return matrix


def compute_acute_triggers(entries: list[dict]) -> list[dict]:
    """Per predictive.md Step 3b: Instantaneous circuit-breakers for Agent 2/3."""
    triggers = []
    # Group by node to find latest entry per node
    latest_per_node: dict[tuple, dict] = {}
    for e in entries:
        key = (e["agent_number"], e["agent_node"])
        if key not in latest_per_node or e["datetime"] > latest_per_node[key]["datetime"]:
            latest_per_node[key] = e

    for (agent_num, agent_node), e in latest_per_node.items():
        if agent_num not in ("2", "3"):
            continue
        friction = int(e["friction"]) if e["friction"] else 0
        # Check for BPM telemetry spike (resting BPM > 95)
        bpm_spike = False
        if e["agent_node"] == "Telemetry" and e["event_value"]:
            try:
                bpm = int(float(e["event_value"]))
                if bpm > 95:
                    bpm_spike = True
            except Exception:
                pass
        if friction >= FRICTION_HIGH or bpm_spike:
            reason = f"friction {friction} >= {FRICTION_HIGH}" if friction >= FRICTION_HIGH else ""
            if bpm_spike:
                reason = (reason + "; " if reason else "") + f"BPM {e['event_value']} > 95"
            triggers.append({
                "agent_number": agent_num,
                "agent_name": e["agent_name"],
                "agent_node": agent_node,
                "event": e["event"],
                "datetime": e["datetime"],
                "friction": friction,
                "reason": reason,
            })

    triggers.sort(key=lambda x: x["datetime"], reverse=True)
    return triggers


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


def build_html(entries: list[dict], phase_info: dict,
               matrix: list[dict], acute: list[dict]) -> str:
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

    # Goal entries (Agent 0: Horizon / Goals node)
    goal_entries = [e for e in entries if e["agent_name"] == "Horizon" and e["agent_node"] == "Goals"]
    goal_entries_sorted = sorted(goal_entries, key=lambda e: e["datetime"], reverse=True)[:10]

    # Monthly trend (last 6 months)
    monthly: dict[str, int] = defaultdict(int)
    for e in recent_30d:
        monthly[e["date"][:7]] += 1

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>7-Agent Predictive Dashboard</title>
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
    .risk-critical {{ color: #cc0000; font-weight: bold; }}
    .risk-elevated {{ color: #cc6600; font-weight: bold; }}
    .risk-watch {{ color: #cc9900; font-weight: bold; }}
    .risk-maintain {{ color: #009933; }}
    .conf-low {{ color: #cc6600; }}
    .conf-med {{ color: #cc9900; }}
    .conf-high {{ color: #009933; }}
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
    <h1>7-Agent Predictive Dashboard</h1>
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
            <div class="stat-value">{len(acute)}</div>
            <div class="stat-label">Acute Circuit-Breakers</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{status_30d.get('Success', 0)}</div>
            <div class="stat-label">Success (30d)</div>
        </div>
    </div>

    <h2>Probability Matrix — Trend Risk (Bayesian-Smoothed)</h2>
    <p style="color: #888; font-size: 0.9em; margin-bottom: 10px;">
        Smoothed = (failure_rate × n + 0.16 × 5) / (n + 5) per predictive.md.
        Status: CRITICAL ≥75% | ELEVATED ≥40% | WATCH ≥20% | MAINTAIN <20%
    </p>
    <table>
        <tr>
            <th>Rank</th><th>Agent / Node</th><th>Entries</th><th>Fails</th><th>Partials</th><th>High Friction</th><th>Raw Rate</th><th>Smoothed</th><th>Status</th><th>Confidence</th>
        </tr>
"""
    for i, m in enumerate(matrix, 1):
        risk_class = f"risk-{m['status'].lower()}"
        conf_class = f"conf-{m['confidence']}"
        html += f"""
        <tr>
            <td>{i}</td>
            <td>Agent {m['agent_number']}: {m['agent_name']} / {m['agent_node']}</td>
            <td>{m['n']}</td>
            <td>{m['fails']}</td>
            <td>{m['partials']}</td>
            <td>{m['high_friction']}</td>
            <td>{m['raw_rate']:.1%}</td>
            <td>{m['smoothed']:.1%}</td>
            <td class="{risk_class}">{m['status']}</td>
            <td class="{conf_class}">{m['confidence']}</td>
        </tr>
"""
    html += """    </table>

    <h2>Acute Circuit-Breakers (Instantaneous Triggers)</h2>
    <p style="color: #888; font-size: 0.9em; margin-bottom: 10px;">
        Agent 2 (Biological) or Agent 3 (Cognitive) only. Triggered when latest entry has friction ≥ 4
        or BPM telemetry > 95. Per predictive.md Step 3b.
    </p>
"""
    if acute:
        html += """    <table>
        <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Friction</th><th>Reason</th></tr>
"""
        for t in acute:
            dt_str = t["datetime"].strftime("%Y-%m-%d %H:%M")
            agent_node = f"{t['agent_name']} / {t['agent_node']}"
            event = t["event"]
            if len(event) > 80:
                event = event[:77] + "..."
            html += f"""
        <tr>
            <td>{dt_str}</td>
            <td>{agent_node}</td>
            <td>{event}</td>
            <td class="friction-high">{t['friction']}</td>
            <td>{t['reason']}</td>
        </tr>
"""
        html += """    </table>
"""
    else:
        html += """    <p style="color: #009933;">No active acute circuit-breakers.</p>
"""

    # Goals section (Agent 0: Horizon / Goals node)
    html += """
    <h2>Goals — Agent 0: Horizon / Goals Node</h2>
"""
    if goal_entries_sorted:
        html += """    <table>
        <tr><th>DateTime</th><th>Event</th><th>Status</th><th>Friction</th></tr>
"""
        for e in goal_entries_sorted:
            dt_str = e["datetime"].strftime("%Y-%m-%d %H:%M")
            status_class = f"status-{e['status'].lower()}"
            friction_class = f"friction-{ 'high' if e['friction'] and int(e['friction']) >= 4 else 'med' if e['friction'] and int(e['friction']) >= 3 else 'low' if e['friction'] else ''}"
            html += f"""
        <tr>
            <td>{dt_str}</td>
            <td>{e['event']}</td>
            <td class="{status_class}">{e['status']}</td>
            <td class="{friction_class}">{e['friction']}</td>
        </tr>
"""
        html += """    </table>
"""
    else:
        html += """    <p style="color: #888;">No goal entries found.</p>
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
        friction_class = f"friction-{ 'high' if e['friction'] and int(e['friction']) >= 4 else 'med' if e['friction'] and int(e['friction']) >= 3 else 'low' if e['friction'] else ''}"
        html += f"""
        <tr>
            <td>{dt_str}</td>
            <td>{agent_node}</td>
            <td>{event}</td>
            <td class="{status_class}">{e['status']}</td>
            <td class="{friction_class}">{e['friction']}</td>
        </tr>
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

    matrix = compute_probability_matrix(entries)
    print(f"Probability matrix: {len(matrix)} agent/node combinations")

    acute = compute_acute_triggers(entries)
    print(f"Acute circuit-breakers: {len(acute)}")

    html = build_html(entries, phase_info, matrix, acute)

    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Written: {OUTPUT_HTML}")

    try:
        OUTPUT_DESKTOP.write_text(html, encoding="utf-8")
        print(f"Written: {OUTPUT_DESKTOP}")
    except Exception as exc:
        print(f"Could not write to Desktop: {exc}")


if __name__ == "__main__":
    main()
