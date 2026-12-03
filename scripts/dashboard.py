#!/usr/bin/env python3
r"""
dashboard.py — Generate a daily 7-Agent predictive dashboard HTML report.

Reads goals from H:/Shared drives/SeedAI/darren/docs/goals.md and computes
probability of completing each goal based on vault log records, using the
predictive model from H:/Shared drives/SeedAI/core/docs/predictive.md.

Rules from goals.md:
  1. Query Evaluation: Read directly from latest Agent 0 / Horizon / Goals entries.
  2. Delta Tracking: Cross-reference daily operational logs (Agents 1-7) against
     the corresponding Horizon Goal to assess progress.
  3. Friction Assessment: If related daily operational logs show friction >= 4,
     flag the parent Horizon Goal as "High Friction / Blocked."
  4. Status Lifecycle: Goal status remains "Partial" until explicit completion
     telemetry transitions it to "Success."

Predictive math from predictive.md:
  - Bayesian-smoothed rate: (rate * n + prior * k) / (n + k)
    where prior = 16% (global baseline failure rate), k = 5 (pseudocount weight)
  - Failure rate = (Fail + Partial) / total entries for that agent/node
  - Risk status: CRITICAL >= 75% | ELEVATED >= 40% | WATCH >= 20% | MAINTAIN < 20%

Usage:
    python scripts/dashboard.py

Output: C:\Users\vivobook\Documents\Obsidian Vault\dashboard.html
        (also written to C:\Users\vivobook\Desktop\dashboard.html)
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VAULT = Path(r"C:\Users\vivobook\Documents\Obsidian Vault")
LOGS = VAULT / "logs"
GOALS_FILE = Path(r"H:\Shared drives\SeedAI\darren\docs\goals.md")
OUTPUT_HTML = VAULT / "dashboard.html"
OUTPUT_DESKTOP = Path(r"C:\Users\vivobook\Desktop\dashboard.html")

# Predictive model constants from predictive.md
GLOBAL_BASELINE_FAILURE = 0.16
PSEUDOCOUNT_WEIGHT = 5
FRICTION_HIGH = 4

# User-stated phase (can be edited as phases change)
USER_STATED_PHASE = "Phase 2: Load Test (end)"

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


# ---------------------------------------------------------------------------
# Goals parsing (from goals.md)
# ---------------------------------------------------------------------------

def parse_goals(text: str) -> list[dict]:
    """Parse Active Goals from goals.md into a list of goal dicts."""
    goals: list[dict] = []
    current: dict | None = None

    for line in text.splitlines():
        line_stripped = line.strip()

        if line_stripped.startswith("### "):
            if current:
                goals.append(current)
            current = {
                "name": line_stripped[4:].strip(),
                "parent_node": "",
                "target_value": "",
                "start_date": "",
                "target_end_date": "",
                "status": "",
                "friction_threshold": "",
                "raw_lines": [],
            }
            continue

        if current is None:
            continue

        current["raw_lines"].append(line)

        if line_stripped.startswith("- **Parent Node:**"):
            current["parent_node"] = line_stripped.split("**Parent Node:**", 1)[1].strip()
        elif line_stripped.startswith("- **Target Value:**"):
            current["target_value"] = line_stripped.split("**Target Value:**", 1)[1].strip()
        elif line_stripped.startswith("- **Start Date:**"):
            current["start_date"] = line_stripped.split("**Start Date:**", 1)[1].strip()
        elif line_stripped.startswith("- **Target End Date:**"):
            current["target_end_date"] = line_stripped.split("**Target End Date:**", 1)[1].strip()
        elif line_stripped.startswith("- **Status:**"):
            current["status"] = line_stripped.split("**Status:**", 1)[1].strip()
        elif line_stripped.startswith("- **Friction Threshold:**"):
            current["friction_threshold"] = line_stripped.split("**Friction Threshold:**", 1)[1].strip()

    if current:
        goals.append(current)

    return goals


def load_goals() -> list[dict]:
    """Load and parse goals.md."""
    if not GOALS_FILE.exists():
        print(f"WARNING: {GOALS_FILE} not found — goals section will be empty.")
        return []
    text = GOALS_FILE.read_text(encoding="utf-8", errors="replace")
    return parse_goals(text)


# ---------------------------------------------------------------------------
# Vault log loading
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Predictive model (per predictive.md)
# ---------------------------------------------------------------------------

def bayesian_smooth(rate: float, n: int, prior: float = GLOBAL_BASELINE_FAILURE,
                    k: int = PSEUDOCOUNT_WEIGHT) -> float:
    """Bayesian-smoothed rate: (rate * n + prior * k) / (n + k)."""
    if n == 0:
        return prior
    return (rate * n + prior * k) / (n + k)


def risk_status(smoothed: float) -> str:
    """CRITICAL >= 75% | ELEVATED >= 40% | WATCH >= 20% | MAINTAIN < 20%."""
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


def compute_probability_matrix(entries: list[dict]) -> list[dict]:
    """Step 2-3 per predictive.md: Group by (agent, node), compute smoothed failure rate."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in entries:
        key = (e["agent_number"], e["agent_name"], e["agent_node"])
        groups[key].append(e)

    matrix = []
    for (agent_num, agent_name, agent_node), rows in groups.items():
        n = len(rows)
        fails = sum(1 for e in rows if e["status"] == "Fail")
        partials = sum(1 for e in rows if e["status"] == "Partial")
        high_friction = sum(1 for e in rows if e["friction"] and int(e["friction"]) >= FRICTION_HIGH)

        failure_count = fails + partials
        raw_failure_rate = failure_count / n if n else 0
        smoothed_failure = bayesian_smooth(raw_failure_rate, n)
        smoothed_success = 1.0 - smoothed_failure
        status = risk_status(smoothed_failure)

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
            "raw_failure_rate": raw_failure_rate,
            "smoothed_failure": smoothed_failure,
            "smoothed_success": smoothed_success,
            "status": status,
            "confidence": confidence,
        })

    matrix.sort(key=lambda x: x["smoothed_failure"], reverse=True)
    return matrix


def compute_acute_triggers(entries: list[dict]) -> list[dict]:
    """Step 3b per predictive.md: Instantaneous circuit-breakers for Agent 2/3."""
    triggers = []
    latest_per_node: dict[tuple, dict] = {}
    for e in entries:
        key = (e["agent_number"], e["agent_node"])
        if key not in latest_per_node or e["datetime"] > latest_per_node[key]["datetime"]:
            latest_per_node[key] = e

    for (agent_num, agent_node), e in latest_per_node.items():
        if agent_num not in ("2", "3"):
            continue
        friction = int(e["friction"]) if e["friction"] else 0
        bpm_spike = False
        if e["agent_node"] == "Telemetry" and e["event_value"]:
            try:
                if int(float(e["event_value"])) > 95:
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


# ---------------------------------------------------------------------------
# Goal completion probability (per goals.md rules)
# ---------------------------------------------------------------------------

def compute_goal_probabilities(goals: list[dict], entries: list[dict],
                               now: datetime) -> list[dict]:
    """Per goals.md rules 1-4: Cross-reference vault logs against each goal,
    compute completion probability, apply friction-based blocking."""
    results = []

    for goal in goals:
        parent_node = goal["parent_node"]
        # Parse "Agent N: `Name` \ `Node`" format from goals.md
        # Backticks in goals.md are markdown formatting, not part of the name
        m = re.match(r"Agent (\d+):\s*`([^`]+)`\s*\\\s*`([^`]+)`", parent_node)
        if not m:
            # Try with `->` separator (e.g., Agent 7: `Temporal` -> `Momentum`)
            m = re.match(r"Agent (\d+):\s*`([^`]+)`\s*->\s*`([^`]+)`", parent_node)
        if not m:
            # Try without backticks
            m = re.match(r"Agent (\d+):\s*([^\\]+)\s*\\\s*(.+)", parent_node)
        if not m:
            # Try agent name only
            m2 = re.match(r"Agent (\d+):\s*(.+)", parent_node)
            if m2:
                agent_num = m2.group(1).strip()
                agent_name = m2.group(2).strip().strip("`")
                agent_node = ""
            else:
                agent_num = ""
                agent_name = parent_node.strip("`")
                agent_node = ""
        else:
            agent_num = m.group(1).strip()
            agent_name = m.group(2).strip()
            agent_node = m.group(3).strip()
            # Handle Social goal with two node parts (e.g., `Interpersonal` `Institutional`)
            # Match entries where agent_node is EITHER part
            agent_node_alt = None
            if " " in agent_node:
                parts = agent_node.split()
                agent_node = parts[0]
                agent_node_alt = parts[1]

        # Find all entries for this agent/node
        # First try exact agent_name + agent_node match
        node_match = agent_node
        if agent_node_alt:
            # Match either node part (e.g., Social/Interpersonal OR Social/Institutional)
            matching = [e for e in entries
                        if e["agent_name"] == agent_name
                        and (e["agent_node"] == agent_node
                             or e["agent_node"] == agent_node_alt)]
        else:
            matching = [e for e in entries
                        if e["agent_name"] == agent_name
                        and (not agent_node or e["agent_node"] == agent_node)]

        # If no exact match and we have a specific node, try agent_name only
        # (handles Revenue → Procurement reclassification etc.)
        if not matching and agent_node:
            matching = [e for e in entries if e["agent_name"] == agent_name]
            matched_by_agent_only = True
        else:
            matched_by_agent_only = False


        n = len(matching)
        successes = sum(1 for e in matching if e["status"] == "Success")
        fails = sum(1 for e in matching if e["status"] == "Fail")
        partials = sum(1 for e in matching if e["status"] == "Partial")

        # Recent (last 30 days) entries for this node
        cutoff_30d = now - timedelta(days=30)
        recent = [e for e in matching if e["datetime"] >= cutoff_30d]
        recent_high_friction = [e for e in recent
                                if e["friction"] and int(e["friction"]) >= FRICTION_HIGH]

        # --- Probability calculation ---
        # Base: smoothed success rate using predictive.md Bayesian smoothing
        # When n=0 (no data), smoothed = prior = 84% success baseline
        raw_success_rate = successes / n if n else 0.0
        smoothed_success = bayesian_smooth(raw_success_rate, n,
                                           prior=1.0 - GLOBAL_BASELINE_FAILURE,
                                           k=PSEUDOCOUNT_WEIGHT)

        # Time factor: days elapsed / total days in goal window
        start_dt = None
        end_dt = None
        try:
            start_dt = datetime.strptime(goal["start_date"], "%Y-%m-%d")
        except Exception:
            pass
        try:
            end_dt = datetime.strptime(goal["target_end_date"], "%Y-%m-%d")
        except Exception:
            pass

        time_factor = 0.0
        if start_dt and end_dt:
            total_days = (end_dt - start_dt).days
            days_elapsed = (now - start_dt).days
            if total_days > 0:
                time_factor = max(0.0, min(1.0, days_elapsed / total_days))

        # Recent momentum: recent success rate for this node
        # When no recent entries, weight less on momentum (0.3) and more on base
        if recent:
            recent_successes = sum(1 for e in recent if e["status"] == "Success")
            recent_success_rate = recent_successes / len(recent)
            momentum_weight = 0.3
        else:
            recent_success_rate = 0.0
            momentum_weight = 0.0

        # Combine: smoothed success (weighted by confidence in data) + momentum
        # When n=0, smoothed_success = 0.84 prior, but we have low confidence
        data_confidence = min(1.0, n / 20.0)  # Full confidence at 20+ entries
        base_prob = smoothed_success * (0.7 * data_confidence + 0.3) \
                    + recent_success_rate * momentum_weight

        # --- Rule 3: Friction Assessment ---
        is_blocked = len(recent_high_friction) > 0
        if is_blocked:
            # High friction in last 30 days significantly reduces probability
            base_prob *= 0.4

        # --- Rule 4: Status Lifecycle ---
        # Goal remains "Partial" until completion telemetry = "Success"
        has_recent_success = any(e["status"] == "Success" for e in recent)
        effective_status = goal["status"]
        if has_recent_success and goal["status"] == "Partial":
            effective_status = f"{goal['status']} → pending completion confirmation"

        # Cap probability
        prob = max(0.0, min(1.0, base_prob))

        # Probability label
        if prob >= 0.75:
            prob_label = "High"
        elif prob >= 0.50:
            prob_label = "Medium"
        elif prob >= 0.25:
            prob_label = "Low"
        else:
            prob_label = "Very Low"

        results.append({
            "name": goal["name"],
            "parent_node": parent_node,
            "agent_number": agent_num,
            "agent_name": agent_name,
            "agent_node": agent_node,
            "matched_by_agent_only": matched_by_agent_only,
            "target_value": goal["target_value"],
            "start_date": goal["start_date"],
            "target_end_date": goal["target_end_date"],
            "status": goal["status"],
            "effective_status": effective_status,
            "friction_threshold": goal["friction_threshold"],
            "n": n,
            "successes": successes,
            "fails": fails,
            "partials": partials,
            "raw_success_rate": raw_success_rate,
            "smoothed_success": smoothed_success,
            "recent_count": len(recent),
            "recent_high_friction": len(recent_high_friction),
            "is_blocked": is_blocked,
            "probability": prob,
            "prob_label": prob_label,
            "time_factor": time_factor,
            "recent_success_rate": recent_success_rate,
        })

    results.sort(key=lambda x: x["probability"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# HTML building
# ---------------------------------------------------------------------------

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
               matrix: list[dict], acute: list[dict],
               goals: list[dict], goal_results: list[dict],
               now: datetime) -> str:
    cutoff_30d = now - timedelta(days=30)
    cutoff_14d = now - timedelta(days=14)

    recent_30d = [e for e in entries if e["datetime"] >= cutoff_30d]
    recent_14d = [e for e in entries if e["datetime"] >= cutoff_14d]

    agent_30d = Counter(e["agent_name"] for e in recent_30d)
    node_30d = Counter(e["agent_node"] for e in recent_30d)
    status_30d = Counter(e["status"] for e in recent_30d)

    frictions_30d = []
    for e in recent_30d:
        try:
            frictions_30d.append(int(e["friction"]))
        except Exception:
            pass
    avg_friction = sum(frictions_30d) / len(frictions_30d) if frictions_30d else 0
    high_friction_count = sum(1 for x in frictions_30d if x >= 4)

    high_friction_entries = [e for e in recent_30d if e["friction"] and int(e["friction"]) >= 4]
    high_friction_entries.sort(key=lambda e: e["datetime"], reverse=True)

    recent_14d_sorted = sorted(recent_14d, key=lambda e: e["datetime"], reverse=True)[:30]

    monthly: dict[str, int] = defaultdict(int)
    for e in recent_30d:
        monthly[e["date"][:7]] += 1

    # Phase badge class
    phase_key = phase_info["name"].split(":")[0].strip().replace("Phase ", "").lower()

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
    .prob-high {{ color: #00ff41; font-weight: bold; }}
    .prob-med {{ color: #cc9900; font-weight: bold; }}
    .prob-low {{ color: #cc6600; font-weight: bold; }}
    .prob-verylow {{ color: #cc0000; font-weight: bold; }}
    .blocked {{ background: #2a1a1a; border: 2px solid #cc0000; border-radius: 6px; padding: 15px; margin-bottom: 20px; }}
    .blocked h3 {{ color: #ff6666; margin-top: 0; }}
    .goal-card {{ background: #1a1a1a; border: 1px solid #333; border-radius: 6px; padding: 15px; margin-bottom: 15px; }}
    .goal-card.blocked {{ border-color: #cc0000; }}
    .prob-bar {{ background: #333; height: 20px; border-radius: 10px; margin-top: 8px; overflow: hidden; }}
    .prob-fill {{ height: 100%; }}
    .generated {{ text-align: center; color: #666; font-size: 0.85em; margin-top: 30px; }}
    .phase-note {{ font-style: italic; color: #888; }}
</style>
</head>
<body>
<div class="container">
    <h1>7-Agent Predictive Dashboard</h1>
    <div class="phase-badge phase-{phase_key}">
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

    <!-- GOALS SECTION — PRIMARY FOCUS -->
    <h2>Goal Completion Probability (per goals.md)</h2>
    <p style="color: #888; font-size: 0.9em; margin-bottom: 10px;">
        Base probability = Bayesian-smoothed success rate per predictive.md.
        Reduced ×0.4 if any recent (30d) entry has friction ≥ 4 (Rule 3).
        Status remains "Partial" until completion telemetry = "Success" (Rule 4).
    </p>
"""

    for g in goal_results:
        blocked_class = " blocked" if g["is_blocked"] else ""
        prob_class = f"prob-{g['prob_label'].lower().replace(' ', '')}"
        pct = g["probability"] * 100
        html += f"""
    <div class="goal-card{blocked_class}">
        <h3 style="margin-top: 0;">{g['name']}
            {' <span style="color:#ff6666;">⚠ BLOCKED</span>' if g['is_blocked'] else ''}
        </h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-bottom: 10px;">
            <div><strong>Parent Node:</strong> {g['parent_node']}</div>
            <div><strong>Target:</strong> {g['target_value']}</div>
            <div><strong>Window:</strong> {g['start_date']} → {g['target_end_date']}</div>
            <div><strong>Status:</strong> <span class="status-partial">{g['effective_status']}</span></div>
            <div><strong>Entries:</strong> {g['n']} (S:{g['successes']} F:{g['fails']} P:{g['partials']})</div>
            <div><strong>Recent High Friction:</strong> {g['recent_high_friction']}</div>
            {'<div style="color:#ff9900;"><strong>Note:</strong> Matched by agent name only (node reclassified in vault)</div>' if g.get('matched_by_agent_only') else ''}
        </div>
        <div style="margin-bottom: 8px;">
            <strong>Completion Probability: {pct:.0f}% — {g['prob_label']}</strong>
        </div>
        <div class="prob-bar">
            <div class="prob-fill" style="width: {pct}%; background: {'#00ff41' if g['probability'] >= 0.75 else '#cc9900' if g['probability'] >= 0.50 else '#cc6600' if g['probability'] >= 0.25 else '#cc0000'};"></div>
        </div>
        <p style="color: #888; font-size: 0.85em; margin: 5px 0 0 0;">
            Smoothed success: {g['smoothed_success']:.1%} | Raw: {g['raw_success_rate']:.1%} |
            Recent (30d): {g['recent_count']} entries, {g['recent_success_rate']:.0%} success |
            Time elapsed: {g['time_factor']:.0%}
        </p>
    </div>
"""

    html += """
    <!-- PROBABILITY MATRIX (agent/node level) -->
    <h2>Probability Matrix — Trend Risk (Bayesian-Smoothed)</h2>
    <p style="color: #888; font-size: 0.9em; margin-bottom: 10px;">
        Smoothed = (failure_rate × n + 0.16 × 5) / (n + 5) per predictive.md.
        Status: CRITICAL ≥75% | ELEVATED ≥40% | WATCH ≥20% | MAINTAIN <20%
    </p>
    <table>
        <tr>
            <th>Rank</th><th>Agent / Node</th><th>Entries</th><th>Fails</th><th>Partials</th><th>High Friction</th><th>Raw Fail Rate</th><th>Smoothed Failure</th><th>Smoothed Success</th><th>Status</th><th>Confidence</th>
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
            <td>{m['raw_failure_rate']:.1%}</td>
            <td>{m['smoothed_failure']:.1%}</td>
            <td>{m['smoothed_success']:.1%}</td>
            <td class="{risk_class}">{m['status']}</td>
            <td class="{conf_class}">{m['confidence']}</td>
        </tr>
"""
    html += """    </table>

    <!-- ACUTE TRIGGERS -->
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
        Generated: {now.strftime('%Y-%m-%d %H:%M')} | Source: Obsidian Vault logs/ + SeedAI goals.md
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

    goals = load_goals()
    print(f"Loaded {len(goals)} goals from goals.md")

    phase_info = {"name": USER_STATED_PHASE, "confidence": "user-stated", "total_recent": 0}
    now = max(e["datetime"] for e in entries) if entries else datetime.now()
    cutoff_30d = now - timedelta(days=30)
    recent = [e for e in entries if e["datetime"] >= cutoff_30d]
    phase_info["total_recent"] = len(recent)

    matrix = compute_probability_matrix(entries)
    print(f"Probability matrix: {len(matrix)} agent/node combinations")

    acute = compute_acute_triggers(entries)
    print(f"Acute circuit-breakers: {len(acute)}")

    goal_results = compute_goal_probabilities(goals, entries, now)
    print(f"Goal probabilities computed for {len(goal_results)} goals")
    for g in goal_results:
        print(f"  {g['name']}: {g['probability']:.0%} ({g['prob_label']}) {'BLOCKED' if g['is_blocked'] else ''}")

    html = build_html(entries, phase_info, matrix, acute, goals, goal_results, now)

    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Written: {OUTPUT_HTML}")

    try:
        OUTPUT_DESKTOP.write_text(html, encoding="utf-8")
        print(f"Written: {OUTPUT_DESKTOP}")
    except Exception as exc:
        print(f"Could not write to Desktop: {exc}")


if __name__ == "__main__":
    main()
