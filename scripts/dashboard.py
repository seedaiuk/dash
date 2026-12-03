#!/usr/bin/env python3
"""
dashboard.py — Generate a daily 7-Agent predictive dashboard HTML report.

Reads goals from H:/Shared drives/SeedAI/darren/docs/goals.md and computes
probability of completing each goal based on vault log records, using the
predictive model from H:/Shared drives/SeedAI/core/docs/predictive.md.

Modern, interactive health-monitoring dashboard inspired by patient vitals
dashboards. Run daily: python scripts/dashboard.py

Output: dashboard.html (vault root + Desktop copy)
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
LOGO_FILE = VAULT / "scripts" / "logo.png"
OUTPUT_HTML = VAULT / "dashboard.html"
OUTPUT_DESKTOP = Path(r"C:\Users\vivobook\Desktop\dashboard.html")

# Predictive model constants from predictive.md
GLOBAL_BASELINE_FAILURE = 0.16
PSEUDOCOUNT_WEIGHT = 5
FRICTION_HIGH = 4

# User-stated phase
USER_STATED_PHASE = "Phase 2: Load Test (end)"

AGENT_CONFIG = {
    "Horizon": {"color": "#0066cc", "accent": "#4da6ff", "icon": "🎯"},
    "Environmental": {"color": "#009933", "accent": "#66cc66", "icon": "🏠"},
    "Biological": {"color": "#cc0000", "accent": "#ff6666", "icon": "❤️"},
    "Cognitive": {"color": "#cc6600", "accent": "#ff9933", "icon": "🧠"},
    "Financial": {"color": "#660099", "accent": "#b366ff", "icon": "💰"},
    "Pending": {"color": "#996600", "accent": "#ffcc66", "icon": "📋"},
    "Social": {"color": "#006699", "accent": "#66b2ff", "icon": "🤝"},
    "Temporal": {"color": "#990066", "accent": "#cc66cc", "icon": "⏳"},
}


# ---------------------------------------------------------------------------
# Goals parsing
# ---------------------------------------------------------------------------

def parse_goals(text: str) -> list[dict]:
    goals: list[dict] = []
    current: dict | None = None

    for line in text.splitlines():
        ls = line.strip()
        if ls.startswith("### "):
            if current:
                goals.append(current)
            current = {
                "name": ls[4:].strip(),
                "parent_node": "",
                "target_value": "",
                "start_date": "",
                "target_end_date": "",
                "status": "",
                "friction_threshold": "",
            }
            continue
        if current is None:
            continue
        if ls.startswith("- **Parent Node:**"):
            current["parent_node"] = ls.split("**Parent Node:**", 1)[1].strip()
        elif ls.startswith("- **Target Value:**"):
            current["target_value"] = ls.split("**Target Value:**", 1)[1].strip()
        elif ls.startswith("- **Start Date:**"):
            current["start_date"] = ls.split("**Start Date:**", 1)[1].strip()
        elif ls.startswith("- **Target End Date:**"):
            current["target_end_date"] = ls.split("**Target End Date:**", 1)[1].strip()
        elif ls.startswith("- **Status:**"):
            current["status"] = ls.split("**Status:**", 1)[1].strip()
        elif ls.startswith("- **Friction Threshold:**"):
            current["friction_threshold"] = ls.split("**Friction Threshold:**", 1)[1].strip()

    if current:
        goals.append(current)

    return goals


def load_goals() -> list[dict]:
    if not GOALS_FILE.exists():
        print(f"WARNING: {GOALS_FILE} not found.")
        return []
    return parse_goals(GOALS_FILE.read_text(encoding="utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Vault loading
# ---------------------------------------------------------------------------

def load_entries() -> list[dict]:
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
# Predictive model
# ---------------------------------------------------------------------------

def bayesian_smooth(rate: float, n: int, prior: float = GLOBAL_BASELINE_FAILURE,
                    k: int = PSEUDOCOUNT_WEIGHT) -> float:
    if n == 0:
        return prior
    return (rate * n + prior * k) / (n + k)


def risk_status(smoothed: float) -> str:
    if smoothed >= 0.75:
        return "CRITICAL"
    if smoothed >= 0.40:
        return "ELEVATED"
    if smoothed >= 0.20:
        return "WATCH"
    return "MAINTAIN"


def compute_probability_matrix(entries: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in entries:
        groups[(e["agent_number"], e["agent_name"], e["agent_node"])].append(e)

    matrix = []
    for (agent_num, agent_name, agent_node), rows in groups.items():
        n = len(rows)
        fails = sum(1 for e in rows if e["status"] == "Fail")
        partials = sum(1 for e in rows if e["status"] == "Partial")
        failure_count = fails + partials
        raw_rate = failure_count / n if n else 0
        smoothed_fail = bayesian_smooth(raw_rate, n)
        smoothed_success = 1.0 - smoothed_fail
        matrix.append({
            "agent_number": agent_num,
            "agent_name": agent_name,
            "agent_node": agent_node,
            "n": n,
            "fails": fails,
            "partials": partials,
            "raw_rate": raw_rate,
            "smoothed_fail": smoothed_fail,
            "smoothed_success": smoothed_success,
            "status": risk_status(smoothed_fail),
        })
    matrix.sort(key=lambda x: x["smoothed_fail"], reverse=True)
    return matrix


def compute_acute_triggers(entries: list[dict]) -> list[dict]:
    latest: dict[tuple, dict] = {}
    for e in entries:
        key = (e["agent_number"], e["agent_node"])
        if key not in latest or e["datetime"] > latest[key]["datetime"]:
            latest[key] = e

    triggers = []
    for (agent_num, agent_node), e in latest.items():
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
            triggers.append({
                "agent_name": e["agent_name"],
                "agent_node": agent_node,
                "event": e["event"],
                "datetime": e["datetime"],
                "friction": friction,
                "reason": (f"friction {friction} ≥ {FRICTION_HIGH}" if friction >= FRICTION_HIGH else "") +
                          (f"; BPM {e['event_value']} > 95" if bpm_spike else ""),
            })
    triggers.sort(key=lambda x: x["datetime"], reverse=True)
    return triggers


# ---------------------------------------------------------------------------
# Goal probabilities (per goals.md rules)
# ---------------------------------------------------------------------------

def compute_goal_probabilities(goals: list[dict], entries: list[dict],
                               now: datetime) -> list[dict]:
    results = []
    for goal in goals:
        pn = goal["parent_node"]
        m = re.match(r"Agent (\d+):\s*`([^`]+)`\s*\\\s*`([^`]+)`", pn)
        if not m:
            m = re.match(r"Agent (\d+):\s*`([^`]+)`\s*->\s*`([^`]+)`", pn)
        if not m:
            m = re.match(r"Agent (\d+):\s*([^\\]+)\s*\\\s*(.+)", pn)
        if not m:
            m2 = re.match(r"Agent (\d+):\s*(.+)", pn)
            if m2:
                agent_num = m2.group(1).strip()
                agent_name = m2.group(2).strip().strip("`")
                agent_node = ""
            else:
                agent_num, agent_name, agent_node = "", pn.strip("`"), ""
        else:
            agent_num = m.group(1).strip()
            agent_name = m.group(2).strip()
            agent_node = m.group(3).strip()
            if " " in agent_node:
                agent_node_alt = agent_node.split()[1]
                agent_node = agent_node.split()[0]
            else:
                agent_node_alt = None

        if agent_node_alt:
            matching = [e for e in entries
                        if e["agent_name"] == agent_name
                        and (e["agent_node"] == agent_node
                             or e["agent_node"] == agent_node_alt)]
        else:
            matching = [e for e in entries
                        if e["agent_name"] == agent_name
                        and (not agent_node or e["agent_node"] == agent_node)]

        if not matching and agent_node:
            matching = [e for e in entries if e["agent_name"] == agent_name]

        n = len(matching)
        successes = sum(1 for e in matching if e["status"] == "Success")
        fails = sum(1 for e in matching if e["status"] == "Fail")
        partials = sum(1 for e in matching if e["status"] == "Partial")

        cutoff_30d = now - timedelta(days=30)
        recent = [e for e in matching if e["datetime"] >= cutoff_30d]
        recent_hf = [e for e in recent if e["friction"] and int(e["friction"]) >= FRICTION_HIGH]

        raw_success_rate = successes / n if n else 0
        smoothed_success = bayesian_smooth(raw_success_rate, n,
                                           prior=1.0 - GLOBAL_BASELINE_FAILURE,
                                           k=PSEUDOCOUNT_WEIGHT)

        start_dt = end_dt = None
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

        recent_success_rate = (sum(1 for e in recent if e["status"] == "Success") / len(recent)
                               if recent else 0.0)
        momentum_weight = 0.3 if recent else 0.0
        data_confidence = min(1.0, n / 20.0)

        base_prob = (smoothed_success * (0.7 * data_confidence + 0.3)
                     + recent_success_rate * momentum_weight)

        is_blocked = len(recent_hf) > 0
        if is_blocked:
            base_prob *= 0.4

        prob = max(0.0, min(1.0, base_prob))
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
            "parent_node": pn,
            "target_value": goal["target_value"],
            "start_date": goal["start_date"],
            "target_end_date": goal["target_end_date"],
            "status": goal["status"],
            "is_blocked": is_blocked,
            "n": n,
            "successes": successes,
            "fails": fails,
            "partials": partials,
            "smoothed_success": smoothed_success,
            "probability": prob,
            "prob_label": prob_label,
            "time_factor": time_factor,
            "recent_high_friction": len(recent_hf),
            "recent_success_rate": recent_success_rate,
        })

    results.sort(key=lambda x: x["probability"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

def p_color(prob: float) -> str:
    if prob >= 0.75:
        return "#10b981"
    if prob >= 0.50:
        return "#84cc16"
    if prob >= 0.25:
        return "#f59e0b"
    return "#ef4444"


def p_color_hex(prob: float) -> str:
    return p_color(prob)


def friction_color(friction: str) -> str:
    try:
        f = int(friction)
    except Exception:
        return "#999999"
    if f >= 4:
        return "#ef4444"
    if f >= 3:
        return "#f59e0b"
    if f >= 2:
        return "#eab308"
    return "#22c55e"


def status_color(status: str) -> str:
    return {
        "Success": "#22c55e",
        "Partial": "#f59e0b",
        "Fail": "#ef4444",
        "Warning": "#f59e0b",
        "Active": "#3b82f6",
    }.get(status, "#94a3b8")


def build_html(entries: list[dict], phase_info: dict,
               matrix: list[dict], acute: list[dict],
               goals: list[dict], goal_results: list[dict],
               now: datetime) -> str:
    cutoff_30d = now - timedelta(days=30)
    cutoff_14d = now - timedelta(days=14)

    recent_30d = [e for e in entries if e["datetime"] >= cutoff_30d]
    recent_14d = [e for e in entries if e["datetime"] >= cutoff_14d]
    agent_30d = Counter(e["agent_name"] for e in recent_30d)
    status_30d = Counter(e["status"] for e in recent_30d)
    f30d = [int(e["friction"]) for e in recent_30d if e["friction"]]
    avg_f = sum(f30d) / len(f30d) if f30d else 0
    hf_count = sum(1 for x in f30d if x >= 4)

    monthly: dict[str, int] = defaultdict(int)
    for e in recent_30d:
        monthly[e["date"][:7]] += 1
    months = sorted(monthly.keys())[-6:]

    top_risks = matrix[:6]
    recent_sorted = sorted(recent_14d, key=lambda e: e["datetime"], reverse=True)[:20]
    hf_entries = [e for e in recent_30d if e["friction"] and int(e["friction"]) >= 4]
    hf_entries.sort(key=lambda e: e["datetime"], reverse=True)

    phase_key = phase_info["name"].split(":")[0].strip().replace("Phase ", "").lower()

    # Goal cards HTML - patient vitals style
    goal_cards = ""
    for g in goal_results:
        pct = g["probability"] * 100
        blocked = g["is_blocked"]
        pc = p_color(g["probability"])
        blocked_badge = ('<span class="status-chip blocked-chip">⚠ BLOCKED</span>'
                         if blocked else '')
        card_class = "vital-card blocked" if blocked else "vital-card"

        # Determine primary agent color for this goal
        agent_display_name = g["parent_node"].split(":")[1].strip().split("\\")[0].strip("`")
        agent_style = AGENT_CONFIG.get(agent_display_name, {"color": "#94a3b8", "accent": "#64748b", "icon": "📋"})
        agent_icon = agent_style["icon"]
        agent_color = agent_style["color"]

        html = f"""
        <article class="{card_class}" onclick="toggleDetail(this)">
            <div class="vital-header">
                <div class="vital-agent-icon" style="background:{agent_color}20; color:{agent_color};">
                    {agent_icon}
                </div>
                <div class="vital-title">
                    <h3>{g['name']}</h3>
                    <span class="prob-badge { 'prob-high' if pct>=75 else 'prob-med' if pct>=50 else 'prob-low' if pct>=25 else 'prob-verylow'}">{pct:.0f}%</span>
                </div>
                { '<span class="status-chip blocked-chip">⚠ BLOCKED</span>' if blocked else '' }
            </div>
            <div class="vital-body">
                <div class="vital-meta">
                    <span class="meta-item"><strong>Parent Node:</strong> {g['parent_node']}</span>
                    <span class="meta-item"><strong>Target:</strong> {g['target_value']}</span>
                    <span class="meta-item"><strong>Window:</strong> {g['start_date']} → {g['target_end_date']}</div>
                    <span class="meta-item"><strong>Entries:</strong> {g['n']} (S:{g['successes']} F:{g['fails']} P:{g['partials']})</div>
                    <span class="meta-item"><strong>Recent HF:</strong> {g['recent_high_friction']}</div>
                </div>
                <div class="prob-container">
                    <div class="prob-label">Completion Probability</div>
                    <div class="prob-bar">
                        <div class="prob-fill" style="width:{pct}%; background:{pc};"></div>
                    </div>
                    <div class="prob-value">{pct:.0f}% — {g['prob_label']}</div>
                </div>
            </div>
            <div class="goal-detail" style="display:none;">
                <p><strong>Smoothed success rate:</strong> {g['smoothed_success']:.1%}</p>
                <p><strong>Recent success rate (30d):</strong> {g['recent_success_rate']*100:.0f}%</p>
                <p><strong>Time elapsed in window:</strong> {g['time_factor']*100:.0f}%</p>
                <p><strong>Rule 4 status:</strong> {g['status']}</p>
            </div>
        </article>
"""
        goal_cards += html

    # Matrix rows
    matrix_rows = ""
    for i, m in enumerate(matrix[:10], 1):
        rc = f"risk-{m['status'].lower()}"
        ac = AGENT_CONFIG.get(m["agent_name"], {}).get("color", "#94a3b8")
        matrix_rows += f"""
        <tr>
            <td><span class="rank-badge">{i}</span></td>
            <td>
                <div class="agent-cell">
                    <span class="agent-dot" style="background:{ac};"></span>
                    Agent {m['agent_number']}: {m['agent_name']}
                </div>
            </td>
            <td>{m['agent_node']}</td>
            <td>{m['n']}</td>
            <td>{m['fails']}</td>
            <td>{m['partials']}</td>
            <td>{m['smoothed_fail']:.1%}</td>
            <td>{m['smoothed_success']:.1%}</td>
            <td class="{rc}">{m['status']}</td>
        </tr>
"""

    # Acute triggers
    acute_rows = ""
    if acute:
        for t in acute:
            acute_rows += f"""
        <tr class="alert-row">
            <td>{t['datetime'].strftime('%Y-%m-%d %H:%M')}</td>
            <td>Agent {t['agent_name']}</td>
            <td>{t['agent_node']}</td>
            <td>{t['event'][:55]}{'…' if len(t['event'])>55 else ''}</td>
            <td class="friction-high">{t['friction']}</td>
            <td>{t['reason']}</td>
        </tr>
"""
    else:
        acute_rows = '<tr><td colspan="6" style="text-align:center;color:#64748b;">No active acute circuit-breakers.</td></tr>'

    # High friction alerts
    hf_rows = ""
    if hf_entries:
        for e in hf_entries[:10]:
            hf_rows += f"""
        <tr>
            <td>{e['datetime'].strftime('%Y-%m-%d %H:%M')}</td>
            <td>Agent {e['agent_number']}: {e['agent_name']}</td>
            <td>{e['agent_node']}</td>
            <td>{e['event'][:45]}{'…' if len(e['event'])>45 else ''}</td>
            <td class="friction-high">{e['friction']}</td>
        </tr>
"""
    else:
        hf_rows = '<tr><td colspan="5" style="text-align:center;color:#64748b;">No high friction alerts.</td></tr>'

    # Recent entries
    recent_rows = ""
    for e in recent_sorted:
        dt_str = e["datetime"].strftime('%m-%d %H:%M')
        sc = f"status-{e['status'].lower()}"
        fc = f"friction-{ 'high' if e['friction'] and int(e['friction'])>=4 else 'med' if e['friction'] and int(e['friction'])>=3 else 'low' if e['friction'] else ''}"
        recent_rows += f"""
        <tr>
            <td>{dt_str}</td>
            <td>Agent {e['agent_number']}: {e['agent_name']}</td>
            <td>{e['agent_node']}</td>
            <td>{e['event'][:40]}{'…' if len(e['event'])>40 else ''}</td>
            <td class="{sc}">{e['status']}</td>
            <td class="{fc}">{e['friction']}</td>
        </tr>
"""

    # Monthly data for Chart.js
    monthly_labels = ",".join(f"'{m}'" for m in months)
    monthly_values = ",".join(str(monthly[m]) for m in months)

    # Agent distribution for Chart.js
    agent_labels = ",".join(f"'{a}'" for a in agent_30d.keys())
    agent_values = ",".join(str(v) for v in agent_30d.values())
    agent_colors = ",".join(f"'{AGENT_CONFIG.get(a, {}).get('color', '#94a3b8')}'" for a in agent_30d.keys())

    # Read logo as base64 for embedding
    logo_b64 = ""
    if LOGO_FILE.exists():
        import base64
        logo_b64 = base64.b64encode(LOGO_FILE.read_bytes()).decode("ascii")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>7-Agent Predictive Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
        --bg: #0f172a;
        --card: rgba(30, 41, 59, 0.6);
        --card-hover: rgba(51, 65, 85, 0.6);
        --text: #f8fafc;
        --muted: #94a3b8;
        --accent: #22d3ee;
        --accent-glow: rgba(56, 189, 248, 0.4);
        --success: #22c55e;
        --warning: #f59e0b;
        --danger: #ef4444;
        --border: rgba(255,255,255,0.08);
        --glow: rgba(56, 189, 248, 0.2);
    }}

    html {{ scroll-behavior: smooth; }}
    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: var(--bg);
        color: var(--text);
        padding: 0;
        line-height: 1.6;
        min-height: 100vh;
        background-image:
            radial-gradient(circle at 25% 25%, rgba(56, 189, 248, 0.08) 0%, transparent 50%),
            radial-gradient(circle at 75% 75%, rgba(139, 92, 246, 0.08) 0%, transparent 50%);
    }}

    .container {{ max-width: 1400px; margin: 0 auto; padding: 32px 24px; }}

    /* Header with logo */
    .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 40px; }}
    .logo-badge {{
        display: flex;
        align-items: center;
        gap: 16px;
        background: rgba(255,255,255,0.05);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 12px 24px;
        backdrop-filter: blur(10px);
    }}
    .logo-img {{
        width: 48px;
        height: 48px;
        border-radius: 14px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }}
    .header-text h1 {{
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 2px;
    }}
    .header-text h1 span {{ color: var(--accent); }}
    .header-text p {{ color: var(--muted); font-size: 0.875rem; }}

    .phase-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        margin-left: auto;
    }}
    .phase-2 {{ background: rgba(245, 158, 11, 0.15); color: var(--warning); border: 1px solid rgba(245, 158, 11, 0.3); }}

    /* Stats grid */
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 32px; }}
    .stat-card {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 24px;
        transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
        cursor: pointer;
    }}
    .stat-card:hover {{ transform: translateY(-4px); border-color: var(--accent); box-shadow: 0 8px 32px var(--glow); }}
    .stat-card.stat-clickable {{ cursor: pointer; }}
    .stat-value {{ font-size: 2.75rem; font-weight: 800; margin-bottom: 6px; letter-spacing: -0.02em; }}
    .stat-label {{ color: var(--muted); font-size: 0.875rem; font-weight: 500; }}
    .stat-value.danger {{ color: var(--danger); }}
    .stat-value.success {{ color: var(--success); }}
    .stat-value.warn {{ color: var(--warning); }}
    .stat-value.accent {{ color: var(--accent); }}

    /* Sections */
    .section {{ margin-bottom: 32px; }}
    .section-title {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 20px;
    }}
    .section-title h2 {{
        font-size: 1.125rem;
        font-weight: 700;
    }}
    .section-title .dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--accent);
        box-shadow: 0 0 12px var(--accent-glow);
    }}

    /* Goals grid - patient vitals cards */
    .goals-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 20px; }}
    .vital-card {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 28px;
        cursor: pointer;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }}
    .vital-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 4px;
        background: linear-gradient(90deg, var(--accent), #a855f7);
        opacity: 0;
        transition: opacity 0.3s;
    }}
    .vital-card:hover {{ transform: translateY(-6px); border-color: var(--accent); box-shadow: 0 12px 40px rgba(0,0,0,0.4); }}
    .vital-card:hover::before {{ opacity: 1; }}
    .vital-card.blocked {{ border-color: var(--danger); }}
    .vital-card.blocked:hover {{ border-color: var(--danger); box-shadow: 0 12px 40px rgba(239, 68, 68, 0.2); }}

    .vital-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 18px;
    }}
    .vital-left {{ display: flex; align-items: center; gap: 12px; }}
    .vital-agent-icon {{
        width: 40px;
        height: 40px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
    }}
    .vital-title h3 {{ font-size: 1.1rem; font-weight: 700; margin-bottom: 2px; }}
    .prob-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 10px;
        font-size: 0.75rem;
        font-weight: 700;
    }}
    .prob-high {{ background: rgba(34, 197, 94, 0.15); color: var(--success); }}
    .prob-med {{ background: rgba(132, 204, 22, 0.15); color: var(--warning); }}
    .prob-low {{ background: rgba(245, 158, 11, 0.15); color: var(--warning); }}
    .prob-verylow {{ background: rgba(239, 68, 68, 0.15); color: var(--danger); }}
    .status-chip {{
        font-size: 0.68rem;
        padding: 4px 10px;
        border-radius: 6px;
        background: rgba(239, 68, 68, 0.15);
        color: var(--danger);
        border: 1px solid rgba(239, 68, 68, 0.3);
        font-weight: 600;
    }}

    .vital-body {{ }}
    .goal-meta {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 18px; }}
    .goal-meta span {{ display: inline-block; margin-right: 18px; }}
    .prob-container {{ }}
    .prob-label {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 10px; }}
    .prob-bar {{ height: 10px; background: rgba(255,255,255,0.08); border-radius: 5px; overflow: hidden; }}
    .prob-fill {{ height: 100%; border-radius: 5px; transition: width 1.2s ease; }}
    .prob-value {{ font-size: 0.95rem; font-weight: 700; margin-top: 8px; }}

    .goal-detail {{
        margin-top: 18px;
        padding-top: 16px;
        border-top: 1px solid var(--border);
        font-size: 0.875rem;
        color: var(--muted);
    }}
    .goal-detail p {{ margin-bottom: 6px; }}

    /* Tables */
    .section-subtitle {{ color: var(--muted); font-size: 0.875rem; margin-bottom: 16px; }}
    .table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 20px; overflow: hidden; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{
        background: rgba(255,255,255,0.03);
        color: var(--muted);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 14px 20px;
        text-align: left;
        font-weight: 600;
    }}
    td {{ padding: 14px 20px; border-bottom: 1px solid var(--border); font-size: 0.875rem; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover {{ background: rgba(255,255,255,0.03); }}

    .rank-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        background: rgba(255,255,255,0.05);
        font-size: 0.8rem;
        font-weight: 700;
        color: var(--muted);
    }}

    .agent-cell {{ display: flex; align-items: center; gap: 8px; }}
    .agent-dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
    }}

    .risk-critical {{ color: var(--danger); font-weight: 700; }}
    .risk-elevated {{ color: #f97316; font-weight: 700; }}
    .risk-watch {{ color: var(--warning); font-weight: 600; }}
    .risk-maintain {{ color: var(--success); font-weight: 600; }}

    .alert-table {{ width: 100%; background: rgba(127, 29, 29, 0.1); border: 1px solid rgba(239, 68, 68, 0.2); border-radius: 20px; overflow: hidden; }}
    .alert-table th {{
        background: rgba(239, 68, 68, 0.1);
        color: var(--danger);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 14px 20px;
        text-align: left;
        font-weight: 600;
    }}
    .alert-table td {{ padding: 14px 20px; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.875rem; }}

    .friction-high {{ color: var(--danger); font-weight: 700; }}
    .friction-med {{ color: #f59e0b; font-weight: 600; }}
    .friction-low {{ color: var(--success); font-weight: 600; }}

    .status-success {{ color: var(--success); }}
    .status-partial {{ color: var(--warning); }}
    .status-fail {{ color: var(--danger); }}

    .chart-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 28px; margin-bottom: 24px; }}
    .chart-wrap h3 {{ font-size: 1rem; color: var(--muted); margin-bottom: 20px; font-weight: 600; }}

    .footer {{
        margin-top: 48px;
        padding-top: 24px;
        border-top: 1px solid var(--border);
        color: var(--muted);
        font-size: 0.875rem;
        text-align: center;
    }}
    .footer code {{ background: rgba(255,255,255,0.08); padding: 2px 6px; border-radius: 4px; color: var(--accent); }}

    .toggle-hint {{ font-size: 0.75rem; color: var(--muted); margin-top: 8px; }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div class="logo-badge">
            <img class="logo-img" src="data:image/png;base64,{logo_b64}" alt="7-Agent Logo">
            <div class="header-text">
                <h1>7-Agent <span>Dashboard</span></h1>
                <p>Predictive Health Monitor • {now.strftime('%Y-%m-%d %H:%M')}</p>
            </div>
        </div>
        <div class="phase-badge phase-{phase_key}">
            {phase_info['name']}
            <span style="font-weight:400; opacity:0.8;">· {phase_info['confidence'].title()} confidence</span>
        </div>
    </div>

    <div class="grid">
        <div class="stat-card stat-clickable">
            <div class="stat-value">{len(entries):,}</div>
            <div class="stat-label">Total Log Entries</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value">{len(recent_30d)}</div>
            <div class="stat-label">Entries (30 Days)</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value {'stat-value-danger' if avg_f > 2 else 'stat-value-warn' if avg_f > 1 else 'stat-value-success'}">{avg_f:.1f}</div>
            <div class="stat-label">Avg Friction (30d)</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value {'stat-value-danger' if hf_count > 0 else 'stat-value-success'}">{hf_count}</div>
            <div class="stat-label">High Friction (≥4)</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value">{len(acute)}</div>
            <div class="stat-label">Acute Circuit-Breakers</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value">{status_30d.get('Success', 0)}</div>
            <div class="stat-label">Successes (30d)</div>
        </div>
        <div class="stat-card stat-clickable">
            <div class="stat-value">{status_30d.get('Partial', 0) + status_30d.get('Fail', 0)}</div>
            <div class="stat-label">Partial + Fail (30d)</div>
        </div>
    </div>

    <!-- GOALS -->
    <div class="section">
        <div class="section-title"><div class="dot"></div><h2>Goal Completion Probability</h2></div>
        <p class="section-subtitle">
            Bayesian-smoothed success rate per <em>predictive.md</em>. Reduced ×0.4 if any recent (30d) entry has friction ≥ 4 (<em>goals.md</em> Rule 3).
        </p>
        <div class="goals-grid">
            {goal_cards}
        </div>
        <p class="toggle-hint">Click any goal card to expand details</p>
    </div>

    <!-- CHARTS -->
    <div class="section" style="display:grid; grid-template-columns: 1fr 1fr; gap:24px;">
        <div class="chart-wrap">
            <h3>Monthly Entry Volume</h3>
            <canvas id="monthlyChart"></canvas>
        </div>
        <div class="chart-wrap">
            <h3>Agent Distribution (30d)</h3>
            <canvas id="agentChart"></canvas>
        </div>
    </div>

    <!-- MATRIX -->
    <div class="section">
        <div class="section-title"><div class="dot" style="background:var(--warning);"></div><h2>Probability Matrix — Trend Risk</h2></div>
        <p class="section-subtitle">
            Smoothed failure rate = (raw × n + 0.16 × 5) / (n + 5). Status: CRITICAL ≥75% | ELEVATED ≥40% | WATCH ≥20% | MAINTAIN &lt;20%
        </p>
        <div class="table-wrap">
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th>Rank</th><th>Agent / Node</th><th>Entries</th><th>Fails</th><th>Partials</th><th>Raw Fail Rate</th><th>Smoothed Failure</th><th>Smoothed Success</th><th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {matrix_rows}
                </tbody>
            </table>
        </div>
    </div>

    <!-- ACUTE TRIGGERS -->
    <div class="section">
        <div class="section-title"><div class="dot" style="background:var(--danger);"></div><h2>Acute Circuit-Breakers</h2></div>
        <p class="section-subtitle">
            Agent 2 (Biological) or Agent 3 (Cognitive). Triggered when latest entry has friction ≥ 4 or BPM telemetry &gt; 95.
        </p>
        <div class="table-wrap">
            <table class="alert-table">
                <thead>
                    <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Friction</th><th>Reason</th></tr>
                </thead>
                <tbody>
                    {acute_rows}
                </tbody>
            </table>
        </div>
    </div>

    <!-- HIGH FRICTION -->
    <div class="section">
        <div class="section-title"><div class="dot" style="background:var(--danger);"></div><h2>High Friction Alerts (30d)</h2></div>
        <div class="table-wrap">
            <table class="matrix-table">
                <thead>
                    <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Friction</th></tr>
                </thead>
                <tbody>
                    {hf_rows}
                </tbody>
            </table>
        </div>
    </div>

    <!-- RECENT -->
    <div class="section">
        <div class="section-title"><div class="dot"></div><h2>Recent Entries (14 Days)</h2></div>
        <div class="table-wrap">
            <table class="recent-table">
                <thead>
                    <tr><th>DateTime</th><th>Agent / Node</th><th>Event</th><th>Status</th><th>Friction</th></tr>
                </thead>
                <tbody>
                    {recent_rows}
                </tbody>
            </table>
        </div>
    </div>

    <div class="footer">
        Generated {now.strftime('%Y-%m-%d %H:%M')} | Source: Obsidian Vault logs/ + SeedAI goals.md<br>
        Run <code>python scripts/dashboard.py</code> to refresh daily.
    </div>
</div>

<script>
    // Monthly volume chart
    new Chart(document.getElementById('monthlyChart'), {{
        type: 'bar',
        data: {{
            labels: [{monthly_labels}],
            datasets: [{{
                label: 'Entries',
                data: [{monthly_values}],
                backgroundColor: 'rgba(56, 189, 248, 0.7)',
                borderColor: 'rgba(56, 189, 248, 1)',
                borderWidth: 1,
                borderRadius: 6
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }}, title: {{ display: false }} }},
            scales: {{
                y: {{ beginAtZero: true, grid: {{ color: 'rgba(255,255,255,0.05)' }}, ticks: {{ color: 'var(--muted)' }} }},
                x: {{ grid: {{ display: false }}, ticks: {{ color: 'var(--muted)' }} }}
            }}
        }}
    }});

    // Agent distribution chart
    new Chart(document.getElementById('agentChart'), {{
        type: 'doughnut',
        data: {{
            labels: [{agent_labels}],
            datasets: [{{
                data: [{agent_values}],
                backgroundColor: [{agent_colors}],
                borderWidth: 0,
                hoverOffset: 4
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                legend: {{ position: 'bottom', labels: {{ color: 'var(--muted)', padding: 20 }} }},
                title: {{ display: false }}
            }}
        }}
    }});

    // Toggle goal detail
    function toggleDetail(card) {{
        const detail = card.querySelector('.goal-detail');
        const isHidden = detail.style.display === 'none';
        document.querySelectorAll('.goal-detail').forEach(d => d.style.display = 'none');
        detail.style.display = isHidden ? 'block' : 'none';
    }}
</script>
</body>
</html>
"""
    return html


def main() -> None:
    entries = load_entries()
    print(f"Loaded {len(entries)} vault entries")

    goals = load_goals()
    print(f"Loaded {len(goals)} goals from goals.md")

    now = max(e["datetime"] for e in entries) if entries else datetime.now()
    cutoff_30d = now - timedelta(days=30)
    recent = [e for e in entries if e["datetime"] >= cutoff_30d]

    phase_info = {"name": USER_STATED_PHASE, "confidence": "user-stated", "total_recent": len(recent)}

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
