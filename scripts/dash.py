#!/usr/bin/env python3
r"""
dashboard.py — Generate a daily 7-Agent predictive dashboard HTML report.

Reads goals from C:/Users/vivobook/Projects/SeedAI/darren/docs/goals.md and computes
probability of completing each goal based on vault log records, using the
predictive model from C:/Users/vivobook/Projects/SeedAI/core/docs/predictive.md.

Clean light theme. Each goal panel is self-contained: RAG probability ring,
smoothed success rate, recent success rate, time-in-window, and entry counts
— all visible at a glance. Runs daily and writes to the vault root for GitHub
Pages.

Output: index.html (+ logo.png, favicon.ico, apple-touch-icon.png).

Publish to GitHub Pages (free, recommended):
    git add index.html && git commit -m "Update dashboard" && git push
    # then enable Pages in repo Settings → Pages → Build from /docs
"""
from __future__ import annotations

import base64
import html as html_mod
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

# ---------------------------------------------------------------------------
# ARIMA forecast (statsmodels 0.15.0 available on this machine)
# ---------------------------------------------------------------------------
try:
    from statsmodels.tsa.arima.model import ARIMA
    import numpy as np
    HAS_ARIMA = True
except Exception:  # pragma: no cover
    ARIMA = None
    np = None
    HAS_ARIMA = False


def _daily_series(entries: list[dict], metric: str = "count") -> list[tuple[str, float]]:
    """Group entries by date (YYYY-MM-DD) and return [(date, value), ...] sorted.

    metric:
      - "count": number of entries per day
      - "success_rate": fraction of entries with status == "Success" per day
      - "avg_friction": mean friction per day
    """
    by_date: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_date[e["date"]].append(e)

    series = []
    for d in sorted(by_date.keys()):
        day_ents = by_date[d]
        if metric == "count":
            val = float(len(day_ents))
        elif metric == "success_rate":
            val = sum(1 for e in day_ents if e.get("status") == "Success") / len(day_ents)
        elif metric == "avg_friction":
            fvals = [float(e.get("friction", 0)) for e in day_ents if e.get("friction") is not None]
            val = sum(fvals) / len(fvals) if fvals else 0.0
        else:
            val = float(len(day_ents))
        series.append((d, val))
    return series


def _fit_arima_forecast(values: list[float], steps: int = 7) -> dict | None:
    """Fit an ARIMA model and return forecast + confidence intervals.

    Returns None if there is insufficient data or the model fails to converge.
    """
    if not HAS_ARIMA or len(values) < 10:
        return None

    try:
        model = ARIMA(values, order=(1, 1, 1))
        result = model.fit()
        forecast = result.get_forecast(steps=steps)
        pred_mean = forecast.predicted_mean
        conf_int = forecast.conf_int()

        lower = [float(x[0]) for x in conf_int]
        upper = [float(x[1]) for x in conf_int]
        mean = [float(x) for x in pred_mean]

        # AIC for diagnostics
        try:
            aic = float(result.aic)
        except Exception:
            aic = None

        # Order used
        order = (1, 1, 1)

        return {
            "order": order,
            "aic": aic,
            "forecast_mean": mean,
            "forecast_lower": lower,
            "forecast_upper": upper,
            "steps": steps,
        }
    except Exception:
        return None


def compute_arima_forecasts(entries: list[dict], steps: int = 7) -> dict:
    """Compute ARIMA forecasts for the main daily metrics.

    Returns a dict keyed by metric name with forecast data or None.
    """
    if not entries or not HAS_ARIMA:
        return {}

    forecasts: dict = {}

    for metric in ("count", "success_rate", "avg_friction"):
        series = _daily_series(entries, metric)
        dates = [d for d, _ in series]
        values = [v for _, v in series]

        if len(values) < 10:
            continue

        fc = _fit_arima_forecast(values, steps=steps)
        if fc is None:
            continue

        # Build future dates starting the day after the last observed date
        last_date = datetime.strptime(dates[-1], "%Y-%m-%d").date()
        future_dates = [
            (last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            for i in range(steps)
        ]

        forecasts[metric] = {
            "history_dates": dates,
            "history_values": values,
            "forecast_dates": future_dates,
            "forecast_mean": fc["forecast_mean"],
            "forecast_lower": fc["forecast_lower"],
            "forecast_upper": fc["forecast_upper"],
            "order": fc["order"],
            "aic": fc["aic"],
        }

    return forecasts


def _matching_entries_for_goal(agent_name: str, nodes: list[str],
                               entries: list[dict]) -> list[dict]:
    """Return entries matching an agent name and optional set of nodes,
    mirroring the selection used by compute_goal_probabilities."""
    if nodes:
        matching = [e for e in entries
                    if e["agent_name"] == agent_name
                    and e["agent_node"] in nodes]
    else:
        matching = [e for e in entries if e["agent_name"] == agent_name]

    if not matching and agent_name:
        matching = [e for e in entries if e["agent_name"] == agent_name]
    return matching


def _future_dates(last_date_str: str, steps: int) -> list[str]:
    last_date = datetime.strptime(last_date_str, "%Y-%m-%d").date()
    return [(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            for i in range(steps)]


def compute_agent_arima_forecasts(entries: list[dict], steps: int = 7) -> dict:
    """ARIMA forecast of daily entry count per agent.

    Returns a dict keyed by agent name with the same shape as the global
    forecast metric entries (history + 7-day forecast + confidence bands).
    """
    forecasts: dict = {}
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_agent[e["agent_name"]].append(e)

    for agent, ents in by_agent.items():
        series = _daily_series(ents, "count")
        dates = [d for d, _ in series]
        values = [v for _, v in series]
        if len(values) < 10:
            continue
        fc = _fit_arima_forecast(values, steps=steps)
        if fc is None:
            continue
        forecasts[agent] = {
            "history_dates": dates,
            "history_values": values,
            "forecast_dates": _future_dates(dates[-1], steps),
            "forecast_mean": fc["forecast_mean"],
            "forecast_lower": fc["forecast_lower"],
            "forecast_upper": fc["forecast_upper"],
            "order": fc["order"],
            "aic": fc["aic"],
            "steps": steps,
        }
    return forecasts


def compute_goal_arima_forecasts(goals: list[dict], entries: list[dict],
                                 steps: int = 7) -> dict:
    """ARIMA forecast of daily entry count per goal.

    Each goal's series is built from the entries matching that goal's
    agent/node (same selection as the goal probability model). Returns a
    dict keyed by goal name.
    """
    forecasts: dict = {}
    for goal in goals:
        ticks = re.findall(r"`([^`]+)`", goal["parent_node"])
        agent_name = ticks[0].strip() if ticks else goal["parent_node"].strip("`")
        nodes = [t.strip() for t in ticks[1:]] if len(ticks) > 1 else []
        matching = _matching_entries_for_goal(agent_name, nodes, entries)

        series = _daily_series(matching, "count")
        dates = [d for d, _ in series]
        values = [v for _, v in series]
        if len(values) < 10:
            continue
        fc = _fit_arima_forecast(values, steps=steps)
        if fc is None:
            continue
        forecasts[goal["name"]] = {
            "history_dates": dates,
            "history_values": values,
            "forecast_dates": _future_dates(dates[-1], steps),
            "forecast_mean": fc["forecast_mean"],
            "forecast_lower": fc["forecast_lower"],
            "forecast_upper": fc["forecast_upper"],
            "order": fc["order"],
            "aic": fc["aic"],
            "steps": steps,
        }
    return forecasts


def compute_goal_predictions(goals: list[dict], entries: list[dict],
                             now: datetime, steps: int = 7,
                             sort_results: bool = True) -> list[dict]:
    """Wrap the predictive model together with ARIMA forecasting.

    Each returned goal dict carries the probability fields from
    compute_goal_probabilities plus ARIMA forecast fields computed on that
    goal's matching entries:

        forecast_available  — bool, whether a model could be fit (>=10 days)
        forecast_next_day   — predicted entries for the next day
        forecast_7d_total   — predicted entries over the next 7 days
        forecast_trend      — "improving" / "declining" / "stable"

    The forecast and the probability answer different questions (volume
    trend vs completion likelihood) and are kept as separate fields so the
    frontend can render both without one overwriting the other.
    """
    results = compute_goal_probabilities(goals, entries, now,
                                         sort_results=sort_results)
    arima_by_goal = compute_goal_arima_forecasts(goals, entries, steps=steps)
    for g in results:
        fc = arima_by_goal.get(g["name"])
        if fc:
            means = fc["forecast_mean"]
            g["forecast_available"] = True
            g["forecast_next_day"] = round(means[0])
            g["forecast_7d_total"] = round(sum(means))
            n_third = max(1, len(means) // 3)
            first = sum(means[:n_third]) / n_third
            last = sum(means[-n_third:]) / n_third
            if last > first * 1.05:
                g["forecast_trend"] = "improving"
            elif last < first * 0.95:
                g["forecast_trend"] = "declining"
            else:
                g["forecast_trend"] = "stable"
        else:
            g["forecast_available"] = False
            g["forecast_next_day"] = None
            g["forecast_7d_total"] = None
            g["forecast_trend"] = None
    return results


sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VAULT = Path(r"C:\Users\vivobook\Projects\Obsidian Vault")
LOGS = VAULT / "logs"
GOALS_FILE = Path(r"C:\Users\vivobook\Projects\SeedAI\darren\docs\goals.md")
LOGO_FILE = VAULT / "scripts" / "logo.png"
APPLE_TOUCH_ICON_FILE = VAULT / "scripts" / "apple-touch-icon.png"
README_SRC = Path(r"C:\Users\vivobook\Projects\ingestion/README.md")

# Predictive model constants from predictive.md
GLOBAL_BASELINE_FAILURE = 0.16
PSEUDOCOUNT_WEIGHT = 5
FRICTION_HIGH = 4

# Contextual emoji per node (mirrors agent_N.md node names).
# Each node gets ONE unique emoji that does NOT duplicate any agent icon
# (agent icons live in AGENT_CONFIG). Stored here once, rendered once.
NODE_EMOJI = {
    # Agent 0 Horizon
    "Logic Filter": "🔍",
    "Goals": "🏁",
    "Phase Transition": "🔄",
    # Agent 1 Environmental
    "Baseline": "🏡",
    "Baseline Maintenance": "🧹",
    "Relocation": "📦",
    # Agent 2 Biological
    "Exercise": "🏃",
    "Hydration": "💧",
    "Food": "🍎",
    "Telemetry": "📊",
    "Hygiene": "🚿",
    "Night Reset": "🌙",
    # Agent 3 Cognitive
    "System Heat": "🌡️",
    "Decision Fatigue": "💭",
    "Safe Mode": "🛡️",
    "7Agent": "🤖",
    "Relaxation": "🧘",
    "Entertainment": "🎬",
    # Agent 4 Financial
    "TradingAI": "📈",
    "Procurement": "🛒",
    "Grocery Management": "🥬",
    "Revenue": "💵",
    # Agent 5 Pending
    "Task Sequencing": "📝",
    "Scheduling": "📅",
    "Queue": "📥",
    # Agent 6 Social
    "Interpersonal": "💬",
    "Institutional": "⚖️",
    # Agent 7 Temporal
    "Epochs": "🗓️",
    "Momentum": "⚡",
}

# User-stated phase
USER_STATED_PHASE = "Phase 2: Load Test (end)"

# Logs changelog — GitHub-style descriptions shown in the Logs panel
LOGS_CHANGELOG: list[str] = [
    "Dashboard panels sorted by lowest success rate first, Details button added, agent tooltips removed, dark-green logo gradient applied",
    "Live range selector dynamically generated from data availability; All option added; year increments after 6 months",
    "README converted to HTML with index.html-style header, logo palette colors, and header emojis",
    "ReadMe content embedded in dashboard with collapsible emoji heading panels",
    "Agent panels, charts, and ReadMe sections made collapsible for cleaner mobile/tablet view",
]

AGENT_CONFIG = {
    "Horizon": {"color": "#0066cc", "accent": "#4da6ff", "icon": "🎯", "desc": "Macro trajectory steering, long-horizon goals, logic filtering, and structural phase transitions."},
    "Environmental": {"color": "#009933", "accent": "#66cc66", "icon": "🏠", "desc": "The physical substrate (living areas, bedroom, flat, balcony)."},
    "Biological": {"color": "#cc0000", "accent": "#ff6666", "icon": "❤️", "desc": "Internal physical hardware and body systems."},
    "Cognitive": {"color": "#cc6600", "accent": "#ff9933", "icon": "🧠", "desc": "Internal mental operating system and psychological stability."},
    "Financial": {"color": "#660099", "accent": "#b366ff", "icon": "💰", "desc": "Resource logistics, procurement, expenditure management, and capital growth."},
    "Pending": {"color": "#996600", "accent": "#ffcc66", "icon": "📋", "desc": "Mission queue, operational scheduling, and time-sensitive tasks."},
    "Social": {"color": "#006699", "accent": "#66b2ff", "icon": "🤝", "desc": "Regulates external signals, defends the Identity Layer, and processes Interpersonal Static, Institutional Mechanics, and Entertainment pipelines."},
    "Temporal": {"color": "#990066", "accent": "#cc66cc", "icon": "⏳", "desc": "Cumulative momentum, daily capacity tracking, and epoch transitions."},
}


def _node_label(node: str) -> str:
    emoji = NODE_EMOJI.get(node, "")
    return f"{emoji} {node}".strip()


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

# ---------------------------------------------------------------------------
# Goal probabilities (per goals.md rules)
# ---------------------------------------------------------------------------

def compute_goal_probabilities(goals: list[dict], entries: list[dict],
                               now: datetime, sort_results: bool = True) -> list[dict]:
    results = []
    for goal in goals:
        pn = goal["parent_node"]
        # Extract agent name and node names from backtick-quoted segments
        ticks = re.findall(r"`([^`]+)`", pn)
        agent_name = ticks[0].strip() if ticks else pn.strip("`")
        nodes = [t.strip() for t in ticks[1:]] if len(ticks) > 1 else []

        # Agent name → display label for emoji/icon lookup
        agent_display_name = agent_name

        matching = _matching_entries_for_goal(agent_name, nodes, entries)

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

        # Clamp to valid probability range (no artificial 99% cap — real values show through)
        prob = max(0.0, min(1.0, base_prob))

        # Confidence: data volume (n/20), halved when probability was near-capped (overconfident model)
        confidence = data_confidence * (0.5 if base_prob > 0.99 else 1.0)

        # Clean parent node for display: show emoji + node names (agent shown in chip)
        pn_display = " / ".join(_node_label(n) for n in nodes) if nodes else pn.replace("`", "").replace(" \\ ", " / ").replace(" -> ", " / ")

        results.append({
            "name": goal["name"],
            "agent_name": agent_name,
            "parent_node": pn,
            "parent_node_display": pn_display,
            "target_value": goal["target_value"],
            "start_date": goal["start_date"],
            "target_end_date": goal["target_end_date"],
            "status": goal["status"],
            "friction_threshold": goal["friction_threshold"],
            "is_blocked": is_blocked,
            "n": n,
            "successes": successes,
            "fails": fails,
            "partials": partials,
            "smoothed_success": smoothed_success,
            "probability": prob,
            "confidence": confidence,
            "data_confidence": data_confidence,
            "time_factor": time_factor,
            "recent_high_friction": len(recent_hf),
            "recent_success_rate": recent_success_rate,
        })

    if sort_results:
        results.sort(key=lambda x: x["probability"])
    return results

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

def uk_date(date_str: str) -> str:
    """Convert YYYY-MM-DD (possibly with trailing text) to DD/MM/YYYY for UK display."""
    try:
        m = re.match(r"(\d{4}-\d{2}-\d{2})", date_str)
        if m:
            dt = datetime.strptime(m.group(1), "%Y-%m-%d")
            return dt.strftime("%d/%m/%Y")
    except Exception:
        pass
    return date_str

def uk_month(ym: str) -> str:
    """Convert YYYY-MM to Mon YYYY for UK display."""
    try:
        dt = datetime.strptime(ym, "%Y-%m")
        return dt.strftime("%b %Y")
    except Exception:
        return ym

def markdown_to_html(text: str) -> str:
    """Convert Markdown to HTML (subset needed for this README).

    Handles headings, bold, links, images, inline code, fenced code blocks,
    tables, horizontal rules, bullet lists, and paragraphs. Existing raw HTML
    (e.g. the emoji <span>) is preserved.
    """
    # Preserve existing raw HTML blocks (e.g. the emoji <span>)
    html_blocks: dict[str, str] = {}

    def _extract_html(match: re.Match) -> str:
        key = f"__HTML_BLOCK_{len(html_blocks)}__"
        html_blocks[key] = match.group(0)
        return key

    text = re.sub(r"<[^>]+>", _extract_html, text)

    def _inline(t: str) -> str:
        t = html_mod.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        # Images must run BEFORE links so ![alt](url) inside [![alt](img)](link) is handled first
        t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img src="\2" alt="\1">', t)
        t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        return t

    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        # Fenced code block
        if line.strip().startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            out.append("<pre><code>" + html_mod.escape("\n".join(code_lines)) + "</code></pre>")
            out.append("")
            continue

        # Horizontal rule
        if line.strip() == "---":
            out.append("<hr>")
            i += 1
            continue

        # Table
        if "|" in line and line.strip().startswith("|"):
            rows: list[str] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            html_rows = ["<table>"]
            for j, row in enumerate(rows):
                cells = [c.strip() for c in row.strip("|").split("|")]
                if j == 1 and all(c.strip().lstrip("-").strip() == "" for c in cells):
                    continue  # separator row
                tag = "th" if j == 0 else "td"
                html_rows.append(
                    "<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>"
                )
            html_rows.append("</table>")
            out.append("\n".join(html_rows))
            out.append("")
            continue

        # Heading
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
            i += 1
            continue

        # Bullet list
        if line.strip().startswith("- "):
            items: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(_inline(lines[i].strip()[2:]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>")
            out.append("")
            continue

        # Blank line
        if line.strip() == "":
            out.append("")
            i += 1
            continue

        # Paragraph
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("#") and not lines[i].strip().startswith("- ") and "|" not in lines[i] and lines[i].strip() != "---" and not lines[i].strip().startswith("```"):
            para.append(lines[i])
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")
        out.append("")

    html_text = "\n".join(out)
    for key, val in html_blocks.items():
        html_text = html_text.replace(key, val)

    return html_text


def wrap_readme_sections(html_text: str) -> str:
    """Wrap each <h2> heading section of the converted README in a collapsible
    panel (icon card + toggleable content below), matching the parent ReadMe
    panel style. Returns the HTML with sub-section panels."""
    # Split on h2 opening tags, keeping the delimiter
    chunks = re.split(r"(?=<h2[^>]*>)", html_text)

    result: list[str] = []
    section_idx = 0
    section_opened = False  # tracks whether current open section needs closing

    for chunk in chunks:
        if not chunk.strip():
            continue

        # Close previous section's two divs before opening a new one
        if section_opened:
            result.append("</div></div>")  # close sub-content, close subsection

        if re.match(r"<h2[^>]*>", chunk):
            m = re.match(r"(<h2[^>]*>.*?</h2>)", chunk, re.DOTALL)
            heading_html = m.group(1) if m else chunk
            rest = chunk[m.end():] if m else ""
            heading_text = re.sub(r"<[^>]+>", "", heading_html).strip()
            # Skip "Recent Runs" section — it belongs in the Logs panel instead
            if "Recent Runs" in heading_text:
                continue  # don't open a section, don't close anything
        else:
            heading_html = ""
            rest = chunk
            heading_text = "Overview"

        result.append(
            f"""
        <div class="readme-subsection">
            <div class="readme-sub-toggle" onclick="toggleReadmeSub('readme-sub-{section_idx}')">
                <span class="readme-sub-label">{heading_text}</span>
                <span class="readme-sub-arrow" id="readme-sub-arrow-{section_idx}">▼</span>
            </div>
            <div class="readme-sub-content" id="readme-sub-{section_idx}" style="display:none;">
            {rest}
        """
        )
        section_opened = True
        section_idx += 1

    # Close the last section's two divs
    if section_opened:
        result.append("</div></div>")

    return "".join(result)


def wrap_forecast_series(html_text: str) -> str:
    """Wrap each <section class="forecast-series"> in a collapsible
    panel (heading + meta as toggle bar, chart as collapsible content
    below), matching the ReadMe sub-section style."""
    # Split on forecast-series opening tags, keeping the delimiter at the
    # start of each chunk so every series gets its own toggle.
    chunks = re.split(
        r'(?=<section[^>]*class="[^\"]*forecast-series[^\"]*">)', html_text
    )

    result: list[str] = []
    section_opened = False
    section_idx = 0

    for chunk in chunks:
        if not chunk.strip():
            continue

        # Close previous subsection's two divs before opening a new one
        if section_opened:
            result.append("</div></div>")

        if re.match(
            r'<section[^>]*class="[^\"]*forecast-series[^\"]*">', chunk
        ):
            # Extract h3 heading
            m_h = re.search(r"<h3[^>]*>(.*?)</h3>", chunk, re.DOTALL)
            heading_text = (
                re.sub(r"<[^>]+>", "", m_h.group(1)).strip() if m_h else "Forecast"
            )
            # Extract forecast-meta
            m_m = re.search(
                r'<p[^>]*class="[^\"]*forecast-meta[^\"]*">(.*?)</p>', chunk,
                re.DOTALL,
            )
            meta_text = (
                re.sub(r"<[^>]+>", "", m_m.group(1)).strip() if m_m else ""
            )
            # Everything after the meta paragraph is collapsible content (chart-wrap)
            if m_m:
                rest = chunk[m_m.end():]
            elif m_h:
                rest = chunk[m_h.end():]
            else:
                rest = chunk
            # Strip a trailing closing </section> if present
            rest = re.sub(r"</section>\s*$", "", rest, flags=re.I).strip()

            label = heading_text

            meta_html = ""
            if meta_text:
                meta_html = f'<p class="forecast-meta-centered">{meta_text}</p>'

            result.append(
                f"""
            <div class="forecast-subsection">
                <div class="forecast-sub-toggle" onclick="toggleForecastSub('forecast-sub-{section_idx}')">
                    <span class="forecast-sub-label">{label}</span>
                    <span class="forecast-sub-arrow" id="forecast-sub-arrow-{section_idx}">▼</span>
                </div>
                <div class="forecast-sub-content" id="forecast-sub-{section_idx}" style="display:none;">
                {meta_html}
                {rest}
            """
            )
            section_opened = True
            section_idx += 1
        else:
            # Leading content before any forecast-series (e.g. the note paragraph)
            result.append(chunk)

    # Close the last subsection's two divs
    if section_opened:
        result.append("</div></div>")

    return "".join(result)


def p_color(prob: float) -> str:
    if prob >= 0.75:
        return "#10b981"   # green — go
    if prob >= 0.60:
        return "#84cc16"   # yellow-green — caution
    if prob >= 0.40:
        return "#f59e0b"   # amber — warning
    return "#ef4444"       # red — danger


def mini_ring(pct: float, size: int = 34) -> str:
    """Small RAG-colored ring for side stats (Confidence / Time in Window)."""
    import math
    r = size * 0.37
    stroke_w = size * 0.16
    cx = cy = size / 2
    circumference = 2 * math.pi * r
    offset = circumference * (1 - pct / 100)
    color = p_color(pct / 100)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'style="display:block; margin:0 auto 4px auto;">'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="#e2e8f0" stroke-width="{stroke_w}" fill="none"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{color}" stroke-width="{stroke_w}" fill="none"'
        f' stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy + size * 0.05}" text-anchor="middle" font-family="Inter,sans-serif"'
        f' font-size="{size * 0.28}" font-weight="800" fill="#0f172a">{pct:.0f}%</text>'
        f'</svg>'
    )

def build_html(entries: list[dict], phase_info: dict,
               goals: list[dict],
               goal_results: list[dict],
               now: datetime,
               readme_html: str = "",
               forecast_html: str = "",
               build_timestamp: datetime | None = None) -> str:
    now_london = datetime.now(ZoneInfo("Europe/London"))

    # ---------------------------------------------------------------------------
    # London-time-scoped live stats
    # ---------------------------------------------------------------------------
    today_date = now_london.date()
    yesterday_date = today_date - timedelta(days=1)

    # This week: Monday to now (London time)
    this_week_start = today_date - timedelta(days=now_london.weekday())
    # Last week: Monday to Sunday (London time)
    last_week_start = this_week_start - timedelta(days=7)
    last_week_end = this_week_start - timedelta(days=1)

    # Last month: first day to last day of last month (London time)
    if today_date.month == 1:
        last_month_first = today_date.replace(year=today_date.year - 1, month=12, day=1)
    else:
        last_month_first = today_date.replace(month=today_date.month - 1, day=1)
    this_month_first = today_date.replace(day=1)
    last_month_last = this_month_first - timedelta(days=1)

    def entries_on_date(ents, target_date):
        ds = target_date.strftime("%Y-%m-%d")
        return [e for e in ents if e["date"] == ds]

    def entries_in_date_range(ents, start_date, end_date=None):
        if end_date is None:
            end_date = today_date
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        return [e for e in ents if start_str <= e["date"] <= end_str]

    def compute_period_stats(period_ents):
        total = len(period_ents)
        if total == 0:
            return {
                "entries": 0, "successes": 0, "failures": 0, "partials": 0,
                "successRate": 0, "avgFriction": 0.0, "highFriction": 0,
            }
        successes = sum(1 for e in period_ents if e["status"] == "Success")
        fails = sum(1 for e in period_ents if e["status"] == "Fail")
        partials = sum(1 for e in period_ents if e["status"] == "Partial")
        success_rate = round(successes / total * 100)
        frictions = [int(e["friction"]) for e in period_ents if e["friction"]]
        avg_friction = sum(frictions) / len(frictions) if frictions else 0.0
        high_friction = sum(1 for f in frictions if f >= 4)
        return {
            "entries": total,
            "successes": successes,
            "failures": fails,
            "partials": partials,
            "successRate": success_rate,
            "avgFriction": round(avg_friction, 2),
            "highFriction": high_friction,
        }

    # Build live stats range options dynamically based on data availability
    # Today is always first; only include periods that actually have entries.
    # After 6 months of data, switch to 1-year increments. "All" is always last.
    period_defs = [
        ("today", "Today", entries_on_date(entries, today_date)),
        ("yesterday", "Yesterday", entries_on_date(entries, yesterday_date)),
        ("thisweek", "This Week",
         entries_in_date_range(entries, this_week_start, today_date)),
        ("week", "Last Week",
         entries_in_date_range(entries, today_date - timedelta(days=6), today_date)),
        ("month", "Last Month",
         entries_in_date_range(entries, today_date - timedelta(days=29), today_date)),
        ("quarter", "3 Months",
         entries_in_date_range(entries, today_date - timedelta(days=89), today_date)),
        ("halfyear", "6 Months",
         entries_in_date_range(entries, today_date - timedelta(days=179), today_date)),
    ]

    live_stats_data = {}
    active_period_keys: list[str] = []
    active_period_labels: list[str] = []

    # Today is always shown first (even if empty, it's the default view)
    live_stats_data["today"] = compute_period_stats(period_defs[0][2])
    live_stats_data["today"]["label"] = "Today"
    active_period_keys.append("today")
    active_period_labels.append("Today")

    for key, label, ents in period_defs[1:]:
        if ents:  # only include periods that actually have data
            live_stats_data[key] = compute_period_stats(ents)
            live_stats_data[key]["label"] = label
            active_period_keys.append(key)
            active_period_labels.append(label)

    # After 6 months of data, switch to 1-year increments (capped at 4 years max)
    if entries:
        oldest_dt = min(e["datetime"] for e in entries)
        # oldest_dt is naive (from strptime); make it London-aware for subtraction
        oldest_dt = oldest_dt.replace(tzinfo=ZoneInfo("Europe/London"))
        days_old = (now_london - oldest_dt).days
        if days_old > 179:
            years = 1
            while years <= 4 and years * 365 <= days_old:
                key = f"y{years}"
                label = f"{years} Year" if years == 1 else f"{years} Years"
                ents = entries_in_date_range(entries, today_date - timedelta(days=years * 365), today_date)
                if ents:
                    live_stats_data[key] = compute_period_stats(ents)
                    live_stats_data[key]["label"] = label
                    active_period_keys.append(key)
                    active_period_labels.append(label)
                years += 1

    # Always add "All" at the end
    live_stats_data["all"] = compute_period_stats(entries)
    live_stats_data["all"]["label"] = "All"
    active_period_keys.append("all")
    active_period_labels.append("All")

    live_stats_json = json.dumps(live_stats_data)
    # Inject active period keys/labels into the HTML for JS to consume
    live_period_keys_json = json.dumps(active_period_keys)
    live_period_labels_json = json.dumps(active_period_labels)

    # --- Today's alerts: flag agents that are low or critical ---
    today_entries = entries_on_date(entries, today_date)
    alerts = []
    for e in today_entries:
        friction = int(e["friction"]) if e.get("friction") not in (None, "") else 0
        status = (e.get("status") or "").strip().lower()
        if friction >= 4 or status == "fail":
            severity = "critical"
        elif friction == 3 or status == "partial":
            severity = "low"
        else:
            continue
        dt = e.get("datetime")
        dt_str = dt.strftime("%H:%M") if hasattr(dt, "strftime") else str(dt or "—")
        alerts.append({
            "agent": e.get("agent_name", "—"),
            "node": e.get("agent_node", "—"),
            "event": e.get("event", "—"),
            "status": e.get("status", "—"),
            "friction": friction,
            "datetime": dt_str,
            "severity": severity,
        })
    # Sort: critical first, then low, then by time desc
    sev_order = {"critical": 0, "low": 1}
    alerts.sort(key=lambda a: (sev_order.get(a["severity"], 99), a["datetime"]), reverse=False)
    alerts_json = json.dumps(alerts)

    # Pre-compute goal probabilities for every live period so the agent
    # panels can update without a page reload when the user picks a range.
    goal_period_data: dict[str, list[dict]] = {}
    for key, _label, ents in period_defs:
        goal_period_data[key] = compute_goal_predictions(goals, ents, now,
                                                     sort_results=False)
    # Always include the "All" period (all entries, unsorted for lookup)
    goal_period_data["all"] = compute_goal_predictions(goals, entries, now,
                                                       sort_results=False)
    # Include year ranges (y1-y4) so agent panels update when those periods are selected.
    # live_stats_data already contains them; compute goal data for the same periods.
    if entries:
        _oldest_dt = min(e["datetime"] for e in entries)
        _oldest_dt = _oldest_dt.replace(tzinfo=ZoneInfo("Europe/London"))
        _days_old = (now_london - _oldest_dt).days
        if _days_old > 179:
            _years = 1
            while _years <= 4 and _years * 365 <= _days_old:
                _key = f"y{_years}"
                if _key in live_stats_data:
                    _ents = entries_in_date_range(entries,
                                                  today_date - timedelta(days=_years * 365),
                                                  today_date)
                    goal_period_data[_key] = compute_goal_predictions(goals, _ents, now,
                                                                      sort_results=False)
                _years += 1
    goal_period_json = json.dumps(goal_period_data)

    # ---------------------------------------------------------------------------
    # ARIMA forecasts — compute daily time-series forecasts for the main metrics
    # and embed them as JSON so the frontend can render forecast charts/cards
    # without a separate API call.
    # ---------------------------------------------------------------------------
    arima_forecasts = compute_arima_forecasts(entries, steps=7)
    arima_forecast_json = json.dumps(arima_forecasts)

    # Per-period ARIMA forecasts for agents, so the agent forecast
    # panel updates when the user switches the live range. Goal forecasts
    # are now wrapped inside goal_period_data alongside goal probabilities.
    agent_arima_period_data: dict[str, dict] = {}
    for key, _label, ents in period_defs:
        agent_arima_period_data[key] = compute_agent_arima_forecasts(ents, steps=7)
    agent_arima_period_data["all"] = compute_agent_arima_forecasts(entries, steps=7)
    if entries:
        _oldest_dt = min(e["datetime"] for e in entries)
        _oldest_dt = _oldest_dt.replace(tzinfo=ZoneInfo("Europe/London"))
        _days_old = (now_london - _oldest_dt).days
        if _days_old > 179:
            _years = 1
            while _years <= 4 and _years * 365 <= _days_old:
                _key = f"y{_years}"
                if _key in live_stats_data:
                    _ents = entries_in_date_range(entries,
                                                  today_date - timedelta(days=_years * 365),
                                                  today_date)
                    agent_arima_period_data[_key] = compute_agent_arima_forecasts(_ents, steps=7)
                _years += 1
    agent_arima_period_json = json.dumps(agent_arima_period_data)

    # Build live range buttons HTML (first one is active)
    live_range_buttons = ""
    for i, (key, label) in enumerate(zip(active_period_keys, active_period_labels)):
        live_range_buttons += (
            f'<button class="range-btn" data-period="{key}">{label}</button>'
        )
    monthly: dict[str, int] = defaultdict(int)
    for e in entries:
        monthly[e["date"][:7]] += 1
    all_months = sorted(monthly.keys())

    phase_key = phase_info["name"].split(":")[0].strip().replace("Phase ", "").lower()

    # Goal panels - self-contained predictive section per goal
    goal_panels = ""
    for gi, g in enumerate(goal_results):
        pct = g["probability"] * 100
        blocked = g["is_blocked"]
        pc = p_color(g["probability"])
        agent_display_name = g.get("agent_name") or g["parent_node"].split(":")[1].strip().split("\\")[0].strip("`")
        agent_style = AGENT_CONFIG.get(agent_display_name, {"color": "#94a3b8", "accent": "#64748b", "icon": "📋"})
        agent_icon = agent_style["icon"]
        # Agent chip color from RAG probability percentage, not agent fixed colour
        agent_color = p_color(g["probability"])

        ring = f"""
        <div class="prob-ring">
            <svg width="110" height="110" viewBox="0 0 110 110">
                <!-- Outer ring: Probability -->
                <circle class="ring-bg" cx="55" cy="55" r="45" stroke="#e2e8f0" stroke-width="8" fill="none"/>
                <circle class="ring-fill" cx="55" cy="55" r="45" stroke="{pc}" stroke-width="8" fill="none"
                    stroke-dasharray="283" stroke-dashoffset="{283 * (1 - pct/100):.2f}" stroke-linecap="round"/>
                <text x="55" y="58" text-anchor="middle" font-family="Inter, sans-serif" font-size="20"
                    font-weight="800" fill="#0f172a">{pct:.0f}%</text>
            </svg>
        </div>
        """

        blocked_banner = (
            f'<div class="blocked-banner">⚠ Blocked — recent entry with friction ≥ 4'
            if blocked else ""
        )

        # RAG status colour scale — 4 tiers (green / yellow-green / amber / red)
        if pct >= 75:
            rag_color = "#10b981"
            rag_label = "High"
        elif pct >= 60:
            rag_color = "#84cc16"
            rag_label = "Medium"
        elif pct >= 40:
            rag_color = "#f59e0b"
            rag_label = "Warning"
        else:
            rag_color = "#ef4444"
            rag_label = "Critical"

        # Panel background tint matching RAG probability colour (light)
        if pct >= 75:
            bg_class = "panel-bg-high"
        elif pct >= 60:
            bg_class = "panel-bg-medium"
        elif pct >= 40:
            bg_class = "panel-bg-low"
        else:
            bg_class = "panel-bg-verylow"

        html = f"""
        <article class="goal-panel {'blocked' if blocked else ''}" data-goal-name="{g['name']}">
            <div class="panel-header" onclick="toggleGoalPanel('goal-{gi}')" style="cursor:pointer;">
                <div class="agent-chip" style="background:{agent_color}12; color:{agent_color};">
                    {agent_icon} {agent_display_name}
                </div>
                <span class="goal-arrow" id="goal-arrow-{gi}">▼</span>
            </div>

            {f'<div class="blocked-banner">⚠ Blocked — recent entry with friction ≥ 4</div>' if blocked else ''}

            <!-- Probability ring (large SVG, left-aligned) with its label below,
                 and Confidence / Time in Window stacked half-size to its right -->
            <div class="ring-strip">
                <div class="ring-side">{ring}
                    <div class="ring-label">Probability</div>
                </div>
                <div class="side-stats">
                    <div class="stat-item half confidence-item">
                        {mini_ring(g['confidence'] * 100)}
                        <div class="stat-label">Confidence</div>
                    </div>
                    <div class="stat-item half">
                        {mini_ring(g['time_factor'] * 100)}
                        <div class="stat-label">Time in Window</div>
                    </div>
                </div>
            </div>

            <!-- Expanded content (stats) revealed on toggle -->
            <div class="panel-body" id="goal-body-{gi}" style="display:none;">
                <div class="panel-meta">
                    <div class="meta-row"><strong>Agent / Node</strong> <span>{g['parent_node_display']}</span></div>
                    <div class="meta-row"><strong>Target Value</strong> <span>{g['target_value'] or '—'}</span></div>
                    <div class="meta-row"><strong>Status</strong> <span class="status-chip">{g['status'] or '—'}</span></div>
                    <div class="meta-row"><strong>Start → Target End</strong> <span>{g['start_date'] or '—'} → {g['target_end_date'] or '—'}</span></div>
                    <div class="meta-row"><strong>Recent High Friction (≥4)</strong> <span class="{'friction-high' if g['recent_high_friction']>0 else 'friction-low'}" style="font-weight:800;">{g['recent_high_friction']}</span></div>
                </div>
                <div class="stats-side">
                    <div class="stat-item">
                        <div class="stat-value">{g['recent_success_rate']*100:.0f}%</div>
                        <div class="stat-label">30d Success</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{g['smoothed_success']:.0%}</div>
                        <div class="stat-label">Smoothed Success</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{g['n']}</div>
                        <div class="stat-label">Entries</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{g['successes']}</div>
                        <div class="stat-label">Successes</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{g['fails']}</div>
                        <div class="stat-label">Fails</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{g['partials']}</div>
                        <div class="stat-label">Partials</div>
                    </div>
                    <div class="stat-item goal-forecast-stat" data-goal-name="{g['name']}"></div>
                </div>
            </div>
        </article>
"""
        goal_panels += html

    def _agent_dataset(counter: Counter):
        items = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
        labels = [a for a, v in items]
        values = [v for a, v in items]
        colors = [AGENT_CONFIG.get(a, {}).get('color', '#94a3b8') for a, v in items]
        return labels, values, colors

    # Pre-compute agent distribution for every live period so the Agent
    # Distribution chart can update without a page reload when the user
    # picks a range.
    agent_period_data: dict[str, dict] = {}
    for key, _label, ents in period_defs:
        counter = Counter(e["agent_name"] for e in ents)
        labels, values, colors = _agent_dataset(counter)
        agent_period_data[key] = {
            "labels": labels,
            "values": values,
            "colors": colors,
        }
    counter_all = Counter(e["agent_name"] for e in entries)
    labels_all, values_all, colors_all = _agent_dataset(counter_all)
    agent_period_data["all"] = {
        "labels": labels_all,
        "values": values_all,
        "colors": colors_all,
    }
    # Include year ranges (y1-y4) so the Agent Distribution chart updates when
    # those periods are selected. live_stats_data already contains them.
    if entries:
        _oldest_dt = min(e["datetime"] for e in entries)
        _oldest_dt = _oldest_dt.replace(tzinfo=ZoneInfo("Europe/London"))
        _days_old = (now_london - _oldest_dt).days
        if _days_old > 179:
            _years = 1
            while _years <= 4 and _years * 365 <= _days_old:
                _key = f"y{_years}"
                if _key in live_stats_data:
                    _ents = entries_in_date_range(entries,
                                                  today_date - timedelta(days=_years * 365),
                                                  today_date)
                    _counter = Counter(e["agent_name"] for e in _ents)
                    _labels, _values, _colors = _agent_dataset(_counter)
                    agent_period_data[_key] = {
                        "labels": _labels,
                        "values": _values,
                        "colors": _colors,
                    }
                _years += 1
    agent_period_json = json.dumps(agent_period_data)

    # --- Build Logs panel HTML ---
    # Build info: when dash.py/main.py last ran, embedded into the static HTML.
    ts = build_timestamp or datetime.now(ZoneInfo("Europe/London"))
    ts_str = ts.strftime("%d/%m/%Y %H:%M")

    build_info_html = (
        f'<div class="build-info">'
        f'<div class="build-timestamp">Last build: {ts_str} <span class="build-tz">(London)</span> — '
        f'dash.py + ingestion/main.py ran and wrote index.html</div>'
        f'</div>'
    )

    log_entries = []
    for change in LOGS_CHANGELOG:
        log_entries.append(
            f'<li><strong>Change:</strong> {change}</li>'
        )
    # Add recent run summaries from entries
    recent_for_logs = sorted(entries, key=lambda e: e["datetime"], reverse=True)[:5]
    for e in recent_for_logs:
        log_entries.append(
            f'<li><strong>{e["datetime"]}</strong> — {e["agent_name"]} / {e["agent_node"]}: '
            f'{e["event"]} ({e["status"]}, friction {e["friction"]})</li>'
        )
    logs_html = build_info_html + "<ul>" + "".join(log_entries) + "</ul>"

    # Read logo as base64 for embedding
    logo_b64 = ""
    if LOGO_FILE.exists():
        logo_b64 = base64.b64encode(LOGO_FILE.read_bytes()).decode("ascii")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<title>7-Agent > Darren</title>
<link rel="icon" type="image/png" href="logo.png">
<link rel="shortcut icon" href="favicon.ico">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
        --bg: #ffffff;
        --card: #ffffff;
        --text: #0f172a;
        --muted: #475569;
        --accent: #11585b;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --border: #dbe5ed;
        --shadow: 0 4px 20px rgba(0,0,0,0.06);
        --shadow-hover: 0 12px 40px rgba(0,0,0,0.1);
    }}

    html {{ scroll-behavior: smooth; }}
    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: #f8fafc;
        color: var(--text);
        padding: 0;
        line-height: 1.6;
        min-height: 100vh;
    }}

    .container {{ max-width: 1350px; margin: 0 auto; padding: 32px 24px; }}

    /* Header with logo */
    .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 40px; }}

    /* Sticky date-range navbar — appears fixed once scrolled past the main header */
    .top-navbar {{
        position: relative;
        z-index: 60;
        background: #ffffff;
        border-bottom: 1px solid var(--border);
        padding: 10px 24px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: var(--shadow);
        width: 100%;
        box-sizing: border-box;
    }}
    .top-navbar.fixed {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        width: 100%;
        z-index: 60;
    }}
    .nav-spacer {{
        display: none;
        height: 56px;
    }}
    .top-navbar .live-range-wrap {{
        flex: 1;
        min-width: 0;
        margin: 0;
    }}
    .top-navbar .live-range-selector {{
        gap: 6px;
    }}
    .top-navbar .range-btn {{
        padding: 6px 10px;
        font-size: 0.85rem;
    }}
    .logo-img-small {{
        width: 32px;
        height: 32px;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
        display: block;
    }}
    .top-navbar .logo-refresh {{
        position: absolute;
        inset: 0;
        display: none;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        line-height: 1;
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: rgba(16, 185, 129, 0.12);
        color: #10b981;
        animation: logo-spin 6s linear infinite;
    }}
    .logo-wrap:hover .logo-img-small {{ opacity: 0; }}
    .logo-wrap:hover .logo-refresh {{ display: flex; }}
    .logo-badge {{
        display: flex;
        align-items: center;
        gap: 16px;
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 12px 24px;
        box-shadow: var(--shadow);
    }}
    .logo-wrap {{
        position: relative;
        display: inline-flex;
        align-items: center;
        gap: 0;
    }}
    .logo-img {{
        width: 44px;
        height: 44px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        transition: opacity 0.2s ease;
        display: block;
    }}
    .logo-refresh {{
        position: absolute;
        inset: 0;
        display: none;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        line-height: 1;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: rgba(16, 185, 129, 0.12);
        color: #10b981;
        animation: logo-spin 6s linear infinite;
    }}
    @keyframes logo-spin {{
        to {{ transform: rotate(360deg); }}
    }}
    .logo-wrap:hover .logo-img {{ opacity: 0; }}
    .logo-wrap:hover .logo-refresh {{ display: flex; }}
    .btn-refresh {{
        margin-left: 14px;
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 8px 14px;
        color: var(--muted);
        font-size: 0.95rem;
        font-weight: 700;
        cursor: pointer;
        transition: all 0.2s ease;
        display: inline-flex;
        align-items: center;
        gap: 7px;
    }}
    .btn-refresh:hover {{ background: #f1f5f9; color: var(--text); border-color: var(--accent); }}
    .btn-refresh:active {{ transform: scale(0.95); }}
    .btn-refresh.refreshing {{ background: #dbeafe; color: #1e3a8a; border-color: #3b82f6; }}
    @keyframes page-fadein {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .header-text h1 {{
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 2px;
    }}
    .header-text h1 span {{ color: var(--accent); }}
    .header-text p {{ color: var(--muted); font-size: 0.875rem; }}
    @media (max-width: 640px) {{
        .header-text {{ flex: 1; min-width: 0; }}
        .header-text h1 {{
            width: 100%;
        }}
    }}

    .phase-badge {{
        display: block;
        align-items: center;
        gap: 8px;
        padding: 7px 16px;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        margin-left: auto;
        margin-right: auto;
        position: relative;
        max-width: fit-content;
    }}
    .phase-2 {{ background: #fdf3e3; color: #d97706; border: 1px solid #fdba74; }}

    /* Stats grid */
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 32px; }}
    .stat-card {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px;
        box-shadow: var(--shadow);
    }}
    .stat-value.changed {{ color: var(--accent); animation: stat-pulse 0.6s ease; }}
    @keyframes stat-pulse {{
        0% {{ transform: scale(1); color: var(--text); }}
        50% {{ transform: scale(1.15); color: var(--accent); }}
        100% {{ transform: scale(1); color: var(--text); }}
    }}
    .stat-label {{ color: var(--muted); font-size: 0.8rem; font-weight: 600; }}
    .stat-forecast {{ font-size: 0.72rem; color: #64748b; margin-top: 4px; }}
    .stat-label-with-tooltip {{
        display: inline-flex;
        align-items: center;
        gap: 4px;
        position: relative;
    }}
    .help-icon {{
        fill: none;
        stroke: var(--muted);
        stroke-width: 1.5;
        flex-shrink: 0;
        cursor: pointer;
    }}
    .help-icon:hover {{
        stroke: var(--accent);
    }}
    .tooltip {{
        visibility: hidden;
        opacity: 0;
        position: absolute;
        top: 120%;
        left: 50%;
        transform: translateX(-50%);
        background: #1e293b;
        color: #ffffff;
        padding: 8px 12px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 500;
        white-space: normal;
        line-height: 1.4;
        max-width: min(260px, calc(100vw - 24px));
        text-align: left;
        z-index: 50;
        pointer-events: none;
        transition: opacity 0.2s, visibility 0.2s;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }}
    /* Hover tooltips only on pointer devices; mobile uses tap-to-toggle via JS */
    @media (hover: hover) {{
        .stat-label-with-tooltip:hover .tooltip {{
            visibility: visible;
            opacity: 1;
        }}
        .agent-chip:hover .tooltip {{
            visibility: visible;
            opacity: 1;
        }}
    }}
    .open .tooltip {{
        visibility: visible;
        opacity: 1;
    }}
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
        margin-bottom: 16px;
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
        box-shadow: 0 0 10px rgba(14, 165, 233, 0.4);
    }}

    /* Goal panels grid */
    .goals-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 20px; }}
    .goal-panel {{
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px 24px 28px 24px;
        background: #ffffff;
        box-shadow: var(--shadow);
        position: relative;
        max-width: 100%;
        overflow: hidden;
        color: var(--text);
    }}
    .goal-panel:hover {{ box-shadow: var(--shadow-hover); }}
    .goal-panel.blocked {{ border-color: #fca5a5; }}
    .goal-panel.blocked::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 4px;
        background: var(--danger);
    }}
    /* Goal panels use plain white background — no RAG gradient on agent name panels */

    .panel-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 14px;
    }}
    .agent-chip {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 14px;
        border-radius: 12px;
        font-size: 1rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }}
    .panel-actions {{
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .rag-badge {{
        font-size: 0.8rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 8px;
        border: 1px solid;
    }}
    .blocked-banner {{
        width: 100%;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--danger);
        background: #fee2e2;
        padding: 6px 12px;
        border-radius: 8px;
        border: 1px solid #fecaca;
        margin: 0 0 10px 0;
        text-align: left;
    }}

    .panel-title {{ font-size: 1.15rem; font-weight: 800; margin-bottom: 12px; letter-spacing: -0.01em; text-align: center; }}

    .panel-meta {{
        display: flex;
        flex-direction: column;
        gap: 6px;
        margin-bottom: 16px;
        margin-top: 16px;
    }}
    .meta-row {{ font-size: 0.82rem; color: var(--muted); overflow-wrap: break-word; }}
    .meta-row strong {{ color: var(--text); }}
    .status-chip {{
        font-size: 0.7rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        background: #f1f5f9;
        color: #475569;
        margin-left: 6px;
    }}
    .friction-high {{ color: var(--danger); font-weight: 800; }}
    .friction-low {{ color: var(--success); font-weight: 800; }}

    .panel-body {{
        display: flex;
        align-items: flex-start;
        gap: 16px;
        margin-top: 14px;
        margin-bottom: 16px;
        padding-top: 14px;
        border-top: 1px solid var(--border);
        max-width: 100%;
    }}
    .panel-wrap {{
        display: flex;
        align-items: flex-start;
        gap: 20px;
        flex-wrap: wrap;
    }}
    /* Ring strip — big SVG + label always visible by default */
    .ring-strip {{
        display: flex;
        align-items: flex-start;
        gap: 16px;
        padding: 16px 0;
        flex-wrap: wrap;
    }}
    .ring-side {{ width: 120px; max-width: 100%; text-align: center; }}
    .ring-side svg {{ display: block; margin: 0 auto; }}
    .ring-label {{ font-size: 0.68rem; color: var(--muted); margin-top: 6px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; text-align: center; }}
    .side-stats {{ display: flex; flex-direction: column; gap: 8px; flex-shrink: 0; }}
    .side-stats .stat-item.half {{ width: 56px; text-align: center; }}
    .side-stats .stat-item.half .stat-value {{ font-size: 0.95rem; }}
    .side-stats .stat-item.half .stat-label {{ font-size: 0.58rem; line-height: 1.15; }}
    .mini-ring {{ display: flex; align-items: center; justify-content: center; }}
    .mini-ring svg {{ margin: 0 auto 4px auto; }}
    .mini-ring circle {{ transition: stroke-dashoffset 0.7s ease, stroke 0.7s ease; }}
    .prob-ring {{ text-align: center; }}
    .ring-bg {{ transition: stroke 0.3s ease; }}
    .ring-fill {{ transition: stroke-dashoffset 0.7s ease, stroke 0.7s ease; }}
    .stat-item {{ text-align: center; }}
    .stat-value {{ font-size: 1.2rem; font-weight: 800; color: var(--text); }}
    .stat-label {{ font-size: 0.7rem; color: var(--muted); font-weight: 600; margin-top: 4px; }}

    /* Tables */
    .table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; box-shadow: var(--shadow); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{
        background: #f8fafc;
        color: var(--muted);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 12px 18px;
        text-align: left;
        font-weight: 600;
        border-bottom: 1px solid var(--border);
    }}
    td {{ padding: 12px 18px; border-bottom: 1px solid var(--border); font-size: 0.85rem; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover {{ background: #f8fafc; }}

    .rank-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: #f1f5f9;
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748b;
    }}

    .agent-cell {{ display: flex; align-items: center; gap: 8px; }}
    .agent-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
    }}

    .risk-critical {{ color: var(--danger); font-weight: 700; }}
    .risk-elevated {{ color: #d97706; font-weight: 700; }}
    .risk-watch {{ color: var(--warning); font-weight: 600; }}
    .risk-maintain {{ color: var(--success); font-weight: 600; }}

    .alert-table {{ width: 100%; background: #fef2f2; border: 1px solid #fecaca; border-radius: 16px; overflow: hidden; }}
    .alert-table th {{
        background: #fee2e2;
        color: var(--danger);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 12px 18px;
        text-align: left;
        font-weight: 600;
        border-bottom: 1px solid #fecaca;
    }}
    .alert-table td {{ padding: 12px 18px; border-bottom: 1px solid #fecaca; font-size: 0.85rem; }}

    .friction-med {{ color: #d97706; font-weight: 600; }}

    .status-success {{ color: var(--success); }}
    .status-partial {{ color: var(--warning); }}
    .status-fail {{ color: var(--danger); }}

    .charts-grid {{ display: grid; grid-template-columns: 1fr; gap: 0; width: 100%; }}
    .chart-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 24px 24px 32px 24px; margin-bottom: 24px; box-shadow: var(--shadow); max-height: 420px; overflow: visible; }}
    .chart-wrap canvas {{ max-height: 320px; display: block; max-width: 100%; }}

    .range-selector {{
        display: flex;
        gap: 4px;
        margin-bottom: 16px;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 4px;
        background: #f8fafc;
    }}
    .range-btn {{
        flex: 1;
        padding: 8px 12px;
        border: none;
        border-radius: 8px;
        background: transparent;
        color: var(--muted);
        font-size: 0.8rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.2s;
    }}
    .range-btn.active {{
        background: var(--accent);
        color: #ffffff;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);
    }}
    .range-btn:hover:not(.active) {{
        background: #f1f5f9;
    }}
    .range-selector-wrap {{
        position: relative;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 16px;
    }}
    .range-nav-btn {{
        width: 32px;
        height: 32px;
        border: 1px solid var(--border);
        border-radius: 8px;
        background: #ffffff;
        color: var(--muted);
        font-size: 1rem;
        font-weight: 700;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        transition: all 0.2s;
        display: none;
    }}
    .range-nav-btn:hover {{
        background: #f1f5f9;
        color: var(--text);
        border-color: var(--text);
    }}
    .range-selector {{
        overflow-x: auto;
        scrollbar-width: none;
        flex-shrink: 1;
        min-width: 0;
    }}
    .range-selector::-webkit-scrollbar {{
        display: none;
    }}

    /* Live stats range selector (independent of the agent chart selector) */
    .live-range-wrap {{
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 16px;
        position: relative;
    }}
    .live-range-selector {{
        display: flex;
        flex-wrap: nowrap;
        overflow-x: auto;
        scrollbar-width: none;
        flex: 1;
        min-width: 0;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 4px;
        background: #f8fafc;
        gap: 6px;
    }}
    .live-range-selector::-webkit-scrollbar {{
        display: none;
    }}
    .live-range-selector .range-btn {{
        flex: 0 0 auto;
        white-space: nowrap;
        font-size: 0.8rem;
        padding: 6px 10px;
    }}
    .live-range-nav-btn {{
        width: 32px;
        height: 32px;
        border: 1px solid var(--border);
        border-radius: 8px;
        background: #ffffff;
        color: var(--muted);
        font-size: 1rem;
        font-weight: 700;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        transition: all 0.2s;
    }}
    .live-range-nav-btn:hover {{
        background: #f1f5f9;
        color: var(--text);
        border-color: var(--text);
    }}
    .live-range-nav-btn:disabled {{
        opacity: 0.4;
        cursor: not-allowed;
    }}

    .month-nav {{
        display: flex;
        gap: 8px;
    }}
    .month-nav-btn {{
        width: 32px;
        height: 32px;
        border: 1px solid var(--border);
        border-radius: 8px;
        background: #ffffff;
        color: var(--muted);
        font-size: 1rem;
        font-weight: 700;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
    }}
    .month-nav-btn:hover {{
        background: #f1f5f9;
        color: var(--text);
        border-color: var(--accent);
    }}
    .month-nav-btn:disabled {{
        opacity: 0.4;
        cursor: not-allowed;
    }}

    .footer {{
        margin-top: 48px;
        padding-top: 24px;
        border-top: 1px solid var(--border);
        color: var(--muted);
        font-size: 0.85rem;
        text-align: center;
    }}
    .footer code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; color: var(--accent); }}

    /* README panel — card around the icon, content toggles dynamically below */
    .readme-section {{
        border: 1px solid var(--border);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 32px 0;
    }}
    .readme-toggle {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 18px 22px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .readme-toggle:hover {{
        background: #f1f5f9;
    }}
    .readme-icon {{
        font-size: clamp(32px, 10vw, 64px);
        line-height: 1;
        display: block;
    }}
    .readme-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 1rem;
    }}
    .readme-arrow {{
        font-size: 0.8rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .readme-arrow.open {{
        color: var(--accent);
    }}
    .readme-content {{
        padding: 22px;
        border-top: 1px solid var(--border);
        background: #ffffff;
    }}
    .readme-content h1, .readme-content h2 {{
        color: var(--text);
        margin-top: 1.5rem;
    }}
    .readme-content h1 {{ font-size: 1.5rem; }}
    .readme-content h2 {{ font-size: 1.25rem; }}
    .readme-content a {{ color: var(--accent); text-decoration: none; }}
    .readme-content a:hover {{ text-decoration: underline; }}
    .readme-content code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; color: var(--text); }}
    .readme-content pre {{ background: #f8fafc; padding: 1rem; border-radius: 8px; overflow-x: auto; }}
    .readme-content table {{
        border-collapse: collapse;
        width: 100%;
        margin: 1rem 0;
    }}
    .readme-content th, .readme-content td {{
        border: 1px solid var(--border);
        padding: 8px 12px;
        text-align: left;
        font-size: 0.85rem;
    }}
    .readme-content th {{ background: #fefdf2; color: var(--text); }}
    .readme-content hr {{
        border: none;
        border-top: 1px solid var(--border);
        margin: 1.5rem 0;
    }}
    .readme-content ul {{
        margin-left: 0;
        margin: 1rem 0;
        padding-left: 1.5rem;
    }}
    .readme-content ol {{
        margin-left: 0;
        margin: 1rem 0;
        padding-left: 1.5rem;
    }}
    .readme-content li {{
        margin-left: 0;
        margin: 0.25rem 0;
        list-style-position: outside;
    }}

    /* ReadMe sub-section panels — collapsible per emoji heading */
    .readme-subsection {{
        border: 1px solid var(--border);
        border-radius: 12px;
        background: #ffffff;
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 16px 0;
    }}
    .readme-sub-toggle {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 14px 18px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .readme-sub-toggle:hover {{
        background: #f1f5f9;
    }}
    .readme-sub-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 0.95rem;
    }}
    .readme-sub-arrow {{
        font-size: 0.75rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .readme-sub-arrow.open {{
        color: var(--accent);
    }}
    .readme-sub-content {{
        padding: 18px 22px;
        border-top: 1px solid var(--border);
        background: #ffffff;
    }}
    .readme-sub-content h2 {{
        margin-top: 0;
        font-size: 1.1rem;
    }}

    /* Goal panel arrow */
    .goal-arrow {{
        font-size: 0.75rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
        margin-left: auto;
    }}
    .goal-arrow.open {{
        color: var(--accent);
    }}

    /* Chart panels — collapsible */
    .chart-panel {{
        border: 1px solid var(--border);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 32px 0;
    }}
    .chart-toggle {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 18px 22px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .chart-toggle:hover {{
        background: #f1f5f9;
    }}
    .chart-icon {{
        font-size: clamp(32px, 10vw, 64px);
        line-height: 1;
        display: block;
    }}
    .chart-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 1rem;
    }}
    .chart-arrow {{
        font-size: 0.8rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .chart-arrow.open {{
        color: var(--accent);
    }}
    .chart-content {{
        padding: 22px;
        border-top: 1px solid var(--border);
        background: #ffffff;
    }}

    /* Build info banner shown at the top of the Logs panel */
    .build-info {{
        padding: 12px 22px;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        font-size: 0.82rem;
        color: var(--muted);
    }}
    .build-timestamp {{
        font-weight: 700;
        color: var(--text);
        margin-bottom: 4px;
    }}
    .build-tz {{
        font-weight: 500;
        color: var(--accent);
        margin-left: 6px;
    }}

    /* Logs panel — same card style as ReadMe */
    .logs-section {{
        border: 1px solid var(--border);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 32px 0;
    }}
    .logs-toggle {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 18px 22px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .logs-toggle:hover {{
        background: #f1f5f9;
    }}
    .logs-icon {{
        font-size: clamp(32px, 10vw, 64px);
        line-height: 1;
        display: block;
    }}
    .logs-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 1rem;
    }}
    .logs-arrow {{
        font-size: 0.8rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .logs-arrow.open {{
        color: var(--accent);
    }}
    .logs-content {{
        padding: 22px;
        border-top: 1px solid var(--border);
        background: #ffffff;
    }}
    .logs-content ul {{
        margin-left: 0;
        margin: 1rem 0;
        padding-left: 1.5rem;
    }}
    .logs-content ol {{
        margin-left: 0;
        margin: 1rem 0;
        padding-left: 1.5rem;
    }}
    .logs-content li {{
        margin-left: 0;
        margin: 0.25rem 0;
        list-style-position: outside;
    }}

    /* Forecast panel — same card style as Logs/ReadMe */
    .forecast-section {{
        border: 1px solid var(--border);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 32px 0;
    }}
    .forecast-toggle {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 18px 22px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .forecast-toggle:hover {{
        background: #f1f5f9;
    }}
    .forecast-icon {{
        font-size: clamp(32px, 10vw, 64px);
        line-height: 1;
        display: block;
    }}
    .forecast-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 1rem;
    }}
    .forecast-arrow {{
        font-size: 0.8rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .forecast-arrow.open {{
        color: var(--accent);
    }}
    .forecast-content {{
        padding: 22px;
        border-top: 1px solid var(--border);
        background: #ffffff;
    }}
    .forecast-content h1 {{
        color: #1e293b;
        margin: 0 0 0.5rem 0;
        font-size: 1.25rem;
    }}
    .forecast-content .note {{
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 1rem;
    }}
    .forecast-content .forecast-series {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }}
    .forecast-content h3 {{
        color: #334155;
        margin-top: 0;
        font-size: 1.1rem;
    }}
    .forecast-content .forecast-meta {{
        color: #64748b;
        font-size: 0.9rem;
        margin: 0.25rem 0 1rem 0;
    }}
    .forecast-content .chart-wrap {{
        position: relative;
        width: 100%;
        height: 300px;
        max-width: 700px;
        margin: 0 auto;
    }}
    .forecast-content .chart-wrap canvas {{
        display: block;
        width: 100% !important;
        height: 100% !important;
    }}
    /* Collapsible forecast-series panels inside the Forecast section */
    .forecast-subsection {{
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        overflow: hidden;
        margin: 0 0 1rem 0;
    }}
    .forecast-sub-toggle {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 12px 16px;
        cursor: pointer;
        background: #f8fafc;
        border-bottom: 1px solid #e2e8f0;
        transition: background 0.2s;
    }}
    .forecast-sub-toggle:hover {{
        background: #f1f5f9;
    }}
    .forecast-sub-label {{
        font-weight: 700;
        color: var(--text);
        flex: 1;
        font-size: 0.95rem;
    }}
    .forecast-sub-arrow {{
        font-size: 0.75rem;
        color: var(--muted);
        transition: transform 0.2s, color 0.2s;
    }}
    .forecast-sub-arrow.open {{
        color: var(--accent);
    }}
    .forecast-sub-content {{
        padding: 16px;
        border-top: 1px solid #e2e8f0;
        background: #ffffff;
    }}
    .forecast-meta-centered {{
        text-align: center;
        margin: 0 0 12px 0;
        color: var(--muted);
        font-size: 0.8rem;
    }}

    /* Agent forecast list (per-agent 7-day entry projection) */
    .agent-forecast {{
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        background: #f8fafc;
        font-size: 0.85rem;
    }}
    .agent-forecast-title {{
        font-weight: 700;
        color: var(--text);
        margin-bottom: 8px;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .agent-forecast-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding: 5px 0;
        border-bottom: 1px solid #e2e8f0;
    }}
    .agent-forecast-row:last-child {{ border-bottom: none; }}
    .agent-forecast-agent {{ color: var(--muted); }}
    .agent-forecast-value {{ font-weight: 800; color: var(--text); }}
    .agent-forecast-sub {{ color: #64748b; font-size: 0.75rem; }}

    /* Mobile responsive */
    @media (max-width: 640px) {{
        /* Center-aligned goal panel header on mobile, arrow stays right */
        .panel-header {{
            justify-content: center;
            text-align: center;
            position: relative;
        }}
        .goal-arrow {{
            margin-left: 0;
            position: absolute;
            right: 12px;
            top: 50%;
            transform: translateY(-50%);
        }}
        /* Side stats sit side-by-side under the ring on mobile */
        .side-stats {{
            flex-direction: row;
            justify-content: center;
            width: 100%;
        }}
        .side-stats .stat-item.half {{
            width: 46px;
        }}
        .goals-grid {{
            grid-template-columns: 1fr;
        }}
        .goal-panel {{
            padding: 16px;
        }}
        .panel-body {{
            flex-direction: column;
            align-items: flex-start;
            gap: 16px;
        }}
        .panel-wrap {{
            flex-direction: column;
            gap: 16px;
        }}
        .ring-strip {{
            flex-direction: column;
            gap: 10px;
            padding: 12px 0;
        }}
        .ring-side {{ width: 100%; }}
        .stats-side {{ width: 100%; flex: none; }}
        .grid {{
            grid-template-columns: repeat(2, 1fr);
        }}
        .stat-card {{ padding: 16px; }}
        .stat-value {{ font-size: 1.2rem; }}
        .charts-grid {{ grid-template-columns: 1fr; }}
        .help-icon {{ width: 22px; height: 22px; stroke-width: 2; }}
        .range-nav-btn {{ display: flex; }}
        .chart-wrap canvas {{ max-height: 260px; }}
        .range-selector {{
            display: flex;
            gap: 8px;
            overflow-x: auto;
            scrollbar-width: none;
            min-width: 0;
            flex-shrink: 1;
        }}
        .range-selector::-webkit-scrollbar {{ display: none; }}
        .range-btn {{
            flex: 0 0 auto;
            white-space: nowrap;
        }}
    }}
    /* Message icon — floats bottom-right, always visible */
    .msg-btn {{
        position: fixed;
        right: 24px;
        bottom: 24px;
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: #0f172a;
        color: #ffffff;
        border: none;
        font-size: 1.5rem;
        cursor: pointer;
        opacity: 1;
        visibility: visible;
        transform: translateY(0);
        transition: transform 0.2s, background 0.2s;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        z-index: 1000;
        display: flex;
        align-items: center;
        justify-content: center;
        line-height: 1;
    }}
    .msg-btn:hover {{
        background: #1e3a8a;
        transform: scale(1.05);
    }}
    .msg-badge {{
        position: absolute;
        top: 8px;
        right: 8px;
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: #dc2626;
        color: #fff;
        font-size: 0.65rem;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        line-height: 1;
        box-shadow: 0 0 0 2px #fff;
    }}
    /* Alert panel — slides in from bottom-right */
    .alert-panel {{
        position: fixed;
        right: 0;
        bottom: 0;
        width: 100%;
        max-width: 420px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top-left-radius: 16px;
        box-shadow: 0 -8px 24px rgba(0,0,0,0.12);
        z-index: 1001;
        transform: translateY(100%);
        transition: transform 0.3s ease;
        display: flex;
        flex-direction: column;
        overflow: hidden;
    }}
    .alert-panel.open {{
        transform: translateY(0);
    }}
    .alert-panel-header {{
        padding: 16px;
        border-bottom: 1px solid #e2e8f0;
        background: #f8fafc;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}
    .alert-panel-title {{
        font-weight: 700;
        font-size: 1rem;
        color: #0f172a;
    }}
    .alert-panel-count {{
        font-size: 0.75rem;
        color: #64748b;
        background: #e2e8f0;
        padding: 2px 8px;
        border-radius: 10px;
    }}
    .alert-close {{
        background: none;
        border: none;
        font-size: 1.5rem;
        cursor: pointer;
        color: #64748b;
        line-height: 1;
        padding: 0;
    }}
    .alert-close:hover {{ color: #0f172a; }}
    .alert-list {{
        overflow-y: auto;
        max-height: 60vh;
        padding: 0;
    }}
    .alert-item {{
        padding: 14px 16px;
        border-bottom: 1px solid #f1f5f9;
        display: flex;
        flex-direction: column;
        gap: 6px;
    }}
    .alert-item:last-child {{ border-bottom: none; }}
    .alert-item.critical {{ border-left: 4px solid #dc2626; }}
    .alert-item.low {{ border-left: 4px solid #d97706; }}
    .alert-item-head {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
    }}
    .alert-agent {{
        font-weight: 700;
        color: #0f172a;
        font-size: 0.9rem;
    }}
    .alert-severity {{
        font-size: 0.65rem;
        font-weight: 800;
        text-transform: uppercase;
        padding: 2px 8px;
        border-radius: 8px;
        letter-spacing: 0.05em;
    }}
    .alert-severity.critical {{
        background: #fecaca;
        color: #991b1b;
    }}
    .alert-severity.low {{
        background: #fed7aa;
        color: #9a3412;
    }}
    .alert-meta {{
        display: flex;
        gap: 12px;
        font-size: 0.75rem;
        color: #64748b;
    }}
    .alert-event {{
        font-size: 0.85rem;
        color: #334155;
        margin: 0;
    }}
    .alert-empty {{
        padding: 24px 16px;
        text-align: center;
        color: #64748b;
        font-size: 0.9rem;
    }}
    .alert-empty {{ display: none; }}
    .alert-panel.open .alert-empty {{ display: block; }}
    .alert-panel.open:not(.has-alerts) .alert-list {{ display: none; }}
</style>
</head>
<body>
<div class="container">
    <!-- Main header with logo -->
    <div class="header">
        <div class="logo-badge">
            <div class="logo-wrap" onclick="refreshDashboard()" style="cursor:pointer;">
                <img class="logo-img" src="data:image/png;base64,{logo_b64}" alt="7-Agent Logo">
                <span class="logo-refresh" aria-label="Refresh">🔄</span>
            </div>
            <div class="header-text">
                <h1 style="color:#0f172a;">7-Agent > <span style="color:#1e3a8a;">Darren</span></h1>
                <p><strong>{now_london.strftime('%H:%M')}</strong> {now_london.strftime('%d/%m/%Y')}</p>
            </div>
        </div>
    </div>

    <!-- Sticky date-range navbar — small logo + date range selector, fixed when scrolled past header -->
    <div class="top-navbar" id="top-navbar">
        <div class="logo-wrap" onclick="refreshDashboard()" style="cursor:pointer;">
            <img class="logo-img-small" src="data:image/png;base64,{logo_b64}" alt="7-Agent Logo">
            <span class="logo-refresh" aria-label="Refresh">🔄</span>
        </div>
        <div class="live-range-wrap" id="live-range-wrap">
            <button class="live-range-nav-btn" aria-label="Previous ranges" id="live-range-prev">‹</button>
            <div class="live-range-selector" id="live-range-selector">
                {live_range_buttons}
            </div>
            <button class="live-range-nav-btn" aria-label="Next ranges" id="live-range-next">›</button>
        </div>
    </div>
    <div class="nav-spacer" id="nav-spacer"></div>

    <!-- Apply sticky navbar state immediately so it never flashes on load/refresh -->
    <script>
        (function() {{
            var tn = document.getElementById('top-navbar');
            var ns = document.getElementById('nav-spacer');
            var header = document.querySelector('.header');
            if (!tn || !ns || !header) return;
            var nh = tn.offsetHeight;
            ns.style.height = nh + 'px';
            if (window.scrollY > header.offsetTop + header.offsetHeight - nh) {{
                tn.classList.add('fixed');
                ns.style.display = 'block';
            }}
        }})();
    </script>

    <!-- Message icon + alert panel logic -->
    <script>
        (function(){{
            var btn = document.getElementById('msg-btn');
            var panel = document.getElementById('alert-panel');
            var badge = document.getElementById('msg-badge');
            var list = document.getElementById('alert-list');
            var empty = document.getElementById('alert-empty');
            var countEl = document.getElementById('alert-count');
            if (!btn || !panel) return;

            function renderAlerts(){{
                var alerts = todaysAlerts || [];
                countEl.textContent = alerts.length;
                if (alerts.length > 0) {{
                    badge.style.display = 'flex';
                    badge.textContent = alerts.length;
                    panel.classList.add('has-alerts');
                    list.style.display = '';
                    empty.style.display = 'none';
                    list.innerHTML = alerts.map(function(a){{
                        var sevCls = a.severity;
                        return '<div class="alert-item ' + sevCls + '">' +
                            '<div class="alert-item-head">' +
                            '<span class="alert-agent">' + escapeHtml(a.agent) + '</span>' +
                            '<span class="alert-severity ' + sevCls + '">' + sevCls + '</span>' +
                            '</div>' +
                            '<div class="alert-meta">' +
                            '<span>' + a.node + '</span>' +
                            '<span>' + a.datetime + '</span>' +
                            '<span>friction ' + a.friction + '</span>' +
                            '</div>' +
                            '<p class="alert-event">' + escapeHtml(a.event) + ' — status: ' + a.status + '</p>' +
                            '</div>';
                    }}).join('');
                }} else {{
                    badge.style.display = 'none';
                    panel.classList.remove('has-alerts');
                    list.style.display = 'none';
                    empty.style.display = 'block';
                }}
            }}

            function escapeHtml(text){{
                if (!text) return '';
                var div = document.createElement('div');
                div.textContent = text;
                return div.innerHTML;
            }}

            window.toggleAlerts = function(){{
                var isOpen = panel.classList.contains('open');
                if (isOpen) {{
                    panel.classList.remove('open');
                }} else {{
                    renderAlerts();
                    panel.classList.add('open');
                }}
            }};

            // Close panel when clicking outside
            document.addEventListener('click', function(e){{
                if (!panel.classList.contains('open')) return;
                if (!panel.contains(e.target) && e.target !== btn) {{
                    panel.classList.remove('open');
                }}
            }});
        }}());
    </script>

    <!-- Stats -->
    <div class="section">
        <div class="grid" id="live-stats-grid"></div>
    </div>

    <!-- GOALS - self-contained predictive panels -->
    <div class="section">
        <div class="goals-grid">
            {goal_panels}
        </div>
    </div>

    <!-- Forecast panel — clickable icon card that expands forecast content dynamically below -->
    <div class="forecast-section">
        <div class="forecast-toggle" onclick="toggleForecast()">
            <span role="img" aria-label="Forecast" class="forecast-icon">🔮</span>
            <span class="forecast-label">Forecast</span>
            <span class="forecast-arrow" id="forecast-arrow">▼</span>
        </div>
        <div class="forecast-content" id="forecast-content" style="display:none;">
            {wrap_forecast_series(forecast_html)}
            <!-- Dynamic ARIMA forecast chart computed from vault data -->
            <div class="forecast-series" style="margin-top:24px;">
                <h3>ARIMA Forecast — Entries per Day</h3>
                <p class="forecast-meta" style="font-size:0.85rem;">7-day ahead forecast with confidence interval. Computed from vault log history.</p>
                <div id="arima-chart-container"></div>
            </div>
        </div>
    </div>

    <!-- Logs panel — clickable icon card that expands log content dynamically below -->
    <div class="logs-section">
        <div class="logs-toggle" onclick="toggleLogs()">
            <span role="img" aria-label="Logs" class="logs-icon">📋</span>
            <span class="logs-label">Logs</span>
            <span class="logs-arrow" id="logs-arrow">▼</span>
        </div>
        <div class="logs-content" id="logs-content" style="display:none;">
            {logs_html}
        </div>
    </div>

    <!-- README panel — clickable icon card that expands README content dynamically below -->
    <div class="readme-section">
        <div class="readme-toggle" onclick="toggleReadme()">
            <span role="img" aria-label="README" class="readme-icon">📄</span>
            <span class="readme-label">ReadMe</span>
            <span class="readme-arrow" id="readme-arrow">▼</span>
        </div>
        <div class="readme-content" id="readme-content" style="display:none;">
            {wrap_readme_sections(readme_html)}
        </div>
    </div>

    <!-- CHARTS -->
    <div class="chart-panel">
            <div class="chart-toggle" onclick="toggleChart('chart-agent')">
                <span role="img" aria-label="Agent Distribution" class="chart-icon">📈</span>
                <span class="chart-label">Agent Distribution</span>
                <span class="chart-arrow" id="chart-arrow-agent">▼</span>
            </div>
            <div class="chart-content" id="chart-content-agent" style="display:none;">
                <div class="chart-wrap">
                    <div class="range-selector-wrap">
                        <button class="range-nav-btn range-prev" aria-label="Previous ranges">‹</button>
                        <div class="range-selector" id="agent-range-selector">
                        </div>
                        <button class="range-nav-btn range-next" aria-label="Next ranges">›</button>
                    </div>
                    <canvas id="agentChart"></canvas>
                </div>
                <div id="agent-forecast-container"></div>
            </div>
        </div>

    <!-- Phase panel moved to bottom above footer -->
    <div class="phase-badge phase-{phase_key}" style="margin-top:24px;">
        {phase_info['name']}
    </div>

    <div class="footer">
        <span style="margin-top:8px; display:block;">© <a href="https://seedai.uk" target="_blank" rel="noopener noreferrer" style="color:#0ea5e9; text-decoration:none;">seedAIuk Ltd</a> 2026. All rights reserved.</span>
    </div>

    <!-- Message icon + alert panel -->
    <button class="msg-btn" id="msg-btn" aria-label="Messages" onclick="toggleAlerts()">💬</button>
    <span class="msg-badge" id="msg-badge" style="display:none;">0</span>
    <div class="alert-panel" id="alert-panel">
        <div class="alert-panel-header">
            <span class="alert-panel-title">Today's Alerts</span>
            <span class="alert-panel-count" id="alert-count">0</span>
            <button class="alert-close" onclick="toggleAlerts()" aria-label="Close">×</button>
        </div>
        <div class="alert-list" id="alert-list"></div>
        <div class="alert-empty" id="alert-empty">No alerts today ✅</div>
    </div>
</div>

<script>
    // Agent distribution chart — dynamic range selector (same periods as top selector)
    function buildAgentDataset(period) {{
        const d = agentPeriodData[period];
        if (!d) return {{ labels: [], datasets: [{{ data: [], backgroundColor: [] }}] }};
        return {{
            labels: d.labels,
            datasets: [{{
                data: d.values,
                backgroundColor: d.colors,
                borderWidth: 0,
                hoverOffset: 4
            }}]
        }};
    }}

    const agentChart = new Chart(document.getElementById('agentChart'), {{
        type: 'doughnut',
        data: {{ labels: [], datasets: [{{ data: [], backgroundColor: [] }}] }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                legend: {{
                    position: 'bottom',
                    labels: {{
                        color: 'var(--muted)',
                        padding: 8,
                        boxWidth: 12,
                        font: {{ size: 11 }}
                    }}
                }},
                title: {{ display: false }}
            }}
        }}
    }});

    function setAgentRange(period) {{
        document.querySelectorAll('#agent-range-selector .range-btn').forEach(b => b.classList.remove('active'));
        const btn = document.querySelector('#agent-range-selector .range-btn[data-period="' + period + '"]');
        if (btn) btn.classList.add('active');
        const ds = buildAgentDataset(period);
        agentChart.data.labels = ds.labels;
        agentChart.data.datasets[0].data = ds.datasets[0].data;
        agentChart.data.datasets[0].backgroundColor = ds.datasets[0].backgroundColor;
        agentChart.update();
    }}

    // Build agent range selector buttons from the same periods as the top selector
    function buildAgentRangeButtons() {{
        const container = document.getElementById('agent-range-selector');
        if (!container) return;
        container.innerHTML = '';
        LIVE_PERIODS.forEach((period, i) => {{
            const btn = document.createElement('button');
            btn.className = 'range-btn' + (period === livePeriod ? ' active' : '');
            btn.setAttribute('data-period', period);
            btn.textContent = LIVE_PERIOD_LABELS[i] || period;
            btn.addEventListener('click', () => setAgentRange(period));
            container.appendChild(btn);
        }});
    }}

    // Mobile range selector arrows
    const rangeWrap = document.querySelector('.range-selector-wrap');
    const rangePrev = document.querySelector('.range-prev');
    const rangeNext = document.querySelector('.range-next');
    if (rangeWrap && rangePrev && rangeNext) {{
        rangePrev.addEventListener('click', () => {{
            rangeWrap.querySelector('.range-selector').scrollBy({{ left: -120, behavior: 'smooth' }});
        }});
        rangeNext.addEventListener('click', () => {{
            rangeWrap.querySelector('.range-selector').scrollBy({{ left: 120, behavior: 'smooth' }});
        }});
    }}
</script>
<script>
// Tap-to-toggle tooltips on mobile (hover handles desktop)
document.querySelectorAll('.help-icon').forEach(icon => {{
    icon.addEventListener('click', (e) => {{
        e.preventDefault();
        e.stopPropagation();
        const wrapper = icon.closest('.stat-label-with-tooltip, .agent-chip');
        if (!wrapper) return;
        const wasOpen = wrapper.classList.contains('open');
        document.querySelectorAll('.stat-label-with-tooltip.open, .agent-chip.open').forEach(w => w.classList.remove('open'));
        if (!wasOpen) wrapper.classList.add('open');
    }});
}});
// Close tooltips when tapping elsewhere
document.addEventListener('click', (e) => {{
    if (!e.target.closest('.help-icon')) {{
        document.querySelectorAll('.stat-label-with-tooltip.open, .agent-chip.open').forEach(w => w.classList.remove('open'));
    }}
}});
</script>

<script>
// Live Stats — comparative periods.
// NOTE: Uses sample data so the view works immediately on GitHub Pages.
// To make it truly "live," replace liveStatsData with a fetch to your logging API/CSV.
const liveStatsData = {live_stats_json};
const goalPeriodData = {goal_period_json};
const agentPeriodData = {agent_period_json};
const arimaForecastData = {arima_forecast_json};
const agentArimaPeriodData = {agent_arima_period_json};
const todaysAlerts = {alerts_json};

const LIVE_PERIODS = {live_period_keys_json};
const LIVE_PERIOD_LABELS = {live_period_labels_json};
// Restore the selected date range across refreshes
let livePeriod = sessionStorage.getItem('dash_period');
if (!LIVE_PERIODS.includes(livePeriod)) livePeriod = LIVE_PERIODS[0];

buildAgentRangeButtons();
setAgentRange(livePeriod);

// Sync the top navbar's active button with the restored period
document.querySelectorAll('#live-range-selector .range-btn').forEach(function(b) {{
    b.classList.toggle('active', b.getAttribute('data-period') === livePeriod);
}});

// Restore scroll position after a refresh so panels stay where they were
const savedScroll = sessionStorage.getItem('dash_scroll');
if (savedScroll) {{
    window.scrollTo(0, parseInt(savedScroll, 10) || 0);
    sessionStorage.removeItem('dash_scroll');
}}

function frictionCls(f) {{ return f > 2 ? 'stat-value-danger' : f > 1 ? 'stat-value-warn' : 'stat-value-success'; }}
function successCls(r) {{ return r >= 90 ? 'stat-value-success' : r >= 80 ? 'stat-value-warn' : 'stat-value-danger'; }}
function pColor(p) {{ return p >= 0.75 ? '#10b981' : p >= 0.60 ? '#84cc16' : p >= 0.40 ? '#f59e0b' : '#ef4444'; }}

// Update every agent panel's values for the selected live period.
function updateGoalPanels(period) {{
    const periodGoals = goalPeriodData[period];
    if (!periodGoals) return;
    periodGoals.forEach(function(g) {{
        var panel = document.querySelector('article.goal-panel[data-goal-name="' + g.name + '"]');
        if (!panel) return;
        var pct = (g.probability * 100).toFixed(0);
        var pc = pColor(g.probability);
        // Large probability ring
        var ringFill = panel.querySelector('.ring-fill');
        if (ringFill) {{
            ringFill.setAttribute('stroke', pc);
            ringFill.setAttribute('stroke-dashoffset', (283 * (1 - g.probability)).toFixed(2));
        }}
        var pctText = panel.querySelector('.prob-ring text');
        if (pctText) pctText.textContent = pct + '%';
        // Confidence mini-ring
        var confRing = panel.querySelector('.confidence-item .mini-ring circle, .confidence-item .mini-ring svg circle');
        if (!confRing) {{
            var confSvg = panel.querySelector('.confidence-item svg');
            if (confSvg) confRing = confSvg.querySelector('circle:last-child');
        }}
        if (confRing) {{
            var c = confRing;
            var circ = parseFloat(c.getAttribute('stroke-dasharray') || '0');
            if (circ && !isNaN(circ)) {{
                c.setAttribute('stroke', pColor(g.confidence));
                c.setAttribute('stroke-dashoffset', (circ * (1 - g.confidence)).toFixed(1));
            }}
            var confText = panel.querySelector('.confidence-item .mini-ring text');
            if (!confText) {{
                var confSvg2 = panel.querySelector('.confidence-item svg');
                if (confSvg2) confText = confSvg2.querySelector('text');
            }}
            if (confText) confText.textContent = (g.confidence * 100).toFixed(0) + '%';
        }}
        // Time in Window mini-ring
        var tiwRing = panel.querySelector('.side-stats .stat-item:nth-child(2) .mini-ring circle, .side-stats .stat-item:nth-child(2) .mini-ring svg circle');
        if (!tiwRing) {{
            var sideStats = panel.querySelector('.side-stats');
            if (sideStats) {{
                var items = sideStats.querySelectorAll('.stat-item');
                if (items.length > 1) {{
                    var tiwSvg = items[1].querySelector('svg');
                    if (tiwSvg) tiwRing = tiwSvg.querySelector('circle:last-child');
                }}
            }}
        }}
        if (tiwRing) {{
            var t = tiwRing;
            var tcirc = parseFloat(t.getAttribute('stroke-dasharray') || '0');
            if (tcirc && !isNaN(tcirc)) {{
                t.setAttribute('stroke', pColor(g.time_factor));
                t.setAttribute('stroke-dashoffset', (tcirc * (1 - g.time_factor)).toFixed(1));
            }}
            var tiwText = panel.querySelector('.side-stats .stat-item:nth-child(2) .mini-ring text');
            if (!tiwText) {{
                var sideStats2 = panel.querySelector('.side-stats');
                if (sideStats2) {{
                    var items2 = sideStats2.querySelectorAll('.stat-item');
                    if (items2.length > 1) {{
                        var tiwSvg2 = items2[1].querySelector('svg');
                        if (tiwSvg2) tiwText = tiwSvg2.querySelector('text');
                    }}
                }}
            }}
            if (tiwText) tiwText.textContent = (g.time_factor * 100).toFixed(0) + '%';
        }}
        // Blocked banner
        var banner = panel.querySelector('.blocked-banner');
        if (g.is_blocked && banner) banner.style.display = 'block';
        if (!g.is_blocked && banner) banner.style.display = 'none';
        // Agent chip color
        var chip = panel.querySelector('.agent-chip');
        if (chip) chip.style.background = pc + '12';
    }});
}}

function renderLiveStats() {{
    const d = liveStatsData[livePeriod];
    const grid = document.getElementById('live-stats-grid');
    grid.innerHTML = '';

    // Pull next-day ARIMA forecast for the current period's metric
    const arima = arimaForecastData && arimaForecastData['count']
        ? arimaForecastData['count']
        : null;
    const fcNext = arima ? arima.forecast_mean ? arima.forecast_mean[0] : null : null;

    const cards = [
        {{ value: d.entries.toLocaleString(), label: 'Entries', cls: '',
           fc: fcNext ? '→ fc ' + Math.round(fcNext) : '' }},
        {{ value: d.successRate + '%', label: 'Success Rate', cls: successCls(d.successRate) }},
        {{ value: d.avgFriction.toFixed(2), label: 'Avg Friction', cls: frictionCls(d.avgFriction) }},
        {{ value: d.highFriction, label: 'High Friction (≥4)', cls: d.highFriction ? 'stat-value-danger' : '' }}
    ];
    cards.forEach(function(c) {{
        var card = document.createElement('div');
        card.className = 'stat-card';
        var fcHtml = c.fc ? '<div class="stat-forecast" style="font-size:0.7rem;color:#64748b;margin-top:2px;">' + c.fc + '</div>' : '';
        card.innerHTML = '<div class="stat-value ' + c.cls + '">' + c.value + '</div><div class="stat-label">' + c.label + '</div>' + fcHtml;
        grid.appendChild(card);
    }});
    updateLiveNav();
}}

function renderArimaChart() {{
    const container = document.getElementById('arima-chart-container');
    if (!container) return;
    if (!arimaForecastData || Object.keys(arimaForecastData).length === 0) {{
        container.innerHTML = '<p class="note">Not enough data for ARIMA forecast (needs ≥10 days of history).</p>';
        return;
    }}

    // Use the "count" metric (entries per day) for the chart
    const fc = arimaForecastData['count'];
    if (!fc) {{
        container.innerHTML = '<p class="note">No ARIMA forecast available for entry counts.</p>';
        return;
    }}

    const histDates = fc.history_dates;
    const histVals = fc.history_values;
    const futDates = fc.forecast_dates;
    const futMean = fc.forecast_mean;
    const futLower = fc.forecast_lower;
    const futUpper = fc.forecast_upper;

    const allDates = histDates.concat(futDates);
    const allHist = histVals.concat(Array(futDates.length).fill(null));
    const allForecast = Array(histDates.length).fill(null).concat(futMean);
    const allLower = Array(histDates.length).fill(null).concat(futLower);
    const allUpper = Array(histDates.length).fill(null).concat(futUpper);

    container.innerHTML = '<canvas id="arimaChart" width="700" height="300"></canvas>';
    const ctx = document.getElementById('arimaChart').getContext('2d');

    new Chart(ctx, {{
        type: 'line',
        data: {{
            labels: allDates,
            datasets: [{{
                label: 'Actual (entries/day)',
                data: allHist,
                borderColor: '#4a90e2',
                backgroundColor: 'rgba(74, 144, 226, 0.1)',
                fill: false,
                tension: 0.3,
                pointRadius: 3,
            }}, {{
                label: 'ARIMA forecast',
                data: allForecast,
                borderColor: '#e67e22',
                backgroundColor: 'rgba(230, 126, 34, 0.1)',
                fill: '-1',
                tension: 0.3,
                pointRadius: 3,
            }}, {{
                data: allLower,
                borderColor: 'rgba(230, 126, 34, 0.2)',
                backgroundColor: 'rgba(230, 126, 34, 0.05)',
                fill: '-1',
                tension: 0.3,
                pointRadius: 0,
            }}, {{
                data: allUpper,
                borderColor: 'rgba(230, 126, 34, 0.2)',
                backgroundColor: 'rgba(230, 126, 34, 0.05)',
                fill: '-1',
                tension: 0.3,
                pointRadius: 0,
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                title: {{
                    display: true,
                    text: 'ARIMA(' + fc.order[0] + ',' + fc.order[1] + ',' + fc.order[2] + ') · 7-day forecast (entries/day)',
                    color: '#334155',
                    font: {{ size: 14 }}
                }},
                legend: {{ display: true, position: 'bottom' }}
            }},
            scales: {{
                x: {{ display: true, title: {{ display: true, text: 'Date' }} }},
                y: {{ display: true, title: {{ display: true, text: 'Entries' }}, beginAtZero: true }}
            }}
        }}
    }});
}}

function renderAgentForecast(period) {{
    var data = agentArimaPeriodData && agentArimaPeriodData[period];
    var container = document.getElementById('agent-forecast-container');
    if (!container) return;
    if (!data || Object.keys(data).length === 0) {{
        container.innerHTML = '';
        return;
    }}
    var rows = '';
    for (var agent in data) {{
        if (!data.hasOwnProperty(agent)) continue;
        var fc = data[agent];
        var total = Math.round(fc.forecast_mean.reduce(function(a, b) {{ return a + b; }}, 0));
        var nextDay = Math.round(fc.forecast_mean[0]);
        rows += '<div class="agent-forecast-row">'
            + '<span class="agent-forecast-agent">' + agent + '</span>'
            + '<span class="agent-forecast-value">' + total + '</span>'
            + '<span class="agent-forecast-sub">' + nextDay + '/day</span>'
            + '</div>';
    }}
    container.innerHTML = '<div class="agent-forecast">'
        + '<div class="agent-forecast-title">7-day entry forecast (per agent)</div>'
        + rows
        + '</div>';
}}

function renderGoalForecasts(period) {{
    var periodGoals = goalPeriodData && goalPeriodData[period];
    document.querySelectorAll('.stat-item.goal-forecast-stat').forEach(function(stat) {{
        var name = stat.getAttribute('data-goal-name');
        var g = null;
        if (periodGoals) {{
            for (var i = 0; i < periodGoals.length; i++) {{
                if (periodGoals[i].name === name) {{ g = periodGoals[i]; break; }}
            }}
        }}
        if (!g || !g.forecast_available) {{
            stat.style.display = 'none';
            stat.innerHTML = '';
            return;
        }}
        stat.style.display = '';
        stat.innerHTML = '<div class="stat-value">' + g.forecast_7d_total + '</div>'
            + '<div class="stat-label">Forecast Entries</div>'
            + '<div class="stat-forecast">next 7 days · ' + g.forecast_next_day + '/day · trend: ' + g.forecast_trend + '</div>';
    }});
}}

function setLivePeriod(period) {{
    livePeriod = period;
    sessionStorage.setItem('dash_period', period);
    document.querySelectorAll('#live-range-selector .range-btn').forEach(function(b) {{ b.classList.remove('active'); }});
    document.querySelector('#live-range-selector .range-btn[data-period="' + period + '"]').classList.add('active');
    renderLiveStats();
    updateGoalPanels(period);
    setAgentRange(period);
    renderAgentForecast(period);
    renderGoalForecasts(period);
}}

function updateLiveNav() {{
    var idx = LIVE_PERIODS.indexOf(livePeriod);
    document.getElementById('live-range-prev').disabled = idx <= 0;
    document.getElementById('live-range-next').disabled = idx >= LIVE_PERIODS.length - 1;
}}

document.getElementById('live-range-prev').addEventListener('click', function() {{
    var idx = Math.max(0, LIVE_PERIODS.indexOf(livePeriod) - 1);
    setLivePeriod(LIVE_PERIODS[idx]);
}});
document.getElementById('live-range-next').addEventListener('click', function() {{
    var idx = Math.min(LIVE_PERIODS.length - 1, LIVE_PERIODS.indexOf(livePeriod) + 1);
    setLivePeriod(LIVE_PERIODS[idx]);
}});
document.querySelectorAll('#live-range-selector .range-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{ setLivePeriod(btn.dataset.period); }});
}});

// Mobile scroll arrows for live range selector
var liveWrap = document.getElementById('live-range-wrap');
var livePrev = document.getElementById('live-range-prev');
var liveNext = document.getElementById('live-range-next');
if (liveWrap && livePrev && liveNext) {{
    livePrev.addEventListener('click', function() {{ liveWrap.querySelector('.live-range-selector').scrollBy({{ left: -140, behavior: 'smooth' }}); }});
    liveNext.addEventListener('click', function() {{ liveWrap.querySelector('.live-range-selector').scrollBy({{ left: 140, behavior: 'smooth' }}); }});
}}

renderLiveStats();
renderAgentForecast(livePeriod);
renderGoalForecasts(livePeriod);

// Shared panel toggle — collapses/expands content and toggles its arrow
function togglePanel(contentId, arrowId) {{
    const content = document.getElementById(contentId);
    const arrow = document.getElementById(arrowId);
    if (!content || !arrow) return;
    const isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    arrow.classList.toggle('open', isHidden);
    arrow.textContent = isHidden ? '▲' : '▼';
}}

// README panel toggle
function toggleReadme() {{ togglePanel('readme-content', 'readme-arrow'); }}

// Logs panel toggle
function toggleLogs() {{ togglePanel('logs-content', 'logs-arrow'); }}

// Forecast panel toggle — render ARIMA chart when panel is opened
function toggleForecast() {{
    const content = document.getElementById('forecast-content');
    const isHidden = content.style.display === 'none' || content.style.display === '';
    togglePanel('forecast-content', 'forecast-arrow');
    if (isHidden) renderArimaChart();
}}

// Forecast sub-section toggle
function toggleForecastSub(id) {{ togglePanel(id, id.replace('forecast-sub-', 'forecast-sub-arrow-')); }}

// ReadMe sub-section toggle
function toggleReadmeSub(id) {{ togglePanel(id, id.replace('readme-sub-', 'readme-sub-arrow-')); }}

// Goal panel toggle
function toggleGoalPanel(id) {{ togglePanel(id.replace('goal-', 'goal-body-'), id.replace('goal-', 'goal-arrow-')); }}

// Refresh the dashboard — reloads the page so the (possibly regenerated by the
// watcher) index.html loads with fresh data. Panels are NOT faded out first,
// so nothing disappears or jumps before the reload; the sticky navbar state
// is restored immediately on load by the inline script below the navbar HTML.
function refreshDashboard() {{
    sessionStorage.setItem('dash_period', livePeriod);
    sessionStorage.setItem('dash_scroll', window.scrollY);
    setTimeout(() => {{
        location.reload();
    }}, 300);
}}

// Page-load animation: fade in + animate stat values and SVG rings to their
// figures so every refresh feels dynamic.
document.addEventListener('DOMContentLoaded', () => {{
    // Animate probability rings and mini rings from empty to final value
    document.querySelectorAll('.ring-fill, .mini-ring circle').forEach(ring => {{
        const d = parseFloat(ring.getAttribute('stroke-dasharray') || '0');
        if (!d || isNaN(d)) return;
        const current = parseFloat(ring.getAttribute('stroke-dashoffset') || '0');
        ring.setAttribute('stroke-dashoffset', d);
        requestAnimationFrame(() => {{
            ring.setAttribute('stroke-dashoffset', current);
        }});
    }});
}});

// Sticky top navbar — fixed once scrolled past the main header; small logo + date range selector
const topNavbar = document.getElementById('top-navbar');
const navSpacer = document.getElementById('nav-spacer');
const header = document.querySelector('.header');
let navbarHeight = 0;

function updateNavbarHeight() {{
    navbarHeight = topNavbar ? topNavbar.offsetHeight : 0;
    if (navSpacer) navSpacer.style.height = navbarHeight + 'px';
}}

function onScroll() {{
    if (!topNavbar || !header || !navSpacer) return;
    const headerBottom = header.offsetTop + header.offsetHeight;
    if (window.scrollY > headerBottom - navbarHeight) {{
        topNavbar.classList.add('fixed');
        navSpacer.style.display = 'block';
    }} else {{
        topNavbar.classList.remove('fixed');
        navSpacer.style.display = 'none';
    }}
}}

window.addEventListener('scroll', onScroll);
window.addEventListener('resize', () => {{
    updateNavbarHeight();
    onScroll();
}});
updateNavbarHeight();
onScroll();
// Re-evaluate after native scroll restoration settles so the sticky navbar
// stays fixed across a refresh instead of disappearing (like the header).
setTimeout(() => {{ onScroll(); }}, 100);

// Chart panel toggle — click header to expand/collapse chart content
function toggleChart(id) {{
    const content = document.getElementById(id.replace('chart-', 'chart-content-'));
    const arrow = document.getElementById(id.replace('chart-', 'chart-arrow-'));
    const isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    arrow.classList.toggle('open', isHidden);
    arrow.textContent = isHidden ? '▲' : '▼';
    // Resize chart when shown so Chart.js renders correctly
    if (!isHidden) {{
        setTimeout(() => {{
            if (window.monthlyChart) window.monthlyChart.resize();
            if (window.agentChart) window.agentChart.resize();
        }}, 100);
    }}
}}

</script>

</body>
</html>
"""
    html = html.replace('</body>', REFRESH_JS + '\n</body>', 1)
    return html

REFRESH_JS = r'''
<script>
// Auto dynamic refresh: updates the dashboard content every 2 minutes
// without a full page reload (preserves scroll position and open panels).
(function(){
  var MS = 2 * 60 * 1000;
  var bar = null;
  function getBar(){
    if(!bar) bar = document.getElementById('dash-refresh-bar');
    if(!bar){
      bar = document.createElement('div');
      bar.id = 'dash-refresh-bar';
      bar.style.cssText = 'position:fixed;top:8px;right:8px;z-index:9999;padding:5px 10px;border-radius:10px;background:rgba(16,185,129,0.92);color:#fff;font-size:12px;font-weight:700;box-shadow:0 2px 10px rgba(0,0,0,0.18);display:none;pointer-events:none;white-space:nowrap;';
      document.body.appendChild(bar);
    }
    return bar;
  }
  function note(msg, ms){
    var b = getBar();
    b.textContent = msg;
    b.style.display = 'block';
    clearTimeout(b._t);
    if(ms) b._t = setTimeout(function(){ b.style.display = 'none'; }, ms);
  }
  function openIds(){
    var s = new Set();
    document.querySelectorAll('[id]').forEach(function(el){
      if(el.style.display === 'block') s.add(el.id);
    });
    return s;
  }
  function arrowFor(id){
    return document.getElementById(
      String(id)
        .replace('goal-body-','goal-arrow-')
        .replace('forecast-sub-','forecast-sub-arrow-')
        .replace('chart-content-','chart-arrow-')
        .replace('readme-sub-','readme-sub-arrow-')
    );
  }
  function restore(ids){
    ids.forEach(function(id){
      var el = document.getElementById(id);
      if(el) el.style.display = 'block';
      var ar = arrowFor(id);
      if(ar) ar.textContent = '\u25B2';
    });
  }
  function killCharts(){
    document.querySelectorAll('canvas').forEach(function(c){
      var inst = window.Chart && window.Chart.getChart ? window.Chart.getChart(c) : null;
      if(inst) inst.destroy();
    });
  }
  function go(){
    var sy = window.scrollY;
    var ids = openIds();
    killCharts();
    note('Updating…', 0);
    fetch(window.location.pathname + '?t=' + Date.now(), {cache:'no-cache'})
      .then(function(r){
        if(!r.ok) throw new Error('HTTP ' + r.status);
        return r.text();
      })
      .then(function(html){
        var doc = new DOMParser().parseFromString(html, 'text/html');
        var kids = Array.from(doc.body.children);
        var body = document.body;
        while(body.firstChild) body.removeChild(body.firstChild);
        kids.forEach(function(node){ body.appendChild(node.cloneNode(true)); });
        bar = null;
        setTimeout(function(){
          window.scrollTo(0, sy);
          restore(ids);
          var t = new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
          note('Updated ' + t, 1500);
        }, 0);
      })
      .catch(function(e){
        console.warn('dynamic refresh failed', e);
        note('Update failed', 1500);
      });
  }
  window.refreshDashboard = go;
  if(!window.__dashAutoRefresh){
    window.__dashAutoRefresh = true;
    setInterval(function(){ window.refreshDashboard(); }, MS);
  }
})();
</script>
'''
GITHUB_PAGES_DIR = Path(r"C:\Users\vivobook\Projects\dash")
GITHUB_PAGES_INDEX = GITHUB_PAGES_DIR / "index.html"
FORECAST_SRC = GITHUB_PAGES_DIR / "forecast.html"

def _copy_asset(local_path: Path, dest_dir: Path) -> bool:
    """Copy a local asset file into dest_dir. Returns True if written."""
    if not local_path.exists():
        print(f"WARNING: {local_path} not found, skipping")
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / local_path.name
    dest.write_bytes(local_path.read_bytes())
    print(f"Written: {dest}")
    return True


def publish_github_pages(html: str) -> None:
    """Write dashboard + assets to vault root so GitHub Pages can serve them free."""
    GITHUB_PAGES_DIR.mkdir(parents=True, exist_ok=True)
    GITHUB_PAGES_INDEX.write_text(html, encoding="utf-8")
    print(f"Written: {GITHUB_PAGES_INDEX}")
    _copy_asset(LOGO_FILE, GITHUB_PAGES_DIR)
    # favicon.ico shortcut icon referenced in HTML — copy logo as favicon
    favicon_dest = GITHUB_PAGES_DIR / "favicon.ico"
    favicon_dest.write_bytes(LOGO_FILE.read_bytes())
    print(f"Written: {favicon_dest}")
    _copy_asset(APPLE_TOUCH_ICON_FILE, GITHUB_PAGES_DIR)
    print("GitHub Pages output ready — commit and push to publish.")


def main() -> None:
    entries = load_entries()
    print(f"Loaded {len(entries)} vault entries")

    goals = load_goals()
    print(f"Loaded {len(goals)} goals from goals.md")

    # Timestamp this build so the Logs panel can show when dash.py/main.py last ran
    # and which files changed, embedded into the static HTML.
    build_timestamp = datetime.now(ZoneInfo("Europe/London"))

    now = max(e["datetime"] for e in entries) if entries else datetime.now()
    cutoff_30d = now - timedelta(days=30)
    recent = [e for e in entries if e["datetime"] >= cutoff_30d]

    phase_info = {
        "name": USER_STATED_PHASE,
        "confidence": "High",
        "confidence_reason": "Phase 2 load testing transitioned successfully and Temporal telemetry shows low-friction passing status. Four of seven goals track at 100% probability.",
        "total_recent": len(recent),
    }

    goal_results = compute_goal_predictions(goals, entries, now)
    print(f"Goal predictions computed for {len(goal_results)} goals")
    for g in goal_results:
        print(f"  {g['name']}: {g['probability']:.0%} {'BLOCKED' if g['is_blocked'] else ''}")

    # Read and convert README.md to HTML for embedding in index.html
    readme_html = ""
    if README_SRC.exists():
        md_text = README_SRC.read_text(encoding="utf-8", errors="replace")
        readme_html = markdown_to_html(md_text)
        print(f"Readme converted to HTML: {len(readme_html):,} chars")
    else:
        print(f"WARNING: {README_SRC} not found — README panel will be empty")

    # Read forecast.html body (inline like Logs/ReadMe so it works on file:// too).
    # Strip the standalone <style> block so it does not override index.html's layout.
    forecast_html = ""
    if FORECAST_SRC.exists():
        _raw = FORECAST_SRC.read_text(encoding="utf-8", errors="replace")
        _m = re.search(r"<body[^>]*>([\s\S]*)<\/body>", _raw, re.I)
        forecast_html = _m.group(1) if _m else _raw
        forecast_html = re.sub(r"<style[\s\S]*?<\/style>", "", forecast_html, flags=re.I).strip()
        print(f"Forecast content inlined: {len(forecast_html):,} chars")
    else:
        print(f"WARNING: {FORECAST_SRC} not found — Forecast panel will be empty")

    html = build_html(entries, phase_info, goals, goal_results, now,
                      readme_html=readme_html, forecast_html=forecast_html,
                      build_timestamp=build_timestamp)

    # Write dashboard + assets to vault root so GitHub Pages can serve them free.
    publish_github_pages(html)


if __name__ == "__main__":
    main()
