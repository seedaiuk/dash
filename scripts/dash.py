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

import json
import math
import re
import sys
import warnings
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


def _arima_warning_line(agent_name: str, agent_node: str, warning) -> str:
    """Reformat a statsmodels ARIMA warning with agent/node emojis.

    Example: 🧠 Cognitive 🌡️ System Heat EstimationWarning: Non-invertible ...
    """
    agent_icon = AGENT_CONFIG.get(agent_name, {}).get("icon", "📋")
    parts = [f"{agent_icon} {agent_name}"]
    if agent_node:
        node_emoji = NODE_EMOJI.get(agent_node, "")
        parts.append(f"{node_emoji} {agent_node}")
    return " ".join(parts) + f" {warning.category.__name__}: {warning.message}"


def _fit_with_warning_capture(values: list[float], steps: int,
                               agent_name: str = "", agent_node: str = "") -> dict | None:
    """Fit an ARIMA model, capturing and reformatting any statsmodels warnings.

    Warnings are reprinted with agent/node emoji context instead of the raw
    traceback-style output that clutters the console.
    """
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        result = _fit_arima_forecast(values, steps=steps)
        for warning in w:
            print(_arima_warning_line(agent_name, agent_node, warning))
        return result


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

        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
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
    """ARIMA forecast of daily entry count per agent/node pair.

    Returns a dict keyed by "agent | node" with the same shape as the global
    forecast metric entries (history + 7-day forecast + confidence bands).
    Warnings include both agent and node emojis.
    """
    forecasts: dict = {}
    by_agent_node: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        by_agent_node[(e["agent_name"], e.get("agent_node", ""))].append(e)

    for (agent, node), ents in by_agent_node.items():
        series = _daily_series(ents, "count")
        dates = [d for d, _ in series]
        values = [v for _, v in series]
        if len(values) < 10:
            continue
        fc = _fit_with_warning_capture(values, steps, agent_name=agent, agent_node=node)
        if fc is None:
            continue
        forecasts[f"{agent} | {node}"] = {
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
        node_label = nodes[0] if nodes else ""
        fc = _fit_with_warning_capture(values, steps, agent_name=agent_name, agent_node=node_label)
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Vault and goals live as siblings of the dash/ project folder, so resolve
# them portably from PROJECT_ROOT.parent (the Projects/ directory).
VAULT = PROJECT_ROOT.parent / "Obsidian Vault"
LOGS = VAULT / "logs"
GOALS_FILE = PROJECT_ROOT.parent / "SeedAI" / "darren" / "docs" / "goals.md"
LOGO_FILE = PROJECT_ROOT / "media" / "logo.png"
APPLE_TOUCH_ICON_FILE = PROJECT_ROOT / "media" / "apple-touch-icon.png"

# Phase transition state — cached weekly so the intensive full-vault scan
# doesn't run on every ingestion cycle.
PHASE_STATE_FILE = PROJECT_ROOT / ".phase_transition_state.json"
PHASE_WEEKLY_GATE_DAYS = 7

# Phase boundary dates (Europe/London)
PHASE_0_TO_1 = datetime(2026, 3, 1, tzinfo=ZoneInfo("Europe/London"))
PHASE_1_TO_2 = datetime(2026, 9, 1, tzinfo=ZoneInfo("Europe/London"))
FAVICON_FILE = PROJECT_ROOT / "media" / "favicon.ico"
# Predictive model constants from predictive.md
GLOBAL_BASELINE_FAILURE = 0.16
PSEUDOCOUNT_WEIGHT = 5
FRICTION_HIGH = 4
# Only load entries from the last N days for dashboard display.
# Older, already-processed events stay in the vault but are excluded from the UI.
DISPLAY_CUTOFF_DAYS = 30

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

def load_entries(cutoff_days: int | None = DISPLAY_CUTOFF_DAYS) -> list[dict]:
    entries: list[dict] = []
    if cutoff_days is not None:
        cutoff = datetime.now(ZoneInfo("Europe/London")) - timedelta(days=cutoff_days)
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
            dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("Europe/London"))
        except Exception:
            continue
        if cutoff_days is not None and dt < cutoff:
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
            "is_blocked": False,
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

def uk_datetime(dt_str: str) -> str:
    """Convert YYYY-MM-DD HH:MM (possibly with trailing text) to DD/MM/YYYY HH:MM for UK display."""
    try:
        m = re.match(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})", dt_str)
        if m:
            dt = datetime.strptime(m.group(1) + " " + m.group(2), "%Y-%m-%d %H:%M")
            return dt.strftime("%d/%m/%Y %H:%M")
    except Exception:
        pass
    return dt_str


def uk_month(ym: str) -> str:
    """Convert YYYY-MM to Mon YYYY for UK display."""
    try:
        dt = datetime.strptime(ym, "%Y-%m")
        return dt.strftime("%b %Y")
    except Exception:
        return ym

def wrap_forecast_series(html_text: str) -> str:
    """Wrap forecast series sections in a directory-tree panel matching
    the log panel style (Agent > Node collapsible panels with emojis)."""
    # Split on forecast-series opening tags, keeping the delimiter at the
    # start of each chunk so every series gets its own block.
    chunks = re.split(
        r'(?=<section[^>]*class="[^\"]*forecast-series[^\"]*">)', html_text
    )

    # Build tree: agent_name -> node_name -> list of section chunks
    tree: dict[str, dict[str, list[str]]] = {}

    for chunk in chunks:
        if not chunk.strip():
            continue
        if not re.match(
            r'<section[^>]*class="[^\"]*forecast-series[^\"]*">', chunk
        ):
            continue

        # Extract agent/node from h3 heading (format: "AgentName / NodeName")
        m_h = re.search(r"<h3[^>]*>(.*?)</h3>", chunk, re.DOTALL)
        if not m_h:
            continue
        heading_text = re.sub(r"<[^>]+>", "", m_h.group(1)).strip()
        if " / " in heading_text:
            agent_name, node_name = heading_text.split(" / ", 1)
        else:
            agent_name, node_name = heading_text, ""

        if agent_name not in tree:
            tree[agent_name] = {}
        if node_name not in tree[agent_name]:
            tree[agent_name][node_name] = []
        tree[agent_name][node_name].append(chunk)

    return _render_directory_tree_html(
        tree,
        agent_prefix='fc-agent',
        node_prefix='fc-node',
        agent_toggle_fn='toggleFcAgent',
        node_toggle_fn='toggleFcNode',
    )


def p_color(prob: float) -> str:
    if prob >= 0.75:
        return "#10b981"   # green — go
    if prob >= 0.60:
        return "#84cc16"   # yellow-green — caution
    if prob >= 0.40:
        return "#f59e0b"   # amber — warning
    return "#ef4444"       # red — danger


def svg_ring_text_font_size(size: int, pct: float | None = None) -> str:
    """Calculate font size for text inside a ring SVG.

    Scales proportionally to SVG size so text stays readable across
    all ring sizes (mini rings, probability rings, friction rings).
    Font size is capped so even multi-digit text ("100%") fits inside
    the ring without overflowing past its inner boundary, keeping a
    4px padding from the ring stroke.
    """
    base_ratio = 0.23
    font_size = size * base_ratio
    if pct is not None and pct >= 10:
        # Multi-digit percentage is wider; shrink slightly so it fits inside the ring
        font_size *= 0.85
    return f'{font_size:.1f}'


def agent_header_color(agent_name: str) -> str:
    """Return a distinct background color for an agent panel header."""
    _color_map = {
        'Horizon': '#10b981',      # green
        'Environmental': '#3b82f6', # blue
        'Biological': '#f59e0b',    # amber
        'Cognitive': '#8b5cf6',     # violet
        'Financial': '#14b8a6',     # teal
        'Pending': '#ef4444',       # red
        'Social': '#ec4899',        # pink
        'Temporal': '#f97316',      # orange
        'Default': '#6b7280',       # gray
    }
    return _color_map.get(agent_name, _color_map['Default'])


def agent_header_svg(agent_name: str) -> str:
    """Generate an SVG icon for an agent panel header, keyed by agent name.

    Uses global .svg-icon formatting: 24x24px, stroke=currentColor,
    stroke-width=2.5, round caps/joins, fill=none.
    """
    # Distinct SVG path per agent name so each panel header is visually unique
    _svg_map = {
        'Horizon': '<circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>',
        'Environmental': '<path d="M5 14 L12 6 L19 14 V22 H5 V14" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/><rect x="7" y="15" width="3" height="3" fill="none" stroke="currentColor" stroke-width="2.5"/><rect x="14" y="15" width="3" height="3" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M11 17 V22 H13 V17" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>',
        'Biological': '<path d="M4 12 L6 12 Q7 4 8 12 L10 12" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
        'Cognitive': '<path d="M17 16a7 7 0 0 1-7 7H4a7 7 0 0 1-7-7c0-2 1-4 3-6a7 7 0 0 1 4-3 7 7 0 0 1 7-7h2a7 7 0 0 1 7 7c0 2-1 4-3 6a7 7 0 0 1-4 3z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M9 17v-2a4 4 0 0 0-4-4H4a4 4 0 0 1 4 4z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="12" cy="9" r="2" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
        'Financial': '<line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
        'Pending': '<path d="M5 12l4 4 7-7" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M12 2v20M2 12h20" stroke="currentColor" stroke-width="2.5" fill="none" opacity="0.3"/>',
        'Social': '<line x1="6" y1="12" x2="18" y2="12" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="6" cy="12" r="2.5" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="18" cy="12" r="2.5" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
        'Temporal': '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 3"/>',
        'Default': '<circle cx="12" cy="12" r="10"/><path d="M8 8l4 4 6-6"/>',
    }
    path = _svg_map.get(agent_name, _svg_map['Default'])
    return f'<svg class="svg-icon agent-header-icon" width="24" height="24" viewBox="0 0 24 24">{path}</svg>'


def mini_ring(pct: float, size: int = 44) -> str:
    """Small RAG-colored ring for side stats (Confidence / Time in Window)."""
    import math
    r = size * 0.37
    stroke_w = size * 0.16
    cx = cy = size / 2
    circumference = 2 * math.pi * r
    offset = circumference * (1 - pct / 100)
    color = p_color(pct / 100)
    _font_size = svg_ring_text_font_size(size, pct)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'style="display:block; margin:0 auto 4px auto;">'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke-width="{stroke_w}" fill="none" class="ring-bg"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{color}" stroke-width="{stroke_w}" fill="none"'
        f' stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy}" text-anchor="middle" dy="0.35em" font-family="Inter,sans-serif"'
        f' font-size="{_font_size}" font-weight="800" class="ring-text">{pct:.0f}%</text>'
        f'</svg>'
    )


def multi_ring(successes: int, partials: int, fails: int, size: int = 44) -> str:
    """Multi-colored donut ring (successes green, partials orange, fails red)
    based on the stats panel Entries donut format. Center text = total count."""
    import math
    r = size * 0.37
    stroke_w = size * 0.16
    cx = cy = size / 2
    total = successes + partials + fails
    svg_parts = [
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'style="display:block; margin:0 auto 4px auto;">'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke-width="{stroke_w}" fill="none" class="ring-bg"/>'
    ]
    start_angle = -90.0
    segments = [
        (successes, "#10b981"),
        (partials, "#f59e0b"),
        (fails, "#ef4444"),
    ]
    for count, color in segments:
        if total <= 0 or count <= 0:
            continue
        sweep = count / total * 360.0
        end_angle = start_angle + sweep
        large_arc = 1 if sweep > 180 else 0
        x1 = cx + r * math.cos(math.radians(start_angle))
        y1 = cy + r * math.sin(math.radians(start_angle))
        x2 = cx + r * math.cos(math.radians(end_angle))
        y2 = cy + r * math.sin(math.radians(end_angle))
        svg_parts.append(
            f'<path d="M {x1:.1f},{y1:.1f} A {r:.1f},{r:.1f} 0 {large_arc} 1 {x2:.1f},{y2:.1f}" '
            f'stroke="{color}" stroke-width="{stroke_w}" fill="none" stroke-linecap="round"/>'
        )
        start_angle = end_angle
    if not svg_parts or len(svg_parts) == 1:
        svg_parts.append(
            f'<path d="M {cx},{cy-r} A {r},{r} 0 0 1 {cx},{cy-r}" stroke="var(--svg-ring-bg)" '
            f'stroke-width="{stroke_w}" fill="none" stroke-linecap="round"/>'
        )
    _font_size = svg_ring_text_font_size(size, total)
    center_text = f'{total}' if total > 0 else '0'
    svg_parts.append(
        f'<text x="{cx}" y="{cy}" text-anchor="middle" dy="0.35em" font-family="Inter,sans-serif"'
        f' font-size="{_font_size}" font-weight="800" class="ring-text">{center_text}</text>'
    )
    svg_parts.append('</svg>')
    return "".join(svg_parts)


# ---------------------------------------------------------------------------
# Log entry rows for the verification panel below the forecast
# ---------------------------------------------------------------------------

def _html_escape(text: str) -> str:
    """Escape HTML special characters to prevent broken markup."""
    if text is None:
        return ""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def _safe_id(s: str) -> str:
    """Generate a safe HTML ID by replacing spaces and special characters."""
    return re.sub(r"[^\w\-]", "-", str(s))


def _log_entry_row(e: dict) -> str:
    """Render one div row for a vault log entry, for SVG-number verification."""
    file_path = e["file"]
    # Strip the "logs/" or "logs\" prefix for display, keep full path for hover tooltip
    display_file = file_path
    if file_path.startswith("logs/"):
        display_file = file_path[5:]
    elif file_path.startswith("logs\\"):
        display_file = file_path[5:]
    elif file_path.startswith("Logs/"):
        display_file = file_path[5:]
    elif file_path.startswith("Logs\\"):
        display_file = file_path[5:]
    return (
        f'<div class="log-entry-row">'
        f'<div class="log-entry-cell file" title="{_html_escape(file_path)}"><code>{_html_escape(display_file)}</code></div>'
        f'<div class="log-entry-cell datetime">{uk_datetime(e["datetime"])}</div>'
        f'<div class="log-entry-cell agent">{_html_escape(e["agent_name"])}</div>'
        f'<div class="log-entry-cell node">{_html_escape(e["agent_node"])}</div>'
        f'<div class="log-entry-cell status">{_html_escape(e["status"])}</div>'
        f'<div class="log-entry-cell friction">{_html_escape(e["friction"])}</div>'
        f'<div class="log-entry-cell event">{_html_escape(e["event"][:60])}{"…" if len(e["event"]) > 60 else ""}</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Log entry tree — group entries by Agent > Node with emojis
# ---------------------------------------------------------------------------

def compute_log_tree(entries: list[dict]) -> dict:
    """Group log entries into a nested agent → node → entries tree.

    Returns a dict keyed by agent name with:
        {
            "icon": emoji,
            "nodes": {
                "Node Name": {
                    "icon": emoji,
                    "entries": [entry_dict, ...]
                }
            }
        }
    """
    tree: dict = {}
    for e in entries:
        agent_name = e.get("agent_name", "Unknown")
        agent_node = e.get("agent_node", "Unclassified")

        agent_info = AGENT_CONFIG.get(agent_name, {})
        agent_icon = agent_info.get("icon", "📋")
        node_icon = NODE_EMOJI.get(agent_node, "📄")

        if agent_name not in tree:
            tree[agent_name] = {"icon": agent_icon, "nodes": {}}

        if agent_node not in tree[agent_name]["nodes"]:
            tree[agent_name]["nodes"][agent_node] = {"icon": node_icon, "entries": []}

        tree[agent_name]["nodes"][agent_node]["entries"].append(e)

    return tree


def _render_directory_tree_html(tree: dict[str, dict[str, list[str]]],
                                 agent_prefix: str,
                                 node_prefix: str,
                                 agent_toggle_fn: str,
                                 node_toggle_fn: str) -> str:
    """Render an agent > node directory tree as collapsible panels.

    tree: dict of agent_name -> dict of node_name -> list of HTML content chunks
    agent_prefix: prefix for agent element IDs (e.g. 'log-agent', 'fc-agent')
    node_prefix: prefix for node element IDs (e.g. 'log-node', 'fc-node')
    agent_toggle_fn: JS function name for agent toggle
    node_toggle_fn: JS function name for node toggle

    All panels use directory-tree arrow convention:
      Closed: ▶ (right = collapsed)
      Open:   ▲ (up   = expanded)
    """
    parts: list[str] = []
    for agent_name, nodes in sorted(tree.items()):
        agent_icon = AGENT_CONFIG.get(agent_name, {}).get("icon", "📋")
        agent_id = _safe_id(agent_name)
        total_series = sum(len(chunks) for chunks in nodes.values())

        parts.append(
            f'<div class="log-tree-agent" id="{agent_prefix}-{agent_id}">'
            f'<div class="log-tree-agent-header" onclick="{agent_toggle_fn}(this)">'
            f'<span class="log-tree-arrow" id="{agent_prefix}-arrow-{agent_id}"><svg width="14" height="14" viewBox="0 0 14 14"><line x1="3" y1="7" x2="11" y2="7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="7" y1="3" x2="7" y2="11" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg></span>'
            f'<span class="log-tree-agent-icon">{agent_icon}</span>'
            f'<span class="log-tree-agent-name">{_html_escape(agent_name)}</span>'
            f'<span class="log-tree-agent-count">{total_series}</span>'
            f'</div>'
            f'<div class="log-tree-agent-content" id="{agent_prefix}-content-{agent_id}" style="display:none;">'
        )

        for node_name, chunks_list in sorted(nodes.items()):
            node_icon = NODE_EMOJI.get(node_name, "")
            node_id = _safe_id(f"{agent_name}-{node_name}")
            parts.append(
                f'<div class="log-tree-node" id="{node_prefix}-{node_id}">'
                f'<div class="log-tree-node-header" onclick="{node_toggle_fn}(this)">'
                f'<span class="log-tree-arrow" id="{node_prefix}-arrow-{node_id}"><svg width="14" height="14" viewBox="0 0 14 14"><line x1="3" y1="7" x2="11" y2="7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="7" y1="3" x2="7" y2="11" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg></span>'
                f'<span class="log-tree-node-icon">{node_icon}</span>'
                f'<span class="log-tree-node-name">{_html_escape(node_name)}</span>'
                f'<span class="log-tree-node-count">{len(chunks_list)}</span>'
                f'</div>'
                f'<div class="log-tree-node-content" id="{node_prefix}-content-{node_id}" style="display:none;">'
            )
            for chunk in chunks_list:
                parts.append(chunk)
            parts.append('</div></div>')

        parts.append('</div></div>')

    return ''.join(parts)


def _log_tree_html(tree: dict) -> str:
    """Render the agent > node → entries tree as collapsible panels."""
    dir_tree: dict[str, dict[str, list[str]]] = {}
    for agent_name, agent_info in sorted(tree.items()):
        agent_icon = agent_info["icon"]
        nodes = agent_info["nodes"]
        dir_tree[agent_name] = {}
        for node_name, node_info in sorted(nodes.items()):
            node_entries = node_info["entries"]
            entry_rows = ''.join(_log_entry_row(e) for e in node_entries)
            chunk = (
                f'<div class="log-entry-table">'
                f'<div class="log-entry-row log-entry-header">'
                f'<div class="log-entry-cell file">File</div>'
                f'<div class="log-entry-cell datetime">Datetime</div>'
                f'<div class="log-entry-cell agent">Agent</div>'
                f'<div class="log-entry-cell node">Node</div>'
                f'<div class="log-entry-cell status">Status</div>'
                f'<div class="log-entry-cell friction">Friction</div>'
                f'<div class="log-entry-cell event">Event</div>'
                f'</div>'
                f'{entry_rows}'
                f'</div>'
            )
            dir_tree[agent_name][node_name] = [chunk]

    return _render_directory_tree_html(
        dir_tree,
        agent_prefix='log-agent',
        node_prefix='log-node',
        agent_toggle_fn='toggleLogAgent',
        node_toggle_fn='toggleLogNode',
    )


# ---------------------------------------------------------------------------
# Phase transition detection from vault log entries
# ---------------------------------------------------------------------------

def _load_phase_state() -> list[dict] | None:
    """Load cached phase transitions if computed within the weekly gate."""
    try:
        if not PHASE_STATE_FILE.exists():
            return None
        state = json.loads(PHASE_STATE_FILE.read_text(encoding="utf-8"))
        last_computed = datetime.fromisoformat(state["last_computed"])
        if datetime.now(ZoneInfo("Europe/London")) - last_computed < timedelta(days=PHASE_WEEKLY_GATE_DAYS):
            return state["transitions"]
    except Exception:
        pass
    return None


def _save_phase_state(transitions: list[dict]) -> None:
    """Save phase transitions with timestamp for weekly gating."""
    try:
        state = {
            "last_computed": datetime.now(ZoneInfo("Europe/London")).isoformat(),
            "transitions": transitions,
        }
        PHASE_STATE_FILE.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        print(f"  Warning: could not save phase transition state: {exc}")


def _assign_phase(dt: datetime, entry: dict) -> str:
    """Assign a phase name to an entry based on date and decompression markers.

    Date-based boundaries:
      - Phase 0: before March 2026
      - Phase 1: March 2026 to September 2026
      - Phase 2: September 2026 onwards
      - Post-Phase-2: after decompression detected (Temporal agent or
        decompression event)
    """
    event_lower = entry.get("event", "").lower()
    node_lower = entry.get("agent_node", "").lower()

    # Decompression (Temporal agent or decompression event) ends Phase 2
    is_decompression = (
        "temporal" in node_lower or
        "decompression" in event_lower
    )
    if is_decompression and dt >= PHASE_1_TO_2:
        return "Post-Phase-2"

    if dt < PHASE_0_TO_1:
        return "Phase 0"
    elif dt < PHASE_1_TO_2:
        return "Phase 1"
    else:
        return "Phase 2"


def compute_phase_transitions(entries: list[dict]) -> list[dict]:
    """Detect phase transitions from vault log entries.

    Uses date-based phase boundaries:
      - Phase 0: before March 2026
      - Phase 1: March 2026 to September 2026
      - Phase 2: September 2026 onwards
      - Post-Phase-2: after decompression detected (Temporal agent or
        decompression event)

    Scans all entries passed in (no date cutoff — caller is responsible for
    passing the full vault when needed).
    """
    # Sort entries by datetime
    sorted_entries = sorted(entries, key=lambda e: e["datetime"])

    transitions = []
    prev_phase = None
    for entry in sorted_entries:
        dt_val = entry.get("datetime", "")
        if isinstance(dt_val, str):
            try:
                dt_val = datetime.strptime(dt_val, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("Europe/London"))
            except Exception:
                continue

        phase = _assign_phase(dt_val, entry)

        if prev_phase is not None and phase != prev_phase:
            transitions.append({
                "date": entry.get("date", ""),
                "datetime": entry.get("datetime", ""),
                "from_phase": prev_phase,
                "to_phase": phase,
                "event": entry.get("event", ""),
                "agent_node": entry.get("agent_node", ""),
            })
        prev_phase = phase

    return transitions


def _phase_transition_row(t: dict) -> str:
    """Render one table row for a phase transition."""
    return (
        f"<tr>"
        f"<td>{uk_date(t['date'])}</td>"
        f"<td>{t['from_phase']}</td>"
        f"<td>{t['to_phase']}</td>"
        f"<td>{t['event'][:60]}{'…' if len(t['event']) > 60 else ''}</td>"
        f"<td>{t['agent_node']}</td>"
        f"</tr>"
    )


def build_html(entries: list[dict], phase_info: dict,
               goals: list[dict],
               goal_results: list[dict],
               now: datetime,
               forecast_html: str = "",
               transitions: list[dict] | None = None,
               build_timestamp: datetime | None = None) -> str:
    now_london = datetime.now(ZoneInfo("Europe/London"))

    # ---------------------------------------------------------------------------
    # London-time-scoped live stats
    # ---------------------------------------------------------------------------
    today_date = now_london.date()
    yesterday_date = today_date - timedelta(days=1)
    tomorrow_date = today_date + timedelta(days=1)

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

    # After 6 months of data, add the 1-year option only (2-4 years removed
    # to keep the top date panel compact).
    if entries:
        oldest_dt = min(e["datetime"] for e in entries)
        # oldest_dt is naive (from strptime); make it London-aware for subtraction
        oldest_dt = oldest_dt.replace(tzinfo=ZoneInfo("Europe/London"))
        days_old = (now_london - oldest_dt).days
        if days_old > 179:
            years = 1
            while years <= 1 and years * 365 <= days_old:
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

    # ---------------------------------------------------------------------------
    # Stat cards rendered server-side (mirroring JS renderLiveStats) so the
    # Success Rate panel is present on initial paint — no layout jump on
    # refresh. Agent panels below already render this way; stat cards now do too.
    # JS renderLiveStats() is kept for period switching only.
    # ---------------------------------------------------------------------------
    def p_color(p: float) -> str:
        """Mirror of JS pColor(p) — p is 0-1."""
        if p >= 0.75:
            return "#10b981"
        elif p >= 0.60:
            return "#84cc16"
        elif p >= 0.40:
            return "#f59e0b"
        return "#ef4444"

    def success_cls(r: float) -> str:
        """Mirror of JS successCls(r) — r is 0-100."""
        if r >= 90:
            return "stat-value-success"
        elif r >= 80:
            return "stat-value-warn"
        return "stat-value-danger"

    def friction_cls(f: float) -> str:
        """Mirror of JS frictionCls(f)."""
        if f > 2:
            return "stat-value-danger"
        elif f > 1:
            return "stat-value-warn"
        return "stat-value-success"

    def friction_color(f: float) -> str:
        """Return a hex color for friction value 1-5."""
        if f <= 2:
            return "#10b981"
        elif f <= 3:
            return "#f59e0b"
        return "#ef4444"

    def build_friction_svg(friction: float) -> str:
        """Build a server-side SVG ring gauge for friction 1-5.

        Maps friction 1→0% and 5→100% around the ring.
        Shows the friction value inside the ring.
        """
        size = 64
        r = 25
        stroke_w = 9
        cx = cy = size / 2
        circumference = 2 * 3.141592653589793 * r
        pct = (friction - 1) / 4 * 100
        offset = circumference * (1 - pct / 100)
        pc = friction_color(friction)
        _font_size = svg_ring_text_font_size(size, pct)
        return (
            f'<svg class="stat-ring-svg" viewBox="0 0 {size} {size}" '
            f'style="display:block;">'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke-width="{stroke_w}" '
            f'fill="none" class="ring-bg"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{pc}" '
            f'stroke-width="{stroke_w}" fill="none"'
            f' stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" '
            f'stroke-linecap="round"/>'
            f'<text x="{cx}" y="{cy}" text-anchor="middle" dy="0.35em" '
            f'font-family="Inter,sans-serif" font-size="{_font_size}" font-weight="800" '
            f'class="ring-text">{friction:.1f}</text>'
            f'</svg>'
        )

    def build_ring_svg(pct: float) -> str:
        """Mirror of JS ring SVG in renderLiveStats."""
        size = 64
        r = 25
        stroke_w = 9
        cx = cy = size / 2
        circumference = 2 * 3.141592653589793 * r
        offset = circumference * (1 - pct / 100)
        pc = p_color(pct / 100)
        _font_size = svg_ring_text_font_size(size, pct)
        return (
            f'<svg class="stat-ring-svg" viewBox="0 0 {size} {size}" '
            f'style="display:block;">'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke-width="{stroke_w}" '
            f'fill="none" class="ring-bg"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{pc}" '
            f'stroke-width="{stroke_w}" fill="none"'
            f' stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" '
            f'stroke-linecap="round"/>'
            f'<text x="{cx}" y="{cy}" text-anchor="middle" dy="0.35em" '
            f'font-family="Inter,sans-serif" font-size="{_font_size}" font-weight="800" '
            f'class="ring-text">{pct:.0f}%</text>'
            f'</svg>'
        )

    def build_entries_donut_svg(labels: list, values: list, colors: list) -> str:
        """Build a server-side SVG donut chart for agent entries distribution.

        No JS drawing required — fully rendered server-side so nothing
        pops in after page load and nothing causes layout jump on refresh.
        """
        size = 64
        r = 25
        stroke_w = 9
        cx = cy = size / 2

        total = sum(values) if values else 0
        if total == 0 or not values:
            return (
                f'<svg class="stat-ring-svg" viewBox="0 0 {size} {size}" '
                f'style="display:block;">'
                f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="var(--svg-ring-bg)" '
                f'stroke-width="{stroke_w}" fill="none"/>'
                f'</svg>'
            )

        parts = [
            f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="var(--svg-ring-bg)" '
            f'stroke-width="{stroke_w}" fill="none"/>'
        ]

        start_angle = 0
        for value, color in zip(values, colors):
            sweep_angle = value / total * 360
            if sweep_angle <= 0:
                continue
            end_angle = start_angle + sweep_angle
            large_arc = 1 if sweep_angle > 180 else 0

            x1 = cx + r * math.cos(math.radians(start_angle))
            y1 = cy + r * math.sin(math.radians(start_angle))
            x2 = cx + r * math.cos(math.radians(end_angle))
            y2 = cy + r * math.sin(math.radians(end_angle))

            parts.append(
                f'<path d="M {x1:.1f},{y1:.1f} A {r},{r} 0 {large_arc} 1 {x2:.1f},{y2:.1f}" '
                f'stroke="{color}" stroke-width="{stroke_w}" fill="none" stroke-linecap="round"/>'
            )
            start_angle = end_angle

        return (
            f'<svg class="stat-ring-svg" viewBox="0 0 {size} {size}" '
            f'style="display:block;">'
            f'{"".join(parts)}'
            f'</svg>'
        )

    # Build stat card HTML for the default (first) live period.
    _default_period = active_period_keys[0] if active_period_keys else "today"
    _d = live_stats_data[_default_period]
    _pct = _d["successRate"]
    _fc_next = None
    try:
        _arima = arima_forecasts.get("count", {})
        _fc_mean = _arima.get("forecast_mean")
        if _fc_mean:
            _fc_next = _fc_mean[0]
    except Exception:
        _fc_next = None

    def _fc_html(fc_next) -> str:
        if fc_next is not None:
            return (
                f'<div class="stat-forecast">'
                f'fc {round(fc_next)}</div>'
            )
        return ""

    _ring_svg = build_ring_svg(_pct)
    _success_class = success_cls(_pct)
    _friction_class = friction_cls(_d["avgFriction"])


    def _agent_dataset(counter: Counter):
        items = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
        labels = [a for a, v in items]
        values = [v for a, v in items]
        colors = [AGENT_CONFIG.get(a, {}).get('color', '#999') for a, v in items]
        return labels, values, colors

    entries_donut_svg: dict[str, str] = {}
    for key, _label, ents in period_defs:
        counter = Counter(e["agent_name"] for e in ents)
        labels, values, colors = _agent_dataset(counter)
        entries_donut_svg[key] = build_entries_donut_svg(labels, values, colors)
    counter_all = Counter(e["agent_name"] for e in entries)
    labels_all, values_all, colors_all = _agent_dataset(counter_all)
    entries_donut_svg["all"] = build_entries_donut_svg(labels_all, values_all, colors_all)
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
                    entries_donut_svg[_key] = build_entries_donut_svg(_labels, _values, _colors)
                _years += 1
    entries_donut_svg_json = json.dumps(entries_donut_svg)
    # Pre-render Entries donut SVG for the default period (server-side)
    _default_donut_svg = entries_donut_svg.get(_default_period, "")

    stat_cards_html = (
        f'<div class="stat-card stat-card--primary" data-stat-id="success_rate" onclick="toggleStatDetail(this)">'
        f'{_ring_svg}'
        f'<div class="stat-header-row"><svg class="svg-icon stat-label-icon" viewBox="0 0 24 24" width="24" height="24"><circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/></svg><h2 class="stat-label">Success</h2></div>{_fc_html(_fc_next)}'
        f'</div>'
        f'<div class="stat-detail" id="stat-detail-success_rate" style="display:none;">'
        f'<button class="stat-detail-close" onclick="closeStatDetail()">&times;</button>'
        f'<div class="stat-detail-body">Probability of meeting goal targets within the selected time window. Based on recent vault log history and ARIMA trend forecasts.</div>'
        f'</div>'
        f'<div class="stat-card stat-card--primary" data-stat-id="entries" onclick="toggleStatDetail(this); toggleLogChanges();">'
        f'<div class="stat-agent-donut" id="entries-donut" style="overflow:visible;position:relative;">'
        f'{_default_donut_svg}'
        f'<div class="donut-value">{_d["entries"]:,}</div>'
        f'</div>'
        f'<div class="stat-header-row"><svg class="svg-icon stat-label-icon" viewBox="0 0 24 24" width="24" height="24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M16 9H8"/></svg><h2 class="stat-label">Entries</h2></div>'
        f'</div>'
        f'<div class="stat-detail" id="stat-detail-entries" style="display:none;">'
        f'<button class="stat-detail-close" onclick="closeStatDetail()">&times;</button>'
        f'<div class="stat-detail-body">Total vault log entries recorded in the selected period. Compares against the same period in previous years where data is available.</div>'
        f'</div>'
        f'<div class="stat-card stat-card--primary" data-stat-id="avg_friction" onclick="toggleStatDetail(this)">'
        f'{build_friction_svg(_d["avgFriction"])}'
        f'<div class="stat-header-row"><svg class="svg-icon stat-label-icon" viewBox="0 0 24 24" width="24" height="24"><path d="M12 9v4M12 17h.01"/><circle cx="12" cy="12" r="9"/></svg><h2 class="stat-label">Friction</h2></div>'
        f'</div>'
        f'<div class="stat-detail" id="stat-detail-avg_friction" style="display:none;">'
        f'<button class="stat-detail-close" onclick="closeStatDetail()">&times;</button>'
        f'<div class="stat-detail-body">Average friction score (1–5 scale) across all entries in the selected period. Higher values indicate more operational difficulty.</div>'
        f'</div>'
    )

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
        pc = p_color(g["probability"])
        agent_display_name = g.get("agent_name") or g["parent_node"].split(":")[1].strip().split("\\")[0].strip("`")
        agent_style = AGENT_CONFIG.get(agent_display_name, {"color": "#999", "accent": "#4a9eff", "icon": "📋"})
        agent_icon = agent_style["icon"]
        # Agent chip color from RAG probability percentage, not agent fixed colour
        agent_color = p_color(g["probability"])

        ring = f"""
        <div class="prob-ring">
            <svg width="110" height="110" viewBox="0 0 110 110">
                <!-- Outer ring: Probability -->
                <circle class="ring-bg" cx="55" cy="55" r="45" stroke-width="8" fill="none"/>
                <circle class="ring-fill" cx="55" cy="55" r="45" stroke="{pc}" stroke-width="8" fill="none"
                    stroke-dasharray="283" stroke-dashoffset="{283 * (1 - pct/100):.2f}" stroke-linecap="round"/>
                <text x="55" y="55" text-anchor="middle" dy="0.35em" font-family="Inter, sans-serif" font-size="{svg_ring_text_font_size(110, pct)}"
                    font-weight="800" class="ring-text">{pct:.0f}%</text>
            </svg>
        </div>
        """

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
        <article class="goal-panel" data-goal-name="{g['name']}">
            <div class="agent-header-row" style="background:{agent_header_color(agent_display_name)}">{agent_header_svg(agent_display_name)}<span class="agent-header-text">{agent_display_name}</span><svg class="svg-icon agent-header-arrow" width="24" height="24" viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></svg></div>
            <button class="svg-btn agent-side-trigger" onclick="toggleGoalSidePanel('goal-{gi}', true)" style="position:absolute;right:8px;top:6px;"><svg class="svg-icon" viewBox="0 0 24 24" width="24" height="24"><circle cx="12" cy="12" r="8"/><line x1="12" y1="8" x2="12" y2="14"/><circle cx="12" cy="16" r="1"/></svg></button>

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
                        <div class="stat-label">Time</div>
                    </div>
                </div>
            </div>

            <!-- Stat summary — visible on right side of agent panel -->
            <div class="stat-summary">
                <div class="stat-item half confidence-item">
                    {mini_ring(g['recent_success_rate']*100)}
                    <div class="stat-label">30d Success</div>
                </div>
                <div class="stat-item half confidence-item">
                    {mini_ring(g['smoothed_success']*100)}
                    <div class="stat-label">Smoothed</div>
                </div>
                <div class="stat-item half confidence-item">
                    {multi_ring(g['successes'], g['partials'], g['fails'])}
                    <div class="stat-label">Entries</div>
                </div>
                <div class="stat-item half confidence-item">
                    {multi_ring(g['successes'], g['partials'], g['fails'])}
                    <div class="stat-label">Status</div>
                </div>
                <div class="stat-item goal-forecast-stat" data-goal-name="{g['name']}"></div>
            </div>

            <!-- Expanded content (stats) revealed on toggle — blanked out for now -->
            <div class="panel-body" id="goal-body-{gi}" style="display:none;"></div>

            <!-- Goal side panel overlay — opens from right, fills 1/3 of screen -->
            <div class="goal-side-panel-overlay" id="goal-side-overlay-{gi}" onclick="toggleGoalSidePanel('goal-{gi}', false)"></div>
            <div class="goal-side-panel" id="goal-side-panel-{gi}" style="display:none;">
                <button class="goal-side-close" onclick="toggleGoalSidePanel('goal-{gi}', false)">&times;</button>
                <div class="goal-side-meta">
                    <div class="meta-row"><strong>Node</strong> <span>{g['parent_node_display']}</span></div>
                    <div class="meta-row"><strong>Target Value</strong> <span>{g['target_value'] or '—'}</span></div>
                    <div class="meta-row"><strong>Status</strong> <span class="status-chip">{g['status'] or '—'}</span></div>
                    <div class="meta-row"><strong>Start</strong> <span>{uk_date(g['start_date'] or '') or '—'}</span></div>
                    <div class="meta-row"><strong>Target End</strong> <span>{uk_date(g['target_end_date'] or '') or '—'}</span></div>
                    <div class="meta-row"><strong>Recent High Friction (≥4)</strong> <span class="{'friction-high' if g['recent_high_friction']>0 else 'friction-low'}" style="font-weight:800;">{g['recent_high_friction']}</span></div>
                </div>
            </div>
        </article>
"""
        goal_panels += html



    # Log day filter — pre-render separate trees for yesterday, today, tomorrow
    # so the user can click between days client-side without a reload.
    log_day_specs = [
        ("yesterday", yesterday_date),
        ("today", today_date),
        ("tomorrow", tomorrow_date),
    ]
    log_day_trees = {}
    log_day_html = {}
    for day_key, day_date in log_day_specs:
        day_entries = entries_on_date(entries, day_date)
        log_day_trees[day_key] = compute_log_tree(day_entries)
        log_day_html[day_key] = _log_tree_html(log_day_trees[day_key])

    # Pre-render agent distribution donuts as server-side SVG for every live
    # period — no JS drawing, nothing pops in after page load.

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<link rel="manifest" href="manifest.json">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<title>7Agent Darren</title>
<link rel="icon" type="image/png" href="media/logo.png">
<link rel="shortcut icon" href="media/favicon.ico">
<link rel="apple-touch-icon" href="media/apple-touch-icon.png">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=optional');

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
        --bg: #1a1a1a;
        --card: #252525;
        --text: #e8e8e8;
        --muted: #999;
        --accent: #4a9eff;
        --accent-dark: #1d4ed8;
        --accent-light: #cce8ff;
        --success: #34d399;
        --warning: #fbbf24;
        --danger: #f87171;
        --border: #3a3a3a;
        --hover-bg: #2d2d2d;
        --shadow: 0 4px 20px rgba(0,0,0,0.45);
        --shadow-hover: 0 12px 40px rgba(0,0,0,0.55);
        --svg-text: #e8e8e8;
        --svg-ring-bg: #3a3a3a;
    }}

    /* Light theme — shaded down 15% for softer contrast */
    [data-theme="light"] {{
        --bg: #d3d3d2;
        --card: #dcdcdc;
        --text: #2c3540;
        --muted: #686e79;
        --accent: #0f766e;
        --accent-dark: #05504d;
        --accent-light: #ccf0ec;
        --border: #bbbfc0;
        --hover-bg: #d0d0d0;
        --shadow: 0 4px 20px rgba(0,0,0,0.08);
        --shadow-hover: 0 12px 40px rgba(0,0,0,0.12);
        --svg-text: #2c3540;
        --svg-ring-bg: #bbbfc0;
    }}

    /* Match agent panel background on light theme */
    [data-theme="light"] .stat-card {{
        background: var(--card);
    }}
    @keyframes spin {{
        from {{ transform: rotate(0deg); }}
        to {{ transform: rotate(360deg); }}
    }}
    html {{ scroll-behavior: smooth; }}
    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: var(--bg);
        color: var(--text);
        padding: 0;
        line-height: 1.6;
        min-height: 100vh;
    }}

    .container {{ max-width: 1350px; margin: 0 auto; padding: 64px 24px 32px; }}

    /* Header with logo */
    /* Fixed top navigation bar — logo + title at start, date/time + refresh, stays visible while scrolling */
    .top-nav {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 70;
        background: var(--card);
        border-bottom: 1px solid var(--border);
        padding: 8px 15px 8px 5px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: var(--shadow);
        box-sizing: border-box;
    }}
    .nav-brand {{
        display: flex;
        align-items: center;
        gap: 6px;
        flex-shrink: 0;
    }}
    .nav-right {{
        display: flex;
        align-items: center;
        gap: 8px;
        flex-shrink: 0;
    }}
    .nav-title {{
        display: flex;
        flex-direction: column;
        width: fit-content;
    }}
    .nav-title-main {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.92rem; font-weight: 800; color: var(--text); white-space: nowrap; line-height: 1; margin: 0; letter-spacing: 0.06em; }}
    .header-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--accent-dark);
        border-radius: 6px;
        padding: 0.05em 0.36em 0.22em 0.36em;
        font-size: inherit;
        line-height: 1.1;
        vertical-align: middle;
        text-align: center;
        white-space: nowrap;
        cursor: pointer;
        transition: all 0.2s;
    }}
    .header-badge:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        border-color: var(--accent);
    }}
    .nav-title-main span {{ color: var(--accent); }}
    .nav-title-sub {{ font-size: 0.8rem; color: var(--muted); font-weight: 600; white-space: nowrap; line-height: 1; width: 100%; overflow: hidden; text-overflow: ellipsis; }}
    .nav-theme {{
        cursor: pointer;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 6px;
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--muted);
        transition: all 0.2s;
    }}
    .nav-theme:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        border-color: var(--accent);
    }}
    .nav-theme svg {{
        width: 18px;
        height: 18px;
        display: block;
    }}
    .nav-refresh {{
        cursor: pointer;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 6px;
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--muted);
        transition: all 0.2s;
    }}
    .nav-refresh:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        border-color: var(--accent);
    }}
    .nav-refresh:hover .refresh-icon,
    .nav-refresh:active .refresh-icon {{
        animation: spin 1.2s linear infinite;
    }}
    .nav-refresh svg {{
        width: 24px;
        height: 24px;
        display: block;
    }}
    .emoji-char {{ display: none; }}
    .pwa-install-btn {{
        position: fixed;
        bottom: 24px;
        right: 24px;
        z-index: 1000;
        display: none;
        align-items: center;
        gap: 8px;
        padding: 10px 16px;
        background: #1a1a1a;
        color: #fff;
        border: 1px solid #3a3a3a;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        backdrop-filter: blur(4px);
    }}
    .pwa-install-btn:hover {{
        background: #252525;
        border-color: #4a9eff;
    }}
    .pwa-install-btn.show {{
        display: inline-flex;
    }}
    .regen-btn {{
        background: var(--card);
        border: 1px solid var(--border);
        color: var(--muted);
        border-radius: 8px;
        width: auto;
        min-width: 32px;
        height: 32px;
        font-size: 0.8rem;
        padding: 0 8px;
        cursor: pointer;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-left: 8px;
        transition: all 0.2s;
        white-space: nowrap;
    }}
    .regen-btn:hover {{
        border-color: var(--accent);
        color: var(--accent);
        background: var(--bg);
    }}
    .regen-btn:disabled {{
        opacity: 0.5;
        cursor: not-allowed;
        color: #666;
    }}
    .regen-btn.cooldown {{
        color: #f59e0b;
        border-color: #f59e0b;
    }}
    .regen-text {{
        display: inline;
    }}
    @media (max-width: 767px) {{
        .regen-text {{
            display: none;
        }}
    }}
    .pwa-ios-banner {{
        position: fixed;
        bottom: 24px;
        right: 24px;
        left: 24px;
        z-index: 1000;
        display: none;
        align-items: center;
        gap: 10px;
        padding: 12px 16px;
        background: #1a1a1a;
        color: #fff;
        border: 1px solid #3a3a3a;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        backdrop-filter: blur(4px);
        line-height: 1.3;
    }}
    .pwa-ios-banner.show {{
        display: flex;
    }}
    .pwa-ios-banner .ios-icon {{
        font-size: 1.2rem;
        flex-shrink: 0;
    }}
    /* Reload icon active state — spins like Firefox reload button during reload */
    .nav-refresh.refreshing .refresh-icon {{
        animation: spin 1.2s linear infinite;
    }}
    @media (max-width: 640px){{
        .top-nav {{ padding: 6px 9px; }}
        .nav-title-main {{ font-size: 0.8rem; }}
        .logo-img {{ width: 32px; height: 32px; border-radius: 10px; }}
        .build-tz {{ font-size: 0.58rem; }}
    }}
    .logo-wrap {{
        position: relative;
        display: inline-flex;
        align-items: center;
        gap: 0;
    }}
    .logo-img {{
        width: 40px;
        height: 40px;
        border-radius: 50%;
        box-shadow: none;
        transition: opacity 0.2s ease;
        display: block;
        margin-top: 1px;
    }}
    .logo-wrap:hover .logo-img {{ opacity: 0; }}
    .logo-wrap:active .logo-img {{ opacity: 0; }}
    .btn-refresh {{
        margin-left: 14px;
        background: var(--card);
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
    .btn-refresh:hover {{ background: var(--card); color: var(--text); border-color: var(--accent); }}
    .btn-refresh:active {{ transform: scale(0.95); }}
    .btn-refresh.refreshing {{ background: #4a9eff; color: var(--text); border-color: #4a9eff; }}
    .phase-badge {{
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 600;
        max-width: fit-content;
        display: inline-flex;
    }}
    .phase-2 {{ background: #78350f; color: #fcd34d; border: 1px solid #d97706; }}

    /* Stats grid — min-height prevents layout jump when renderLiveStats() clears
       and rebuilds cards on refresh */
    .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 5px; margin-bottom: 13px; min-height: 88px; }}

    /* SVG theme-aware colors — presentation attributes are overridden by CSS */
    .ring-bg {{ stroke: var(--svg-ring-bg); }}
    .ring-text {{ fill: var(--svg-text); }}
    /* Staggered pop-in for stat cards and agent panels on dynamic refresh */
    @keyframes stat-refresh-in {{
        from {{ transform: scale(0.95); opacity: 0; }}
        to {{ transform: scale(1); opacity: 1; }}
    }}
    .stat-card.refresh-in, .goal-panel.refresh-in {{
        animation: stat-refresh-in 0.4s ease-out both;
    }}
    .stat-card {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 8px 20px;
        box-shadow: var(--shadow);
        min-height: 88px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
    }}
    /* All stat panels same size as Success Rate — compact for small panel height */
    .stat-card--primary {{
        padding: 9px 20px 9px 62px;
        text-align: center;
        height: 118px;
        overflow: hidden;
        position: relative;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }}
    /* Stat ring SVG fills the full panel height (scales via viewBox) */
    .stat-ring-svg {{
        width: 100%;
        height: 100%;
        display: block;
    }}
    /* Distinct background tint per stat panel */
    .stat-card--primary[data-stat-id="success_rate"] {{
        background: linear-gradient(135deg, var(--card) 0%, rgba(16, 185, 129, 0.10) 100%);
        border-left: 4px solid #10b981;
    }}
    .stat-card--primary[data-stat-id="entries"] {{
        background: linear-gradient(135deg, var(--card) 0%, rgba(59, 130, 246, 0.10) 100%);
        border-left: 4px solid #3b82f6;
    }}
    .stat-card--primary[data-stat-id="avg_friction"] {{
        background: linear-gradient(135deg, var(--card) 0%, rgba(245, 158, 11, 0.10) 100%);
        border-left: 4px solid #f59e0b;
    }}
    .stat-forecast {{
        position: absolute;
        bottom: 6px;
        right: 6px;
        font-size: 0.55rem;
        color: var(--muted);
        /* float inside panel, no box/padding so the ring can be bigger */
        pointer-events: none;
        white-space: nowrap;
        z-index: 2;
        max-width: 40%;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .stat-card--primary .stat-value {{
        font-size: 1.2rem;
    }}
    .stat-agent-donut {{
        overflow: visible;
        width: 100%;
        margin: 0 auto 0 auto !important;
        position: relative;
        height: 100%;
    }}
    .stat-agent-donut svg {{
        width: 100%;
        height: 100%;
        display: block;
        margin: 0 auto 0 auto;
    }}
    .donut-value {{
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        font-size: clamp(0.8rem, 1.5vw, 1.2rem);
        font-weight: 800;
        color: var(--text);
        pointer-events: none;
        line-height: 1;
    }}
    .stat-card:hover {{
        background: var(--hover-bg);
        cursor: pointer;
    }}
    .stat-card.expanded {{
        background: var(--hover-bg);
        cursor: pointer;
    }}
    .stat-header-row {{
        position: absolute;
        left: 6px;
        top: 50%;
        transform: translateY(-50%);
        writing-mode: vertical-rl;
        text-orientation: mixed;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 3px;
        padding: 2px 6px;
        margin: 0;
        z-index: 3;
        border-radius: 0 4px 4px 0;
        font-size: 0.65rem;
        max-height: 85%;
        overflow: hidden;
        min-width: 44px;
    }}
    .stat-header-row .stat-label-icon {{
        margin: 0;
        color: #ffffff;
        width: 20px;
        height: 20px;
    }}
    .stat-header-row .stat-label {{
        color: #ffffff;
        font-weight: 800;
        margin: 0;
    }}
    /* Style line (colored border) after the svg icon + label — filled with stat colour */
    .stat-card--primary[data-stat-id="success_rate"] .stat-header-row {{
        background: #10b981;
        border-right: 3px solid #10b981;
    }}
    .stat-card--primary[data-stat-id="entries"] .stat-header-row {{
        background: #3b82f6;
        border-right: 3px solid #3b82f6;
    }}
    .stat-card--primary[data-stat-id="avg_friction"] .stat-header-row {{
        background: #f59e0b;
        border-right: 3px solid #f59e0b;
    }}
    /* Stat detail popup overlay */
    .stat-detail {{
        position: fixed;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 420px;
        max-width: 90vw;
        max-height: 80vh;
        overflow-y: auto;
        padding: 20px 24px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 16px;
        box-shadow: var(--shadow-hover);
        font-size: 0.85rem;
        color: var(--text);
        line-height: 1.5;
        z-index: 100;
        display: none;
    }}
    .stat-detail-body {{
        margin: 0 0 12px 0;
    }}
    .stat-detail-close {{
        position: absolute;
        top: 10px;
        right: 12px;
        cursor: pointer;
        font-size: 1.2rem;
        color: var(--muted);
        line-height: 1;
        background: none;
        border: none;
        padding: 4px;
    }}
    .stat-detail-close:hover {{
        color: var(--accent);
    }}
    .stat-detail-overlay {{
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background: rgba(0,0,0,0.35);
        backdrop-filter: blur(2px);
        z-index: 90;
        display: none;
    }}
    .stat-detail-body {{
        margin: 0;
    }}
    /* Goal side panel — opens from right, fills 1/3 of screen */
    .goal-side-panel-overlay {{
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background: rgba(0,0,0,0.35);
        backdrop-filter: blur(2px);
        z-index: 100;
        display: none;
    }}
    .goal-side-panel {{
        position: fixed;
        top: 0; right: 0;
        width: 33vw;
        max-width: 420px;
        height: 100%;
        background: var(--card);
        border-left: 1px solid var(--border);
        box-shadow: var(--shadow-hover);
        z-index: 110;
        display: none;
        overflow-y: auto;
        padding: 16px;
        font-size: 0.85rem;
        color: var(--text);
    }}
    .goal-side-close {{
        position: absolute;
        top: 12px; right: 16px;
        cursor: pointer;
        font-size: 1.2rem;
        color: var(--muted);
        background: none;
        border: none;
        padding: 4px;
        line-height: 1;
    }}
    .goal-side-close:hover {{ color: var(--accent); }}
    .goal-side-meta {{ margin-top: 40px; }}
    .goal-side-meta .meta-row {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 10px; overflow-wrap: break-word; }}
    .goal-side-meta .meta-row strong {{ color: var(--text); }}
    .stat-forecast {{
        position: absolute;
        bottom: 6px;
        right: 6px;
        font-size: 0.55rem;
        color: var(--muted);
        /* float inside panel, no box/padding so the ring can be bigger */
        pointer-events: none;
        white-space: nowrap;
        z-index: 2;
        max-width: 40%;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .stat-value.danger {{ color: var(--danger); }}
    .stat-value.success {{ color: var(--success); }}
    .stat-value.warn {{ color: var(--warning); }}
    .stat-value.accent {{ color: var(--accent); }}

    /* Sections */
    .section {{ margin: 0; }}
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

    .agents-label {{
        font-size: 1.06rem;
        font-weight: 700;
        color: var(--muted);
        letter-spacing: 0.05em;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 8px;
    }}
    .agents-label .view-group {{
        margin-left: auto;
    }}
    .agents-label .agents-title {{
        text-align: left;
    }}
    .agents-label .agents-icon {{
        width: 24px;
        height: 24px;
        display: block;
        fill: none;
        stroke: currentColor;
        stroke-width: 2.5;
        stroke-linecap: round;
        stroke-linejoin: round;
    }}
    .agents-icon-link {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 6px;
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--muted);
        cursor: pointer;
        transition: all 0.2s;
        text-decoration: none;
    }}
    .agents-icon-link:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        border-color: var(--accent);
    }}
    .sort-btn {{
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--accent);
        border-radius: 6px;
        width: 28px;
        height: 28px;
        font-size: 1rem;
        cursor: pointer;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
        white-space: nowrap;
    }}
    .sort-btn:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        filter: brightness(0.75);
        border-color: var(--accent);
    }}
    .sort-btn.active {{
        background: rgba(29, 78, 216, 0.15);
        color: var(--accent-dark);
        border-color: var(--accent-dark);
    }}
    .view-btn {{
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--muted);
        border-radius: 6px;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
        white-space: nowrap;
        padding: 0;
        cursor: pointer;
    }}
    .view-btn:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        filter: brightness(0.75);
        border-color: var(--accent);
    }}
    .view-btn.active {{
        background: rgba(29, 78, 216, 0.15);
        color: var(--accent-dark);
        border-color: var(--accent-dark);
    }}
    .sort-group {{
        display: inline-flex;
        gap: 4px;
    }}
    .view-group {{
        display: inline-flex;
        gap: 4px;
    }}
    .agents-group-divider {{
        width: 1px;
        height: 20px;
        background: var(--border);
        margin: 0 8px;
        align-self: center;
    }}

    /* Unified SVG icon styling - applied to all button-like icons */
    .svg-icon {{
        width: 24px;
        height: 24px;
        display: block;
        fill: none;
        stroke: currentColor;
        stroke-width: 2.5;
        stroke-linecap: round;
        stroke-linejoin: round;
    }}

    /* Unified SVG button wrapper - applied to nav-refresh, view-btn, sort-btn, etc. */
    .svg-btn {{
        width: 28px;
        height: 28px;
        border-radius: 6px;
        background: var(--bg);
        border: 1px solid var(--border);
        color: var(--muted);
        cursor: pointer;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
        text-decoration: none;
    }}
    .svg-btn:hover {{
        background: var(--hover-bg);
        color: var(--accent);
        border-color: var(--accent);
    }}
    .svg-btn.active {{
        background: rgba(29, 78, 216, 0.15);
        color: var(--accent-dark);
        border-color: var(--accent-dark);
    }}

    /* Goal panels grid */
    .goals-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 10px; visibility: hidden; }}
    .goals-grid.view-medium {{ grid-template-columns: repeat(auto-fill, minmax(264px, 1fr)); gap: 8px; }}
    .goal-panel.view-medium {{ padding: 28px 10px 13px 10px; }}
    .goal-panel.view-medium .prob-ring svg {{ width: 110px !important; height: 110px !important; }}
    .goal-panel.view-medium .prob-ring .ring-text {{ font-size: 25px !important; }}
    .goal-panel.view-medium .stat-value {{ font-size: 1.2rem !important; }}
    .goal-panel.view-medium .stat-label {{ font-size: 0.56rem !important; }}
    .goal-panel.view-medium .side-stats .stat-item.half .stat-value {{ font-size: 0.75rem !important; }}
    .goal-panel.view-medium .side-stats .stat-item.half .stat-label {{ font-size: 0.5rem !important; }}
    .goal-panel.view-medium .panel-body {{ padding: 8px; }}
    .goals-grid.view-list {{ grid-template-columns: repeat(2, 1fr); gap: 6px; }}
    .goal-panel.view-list {{
        display: flex;
        flex-direction: column;
        gap: 10px;
        padding: 6px 12px;
    }}
    .goal-panel.view-list .panel-header {{
        width: 100%;
        margin-bottom: 10px;
    }}
    .goal-panel.view-list .ring-strip {{
        flex-direction: row;
        gap: 10px;
        padding: 8px 0;
    }}
    .goal-panel.view-list .ring-side {{ width: auto; }}
    .goal-panel.view-list .side-stats {{
        flex-direction: row;
        gap: 12px;
        align-items: center;
        font-size: 0.7rem;
    }}
    .goal-panel.view-list .side-stats .stat-item.half {{
        width: auto;
        text-align: center;
    }}
    .goal-panel.view-list .prob-ring svg {{ width: 50px !important; height: 50px !important; }}
    .goal-panel.view-list .prob-ring .ring-text {{ font-size: 12px !important; }}
    .goal-panel.view-list .ring-label {{ display: none; }}
    .goal-panel.view-list .panel-body {{ padding: 6px 12px; }}
    .goal-panel {{
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 30px 13px 16px 13px;
        background: var(--card);
        box-shadow: var(--shadow);
        position: relative;
        max-width: 100%;
        overflow: hidden;
        color: var(--text);
    }}
    .goal-panel:hover {{ background: var(--card); box-shadow: var(--shadow); cursor: default; }}
    /* Goal panels use plain white background — no RAG gradient on agent name panels */

    .panel-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 16px;
        margin-bottom: 16px;
        background: var(--card);
        border-bottom: 1px solid var(--border);
        border-radius: 12px 12px 0 0;
    }}
    .agent-label {{
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 1rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: var(--text);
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
        background: var(--card);
        color: var(--muted);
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
    .ring-label {{ font-size: 0.68rem; color: var(--muted); margin-top: 6px; font-weight: 700; letter-spacing: 0.05em; text-align: center; }}
    /* Agent panel header row — stat-panel style across the top of each agent panel */
    .agent-header-row {{
        position: absolute;
        top: 0;
        left: 0;
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        border-radius: 0 0 8px 0;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        z-index: 4;
    }}
    .agent-header-row .agent-header-icon {{
        margin: 0;
        color: #ffffff;
        width: 20px;
        height: 20px;
    }}
    .agent-header-row .agent-header-text {{
        color: #ffffff;
        margin: 0;
    }}
    .agent-header-row .agent-header-arrow {{
        margin-left: auto;
        color: #ffffff;
        width: 24px;
        height: 24px;
        stroke-width: 2.5;
        transition: transform 0.2s ease;
        flex-shrink: 0;
    }}
    .agent-header-row .agent-header-arrow.open {{
        transform: rotate(180deg);
    }}
    /* Thin line extending from the end of the agent header to the right edge of the panel.
       Kept vertically centred with the header; clipped by .goal-panel's overflow: hidden. */
    .agent-header-row::after {{
        content: "";
        position: absolute;
        left: 100%;
        top: 50%;
        transform: translateY(-50%);
        width: 3000px;
        height: 1px;
        background: rgba(255, 255, 255, 0.30);
        z-index: 1;
    }}
    /* Keep the side-trigger button on top of the header/line so it stays clickable. */
    .agent-side-trigger {{
        z-index: 6;
    }}
    .side-stats {{ display: flex; flex-direction: column; gap: 8px; flex-shrink: 0; }}
    .side-stats .stat-item.half {{ width: 56px; text-align: center; }}
    .side-stats .stat-item.half .stat-value {{ font-size: 0.95rem; }}
    .side-stats .stat-item.half .stat-label {{ font-size: 0.58rem; line-height: 1.15; }}
    .mini-ring {{ display: flex; align-items: center; justify-content: center; }}
    .mini-ring svg {{ margin: 0 auto 4px auto; }}
    .mini-ring circle {{ transition: none; }}
    .prob-ring {{ text-align: center; }}
    .ring-bg {{ transition: stroke 0.3s ease; }}
    .ring-fill {{ transition: none; }}
    .stat-item {{ text-align: center; }}
    .stat-value {{ font-size: 1.2rem; font-weight: 800; color: var(--text); }}
    .stat-label {{ font-size: 0.7rem; color: var(--muted); font-weight: 600; margin-top: 4px; }}
    /* Stat summary row — visible on right side of agent panel */
    .stat-summary {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: center;
        margin: 10px 0 0 0;
    }}
    .stat-summary .stat-item {{
        min-width: 70px;
        text-align: center;
    }}
    .stat-summary .stat-value {{
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: 2px;
    }}
    .stat-summary .stat-label {{
        font-size: 0.55rem;
        font-weight: 600;
        color: var(--muted);
    }}
    /* Prevent layout jump on auto-refresh: goal-forecast-stat is empty in
       server HTML and filled by JS after render. Reserve space so panels
       don't grow when forecast content is added. */
    .stat-item.goal-forecast-stat {{
        min-height: 56px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
    }}
    /* Maintain scroll position when content shifts on reload */
    body {{
        overflow-anchor: auto;
    }}
    /* Isolate layout shifts to individual panels */
    .stat-card, .goal-panel {{
        contain: layout;
    }}

    /* Tables */
    .table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; overflow: hidden; box-shadow: var(--shadow); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{
        background: var(--bg);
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
    tr:hover {{ background: var(--bg); }}

    .rank-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: var(--card);
        font-size: 0.75rem;
        font-weight: 700;
        color: var(--muted);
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
        background: var(--bg);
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
        color: var(--text);
        box-shadow: 0 2px 6px rgba(0,0,0,0.6);
    }}
    .range-btn:hover:not(.active) {{
        background: var(--card);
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
        background: var(--card);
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
        background: var(--card);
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
        background: var(--bg);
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
        background: var(--card);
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
        background: var(--card);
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
        background: var(--card);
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
        background: var(--card);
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
    .footer code {{ background: var(--card); padding: 2px 6px; border-radius: 4px; color: var(--accent); }}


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
        background: var(--card);
        box-shadow: var(--shadow);
        overflow: hidden;
        margin: 8px 0;
    }}
    .chart-toggle {{
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 10px 14px;
        cursor: pointer;
        background: var(--bg);
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .chart-toggle:hover {{
        background: var(--card);
    }}
    .chart-icon {{
        font-size: clamp(16px, 5vw, 24px);
        line-height: 1;
        display: inline-flex;
        align-items: center;
        vertical-align: middle;
    }}
    .forecast-icon {{
        font-size: clamp(16px, 5vw, 24px);
        line-height: 1;
        display: inline-flex;
        align-items: center;
        vertical-align: middle;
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
        padding: 8px 8px 8px 4px;
        border-top: 1px solid var(--border);
        background: var(--card);
        overflow-x: auto;
        max-width: 100%;
    }}
    .chart-content table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem;
        table-layout: fixed;
        border: 1px solid var(--border);
    }}
    .chart-content th {{
        background: var(--bg);
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 6px 10px;
        text-align: left;
        font-weight: 600;
        border: 1px solid var(--border);
    }}
    .chart-content td {{
        padding: 6px 10px;
        border: 1px solid var(--border);
        font-size: 0.8rem;
        white-space: normal;
        overflow-wrap: break-word;
    }}
    .chart-content tr:hover {{
        background: var(--bg);
    }}
    .chart-content code {{
        font-size: 0.72rem;
        background: var(--bg);
        padding: 1px 4px;
        border-radius: 3px;
        color: var(--accent);
    }}
    .log-entry-table {{
        display: flex;
        flex-direction: column;
        gap: 2px;
        font-size: 0.78rem;
        width: 100%;
    }}
    .log-entry-row {{
        display: flex;
        flex-wrap: nowrap;
        align-items: center;
        gap: 6px;
        padding: 4px 6px;
        border-bottom: 1px solid var(--border);
    }}
    .log-entry-row.log-entry-header {{
        background: var(--bg);
        font-weight: 600;
        color: var(--muted);
        text-transform: uppercase;
        font-size: 0.68rem;
        letter-spacing: 0.03em;
        border-bottom: 2px solid var(--border);
    }}
    .log-entry-cell {{
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        min-width: 0;
    }}
    .log-entry-cell.file {{ width: 10%; }}
    .log-entry-cell.datetime {{ width: 14%; }}
    .log-entry-cell.agent {{ width: 14%; }}
    .log-entry-cell.node {{ width: 14%; }}
    .log-entry-cell.status {{ width: 10%; }}
    .log-entry-cell.friction {{ width: 8%; }}
    .log-entry-cell.event {{ width: 30%; overflow-wrap: break-word; white-space: normal; }}
    .log-entry-cell file code,
    .log-entry-cell.file code {{
        font-size: 0.68rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .change-added {{
        color: var(--success);
        font-weight: 800;
    }}
    .change-removed {{
        color: var(--danger);
        font-weight: 800;
    }}
    .change-modified {{
        color: var(--warning);
        font-weight: 800;
    }}

    .build-tz {{
        font-weight: 500;
        color: var(--accent);
        margin-left: 6px;
    }}

    /* Forecast panel — same card style */
    .forecast-section {{
        border: 1px solid var(--border);
        border-radius: 16px;
        background: var(--card);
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
        background: var(--bg);
        border-bottom: 1px solid var(--border);
        transition: background 0.2s;
    }}
    .forecast-toggle:hover {{
        background: var(--card);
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
        background: var(--card);
    }}
    .forecast-content h1 {{
        color: var(--text);
        margin: 0 0 0.5rem 0;
        font-size: 1.25rem;
    }}
    .forecast-content .note {{
        color: var(--muted);
        font-size: 0.85rem;
        margin-top: 1rem;
    }}
    .forecast-content .forecast-series {{
        background: var(--card);
        border: 1px solid #3a3a3a;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }}
    .forecast-content h3 {{
        color: var(--muted);
        margin-top: 0;
        font-size: 1.1rem;
    }}
    .forecast-content .forecast-meta {{
        color: var(--muted);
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
        border: 1px solid #3a3a3a;
        border-radius: 12px;
        background: var(--card);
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
        background: var(--bg);
        border-bottom: 1px solid #3a3a3a;
        transition: background 0.2s;
    }}
    .forecast-sub-toggle:hover {{
        background: var(--card);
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
        border-top: 1px solid #3a3a3a;
        background: var(--card);
    }}
    .forecast-meta-centered {{
        text-align: center;
        margin: 0 0 12px 0;
        color: var(--muted);
        font-size: 0.8rem;
    }}

    /* Agent forecast list (per-agent 7-day entry projection) */
    .agent-forecast {{
        border: 1px solid #3a3a3a;
        border-radius: 10px;
        padding: 12px 16px;
        background: var(--bg);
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
        border-bottom: 1px solid #3a3a3a;
    }}
    .agent-forecast-row:last-child {{ border-bottom: none; }}
    .agent-forecast-agent {{ color: var(--muted); }}
    .agent-forecast-value {{ font-weight: 800; color: var(--text); }}
    .agent-forecast-sub {{ color: var(--muted); font-size: 0.75rem; }}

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
            padding: 12px;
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
        .stat-card {{ padding: 8px 20px 8px 52px; }}
        /* Reduce top/bottom padding on Success Rate / Entries panels on mobile */
        .stat-card--primary {{ padding: 2px 16px 2px 52px; }}
        .stat-value {{ font-size: 1.2rem; }}
        .charts-grid {{ grid-template-columns: 1fr; }}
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
    /* Message icon — sits in the top nav bar, right before the theme toggle */
    .msg-btn {{
        position: relative;
        width: 33px;
        height: 33px;
        border-radius: 8px;
        background: rgba(16, 185, 129, 0.1);
        color: #10b981;
        border: none;
        font-size: 16.5px;
        line-height: 1;
        cursor: pointer;
        opacity: 1;
        visibility: visible;
        transition: background 0.2s ease, color 0.2s ease;
        box-shadow: none;
        z-index: 10;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }}
    .msg-btn:hover {{
        background: rgba(16, 185, 129, 0.2);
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
    /* Messages hover panel — modern Gmail-style notification center */
    .msg-panel {{
        position: absolute;
        top: 100%;
        right: 0;
        margin-top: 8px;
        width: 320px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        box-shadow: var(--shadow-hover);
        z-index: 60;
        display: none;
        flex-direction: column;
        overflow: hidden;
    }}
    .msg-btn:hover .msg-panel {{
        display: flex;
    }}
    .msg-panel-header {{
        padding: 14px 16px;
        border-bottom: 1px solid var(--border);
        background: var(--bg);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}
    .msg-panel-title {{
        font-weight: 800;
        color: var(--text);
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .msg-panel-count {{
        font-size: 0.68rem;
        padding: 2px 8px;
        border-radius: 10px;
        background: var(--accent);
        color: #fff;
        font-weight: 700;
    }}
    .msg-list {{
        max-height: 260px;
        overflow-y: auto;
    }}
    .msg-item {{
        padding: 12px 16px;
        border-bottom: 1px solid var(--border);
        display: flex;
        align-items: center;
        gap: 12px;
        cursor: pointer;
        transition: background 0.15s;
    }}
    .msg-item:hover {{
        background: var(--hover-bg);
    }}
    .msg-item:last-child {{
        border-bottom: none;
    }}
    .msg-item.type-warning {{ border-left: 3px solid #fbbf24; }}
    .msg-item.type-info {{ border-left: 3px solid #4a9eff; }}
    .msg-item.type-success {{ border-left: 3px solid #34d399; }}
    .msg-item.type-danger {{ border-left: 3px solid #f87171; }}
    .msg-item.unread {{
        background: rgba(74, 158, 255, 0.04);
    }}
    .msg-item.unread .msg-from {{
        font-weight: 800;
        color: var(--text);
    }}
    .msg-item.unread .msg-text {{
        color: var(--text);
        font-weight: 600;
    }}
    .msg-item.read .msg-from {{
        font-weight: 500;
        color: var(--muted);
    }}
    .msg-item.read .msg-text {{
        color: var(--muted);
        font-weight: 400;
    }}
    .msg-item.read .msg-time {{
        color: var(--muted);
    }}
    .msg-item-icon {{
        width: 32px;
        height: 32px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        font-size: 1.1rem;
    }}
    .msg-item.type-warning .msg-item-icon {{ background: rgba(251, 191, 36, 0.15); color: #fbbf24; }}
    .msg-item.type-info .msg-item-icon {{ background: rgba(74, 158, 255, 0.15); color: #4a9eff; }}
    .msg-item.type-success .msg-item-icon {{ background: rgba(52, 211, 153, 0.15); color: #34d399; }}
    .msg-item.type-danger .msg-item-icon {{ background: rgba(248, 113, 113, 0.15); color: #f87171; }}
    .msg-item-meta {{
        flex: 1;
        min-width: 0;
    }}
    .msg-from {{
        display: block;
        font-size: 0.85rem;
        line-height: 1.2;
    }}
    .msg-text {{
        display: block;
        font-size: 0.78rem;
        line-height: 1.3;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-top: 2px;
    }}
    .msg-time {{
        font-size: 0.68rem;
        color: var(--muted);
        margin-left: auto;
        white-space: nowrap;
    }}
    .msg-item-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        margin-left: 6px;
        flex-shrink: 0;
    }}
    .msg-empty {{
        padding: 20px 16px;
        text-align: center;
        color: var(--muted);
        font-size: 0.85rem;
        background: var(--bg);
    }}
    .panel-content {{
        display: none;
    }}
    /* Log tree — agent > node directory structure */
    .log-tree-agent {{
        border: 1px solid var(--border);
        border-radius: 10px;
        margin-bottom: 10px;
        background: var(--card);
        overflow: hidden;
    }}
    .log-tree-agent-header {{
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        cursor: pointer;
        background: var(--bg);
        border-bottom: 1px solid var(--border);
        font-weight: 800;
        font-size: 0.85rem;
        color: var(--muted);
    }}
    .log-tree-agent-header:hover {{
        background: var(--hover-bg);
        color: var(--text);
    }}
    .log-tree-agent-icon {{
        font-size: 1.25rem;
        color: var(--muted);
    }}
    .log-tree-agent-name {{
        flex: 1;
        color: var(--text);
    }}
    .log-tree-agent-count {{
        font-size: 0.7rem;
        background: var(--border);
        color: var(--muted);
        padding: 2px 8px;
        border-radius: 10px;
    }}
    .log-tree-agent-content {{
        padding: 0;
        border-left: 1px solid var(--border);
        margin-left: 20px;
    }}
    .log-tree-node {{
        border-bottom: 1px solid var(--border);
    }}
    .log-tree-node:last-child {{
        border-bottom: none;
    }}
    .log-tree-node-header {{
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px 6px 20px;
        cursor: pointer;
        background: transparent;
        font-size: 0.8rem;
        color: var(--muted);
        position: relative;
    }}
    .log-tree-node-header:hover {{
        background: var(--hover-bg);
        color: var(--text);
    }}
    .log-tree-node-header::before {{
        content: '';
        position: absolute;
        left: -12px;
        top: 50%;
        width: 12px;
        height: 1px;
        background: var(--border);
        transform: translateY(-50%);
        z-index: 0;
    }}
    .log-tree-node-header > * {{
        position: relative;
        z-index: 1;
    }}
    .log-tree-node-header::before {{
        content: '';
        position: absolute;
        left: -11px;
        top: 50%;
        width: 11px;
        height: 1px;
        background: var(--border);
        transform: translateY(-50%);
        z-index: 0;
    }}
    .log-tree-node-header > * {{
        position: relative;
        z-index: 1;
    }}
    .log-tree-node-icon {{
        font-size: 1.1rem;
        color: var(--muted);
    }}
    .log-tree-node-name {{
        flex: 1;
        color: var(--text);
    }}
    .log-tree-node-count {{
        font-size: 0.68rem;
        background: var(--border);
        color: var(--muted);
        padding: 1px 6px;
        border-radius: 8px;
    }}
    .log-tree-node-content {{
        padding-left: 8px;
        overflow-x: auto;
    }}
    .log-entry-table {{
        width: 100%;
        min-width: 100%;
        border-collapse: collapse;
        font-size: 0.75rem;
        table-layout: fixed;
    }}
    .log-entry-table th {{
        background: var(--bg);
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 6px 10px;
        text-align: left;
        font-weight: 600;
        font-size: 0.68rem;
        border-bottom: 1px solid var(--border);
        white-space: nowrap;
    }}
    .log-entry-table td {{
        padding: 6px 10px;
        border-bottom: 1px solid var(--border);
        font-size: 0.75rem;
        white-space: pre-wrap;
        word-break: break-word;
    }}
    .log-entry-table tr:last-child td {{
        border-bottom: none;
    }}
    .log-entry-table code {{
        font-size: 0.68rem;
        background: var(--border);
        padding: 1px 4px;
        border-radius: 3px;
        color: var(--accent);
        white-space: pre-wrap;
        word-break: break-all;
        display: inline-block;
        max-width: 100%;
    }}
    .log-tree-arrow {{
        font-size: 0.7rem;
        transition: transform 0.2s;
    }}
    .log-day-selector {{
        display: flex;
        gap: 4px;
        margin-bottom: 10px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 6px;
    }}
    .log-day-btn {{
        flex: 1;
        background: var(--card);
        border: 1px solid var(--border);
        color: var(--muted);
        padding: 6px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        cursor: pointer;
        transition: all 0.2s;
    }}
    .log-day-btn:hover {{
        border-color: var(--accent);
        color: var(--text);
    }}
    .log-day-btn.active {{
        background: var(--accent);
        color: #fff;
        border-color: var(--accent);
    }}
    .log-day-content {{
        display: none;
    }}
    .log-day-content.active {{
        display: block;
    }}
</style>
</head>
<body>
<script>
(function(){{
    function restorePanelState(){{
        try {{
            var checkIds = ['forecast-content', 'log-changes-content', 'phase-content',
                            'goal-body-',
                            'log-agent-content-', 'log-node-content-',
                            'fc-agent-content-', 'fc-node-content-'];
            checkIds.forEach(function(id) {{
                var elements = [];
                if (id.endsWith('-')) {{
                    elements = Array.from(document.querySelectorAll('[id^="' + id + '"]'));
                }} else {{
                    var el = document.getElementById(id);
                    if (el) elements = [el];
                }}
                elements.forEach(function(content) {{
                    if (sessionStorage.getItem('panel_open_' + content.id) === '1') {{
                        content.style.display = 'block';
                        var suffix = content.id.substring(id.length);
                        var arrow = document.getElementById(
                            (id === 'goal-body-' ? 'goal-arrow-' :
                             id === 'forecast-sub-' ? 'forecast-sub-arrow-' :
                             id === 'chart-content-' ? 'chart-arrow-' :
                             id.replace('-content', '-arrow')) + suffix);
                        if (arrow) {{
                            arrow.classList.add('open');
                            arrow.textContent = '▲';
                        }}
                        // Also restore agent header arrow open state
                        if (id === 'goal-body-') {{
                            var panel = content.closest('.goal-panel');
                            var agentArrow = panel?.querySelector('.agent-header-arrow');
                            if (agentArrow) agentArrow.classList.add('open');
                        }}
                    }}
                }});
            }});
        }} catch(e) {{}}

        // Restore saved log day (yesterday / today / tomorrow). Runs after the DOM
        // exists so the saved day is applied even when the log panel starts closed;
        // previously the auto-refresh reload always snapped back to Yesterday.
        try {{
            var savedLogDay = sessionStorage.getItem('log_day') || 'today';
            switchLogDay(savedLogDay);
        }} catch(e) {{}}
    }}
    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', restorePanelState);
    }} else {{
        restorePanelState();
    }}
}})();
</script>
<div class="container">
    <!-- Fixed top navigation bar — logo + title at start, build timestamp + phase, refresh at right, stays visible while scrolling -->
    <nav class="top-nav" id="top-nav">
        <div class="nav-brand">
            <div class="logo-wrap" onclick="refreshDashboard()" style="cursor:pointer;">
                <img class="logo-img" src="media/logo.png" alt="7-Agent Logo">
                </div>
            <div class="nav-title">
                <div class="nav-title-main"><span class="header-badge">7 Agent</span> <span style="color:var(--text);">Darren</span></div>
                <div class="nav-title-sub"><b>{(build_timestamp or now_london).strftime('%H:%M')}</b> {(build_timestamp or now_london).strftime('%d/%m/%Y')}</div>
            </div>
        </div>
        <div class="nav-right">
            <button class="msg-btn" id="msg-btn" aria-label="Messages" onclick="toggleAlerts()" style="display:none;">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="width:20px;height:20px;display:block;"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
                <div class="msg-panel" id="msg-panel">
                    <div class="msg-panel-header">
                        <span class="msg-panel-title">System</span>
                        <span class="msg-panel-count" id="msg-panel-count">0</span>
                    </div>
                    <div class="msg-list" id="msg-list">
                    </div>
                    <div class="msg-empty" id="msg-empty" style="display:none;">
                        All caught up — no new system notices
                    </div>
                </div>
            </button>
            <span class="msg-badge" id="msg-badge" style="display:none;">0</span>
            <div class="nav-theme svg-btn" title="Toggle dark/light theme" id="nav-theme">
                <svg class="svg-icon theme-moon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79" fill="#ffffff" stroke="none"/></svg>
                <svg class="svg-icon theme-sun" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="display:none"><circle cx="12" cy="12" r="4" fill="currentColor"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>
            </div>
            <div class="nav-refresh svg-btn" onclick="refreshDashboard()" title="Refresh dashboard">
                <svg class="svg-icon refresh-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M15.75 18.5 A7.5 7.5 0 1 1 18.5 8.25"/></svg>
            </div>
        </div>
    </nav>

    <!-- Stat detail overlay (closes on click outside) -->
    <div class="stat-detail-overlay" id="stat-detail-overlay" onclick="closeStatDetail()"></div>

    <!-- PWA install button (first load only) -->
    <button class="pwa-install-btn" id="pwa-install-btn" aria-label="Install app">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="width:20px;height:20px;display:block;"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        <span>Install App</span>
    </button>
    <!-- iOS install instructions (shown on iPhone/iPad instead of button) -->
    <div class="pwa-ios-banner" id="pwa-ios-banner" role="alert">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" class="ios-icon" style="width:20px;height:20px;display:block;"><path d="M5 4h2a2 2 0 0 1 2 2v4a2 2 0 0 1 2 2h14a2 2 0 0 1 2-2V6a2 2 0 0 1-2-2H5a2 2 0 0 1-2-2V4z"/></svg>
        <span>Install: Safari → Share → Add to Home Screen</span>
    </div>

    <!-- Theme toggle (dark/light) -->
    <script>
        (function(){{
            var themeEl = document.getElementById('nav-theme');
            var root = document.documentElement;

            function sunEl() {{ return themeEl.querySelector('.theme-sun'); }}
            function moonEl() {{ return themeEl.querySelector('.theme-moon'); }}

            function setTheme(theme) {{
                root.setAttribute('data-theme', theme);
                localStorage.setItem('dashboard-theme', theme);
                if (themeEl) {{
                    var isLight = theme === 'light';
                    sunEl().style.display = isLight ? 'block' : 'none';
                    moonEl().style.display = isLight ? 'none' : 'block';
                }}
            }}

            function toggleTheme() {{
                var current = root.getAttribute('data-theme') || 'dark';
                setTheme(current === 'dark' ? 'light' : 'dark');
            }}

            if (themeEl) {{
                themeEl.addEventListener('mouseenter', function(){{
                    var current = root.getAttribute('data-theme') || 'dark';
                    var isLight = current === 'light';
                    sunEl().style.display = isLight ? 'none' : 'block';
                    moonEl().style.display = isLight ? 'block' : 'none';
                }});
                themeEl.addEventListener('mouseleave', function(){{
                    var current = root.getAttribute('data-theme') || 'dark';
                    var isLight = current === 'light';
                    sunEl().style.display = isLight ? 'block' : 'none';
                    moonEl().style.display = isLight ? 'none' : 'block';
                }});
                themeEl.addEventListener('click', toggleTheme);
            }}

            window.toggleTheme = toggleTheme;

            var saved = localStorage.getItem('dashboard-theme');
            setTheme(saved || 'dark');
        }})();
    </script>

    <!-- Message icon + system notification panel logic -->
    <script>
        (function(){{
            var btn = document.getElementById('msg-btn');
            var panel = document.getElementById('msg-panel');
            var badge = document.getElementById('msg-badge');
            var list = document.getElementById('msg-list');
            var empty = document.getElementById('msg-empty');
            if (!btn || !panel) return;

            function escapeHtml(text){{
                if (!text) return '';
                var div = document.createElement('div');
                div.textContent = text;
                return div.innerHTML;
            }}

            function iconForType(type){{
                var icons = {{ warning: '⚠️', info: 'ℹ️', success: '✅', danger: '🚨' }};
                return icons[type] || 'ℹ️';
            }}

            function renderSystemNotifications(){{
                var notices = [];

                // Build notices from goal results
                var goalResults = goalPeriodData && goalPeriodData[todaysAlerts ? todaysAlerts[0] ? 'today' : 'today' : 'today'];
                var goals = (goalPeriodData && goalPeriodData['today']) || [];
                goals.forEach(function(g){{
                    if (g.forecast_trend === 'declining') {{
                        notices.push({{
                            type: 'warning',
                            from: 'Forecast',
                            text: g.name + ' trend declining (' + (g.forecast_trend || 'unknown') + '), 7-day est: ' + (g.forecast_7d_total || '?'),
                            time: 'recent',
                            unread: true
                        }});
                    }}
                    if (g.probability < 0.40) {{
                        notices.push({{
                            type: 'danger',
                            from: 'Goal Risk',
                            text: g.name + ' at ' + Math.round(g.probability * 100) + '% probability — below 40% threshold',
                            time: 'recent',
                            unread: true
                        }});
                    }}
                }});

                // Build notices from todaysAlerts (high friction, failures)
                var alerts = todaysAlerts || [];
                alerts.forEach(function(a){{
                    if (a.severity === 'critical') {{
                        notices.push({{
                            type: 'danger',
                            from: a.agent + ' / ' + a.node,
                            text: a.event + ' — friction ' + a.friction + '/5',
                            time: a.datetime,
                            unread: true
                        }});
                    }} else if (a.severity === 'low') {{
                        notices.push({{
                            type: 'warning',
                            from: a.agent + ' / ' + a.node,
                            text: a.event + ' — status: ' + a.status,
                            time: a.datetime,
                            unread: true
                        }});
                    }}
                }});

                // Sort: unread first, then by type severity
                notices.sort(function(a, b){{ return (b.unread ? 1 : 0) - (a.unread ? 1 : 0); }});

                var unreadCount = notices.filter(function(n){{ return n.unread; }}).length;

                // Update badge
                if (unreadCount > 0) {{
                    badge.style.display = 'flex';
                    badge.textContent = unreadCount;
                }} else {{
                    badge.style.display = 'none';
                }}

                var panelCount = document.getElementById('msg-panel-count');
                if (panelCount) panelCount.textContent = notices.length;

                if (notices.length > 0) {{
                    empty.style.display = 'none';
                    list.style.display = '';
                    list.innerHTML = notices.map(function(n){{
                        var cls = n.unread ? 'unread' : 'read';
                        return '<div class="msg-item type-' + n.type + ' ' + cls + '">' +
                            '<div class="msg-item-icon">' + iconForType(n.type) + '</div>' +
                            '<div class="msg-item-meta">' +
                            '<span class="msg-from">' + escapeHtml(n.from) + '</span>' +
                            '<span class="msg-text">' + escapeHtml(n.text) + '</span>' +
                            '</div>' +
                            '<span class="msg-time">' + escapeHtml(n.time) + '</span>' +
                            '<span class="msg-item-dot"></span>' +
                            '</div>';
                    }}).join('');
                }} else {{
                    empty.style.display = 'block';
                    list.style.display = 'none';
                }}
            }}

            window.toggleAlerts = function(){{
                var isOpen = panel.classList.contains('open');
                if (isOpen) {{
                    panel.classList.remove('open');
                }} else {{
                    renderSystemNotifications();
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

    <!-- Stats — cards rendered server-side so no jump on refresh -->
    <div class="section">
        <div class="grid" id="live-stats-grid">{stat_cards_html}</div>
    </div>

    <!-- GOALS - self-contained predictive panels -->
    <div class="section">
        <div class="agents-label">
            <a href="#" class="agents-icon-link svg-btn" title="Agents"><svg class="svg-icon agents-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#3b82f6" stroke-width="0.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 10 L12 4 L20 10 L12 16 L4 10" fill="none" stroke="#3b82f6" stroke-width="0.5" stroke-linecap="round" stroke-linejoin="round"/><circle cx="4" cy="10" r="3" fill="#f59e0b"/><circle cx="12" cy="4" r="3" fill="#f59e0b"/><circle cx="20" cy="10" r="3" fill="#f59e0b"/><circle cx="12" cy="16" r="3" fill="#f59e0b"/><circle cx="7" cy="13" r="3" fill="#3b82f6"/><circle cx="17" cy="13" r="3" fill="#3b82f6"/><circle cx="12" cy="10" r="3" fill="#ef4444"/></svg></a>
            <span class="agents-title">Agents</span>
            <div class="view-group">
                <button class="view-btn svg-btn" id="view-agents-large" title="Large">
                    <svg class="svg-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="3" width="18" height="18" rx="2" fill="#3b82f6"/>
                        <rect x="3" y="15" width="18" height="6" rx="2" fill="#22c55e"/>
                        <circle cx="12" cy="8" r="3" fill="#f59e0b" stroke="#3b82f6" stroke-width="0.5"/>
                        <path d="M3 21l9-4.5 9 4.5" fill="#d97706" stroke="#d97706" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </button>
                <button class="view-btn svg-btn" id="view-agents-medium" title="Medium">
                    <svg class="svg-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="3" width="7" height="7" rx="2" fill="#3b82f6"/>
                        <rect x="14" y="3" width="7" height="7" rx="2" fill="#f59e0b"/>
                        <rect x="3" y="14" width="7" height="7" rx="2" fill="#22c55e"/>
                        <rect x="14" y="14" width="7" height="7" rx="2" fill="#ef4444"/>
                    </svg>
                </button>
                <button class="view-btn svg-btn" id="view-agents-list" title="List">
                    <svg class="svg-icon" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="5" width="17" height="2" rx="1" fill="#3b82f6" stroke="none"/>
                        <rect x="3" y="11" width="17" height="2" rx="1" fill="#22c55e" stroke="none"/>
                        <rect x="3" y="17" width="17" height="2" rx="1" fill="#f59e0b" stroke="none"/>
                    </svg>
                </button>
            </div>
            <div class="agents-group-divider"></div>
            <div class="sort-group">
                <button class="sort-btn svg-btn" id="sort-agents-low" title="Lowest">
                    <svg class="svg-icon" width="24" height="24" viewBox="0 0 24 24" fill="currentColor" stroke="none" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 19l7-7h-14z" fill="#3b82f6"/>
                    </svg>
                </button>
                <button class="sort-btn svg-btn" id="sort-agents-high" title="Highest">
                    <svg class="svg-icon" width="24" height="24" viewBox="0 0 24 24" fill="currentColor" stroke="none" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 5l7 7h-14z" fill="#3b82f6"/>
                    </svg>
                </button>
            </div>
        </div>
        <div class="goals-grid" style="visibility: hidden;">
            {goal_panels}
        </div>
        <script>
        // Apply saved sort immediately to prevent flash/jump on reload.
        // NOTE: do NOT reveal the grid here — the view IIFE below is the single
        // reveal point, applied after the saved view class is set, so panels
        // never flash in the default (large) view before medium/list takes effect.
        (function(){{
            try {{
                var saved = sessionStorage.getItem('dash_agents_sort') || 'low';
                var grid = document.querySelector('.goals-grid');
                if (!grid) return;
                var panels = Array.from(grid.querySelectorAll('.goal-panel'));
                panels.sort(function(a, b) {{
                    var pa = parseFloat(a.querySelector('.ring-text')?.textContent || '0');
                    var pb = parseFloat(b.querySelector('.ring-text')?.textContent || '0');
                    if (saved === 'low') return pa - pb;
                    return pb - pa;
                }});
                panels.forEach(function(p) {{ grid.appendChild(p); }});
                document.querySelectorAll('.sort-btn').forEach(function(btn) {{ btn.classList.remove('active'); }});
                var activeBtn = document.getElementById(saved === 'low' ? 'sort-agents-low' : 'sort-agents-high');
                if (activeBtn) activeBtn.classList.add('active');
            }} catch(e) {{}}
        }}());
        </script>
    </div>

    <!-- Forecast panel — clickable icon card that expands forecast content dynamically below -->
    <div class="forecast-section">
        <div class="forecast-toggle" onclick="toggleForecast()">
            <span role="img" aria-label="Forecast" class="forecast-icon">🔮</span>
            <span class="forecast-label">Forecast</span>
            <span class="forecast-arrow" id="forecast-arrow">▼</span>
        </div>
        <div class="forecast-content panel-content" id="forecast-content">
            {wrap_forecast_series(forecast_html)}
            <!-- Dynamic ARIMA forecast chart computed from vault data -->
            <div class="forecast-series" style="margin-top:24px;">
                <h3>ARIMA Forecast — Entries per Day</h3>
                <p class="forecast-meta" style="font-size:0.85rem;">7-day ahead forecast with confidence interval. Computed from vault log history.</p>
                <div id="arima-chart-container"></div>
            </div>
        </div>
    </div>

    
    <!-- Log entries — for verifying SVG numbers against the logs -->
    <div class="chart-panel">
        <div class="chart-toggle" onclick="toggleLogChanges()">
            <span class="chart-icon">📋</span>
            <span class="chart-label">Entries</span>
            <span class="chart-arrow" id="log-changes-arrow">▼</span>
        </div>
        <div class="chart-content panel-content" id="log-changes-content">
            <div class="log-day-selector">
                <button class="log-day-btn active" id="log-day-btn-yesterday" onclick="switchLogDay('yesterday')">Yesterday</button>
                <button class="log-day-btn" id="log-day-btn-today" onclick="switchLogDay('today')">Today</button>
                <button class="log-day-btn" id="log-day-btn-tomorrow" onclick="switchLogDay('tomorrow')">Tomorrow</button>
            </div>
            <div class="log-day-content active" id="log-day-content-yesterday">
                {log_day_html['yesterday']}
            </div>
            <div class="log-day-content" id="log-day-content-today" style="display:none;">
                {log_day_html['today']}
            </div>
            <div class="log-day-content" id="log-day-content-tomorrow" style="display:none;">
                {log_day_html['tomorrow']}
            </div>
        </div>
    </div>

    
    <!-- Phase info panel — below Log Entries -->
    <div class="chart-panel">
        <div class="chart-toggle" onclick="togglePhasePanel()">
            <span class="chart-icon">ℹ️</span>
            <span class="chart-label">Phases</span>
            <button class="regen-btn" id="phase-regen-btn" title="Regenerate phase transition data from vault logs (once daily, ~11pm)" onclick="event.stopPropagation();"><span class="regen-emoji" style="font-size:125%;">⚙️</span><span class="regen-text">Regen</span></button>
            <span class="chart-arrow" id="phase-arrow">▼</span>
        </div>
        <div class="chart-content panel-content" id="phase-content">

            <!-- Phase transitions -->
            <h4 style="margin:16px 0 8px 0;font-size:0.85rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;">♻️ Phase Transitions</h4>
            <table>
                <thead>
                    <tr>
                        <th>Date</th>
                        <th>From</th>
                        <th>To</th>
                        <th>Event</th>
                        <th>Agent / Node</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(_phase_transition_row(t) for t in (transitions or []))}
                </tbody>
            </table>
        </div>
    </div>

    
    <div class="footer">
        <span style="margin-top:8px; display:block;">© <a href="https://seedai.uk" target="_blank" rel="noopener noreferrer" style="color:#0ea5e9; text-decoration:none;">seedAIuk Ltd</a> 2026. All rights reserved.</span>
    </div>

</div>

<script>
</script>

<script>
// Live Stats — comparative periods.
// NOTE: Uses sample data so the view works immediately on GitHub Pages.
// To make it truly "live," replace liveStatsData with a fetch to your logging API/CSV.
const liveStatsData = {live_stats_json};
const goalPeriodData = {goal_period_json};
const entriesDonutSvg = {entries_donut_svg_json};
const arimaForecastData = {arima_forecast_json};
const agentArimaPeriodData = {agent_arima_period_json};
const todaysAlerts = {alerts_json};

const LIVE_PERIODS = {live_period_keys_json};
const LIVE_PERIOD_LABELS = {live_period_labels_json};
// ============================================================================
// AUTO-REFRESH — DO NOT REMOVE OR DISABLE
// Keeps the remote index.html in sync with regenerated dashboard data.
// Full page reload (like manual refresh) so inline scripts re-initialise cleanly.
// ============================================================================
// Auto-refresh interval for the remote index.html. Full page reload (like the
// manual refresh) so inline scripts and the sticky navbar re-initialise cleanly
// without the DOM-swap that used to break panels below the date bar.
const AUTO_REFRESH_MS = 30 * 1000; // 30 seconds
// Timer handle held at module scope so it can be cleared/restarted safely.
let autoRefreshTimer = null;
// Restore the selected date range across refreshes
let livePeriod = sessionStorage.getItem('dash_period');
if (!LIVE_PERIODS.includes(livePeriod)) livePeriod = LIVE_PERIODS[0];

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
function frictionColor(f) {{ return f <= 2 ? '#10b981' : f <= 3 ? '#f59e0b' : '#ef4444'; }}
function svgRingTextFontSize(size, pct) {{
    // Scale ring text proportionally to SVG size so text stays readable
    // across all ring sizes (mini rings, probability rings, friction rings).
    // Font size is capped so even multi-digit text ("100%") fits inside
    // the ring without overflowing past its inner boundary, keeping a
    // 4px padding from the ring stroke.
    var base_ratio = 0.23;
    var font_size = size * base_ratio;
    if (pct !== undefined && pct !== null && pct >= 10) {{
        // Multi-digit percentage is wider; shrink slightly so it fits inside the ring
        font_size *= 0.85;
    }}
    return font_size.toFixed(1);
}}
function buildFrictionSvg(friction) {{
    var size = 64, r = 25, stroke_w = 9, cx = cy = size / 2;
    var circumference = 2 * 3.141592653589793 * r;
    var pct = (friction - 1) / 4 * 100;
    var offset = circumference * (1 - pct / 100);
    var pc = frictionColor(friction);
    var _font_size = svgRingTextFontSize(size, pct);
    return '<svg class="stat-ring-svg" viewBox="0 0 ' + size + ' ' + size + '" ' +
        'style="display:block;">' +
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '" stroke-width="' + stroke_w + '" ' +
        'fill="none" class="ring-bg"/>' +
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '" stroke="' + pc + '" ' +
        'stroke-width="' + stroke_w + '" fill="none" ' +
        'stroke-dasharray="' + circumference.toFixed(1) + '" stroke-dashoffset="' + offset.toFixed(1) + '" ' +
        'stroke-linecap="round"/>' +
        '<text x="' + cx + '" y="' + cy + '" text-anchor="middle" dy="0.35em" ' +
        'font-family="Inter,sans-serif" font-size="' + _font_size + '" font-weight="800" ' +
        'class="ring-text">' + friction.toFixed(1) + '</text>' +
        '</svg>';
}}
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
            }});
}}

function renderLiveStats() {{
    const d = liveStatsData[livePeriod];
    const grid = document.getElementById('live-stats-grid');

    // Pull next-day ARIMA forecast for the current period's metric
    const arima = arimaForecastData && arimaForecastData['count']
        ? arimaForecastData['count']
        : null;
    const fcNext = arima ? arima.forecast_mean ? arima.forecast_mean[0] : null : null;

    // Success rate RAG circle ring for the primary (first) card
    var pct = d.successRate;
    var pc = pColor(pct / 100);
    var size = 64, r = 25, strokeW = 9, cx = 32, cy = 32;
    var circumference = 2 * Math.PI * r;
    var offset = circumference * (1 - pct / 100);
    var _font_size = svgRingTextFontSize(size, pct);
    var ringSvg = '<svg class="stat-ring-svg" viewBox="0 0 ' + size + ' ' + size + '" style="display:block;">'
        + '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '" stroke-width="' + strokeW + '" fill="none" class="ring-bg"/>'
        + '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '" stroke="' + pc + '" stroke-width="' + strokeW + '" fill="none"'
        + ' stroke-dasharray="' + circumference.toFixed(1) + '" stroke-dashoffset="' + offset.toFixed(1) + '" stroke-linecap="round"/>'
        + '<text x="' + cx + '" y="' + cy + '" text-anchor="middle" dy="0.35em" font-family="Inter,sans-serif" font-size="' + _font_size + '" font-weight="800" class="ring-text">' + pct.toFixed(0) + '%</text>'
        + '</svg>';

    // All four stat panels at the same size as Success Rate
    const cards = [
        {{ kind: 'primary', value: pct.toFixed(0) + '%', label: 'Success', cls: successCls(pct), html: ringSvg,
          fc: fcNext ? 'fc ' + Math.round(fcNext) : '' }},
        {{ kind: 'primary', value: d.entries.toLocaleString(), label: 'Entries', cls: '', fc: '',
          html: '<div class="stat-agent-donut" style="overflow:visible;position:relative;">' + (entriesDonutSvg[livePeriod] || '') + '<div class="donut-value">' + d.entries.toLocaleString() + '</div></div>' }},
        {{ kind: 'primary', value: d.avgFriction.toFixed(2), label: 'Friction', cls: frictionCls(d.avgFriction), fc: '',
          html: buildFrictionSvg(d.avgFriction) }}
    ];
    // Build all card HTML first, then assign in one operation so the grid
    // never shows an empty state (prevents layout jump on refresh).
    var cardHtml = '';
    var statDetailText = {{
        'success_rate': 'Probability of meeting goal targets within the selected time window. Based on recent vault log history and ARIMA trend forecasts.',
        'entries': 'Total vault log entries recorded in the selected period. Compares against the same period in previous years where data is available.',
        'avg_friction': 'Average friction score (1–5 scale) across all entries in the selected period. Higher values indicate more operational difficulty.'
    }};
    var statIdMap = {{
        'Success': 'success_rate',
        'Entries': 'entries',
        'Friction': 'avg_friction'
    }};
    cards.forEach(function(c) {{
        var fcHtml = c.fc ? '<div class="stat-forecast">' + c.fc + '</div>' : '';
        var inner = '';
        // Label above the SVG ring so the panel reads top-down: name → value
        var labelSvg = '';
        if (c.label === 'Success') {{
            labelSvg = '<svg class="svg-icon stat-label-icon" width="24" height="24" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/></svg>';
        }} else if (c.label === 'Entries') {{
            labelSvg = '<svg class="svg-icon stat-label-icon" width="24" height="24" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M16 9H8"/></svg>';
        }} else if (c.label === 'Friction') {{
            labelSvg = '<svg class="svg-icon stat-label-icon" width="24" height="24" viewBox="0 0 24 24"><path d="M12 9v4M12 17h.01"/><circle cx="12" cy="12" r="9"/></svg>';
        }}
        inner += '<div class="stat-header-row">' + labelSvg + (c.label === 'Success' || c.label === 'Entries'
            ? '<h2 class="stat-label">' + c.label + '</h2>'
            : '<div class="stat-label">' + c.label + '</div>') + '</div>';
        if (c.html) {{
            inner += c.html;
            // Success Rate / Entries / Friction cards: value is already inside
            // the SVG ring — don't duplicate it.
            if (c.label !== 'Success' && c.label !== 'Entries'
                && c.label !== 'Friction') {{
                inner += '<div class="stat-value ' + c.cls + '">' + c.value + '</div>';
            }}
        }} else {{
            inner += '<div class="stat-value ' + c.cls + '">' + c.value + '</div>';
        }}
        inner += fcHtml;
        var sid = statIdMap[c.label] || '';
        var onclickStr = 'toggleStatDetail(this)' + (c.label === 'Entries' ? '; toggleLogChanges()' : '');
        cardHtml += '<div class="stat-card' + (c.kind === 'primary' ? ' stat-card--primary' : ' stat-card--compact') + '" data-stat-id="' + sid + '" onclick="' + onclickStr + '">'
            + inner + '</div>'
            + '<div class="stat-detail" id="stat-detail-' + sid + '" style="display:none;">'
            + '<div class="stat-detail-body">' + (statDetailText[sid] || '') + '</div>'
            + '</div>';
    }});
    grid.innerHTML = cardHtml;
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
                    color: '#3a3a3a',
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

// Staggered pop-in for stat cards and agent panels on dynamic refresh.
// Called only from setLivePeriod() (period switch), not on initial load —
// initial paint stays instant via server-rendered HTML.
function animateRefreshIn() {{
    var cards = document.querySelectorAll('.stat-card, .goal-panel');
    cards.forEach(function(card, i) {{
        card.classList.remove('refresh-in');
        void card.offsetWidth; // force reflow so re-adding the class re-triggers
        card.style.animationDelay = (i * 50) + 'ms';
        card.classList.add('refresh-in');
        setTimeout(function() {{
            card.classList.remove('refresh-in');
            card.style.animationDelay = '';
        }}, 400 + i * 50);
    }});
}}

// Sort goal panels by probability — lowest first or highest first
function sortGoalPanels(direction) {{
    var grid = document.getElementById('live-stats-grid') || document.querySelector('.goals-grid');
    // Actually sort the goals-grid container
    var goalsGrid = document.querySelector('.goals-grid');
    if (!goalsGrid) return;
    var panels = Array.from(goalsGrid.querySelectorAll('.goal-panel'));
    panels.sort(function(a, b) {{
        var pa = parseFloat(a.querySelector('.ring-text')?.textContent || '0');
        var pb = parseFloat(b.querySelector('.ring-text')?.textContent || '0');
        if (direction === 'low') return pa - pb;
        return pb - pa;
    }});
    panels.forEach(function(p) {{ goalsGrid.appendChild(p); }});
    // NOTE: do NOT reveal the grid here — the view IIFE below is the single
    // reveal point, applied after the saved view class is set, so panels never
    // flash in the default (large) view before medium/list takes effect.
    // Save sort direction and update active sort button
    try {{ sessionStorage.setItem('dash_agents_sort', direction); }} catch(e) {{}}
    document.querySelectorAll('.sort-btn').forEach(function(btn) {{ btn.classList.remove('active'); }});
    var activeBtn = document.getElementById(direction === 'low' ? 'sort-agents-low' : 'sort-agents-high');
    if (activeBtn) activeBtn.classList.add('active');
}}

// Wire up sort buttons
var _sortLowBtn = document.getElementById('sort-agents-low');
var _sortHighBtn = document.getElementById('sort-agents-high');
if (_sortLowBtn) _sortLowBtn.addEventListener('click', function() {{ sortGoalPanels('low'); }});
if (_sortHighBtn) _sortHighBtn.addEventListener('click', function() {{ sortGoalPanels('high'); }});

// Default sort on initial load: highest probability first, highlight active button
(function(){{
    try {{
        var saved = sessionStorage.getItem('dash_agents_sort');
        if (saved) {{
            sortGoalPanels(saved);
        }} else {{
            sortGoalPanels('high');
        }}
    }} catch(e) {{}} }} )();

// View toggle for agent panels: large / medium / list — persists across reload via sessionStorage
(function(){{
    var viewLargeBtn = document.getElementById('view-agents-large');
    var viewMediumBtn = document.getElementById('view-agents-medium');
    var viewListBtn = document.getElementById('view-agents-list');
    var goalsGrid = document.querySelector('.goals-grid');
    if (!goalsGrid) return;
    if (!viewLargeBtn || !viewMediumBtn || !viewListBtn) {{
        goalsGrid.style.visibility = 'visible';
        return;
    }}

    function setView(view) {{
        goalsGrid.classList.remove('view-medium', 'view-list');
        document.querySelectorAll('.goal-panel').forEach(function(p){{
            p.classList.remove('view-medium', 'view-list');
        }});
        viewLargeBtn.classList.remove('active');
        viewMediumBtn.classList.remove('active');
        viewListBtn.classList.remove('active');

        if (view === 'medium') {{
            goalsGrid.classList.add('view-medium');
            document.querySelectorAll('.goal-panel').forEach(function(p){{
                p.classList.add('view-medium');
            }});
            viewMediumBtn.classList.add('active');
        }} else if (view === 'list') {{
            goalsGrid.classList.add('view-list');
            document.querySelectorAll('.goal-panel').forEach(function(p){{
                p.classList.add('view-list');
            }});
            viewListBtn.classList.add('active');
        }} else {{
            viewLargeBtn.classList.add('active');
        }}
        try {{ sessionStorage.setItem('dash_agents_view', view); }} catch(e) {{}}
    }}

    viewLargeBtn.addEventListener('click', function() {{ setView('large'); }});
    viewMediumBtn.addEventListener('click', function() {{ setView('medium'); }});
    viewListBtn.addEventListener('click', function() {{ setView('list'); }});

    // Restore saved view on load — keep grid hidden until view is applied to avoid a jump
    try {{
        var saved = sessionStorage.getItem('dash_agents_view');
        if (saved === 'medium') {{
            setView('medium');
        }} else if (saved === 'list') {{
            setView('list');
        }} else {{
            setView('large');
        }}
        goalsGrid.style.visibility = 'visible';
    }} catch(e) {{ setView('large'); goalsGrid.style.visibility = 'visible'; }}
}})();

function setLivePeriod(period) {{
    livePeriod = period;
    sessionStorage.setItem('dash_period', period);
    document.querySelectorAll('#live-range-selector .range-btn').forEach(function(b) {{ b.classList.remove('active'); }});
    var activeBtn = document.querySelector('#live-range-selector .range-btn[data-period="' + period + '"]');
    if (activeBtn) activeBtn.classList.add('active');
    renderLiveStats();
    updateGoalPanels(period);
    renderAgentForecast(period);
    renderGoalForecasts(period);
    animateRefreshIn();
    // Re-apply saved sort if any
    var savedSort = sessionStorage.getItem('dash_agents_sort') || 'low';
    sortGoalPanels(savedSort);
}}

function updateLiveNav() {{
    var prev = document.getElementById('live-range-prev');
    var next = document.getElementById('live-range-next');
    if (!prev || !next) return;
    var idx = LIVE_PERIODS.indexOf(livePeriod);
    prev.disabled = idx <= 0;
    next.disabled = idx >= LIVE_PERIODS.length - 1;
}}

var prevBtn = document.getElementById('live-range-prev');
var nextBtn = document.getElementById('live-range-next');
if (prevBtn) {{
    prevBtn.addEventListener('click', function() {{
        var idx = Math.max(0, LIVE_PERIODS.indexOf(livePeriod) - 1);
        setLivePeriod(LIVE_PERIODS[idx]);
    }});
}}
if (nextBtn) {{
    nextBtn.addEventListener('click', function() {{
        var idx = Math.min(LIVE_PERIODS.length - 1, LIVE_PERIODS.indexOf(livePeriod) + 1);
        setLivePeriod(LIVE_PERIODS[idx]);
    }});
}}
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

// ============================================================================
// AUTO-REFRESH START — DO NOT REMOVE OR DISABLE
// Kicks off the 30-second auto-reload loop so the dashboard picks up
// regenerated data from the watcher.
// ============================================================================
// Start auto-refresh so the remote index.html picks up regenerated data.
startAutoRefresh();

// ============================================================================
// FEATURE HEALTH CHECK — DO NOT REMOVE
// Exposes feature status so you can verify nothing has been accidentally
// removed. Open the browser console and type: window.dashFeatures
// ============================================================================
window.dashFeatures = {{
    autoRefresh: typeof startAutoRefresh === 'function' && autoRefreshTimer !== null,
    togglePanel: typeof togglePanel === 'function',
    refreshDashboard: typeof refreshDashboard === 'function',
    savePanelState: typeof savePanelState === 'function',
    toggleGoalPanel: typeof toggleGoalPanel === 'function',
    toggleForecast: typeof toggleForecast === 'function',
    togglePhasePanel: typeof togglePhasePanel === 'function',
    toggleLogChanges: typeof toggleLogChanges === 'function',
    toggleStatDetail: typeof toggleStatDetail === 'function',
    sortGoalPanels: typeof sortGoalPanels === 'function',
}};
console.log('[dash] Feature health check:', window.dashFeatures);
var missing = Object.entries(window.dashFeatures).filter(function(f) {{ return !f[1]; }}).map(function(f) {{ return f[0]; }});
if (missing.length) {{
    console.error('[dash] MISSING FEATURES (possibly removed by mistake):', missing);
}} else {{
    console.log('[dash] All features present and accounted for.');
}}

// Panel state persistence — remember open/closed across dynamic reloads
function savePanelState(contentId, isOpen) {{
    try {{ sessionStorage.setItem('panel_open_' + contentId, isOpen ? '1' : '0'); }} catch(e) {{}}
}}
function loadPanelState(contentId) {{
    try {{ return sessionStorage.getItem('panel_open_' + contentId) === '1'; }} catch(e) {{ return false; }}
}}

// Shared panel toggle — collapses/expands content and toggles its arrow
// Dropdown panels: Closed: ▼ (down = collapsed), Open: ▲ (up = expanded)
// Directory tree panels override the arrow in their own toggle functions.
function togglePanel(contentId, arrowId) {{
    const content = document.getElementById(contentId);
    const arrow = document.getElementById(arrowId);
    if (!content || !arrow) return;
    const isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    arrow.classList.toggle('open', isHidden);
    arrow.textContent = isHidden ? '▲' : '▼';
    savePanelState(contentId, isHidden);
}}

// Forecast panel toggle — render ARIMA chart when panel is opened
function toggleForecast() {{
    const content = document.getElementById('forecast-content');
    const isHidden = content.style.display === 'none' || content.style.display === '';
    togglePanel('forecast-content', 'forecast-arrow');
    if (isHidden) renderArimaChart();
}}

// Log changes toggle — restore saved day when opening
function toggleLogChanges() {{
    togglePanel('log-changes-content', 'log-changes-arrow');
    const content = document.getElementById('log-changes-content');
    if (content && content.style.display !== 'none' && content.style.display !== '') {{
        var saved = sessionStorage.getItem('log_day') || 'today';
        switchLogDay(saved);
    }}
}}

// Switch log day view — yesterday / today / tomorrow
function switchLogDay(day) {{
    var contentEl = document.getElementById('log-day-content-' + day);
    var btnEl = document.getElementById('log-day-btn-' + day);
    if (!contentEl || !btnEl) return;
    document.querySelectorAll('.log-day-content').forEach(function(c) {{
        c.style.display = 'none';
        c.classList.remove('active');
    }});
    document.querySelectorAll('.log-day-btn').forEach(function(b) {{
        b.classList.remove('active');
    }});
    contentEl.style.display = 'block';
    contentEl.classList.add('active');
    btnEl.classList.add('active');
    sessionStorage.setItem('log_day', day);
}}

// Phase panel toggle
function togglePhasePanel() {{
    togglePanel('phase-content', 'phase-arrow');
}}

// Log tree toggles — agent and node level collapsible panels
// Log tree toggles — agent and node level collapsible panels (directory tree style)
// Closed: ▶ (right = collapsed), Open: ▲ (up = expanded)
// Directory tree toggles — agent and node level collapsible panels (directory tree style)
// Closed: ▶ (right = collapsed), Open: ▲ (up = expanded)
// Log tree toggles — agent/node level collapsible panels (directory tree style)
// Uses DOM traversal from clicked element to avoid duplicate-ID issues across day panels
// SVG arrow markup: plus for collapsed (+), nothing for expanded (no dashes)
// Both centered vertically at y=7 to avoid any jump when toggling
var ARROW_COLLAPSED = '<svg width="14" height="14" viewBox="0 0 14 14"><line x1="3" y1="7" x2="11" y2="7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><line x1="7" y1="3" x2="7" y2="11" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
var ARROW_EXPANDED = '';

function toggleLogAgent(el) {{
    var agentDiv = el.parentElement;
    var content = agentDiv.querySelector('.log-tree-agent-content');
    var arrow = el.querySelector('.log-tree-arrow');
    if (!content || !arrow) return;
    var isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    arrow.classList.toggle('open', isHidden);
    arrow.innerHTML = isHidden ? ARROW_EXPANDED : ARROW_COLLAPSED;
}}
function toggleLogNode(el) {{
    var nodeDiv = el.parentElement;
    var content = nodeDiv.querySelector('.log-tree-node-content');
    var arrow = el.querySelector('.log-tree-arrow');
    if (!content || !arrow) return;
    var isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    arrow.classList.toggle('open', isHidden);
    arrow.innerHTML = isHidden ? ARROW_EXPANDED : ARROW_COLLAPSED;
}}

// Forecast tree toggles — agent and node level collapsible panels (directory tree style)
function toggleFcAgent(id) {{
    const suffix = id.replace('fc-agent-', '');
    togglePanel('fc-agent-content-' + suffix, 'fc-agent-arrow-' + suffix);
    const arrow = document.getElementById('fc-agent-arrow-' + suffix);
    if (arrow) arrow.textContent = document.getElementById('fc-agent-content-' + suffix).style.display === 'none' ? '▶' : '▲';
}}
function toggleFcNode(id) {{
    const suffix = id.replace('fc-node-', '');
    togglePanel('fc-node-content-' + suffix, 'fc-node-arrow-' + suffix);
    const arrow = document.getElementById('fc-node-arrow-' + suffix);
    if (arrow) arrow.textContent = document.getElementById('fc-node-content-' + suffix).style.display === 'none' ? '▶' : '▲';
}}

// Forecast sub-section toggle
function toggleForecastSub(id) {{ togglePanel(id, id.replace('forecast-sub-', 'forecast-sub-arrow-')); }}

// Goal panel toggle
function toggleGoalPanel(id) {{
    const bodyId = id.replace('goal-', 'goal-body-');
    const content = document.getElementById(bodyId);
    if (!content) return;
    const isHidden = content.style.display === 'none' || content.style.display === '';
    content.style.display = isHidden ? 'block' : 'none';
    // Rotate the agent header arrow
    const panel = content.closest('.goal-panel');
    const agentArrow = panel?.querySelector('.agent-header-arrow');
    if (agentArrow) agentArrow.classList.toggle('open', isHidden);
    savePanelState(bodyId, isHidden);
    // Close any open goal side panel
    document.querySelectorAll('.goal-side-panel').forEach(function(p) {{ p.style.display = 'none'; }});
    document.querySelectorAll('.goal-side-panel-overlay').forEach(function(o) {{ o.style.display = 'none'; }});
}}

function toggleGoalSidePanel(goalId, forceOpen) {{
    const sidePanelId = 'goal-side-panel-' + goalId;
    const overlayId = 'goal-side-overlay-' + goalId;
    const sidePanel = document.getElementById(sidePanelId);
    const overlay = document.getElementById(overlayId);
    if (!sidePanel || !overlay) return;
    // Close all other side panels first
    document.querySelectorAll('.goal-side-panel').forEach(function(p) {{ p.style.display = 'none'; }});
    document.querySelectorAll('.goal-side-panel-overlay').forEach(function(o) {{ o.style.display = 'none'; }});
    var isOpen = sidePanel.style.display === 'block';
    if (forceOpen !== undefined) isOpen = !forceOpen;
    if (!isOpen) {{
        sidePanel.style.display = 'block';
        overlay.style.display = 'block';
    }} else {{
        sidePanel.style.display = 'none';
        overlay.style.display = 'none';
    }}
}}

// Stat card detail toggle — expand/collapse detail panel below a clicked stat card
function toggleStatDetail(card) {{
    var sid = card.getAttribute('data-stat-id');
    if (!sid) return;
    var detail = document.getElementById('stat-detail-' + sid);
    var overlay = document.getElementById('stat-detail-overlay');
    if (!detail || !overlay) return;
    var isOpen = detail.style.display === 'block';
    // Close all other stat details first
    document.querySelectorAll('.stat-detail').forEach(function(d) {{ d.style.display = 'none'; }});
    document.querySelectorAll('.stat-card.expanded').forEach(function(c) {{ c.classList.remove('expanded'); }});
    overlay.style.display = 'none';
    if (!isOpen) {{
        detail.style.display = 'block';
        overlay.style.display = 'block';
        card.classList.add('expanded');
    }}
}}

function closeStatDetail() {{
    document.querySelectorAll('.stat-detail').forEach(function(d) {{ d.style.display = 'none'; }});
    document.querySelectorAll('.stat-card.expanded').forEach(function(c) {{ c.classList.remove('expanded'); }});
    var overlay = document.getElementById('stat-detail-overlay');
    if (overlay) overlay.style.display = 'none';
}}

// Auto-refresh the remote index.html so it picks up newly regenerated data
// from the watcher. Only reloads while the tab is visible so we don't
// interrupt a background tab. Full page reload (like the manual refresh) so
// inline scripts and the sticky navbar re-initialise cleanly — no DOM-swap,
// which is what used to break panels below the date bar.
function startAutoRefresh() {{
    if (autoRefreshTimer) {{
        clearInterval(autoRefreshTimer);
        autoRefreshTimer = null;
    }}
    function tick() {{
        try {{
            if (document.visibilityState === 'visible') {{
                console.log('[auto-refresh] tick — reloading dashboard');
                refreshDashboard();
            }}
        }} catch(e) {{
            console.error('[auto-refresh] tick error:', e);
        }}
    }}
    autoRefreshTimer = setInterval(tick, AUTO_REFRESH_MS);
    console.log('[auto-refresh] started — interval ' + AUTO_REFRESH_MS + 'ms');
}}

// Refresh the dashboard — reloads the page so the (possibly regenerated by the
// watcher) index.html loads with fresh data. Fades out before reload so any
// layout shift on the new paint is hidden; sticky navbar state is restored
// immediately on load by the inline script below the navbar HTML.
function refreshDashboard() {{
    sessionStorage.setItem('dash_period', livePeriod);
    sessionStorage.setItem('dash_scroll', window.scrollY);
    sessionStorage.setItem('dash_reload_done', '1');
    var navRefresh = document.querySelector('.nav-refresh');
    if (navRefresh) navRefresh.classList.add('refreshing');
    document.body.style.transition = 'opacity 0.3s ease';
    document.body.style.opacity = '0.5';
    setTimeout(() => {{
        location.reload();
    }}, 2000);
}}

// Chart panel toggle — click header to expand/collapse chart content
function toggleChart(id) {{
    togglePanel(id.replace('chart-', 'chart-content-'), id.replace('chart-', 'chart-arrow-'));
    // Resize chart when shown so Chart.js renders correctly
    const content = document.getElementById(id.replace('chart-', 'chart-content-'));
    if (content.style.display !== 'none' && content.style.display !== '') {{
        setTimeout(() => {{
            if (window.monthlyChart) window.monthlyChart.resize();
        }}, 100);
    }}
}}

</script>

<script>
		if ("serviceWorker" in navigator) {{
			navigator.serviceWorker.register("./service-worker.js", {{ scope: "/" }});
		}}
	</script>
</body>
    <script>
        (function(){{
            var btn = document.getElementById('pwa-install-btn');
            var iosBanner = document.getElementById('pwa-ios-banner');
            var deferredPrompt = null;
            var isIOS = /iPad|iPhone|iPod/.test(navigator.platform) ||
                (navigator.userAgent.includes("Mac") && "ontouchend" in document);
            if (!btn && !iosBanner) return;
            function isShown() {{ return localStorage.getItem('pwa-install-shown') === '1'; }}
            function isStandalone() {{ return window.matchMedia && window.matchMedia('(display-mode: standalone)').matches; }}
            function showIOS() {{ if (!isShown() && !isStandalone() && iosBanner) iosBanner.classList.add('show'); }}
            if (isIOS) {{
                showIOS();
            }} else {{
                window.addEventListener('beforeinstallprompt', function(e) {{
                    e.preventDefault();
                    deferredPrompt = e;
                    if (!isShown() && !isStandalone()) btn.classList.add('show');
                }});
                btn.addEventListener('click', function() {{
                    if (!deferredPrompt) return;
                    deferredPrompt.prompt();
                    deferredPrompt.userChoice.then(function(choice) {{
                        deferredPrompt = null;
                        localStorage.setItem('pwa-install-shown', '1');
                        btn.classList.remove('show');
                    }});
                }});
                if (!isShown() && !isStandalone() && deferredPrompt) btn.classList.add('show');
            }}
            if (iosBanner && isShown()) iosBanner.classList.remove('show');
        }})();
    </script>
    <script>
        // Phase regenerate button — click anytime to regenerate phase data
        (function(){{
            var btn = document.getElementById('phase-regen-btn');
            if (!btn) return;
            btn.disabled = false;
            btn.classList.remove('cooldown');
            btn.title = 'Regenerate phase data';
            btn.addEventListener('click', function() {{
                if (!confirm('Are you sure? This will restart the server and take 10 minutes to refresh.')) return;
                sessionStorage.setItem('dash_regen_phase', '1');
                location.reload();
            }});
        }})();
    </script>
</html>
"""
    return html


GITHUB_PAGES_DIR = PROJECT_ROOT
GITHUB_PAGES_INDEX = GITHUB_PAGES_DIR / "index.html"
FORECAST_SRC = GITHUB_PAGES_DIR / "forecast.html"

def _copy_asset(local_path: Path, dest_dir: Path) -> bool:
    """Copy a local asset file into dest_dir. Returns True if written.

    Skips the write entirely if the destination already has identical bytes,
    so unchanged assets are not re-uploaded on every regeneration.
    """
    if not local_path.exists():
        print(f"WARNING: {local_path} not found, skipping")
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / local_path.name
    if dest.exists() and dest.read_bytes() == local_path.read_bytes():
        print(f"Unchanged: {dest}")
        return False
    dest.write_bytes(local_path.read_bytes())
    print(f"Written: {dest}")
    return True


def publish_github_pages(html: str) -> None:
    """Write dashboard + assets to vault root so GitHub Pages can serve them free.

    Skips writing index.html if the content is identical to what is already on
    disk, so unchanged output is not re-uploaded on every regeneration.
    """
    GITHUB_PAGES_DIR.mkdir(parents=True, exist_ok=True)
    if GITHUB_PAGES_INDEX.exists() and GITHUB_PAGES_INDEX.read_text(encoding="utf-8") == html:
        print(f"Unchanged: {GITHUB_PAGES_INDEX}")
    else:
        GITHUB_PAGES_INDEX.write_text(html, encoding="utf-8")
        print(f"Written: {GITHUB_PAGES_INDEX}")
    media_dir = GITHUB_PAGES_DIR / "media"
    _copy_asset(LOGO_FILE, media_dir)
    _copy_asset(FAVICON_FILE, media_dir)
    _copy_asset(APPLE_TOUCH_ICON_FILE, media_dir)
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
        "confidence_reason": "",
        "total_recent": len(recent),
    }

    goal_results = compute_goal_predictions(goals, entries, now)
    print(f"Goal predictions computed for {len(goal_results)} goals")
    for g in goal_results:
        print(f"  {g['name']}: {g['probability']:.0%} {'BLOCKED' if g['is_blocked'] else ''}")

    # Read forecast.html body (inline so it works on file:// too).
    # Strip the standalone <style> block so it does not override index.html's layout.
    forecast_html = ""
    if FORECAST_SRC.exists():
        _raw = FORECAST_SRC.read_text(encoding="utf-8", errors="replace")
        _m = re.search(r"<body[^>]*>([\s\S]*)<\/body>", _raw, re.I)
        forecast_html = _m.group(1) if _m else _raw
        forecast_html = re.sub(r"<style[\s\S]*?<\/style>", "", forecast_html, flags=re.I).strip()
        # Remove the standalone "7-Agent Forecast" heading from the inline forecast panel
        forecast_html = re.sub(r"<h1[^>]*>7-Agent Forecast[^<]*<\/h1>", "", forecast_html, flags=re.I).strip()
        # Remove the auto-generated disclaimer note
        forecast_html = re.sub(r"<p[^>]*class=\"[^\"]*note[^\"]*\">Generated automatically[^<]*<\/p>", "", forecast_html, flags=re.I).strip()
        print(f"Forecast content inlined: {len(forecast_html):,} chars")
    else:
        print(f"WARNING: {FORECAST_SRC} not found — Forecast panel will be empty")

    # Compute phase transitions from vault log entries
    # Gated to once per week — intensive full-vault scan, results cached.
    cached = _load_phase_state()
    if cached is not None:
        transitions = cached
        print(f"Phase transitions loaded from weekly cache ({len(transitions)} transitions)")
    else:
        all_entries = load_entries(cutoff_days=None)
        print(f"Loaded {len(all_entries)} vault entries for phase transition scan")
        transitions = compute_phase_transitions(all_entries)
        print(f"Phase transitions detected: {len(transitions)}")
        _save_phase_state(transitions)

    html = build_html(entries, phase_info, goals, goal_results, now,
                      forecast_html=forecast_html,
                      transitions=transitions,
                      build_timestamp=build_timestamp)

    # Write dashboard + assets to vault root so GitHub Pages can serve them free.
    publish_github_pages(html)


if __name__ == "__main__":
    main()
