# 7-Agent Vault — Log Guardrails

## Rule 1: NEVER manually create or edit `.md` files inside `logs/`

Always create or modify log entries by executing the logger helper:

```text
python scripts/log_event.py --agent <Agent> --node <Node> --event <Event>
    [--agent-number N] [--datetime "YYYY-MM-DD HH:MM[:SS]"]
    [--event-value V] [--event-metric M] [--status S] [--friction 1-5]
    [--vault-root <path>]
```

Manual file creation or editing inside `logs/` bypasses validation of the
Agent/Node pair against the canonical node map (`scripts/seven_agent.py`) and
risks corrupting the per-node folder structure and YAML frontmatter schema.

## Rule 2: NEVER read entire Agent or Node directories into context

Always inspect specific log entries using `rg` (ripgrep) or a targeted Python
query script against `logs/`, rather than reading a whole
`logs/<Agent>/<Node>/` directory. Directories grow large — especially
`2_Biological/Telemetry` — and reading them wholesale bloats context without
adding signal.

---

## Canonical Agent -> Node map

Source of truth: `scripts/seven_agent.py` (mirrors
`C:/Users/vivobook/Projects/SeedAI/core/docs/agents/agent_*.md`).

| Agent folder | Valid nodes |
|---|---|
| `0_Horizon` | Logic Filter, Goals, Phase Transition |
| `1_Environmental` | Baseline, Baseline Maintenance, Relocation |
| `2_Biological` | Exercise, Hydration, Food, Telemetry, Hygiene, Night Reset |
| `3_Cognitive` | System Heat, Decision Fatigue, Safe Mode, 7Agent, Relaxation, Entertainment |
| `4_Financial` | TradingAI, Procurement, Grocery Management, Revenue |
| `5_Pending` | Task Sequencing, Scheduling, Queue |
| `6_Social` | Interpersonal, Institutional |
| `7_Temporal` | Epochs, Momentum |

Log entries whose Agent/Node pair does not match the map cleanly live in
`logs/Unclassified/`.

## Migration provenance

Source CSV: `C:/Users/vivobook/Projects/SeedAI/darren/data/log_master.csv` (1673 rows,
9 columns: DateTime, AgentNumber, AgentName, AgentNode, Event, EventValue,
EventMetric, Status, Friction). Migrated with `scripts/migrate_csv.py`; every
row became `logs/<Agent>/<Node>/YYYY-MM-DD_HHMMSS_<slug>.md` with all columns
in YAML frontmatter plus flat top-level `agent` and `node` fields.
