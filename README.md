# injestion — 7-Agent Ingestion Pipeline

[![View Dashboard](https://img.shields.io/badge/Live%20Dashboard-seedaiuk.github.io/dash-blue?logo=google-chrome&style=flat-square)](https://seedaiuk.github.io/dash/)

<svg width="48" height="48" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" style="vertical-align: middle; margin-right: 12px;">
  <rect width="24" height="24" rx="6" fill="#0f172a"/>
  <path d="M12 6L18 12L12 18L6 12Z" fill="#11585b"/>
  <circle cx="12" cy="12" r="2" fill="#ffffff"/>
</svg>

`main.py` is the daily ingestion orchestrator for the 7-Agent vault. It pulls events from Google Calendar, Google Tasks, YouTube (liked videos), and local iPhone media/chat photos, classifies them into the 7-Agent node map, deduplicates against the Obsidian Vault, and writes new entries as markdown log files. It also auto-populates daily **Baseline** and **Hygiene** entries once you've entered Phase 2.

---

## What it does, step by step

| Stage | What happens |
|---|---|
| **1. Load context** | Reads agent dictionary and cross-referencing context (goals, recovery tiers, gate keep phases, predictive nodes) from the SeedAI docs. |
| **2. Sign in to Google** | Optional OAuth for Calendar, Tasks, and YouTube. If credentials are missing or expired, the pipeline continues without Google sources — it does not crash. |
| **3. Fetch events** | Pulls calendar events (past + upcoming), completed tasks, liked YouTube videos, and local chat media photos. Each source reports its own count; a failure in one source does not stop the others. |
| **4. Classify events** | Sends each event through the AI gateway to map it to an Agent/Node pair (e.g. Agent 2 / Biological / Hygiene). If the AI gateway isn't configured, classification is skipped. |
| **5. Deduplicate** | Scans the existing vault and skips any event already logged (matched by a stable native ID). Changed events are overwritten in place. |
| **6. Auto-populate Baseline** | From the Phase 2 start date onward, creates one daily entry per Baseline event type (Kitchen Surfaces/Sink, Put away washing, Windows opened, Washing up, Living room and bedroom cleaned, Bed made, Tidied flat and aired windows, Morning routine and ventilation completed, Bedroom tidied, Windows cycled, Trash). Skips any that already exist for today. |
| **7. Auto-populate Hygiene** | From the Phase 2 start date onward, creates one daily entry per Hygiene event type (Brushed teeth, Nivea Moisturiser to negate itchiness, Shaved, Shower). Haircut is intentionally excluded — log that manually. Skips any that already exist for today. |
| **8. Backfill (one-time)** | On first run after setup, creates missing Baseline and Hygiene entries for every day from the Phase 2 start date through today. After that, it finds nothing left to backfill. |
| **9. Write vault files** | Each new entry becomes a markdown file under `logs/<Agent>/<Node>/` with YAML frontmatter (datetime, agent, node, event, status, friction, etc.). |
| **10. Generate dashboard** | Runs `dashboard.py` to rebuild the predictive dashboard HTML at `C:\Users\vivobook\Projects\dash\index.html`. |
| **11. Commit & push** | Commits the dashboard to the Obsidian Vault git repo and attempts to push. If there's no remote configured in the vault directory, the push is skipped non-fatally — push manually from the `dash/` folder instead. |

---

## Design principles

- **Fail-proof**: Every external dependency (OAuth, Calendar, Tasks, YouTube, media scan, AI classification, git) is wrapped in its own try/except. If one source fails, the pipeline logs the error and continues. A single bad source never kills the whole run.
- **Idempotent**: Running `main.py` multiple times on the same day creates no duplicate entries. Daily Baseline/Hygiene entries and the one-time backfill both check against existing vault entries before writing.
- **Phase 2-gated**: Baseline and Hygiene auto-population only starts after the Temporal agent's "Phase 2" milestone entry exists in the vault (`logs/7_Temporal/Epochs/`). Before that, those steps are skipped.
- **No manual edits**: Per vault Rule 1, `.md` files inside `logs/` are never edited by hand — they're always written through `log_event.py` or this pipeline.

---

## How to run

```
cd C:\Users\vivobook\Projects\injestion
python main.py
```

- **Single run**: fetches, classifies, dedupes, writes, generates dashboard, commits.
- **Watch mode** (`python main.py --watch`): runs once, then repeats every 3 hours.

---

## Files in this folder

| File | Purpose |
|---|---|
| `main.py` | This orchestrator. |
| `baseline.py` | Daily Baseline population logic (Phase 2-gated, duplicate-checked, backfill-capable). |
| `hygiene.py` | Daily Hygiene population logic (Phase 2-gated, duplicate-checked, backfill-capable). |
| `config.py` | Paths, timezone (Europe/London), calendar lookahead/lookback, OAuth scopes. |
| `classification.py` | Agent/Node classification using the AI gateway or keyword fallback. |
| `vault_writer.py` | Vault log file writing, deduplication scanning, frontmatter reading. |
| `fetchers.py` | Google Calendar, Tasks, and local media scanning. |
| `fetch_youtube.py` | YouTube liked-video history. |
| `exif.py` / `vision.py` | Photo EXIF extraction and AI image description. |
| `README.md` | This document — updated by `main.py` after each run (see below). |

---

## What `main.py` updates in this README

After every run, `main.py` appends a run summary to the **Recent Runs** section below, recording the timestamp, total vault entries, new rows written, unchanged rows skipped, and any failures. This gives you a running log of what each run did without having to read through console output.

---

## Recent Runs
- 2026-12-05 08:23 — 346 total entries, 0 new, 128 updated, 218 unchanged
- 2026-12-05 08:17 — 346 total entries, 0 new, 128 updated, 218 unchanged
- 2026-12-05 08:08 — 346 total entries, 0 new, 128 updated, 218 unchanged
- 2026-12-05 08:04 — 346 total entries, 1 new, 128 updated, 217 unchanged
- 2026-12-05 07:56 — 345 total entries, 0 new, 128 updated, 217 unchanged
- 2026-12-05 07:43 — 345 total entries, 1 new, 127 updated, 217 unchanged
