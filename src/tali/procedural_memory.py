from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from tali.db import Database
from tali.tools.protocol import ToolCall


def normalize_trigger(text: str) -> str:
    return " ".join(text.strip().lower().split())


def collect_procedure_from_run(db: Database, run_id: str) -> list[dict[str, Any]]:
    """Extract an ordered, deduplicated tool procedure from a successful run."""
    events = db.fetch_task_events_for_run(run_id)
    procedure: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in events:
        if event["event_type"] != "tool_call":
            continue
        try:
            payload = json.loads(event["payload"] or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        name = payload.get("name") or payload.get("tool_name")
        args = payload.get("args") or payload.get("tool_args") or {}
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(args, dict):
            args = {}
        signature = json.dumps({"name": name, "args": args}, sort_keys=True)
        if signature in seen:
            continue
        seen.add(signature)
        procedure.append({"tool_name": name, "tool_args": args})
    return procedure


def find_replayable_skill(db: Database, user_input: str) -> dict[str, Any] | None:
    trigger = normalize_trigger(user_input)
    candidates = []
    for row in db.list_skills():
        row_trigger = normalize_trigger(str(row["trigger"] or ""))
        if not row_trigger:
            continue
        if row_trigger == trigger or row_trigger in trigger or trigger in row_trigger:
            try:
                steps = json.loads(row["steps"] or "[]")
            except json.JSONDecodeError:
                steps = []
            if not isinstance(steps, list) or not steps:
                continue
            if not all(isinstance(step, dict) and step.get("tool_name") for step in steps):
                continue
            success = int(row["success_count"] or 0)
            failure = int(row["failure_count"] or 0)
            candidates.append((success - failure, success, row))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    row = candidates[0][2]
    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "trigger": str(row["trigger"]),
        "steps": json.loads(row["steps"] or "[]"),
        "success_count": int(row["success_count"] or 0),
    }


def skill_quality(row: Any) -> int:
    return int(row["success_count"] or 0) - int(row["failure_count"] or 0)


def prune_skills(db: Database, max_skills: int = 50, min_net_success: int = -3) -> list[str]:
    """Retain high-quality procedural skills and remove low-value ones."""
    removed: list[str] = []
    skills = list(db.list_skills())
    candidates = [row for row in skills if skill_quality(row) < min_net_success]
    remaining = [row for row in skills if row not in candidates]
    if len(remaining) > max_skills:
        ordered = sorted(remaining, key=skill_quality)
        extra = ordered[: len(remaining) - max_skills]
        candidates.extend(extra)
        remaining = [row for row in remaining if row not in extra]
    for row in candidates:
        db.delete_skill(str(row["id"]))
        removed.append(str(row["name"]))
    return removed


def induce_skill_from_run(
    db: Database,
    run_id: str,
    user_prompt: str,
    *,
    min_tools: int = 1,
    max_skills: int = 50,
) -> dict[str, Any] | None:
    run = db.fetch_run(run_id)
    if not run or str(run["status"]) != "done":
        return None
    procedure = collect_procedure_from_run(db, run_id)
    if len(procedure) < min_tools:
        return None
    trigger = normalize_trigger(user_prompt)
    name = f"proc_{uuid.uuid4().hex[:8]}"
    # Avoid duplicate triggers: update success instead of duplicating.
    for row in db.list_skills():
        if normalize_trigger(str(row["trigger"] or "")) == trigger:
            return None
    skill_id = str(uuid.uuid4())
    db.insert_skill(
        skill_id=skill_id,
        name=name,
        trigger=trigger,
        steps=json.dumps(procedure),
        created_at=datetime.utcnow().isoformat(),
        source_ref=run_id,
    )
    prune_skills(db, max_skills=max_skills)
    return {"id": skill_id, "name": name, "trigger": trigger, "steps": procedure}


def replay_skill(tool_runner: Any, skill: dict[str, Any], prompt_fn: Any) -> tuple[bool, list[Any], list[Any]]:
    tool_results: list[Any] = []
    tool_records: list[Any] = []
    for step in skill.get("steps", []):
        if not isinstance(step, dict):
            return False, tool_results, tool_records
        name = step.get("tool_name")
        args = step.get("tool_args") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return False, tool_results, tool_records
        from tali.tools.protocol import ToolCall

        call = ToolCall(id=f"replay_{uuid.uuid4().hex}", name=name, args=args, purpose="procedural_replay")
        results, records = tool_runner.run([call], prompt_fn=prompt_fn)
        tool_results.extend(results)
        tool_records.extend(records)
        if not results or any(getattr(r, "status", None) != "ok" for r in results):
            return False, tool_results, tool_records
    return True, tool_results, tool_records