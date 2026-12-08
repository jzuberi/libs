import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def dense16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def make_item_record(
    id: str,
    name: str,
    description: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    reprs: Optional[Dict[str, str]] = None,
    source: str = "",
    status: str = "completed",
    created_at: Optional[str] = None,
    updated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one canonical log (item registry) record.

    created_at is set once, here, and callers must not overwrite
    it on upsert — see DataSourceBase.ingest_log. updated_at is
    set on every upsert. _reprs defaults to {} (open slots).
    """
    if not id:
        raise ValueError("make_item_record requires a non-empty id")
    now = _utcnow_iso()
    return {
        "id": id,
        "name": name or id,
        "description": description or "",
        "metadata": metadata or {},
        "_reprs": reprs or {},
        "created_at": created_at or now,
        "updated_at": updated_at or now,
        "source": source,
        "status": status,
    }


def make_event_entry(
    source_name: str,
    event_type: str,
    payload: Optional[Dict[str, Any]] = None,
    task_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one event-log entry. Event entries are in-memory
    only (DataSourceBase.get_logs()) — they are never written
    to disk. Only the item registry is persisted.
    """
    ts = _utcnow_iso()
    raw = json.dumps(
        {"source": source_name, "event": event_type, "task_id": task_id, "ts": ts,
         "payload": payload or {}},
        sort_keys=True, default=str,
    )
    return {
        "id": dense16(raw),
        "ts": ts,
        "source": source_name,
        "event": event_type,
        "task_id": task_id,
        "payload": payload or {},
    }


def make_log_entry(source_name: str, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Backward-compatible alias for make_event_entry.

    Old callers passed a whole task dict as payload; that is now
    stored under "payload" instead of being flattened into the
    entry, so event entries never look like item records.
    """
    return make_event_entry(source_name, event_type, payload=payload)
