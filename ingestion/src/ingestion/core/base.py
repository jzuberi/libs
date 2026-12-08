import copy
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .context import ApprovalState, UpdateContext
from .logs import _utcnow_iso, make_event_entry, make_item_record
from .types import IngestionTask
from file_ops import FileOps
from file_ops.utils import normalize_transcript_text

logger = logging.getLogger(__name__)

_DATE_FORMATS = ("%b %d, %Y", "%Y-%m-%d")


def _parse_date(value, record_id, field):
    """Parse a date value; returns None for None, raises on bad input."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
    raise ValueError(
        f"Log record {record_id!r}: field '{field}' is not a recognized date: {value!r} "
        "(expected 'Jan 28, 2026' or '2025-03-04')"
    )


def _metadata_value(rec, field):
    """Return a metadata/top-level field, or None if absent.

    Returns None (does not raise) so retrieve_logs() can sort
    missing values last instead of crashing.
    """
    meta = rec.get("metadata")
    if isinstance(meta, dict) and field in meta:
        return meta[field]
    if field in rec:
        return rec[field]
    return None


class DataSourceBase:
    """
    Base class for ingestion sources.

    Contract (v2 — the concepts agreed 2026-11-07):
    - Two phases. Index = a record of downloadable objects;
      ingest = actually getting one. fetch() is the index/discovery
      phase and must be PURE: no file writes, no downloads, no log
      writes, no sleep. Reading the index/log stores and calling a
      fetcher for discovery is allowed.
    - Log record (item registry) is regularized: id, name,
      description, metadata, _reprs, created_at, updated_at,
      source, status. The id is task-owned: IngestionTask["id"]
      is required, and the log record for that task uses the
      same id. created_at is set once; updated_at is set on
      every upsert. _reprs is an open slot dict of multimodal
      references (ids/URLs only); subclasses declare their
      slots in describe()["reprs"].
    - Only one file is persisted: log_path is the item registry.
      Lifecycle events are in-memory only (get_logs()) and are
      never written to disk. run() returns each task's events
      in its result dict, so a run is self-describing.
    - Index: read_index() / upsert_index_records() on the base,
      keyed by id; refresh logic stays subclass-owned. Index
      records use canonical "source_url"; subclass-specific
      URLs live in metadata.
    - Adapter contract (documented, not enforced — see
      types.Adapter): describe(), fetch(url) -> html,
      parse_index(html) -> list[IndexRecord]. describe()
      only calls describe().
    - Approval is honest auto-approve: "pending" tasks are approved
      by run() itself. There is no human gate in this version.
    - No destination. Subclasses place files themselves in
      apply_update(); finalize() does not call destination.write().
    - Errors are loud and logged: a failing apply_update still
      persists an error event (and an error item record), and the
      context is cleared in a finally block.
    """

    # Subclasses declare their repr slots, e.g. ["audio", "audio_id"].
    repr_slots: List[str] = []

    def __init__(
        self,
        name: str,
        log_path: str,
        index_path: Optional[str] = None,
        fs: Optional[FileOps] = None,
        adapter: Any = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        if not log_path:
            raise ValueError("log_path is required for DataSourceBase")
        self.name = name
        self.log_path = log_path
        self.index_path = index_path
        self.fs = fs or FileOps(Path("./"))
        self.adapter = adapter
        self.config = config or {}
        # Kept for reading old configs only; the base never uses it.
        if "destination" in self.config:
            logger.warning("config['destination'] is ignored: destination was removed from the base")

        self._event_logs: List[Dict[str, Any]] = []
        self._item_records: List[Dict[str, Any]] = []
        # Legacy buffer name, kept so old subclass overrides that
        # read self._logs keep working during migration.
        self._logs = self._event_logs
        self.context = UpdateContext()

    # ------------------------------------------------------------
    # DESCRIPTION — readable without the adapter
    # ------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        adapter_desc: Dict[str, Any] = {}
        if self.adapter is not None:
            if hasattr(self.adapter, "describe"):
                adapter_desc = self.adapter.describe()
            else:
                adapter_desc = {
                    "name": getattr(self.adapter, "name", type(self.adapter).__name__),
                    "base_url": getattr(self.adapter, "base_url", None),
                    "index_url": getattr(self.adapter, "index_url", None),
                }
                adapter_desc = {k: v for k, v in adapter_desc.items() if v is not None}
        return {
            "name": self.name,
            "adapter": adapter_desc,
            "reprs": list(getattr(self, "repr_slots", [])),
            "index_path": getattr(self, "index_path", None),
            "log_path": self.log_path,
            "base_dir": str(getattr(self, "base_dir", "")) or None,
            "modes": getattr(self.adapter, "modes", []) if self.adapter is not None else [],
        }

    # ------------------------------------------------------------
    # FETCH PHASE (must be PURE — see class docstring)
    # ------------------------------------------------------------
    def fetch(self, **kwargs) -> List[IngestionTask]:
        raise NotImplementedError

    # ------------------------------------------------------------
    # MULTI-TASK ORCHESTRATOR
    # ------------------------------------------------------------
    def run(self, **fetch_kwargs) -> List[dict]:
        # fetch() is pure: compare buffer sizes before/after,
        # not absolute sizes — _event_logs persists across runs.
        events_before, items_before = len(self._event_logs), len(self._item_records)
        tasks = self.fetch(**fetch_kwargs)
        if len(self._event_logs) > events_before or len(self._item_records) > items_before:
            logger.warning(
                "fetch() wrote logs (warning_fetch_side_effect): "
                "%d event(s), %d item record(s) buffered by fetch",
                len(self._event_logs) - events_before,
                len(self._item_records) - items_before,
            )
        if isinstance(tasks, dict):
            tasks = [tasks]
        # Loud validation, once, before any task runs.
        for task in tasks:
            self._validate_task_schema(task)
        return [self._run_task(task) for task in tasks]

    def update(self):
        """Refresh the index, then ingest what's new.

        A straightforward, parameterless entry point: the
        no-arguments call a datasource is expected to
        support. Each datasource updates differently, so
        the base class defines the interface only --
        subclasses override this with their own steps
        (e.g. DataSourceEarningsTranscript.update refreshes
        the index, then runs incremental with days_back=2,
        records_per_day=15).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define update()"
        )

    def _events_since(self, start: int) -> List[Dict[str, Any]]:
        return list(self._event_logs[start:])

    def _validate_task_schema(self, task: dict):
        for field in ("id", "status", "metadata"):
            if field not in task or task[field] is None:
                raise ValueError(f"IngestionTask missing required field '{field}': {task}")
        if task["status"] not in ("pending", "auto", "exists", "error"):
            raise ValueError(f"IngestionTask has unknown status {task['status']!r}: {task}")

    # ------------------------------------------------------------
    # PER-TASK LIFECYCLE
    # ------------------------------------------------------------
    def _run_task(self, task: IngestionTask) -> dict:
        event_start = len(self._event_logs)
        status = task.get("status", "pending")
        if status == "exists":
            self.log_event("skip_exists", task_id=task["id"], payload={"task": task})
            return {"status": "skipped", "task": task, "events": self._events_since(event_start)}
        if status == "error":
            self.log_event("error", task_id=task["id"], payload={"task": task})
            return {"status": "error", "task": task, "events": self._events_since(event_start)}

        self.context = UpdateContext()
        self.context.task_id = task["id"]
        self.context.metadata = task.get("metadata", {})
        self.context.destination_info = task.get("destination_info", {})
        try:
            # Honest auto-approve: no human gate in this version.
            self.context.transition(ApprovalState.APPROVED)
            self.log_event("auto_approved", task_id=task["id"], payload={"metadata": self.context.metadata})
            apply_result = self.apply_update()
            self.finalize(apply_result)
            return {"status": "completed", "task": task, "events": self._events_since(event_start)}
        except Exception as e:
            logger.exception("apply_update failed for task %s", task["id"])
            self.context.error = str(e)
            self.log_event("error", task_id=task["id"], payload={"error": str(e), "task": task})
            self._add_item_record(status="error", description=str(e))
            try:
                self.ingest_log()
            except Exception:
                # Persisting the error record itself failed (e.g.
                # the registry write) — nothing more can be
                # recorded for this task, but that must not abort
                # the run with the remaining tasks unrun.
                logger.exception("ingest_log failed for task %s", task["id"])
            return {"status": "error", "task": task, "events": self._events_since(event_start)}
        finally:
            self.context.clear()

    # ------------------------------------------------------------
    # APPROVAL PHASE (kept for compatibility; not a gate)
    # ------------------------------------------------------------
    def request_approval(self, metadata: Dict[str, Any], destination_info: Dict[str, Any]):
        self.context.metadata = metadata or {}
        self.context.destination_info = destination_info or {}
        self.context.transition(ApprovalState.PENDING)
        self.log_event("approval_requested", task_id=self.context.task_id, payload={"metadata": metadata})

    def approve(self):
        self.context.transition(ApprovalState.APPROVED)
        self.log_event("approved", task_id=self.context.task_id, payload={"metadata": self.context.metadata})

    def reject(self, reason: str = ""):
        self.context.transition(ApprovalState.REJECTED)
        self.context.error = reason
        self.log_event("rejected", task_id=self.context.task_id, payload={"reason": reason})
        self.context.clear()

    # ------------------------------------------------------------
    # APPLY PHASE — subclasses must override
    # ------------------------------------------------------------
    def apply_update(self):
        raise NotImplementedError("subclasses must override apply_update()")

    # ------------------------------------------------------------
    # FINALIZE PHASE
    # ------------------------------------------------------------
    def finalize(self, apply_result: Any = None):
        self.context.transition(ApprovalState.APPLIED)
        self.log_event("applied", task_id=self.context.task_id, payload={"metadata": self.context.metadata})
        self._add_item_record(status="completed", apply_result=apply_result)
        self.ingest_log()

    def _reprs_for(self, apply_result: Any = None) -> Dict[str, str]:
        """Repr slots known at ingest time. Default {}.
        House overrides this to fill {"audio": url} from
        normalized.json; Earnings leaves it empty until
        add_repr_audio() fills it later.
        """
        return {}

    def _item_record(self, status: str, description: str = "", apply_result: Any = None) -> Dict[str, Any]:
        """Build the item-registry record for the current task.

        Subclasses may override this to pick name/description from
        their own metadata; the default uses title/name/summary.
        created_at is set here and never overwritten on upsert.
        """
        meta = self.context.metadata
        return make_item_record(
            id=self.context.task_id,
            name=meta.get("title") or meta.get("name") or self.context.task_id,
            description=description or meta.get("description") or meta.get("summary") or "",
            metadata=dict(meta),
            reprs=self._reprs_for(apply_result),
            source=self.name,
            status=status,
        )

    def _add_item_record(self, status: str, description: str = "", apply_result: Any = None):
        self._item_records.append(self._item_record(status, description, apply_result))

    # ------------------------------------------------------------
    # LOGGING — item registry is the only persisted file;
    # events are in-memory only (get_logs())
    # ------------------------------------------------------------
    def log_event(self, event_type: str, task_id: Optional[str] = None, payload: Optional[Dict[str, Any]] = None):
        entry = make_event_entry(self.name, event_type, payload=payload, task_id=task_id or self.context.task_id or None)
        self._event_logs.append(entry)

    def _append_log(self, entry: Dict[str, Any]):
        self._event_logs.append(entry)

    def add_log(self, entry: Dict[str, Any]):
        self._event_logs.append(entry)

    def add_item_record(self, record: Dict[str, Any]):
        self._item_records.append(record)

    def ingest_log(self):
        """Persist pending item records to log_path (the registry).

        created_at is never overwritten: an existing record keeps
        its original created_at on upsert. updated_at is set to
        now on every upsert. _reprs are merged, not replaced:
        a re-ingest with {} must not wipe an audio_id added
        later via set_repr(). metadata is merged the same way:
        a re-ingest must not wipe editorial values added later
        (display_name, event_desc) — the ingest never writes
        those keys, so old keys survive and new keys win.
        """
        if not self._item_records:
            return
        existing = {}
        try:
            for rec in self.fs.read_json(self.log_path):
                if isinstance(rec, dict) and rec.get("id"):
                    existing[rec["id"]] = rec
        except Exception:
            existing = {}
        now = _utcnow_iso()
        records = []
        for rec in self._item_records:
            if not isinstance(rec, dict) or not rec.get("id"):
                raise ValueError(f"item record missing required field 'id': {rec}")
            old = existing.get(rec["id"])
            if old:
                if old.get("created_at") or old.get("ts"):
                    rec["created_at"] = old.get("created_at") or old.get("ts")
                merged_reprs = dict(old.get("_reprs") or {})
                merged_reprs.update(rec.get("_reprs") or {})
                rec["_reprs"] = merged_reprs
                merged_metadata = dict(old.get("metadata") or {})
                merged_metadata.update(rec.get("metadata") or {})
                rec["metadata"] = merged_metadata
            rec["updated_at"] = now
            records.append(rec)
        self.fs.upsert_json_records(self.log_path, records, key="id")
        self._item_records = []

    def _persist_items(self):
        self.ingest_log()

    def get_logs(self):
        return list(self._event_logs)

    # ------------------------------------------------------------
    # RETRIEVE — item registry only
    # ------------------------------------------------------------
    def retrieve_logs(
        self,
        filter: dict = None,
        sort_by: Optional[str] = "date",
        reverse: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Load item records from log_path and normalize them to the
        canonical shape (id, name, description, metadata, _reprs,
        created_at, updated_at, source, status). Old records
        missing a field are backfilled: description from "text" /
        metadata description / summary, created_at from "ts",
        updated_at from created_at, status from "event"
        (applied/completed -> completed, error -> error), name
        from metadata title when the stored name is missing or
        is just the id. Legacy event fields (ts, event, text,
        title) are consumed here and do NOT pass through —
        otherwise retrieve_logs() returns a half-old, half-new
        record. Nothing here mutates the file.
        """
        records = self.fs.read_json(self.log_path)
        if isinstance(records, dict):
            records = list(records.values())
        normalized = []
        for rec in records:
            if "id" not in rec:
                raise ValueError(f"Log record missing required field 'id': {rec}")
            meta = rec.get("metadata") or {}
            created_at = rec.get("created_at") or rec.get("ts")
            name = rec.get("name")
            if not name or name == rec["id"]:
                name = (
                    meta.get("title") or meta.get("name")
                    or rec.get("title") or rec["id"]
                )
            description = (
                rec.get("description") or rec.get("text")
                or meta.get("description") or meta.get("summary") or ""
            )
            status = rec.get("status") or ""
            if not status:
                status = {"completed": "completed", "applied": "completed",
                          "error": "error"}.get(rec.get("event"), "")
            normalized.append({
                "id": rec["id"],
                "name": name,
                "description": description,
                "metadata": meta,
                "_reprs": rec.get("_reprs") or {},
                "created_at": created_at,
                "updated_at": rec.get("updated_at") or created_at,
                "source": rec.get("source") or self.name,
                "status": status,
                **{k: v for k, v in rec.items()
                   if k not in ("id", "name", "description", "metadata", "_reprs",
                                "created_at", "updated_at", "source", "status",
                                "ts", "event", "text", "title")},
            })
        records = normalized
        if filter:
            for k, v in filter.items():
                records = [r for r in records if self._match_record(r, k, v)]
        if sort_by is not None:
            valued, missing = [], []
            for rec in records:
                value = _metadata_value(rec, sort_by)
                if value is None:
                    missing.append(rec)
                    continue
                if sort_by == "date":
                    value = _parse_date(value, rec.get("id"), sort_by)
                    if value is None:
                        missing.append(rec)
                        continue
                valued.append((value, rec))
            valued.sort(key=lambda pair: pair[0], reverse=reverse)
            records = [rec for _, rec in valued] + missing
        return records

    @staticmethod
    def _match_record(rec, key, value):
        if key in rec and rec[key] == value:
            return True
        meta = rec.get("metadata")
        return isinstance(meta, dict) and meta.get(key) == value

    def retrieve_log(self, filter: dict) -> Optional[Dict[str, Any]]:
        """Return the FIRST matching record, or None."""
        records = self.retrieve_logs()
        for rec in records:
            if all(self._match_record(rec, k, v) for k, v in filter.items()):
                return rec
        return None

    def _metadata_extension(self, log_record):
        """Computed fields added by subclasses, e.g. House's
        has_transcript / has_audio_repr. Default {}. Subclasses
        override THIS, not get_log_metadata() — the base stays
        canonical (copy + flatten, no mutation).
        """
        return {}

    def get_log_metadata(self, log_record):
        """Return a copy with metadata flattened in, plus the
        subclass's _metadata_extension(). Does NOT mutate input."""
        out = copy.deepcopy(log_record)
        meta = out.get("metadata") or {}
        if isinstance(meta, dict):
            for k, v in meta.items():
                out.setdefault(k, v)
        out.update(self._metadata_extension(out))
        return out

    # ------------------------------------------------------------
    # TRANSCRIPT READ
    # ------------------------------------------------------------
    def get_transcript(self, transcript_id):
        """Transcript turns for one transcript, plus metadata.

        The single read contract every project flows through:
        returns (records, meta), records a list of {id, speaker,
        content} dicts. Subclasses implement
        _get_transcript_records(transcript_id), which returns the
        raw pair (or None); the base normalizes every record's
        content for common misformatting (see
        file_ops.utils.normalize_transcript_text), so every reader
        — engine, notebook, migration, future project — sees clean
        text regardless of what the datasource stored. The stored
        data is never modified: normalization runs on the
        in-memory records only, and it is idempotent, so calling
        it twice (or on already-clean text) changes nothing.

        Only str contents are normalized; a record without a str
        content, or a non-dict record, passes through untouched.
        Metadata is returned exactly as the subclass produced it.
        """
        result = self._get_transcript_records(transcript_id)
        if result is None:
            return None
        transcript, metadata = result
        for rec in transcript:
            if isinstance(rec, dict) and isinstance(rec.get("content"), str):
                rec["content"] = normalize_transcript_text(rec["content"])
        return (transcript, metadata)

    def _get_transcript_records(self, transcript_id):
        """Hook: return (records, meta) for one transcript, or None.

        Subclasses implement this; get_transcript() wraps it with
        the normalization. Records are {id, speaker, content}
        dicts; meta is the transcript's metadata dict.
        """
        raise NotImplementedError(
            "_get_transcript_records is implemented per datasource"
        )

    # ------------------------------------------------------------
    # _REPR HELPERS
    # ------------------------------------------------------------
    def get_repr(self, log_id, kind: str) -> str:
        log = self.retrieve_log({"id": log_id})
        if not log:
            return ""
        return (log.get("_reprs") or {}).get(kind, "") or ""

    def has_repr(self, log_id, kind: str) -> bool:
        return len(self.get_repr(log_id, kind)) > 5

    def set_repr(self, log_id, kind: str, value: str):
        """Set one _repr slot, creating _reprs if missing.
        Also bumps updated_at via edit_log()."""
        log = self.retrieve_log({"id": log_id})
        if not log:
            raise ValueError("no record found for " + str(log_id))
        reprs = dict(log.get("_reprs") or {})
        reprs[kind] = value
        log["_reprs"] = reprs
        log["updated_at"] = _utcnow_iso()
        self.fs.upsert_json_records(self.log_path, [log], key="id")
        return log

    # ------------------------------------------------------------
    # INDEX HELPERS
    # ------------------------------------------------------------
    def read_index(self) -> List[Dict[str, Any]]:
        """Load index records ([] if no index_path / no file).

        Legacy dict indexes ({video_id: record}) are converted
        to a list on read; the next upsert writes the list form.
        """
        if not getattr(self, "index_path", None):
            return []
        try:
            records = self.fs.read_json(self.index_path)
        except Exception:
            return []
        if isinstance(records, dict):
            records = list(records.values())
        out = []
        for r in records:
            if not isinstance(r, dict):
                continue
            # Legacy index records keyed by video_id / event_id
            # have no "id".
            if not r.get("id") and r.get("video_id"):
                r = {**r, "id": r["video_id"]}
            if not r.get("id") and r.get("event_id") is not None:
                r = {**r, "id": r["event_id"]}
            if r.get("id"):
                out.append(r)
        return out

    def upsert_index_records(self, records: List[Dict[str, Any]]):
        """Upsert index records by id. Refresh never downloads;
        this is the only index write the base provides.

        Reads the existing index through read_index() first,
        so legacy records with no "id" (event_id / video_id
        keyed) are normalized before the merge — passing them
        straight to fs.upsert_json_records() crashes with
        KeyError: 'id' on the existing file's records.
        """
        if not getattr(self, "index_path", None):
            raise ValueError("upsert_index_records requires index_path")
        for rec in records:
            if not isinstance(rec, dict) or not rec.get("id"):
                raise ValueError(f"index record missing required field 'id': {rec}")
            if "source_url" not in rec and "detail_url" not in (rec.get("metadata") or {}):
                logger.warning("index record %s has no source_url", rec["id"])
        existing = {r["id"]: r for r in self.read_index()}
        for rec in records:
            existing[rec["id"]] = rec
        self.fs.write_json(self.index_path, list(existing.values()))

    def query_datasource(self, filter: dict) -> List[Dict[str, Any]]:
        records = self.retrieve_logs()
        return [self.get_log_metadata(r) for r in records
                if all(self._match_record(self.get_log_metadata(r), k, v) for k, v in filter.items())]

    def edit_log(self, log_id, keys, value):
        """Set a nested value. Intermediate keys must exist and
        be dicts; the leaf key MAY be new (that's how _repr
        slots like audio_id are added for the first time).
        Bumps updated_at."""
        log = self.retrieve_log({"id": log_id})
        if not log:
            raise ValueError("no record found for " + str(log_id))
        curr = log
        for key in keys[:-1]:
            if key not in curr or not isinstance(curr[key], dict):
                raise ValueError(f"edit_log: key path {keys!r} not found in log {log_id!r}")
            curr = curr[key]
        curr[keys[-1]] = value
        log["updated_at"] = _utcnow_iso()
        self.fs.upsert_json_records(self.log_path, [log], key="id")
        return log
