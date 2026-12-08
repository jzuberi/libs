from typing import Dict, Any, List, Literal, Protocol, TypedDict, Optional


# ------------------------------------------------------------
# STATUS
# ------------------------------------------------------------
# "pending" is auto-approved by DataSourceBase.run() — there is
# no human gate in this version. "auto" means the same thing and
# is kept only for existing task dicts.
TaskStatus = Literal[
    "pending",   # auto-approved by run()
    "auto",      # auto-approved (no manual approval)
    "exists",    # already ingested → skip
    "error",     # failed before ingestion → skip
]


# ------------------------------------------------------------
# INDEX PHASE — a record of a downloadable object
# ------------------------------------------------------------
class IndexRecord(TypedDict, total=False):
    """
    One row in the index: something that *could* be downloaded,
    whether or not it has been. Written by the index phase only;
    refreshing the index never downloads anything.

    "source_url" is canonical: the URL the object was found at /
    would be downloaded from. Subclass-specific URLs (House's
    detail_url / transcript_url) live in "metadata", not as
    extra top-level index fields.
    """
    id: str
    title: str
    date: Optional[str]
    source_url: str
    metadata: Dict[str, Any]


class Adapter(Protocol):
    """
    Minimum adapter contract. The base does NOT enforce this —
    adapters are described, not required — but an adapter that
    wants to be usable by generic index/ingest code should
    provide these three methods. describe() is the only one
    DataSourceBase.describe() calls.
    """
    def describe(self) -> Dict[str, Any]: ...
    def fetch(self, url: str) -> str: ...
    def parse_index(self, html: str) -> List[IndexRecord]: ...


# ------------------------------------------------------------
# INGEST PHASE — one task per index record
# ------------------------------------------------------------
class IngestionTask(TypedDict, total=False):
    """
    A single ingestion unit. "id" is required in practice:
    DataSourceBase._validate_task_schema raises if it is missing.
    It must be the same stable id the log record will use.
    """
    id: str
    status: TaskStatus
    metadata: Dict[str, Any]
    destination_info: Dict[str, Any]  # optional; destination is removed from the base
    error: Optional[str]  # only meaningful when status == "error"


# ------------------------------------------------------------
# LOG — item registry (one record per ingested object)
# ------------------------------------------------------------
class LogRecord(TypedDict, total=False):
    """
    Canonical log record. Every datasource writes this shape.
    "description" replaces the old overloaded "text" field.
    "created_at" is set once, at creation, and never overwritten
    by an upsert. "updated_at" is set on every upsert.
    "_reprs" is an open slot dict of multimodal references
    (ids/URLs only, never data): e.g. {"audio": url,
    "audio_id": id-in-audio-datasource}. Keys are not validated
    by the base; each datasource declares its slots in describe().
    """
    id: str
    name: str
    description: str
    metadata: Dict[str, Any]
    _reprs: Dict[str, str]
    created_at: str  # ISO UTC, e.g. "2026-11-07T20:00:00Z"
    updated_at: str  # ISO UTC, last upsert
    source: str      # datasource name
    status: str      # "completed" | "exists" | "error"


# ------------------------------------------------------------
# EVENT LOG — lifecycle events, in-memory only (never persisted)
# ------------------------------------------------------------
class EventLogEntry(TypedDict, total=False):
    id: str
    ts: str  # ISO UTC, when the event happened
    source: str
    event: str  # e.g. "approval_requested", "approved", "applied", "error"
    task_id: Optional[str]
    payload: Dict[str, Any]


# ------------------------------------------------------------
# DESTINATION INFO (kept for existing task dicts; unused by the base)
# ------------------------------------------------------------
class DestinationInfo(TypedDict):
    source_path: str
    subfolder: str
    filename: str
