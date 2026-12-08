"""Thread digest: the whole picture of a project's day's work, in one call.

`digest(disc)` is the application layer's first function and the
Streamlit app's first screen (the doorway: a user or an agent reads
the project's state through this, not through the engine's
internals). It is a pure function: one call takes a disc and returns
a plain dict (JSON-able) — it reads the evaluation and the workflow,
and it writes nothing.

Sections (each grounded in the evaluation API):
- new_threads: the review queue — threads awaiting a review
  decision (stage unreviewed or viewed, unmodified, active). This
  is the review_threads slice, read via
  review_threads(log_views=False) (see below).
- rejected: rejected threads grouped by reason, largest group
  first, each entry carrying its dialogue, quote, and stored
  judgement (reason + note) — the future draft step's input.
  Unconsumed rejections only: a rejection that already motivated
  an implemented proposal has been addressed and leaves the
  review (review_rejections' default).
- deferred: threads deferred from review, for revisiting
  (get_deferred_threads).
- ignored: threads the system retired on its own — their only
  rejection is the background reason overlaps_pursued, applied
  when a pursued thread absorbs their turns. Never human-judged,
  invisible in the normal rejection review. A thread with both a
  human rejection and an overlap appears under rejected, not here.
- ready_for_audio: threads ready for audio (get_audio_threads).
- ready_for_assets: threads ready for assets (get_asset_threads).
- characteristics_implications: one record per rejection reason —
  the reason, the characteristic it maps to (or None), the
  characteristics version, and the originating event ids. That is
  the check_characteristics_change input minus `changes`: the
  draft step supplies the changes and calls the check. The digest
  surfaces the implication; it does not resolve it, and it never
  drafts.

Every thread summary carries its stage, modified flag, and
next_step from the workflow model (disc.workflow via
thread_workflow.next_step) — the digest READS the workflow, it
never re-encodes the state machine. When the disc carries no
workflow, next_step is None everywhere and the top-level
"workflow" record says so explicitly; the sections are still
built.

Read-only, deliberately: the digest reads the review slice via
review_threads(log_views=False) — the same slice, no view events
logged. A digest call is not a user viewing a thread (in
Streamlit the digest runs on every render), and a thread whose
view is not logged is not treated as viewed: stage is derived
from events, so it stays in the review slice. Views are logged
when the user actually opens a thread, not when the digest
renders. The stage lookups (_stage_inputs/_stage_of) are shared
across sections, so one digest call is a handful of reads, not
one per thread.

Sections overlap by design, because the system's own slices do: a
viewed, unmodified thread is both awaiting review (new_threads)
and ready for audio (ready_for_audio). The counts count section
membership, not distinct threads.

Limits: `limit` (default 20, the system's review batch size)
bounds the thread slices; `rejection_limit` (default 100) bounds
the rejection entries, because the reason groups are the loop's
input and truncating a cluster's tail hides the work. Neither
limit is a window: rejections are all unconsumed rejections,
however old.
"""

from datetime import datetime, timezone

from thread_workflow import next_step as _workflow_next_step


def digest(disc, limit=20, rejection_limit=100):
    """The whole picture of one project's day's work, as a plain dict.

    disc: a disc engine — duck-typed on disc.evaluation (the
    ThreadEvaluation), disc.workflow (the parsed workflow dict, or
    absent), disc.workflow_version, and disc.name. Returns a
    JSON-able dict with counts, the workflow record, and the
    sections listed in the module docstring. Writes nothing.
    """
    ev = disc.evaluation
    workflow = getattr(disc, "workflow", None)
    workflow_version = getattr(disc, "workflow_version", None)

    # One read of everything stage derivation needs, shared across
    # the sections (the evaluation's own slice methods do the same).
    actions_by_thread, audio_ids, asset_ids, modified_ids = ev._stage_inputs()

    def _stage(thread_id):
        return ev._stage_of(thread_id, actions_by_thread, audio_ids, asset_ids)

    def _next_step(stage, modified):
        if workflow is None:
            return None
        return _workflow_next_step(workflow, stage, modified)

    def _summary(thread):
        tid = thread["id"]
        stage = _stage(tid)
        modified = tid in modified_ids
        return {
            "id": tid,
            "transcript_id": thread.get("transcript_id"),
            "thread_title": thread.get("thread_title"),
            "quote": thread.get("quote"),
            "score": thread.get("score"),
            "stage": stage,
            "modified": modified,
            "next_step": _next_step(stage, modified),
        }

    # new_threads: the review_threads slice, read without logging
    # views — a digest call is not a user viewing a thread.
    new_threads = [
        _summary(t) for t in ev.review_threads(limit=limit, log_views=False)
    ]

    deferred = [_summary(t) for t in ev.get_deferred_threads(limit=limit)]
    ready_for_audio = [_summary(t) for t in ev.get_audio_threads(limit=limit)]
    ready_for_assets = [_summary(t) for t in ev.get_asset_threads(limit=limit)]

    # rejected: review_rejections with dialogue, grouped by reason.
    # The RejectionReview groups dict is keyed by reason with None
    # for note-only — not JSON-safe as dict keys — so the digest
    # carries the groups as a list, largest first (the review's
    # order).
    review = ev.review_rejections(include_dialogue=True, limit=rejection_limit)
    rejected_groups = []
    for reason, entries in review.groups.items():
        group_threads = []
        for e in entries:
            tid = e["thread_id"]
            stage = _stage(tid)
            modified = tid in modified_ids
            group_threads.append({
                "event_id": e["event_id"],
                "thread_id": tid,
                "transcript_id": e.get("transcript_id"),
                "thread_title": e.get("thread_title"),
                "quote": e.get("quote"),
                "score": e.get("score"),
                "reason": e.get("reason"),
                "reason_description": e.get("reason_description"),
                "note": e.get("note"),
                "timestamp": e.get("timestamp"),
                "evaluator": e.get("evaluator"),
                "batch_id": e.get("batch_id"),
                "thread_missing": e.get("thread_missing"),
                "dialogue": e.get("dialogue"),
                "stage": stage,
                "modified": modified,
                "next_step": _next_step(stage, modified),
            })
        rejected_groups.append({
            "reason": reason,
            "reason_description": entries[0].get("reason_description") if entries else None,
            "count": len(entries),
            "event_ids": [e["event_id"] for e in entries],
            "thread_ids": [e["thread_id"] for e in entries],
            "threads": group_threads,
        })

    # ignored: overlap-retired threads — their only rejection is the
    # background reason overlaps_pursued. One read of all reject
    # events, split by reason; a thread with a human rejection as
    # well stays under rejected.
    reject_events = ev.get_evaluations(action="reject")
    human_ids = {
        e["thread_id"] for e in reject_events
        if e.get("reason") != "overlaps_pursued"
    }
    latest_overlap = {}
    for e in reject_events:
        if e.get("reason") == "overlaps_pursued":
            latest_overlap[e["thread_id"]] = e
    ignored = []
    for tid, e in latest_overlap.items():
        if tid in human_ids:
            continue
        thread = ev.thread_store.get_thread(tid)
        stage = _stage(tid)
        modified = tid in modified_ids
        ignored.append({
            "thread_id": tid,
            "thread_title": thread.get("thread_title") if thread else None,
            "quote": thread.get("quote") if thread else None,
            "score": e.get("score"),
            "reason": "overlaps_pursued",
            "event_id": e.get("event_id"),
            "timestamp": e.get("timestamp"),
            "thread_missing": thread is None,
            "stage": stage,
            "modified": modified,
            "next_step": _next_step(stage, modified),
        })
    ignored.sort(key=lambda e: e.get("timestamp") or "", reverse=True)

    # characteristics_implications: one record per rejection reason —
    # the check_characteristics_change input minus `changes`.
    implications = []
    for group in rejected_groups:
        reason = group["reason"]
        characteristic = None
        if reason is not None:
            characteristic = (
                ev.EVALUATION_REASONS.get(reason) or {}
            ).get("maps_to")
        implications.append({
            "reason": reason,
            "reason_description": group["reason_description"],
            "characteristic": characteristic,
            "characteristics_version": ev.characteristics_version,
            "event_ids": group["event_ids"],
            "thread_ids": group["thread_ids"],
            "count": group["count"],
        })

    return {
        "project": getattr(disc, "name", None),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "new_threads": len(new_threads),
            "rejected": sum(g["count"] for g in rejected_groups),
            "rejected_groups": len(rejected_groups),
            "deferred": len(deferred),
            "ignored": len(ignored),
            "ready_for_audio": len(ready_for_audio),
            "ready_for_assets": len(ready_for_assets),
            "characteristics_implications": len(implications),
        },
        "workflow": {
            "loaded": workflow is not None,
            "version": workflow_version,
        },
        "new_threads": new_threads,
        "rejected": {
            "total": sum(g["count"] for g in rejected_groups),
            "groups": rejected_groups,
        },
        "deferred": deferred,
        "ignored": ignored,
        "ready_for_audio": ready_for_audio,
        "ready_for_assets": ready_for_assets,
        "characteristics_implications": implications,
    }
