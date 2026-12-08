"""Thread session: the application layer over a disc engine.

The session is the doorway of a user (or an agent) into the data
model — if something is not possible from within the session, it
is not possible for the user. The session owns three things the
engine does not: session state (which threads were viewed in
this sitting, the current thread, the current batch, a pending
prompt), validation (the workflow's available transitions, the
viewed-this-session gate, and the needs a transition declares),
and applying transitions (calling the engine/evaluation and
logging the event). Streamlit is the human client over this
layer, the notebook loop below is the stopgap client, and a
concierge agent is a future client — all three read the same
session, so one vocabulary serves them all.

The session is the ATTENTION thing. start_session(disc) creates
only the attention context (empty — no batch fetched). A batch
is explicitly asked for (next_batch, with sort/limit/section);
the batch is the work unit within the session, and the sitting
spans batches. The viewed set spans the sitting too: a thread
viewed in batch 1 does not need re-opening in batch 2.

Every call returns a structured response dict AND prints a
short human summary rendered from that same dict — one source
of truth, two renderings. The response also says what can be
done next and how to ask for it, including on failures: a
rejection that cannot happen says how to fix it, not just that
it failed. A call with everything it needs runs; a call missing
required params prompts for them (the session holds the pending
action and the params collected so far; each answer fills one
param and the response prompts for the next). Optional params
are skippable by passing None (or typing 'skip' in the loop).
The prompt lists ALL missing params but asks for the next one.

The gate: a decision (reject, modify, defer, make_audio,
prepare, make_asset) requires the thread to have been viewed in THIS
session. The workflow's available transitions are enforced too
— a transition the workflow does not offer from the thread's
stage raises, naming the stage and what is available. Neither
is enforced for reads (a batch, a summary, an expand — expand
opens the thread, which is itself the view).

Modify applies ONE change per call (one field/action/value
triple); the library's batch modify_thread still takes a list
for programmatic use. The prompt flow walks field -> action ->
value, offering the approved list at each step, read from the
disc's MODIFY_THREAD_SCHEMA — never hardcoded. Actions needing
no value (clear, expand_backward, expand_forward) run at once.
The dialogue's printed index is the turn's TRANSCRIPT id, not
a position — trim_start_index / trim_end_index take that id.

Expand is a read, not a modification: disc.expand_dialogue
returns the wider dialogue without saving it, so s.expand()
shows the wider view and says the stored thread is unchanged.
To keep the wider dialogue, modify it (dialogue ->
expand_forward / expand_backward).

make_asset is schema-driven: the prompt asks for the project's
own asset-config keys (read from the disc's gen_asset_config
schema), required keys in schema order then optional ones.
A key the session can derive from the thread is pre-filled and
shown, not asked — 'title' defaults to the thread's own
thread_title when the schema requires it and the thread has
one. The make_audio response lists the asset keys with the
schema's own description per key.

Thread ids default to the session's current thread; an explicit
id is an optional override (for acting on another thread viewed
this session). Every response names the thread acted on, so the
implied id is never hidden.

The loop (run) is the notebook's human client over the same
methods: it prints, reads a word with input(), and dispatches
on the word — the user responds with only the relevant
information ('modify', 'set', 'quote'), never a call. The
method API stays underneath as the layer (the app and the agent
call it directly; notebook cells can too). One vocabulary:
loop word = app button = method name. back abandons the pending
prompt (if any) and goes up one level — navigation, never undo;
a completed change is already applied and saved. Any other
top-level command abandons the pending flow and runs instead.
prev walks backward through the batch (the counterpart to
next); back leaves a level. Quitting loses nothing — decisions
are saved as evaluation events.

Stdlib only. Duck-types the disc on disc.evaluation (the
ThreadEvaluation), disc.workflow / disc.workflow_version (the
parsed workflow dict, or absent), disc.name, disc.get_thread,
disc.modify_thread, disc.expand_dialogue,
disc.get_or_gen_thread_audio_paths, disc.gen_asset_config /
disc.gen_asset (when the project builds assets), and
disc.get_diff_impact (when the project analyses a proposal's
impact). Imports only next_step / available_transitions from
thread_workflow, digest from thread_digest, and
check_characteristics_change from thread_evaluation.

The proposal miniflow is a second prompt flow, over rejection
groups rather than threads: propose lists the groups, picking
one shows its notes and the characteristic's current entry,
then field -> action -> value, from the check function's own
vocabulary (description / weight take 'set'; examples take
'set' / 'add' / 'remove'; polarity and the rejection fields
are not editable). Answering the value runs the step-5 check
and holds the flow at 'confirm' — only 'confirm' records the
proposal, 'back' drops the draft, nothing is written before
that. After recording, impact runs get_diff_impact on the
recorded proposal (sample 10, passed explicitly), and the
report is the verdict material: accept implements it
(writes the characteristics file), decline rejects it (a note
is required — the verdict rationale). Accept / decline clear
the session's current proposal, and their responses offer the
miniflow's exits: a new proposal, or a funnel stage (batch,
modified, rejected, summary). One change per proposal, like
modify's one change per call.
"""

import shutil
from pathlib import Path

from thread_digest import digest as _digest
from thread_evaluation import (
    check_characteristics_change as _check_characteristics_change,
)
from thread_workflow import (
    available_transitions as _workflow_available,
    next_step as _workflow_next_step,
)


# The session's expand default is the working value (5000 chars);
# the engine's own expand_dialogue default is 2000.
EXPAND_CHARS_DEFAULT = 5000

# The proposal impact sample: 10 active threads, passed
# explicitly — the engine's own default is still 1, the debug
# value from November, so the session does not rely on it.
IMPACT_SAMPLE_DEFAULT = 5

# The reason step's value for "no rejection": a proposal with
# no rejection group names its characteristic directly instead.
# The record carries reason None; this word never reaches the
# engine — the session translates it at the check boundary.
_NO_REJECTION = "none"

BATCH_LIMIT_DEFAULT = 20
BATCH_SORT_DEFAULT = "score"

# The batch sections and the evaluation method serving each.
# "new" is the review queue; the rest are the evaluation's own
# slices. Each takes (limit, sort_by); only review_threads logs
# views, and the session always reads it with log_views=False.
# "rejected" has no single method — it reads the rejection
# review (entries, not threads) and maps each entry to a
# summary, so _fetch_batch handles it specially.
BATCH_SECTIONS = {
    "new": "review_threads",
    "audio": "get_audio_threads",
    "assets": "get_asset_threads",
    "prepared": "get_prepared_threads",
    "deferred": "get_deferred_threads",
    "modified": "get_modified_threads",
    "rejected": None,
}

# The words and labels for the batch sections, for the start
# menu and the help: the 'new' section is the 'batch' word.
SECTION_LABELS = {
    "new": "ask for a batch",
    "audio": "threads ready for audio",
    "assets": "threads ready for assets",
    "prepared": "threads prepared for assets",
    "deferred": "review deferred threads",
    "modified": "review modified threads",
    "rejected": "review rejected threads",
}

# The entry points beyond the batch sections: word -> (method,
# kwargs, label). The start menu, the help, and the loop's
# top-level words read this table (plus the batch sections), so
# a new subworkflow is added in one place.
FLOW_ENTRIES = {
    "agenda": ("agenda", {}, "the morning agenda"),
    "propose": ("propose", {}, "propose a characteristics change"),
    "propose_file": ("propose_file", {},
                     "propose a whole new characteristics file"),
    "summary": ("summary", {}, "the whole picture"),
    "recent": ("next_batch", {"sort_by": "date"},
               "newest threads first"),
    "recent_rejected": ("recent_rejections", {},
                        "most recent rejections"),
}

# A section's default sort when next_batch is called without
# one. "modified" sorts by modification time; everything else
# by score.
_SECTION_DEFAULT_SORT = {"modified": "modified"}

# Sentinel for "this kwarg was not passed" — distinct from an
# explicit None, which means "skip this optional param".
_MISSING = object()


def _format_current_value(field, value):
    """The 'Current ...' sentence for a value prompt, or '' when
    there is no current value to show (a missing quote, an empty
    list). A list of turns (dialogue) is a span, not the whole
    turns: first and last turn, 60 chars each."""
    if value is None or value == "" or value == []:
        return ""
    if isinstance(value, list) and value and isinstance(value[0], dict):
        def _turn(t):
            return (f"[{t.get('id')}] {t.get('speaker', '')}: "
                    f"{str(t.get('content', ''))[:60]}")
        if len(value) == 1:
            return f" Current dialogue: {_turn(value[0])}."
        return (f" Current dialogue: {_turn(value[0])} … "
                f"{_turn(value[-1])} ({len(value)} turns).")
    return f" Current {field}: {value!r}."


def _validate_audio_url(value):
    """A prompt answer for the audio-source step must be a URL
    (the YouTube link or the MP3 link). Raises ValueError, so
    the answer is not stored and the prompt re-asks the step."""
    if not isinstance(value, str) or not value.startswith(
            ("http://", "https://")):
        raise ValueError(
            f"an audio URL must start with http:// or https://, "
            f"got {value!r}"
        )


def _validate_file_path(value):
    """A prompt answer for the file-proposal step must be an
    existing file, so a typo is caught at answer time and the
    prompt re-asks the step. A '~' is expanded first."""
    if not Path(value).expanduser().is_file():
        raise ValueError(f"no such file: {value!r}")


class NotViewedError(ValueError):
    """The viewed-this-session gate: the thread was not opened
    in this sitting. Carries the thread id so each client can
    word the fix its own way."""

    def __init__(self, thread_id):
        self.thread_id = thread_id
        super().__init__(
            f"thread {thread_id!r} was not viewed in this session — "
            f"open it before deciding on it (s.show({thread_id!r}))"
        )


def start_session(disc):
    """Create a session over a disc engine.

    The session is the attention context only — empty, no batch
    fetched. Ask for a batch with next_batch().
    """
    return ThreadSession(disc)


class ThreadSession:
    """One sitting over one disc. See the module docstring."""

    def __init__(self, disc):
        self.disc = disc
        self.ev = disc.evaluation
        self.workflow = getattr(disc, "workflow", None)
        self.viewed = set()  # thread ids viewed in THIS session (the gate)
        self.current_id = None  # the active thread
        self.batch = None  # {section, sort_by, limit, threads, index}
        self.pending = None  # {action, thread_id, collected, ask, step}
        self.tally = {
            "rejected": 0,
            "audio": 0,
            "prepared": 0,
            "assets": 0,
            "deferred": 0,
            "modified": 0,
            "proposals": 0,
        }
        self.current_proposal = None  # the latest live proposal
        self._last_propose_collected = {}  # answers from the most
        # recently abandoned propose flow — the keep source for a
        # second propose when no proposal is live yet
        self.proposals = []  # live proposals recorded this sitting,
        # oldest first — several can be live at once; impact /
        # accept / decline pick one by number when they are
        self._echo = True  # print the method-flavoured summary on direct calls
        self._level = "start"  # loop level: start | batch | thread

    # ------------------------------------------------------------------
    # batches and navigation
    # ------------------------------------------------------------------

    def next_batch(self, sort_by=None, limit=BATCH_LIMIT_DEFAULT,
                   section="new"):
        """Ask for a batch of threads to work through.

        section is one of "new" (the review queue), "audio"
        (ready for audio), "assets" (ready for assets),
        "deferred", "modified" (modified, no audio yet — for
        choosing one to build an asset off of),
        or "rejected" (the rejection review). sort_by is "score"
        (highest first) or "date" (most recent first); omitted means the
        section's default — "modified" for the modified section
        (most recently modified first), "score" elsewhere. Sets
        the batch as current; the sitting spans batches, so the
        viewed set is NOT reset. Returns the batch (slim
        summaries — no dialogue) and prints it.
        """
        if section not in BATCH_SECTIONS:
            raise ValueError(
                f"unknown batch section {section!r} "
                f"(expected one of {sorted(BATCH_SECTIONS)})"
            )
        if sort_by is None:
            sort_by = _SECTION_DEFAULT_SORT.get(
                section, BATCH_SORT_DEFAULT)
        summaries = self._fetch_batch(section, limit, sort_by)
        note = self._abandon_pending()
        self.batch = {
            "section": section,
            "sort_by": sort_by,
            "limit": limit,
            "threads": summaries,
            "index": -1,
        }
        self._level = "batch"
        return self._respond(
            "batch",
            section=section,
            sort_by=sort_by,
            limit=limit,
            threads=self.batch["threads"],
            note=note,
            next=self._batch_next(),
        )

    def _fetch_batch(self, section, limit, sort_by):
        """The batch's summaries for a section. The plain slices
        call their evaluation method; "rejected" reads the
        rejection review (entries, not threads) and maps each
        entry to a summary, carrying its reason and note — then
        groups the summaries by reason, largest first, since
        the point of the review is the reason, not the
        individual thread. "date" means most recent first — the
        rejection review calls it "timestamp", the modified
        slice "modified"."""
        if section == "rejected":
            fetch_sort = {"score": "score", "date": "timestamp",
                          "timestamp": "timestamp"}.get(sort_by)
            if fetch_sort is None:
                raise ValueError(
                    f"unknown sort_by: {sort_by!r} (expected 'score' "
                    "or 'date')"
                )
            entries = self.ev.review_evaluations(
                "rejected", limit=limit, sort_by=fetch_sort)
            summaries = [self._rejected_summary(e) for e in entries]
            groups = {}
            for s in summaries:
                groups.setdefault(s.get("reason"), []).append(s)
            ordered = sorted(groups.items(),
                             key=lambda kv: -len(kv[1]))
            return [s for _, group in ordered for s in group]
        method_name = BATCH_SECTIONS[section]
        method = getattr(self.ev, method_name)
        kwargs = {"limit": limit, "sort_by": sort_by}
        if section == "new":
            # Read the review slice without logging views — a batch
            # listing is not a user viewing a thread.
            kwargs["log_views"] = False
        elif section == "modified":
            # "date" is the modified section's own sort.
            kwargs["sort_by"] = {"date": "modified"}.get(sort_by, sort_by)
        return [self._summary(t) for t in method(**kwargs)]

    def _rejected_summary(self, entry):
        """A rejection-review entry as a batch summary (the
        digest's shape, plus the reason and the note — the point
        of reviewing rejections is why each was rejected)."""
        tid = entry["thread_id"]
        stage = "rejected"
        modified = self.ev.is_modified(tid)
        return {
            "id": tid,
            "transcript_id": entry.get("transcript_id"),
            "thread_title": entry.get("thread_title"),
            "quote": entry.get("quote"),
            "score": entry.get("score"),
            "stage": stage,
            "modified": modified,
            "next_step": self._workflow_next_step(stage, modified),
            "reason": entry.get("reason"),
            "note": entry.get("note"),
            "timestamp": entry.get("timestamp"),
        }

    def next(self):
        """Open the next thread in the current batch.

        Opens it (logs the view, marks it viewed this session) and
        returns the thread view. At the end of the batch, returns
        the batch-finished response instead.
        """
        if self.batch is None:
            raise ValueError(
                "no batch yet — ask for one with next_batch()"
            )
        index = self.batch["index"] + 1
        if index >= len(self.batch["threads"]):
            if self.batch["section"] == "agenda":
                # The agenda has no next page — the new batch is
                # the next thing (the agenda's THEN section), so
                # the finished batch offers it instead of
                # re-fetching the agenda as a section (which
                # next_batch no longer serves).
                next_moves = [
                    self._next_move("summary", "the whole picture"),
                    self._next_move(
                        "next_batch", "the new batch",
                        {"section": "new"}),
                    self._review_rejected_move(),
                ]
            else:
                next_moves = [
                    self._next_move("summary", "the whole picture"),
                    self._next_move(
                        "next_batch", "the next batch",
                        {"sort_by": self.batch["sort_by"],
                         "limit": self.batch["limit"],
                         "section": self.batch["section"]},
                    ),
                    self._review_rejected_move(),
                ]
            return self._respond(
                "batch_done",
                section=self.batch["section"],
                threads=len(self.batch["threads"]),
                note=self._abandon_pending(),
                next=next_moves,
            )
        self._abandon_pending()
        thread_id = self.batch["threads"][index]["id"]
        self.batch["index"] = index
        return self._thread_response(thread_id)

    def prev(self):
        """Open the previous thread in the current batch.

        The counterpart to next — walking backward through the
        threads already viewed. At the first thread, says so.
        """
        if self.batch is None:
            raise ValueError(
                "no batch yet — ask for one with next_batch()"
            )
        index = self.batch["index"] - 1
        if index < 0:
            raise ValueError(
                "already at the first thread of this batch"
            )
        self._abandon_pending()
        thread_id = self.batch["threads"][index]["id"]
        self.batch["index"] = index
        return self._thread_response(thread_id)

    def show(self, thread_id):
        """Open a thread by id.

        Logs the view (marks it viewed this session) and returns
        the thread view. Showing the same thread as a pending
        prompt keeps the prompt; showing another thread abandons
        it (the note says so).
        """
        if self.pending is not None and self.pending["thread_id"] != thread_id:
            self._abandon_pending()
        thread = self._open(thread_id)
        return self._thread_response(thread_id, thread=thread)

    def back(self):
        """Go up one level, dropping what is in progress.

        From a prompt: abandons the pending change (nothing
        applied) and returns to the thread view. From a thread:
        returns to the batch list. At the batch list or before
        any batch: nothing to go back to. Navigation, never undo
        — a completed change is already applied and saved.
        """
        if self.pending is not None:
            note = self._abandon_pending()
            if self.current_id is not None:
                return self._thread_response(self.current_id, note=note)
            # A propose flow has no thread: back returns to the
            # level the session was at.
            if self._level == "batch" and self.batch is not None:
                return self._respond(
                    "batch",
                    section=self.batch["section"],
                    sort_by=self.batch["sort_by"],
                    limit=self.batch["limit"],
                    threads=self.batch["threads"],
                    note=note,
                    next=self._batch_next(),
                )
            return self._respond(
                "back",
                level=self._level,
                note=note,
                next=self._level_next(),
            )
        if self._level == "thread" and self.batch is not None:
            self._level = "batch"
            return self._respond(
                "batch",
                section=self.batch["section"],
                sort_by=self.batch["sort_by"],
                limit=self.batch["limit"],
                threads=self.batch["threads"],
                note=None,
                next=self._batch_next(),
            )
        return self._respond(
            "back",
            level=self._level,
            note="Nothing to go back to.",
            next=self._level_next(),
        )

    # ------------------------------------------------------------------
    # decisions
    # ------------------------------------------------------------------

    def reject(self, *args, reason=_MISSING, note=_MISSING, thread_id=None):
        """Reject the current thread (or thread_id).

        Needs a reason from the taxonomy or a short note — at
        least one of the two. A call with a reason or a note runs
        at once; a bare call starts the guided prompt (reason,
        then note). The reason step is skippable — skipping it
        means note-only, and then the note is required. The
        reason list comes from the evaluation's own taxonomy.
        """
        thread_id, thread = self._prepare_decision("reject", thread_id)
        return self._prompt_or_run(
            action="reject",
            thread_id=thread_id,
            thread=thread,
            ask=["reason", "note"],
            provided={"reason": reason, "note": note},
            args=args,
            run=lambda collected: self._do_reject(
                thread_id, collected.get("reason"), collected.get("note")
            ),
        )

    def modify(self, *args, field=_MISSING, action=_MISSING, value=_MISSING,
               thread_id=None):
        """Change one thing on the current thread (or thread_id).

        One field/action/value triple per call; the library's
        batch modify_thread still takes a list for programmatic
        use. A call with field, action, and (when the action
        needs one) value runs at once; a bare or partial call
        starts the guided prompt (field -> action -> value),
        offering the approved list at each step from the disc's
        MODIFY_THREAD_SCHEMA. Actions needing no value (clear,
        expand_backward, expand_forward) run at once. After the
        change the thread re-prints, so the user can keep
        modifying.
        """
        thread_id, thread = self._prepare_decision("modify", thread_id)
        resp = self._prompt_or_run(
            action="modify",
            thread_id=thread_id,
            thread=thread,
            ask=["field", "action", "value"],
            provided={"field": field, "action": action, "value": value},
            args=args,
            run=lambda collected: self._do_modify(
                thread_id,
                [{"field": collected["field"],
                  "action": collected["action"],
                  "value": collected.get("value")}],
            ),
        )
        return self._maybe_prompt_audio_url(thread_id, resp)

    def defer(self, note=None, thread_id=None):
        """Set the current thread (or thread_id) aside.

        Defer is not a rejection: the thread stays active and may
        still become an asset — it is only removed from review.
        The note is optional; defer runs at once either way.
        """
        thread_id, thread = self._prepare_decision("defer", thread_id)
        self._abandon_pending()
        return self._maybe_prompt_audio_url(
            thread_id, self._do_defer(thread_id, note))

    def expand(self, thread_id=None, expand_chars=EXPAND_CHARS_DEFAULT):
        """Show the current thread's dialogue wider.

        A read, not a modification: disc.expand_dialogue returns
        the wider dialogue without saving it, so this shows the
        wider view and says the stored thread is unchanged. To
        keep the wider dialogue, modify it (dialogue ->
        expand_forward / expand_backward). Opening the thread
        logs the view.
        """
        thread_id = self._resolve_thread_id(thread_id)
        self._abandon_pending()
        thread = self._open(thread_id)
        dialogue = self.disc.expand_dialogue(
            thread_id, expand_chars=expand_chars
        )
        return self._thread_response(
            thread_id,
            thread=thread,
            dialogue=dialogue,
            expanded=True,
            expand_chars=expand_chars,
        )

    def score(self, thread_id=None):
        """Show the current thread's score breakdown.

        A read, not a modification: the stored score_elements are
        the raw booleans as judged, score_breakdown the points each
        contributed (already rescaled to the 10-point scale, so the
        rows sum to the score). A negative characteristic scores
        when its boolean is false — the absence scores — so a
        'true' there is worth 0. A thread with no stored breakdown
        (a manual thread, or one scored before scoring existed)
        says so instead of showing an empty table.
        """
        thread_id = self._resolve_thread_id(thread_id)
        self._abandon_pending()
        thread = self._open(thread_id)
        elements = thread.get("score_elements") or {}
        breakdown = thread.get("score_breakdown") or {}
        rows = []
        for name in self._score_breakdown_order(elements):
            entry = self.ev.characteristics.get(name) or {}
            rows.append({
                "name": name,
                "value": elements[name],
                "points": breakdown.get(name),
                "polarity": entry.get("polarity"),
            })
        return self._respond(
            "score",
            thread_id=thread_id,
            thread_title=thread.get("thread_title"),
            score=thread.get("score"),
            scored_version=thread.get("characteristics_version"),
            current_version=self.ev.characteristics_version,
            rows=rows,
            next=[
                self._next_move(a, self._action_label(a))
                for a in self._available_actions_for(thread_id)
            ],
        )

    def _score_breakdown_order(self, elements):
        """Breakdown row order: the current characteristics file's
        order first, then any stored element the current file no
        longer names (a characteristic renamed since the thread
        was scored)."""
        order = [n for n in self.ev.characteristics if n in elements]
        order += [n for n in elements if n not in order]
        return order

    def _score_lines(self, resp):
        """The score breakdown, as print lines — shared by both
        renderers so the loop and the method call print the same
        thing."""
        lines = []
        if resp["score"] is None:
            lines.append(f"No score recorded for {resp['thread_id']}.")
            return lines
        version = resp.get("scored_version")
        vlabel = f"v{version}" if version is not None else "unversioned"
        lines.append(
            f"Score for {resp['thread_id']}: {resp['score']:.2f} "
            f"(characteristics {vlabel})."
        )
        if version is not None and version != resp.get("current_version"):
            lines.append(
                f"Scored under v{version}; the current file is "
                f"v{resp['current_version']}."
            )
        if not resp["rows"]:
            lines.append("No score breakdown stored for this thread.")
            return lines
        for row in resp["rows"]:
            value = "true" if row["value"] else "false"
            label = row["name"]
            if row.get("polarity"):
                label += f" ({row['polarity']})"
            if row.get("points") is not None:
                lines.append(f"  {label}: {value} — {row['points']:.2f} pts")
            else:
                lines.append(f"  {label}: {value}")
        return lines

    def last_sweep(self):
        """The last sweep's counts, in the actions' own words —
        the briefing, not the listing. The listing moved to
        agenda. A read, like score: it opens
        nothing, logs no view, and changes no state."""
        self._abandon_pending()
        report = self.ev.get_last_sweep_report()
        if report is None:
            return self._respond(
                "last_sweep", report=None, date=None,
                prepare_count=0, schedule_count=0, stuck_count=0,
                next=self._start_next(),
            )
        prepare, schedule, stuck = self._last_sweep_groups(report)
        return self._respond(
            "last_sweep", report=report, date=report.get("date"),
            prepare_count=len(prepare),
            schedule_count=len(schedule),
            stuck_count=len(stuck),
            next=self._start_next(),
        )

    def recent_rejections(self, limit=BATCH_LIMIT_DEFAULT):
        """The most recent rejections, newest first. A read, like
        last_sweep: it opens nothing, logs no view, and changes no
        state. The limit defaults to 20."""
        self._abandon_pending()
        entries = self.ev.get_recent_rejections(limit=limit)
        summaries = [self._rejected_summary(e) for e in entries]
        return self._respond(
            "recent_rejections", limit=limit, threads=summaries,
            next=self._start_next(),
        )

    def _load_sweep_proposals(self):
        """The sweep's file proposals, into this sitting's live
        list: stored 'proposed' file proposals that are not stale
        (built against the live characteristics version) and not
        already live here. The agenda shows them with their stored
        impact, and accept / decline / impact pick them by their
        live-list number like any proposal recorded this sitting.
        Stale ones stay hidden — accepting one would fail loud
        anyway, and the agenda is for decisions that can be made
        now. The current proposal is left alone: loading is not
        a decision, so it must not change what a bare accept or
        impact would pick."""
        live_ids = {r["id"] for r in self.proposals}
        for record in self.ev.list_proposals(status="proposed"):
            if record.get("operation") != "file":
                continue
            if record["id"] in live_ids:
                continue
            if record.get("characteristics_version") != \
                    self.ev.characteristics_version:
                continue
            self.proposals.append(record)

    def agenda(self):
        """The morning agenda: what to do, in order. Schedule
        the assets ready to post (live — whichever sweep made
        them, whenever), prepare the audio the last sweep made,
        re-make the modified threads the sweep did not just
        move, fix what the sweep got stuck on, decide the file
        proposals the sweep made (their stored impact, no
        re-judging) — then the new batch. A read, like
        last_sweep: it opens nothing, logs no view, and changes
        no state — except that it sets the current batch to the
        prepare list, in the order printed, so next and prev walk
        the audio that needs preparing, and it loads the sweep's
        stored file proposals into this sitting's live list, so
        accept / decline / impact can pick them by number. The
        schedule, re-make, proposals, and new batch are live;
        prepare and stuck are the last sweep report (empty when
        there is none yet)."""
        self._abandon_pending()
        self._load_sweep_proposals()
        report = self.ev.get_last_sweep_report()
        schedule, prepare, remake, stuck, gone = self._agenda_groups(report)
        proposals = self._agenda_proposals()
        threads = [e["summary"] for e in prepare]
        self.batch = {
            "section": "agenda",
            "sort_by": "agenda",
            "limit": len(threads),
            "threads": threads,
            "index": -1,
        }
        self._level = "batch"
        new_batch = self.ev.review_threads(
            limit=BATCH_LIMIT_DEFAULT, sort_by="score", log_views=False)
        return self._respond(
            "agenda", report=report,
            date=report.get("date") if report is not None else None,
            schedule=schedule, prepare=prepare, remake=remake,
            stuck=stuck, proposals=proposals,
            new_batch_count=len(new_batch), gone=gone,
            next=self._batch_next() if threads else self._start_next(),
        )

    def _agenda_proposals(self):
        """The agenda's file proposals: the live list's file
        proposals, still built against the live characteristics
        version (a stale one is hidden — it cannot be decided
        until it is re-proposed). Each entry carries its
        live-list number (what accept / decline / impact take),
        the draft's name, how many characteristics changed, and
        the stored impact's summary when one was computed (None
        when the proposal was recorded in a session and never
        impacted)."""
        entries = []
        for index, record in enumerate(self.proposals):
            if record.get("operation") != "file":
                continue
            if record.get("characteristics_version") != \
                    self.ev.characteristics_version:
                continue
            source = record.get("source_path") or ""
            name = Path(source).name if source else "file proposal"
            impact = record.get("impact") or {}
            entries.append({
                "n": index + 1,
                "proposal_id": record["id"],
                "source_name": name,
                "change_count": len(record.get("changes") or []),
                "characteristics_version": record.get(
                    "characteristics_version"),
                "impact_summary": impact.get("summary"),
            })
        return entries

    def _remake_entries(self, stuck_ids=None):
        """The agenda's re-make entries: the modified threads,
        resolved to summaries with their reason, minus any the
        caller already grouped (stuck). Live — the sweep report
        plays no part."""
        stuck_ids = stuck_ids or set()
        entries = []
        for entry in self.ev.get_remake_threads(
                limit=BATCH_LIMIT_DEFAULT):
            thread = entry["thread"]
            if thread["id"] in stuck_ids:
                continue
            entries.append({
                "summary": self._summary(thread),
                "reason": entry["reason"],
            })
        return entries

    def _agenda_groups(self, report):
        """The agenda's groups, resolved to entries: (schedule,
        prepare, remake, stuck, gone). Schedule is live — the
        threads with a rendered asset, whichever sweep made it
        and whenever (an asset stays postable until it is
        re-made or the thread is rejected); prepare is the audio
        the last sweep made, remake the modified threads the
        sweep did not just move, stuck what the sweep skipped
        or failed. A thread lands in one group only, except
        that an asset made keeps its place in schedule even
        when its audio failed — the asset is postable and the
        failure is listed under stuck too (the one overlap,
        carried over from last_sweep). Otherwise the precedence
        is: stuck wins over prepare (a failure is the news, not
        the audio that led to it); remake wins over schedule
        and prepare (an edit newer than the render or the clips
        means the sweep's output is stale); schedule wins over
        prepare (the audio was made on the way to the asset).
        Threads the store no longer has (dropped since the
        sweep) are left out of the report groups and counted
        in gone. report may be None (no sweep yet): prepare
        and stuck are then empty, and the live groups still
        list."""
        stuck = self._last_sweep_stuck(report) if report is not None else []
        stuck_ids = {tid for tid, _ in stuck}
        remake = self._remake_entries(stuck_ids)
        remake_ids = {e["summary"]["id"] for e in remake}
        # Live schedule: the postable threads, in score order.
        # A live entry carries no asset id (the folder is
        # resolved below, latest first) and no re-render mark —
        # that was report metadata, and a live asset is just
        # ready, whenever it was rendered.
        schedule = []
        schedule_ids = set()
        for thread in self.ev.get_postable_threads(
                limit=BATCH_LIMIT_DEFAULT):
            tid = thread.get("id")
            if not isinstance(tid, str) or tid in schedule_ids:
                continue
            schedule_ids.add(tid)
            if tid in remake_ids:
                continue
            schedule.append((tid, None, False))
        audio = (report.get("audio") or {}) if report is not None else {}
        prepare = []
        for entry in audio.get("made") or []:
            if not isinstance(entry, dict):
                continue
            tid = entry.get("thread_id")
            if not isinstance(tid, str):
                continue
            if tid in schedule_ids or tid in stuck_ids:
                continue
            if tid in remake_ids:
                continue
            if tid not in prepare:
                prepare.append(tid)
        gone = 0

        def resolve(tid):
            nonlocal gone
            try:
                thread = self.disc.get_thread(tid)
            except Exception:
                thread = None
            if thread is None:
                gone += 1
                return None
            return self._summary(thread)

        prepare_entries = []
        for tid in prepare:
            summary = resolve(tid)
            if summary is not None:
                prepare_entries.append({"summary": summary})
        schedule_entries = []
        for tid, aid, re_render in schedule:
            summary = resolve(tid)
            if summary is None:
                continue
            if aid is not None:
                folder = str(self.disc.dpath_assets / aid)
            else:
                folder = self.ev.get_latest_asset_folder(tid)
                folder = str(folder) if folder is not None else None
            schedule_entries.append({
                "summary": summary,
                "asset_folder": folder,
                "re_render": re_render,
                # The caption for the post: the asset's
                # event_desc and clip_desc, read from the
                # asset folder ([] when the folder has none).
                "caption": self.ev.get_asset_caption(folder),
            })
        stuck_entries = []
        for tid, reason in stuck:
            summary = resolve(tid)
            if summary is None:
                continue
            stuck_entries.append({"summary": summary, "reason": reason})
        return (schedule_entries, prepare_entries, remake,
                stuck_entries, gone)

    def _last_sweep_groups(self, report):
        """The last sweep's actionable threads, grouped by what
        to do next: prepare (audio made), schedule (assets
        ready to post), stuck (skipped or failed). Returns
        (prepare, schedule, stuck): prepare is a list of thread
        ids; schedule a list of (thread_id, asset_id or None,
        re_render); stuck the _last_sweep_stuck entries.
        Prepare and stuck are the report's; schedule is live —
        the briefing counts the assets ready to post, not just
        what the last sweep made — and raw, with no re-make
        exclusion, so the briefing can differ from the agenda
        by the re-made threads (the agenda is the listing now;
        this grouping feeds the counts). A thread lands in one
        group only, with the precedence in _agenda_groups'
        docstring."""
        stuck = self._last_sweep_stuck(report)
        stuck_ids = {tid for tid, _ in stuck}
        schedule = []
        schedule_ids = set()
        for thread in self.ev.get_postable_threads(
                limit=BATCH_LIMIT_DEFAULT):
            tid = thread.get("id")
            if not isinstance(tid, str) or tid in schedule_ids:
                continue
            schedule_ids.add(tid)
            schedule.append((tid, None, False))
        audio = report.get("audio") or {}
        prepare = []
        for entry in audio.get("made") or []:
            if not isinstance(entry, dict):
                continue
            tid = entry.get("thread_id")
            if not isinstance(tid, str):
                continue
            if tid in schedule_ids or tid in stuck_ids:
                continue
            if tid not in prepare:
                prepare.append(tid)
        return prepare, schedule, stuck

    def _last_sweep_stuck(self, report):
        """The stuck threads in a sweep report, in report order:
        audio skipped, assets skipped, audio failed, assets
        failed. One entry per thread id — a thread in two
        sections keeps the first reason. Each entry is
        (thread_id, reason); a failed entry's reason is
        prefixed 'failed: '."""
        stuck = {}

        def add(entries, failed):
            for entry in entries or []:
                if not isinstance(entry, dict):
                    continue
                tid = entry.get("thread_id")
                if not isinstance(tid, str) or tid in stuck:
                    continue
                if failed:
                    stuck[tid] = "failed: " + str(
                        entry.get("error") or "unknown error")
                else:
                    stuck[tid] = entry.get("reason") or "skipped"

        audio = report.get("audio") or {}
        assets = report.get("assets") or {}
        add(audio.get("skipped"), failed=False)
        add(assets.get("skipped"), failed=False)
        add(audio.get("failed"), failed=True)
        add(assets.get("failed"), failed=True)
        return list(stuck.items())

    def _last_sweep_summary_lines(self):
        """The startup lines for the last sweep, or [] when there
        is no sweep report yet. One line, in the actions' own
        words: audio to prepare, assets to schedule, threads
        stuck — plus the pointer to the last_sweep word when
        there is anything to act on."""
        report = self.ev.get_last_sweep_report()
        if report is None:
            return []
        prepare, schedule, stuck = self._last_sweep_groups(report)
        date = report.get("date") or "unknown date"
        total = len(prepare) + len(schedule) + len(stuck)
        if total == 0:
            return [f"Last sweep {date}: nothing moved."]
        a_noun = "audio file" if len(prepare) == 1 else "audio files"
        s_noun = "asset" if len(schedule) == 1 else "assets"
        lines = [f"Last sweep {date}: {len(prepare)} {a_noun} "
                 f"to prepare, {len(schedule)} {s_noun} to schedule, "
                 f"{len(stuck)} stuck."]
        lines.append("Type agenda to see the morning agenda.")
        return lines

    def _last_sweep_lines(self, resp):
        """The last sweep's counts, as print lines — shared by
        both renderers. The listing moved to agenda; this
        word is the briefing only."""
        if resp.get("report") is None:
            return [
                "No sweep report found — the sweep has not run for "
                "this disc yet."
            ]
        return self._last_sweep_summary_lines()

    def _recent_rejections_lines(self, resp):
        """The most recent rejections, as print lines — shared by
        both renderers. Newest first; each line carries the reason
        and the date (the point of the list is what was rejected,
        why, and when), the note on a line of its own when there
        is one."""
        threads = resp.get("threads") or []
        if not threads:
            return ["No rejections yet."]
        lines = [f"Most recent rejections ({len(threads)}, "
                 "newest first):"]
        for s in threads:
            lines.append(self._format_recent_rejection_line(s))
            lines.append("")
        return lines

    def _format_agenda_entry(self, summary, detail=None, extra=None):
        """One agenda entry: the title first (what it is), the
        id on its own line (the thing to type), then the one
        detail line that matters — the asset folder, the quote,
        or the reason — and any extra lines (a schedule entry's
        caption, printed verbatim, one line each, with a blank
        line between them). No score, no stage, no next step:
        the section is the action."""
        title = summary.get("thread_title") or "(no title)"
        if len(title) > 45:
            title = title[:42] + "..."
        lines = [f"  \"{title}\"", f"    {summary['id']}"]
        if detail:
            lines.append(f"    {detail}")
        for i, line in enumerate(extra or []):
            if i:
                lines.append("")
            lines.append(f"    {line}")
        return "\n".join(lines)

    def _agenda_asset_detail(self, entry):
        """A schedule entry's detail line: the asset folder,
        marked when it is a re-render — or None when the folder
        cannot be located, in which case no line prints."""
        folder = entry.get("asset_folder")
        if not folder:
            return None
        return (
            f"Asset: {folder}"
            + (" (re-render)" if entry.get("re_render") else "")
        )

    def _agenda_quote_detail(self, summary):
        """A prepare entry's detail line: the quote, truncated
        at 100 chars — or None when the thread has no quote, in
        which case no line prints."""
        quote = summary.get("quote")
        if not quote:
            return None
        if len(quote) > 100:
            quote = quote[:97] + "..."
        return f"Quote: {quote!r}"

    def _agenda_lines(self, resp):
        """The agenda, as print lines — shared by both renderers
        so the loop and the method call print the same thing.
        Groups in the order the work wants doing: schedule,
        prepare, remake, stuck, proposals, then the new batch."""
        lines = []
        schedule = resp.get("schedule") or []
        prepare = resp.get("prepare") or []
        remake = resp.get("remake") or []
        stuck = resp.get("stuck") or []
        if resp.get("report") is None:
            lines.append(
                "No sweep report found — the sweep has not run for "
                "this disc yet."
            )
        else:
            lines.append(
                f"Last sweep {resp.get('date')} — here is the work, "
                "in order:"
            )
        if schedule:
            noun = "asset" if len(schedule) == 1 else "assets"
            lines.append(
                f"SCHEDULE — {len(schedule)} {noun} ready to post"
            )
            for entry in schedule:
                lines.append(self._format_agenda_entry(
                    entry["summary"],
                    self._agenda_asset_detail(entry),
                    entry.get("caption")))
                lines.append("")
        if prepare:
            noun = "file" if len(prepare) == 1 else "files"
            lines.append(
                f"PREPARE — {len(prepare)} audio {noun} ready for "
                "config"
            )
            for entry in prepare:
                lines.append(self._format_agenda_entry(
                    entry["summary"],
                    self._agenda_quote_detail(entry["summary"])))
                lines.append("")
        if remake:
            noun = "thread" if len(remake) == 1 else "threads"
            lines.append(
                f"RE-MAKE — {len(remake)} modified {noun}"
            )
            for entry in remake:
                lines.append(self._format_agenda_entry(
                    entry["summary"], entry["reason"]))
                lines.append("")
        if stuck:
            noun = "thread" if len(stuck) == 1 else "threads"
            lines.append(f"STUCK — {len(stuck)} {noun}")
            for entry in stuck:
                lines.append(self._format_agenda_entry(
                    entry["summary"], f"Stuck: {entry['reason']}"))
                lines.append("")
        proposals = resp.get("proposals") or []
        if proposals:
            noun = "proposal" if len(proposals) == 1 else "proposals"
            lines.append(
                f"PROPOSALS — {len(proposals)} file {noun} awaiting "
                f"a decision"
            )
            lines.append(
                "  Type 'impact <n>' to see one, 'accept <n>' or "
                "'decline <n>' to decide."
            )
            for entry in proposals:
                lines.append(f"  {entry['n']}. {entry['source_name']}")
                lines.append(f"    {entry['proposal_id']}")
                parts = [
                    f"{entry['change_count']} characteristics changed "
                    f"(v{entry['characteristics_version']})",
                ]
                summary = entry.get("impact_summary")
                if summary:
                    parts.append(
                        f"originating {summary.get('originating', 0)}")
                    parts.append(
                        f"{summary.get('changed', 0)} changed, "
                        f"{summary.get('unchanged', 0)} unchanged")
                    crossings = summary.get("threshold_crossings", 0)
                    parts.append(
                        f"{crossings} threshold crossing"
                        f"{'' if crossings == 1 else 's'}")
                else:
                    parts.append("impact not computed yet")
                lines.append(f"    {' · '.join(parts)}")
                lines.append("")
        gone = resp.get("gone") or 0
        if gone:
            noun = "entry" if gone == 1 else "entries"
            lines.append(
                f"({gone} {noun} no longer in the store.)"
            )
        lines.append("THEN — the new batch")
        count = resp.get("new_batch_count") or 0
        if count:
            noun = "thread" if count == 1 else "threads"
            lines.append(
                f"  {count} {noun} to review. Type 'batch' to start."
            )
        else:
            lines.append("  No threads to review.")
        return lines

    def make_audio(self, *args, thread_id=None, force=False,
                   audio_url=_MISSING, transcribe=_MISSING):
        """Make the audio for the current thread (or thread_id).

        Generates the full + hook clips (or returns the cached
        ones). The response lists the asset keys with the asset
        config's own description per key — that is the make_asset
        prompt's input.

        Two gates, in order, before any clipping. When the
        transcript has no audio source yet, this asks for the
        URL first (paste the YouTube link or the MP3 link),
        adds it to the transcript, and then asks about
        transcribing. When the transcript has no transcription
        yet, this asks first instead of clipping: 'yes'
        transcribes (Whisper takes a few minutes on a full
        argument) and then makes the audio; 'no' goes back to
        the thread. A call with audio_url and transcribe="yes"
        runs at once, without asking. The positional args are
        the prompt's answers while a gate is open, and the
        thread id otherwise (the rendered call form
        s.make_audio('...')).
        """
        # A gate is open and this call does not name a thread:
        # the positional args are the prompt's answers, not a
        # thread id. Which gate is open is the pending ask list:
        # the audio-source gate asks ["audio_url", "transcribe"],
        # the transcribe gate ["transcribe"].
        if self.pending is not None and self.pending["action"] == "make_audio":
            names_thread = (
                thread_id is not None
                or (args and self._looks_like_thread_id(args[0]))
            )
            if not names_thread:
                pending = self.pending
                thread = self._get_thread_or_raise(pending["thread_id"])
                if "audio_url" in pending["ask"]:
                    return self._prompt_or_run(
                        "make_audio", pending["thread_id"], thread,
                        ["audio_url", "transcribe"],
                        {"audio_url": audio_url,
                         "transcribe": transcribe}, args,
                        lambda collected: self._do_make_audio_source(
                            pending["thread_id"], collected),
                    )
                return self._prompt_or_run(
                    "make_audio", pending["thread_id"], thread,
                    ["transcribe"],
                    {"transcribe": transcribe}, args,
                    lambda collected: self._do_make_audio_transcribe(
                        pending["thread_id"], collected),
                )
        # No gate: a positional arg is the thread id.
        if args:
            if thread_id is not None:
                raise ValueError("make_audio: pass the thread id once")
            if len(args) > 1:
                raise ValueError("make_audio: too many positional values")
            thread_id = args[0]
        thread_id, thread = self._prepare_decision("make_audio", thread_id)
        if not self.disc.has_audio_source(thread["transcript_id"]):
            # No audio source at all — no transcription can exist
            # either (there was nothing to download), so both
            # steps are asked, URL first.
            return self._prompt_or_run(
                "make_audio", thread_id, thread,
                ["audio_url", "transcribe"],
                {"audio_url": audio_url, "transcribe": transcribe}, (),
                lambda collected: self._do_make_audio_source(
                    thread_id, collected),
            )
        if self.disc.has_transcription(thread["transcript_id"]):
            self._abandon_pending()
            return self._do_make_audio(thread_id, force=force)
        return self._prompt_or_run(
            "make_audio", thread_id, thread,
            ["transcribe"],
            {"transcribe": transcribe}, (),
            lambda collected: self._do_make_audio_transcribe(
                thread_id, collected),
        )

    def audio_url(self, *args, audio_url=_MISSING, thread_id=None):
        """Attach an audio source to the current thread's
        transcript (or thread_id). The follow-up after a modify
        or defer opens this as a pending prompt — one skippable
        step, the URL — and a call with the URL runs at once.
        A direct call opens the prompt for the current thread;
        it is not a workflow transition, so the workflow does
        not gate it."""
        # A follow-up is open and this call does not name a
        # thread: the positional args are the prompt's answer.
        if self.pending is not None and self.pending["action"] == "audio_url":
            pending = self.pending
            thread = self._get_thread_or_raise(pending["thread_id"])
            return self._prompt_or_run(
                "audio_url", pending["thread_id"], thread,
                ["audio_url"], {"audio_url": audio_url}, args,
                lambda collected: self._do_audio_url(
                    pending["thread_id"], collected),
            )
        thread_id = self._resolve_thread_id(thread_id)
        thread = self._get_thread_or_raise(thread_id)
        return self._prompt_or_run(
            "audio_url", thread_id, thread,
            ["audio_url"], {"audio_url": audio_url}, args,
            lambda collected: self._do_audio_url(thread_id, collected),
        )

    def _do_audio_url(self, thread_id, collected):
        """The audio-source follow-up's run: attach the pasted
        URL as the transcript's audio source, or (skipped) go
        back to the thread with no source attached — the next
        modify or defer will ask again."""
        thread = self._get_thread_or_raise(thread_id)
        url = collected.get("audio_url")
        if url is None:
            return self._thread_response(
                thread_id, thread=thread,
                note="No audio source added.",
            )
        self.disc.add_transcript_repr_audio(
            thread["transcript_id"], url)
        return self._thread_response(
            thread_id, thread=thread,
            note=(
                f"Audio source added for "
                f"{self._transcript_display_name(thread)}."
            ),
        )

    def _maybe_prompt_audio_url(self, thread_id, response):
        """After a modify or defer: if the thread's transcript
        has no audio source, open the audio-URL follow-up
        instead of returning the action's response — the thread
        cannot move forward without one, and the workflow is
        the only place a human is present to supply it. The
        prompt is skippable and once per transcript (the check
        passes once the URL is set). A response that is still a
        prompt (the modify flow is open) passes through."""
        if response.get("kind") == "prompt":
            return response
        thread = self._get_thread_or_raise(thread_id)
        if self.disc.has_audio_source(thread["transcript_id"]):
            return response
        return self._prompt_or_run(
            action="audio_url",
            thread_id=thread_id,
            thread=thread,
            ask=["audio_url"],
            provided={},
            args=(),
            run=lambda collected: self._do_audio_url(
                thread_id, collected),
        )

    def _do_make_audio_source(self, thread_id, collected):
        """The audio-source gate's run: add the pasted URL as the
        transcript's audio source, then ('yes') transcribe and
        make the audio, or ('no') go back to the thread — the
        source stays attached, so the next make_audio skips
        this gate."""
        thread = self._get_thread_or_raise(thread_id)
        url = collected["audio_url"]
        self.disc.add_transcript_repr_audio(
            thread["transcript_id"], url)
        if collected.get("transcribe") == "no":
            return self._thread_response(
                thread_id, thread=thread,
                note=(
                    f"Audio source added for "
                    f"{self._transcript_display_name(thread)}. "
                    "No audio made — "
                    "no transcription."
                ),
            )
        path = self.disc.transcribe(thread["transcript_id"])
        return self._do_make_audio(
            thread_id,
            note=(
                f"Audio source added. Transcribed "
                f"{self._transcript_display_name(thread)}: {path}."
            ),
        )

    def _do_make_audio_transcribe(self, thread_id, collected):
        """The transcribe gate's run: 'no' goes back to the
        thread with no audio made; 'yes' transcribes (the slow
        step — Whisper) and then makes the audio."""
        if collected.get("transcribe") == "no":
            thread = self._get_thread_or_raise(thread_id)
            return self._thread_response(
                thread_id, thread=thread,
                note="No audio made — no transcription.",
            )
        thread = self._get_thread_or_raise(thread_id)
        path = self.disc.transcribe(thread["transcript_id"])
        return self._do_make_audio(
            thread_id,
            note=f"Transcribed {self._transcript_display_name(thread)}: {path}.",
        )

    def make_asset(self, *args, thread_id=None, **values):
        """Make the asset for the current thread (or thread_id).

        The prompt is driven by the project's asset registry
        (the Markdown file the disc loaded at import): its file
        order is the ask order, each row's description is the
        prompt text. An owned row is asked as keep-or-replace —
        the owner's current value is what 'keep' keeps, and a
        changed value is written back to the owner — the case
        name and event description before the asset is made, so
        the render uses them, and the title after (the render
        reads the title from the prompt, not the thread). A call with all
        required keys runs at once; a bare or partial call
        starts the guided prompt.
        """
        thread_id, thread = self._prepare_decision("make_asset", thread_id)
        registry = self._asset_registry()
        ask = self._asset_ask_list(registry)
        provided = {k: v for k, v in values.items() if v is not _MISSING}
        return self._prompt_or_run(
            action="make_asset",
            thread_id=thread_id,
            thread=thread,
            ask=ask,
            provided=provided,
            args=args,
            run=lambda collected: self._do_make_asset(thread_id, collected),
        )

    def prepare(self, *args, thread_id=None, **values):
        """Prepare the current thread (or thread_id) for asset
        rendering, without rendering it.

        The prompt is the make_asset prompt — same registry,
        same ask order, same keep-or-replace steps. The
        difference is the ending: instead of rendering, the
        built config is stored as asset_config.json in the
        asset folder, and the sweep renders it later. A call
        with all required keys runs at once; a bare or partial
        call starts the guided prompt. The workflow offers it
        where make_asset is offered (audio_generated, or
        asset_generated when modified) — the thread needs audio
        first, since the config reads the clip rows.
        """
        thread_id, thread = self._prepare_decision("prepare", thread_id)
        registry = self._asset_registry()
        ask = self._asset_ask_list(registry)
        provided = {k: v for k, v in values.items() if v is not _MISSING}
        return self._prompt_or_run(
            action="prepare",
            thread_id=thread_id,
            thread=thread,
            ask=ask,
            provided=provided,
            args=args,
            run=lambda collected: self._do_prepare(thread_id, collected),
        )

    def _do_prepare(self, thread_id, collected):
        # Only the config keys with a value go into the config —
        # a skipped optional key is omitted, not passed as None,
        # and a prompt-only step (display_name) is not a config
        # key at all. (Same assembly as make_asset.)
        registry = self._asset_registry()
        config = {
            k: v for k, v in collected.items()
            if v is not None
            and registry.get(k, {}).get("in_config", True)
        }
        # Case-owned values first: gen_asset_config reads the case
        # name from the case record, so a rename entered at the
        # prompt has to be stored before the config is built.
        case_wrote = self._asset_write_back(
            thread_id, collected, owner="case")
        asset_config = self.disc.gen_asset_config(thread_id, config)
        if asset_config is None:
            # The engine prints the reason (no clip rows for the
            # thread) and returns None — no audio yet.
            raise ValueError(
                "no audio clips for this thread — make_audio first"
            )
        # The folder is the queue: the sweep renders the stored
        # config from it. The config is written as asset_config.json
        # (the FileOps stringifies the Paths, as it does for
        # asset_info.json) — never asset_info.json, which is the
        # "asset exists" signal.
        folder = self.disc.dpath_assets / asset_config["asset_id"]
        self.disc.fs.write_json(folder / "asset_config.json", asset_config)
        cleaned = self._clean_other_prepared_folders(
            thread_id, asset_config["asset_id"])
        self.tally["prepared"] += 1
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        # Thread-owned values after the config is stored: the
        # sweep renders from the stored config, so the thread and
        # the config agree from here on.
        thread_wrote = self._asset_write_back(
            thread_id, collected, owner="thread")
        # The response lists what was written in registry order,
        # as make_asset does — the split above is execution
        # order, not report order.
        by_field = {w["field"]: w for w in case_wrote + thread_wrote}
        wrote_back = [by_field[name] for name in registry
                      if name in by_field]
        # The finished descriptions, as the config builder wrote
        # them (event_desc is the wrapped case/hearing/call
        # sentence; clip_desc the clip sentence). .get() because
        # a config need not carry them.
        descs = asset_config or {}
        return self._respond(
            "prepared",
            thread_id=thread_id,
            transcript_display_name=(
                self.disc.get_transcript_display_name(
                    thread["transcript_id"])
            ),
            stage=stage,
            folder=str(folder),
            event_desc=descs.get("event_desc"),
            clip_desc=descs.get("clip_desc"),
            wrote_back=wrote_back,
            cleaned=cleaned,
            next=[
                self._next_move("next", "the next thread in this batch"),
                self._next_move("summary", "the whole picture"),
            ],
        )

    def _clean_other_prepared_folders(self, thread_id, keep_asset_id):
        """Delete the thread's other config-only folders: a
        re-prepare with changed values computes a new folder id,
        orphaning the old prepared folder, which would still
        match "folder with config but no asset" and get rendered
        too. A folder with a rendered asset is never touched.
        Returns the number removed."""
        removed = 0
        dpath_assets = self.disc.dpath_assets
        if not dpath_assets.exists():
            return removed
        # Materialize the scan before deleting anything: the loop
        # deletes folders, and a lazy rglob on Python 3.10 raises
        # FileNotFoundError when a directory vanishes mid-walk
        # (the folder it just deleted, or one inside it).
        for fpath in list(dpath_assets.rglob("asset_config.json")):
            try:
                config = self.disc.fs.read_json(fpath)
            except Exception:
                continue
            if not isinstance(config, dict):
                continue
            if config.get("thread_id") != thread_id:
                continue
            if config.get("asset_id") == keep_asset_id:
                continue
            folder = fpath.parent
            if ((folder / "asset_info.json").exists()
                    or (folder / "quote_info.json").exists()):
                continue
            shutil.rmtree(folder)
            removed += 1
        return removed

    # ------------------------------------------------------------------
    # proposals (the characteristics loop's miniflow)
    # ------------------------------------------------------------------

    def propose(self, *args, reason=_MISSING, field=_MISSING,
                action=_MISSING, value=_MISSING, confirm=_MISSING,
                characteristic=_MISSING):
        """Propose a characteristics change, from a rejection group
        — or from no rejection at all.

        One change per proposal (one field/action/value triple),
        like modify's one change per call. A call with reason,
        field, action, and value runs the step-5 check at once
        and holds at 'confirm'; a bare or partial call starts the
        guided prompt (reason -> field -> action -> value), which
        shows the group's notes and the characteristic's current
        entry once the reason is picked. A proposal with no
        rejection names the characteristic directly instead — the
        reason step's 'none', or characteristic= in the call — and
        the record carries reason None with no originating events,
        so its impact is just the sample. Only 'confirm' records
        the proposal (s.propose("confirm")); 'back' drops the
        draft and nothing is written. After recording, impact /
        accept / decline act on the session's live proposals: the
        only one, or the one picked by number when several are
        live.
        """
        record_phase = (
            self.pending is not None
            and self.pending["action"] == "propose"
            and "checked" in self.pending
        )
        run = (self._do_propose_record if record_phase
               else self._do_propose_check)
        return self._prompt_or_run(
            "propose", None, None,
            ["reason", "characteristic", "field", "action", "value"],
            {"reason": reason, "characteristic": characteristic,
             "field": field, "action": action, "value": value,
             "confirm": confirm},
            args, run, clear=record_phase,
        )

    def propose_file(self, *args, path=_MISSING, event_ids=None):
        """Propose a whole new characteristics file, drafted outside
        the step-by-step flow — the LLM's rewrite of the live
        dictionary against the recent rejections.

        A call with a path runs at once
        (s.propose_file(".../new.md")); a bare call starts the
        guided prompt, which asks for the path — the loop word is
        propose_file, and the path is typed at the prompt. The
        recent rejections are the originating events unless the
        caller says otherwise: pass event_ids=[...] to cite
        specific ones, event_ids=[] for an ungrounded proposal.
        The file is loaded strictly and diffed against the live
        dictionary by the evaluation, and the resulting proposal
        (operation "file") joins this sitting's live list, so
        impact, accept, and decline work on it like any other
        proposal. The dictionary is unchanged until it is
        implemented. A '~' in the path is expanded."""
        run = lambda collected: self._do_propose_file(
            {**collected, "event_ids": event_ids})
        if path is not _MISSING:
            # A named path runs at once, without opening the prompt.
            self._abandon_pending()
            return self._do_propose_file(
                {"path": path, "event_ids": event_ids})
        return self._prompt_or_run(
            "propose_file", None, None, ["path"],
            {"path": path}, args, run,
        )

    def _do_propose_file(self, collected):
        """Record the file proposal from the collected path. No
        event ids means the recent rejections: the file is the
        LLM's rewrite of the live dictionary against them, so
        they are the originating events unless the caller says
        otherwise — an explicit [] stays ungrounded, and explicit
        ids cite exactly those."""
        event_ids = collected.get("event_ids")
        if event_ids is None:
            event_ids = [e["event_id"]
                         for e in self.ev.get_recent_rejections()]
        record = self.ev.propose_file(
            self._expand_file_path(collected["path"]),
            event_ids=event_ids)
        self._record_live_proposal(record)
        self.tally["proposals"] += 1
        return self._respond(
            "proposal_recorded",
            proposal_id=record["id"],
            operation="file",
            reason=None,
            characteristic=None,
            changes=record["changes"],
            event_ids=list(event_ids),
            next=[
                self._next_move("impact", "run the impact analysis"),
                self._next_move("propose", "propose another change"),
                self._next_move("summary", "the whole picture"),
            ],
        )

    @staticmethod
    def _expand_file_path(value):
        """A file path with '~' expanded — the loop and the notebook
        call both accept one."""
        return str(Path(value).expanduser())

    def impact(self, *args, proposal_id=_MISSING,
               sample_size=IMPACT_SAMPLE_DEFAULT):
        """Run the impact analysis on a live proposal: the one
        named (by id, or by its number in the sitting's live
        list), the only live one, or — with several live — the
        one picked at the prompt.

        The report judges the originating threads live vs
        hypothetical, plus a sample of active threads — the
        verdict material for accept / decline. A proposal with
        no rejection has no originating threads, so its report
        is just the sample. Read-only: it changes no scores and
        no threads. 2 LLM calls per thread (a weight-only
        proposal uses none — its booleans cannot change, so the
        stored score_elements are recomputed).
        """
        return self._pick_or_run_proposal(
            "impact", proposal_id, args,
            lambda record: self._do_impact(record, sample_size))

    def _do_impact(self, record, sample_size):
        stored = record.get("impact")
        if stored is not None:
            # A sweep proposal's impact was computed (and paid
            # for) at proposal time: show the stored one, do not
            # re-judge. The live computation below is for a
            # proposal recorded this sitting, which has none yet.
            text = self._format_stored_impact(stored, record)
            return self._respond(
                "impact",
                proposal_id=record["id"],
                reason=record["reason"],
                characteristic=record["characteristic"],
                report=text,
                report_detail=text,
                summary=stored.get("summary") or {},
                next=[
                    self._next_move("accept", "implement this proposal"),
                    self._next_move("decline", "reject this proposal"),
                    self._next_move("propose", "propose another change"),
                    self._next_move("summary", "the whole picture"),
                ],
            )
        if not hasattr(self.disc, "get_diff_impact"):
            raise ValueError(
                "this disc has no impact analysis — get_diff_impact "
                "is not available"
            )
        report = self.disc.get_diff_impact(
            record, sample_size=sample_size)
        return self._respond(
            "impact",
            proposal_id=record["id"],
            reason=record["reason"],
            characteristic=record["characteristic"],
            report=self._format_impact(report),
            report_detail=str(report),
            summary=report.summary,
            next=[
                self._next_move("accept", "implement this proposal"),
                self._next_move("decline", "reject this proposal"),
                self._next_move("propose", "propose another change"),
                self._next_move("summary", "the whole picture"),
            ],
        )

    def accept(self, *args, proposal_id=_MISSING):
        """Implement a live proposal: the one named (by id, or by
        its number in the sitting's live list), the only live
        one, or — with several live — the one picked at the
        prompt.

        Writes the characteristics file (the engine's
        characteristics_path) with the version bumped, and
        consumes the originating rejections. The running engine
        does not hot-reload — the new version takes effect on the
        next import. The decided proposal leaves the live list;
        the others stay live.
        """
        # Deciding ends any in-progress prompt (a decline note
        # for a proposal that is now implemented is moot).
        self._abandon_pending()
        return self._pick_or_run_proposal(
            "accept", proposal_id, args, self._do_accept)

    def _do_accept(self, record):
        result = self.ev.implement_proposal(record["id"])
        self._drop_live_proposal(record)
        return self._respond(
            "proposal_accepted",
            proposal_id=record["id"],
            operation=record.get("operation", "edit"),
            reason=record["reason"],
            characteristic=record["characteristic"],
            changes=record["changes"],
            new_version=result.get("implemented_version"),
            # The record keeps originating_notes, not event_ids.
            event_count=len(record.get("originating_notes") or []),
            next=self._funnel_exits(),
        )

    def decline(self, *args, note=_MISSING, proposal_id=_MISSING):
        """Reject a live proposal: the one named (by id, or by its
        number in the sitting's live list), the only live one, or
        — with several live — the one picked at the prompt, then
        the note.

        The note is required — the verdict rationale is the point
        of recording the rejection. A call with a note runs at
        once; a bare call prompts for it. The decided proposal
        leaves the live list; the others stay live.
        """
        if proposal_id is not _MISSING:
            record = self._live_proposal(proposal_id)
            ask = ["note"]
        elif len(self.proposals) == 1:
            record = self.proposals[0]
            ask = ["note"]
        elif not self.proposals:
            raise ValueError(
                "no proposal recorded in this session — propose one "
                "first (s.propose())"
            )
        else:
            record = None
            ask = ["proposal_id", "note"]
        provided = {"note": note}
        if "proposal_id" in ask:
            provided["proposal_id"] = proposal_id
        return self._prompt_or_run(
            "decline", None, None, ask, provided, args,
            lambda collected: self._do_decline(
                record or self._live_proposal(
                    collected["proposal_id"]),
                collected["note"]),
        )

    def _pick_or_run_proposal(self, action, proposal_id, args, run):
        """Run with the proposal a method acts on: the one named
        (by id, or by its number in the sitting's live list — a
        positional arg or the proposal_id kwarg), the only live
        one, or — with several live — the pick prompt, which asks
        which one by number. A named proposal that is not live
        raises; no live proposal raises. An answer to the pick
        prompt goes through the prompt engine, so the flow
        clears instead of running past it."""
        if proposal_id is not _MISSING:
            return run(self._live_proposal(proposal_id))
        if len(args) > 1:
            raise ValueError(
                f"too many answers for {action}: got "
                f"{len(args)} positional values, the prompt "
                "only takes 1")
        if args:
            # A named proposal: validate it against the live list
            # now, so a bad number raises "no live proposal"
            # instead of opening a pick prompt that cannot be
            # answered. When the pick prompt is already open, the
            # answer goes through the prompt engine so the flow
            # clears instead of running past it.
            record = self._live_proposal(args[0])
            if self._pick_prompt_pending(action):
                return self._prompt_or_run(
                    action, None, None, ["proposal_id"],
                    {"proposal_id": proposal_id}, args,
                    lambda collected: run(self._live_proposal(
                        collected["proposal_id"])),
                )
            return run(record)
        if not self.proposals:
            raise ValueError(
                "no proposal recorded in this session — propose one "
                "first (s.propose())"
            )
        if len(self.proposals) == 1:
            return run(self.proposals[0])
        return self._prompt_or_run(
            action, None, None, ["proposal_id"],
            {"proposal_id": proposal_id}, args,
            lambda collected: run(self._live_proposal(
                collected["proposal_id"])),
        )

    def _pick_prompt_pending(self, action):
        """Whether the pick prompt for this action is open."""
        return (self.pending is not None
                and self.pending["action"] == action
                and self.pending.get("ask") == ["proposal_id"])

    def _live_proposal(self, ref):
        """A live proposal by id, or by its number in the
        sitting's live list (1-based, oldest first) — the pick
        step's values are numbers, a method call takes either."""
        for record in self.proposals:
            if record["id"] == ref:
                return record
        if isinstance(ref, str) and ref.isdigit():
            index = int(ref) - 1
            if 0 <= index < len(self.proposals):
                return self.proposals[index]
        raise ValueError(
            f"no live proposal {ref!r} in this session")

    def _record_live_proposal(self, record):
        """A recorded proposal joins this sitting's live list;
        the latest is the current one."""
        self.proposals.append(record)
        self.current_proposal = record

    def _drop_live_proposal(self, record):
        """A decided proposal leaves the live list; the current
        one is the latest still live, or None."""
        self.proposals = [r for r in self.proposals
                          if r["id"] != record["id"]]
        self.current_proposal = (
            self.proposals[-1] if self.proposals else None)

    def _funnel_exits(self):
        """The miniflow's exits after a decision: a new proposal,
        or a funnel stage."""
        return [
            self._next_move("propose", "propose another change"),
            self._next_move("next_batch", "the next batch"),
            self._next_move("next_batch", "review modified threads",
                           {"section": "modified"}, word="modified"),
            self._review_rejected_move(),
            self._next_move("summary", "the whole picture"),
        ]

    def _section_entries(self):
        """(word, section, label) for every batch section, in
        BATCH_SECTIONS order — the 'new' section is the 'batch'
        word."""
        return [
            ("batch" if section == "new" else section,
             section, SECTION_LABELS[section])
            for section in BATCH_SECTIONS
        ]

    def _start_next(self):
        """The session's front door, found not hardcoded: one
        move per batch section (from BATCH_SECTIONS), then the
        flows (from FLOW_ENTRIES). A new section or flow appears
        here, in the loop's words, and in the help, with no
        other change."""
        moves = []
        for word, section, label in self._section_entries():
            moves.append(self._next_move(
                "next_batch", label, {"section": section}, word=word))
        for word, (method, kwargs, label) in FLOW_ENTRIES.items():
            moves.append(self._next_move(
                method, label, kwargs, word=word))
        return moves

    def _propose_groups(self):
        """Rejection groups to propose from: [{reason, count,
        sample_note, event_ids, notes}] largest first. Note-only
        rejections (reason None) form their own group but cannot
        be proposed from — no reason maps to a characteristic —
        so they are excluded."""
        review = self.ev.review_rejections()
        groups = []
        for reason, entries in review.groups.items():
            if reason is None:
                continue
            notes = [
                {"thread_id": e.get("thread_id"), "note": e.get("note")}
                for e in entries
            ]
            sample = next(
                (n["note"] for n in notes if n["note"]), None)
            groups.append({
                "reason": reason,
                "count": len(entries),
                "sample_note": sample,
                "event_ids": [e.get("event_id") for e in entries
                             if e.get("event_id")],
                "notes": notes,
            })
        return groups

    def _propose_reason(self, collected):
        """The propose flow's real reason: None for 'none' (no
        rejection) or an unanswered reason step. The record and
        the engine see None; the word 'none' never leaves the
        session."""
        reason = collected.get("reason")
        return None if reason in (None, _NO_REJECTION) else reason

    def _propose_prefill_values(self):
        """The previous propose flow's answers, as the keep values
        for a new propose flow: reason, characteristic, and the
        change triple. The latest live proposal first; when there
        is none, the answers from the most recently abandoned
        propose flow (a draft dropped at 'back' to fix the value).
        {} when neither exists — the first propose in a sitting
        asks everything fresh. A reason-less proposal keeps
        'none' at the reason step."""
        record = self.current_proposal
        if record is not None:
            changes = record.get("changes") or []
            change = changes[0] if changes else {}
            source = {
                "reason": record.get("reason"),
                "characteristic": record.get("characteristic"),
                "field": change.get("field"),
                "action": change.get("action"),
                "value": change.get("value"),
            }
        else:
            source = dict(
                getattr(self, "_last_propose_collected", {}) or {})
        if "reason" in source and source["reason"] is None:
            source["reason"] = _NO_REJECTION
        return {k: v for k, v in source.items() if v is not None}

    def _propose_entry(self, collected):
        """The characteristic's live entry for the propose flow:
        the picked characteristic, or the reason's."""
        name = collected.get("characteristic")
        if name is not None:
            return self.ev.characteristics.get(name) or {}
        reason = self._propose_reason(collected)
        if reason is None:
            return {}
        return self._propose_characteristic(reason)[1]

    def _characteristic_dict(self, name, entry):
        """The propose prompt's characteristic block: the live
        entry's fields, in the shape the response carries."""
        return {
            "name": name,
            "polarity": entry.get("polarity"),
            "weight": entry.get("weight"),
            "description": entry.get("description"),
            "rejection_reason": entry.get("rejection_reason"),
            "rejection_description": entry.get(
                "rejection_description"),
            "examples": list(entry.get("examples") or []),
            "version": self.ev.characteristics_version,
        }

    def _propose_characteristic(self, reason):
        """(name, entry) for a rejection reason: EVALUATION_REASONS
        maps_to the characteristic; the entry is the live
        dictionary's."""
        spec = self._rejection_reasons().get(reason)
        name = spec.get("maps_to") if spec else None
        entry = self.ev.characteristics.get(name) if name else None
        if entry is None:
            raise ValueError(
                f"no characteristic for reason {reason!r}")
        return name, entry

    def _propose_context(self, reason):
        """The propose prompt's context for a reason: the
        characteristic's current entry and the group's notes, as
        the response dict carries them."""
        groups = {g["reason"]: g for g in self._propose_groups()}
        group = groups.get(reason)
        if group is None:
            raise ValueError(
                f"no rejection group for reason {reason!r}")
        name, entry = self._propose_characteristic(reason)
        return self._characteristic_dict(name, entry), group["notes"]

    def _do_propose_check(self, collected):
        """Run the step-5 check on the collected change, then hold
        the flow at the confirm step: the diff is shown, and only
        'confirm' records it. The pending flow is NOT cleared —
        this run is called with clear=False, so the transition
        below survives _run_collected. A reason names the
        rejection group (its events ground the diff); 'none'
        names no group, so the diff is grounded in nothing and
        the characteristic is the one picked directly."""
        reason = self._propose_reason(collected)
        characteristic = collected.get("characteristic")
        if reason is not None:
            groups = {g["reason"]: g for g in self._propose_groups()}
            group = groups.get(reason)
            if group is None:
                raise ValueError(
                    f"no rejection group for reason {reason!r}")
            event_ids = group["event_ids"]
        else:
            if characteristic is None:
                raise ValueError(
                    "a proposal needs a rejection reason or a "
                    "characteristic — pick one")
            event_ids = []
        changes = [{
            "field": collected["field"],
            "action": collected["action"],
            "value": collected.get("value"),
        }]
        diff = _check_characteristics_change(
            self.ev.characteristics, reason, changes,
            self.ev.characteristics_version,
            event_ids=event_ids, characteristic=characteristic)
        pending = self.pending
        pending["checked"] = diff
        pending["ask"] = ["confirm"]
        pending["step"] = 0
        # collected keeps the phase-1 answers (the header shows
        # them); the confirm step is the only open param.
        return self._prompt_response()

    def _do_propose_record(self, collected):
        """Record the checked diff as a proposal. The diff is the
        one the check normalized (old/new included); the record
        carries its event_ids, so the proposal stays grounded in
        the rejections that motivated it."""
        diff = self.pending["checked"]
        record = self.ev.record_proposal(diff)
        self._record_live_proposal(record)
        self.tally["proposals"] += 1
        return self._respond(
            "proposal_recorded",
            proposal_id=record["id"],
            operation=record.get("operation", "edit"),
            reason=record["reason"],
            characteristic=record["characteristic"],
            changes=record["changes"],
            # The record keeps originating_notes, not event_ids —
            # the checked diff is where the ids live.
            event_ids=diff.get("event_ids") or [],
            next=[
                self._next_move("impact", "run the impact analysis"),
                self._next_move("propose", "propose another change"),
                self._next_move("summary", "the whole picture"),
            ],
        )

    def _do_decline(self, record, note):
        self.ev.reject_proposal(record["id"], note)
        self._drop_live_proposal(record)
        return self._respond(
            "proposal_declined",
            proposal_id=record["id"],
            reason=record["reason"],
            characteristic=record["characteristic"],
            note=note,
            next=self._funnel_exits(),
        )

    def _format_impact_entry(self, entry, characteristic):
        """One impact entry as one line: the boolean's move and
        the score's move. A boolean that exists under only one
        dictionary is None there, shown as —."""
        def _bool(value):
            return "—" if value is None else value
        return (
            f"{entry['thread_id']}: {characteristic} "
            f"{_bool(entry['live_boolean'])} -> "
            f"{_bool(entry['hypothetical_boolean'])}, score "
            f"{entry['live_score']:g} -> "
            f"{entry['hypothetical_score']:g}"
        )

    def _format_impact_entry_file(self, entry):
        """One impact entry for a whole-file proposal: the flipped
        characteristics with their moves (a boolean that exists
        under only one dictionary is None there, shown as —), and
        the score's move. No single characteristic to name, so the
        entry names what moved."""
        live_chars = entry.get("live_characteristics") or {}
        hypo_chars = entry.get("hypothetical_characteristics") or {}

        def _bool(mapping, name):
            value = mapping.get(name)
            return "—" if value is None else ("T" if value else "F")

        moves = ", ".join(
            f"{name} {_bool(live_chars, name)}->"
            f"{_bool(hypo_chars, name)}"
            for name in entry.get("flipped") or [])
        return (
            f"{entry['thread_id']}: {moves or 'no flips'}, score "
            f"{entry['live_score']:g} -> "
            f"{entry['hypothetical_score']:g}"
        )

    def _format_impact(self, report):
        """The impact report, compact: one line per thread, no
        dialogue — the full deep-dive stays in the response dict
        as report_detail. Both renderers print this text."""
        if report.operation == "file":
            sampled = (len(report.changed) + len(report.unchanged))
            lines = [
                f"Impact — proposal {report.proposal_id} (new file, "
                f"{len(report.changed_characteristics)} characteristics "
                f"changed), "
                f"sample: {sampled} active threads:",
                f"Originating threads ({len(report.originating)}) — "
                "the case that motivated it:",
            ]
            for entry in report.originating:
                lines.append(
                    "  - " + self._format_impact_entry_file(entry))
            lines.append(f"Sample ({sampled} threads):")
            lines.append(
                f"  changed: {len(report.changed)}"
                + ("" if not report.changed else " — " + "; ".join(
                    self._format_impact_entry_file(e)
                    for e in report.changed))
            )
            lines.append(f"  unchanged: {len(report.unchanged)}")
            crossings = report.threshold_crossings
            lines.append(
                f"  threshold crossings: {len(crossings)}"
                + ("" if not crossings else " — " + "; ".join(
                    self._format_impact_entry_file(e)
                    for e in crossings))
            )
            return "\n".join(lines)
        char = report.characteristic
        sampled = (len(report.newly_true) + len(report.newly_false)
                   + len(report.unchanged))
        lines = [
            f"Impact — proposal {report.proposal_id} "
            f"({report.reason or 'no rejection'} -> {char}), "
            f"sample: {sampled} active threads:",
            f"Originating threads ({len(report.originating)}) — "
            "the case that motivated it:",
        ]
        for entry in report.originating:
            lines.append(
                "  - " + self._format_impact_entry(entry, char))
        lines.append(f"Sample ({sampled} threads):")
        for name, entries in (
                ("newly true", report.newly_true),
                ("newly false", report.newly_false)):
            lines.append(
                f"  {name}: {len(entries)}"
                + ("" if not entries else " — " + "; ".join(
                    self._format_impact_entry(e, char)
                    for e in entries))
            )
        lines.append(f"  unchanged: {len(report.unchanged)}")
        crossings = report.threshold_crossings
        lines.append(
            f"  threshold crossings: {len(crossings)}"
            + ("" if not crossings else " — " + "; ".join(
                self._format_impact_entry(e, char)
                for e in crossings))
        )
        return "\n".join(lines)

    def _format_stored_impact(self, stored, record):
        """A stored impact, in the same compact shape as the live
        one: one line per thread, no dialogue. The stored form
        carries the originating, changed (or newly true/false),
        and threshold-crossing entries; the unchanged are a count
        only, as in the live print. Marked 'stored' in the header
        so it is never mistaken for a fresh judgment."""
        summary = stored.get("summary") or {}
        sampled = (summary.get("changed", 0)
                   + summary.get("newly_true", 0)
                   + summary.get("newly_false", 0)
                   + summary.get("unchanged", 0))
        version = stored.get("characteristics_version")
        if record.get("operation") == "file":
            changed_chars = record.get("changes") or []
            lines = [
                f"Impact — proposal {record['id']} (new file, "
                f"{len(changed_chars)} characteristics changed), "
                f"sample: {sampled} active threads "
                f"(stored, characteristics v{version}):",
                f"Originating threads "
                f"({len(stored.get('originating') or [])}) — "
                "the case that motivated it:",
            ]
            for entry in stored.get("originating") or []:
                lines.append(
                    "  - " + self._format_impact_entry_file(entry))
            lines.append(f"Sample ({sampled} threads):")
            changed = stored.get("changed") or []
            lines.append(
                f"  changed: {len(changed)}"
                + ("" if not changed else " — " + "; ".join(
                    self._format_impact_entry_file(e) for e in changed))
            )
            lines.append(f"  unchanged: {summary.get('unchanged', 0)}")
            crossings = stored.get("threshold_crossings") or []
            lines.append(
                f"  threshold crossings: {len(crossings)}"
                + ("" if not crossings else " — " + "; ".join(
                    self._format_impact_entry_file(e) for e in crossings))
            )
            return "\n".join(lines)
        char = record.get("characteristic")
        lines = [
            f"Impact — proposal {record['id']} "
            f"({record.get('reason') or 'no rejection'} -> {char}), "
            f"sample: {sampled} active threads "
            f"(stored, characteristics v{version}):",
            f"Originating threads "
            f"({len(stored.get('originating') or [])}) — "
            "the case that motivated it:",
        ]
        for entry in stored.get("originating") or []:
            lines.append(
                "  - " + self._format_impact_entry(entry, char))
        lines.append(f"Sample ({sampled} threads):")
        for name, entries in (
                ("newly true", stored.get("newly_true") or []),
                ("newly false", stored.get("newly_false") or [])):
            lines.append(
                f"  {name}: {len(entries)}"
                + ("" if not entries else " — " + "; ".join(
                    self._format_impact_entry(e, char)
                    for e in entries))
            )
        lines.append(f"  unchanged: {summary.get('unchanged', 0)}")
        crossings = stored.get("threshold_crossings") or []
        lines.append(
            f"  threshold crossings: {len(crossings)}"
            + ("" if not crossings else " — " + "; ".join(
                self._format_impact_entry(e, char)
                for e in crossings))
        )
        return "\n".join(lines)

    def summary(self):
        """The whole picture: the digest plus this session.

        A read — it does not abandon a pending prompt, and it
        does not log views. The digest is the project's state;
        the session record is this sitting's tally, the threads
        viewed this session, the current thread, and the batch.
        """
        result = _digest(self.disc)
        return self._respond(
            "summary",
            digest=result,
            session={
                "tally": dict(self.tally),
                "proposals": [
                    {"n": i + 1, "id": r["id"],
                     "characteristic": r["characteristic"],
                     "reason": r["reason"],
                     "operation": r.get("operation", "edit"),
                     "change_count": len(r.get("changes") or [])}
                    for i, r in enumerate(self.proposals)
                ],
                "viewed_this_session": sorted(self.viewed),
                "current_thread": self.current_id,
                "batch": (
                    None if self.batch is None else {
                        "section": self.batch["section"],
                        "sort_by": self.batch["sort_by"],
                        "limit": self.batch["limit"],
                        "threads": len(self.batch["threads"]),
                        "index": self.batch["index"],
                    }
                ),
            },
            pending=self._pending_note(),
            next=[
                self._next_move("next_batch", "the next batch"),
                self._next_move("summary", "refresh this picture"),
                self._review_rejected_move(),
            ],
        )

    # ------------------------------------------------------------------
    # the loop: the notebook's human client over the methods above
    # ------------------------------------------------------------------

    def run(self, input_fn=None, print_fn=None):
        """The interactive loop: read a word, act, print, repeat.

        input_fn defaults to input, print_fn to print; both are
        injectable so the loop can be driven by a script. The
        user responds with only the relevant information — the
        bare word ('modify', 'set', 'quote'), never a call.
        back abandons the pending prompt and goes up one level;
        quit exits from anywhere. Quitting loses nothing —
        decisions are saved as evaluation events.
        """
        read = input if input_fn is None else input_fn
        write = print if print_fn is None else print_fn
        self._echo = False
        try:
            # The greeting is the start response, rendered — the
            # same dict the loop re-renders on an empty line, so
            # the first message and the re-render cannot drift.
            write("Session started.")
            for line in self._last_sweep_summary_lines():
                write(line)
            write(self._render_loop(self._current_state_response()))
            while True:
                try:
                    line = read("> ")
                except (EOFError, KeyboardInterrupt):
                    break
                line = (line or "").strip()
                if not line:
                    write(self._render_loop(self._current_state_response()))
                    continue
                if line == "quit":
                    break
                try:
                    resp = self._dispatch_loop(line)
                except NotViewedError as exc:
                    write(
                        f"{exc.thread_id} was not viewed in this session — "
                        "type its id to open it."
                    )
                    continue
                except ValueError as exc:
                    write(str(exc))
                    # Re-render where the user is, so the options
                    # are in front of them again (the prompt when
                    # one is open, else the current state).
                    write(self._render_loop(self._current_state_response()))
                    continue
                if resp is None:
                    break
                write(self._render_loop(resp))
        finally:
            self._echo = True
        write(
            "Session ended. Your decisions are saved as evaluation "
            "events — nothing is lost."
        )
        return self

    # ------------------------------------------------------------------
    # responses
    # ------------------------------------------------------------------

    def _respond(self, kind, **fields):
        """Build a response dict, print it (method flavour, unless
        the loop has echo off), and return it. The dict is the
        data; the print is the rendering of the same dict."""
        resp = {"kind": kind, "ok": True, **fields}
        if self._echo:
            print(self._render_method(resp))
        return resp

    def _next_move(self, action, label, args=None, word=None):
        """One next move: the action, what it does, the args for
        the method call, and the loop's word for it (None when the
        move has no loop form — it is method-only). The loop's
        word for a batch is 'batch', not the method name."""
        if word is None:
            word = "batch" if action == "next_batch" else action
        return {
            "action": action,
            "label": label,
            "args": dict(args or {}),
            "word": word,
        }

    def _review_rejected_move(self):
        """The next move to the rejection review, offered
        wherever the session's next moves are listed — after a
        decision, at the end of a batch, and from the summary."""
        return self._next_move(
            "next_batch", "review rejected threads",
            {"section": "rejected"}, word="rejected",
        )

    def _action_label(self, action):
        return {
            "reject": "reject this thread",
            "modify": "change one thing",
            "defer": "set it aside",
            "expand": "wider dialogue (5000 chars)",
            "score": "show the score breakdown",
            "make_audio": "make the audio",
            "make_asset": "make the asset",
            "next": "the next thread in this batch",
            "prev": "the previous thread",
            "summary": "the whole picture",
            "next_batch": "the next batch",
            "show": "open a thread",
            "back": "step back",
            "quit": "stop",
            "propose": "propose a characteristics change",
            "impact": "run the impact analysis",
            "accept": "implement this proposal",
            "decline": "reject this proposal",
        }.get(action, action)

    def _rejected_group_header(self, reason, count):
        """One group header for a rejected batch listing:
        the reason and how many threads carry it. Note-only
        rejections (no reason) are the 'note only' group."""
        label = "note only" if reason is None else reason
        noun = "thread" if count == 1 else "threads"
        return f"{label} — {count} {noun}"

    def _rejected_next(self):
        """The next moves after a rejected batch: propose a
        characteristics change, or review another slice — not
        further review of the rejected threads themselves."""
        method, kwargs, label = FLOW_ENTRIES["propose"]
        moves = [self._next_move(method, label, kwargs, word="propose")]
        for word, section, label in self._section_entries():
            if section == "rejected":
                continue
            moves.append(self._next_move(
                "next_batch", label, {"section": section}, word=word))
        method, kwargs, label = FLOW_ENTRIES["agenda"]
        moves.append(self._next_move(
            method, label, kwargs, word="agenda"))
        method, kwargs, label = FLOW_ENTRIES["recent"]
        moves.append(self._next_move(method, label, kwargs, word="recent"))
        return moves

    def _batch_next(self):
        """The next moves after a batch listing."""
        if self.batch["section"] == "rejected":
            return self._rejected_next()
        moves = []
        threads = self.batch["threads"]
        if threads:
            first = threads[0]["id"]
            moves.append(self._next_move(
                "show", "open a thread", {"thread_id": first}, word=first,
            ))
            moves.append(self._next_move(
                "expand", "expand its dialogue",
                {"thread_id": first, "expand_chars": EXPAND_CHARS_DEFAULT},
                word=None,
            ))
        moves.append(self._next_move("next", "walk the batch"))
        if self.batch["sort_by"] != "date":
            # The other sort for this batch, as a word — a batch
            # already in date order has nothing to re-sort to.
            moves.append(self._next_move(
                "next_batch", "newest threads first",
                {"sort_by": "date"}, word="recent",
            ))
        return moves

    def _level_next(self):
        """The next moves for the current level (for back's no-op)."""
        if self._level == "thread":
            return [
                self._next_move(a, self._action_label(a))
                for a in self._available_actions_for(self.current_id)
            ]
        if self._level == "batch":
            return self._batch_next()
        return [self._next_move("next_batch", "ask for a batch")]

    # ------------------------------------------------------------------
    # threads, stages, and the workflow
    # ------------------------------------------------------------------

    def _get_thread_or_raise(self, thread_id):
        thread = self.disc.get_thread(thread_id)
        if thread is None:
            raise ValueError(f"no thread with id {thread_id!r}")
        return thread

    def _resolve_thread_id(self, thread_id):
        """An explicit id, or the session's current thread."""
        if thread_id is not None:
            return thread_id
        if self.current_id is None:
            raise ValueError(
                "no current thread — open one first "
                "(show it, or next through a batch)"
            )
        return self.current_id

    def _open(self, thread_id):
        """Open a thread: log the view (once per session) and make
        it current. Idempotent — a thread already viewed this
        session logs no second view event."""
        thread = self._get_thread_or_raise(thread_id)
        if thread_id not in self.viewed:
            self.ev.log_evaluation(thread_id, "view")
            self.viewed.add(thread_id)
        self.current_id = thread_id
        self._level = "thread"
        if self.batch is not None:
            for i, s in enumerate(self.batch["threads"]):
                if s["id"] == thread_id:
                    self.batch["index"] = i
                    break
        return thread

    def _transcript_display_name(self, thread):
        """Human name for a thread's transcript, for every print
        that names it: the stored display name, else the project's
        raw name, else the id. get_transcript_display_name never
        raises and never returns empty, so this is always a name.
        """
        return self.disc.get_transcript_display_name(
            thread.get("transcript_id"))

    def _summary(self, thread):
        """The slim summary (the digest's shape): id, transcript,
        title, quote, score, stage, modified, next_step. No
        dialogue."""
        tid = thread["id"]
        stage = self.ev.thread_stage(thread)
        modified = self.ev.is_modified(tid)
        return {
            "id": tid,
            "transcript_id": thread.get("transcript_id"),
            "transcript_display_name": self._transcript_display_name(thread),
            "thread_title": thread.get("thread_title"),
            "quote": thread.get("quote"),
            "score": thread.get("score"),
            "stage": stage,
            "modified": modified,
            "next_step": self._workflow_next_step(stage, modified),
        }

    def _workflow_next_step(self, stage, modified):
        if self.workflow is None:
            return None
        return _workflow_next_step(self.workflow, stage, modified)

    def _available_actions_for(self, thread_id):
        """The session actions offered for a thread, in order:
        the workflow's available transitions (mapped to session
        methods, 'view' skipped) with expand inserted after
        defer — or the full set when there is no workflow."""
        if self.workflow is None:
            return ["reject", "modify", "defer", "expand", "score",
                    "make_audio", "make_asset"]
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        modified = self.ev.is_modified(thread_id)
        actions = []
        for record in _workflow_available(self.workflow, stage, modified):
            name = record["name"]
            if name == "view":
                continue
            if name in ("reject", "modify", "defer",
                        "make_audio", "prepare", "make_asset"):
                actions.append(name)
        if "defer" in actions:
            actions.insert(actions.index("defer") + 1, "expand")
        elif "expand" not in actions:
            actions.append("expand")
        if "expand" in actions:
            actions.insert(actions.index("expand") + 1, "score")
        else:
            actions.append("score")
        return actions

    def _require_available(self, transition, thread):
        """The workflow's say-so: the transition must be offered
        from the thread's stage, or the error names the stage and
        what is available. No workflow, no enforcement."""
        if self.workflow is None:
            return
        stage = self.ev.thread_stage(thread)
        modified = self.ev.is_modified(thread["id"])
        names = [
            record["name"]
            for record in _workflow_available(self.workflow, stage, modified)
        ]
        if transition not in names:
            raise ValueError(
                f"{transition} is not available — thread "
                f"{thread['id']!r} is {stage}"
                + (" (modified)" if modified else "")
                + f"; available: {', '.join(names) or 'none'}"
            )

    def _require_viewed(self, thread_id):
        """The viewed-this-session gate."""
        if thread_id not in self.viewed:
            raise NotViewedError(thread_id)

    def _prepare_decision(self, transition, thread_id):
        """The entry checks for a decision: resolve the thread,
        the workflow's say-so, then the viewed gate. Returns
        (thread_id, thread)."""
        thread_id = self._resolve_thread_id(thread_id)
        thread = self._get_thread_or_raise(thread_id)
        self._require_available(transition, thread)
        self._require_viewed(thread_id)
        return thread_id, thread

    def _thread_response(self, thread_id, thread=None, dialogue=None,
                         expanded=False, expand_chars=None, note=None,
                         change=None):
        """The thread view response. Opens the thread when it is
        not already open (logging the view); a thread passed in
        (e.g. the post-modify thread) is used as-is, with no new
        view event. The dialogue shown is the thread's own, or the
        expanded one when expand asked for it."""
        if thread is None:
            thread = self._open(thread_id)
        else:
            self.current_id = thread["id"]
            self._level = "thread"
            if self.batch is not None:
                for i, s in enumerate(self.batch["threads"]):
                    if s["id"] == thread["id"]:
                        self.batch["index"] = i
                        break
        stage = self.ev.thread_stage(thread)
        modified = self.ev.is_modified(thread["id"])
        next_step = self._workflow_next_step(stage, modified)
        actions = self._available_actions_for(thread["id"])
        view_dialogue = (
            dialogue if dialogue is not None
            else thread.get("dialogue") or []
        )
        return self._respond(
            "thread",
            thread_id=thread["id"],
            thread=thread,
            dialogue=view_dialogue,
            quote=thread.get("quote"),
            thread_title=thread.get("thread_title"),
            transcript_id=thread.get("transcript_id"),
            transcript_display_name=self._transcript_display_name(thread),
            score=thread.get("score"),
            stage=stage,
            modified=modified,
            next_step=next_step,
            actions=actions,
            expanded=expanded,
            expand_chars=expand_chars,
            change=change,
            pending=self._pending_note(),
            note=note,
            next=[
                self._next_move(
                    a, self._action_label(a),
                    {"expand_chars": EXPAND_CHARS_DEFAULT}
                    if a == "expand" else {},
                )
                for a in actions
            ],
        )

    # ------------------------------------------------------------------
    # schemas (read from the disc, never hardcoded)
    # ------------------------------------------------------------------

    def _modify_schema(self):
        """The modify field/action vocabulary, from the disc's own
        MODIFY_THREAD_SCHEMA (via the bound method's schema attr
        when present)."""
        if getattr(self, "_modify_schema_cache", None) is None:
            schema = None
            bound = getattr(self.disc, "modify_thread", None)
            attr = getattr(bound, "_schema_attr", None)
            if attr:
                schema = getattr(self.disc, attr, None)
            if schema is None:
                schema = getattr(self.disc, "MODIFY_THREAD_SCHEMA", None)
            if schema is None:
                raise ValueError(
                    "this disc has no modify schema — modify cannot "
                    "offer its field/action lists"
                )
            self._modify_schema_cache = schema
        return self._modify_schema_cache

    def _asset_registry(self):
        """The project's asset registry, from the disc (loaded at
        import from the project's registry Markdown file). The
        file order is the ask order; the in_config rows are the
        schema."""
        registry = getattr(self.disc, "ASSET_REGISTRY", None)
        if not registry:
            raise ValueError(
                "this disc has no asset registry — it cannot make "
                "assets (no registry file loaded)"
            )
        return registry

    def _asset_ask_list(self, registry):
        """The make_asset ask order: the registry's file order,
        skipping rows that are neither config keys nor written
        back (a read-only display row is shown in the header,
        not asked)."""
        return [
            name for name, spec in registry.items()
            if spec.get("in_config", True) or spec.get("write")
        ]

    def _asset_prefill_values(self, thread):
        """The registry-owned values for this thread, as keep
        values: {field: value} for every ask row whose read
        resolves to a non-empty value. A thread row reads the
        thread field; a case row calls the engine method named
        in the row (fail loud when the method is missing). The
        write of every ask row is checked here too, so a missing
        write fails before the user answers anything. Asset rows
        with no read prefill from the thread's prepared folder
        when one exists — the literal values prepare stored
        (background, speaker_role, affiliation) and svg_emoji,
        whose stored value is the resized path — except
        clip_desc (the stored sentence would double-wrap), which
        still asks fresh."""
        registry = self._asset_registry()
        ask = self._asset_ask_list(registry)
        transcript_id = thread["transcript_id"]
        prefilled = {}
        for name in ask:
            spec = registry[name]
            read = spec.get("read")
            if read:
                if spec["owner"] == "thread":
                    value = thread.get(read)
                else:
                    method = getattr(self.disc, read, None)
                    if method is None:
                        raise ValueError(
                            f"this disc has no {read!r} — the asset "
                            f"registry needs it to read {name!r}"
                        )
                    value = method(transcript_id)
                if isinstance(value, str) and value.strip():
                    prefilled[name] = value
            write = spec.get("write")
            if write:
                if spec["owner"] == "thread":
                    if getattr(self.disc, "modify_thread", None) is None:
                        raise ValueError(
                            "this disc has no modify_thread — the "
                            "asset registry needs it to write back "
                            f"{name!r}"
                        )
                elif getattr(self.disc, write, None) is None:
                    raise ValueError(
                        f"this disc has no {write!r} — the asset "
                        f"registry needs it to write back {name!r}"
                    )
        # The prepared folder's stored config carries the values
        # prepare collected for the asset rows, which have no
        # owner to read from. Prefill them from it — including
        # svg_emoji, whose stored value is the resized path (his
        # call: a non-idempotent resize may land the render in a
        # new folder, accepted). Only clip_desc is excluded (see
        # the docstring). A row already prefilled above keeps the
        # owner's value — the stored config never overrides it.
        prepared = self._prepared_config(thread)
        for name in ask:
            if name in prefilled:
                continue
            if registry[name].get("owner") != "asset":
                continue
            if name == "clip_desc":
                continue
            value = prepared.get(name)
            if isinstance(value, str) and value.strip():
                prefilled[name] = value
        return prefilled

    def _prepared_config(self, thread):
        """The stored asset_config.json of this thread's prepared
        folder, or {} when there is none or it can't be read.
        Best-effort: a missing/unreadable config just means no
        prefill — the prompt asks fresh, as before."""
        try:
            folders = self.ev._prepared_folders()
        except Exception:
            return {}
        entry = folders.get(thread.get("id"))
        if not entry:
            return {}
        _asset_id, folder = entry
        try:
            config = self.disc.fs.read_json(folder / "asset_config.json")
        except Exception:
            return {}
        return config if isinstance(config, dict) else {}

    def _asset_write_back(self, thread_id, collected, owner=None):
        """Write back the owned rows whose collected value differs
        from the owner's (the keep value, or nothing stored).
        With owner="case" only case-owned rows are written (the
        call that runs before the asset is made, because the
        config reads them from the store); with owner="thread"
        only thread-owned rows (the call after the asset is made,
        because the render reads them from the collected config).
        With no owner, every owned row. Each failure is reported,
        not raised. A thread write goes through modify_thread
        (replace=True), so it stamps modified_at and logs a modify
        event, like a modify step. Returns
        [{field, label, status, value/error}].
        """
        registry = self._asset_registry()
        prefilled = (self.pending or {}).get("prefilled") or {}
        thread = self._get_thread_or_raise(thread_id)
        transcript_id = thread["transcript_id"]
        wrote = []
        for name, spec in registry.items():
            if owner is not None and spec.get("owner") != owner:
                continue
            write = spec.get("write")
            if not write:
                continue
            value = collected.get(name)
            if value is None:
                continue
            if value == prefilled.get(name):
                continue
            try:
                if spec["owner"] == "thread":
                    changes = [{"field": write, "action": "set",
                                "value": value}]
                    self.disc.modify_thread(
                        thread_id, changes, replace=True)
                    # The engine logs no evaluation event for a
                    # modify; the caller does.
                    self.ev.log_evaluation(
                        thread_id, "modify", modifications=changes)
                    self.tally["modified"] += 1
                else:  # case
                    getattr(self.disc, write)(transcript_id, value)
            except Exception as e:
                wrote.append({"field": name, "label": spec["label"],
                              "status": "failed", "error": str(e)})
            else:
                wrote.append({"field": name, "label": spec["label"],
                              "status": "updated", "value": value})
        return wrote

    def _wrote_back_line(self, entry):
        """One write-back report line for the asset_ready render."""
        if entry["status"] == "updated":
            return (
                f"{entry['label']} updated to "
                f"{entry['value']!r}."
            )
        return (
            f"{entry['label']} could not be updated: "
            f"{entry['error']}"
        )

    def _rejection_reasons(self):
        """The human rejection taxonomy: {reason: {description,
        maps_to}} from the evaluation — the system's own reason
        (overlaps_pursued) is not in it, so it is never offered."""
        return self.ev.EVALUATION_REASONS

    def _asset_needs(self):
        """The asset keys with the registry's own description per
        key — the make_audio response's list, and the make_asset
        prompt's input. None when the disc cannot make assets."""
        try:
            registry = self._asset_registry()
        except ValueError:
            return None
        return [
            {
                "name": name,
                "description": spec.get("description", ""),
                "required": bool(spec.get("required")),
            }
            for name, spec in registry.items()
            if spec.get("in_config", True)
        ]

    # ------------------------------------------------------------------
    # the pending prompt flow
    # ------------------------------------------------------------------

    def _abandon_pending(self):
        """Drop the pending prompt (if any). Returns the note
        stating it, or None. A change applies only once all its
        params are collected, so abandoning changes nothing."""
        if self.pending is None:
            return None
        action = self.pending["action"]
        if action == "propose":
            # Keep the answers, so a second propose flow can offer
            # them as keep-or-new instead of asking everything
            # fresh (a draft dropped at 'back' to fix the value).
            self._last_propose_collected = dict(
                self.pending["collected"])
        self.pending = None
        return f"{action} abandoned — nothing changed."

    def _pending_note(self):
        """A short note about the active prompt, for the thread
        view and the summary — or None when nothing is pending.
        A flow whose steps are all answered (about to run or
        just run) has no next thing to answer, so it shows no
        note — the response is built while the flow is still
        set, and asking for its current step would be past the
        end of the ask list."""
        if self.pending is None:
            return None
        if self.pending["step"] >= len(self.pending["ask"]):
            return None
        step = self._prompt_step(self.pending)
        return (
            f"Still waiting: {self.pending['action']} — "
            f"{step['name']}"
            + (f" ({step['description']})" if step.get("description") else "")
        )

    def _current_step(self, pending):
        """The current prompt step, with a propose keep attached
        when the step has a prefilled previous answer (from
        _propose_prefill_values): typing 'keep' (or 'y') takes
        the previous answer instead of a new one, and the
        description names the kept value. Only the prompt and
        its validation go through here — status lines read
        _prompt_step directly, without the keep."""
        step = self._prompt_step(pending)
        if pending.get("action") != "propose":
            return step
        keep = pending.get("prefilled", {}).get(step["name"])
        if keep is None:
            return step
        kept = dict(step)
        kept["keep_words"] = ("keep", "y")
        kept["keep_value"] = keep
        kept["description"] = (
            f"{step['description']} (previously {keep!r} — type "
            f"'keep' to keep it.)"
        )
        return kept

    def _prompt_step(self, pending):
        """The current step of a pending prompt: {name, description,
        options, optional, value_type, closed}. options is a list
        of {value, description} for a fixed list, or None for free
        text; closed says whether the value must be one of the
        options (False for trim_index, where the listed turn ids
        are suggestions and any transcript id works)."""
        action = pending["action"]
        collected = pending["collected"]
        ask = pending["ask"]
        name = ask[pending["step"]]
        if name == "proposal_id":
            # impact / accept / decline with several live
            # proposals: pick one by number (1-based, oldest
            # first), the id shown in the summary.
            return {
                "name": "proposal_id",
                "description": "Which proposal?",
                "options": [
                    {"value": str(i + 1),
                     "description": (
                         f"{r['characteristic']} — "
                         f"{r.get('reason') or 'no rejection'}")}
                    for i, r in enumerate(self.proposals)
                ],
                "optional": False,
                "value_type": str,
                "closed": True,
            }
        if action == "reject":
            if name == "reason":
                return {
                    "name": "reason",
                    "description": (
                        "Why is this thread rejected? (from the "
                        "taxonomy; skip for note-only)"
                    ),
                    "options": [
                        {"value": reason,
                         "description": spec.get("description", "")}
                        for reason, spec in
                        self._rejection_reasons().items()
                    ],
                    "optional": True,
                    "value_type": str,
                    "closed": True,
                }
            return {
                "name": "note",
                "description": "A short note — why, or what would fix it.",
                "options": None,
                "optional": collected.get("reason") is not None,
                "value_type": str,
                "closed": False,
            }
        if action == "modify":
            schema = self._modify_schema()
            if name == "field":
                return {
                    "name": "field",
                    "description": "Which field?",
                    "options": [
                        {"value": field,
                         "description": spec.get("description", "")}
                        for field, spec in schema["fields"].items()
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if name == "action":
                field = collected.get("field")
                if field is None:
                    # The action was filled by kwarg before the
                    # field — the spec cannot be built yet; the
                    # prompt asks the field first.
                    return {
                        "name": "action",
                        "description": "Which action? (pick the field first)",
                        "options": None,
                        "optional": False,
                        "value_type": str,
                        "closed": False,
                    }
                spec = schema["fields"][field]
                return {
                    "name": "action",
                    "description": f"Which action on {field}?",
                    "options": [
                        {"value": action_name,
                         "description": aspec.get("description", "")}
                        for action_name, aspec in
                        spec["actions"].items()
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            # value: depends on the field + action chosen.
            field = collected.get("field")
            action_name = collected.get("action")
            if field is None or action_name is None:
                return {
                    "name": "value",
                    "description": "The new value.",
                    "options": None,
                    "optional": False,
                    "value_type": str,
                    "closed": False,
                }
            aspec = schema["fields"][field]["actions"][action_name]
            value_type = aspec.get("value")
            thread = self._get_thread_or_raise(pending["thread_id"])
            dialogue = thread.get("dialogue") or []
            if field == "dialogue" and action_name in (
                    "trim_start_index", "trim_end_index"):
                return {
                    "name": "value",
                    "description": (
                        "A turn id (the dialogue's turns are listed; "
                        "any transcript id works — one outside the "
                        "dialogue grows it)."
                    ),
                    "options": [
                        {"value": turn["id"],
                         "description": (
                             f"{turn.get('speaker', '')}: "
                             f"{str(turn.get('content', ''))[:60]}"
                         )}
                        for turn in dialogue
                    ],
                    "optional": False,
                    "value_type": int,
                    "closed": False,
                }
            if field == "tags" and action_name == "remove":
                return {
                    "name": "value",
                    "description": "Which tag?",
                    "options": [
                        {"value": tag, "description": ""}
                        for tag in thread.get("tags") or []
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if field == "notes" and action_name == "remove":
                return {
                    "name": "value",
                    "description": "Which note?",
                    "options": [
                        {"value": note, "description": ""}
                        for note in thread.get("notes") or []
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if field == "active" and action_name == "set":
                return {
                    "name": "value",
                    "description": (
                        "True or False?"
                        + _format_current_value(
                            "active", thread.get("active"))
                    ),
                    "options": [
                        {"value": True, "description": "active"},
                        {"value": False, "description": "inactive"},
                    ],
                    "optional": False,
                    "value_type": bool,
                    "closed": True,
                }
            return {
                "name": "value",
                "description": (
                    aspec.get("description", "")
                    + _format_current_value(field, thread.get(field))
                ),
                "options": None,
                "optional": False,
                "value_type": value_type,
                "closed": False,
            }
        if action == "propose":
            if name == "reason":
                groups = self._propose_groups()
                return {
                    "name": "reason",
                    "description": (
                        "Which rejection group is this change for?"
                    ),
                    "options": [
                        {"value": g["reason"],
                         "description": (
                             f"{g['count']} threads"
                             + (f" — e.g. {g['sample_note']!r}"
                                if g.get("sample_note") else "")
                         )}
                        for g in groups
                    ] + [
                        {"value": _NO_REJECTION,
                         "description": (
                             "no rejection — pick a characteristic "
                             "instead")},
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if name == "characteristic":
                return {
                    "name": "characteristic",
                    "description": "Which characteristic?",
                    "options": [
                        {"value": char_name,
                         "description": entry.get("description", "")}
                        for char_name, entry in
                        self.ev.characteristics.items()
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if name == "field":
                return {
                    "name": "field",
                    "description": "Which field of the characteristic?",
                    "options": [
                        {"value": "description",
                         "description": "the scorer's definition"},
                        {"value": "weight",
                         "description": "how much it counts"},
                        {"value": "examples",
                         "description": "cases the scorer learns from"},
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if name == "action":
                field = collected.get("field")
                if field is None:
                    # The action was filled by kwarg before the
                    # field — the spec cannot be built yet; the
                    # prompt asks the field first.
                    return {
                        "name": "action",
                        "description": "Which action? (pick the field first)",
                        "options": None,
                        "optional": False,
                        "value_type": str,
                        "closed": False,
                    }
                actions = {
                    "description": ["set"],
                    "weight": ["set"],
                    "examples": ["set", "add", "remove"],
                }
                descriptions = {
                    "set": "replace it",
                    "add": "add one",
                    "remove": "remove one",
                }
                return {
                    "name": "action",
                    "description": f"Which action on {field}?",
                    "options": [
                        {"value": a, "description": descriptions[a]}
                        for a in actions[field]
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            if name == "value":
                field = collected.get("field")
                action_name = collected.get("action")
                if field is None or action_name is None:
                    return {
                        "name": "value",
                        "description": "The new value.",
                        "options": None,
                        "optional": False,
                        "value_type": str,
                        "closed": False,
                    }
                entry = self._propose_entry(collected)
                if field == "description":
                    return {
                        "name": "value",
                        "description": (
                            "The new description (one line)."
                            + _format_current_value(
                                "description", entry.get("description"))
                        ),
                        "options": None,
                        "optional": False,
                        "value_type": str,
                        "closed": False,
                    }
                if field == "weight":
                    return {
                        "name": "value",
                        "description": (
                            "The new weight (a positive integer)."
                            + _format_current_value(
                                "weight", entry.get("weight"))
                        ),
                        "options": None,
                        "optional": False,
                        "value_type": int,
                        "closed": False,
                    }
                # examples: set takes the whole list (a method
                # call — pass a list); add takes one example;
                # remove offers the current examples.
                if action_name == "set":
                    return {
                        "name": "value",
                        "description": (
                            "The whole example list (a method call — "
                            "pass a list)."
                            + _format_current_value(
                                "examples", entry.get("examples"))
                        ),
                        "options": None,
                        "optional": False,
                        "value_type": list,
                        "closed": False,
                    }
                if action_name == "add":
                    return {
                        "name": "value",
                        "description": (
                            "One example to add."
                            + _format_current_value(
                                "examples", entry.get("examples"))
                        ),
                        "options": None,
                        "optional": False,
                        "value_type": str,
                        "closed": False,
                    }
                # remove offers the current examples.
                return {
                    "name": "value",
                    "description": "Which example?",
                    "options": [
                        {"value": example, "description": ""}
                        for example in entry.get("examples") or []
                    ],
                    "optional": False,
                    "value_type": str,
                    "closed": True,
                }
            # confirm: the checked diff is shown; only 'confirm'
            # records the proposal.
            return {
                "name": "confirm",
                "description": (
                    "Type 'confirm' to record this proposal, "
                    "or 'back' to drop it."
                ),
                "options": [
                    {"value": "confirm",
                     "description": "record the proposal"},
                ],
                "optional": False,
                "value_type": str,
                "closed": True,
            }
        if action == "decline":
            return {
                "name": "note",
                "description": (
                    "The verdict rationale — why this proposal "
                    "should not land."
                ),
                "options": None,
                "optional": False,
                "value_type": str,
                "closed": False,
            }
        if action == "propose_file":
            # One step: the new characteristics file's path, free
            # text. The validate catches a typo at answer time
            # (no such file), so the prompt re-asks instead of
            # recording nothing. The recent rejections are cited
            # as the originating events — the file is the LLM's
            # rewrite against them.
            return {
                "name": "path",
                "description": (
                    "The new characteristics file's path — the "
                    "LLM's rewrite of the live dictionary. The "
                    "recent rejections are cited as the "
                    "originating events."
                ),
                "options": None,
                "optional": False,
                "value_type": str,
                "closed": False,
                "validate": _validate_file_path,
            }
        if action == "make_audio":
            thread = self._get_thread_or_raise(pending["thread_id"])
            if name == "audio_url":
                return {
                    "name": "audio_url",
                    "description": (
                        f"No audio source for "
                        f"{self._transcript_display_name(thread)} yet — paste "
                        "the audio URL (the YouTube link or the "
                        "MP3 link)."
                    ),
                    "options": None,
                    "optional": False,
                    "value_type": str,
                    "closed": False,
                    "validate": _validate_audio_url,
                }
            return {
                "name": "transcribe",
                "description": (
                    f"No transcription for "
                    f"{self._transcript_display_name(thread)} yet — the audio "
                    "can't be clipped without one. Transcribe it "
                    "now? (Whisper on a full argument takes a few "
                    "minutes.)"
                ),
                "options": [
                    {"value": "yes",
                     "description": "transcribe, then make the audio"},
                    {"value": "no",
                     "description": "go back without audio"},
                ],
                "optional": False,
                "value_type": str,
                "closed": True,
            }
        if action == "audio_url":
            # The follow-up after a modify or defer: one step,
            # skippable — the transcript has no audio source yet
            # and the thread cannot move forward without one.
            # The ask is the same as the make_audio gate's URL
            # step (same text, same validation); only the
            # optionality differs.
            thread = self._get_thread_or_raise(pending["thread_id"])
            return {
                "name": "audio_url",
                "description": (
                    f"No audio source for "
                    f"{self._transcript_display_name(thread)} yet — paste "
                    "the audio URL (the YouTube link or the "
                    "MP3 link)."
                ),
                "options": None,
                "optional": True,
                "value_type": str,
                "closed": False,
                "validate": _validate_audio_url,
            }
        # make_asset: one step per registry row, in file order.
        # An owned row with a keep value is a keep-or-replace
        # step: the owner's current value is what 'keep' keeps.
        registry = self._asset_registry()
        spec = registry[name]
        keep = pending.get("prefilled", {}).get(name)
        if keep:
            label = spec["label"]
            return {
                "name": name,
                "description": (
                    f"{label} is {keep!r} — type 'keep' to keep it, "
                    f"or type a new {label.lower()}."
                ),
                "options": None,
                "optional": False,
                "value_type": str,
                "closed": False,
                "keep_words": ("keep", "y"),
                "keep_value": keep,
            }
        return {
            "name": name,
            "description": spec.get("description", ""),
            "options": None,
            "optional": not bool(spec.get("required")),
            "value_type": str,
            "closed": False,
        }

    def _coerce(self, value, value_type, name):
        """Coerce a prompt answer to the step's type. The loop
        passes words as strings, so str -> int and str -> bool are
        accepted here ('42' -> 42, 'true' -> True); a str step
        requires a str."""
        if value_type is None:
            return None
        if value_type is int and isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                raise ValueError(
                    f"{name} must be an integer, got {value!r}"
                )
        if value_type is bool and isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
            raise ValueError(
                f"{name} must be True or False, got {value!r}"
            )
        if not isinstance(value, value_type):
            raise ValueError(
                f"{name} must be a {value_type.__name__}, "
                f"got {value!r}"
            )
        return value

    def _fill_pending(self, pending, args, provided):
        """Merge a call's answers into the pending prompt. The
        positional args fill the next unfilled ask params in
        order; kwargs fill by name. Each value is validated
        against its step's spec before it is stored — an invalid
        answer raises and is not stored, and the earlier valid
        fills stay. 'skip' at an optional step stores None."""
        ask = pending["ask"]
        collected = pending["collected"]
        # Positional args fill the next unfilled params, in order.
        queue = list(args)
        for name in ask:
            if not queue:
                break
            if name in collected:
                continue
            step = self._step_for(pending, name)
            raw = queue.pop(0)
            collected[name] = self._validate_answer(step, raw)
        if queue:
            raise ValueError(
                f"too many answers for {pending['action']}: "
                f"got {len(args)} positional values, the prompt "
                f"only takes {len(ask)}"
            )
        # Kwargs fill by name (they must be ask params).
        for name, value in provided.items():
            if value is _MISSING:
                continue
            if name not in ask:
                raise ValueError(
                    f"unknown parameter {name!r} for "
                    f"{pending['action']} (expected: "
                    f"{', '.join(ask)})"
                )
            step = self._step_for(pending, name)
            collected[name] = self._validate_answer(step, value)

    def _step_for(self, pending, name):
        """The step spec for one ask param (the prompt step it
        would be, given the values collected so far)."""
        saved_step = pending["step"]
        pending["step"] = pending["ask"].index(name)
        try:
            return self._current_step(pending)
        finally:
            pending["step"] = saved_step

    def _validate_answer(self, step, raw):
        """Validate one prompt answer: 'skip' at an optional step
        stores None; 'skip' at a required step raises (it is not
        a value, and silently recording the word 'skip' as the
        answer would be a junk value); otherwise coerce to the
        step's type and, for a closed list, require membership
        in the options. A step may also carry a 'validate'
        callable, run on the coerced value — it raises on a bad
        answer (an audio URL that is not a URL), so the answer
        is not stored and the prompt re-asks the step."""
        if raw == "skip":
            if step["optional"]:
                return None
            raise ValueError(
                f"cannot skip {step['name']!r} — it is required"
            )
        # A step with a keep value: the keep word stands for it
        # ('keep' or 'y' at the make_asset title step keeps the
        # thread's own title).
        keep_words = step.get("keep_words")
        if keep_words is not None and raw in keep_words:
            return step.get("keep_value")
        value = self._coerce(raw, step["value_type"], step["name"])
        if step["closed"] and step["options"] is not None:
            valid = [opt["value"] for opt in step["options"]]
            if value not in valid:
                raise ValueError(
                    f"{raw!r} is not one of the options: "
                    f"{', '.join(repr(v) for v in valid)}"
                )
        validate = step.get("validate")
        if validate is not None:
            validate(value)
        return value

    def _required_satisfied(self, action, collected, ask=None):
        """Whether the collected values are enough to run the
        action (the fast path). For reject: a reason or a note.
        For modify: field + action, plus the value when the
        action takes one. For make_asset: every required key.
        For make_audio: the steps the open ask list actually
        asks — the transcribe step alone when the audio source
        exists, the audio URL and the transcribe step when it
        does not (ask is None only for a direct call, which
        treats both as required)."""
        if action == "reject":
            return (
                collected.get("reason") is not None
                or collected.get("note") is not None
            )
        if action == "modify":
            field = collected.get("field")
            action_name = collected.get("action")
            if field is None or action_name is None:
                return False
            schema = self._modify_schema()
            value_type = schema["fields"][field]["actions"][action_name].get("value")
            if value_type is None:
                return True
            return collected.get("value") is not None
        if action == "propose":
            if collected.get("confirm") is not None:
                return True
            if (self._propose_reason(collected) is None
                    and collected.get("characteristic") is None):
                return False
            if (collected.get("field") is None
                    or collected.get("action") is None):
                return False
            return collected.get("value") is not None
        if action == "decline":
            if ("proposal_id" in (ask or [])
                    and collected.get("proposal_id") is None):
                return False
            return collected.get("note") is not None
        if action in ("impact", "accept"):
            return collected.get("proposal_id") is not None
        if action == "audio_url":
            # The follow-up's one step is optional: answered
            # means a URL (or an explicit skip, stored as None)
            # is in hand; unanswered means the prompt is open.
            return "audio_url" in collected
        if action == "make_audio":
            needed = ("audio_url", "transcribe") if ask is None else (
                name for name in ("audio_url", "transcribe")
                if name in ask
            )
            return all(
                collected.get(name) is not None for name in needed
            )
        if action == "propose_file":
            return collected.get("path") is not None
        # make_asset
        registry = self._asset_registry()
        names = ask if ask is not None else self._asset_ask_list(registry)
        return all(
            collected.get(name) is not None
            for name in names
            if registry.get(name, {}).get("required")
        )

    def _auto_pick_single_options(self):
        """Fill any step whose only option is one required value —
        there is nothing to choose, so asking wastes a turn. The
        loop advances through consecutive single-option steps: a
        propose reason with one group, a 'set'-only action.
        'confirm' never auto-picks: it is a gate, not a choice.
        An optional (skippable) step never auto-picks either —
        the user may want to skip it. An open step never
        auto-picks either: its options are suggestions, and
        silently taking the single suggestion would remove the
        ability to type a different value (a 1-turn thread's
        trim step lists only its own turn — taking it trims to
        itself, a no-op, and the user can never type an earlier
        id to grow the dialogue)."""
        pending = self.pending
        if pending is None:
            return
        ask = pending["ask"]
        collected = pending["collected"]
        step = 0
        while step < len(ask) and ask[step] in collected:
            step += 1
        while step < len(ask):
            name = ask[step]
            if name == "confirm":
                break
            spec = self._step_for(pending, name)
            options = spec.get("options")
            if (options is None or len(options) != 1
                    or spec.get("optional")
                    or spec.get("closed") is False):
                break
            collected[name] = options[0]["value"]
            step += 1
        pending["step"] = step

    def _prompt_or_run(self, action, thread_id, thread, ask, provided,
                       args, run, clear=True):
        """The prompt-flow engine. A call with everything it needs
        runs at once (the fast path); a bare or partial call
        starts (or continues) the guided prompt, which asks for
        the next missing param. A guided flow runs only once all
        its steps have been answered; a required set that is still
        unmet at the end raises and the flow stays, so the user
        can answer again. clear=False keeps the pending flow
        after a successful run — the propose check uses it: the
        check runs, then the flow holds at 'confirm' instead of
        clearing."""
        # A pending flow for a different action or thread is
        # abandoned — the user started something else.
        note = None
        if self.pending is not None and (
                self.pending["action"] != action
                or self.pending["thread_id"] != thread_id):
            note = self._abandon_pending()
        fresh = self.pending is None
        if fresh:
            self.pending = {
                "action": action,
                "thread_id": thread_id,
                "collected": {},
                "ask": list(ask),
                "step": 0,
            }
            # Registry-owned values are the keep values, not
            # silent defaults: resolve them now (fail loud on a
            # missing method) and stash them for the
            # keep-or-replace steps and the write-back.
            if action in ("make_asset", "prepare"):
                self.pending["prefilled"] = (
                    self._asset_prefill_values(thread)
                )
            elif action == "propose":
                # A second propose flow offers the previous
                # proposal's answers as keep-or-new, so fixing a
                # value does not mean retyping the whole flow.
                self.pending["prefilled"] = (
                    self._propose_prefill_values()
                )
        # Merge this call's answers.
        provided = {k: v for k, v in provided.items() if v is not _MISSING}
        self._fill_pending(self.pending, args, provided)
        # A propose reason that names a group determines the
        # characteristic — derive it and drop the characteristic
        # step, so the flow asks field next. 'none' (no rejection)
        # keeps the step: the characteristic is picked directly.
        # A characteristic given with a group reason must agree
        # with it, so a call cannot smuggle a change onto the
        # wrong characteristic under a reason's name.
        if action == "propose":
            reason = self.pending["collected"].get("reason")
            if reason is not None and reason != _NO_REJECTION:
                name, _ = self._propose_characteristic(reason)
                picked = self.pending["collected"].get("characteristic")
                if picked is not None and picked != name:
                    raise ValueError(
                        f"characteristic {picked!r} does not match "
                        f"reason {reason!r} ({name!r})")
                self.pending["collected"]["characteristic"] = name
                if "characteristic" in self.pending["ask"]:
                    self.pending["ask"].remove("characteristic")
        # A step with exactly one required option is no choice —
        # take it now, so the prompt starts at the first real
        # question. This runs before the modify value-drop check,
        # so an auto-picked action that takes no value still
        # drops its value step.
        self._auto_pick_single_options()
        # A modify action that takes no value (clear,
        # expand_backward, expand_forward) has no value step —
        # drop it from the ask list, so the flow runs once the
        # action is chosen.
        if action == "modify" and "value" in self.pending["ask"]:
            field = self.pending["collected"].get("field")
            action_name = self.pending["collected"].get("action")
            if field is not None and action_name is not None:
                schema = self._modify_schema()
                value_type = schema["fields"][field]["actions"][
                    action_name].get("value")
                if value_type is None:
                    self.pending["ask"].remove("value")
        # The step is the first unfilled ask param (a kwarg may
        # have filled a later param while an earlier one is open).
        ask = self.pending["ask"]
        collected = self.pending["collected"]
        step = 0
        while step < len(ask) and ask[step] in collected:
            step += 1
        self.pending["step"] = step
        # The fast path: a fresh call that already has everything
        # required runs at once, without offering optional steps.
        if fresh and self._required_satisfied(
                action, self.pending["collected"],
                ask=self.pending["ask"]):
            return self._run_collected(
                run, dict(self.pending["collected"]), clear=clear)
        # The guided flow: run only once every step was answered.
        if self.pending["step"] >= len(ask):
            if not self._required_satisfied(
                    action, self.pending["collected"],
                    ask=self.pending["ask"]):
                # Both reason and note skipped, or a required key
                # skipped: keep the flow, re-ask from the first
                # missing required param.
                self._reset_required(self.pending)
                raise ValueError(
                    f"a {action} needs "
                    + self._required_description(
                        action, ask=self.pending["ask"])
                    + " — give one"
                )
            return self._run_collected(
                run, dict(self.pending["collected"]), clear=clear)
        # The guided flow: resolve the transcript's display name
        # once, here, so the prompt header can print it without
        # re-reading the transcript on every render.
        if (action in ("make_asset", "prepare")
                and "transcript_display_name" not in self.pending):
            self.pending["transcript_display_name"] = (
                self.disc.get_transcript_display_name(
                    thread["transcript_id"])
            )
        return self._prompt_response(note=note)

    def _run_collected(self, run, collected, clear=True):
        """Run the action with the collected values. On success
        the pending flow is cleared (unless clear is False — the
        propose check keeps the flow, held at 'confirm'); on
        failure it stays, reset to the last ask param (unfilled)
        so the value can be re-entered — the loop re-prompts
        there, and the method caller can fix the value and call
        again."""
        try:
            result = run(collected)
        except Exception:
            pending = self.pending
            if pending is not None and pending["ask"]:
                last = pending["ask"][-1]
                pending["collected"].pop(last, None)
                pending["step"] = len(pending["ask"]) - 1
            raise
        if clear:
            self.pending = None
        return result

    def _reset_required(self, pending):
        """After a guided flow ends with its required set unmet
        (e.g. reason and note both skipped), clear the required
        params so the flow re-asks them from the first one."""
        action = pending["action"]
        if action == "reject":
            pending["collected"].pop("reason", None)
            pending["collected"].pop("note", None)
            pending["step"] = 0
        elif action == "propose":
            pending["collected"].pop("value", None)
            pending["collected"].pop("confirm", None)
            pending["step"] = 0
        elif action == "propose_file":
            pending["collected"].pop("path", None)
            pending["step"] = 0
        elif action == "decline":
            pending["collected"].pop("note", None)
            pending["step"] = 0
        elif action == "make_audio":
            pending["collected"].pop("audio_url", None)
            pending["collected"].pop("transcribe", None)
            pending["step"] = 0
        elif action in ("make_asset", "prepare"):
            registry = self._asset_registry()
            for name in pending["ask"]:
                if registry.get(name, {}).get("required"):
                    pending["collected"].pop(name, None)
            pending["step"] = 0

    def _required_description(self, action, ask=None):
        if action == "reject":
            return "a reason or a note"
        if action == "modify":
            return "a field, an action, and a value when the action takes one"
        if action == "propose":
            return ("a reason or a characteristic, a field, an "
                    "action, and a value")
        if action == "decline":
            if ask is not None and "proposal_id" in ask:
                return "a proposal and a note (the verdict rationale)"
            return "a note (the verdict rationale)"
        if action in ("impact", "accept"):
            return "a proposal to act on"
        if action == "propose_file":
            return "the new characteristics file's path"
        if action == "make_audio":
            if ask is not None and "audio_url" in ask:
                return (
                    "an audio URL and a yes or no on transcribing"
                )
            return "a yes or no on transcribing"
        return "every required key"

    def _prompt_response(self, note=None):
        """The response for the current prompt step: the action,
        the thread, the full list of missing params, the values
        collected so far, and the next thing to answer. A propose
        prompt also carries its context: the groups (reason
        step), the characteristic's current entry and the group's
        notes (once the reason is picked), and the checked diff
        (confirm step)."""
        pending = self.pending
        step = self._current_step(pending)
        needs = []
        for name in pending["ask"]:
            spec = self._step_for(pending, name)
            needs.append({
                "name": name,
                "description": spec.get("description", ""),
                "options": spec["options"],
                "optional": spec["optional"],
                "collected": pending["collected"].get(name, None),
            })
        extras = {}
        if pending["action"] == "propose":
            if step["name"] == "reason":
                extras["groups"] = self._propose_groups()
            reason = self._propose_reason(pending["collected"])
            if reason is not None:
                characteristic, notes = self._propose_context(reason)
                extras["characteristic"] = characteristic
                extras["reason_notes"] = notes
            elif pending["collected"].get("characteristic") is not None:
                name = pending["collected"]["characteristic"]
                extras["characteristic"] = self._characteristic_dict(
                    name, self.ev.characteristics.get(name) or {})
            if pending.get("checked") is not None:
                extras["checked"] = pending["checked"]
        if pending["action"] == "decline":
            resolved = pending["collected"].get("proposal_id")
            if resolved is not None:
                extras["proposal_id"] = self._live_proposal(
                    resolved)["id"]
            elif len(self.proposals) == 1:
                extras["proposal_id"] = self.proposals[0]["id"]
        if pending.get("transcript_display_name") is not None:
            extras["transcript_display_name"] = pending[
                "transcript_display_name"]
        return self._respond(
            "prompt",
            action=pending["action"],
            thread_id=pending["thread_id"],
            step=step["name"],
            step_description=step.get("description", ""),
            step_options=step["options"],
            step_optional=step["optional"],
            needs=needs,
            collected=dict(pending["collected"]),
            note=note,
            next=[
                self._next_move(
                    pending["action"],
                    f"answer: {step['name']}",
                    {step["name"]: "..."},
                    word=step["name"],
                ),
            ],
            **extras,
        )

    # ------------------------------------------------------------------
    # applying transitions
    # ------------------------------------------------------------------

    def _do_reject(self, thread_id, reason, note):
        self.ev.reject_thread(thread_id, reason=reason, note=note)
        self.tally["rejected"] += 1
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        return self._respond(
            "rejected",
            thread_id=thread_id,
            reason=reason,
            note=note,
            stage=stage,
            next=[
                self._next_move("next", "the next thread in this batch"),
                self._next_move("summary", "the whole picture"),
                self._review_rejected_move(),
            ],
        )

    def _prune_batch_flipped(self, was_active):
        """Drop batch entries that were active before a modify
        and are now missing or inactive — the modify retired
        them for overlapping it. Returns the pruned entries
        (summaries, in batch order). The walk index moves down
        by the number pruned before it, so next still lands on
        the thread after the current one. A thread already
        inactive before the modify stays: it was decided
        earlier, not retired by this one."""
        if self.batch is None or not was_active:
            return []
        kept = []
        pruned = []
        removed_before = 0
        for pos, entry in enumerate(self.batch["threads"]):
            tid = entry["id"]
            if tid in was_active:
                try:
                    other = self.disc.get_thread(tid)
                except Exception:
                    other = None
                if other is None or not other.get("active", True):
                    pruned.append(entry)
                    if pos < self.batch["index"]:
                        removed_before += 1
                    continue
            kept.append(entry)
        if pruned:
            self.batch["threads"] = kept
            self.batch["index"] -= removed_before
        return pruned

    def _do_modify(self, thread_id, changes):
        # modify_thread raises ModifyError on a bad change and
        # leaves the original untouched — the pending flow stays,
        # so the user can fix the value and try again. replace=True
        # is load-bearing: the engine defaults to a preview
        # (replace=False), which returns the new thread but
        # persists nothing — no edits.json entry, so is_modified
        # would stay False and the change would vanish on the
        # next read. replace=True saves the thread, records the
        # edit, rejects overlaps, and clears stale audio.
        # The engine retires threads this modification overlaps,
        # but the batch still lists them — so snapshot which
        # batch threads are active first; anything that flips
        # in this modify was retired by it, and leaves the
        # batch. The modified thread itself is never a retiree.
        batch_active = {}
        if self.batch is not None:
            for entry in self.batch["threads"]:
                tid = entry["id"]
                if tid == thread_id:
                    continue
                try:
                    other = self.disc.get_thread(tid)
                except Exception:
                    other = None
                if other is not None and other.get("active", True):
                    batch_active[tid] = True
        old_thread = self._get_thread_or_raise(thread_id)
        new_thread = self.disc.modify_thread(
            thread_id, changes, replace=True)
        # The engine logs no evaluation event for a modify; the
        # caller does — so the stage derivation sees it.
        self.ev.log_evaluation(
            thread_id, "modify", modifications=changes)
        self.tally["modified"] += 1
        change = changes[0]
        retired = self._prune_batch_flipped(batch_active)
        notes = []
        if retired:
            titles = ", ".join(
                e.get("thread_title") or e["id"] for e in retired)
            notes.append(f"Retired overlapping threads: {titles}.")
        if (change["field"] == "dialogue"
                and old_thread.get("quote")
                and not new_thread.get("quote")):
            # A dialogue change orphaned the pre-existing quote:
            # the batch rule auto-cleared it (and quote_reason).
            notes.append(
                "The quote was auto-cleared — its turn was "
                "trimmed away."
            )
        return self._thread_response(
            thread_id,
            thread=new_thread,
            change={
                "field": change["field"],
                "action": change["action"],
                "value": change.get("value"),
            },
            note=" ".join(notes) if notes else None,
        )

    def _do_defer(self, thread_id, note):
        self.ev.defer_thread(thread_id, note=note)
        self.tally["deferred"] += 1
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        return self._respond(
            "deferred",
            thread_id=thread_id,
            note=note,
            stage=stage,
            next=[
                self._next_move("next", "the next thread in this batch"),
                self._next_move("summary", "the whole picture"),
                self._review_rejected_move(),
            ],
        )

    def _do_make_audio(self, thread_id, force=False, note=None):
        audio = self.disc.get_or_gen_thread_audio_paths(
            thread_id, force=force)
        self.tally["audio"] += 1
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        modified = self.ev.is_modified(thread_id)
        needs = self._asset_needs()
        available = self._available_actions_for(thread_id)
        next_moves = []
        if "prepare" in available:
            next_moves.append(
                self._next_move(
                    "prepare", "prepare the asset folder",
                    {"thread_id": thread_id},
                ),
            )
        next_moves.append(
            self._next_move(
                "make_asset", "make the asset",
                {"thread_id": thread_id},
            ),
        )
        next_moves.append(
            self._next_move("next", "the next thread in this batch"))
        next_moves.append(
            self._next_move("summary", "the whole picture"))
        return self._respond(
            "audio_ready",
            thread_id=thread_id,
            stage=stage,
            audio=audio,
            asset_needs=needs,
            next_step=self._workflow_next_step(stage, modified),
            note=note,
            next=next_moves,
        )

    def _do_make_asset(self, thread_id, collected):
        # Only the config keys with a value go into the config —
        # a skipped optional key is omitted, not passed as None,
        # and a prompt-only step (display_name) is not a config
        # key at all.
        registry = self._asset_registry()
        config = {
            k: v for k, v in collected.items()
            if v is not None
            and registry.get(k, {}).get("in_config", True)
        }
        # Case-owned values first: gen_asset_config reads the case
        # name from the case record, so a rename entered at the
        # prompt has to be stored before the config is built —
        # otherwise the asset renders with the old name and the
        # rename only takes effect on the next render. A case write
        # that fails is reported, and the render falls back to the
        # old name, as before.
        case_wrote = self._asset_write_back(
            thread_id, collected, owner="case")
        asset_config = self.disc.gen_asset_config(thread_id, config)
        # A thread that already has an asset is being re-rendered:
        # a dialogue or quote change leaves the asset id unchanged
        # (neither is in the hash), so without force generate_asset
        # returns the existing clip.mp4 without re-rendering. A
        # title or description change lands in a new folder, where
        # force is irrelevant — the folder has no clip yet.
        asset_path = self.disc.gen_asset(
            asset_config,
            force=bool(self.disc.get_asset_info(thread_id)),
        )
        self.tally["assets"] += 1
        thread = self._get_thread_or_raise(thread_id)
        stage = self.ev.thread_stage(thread)
        # Thread-owned values after the asset is made: the render
        # reads them from the collected config, not the thread
        # store, so they don't need to be stored first — and a
        # failed render shouldn't stamp a modify. A changed
        # display name is re-resolved below, so the response shows
        # the new name.
        thread_wrote = self._asset_write_back(
            thread_id, collected, owner="thread")
        # The response lists what was written in registry order,
        # as before — the split above is execution order, not
        # report order.
        by_field = {w["field"]: w for w in case_wrote + thread_wrote}
        wrote_back = [by_field[name] for name in registry
                      if name in by_field]
        # The finished descriptions, as the asset builder wrote
        # them (event_desc is the wrapped case/hearing/call
        # sentence; clip_desc the clip sentence). .get() because
        # a config need not carry them.
        descs = asset_config or {}
        return self._respond(
            "asset_ready",
            thread_id=thread_id,
            transcript_display_name=(
                self.disc.get_transcript_display_name(
                    thread["transcript_id"])
            ),
            stage=stage,
            asset_path=asset_path,
            event_desc=descs.get("event_desc"),
            clip_desc=descs.get("clip_desc"),
            wrote_back=wrote_back,
            next=[
                self._next_move("next", "the next thread in this batch"),
                self._next_move("summary", "the whole picture"),
            ],
        )

    # ------------------------------------------------------------------
    # rendering: one source of truth, two renderings
    # ------------------------------------------------------------------

    def _format_call(self, move):
        """Render a next move as the method call to type.
        thread_id is positional for show/expand/make_audio (their
        first parameter); for the prompt methods it is a kwarg,
        because their positional args are the prompt answers."""
        action = move["action"]
        args = dict(move["args"])
        positional = []
        if action in ("show", "expand", "make_audio") and "thread_id" in args:
            positional.append(repr(args.pop("thread_id")))
        kwargs = ", ".join(
            f"{k}={v!r}" for k, v in args.items()
        )
        parts = positional + ([kwargs] if kwargs else [])
        return f"s.{action}({', '.join(parts)})"

    def _format_thread_line(self, summary):
        """One batch line, plus the quote on its own line
        underneath — a batch is scanned by quote as much as by
        title, so the quote is part of the line. The quote is
        truncated at 100 chars. A rejected summary also carries
        its note on a line of its own (the reason is the group
        header in the listing, not part of the line), untruncated
        — the note is the evidence for the proposal."""
        title = summary.get("thread_title") or "(no title)"
        if len(title) > 45:
            title = title[:42] + "..."
        score = summary.get("score")
        score_text = f"{score:.1f}" if isinstance(score, (int, float)) else "?"
        stage = summary.get("stage") or "?"
        if summary.get("modified"):
            stage += " (modified)"
        line = (
            f"  {summary['id']}  \"{title}\"  {score_text}  {stage}"
        )
        quote = summary.get("quote")
        if quote:
            if len(quote) > 100:
                quote = quote[:97] + "..."
            line += f"\n    Quote: {quote!r}"
        else:
            line += "\n    Quote: (none)"
        note = summary.get("note")
        if note:
            line += f"\n    Note: {note}"
        return line

    def _format_recent_rejection_line(self, summary):
        """One recent-rejection line: the batch line's shape (id,
        title, score, quote, note), but with the reason and the
        rejection date in the line itself — in this listing there
        is no group header to carry the reason, and the date is
        the point of the order."""
        title = summary.get("thread_title") or "(no title)"
        if len(title) > 45:
            title = title[:42] + "..."
        score = summary.get("score")
        score_text = f"{score:.1f}" if isinstance(score, (int, float)) else "?"
        reason = summary.get("reason") or "note only"
        ts = summary.get("timestamp") or ""
        date = ts[:10] if ts else "?"
        line = (
            f"  {summary['id']}  \"{title}\"  {score_text}  "
            f"{reason}  {date}"
        )
        quote = summary.get("quote")
        if quote:
            if len(quote) > 100:
                quote = quote[:97] + "..."
            line += f"\n    Quote: {quote!r}"
        else:
            line += "\n    Quote: (none)"
        note = summary.get("note")
        if note:
            line += f"\n    Note: {note}"
        return line

    def _format_next_step(self, next_step):
        """The workflow's next step, as one line. 'view' is
        filtered out — the thread is already open."""
        if next_step is None:
            return None
        kind = next_step.get("kind")
        if kind == "terminal":
            return f"Next step: terminal — {next_step.get('stage')}."
        if kind == "action":
            return (
                f"Next step: {next_step['transition']['name']}."
            )
        names = [
            record["name"]
            for record in next_step.get("options", [])
            if record.get("name") != "view"
        ]
        return f"Next step: decision — {', '.join(names)}."

    def _format_dialogue(self, dialogue):
        """The dialogue with the turn's TRANSCRIPT id as the index
        — trim_start_index / trim_end_index take that id."""
        lines = []
        for turn in dialogue:
            speaker = turn.get("speaker", "")
            content = turn.get("content", "")
            lines.append(f"[{turn.get('id')}] {speaker}: {content}")
        return "\n".join(lines)

    def _render_method(self, resp):
        """The method-flavoured print: the calls to type."""
        kind = resp["kind"]
        lines = []
        if resp.get("note"):
            lines.append(resp["note"])
        if kind == "batch":
            lines.append(
                f"Batch: {len(resp['threads'])} threads to review "
                f"({resp['sort_by']} order, {resp['limit']} max)"
            )
            counts = {}
            if resp["section"] == "rejected":
                for s in resp["threads"]:
                    r = s.get("reason")
                    counts[r] = counts.get(r, 0) + 1
            for i, summary in enumerate(resp["threads"]):
                if resp["section"] == "rejected" and (
                        i == 0 or summary.get("reason") !=
                        resp["threads"][i - 1].get("reason")):
                    lines.append(self._rejected_group_header(
                        summary.get("reason"),
                        counts[summary.get("reason")]))
                lines.append(self._format_thread_line(
                    summary))
                lines.append("")
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "batch_done":
            noun = "thread" if resp["threads"] == 1 else "threads"
            lines.append(
                f"Batch finished — {resp['threads']} {noun} in "
                f"this batch ({resp['section']})."
            )
            lines.append(self._format_tally())
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "thread":
            if resp.get("change"):
                change = resp["change"]
                lines.append(
                    f"Changed {change['field']} ({change['action']})"
                    + (
                        f" to {change['value']!r}"
                        if change.get("value") is not None else ""
                    )
                    + ". The thread re-prints, so you can keep "
                    "modifying."
                )
            title = resp.get("thread_title") or "(no title)"
            lines.append(
                f"{resp['thread_id']} — \"{title}\" "
                f"(score {resp.get('score')}, {resp['stage']}"
                + (" (modified)" if resp.get("modified") else "")
                + ")"
            )
            quote = resp.get("quote")
            lines.append(
                f"Quote: {quote!r}" if quote else "Quote: (none)"
            )
            if resp.get("transcript_display_name") or resp.get("transcript_id"):
                lines.append(
                    f"Transcript: {resp.get('transcript_display_name') or resp['transcript_id']}"
                )
            if resp.get("expanded"):
                lines.append(
                    "Expanded view — the stored thread is unchanged. "
                    "To keep the wider dialogue, modify it "
                    "(dialogue -> expand_forward / expand_backward)."
                )
            lines.append(self._format_dialogue(resp.get("dialogue") or []))
            next_step = self._format_next_step(resp.get("next_step"))
            if next_step:
                lines.append(next_step)
            lines.append("You can:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
            if resp.get("pending"):
                lines.append(resp["pending"])
        elif kind == "prompt":
            lines.append(self._format_prompt_header(resp))
            lines.extend(self._format_prompt_context(resp))
            step_options = resp.get("step_options")
            if step_options:
                lines.append("---")
                for opt in step_options:
                    desc = opt.get("description") or ""
                    lines.append(
                        f"  - {opt['value']!r}"
                        + (f" — {desc}" if desc else "")
                    )
            missing = [
                need["name"] for need in resp["needs"]
                if need["name"] not in resp["collected"]
            ]
            lines.append(
                f"Missing: {', '.join(missing) or 'none'}. "
                f"Next: {resp['step']}."
            )
            lines.append(
                "Answer with: "
                + self._format_prompt_answer(resp)
            )
        elif kind in ("rejected", "deferred"):
            verb = "Rejected" if kind == "rejected" else "Deferred"
            reason = resp.get("reason")
            lines.append(
                f"{verb} {resp['thread_id']}"
                + (f" — reason: {reason}." if reason else ".")
            )
            if resp.get("note"):
                lines.append(f"Note: {resp['note']}")
            lines.append("---")
            lines.append(f"Stage: {resp['stage']} (terminal).")
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "audio_ready":
            lines.append(
                f"Audio ready for {resp['thread_id']}. "
                f"Now {resp['stage']}."
            )
            next_step = self._format_next_step(resp.get("next_step"))
            if next_step:
                lines.append(next_step)
            needs = resp.get("asset_needs")
            if needs is None:
                lines.append(
                    "make_asset is the workflow's next step, but "
                    "this disc has no asset builder."
                )
            else:
                lines.append("make_asset needs:")
                for need in needs:
                    req = "required" if need["required"] else "optional"
                    lines.append(
                        f"  - {need['name']} ({req})"
                        + (f" — {need['description']}"
                           if need.get("description") else "")
                    )
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "asset_ready":
            lines.append(
                f"Asset ready for {resp['thread_id']}. "
                f"Now {resp['stage']}."
            )
            if resp.get("transcript_display_name"):
                lines.append(
                    f"Transcript: {resp['transcript_display_name']}"
                )
            lines.append(f"Asset: {resp['asset_path']}")
            if resp.get("event_desc"):
                lines.append(resp["event_desc"])
                if resp.get("clip_desc"):
                    lines.append("")
                    lines.append(resp["clip_desc"])
            for entry in resp.get("wrote_back") or []:
                lines.append(self._wrote_back_line(entry))
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "prepared":
            lines.append(
                f"Prepared for {resp['thread_id']}. "
                f"Now {resp['stage']} — the sweep renders it."
            )
            if resp.get("transcript_display_name"):
                lines.append(
                    f"Transcript: {resp['transcript_display_name']}"
                )
            lines.append(f"Folder: {resp['folder']}")
            if resp.get("event_desc"):
                lines.append(resp["event_desc"])
                if resp.get("clip_desc"):
                    lines.append("")
                    lines.append(resp["clip_desc"])
            if resp.get("cleaned"):
                lines.append(
                    f"Removed {resp['cleaned']} orphaned prepared "
                    f"folder{'s' if resp['cleaned'] != 1 else ''}."
                )
            for entry in resp.get("wrote_back") or []:
                lines.append(self._wrote_back_line(entry))
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "score":
            for line in self._score_lines(resp):
                lines.append(line)
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "last_sweep":
            lines.extend(self._last_sweep_lines(resp))
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "agenda":
            lines.extend(self._agenda_lines(resp))
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "recent_rejections":
            lines.extend(self._recent_rejections_lines(resp))
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "proposal_recorded":
            if resp.get("operation") == "file":
                names = ", ".join(
                    c["characteristic"] for c in resp["changes"])
                lines.append(
                    f"Proposal recorded: {resp['proposal_id']} — new "
                    f"file, {len(resp['changes'])} characteristics "
                    f"changed ({names}) "
                    f"({len(resp['event_ids'])} events cited)."
                )
            else:
                change = resp["changes"][0]
                lines.append(
                    f"Proposal recorded: {resp['proposal_id']} — "
                    f"{resp['characteristic']}.{change['field']} "
                    f"{change['action']} "
                    f"({len(resp['event_ids'])} events cited)."
                )
            lines.append(
                "The dictionary is unchanged until this proposal "
                "is implemented."
            )
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "impact":
            lines.append(resp["report"])
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "proposal_accepted":
            if resp.get("operation") == "file":
                lines.append(
                    f"Implemented: new characteristics file — "
                    f"dictionary v{resp['new_version']} "
                    f"({len(resp['changes'])} characteristics changed)."
                )
            else:
                change = resp["changes"][0]
                lines.append(
                    f"Implemented: {resp['characteristic']}.{change['field']} "
                    f"{change['action']} — dictionary "
                    f"v{resp['new_version']}."
                )
            lines.append(
                f"The {resp['event_count']} originating rejections "
                "are consumed and leave the review."
            )
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "proposal_declined":
            lines.append(
                f"Proposal declined: {resp['proposal_id']} — "
                f"{resp['note']}."
            )
            lines.append("The dictionary is unchanged.")
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "summary":
            result = resp["digest"]
            counts = result.get("counts", {})
            lines.append(
                f"Project: {result.get('project')}. "
                + ", ".join(
                    f"{count} {name.replace('_', ' ')}"
                    for name, count in counts.items()
                )
                + "."
            )
            workflow = result.get("workflow", {})
            if workflow.get("loaded"):
                lines.append(
                    f"Workflow: v{workflow.get('version')}."
                )
            lines.append(self._format_tally())
            viewed = resp["session"]["viewed_this_session"]
            lines.append(
                "Viewed this session: "
                + (", ".join(viewed) if viewed else "none yet.")
            )
            lines.extend(
                self._format_live_proposals(resp["session"]))
            if resp.get("pending"):
                lines.append(resp["pending"])
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "back":
            lines.append(resp.get("note") or "Nothing to go back to.")
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "start":
            lines.append("No batch yet.")
            lines.append("Next:")
            for move in resp["next"]:
                lines.append(
                    f"  - {self._format_call(move)} — {move['label']}"
                )
        elif kind == "help":
            lines.append("Commands: " + ", ".join(resp["commands"]) + ".")
            for item in resp.get("context", []):
                lines.append(f"  - {item}")
        return "\n".join(lines)

    def _format_live_proposals(self, session):
        """The summary's live proposals, numbered as the pick
        step numbers them — or [] when none are live."""
        lines = []
        proposals = session.get("proposals") or []
        if proposals:
            lines.append("Live proposals:")
            for p in proposals:
                if p.get("operation") == "file":
                    lines.append(
                        f"  {p['n']}. new file — "
                        f"{p.get('change_count', 0)} characteristics "
                        f"changed")
                else:
                    lines.append(
                        f"  {p['n']}. {p['characteristic']} — "
                        f"{p.get('reason') or 'no rejection'}")
        return lines

    def _format_tally(self):
        """This session's decisions, nonzero only, in a fixed
        order — or 'no decisions yet'."""
        order = ("rejected", "audio", "prepared", "assets", "deferred",
                 "modified", "proposals")
        parts = [
            f"{self.tally[name]} {name}"
            for name in order if self.tally[name]
        ]
        if not parts:
            return "This session: no decisions yet."
        return "This session: " + ", ".join(parts) + "."

    def _format_prompt_header(self, resp):
        """The prompt's header: the action, the thread, what is
        already collected, and the current step's question.
        Propose has no thread: its header names the reason and
        the characteristic once known, plus the collected field
        and action — never the value (it is long; the checked
        diff shows it)."""
        if resp["action"] == "propose":
            collected = resp["collected"]
            reason = collected.get("reason")
            char = resp.get("characteristic") or {}
            if reason in (None, _NO_REJECTION) and not char:
                header = "Propose a characteristics change."
            elif reason in (None, _NO_REJECTION):
                header = (
                    f"Propose {char.get('name', '?')} "
                    f"(weight {char.get('weight', '?')})."
                )
            else:
                header = (
                    f"Propose {reason} — characteristic: "
                    f"{char.get('name', '?')} "
                    f"(weight {char.get('weight', '?')})."
                )
            for key in ("field", "action"):
                if key in collected:
                    header += (
                        f" {key.capitalize()}: "
                        f"{collected[key]!r}."
                    )
            header += f" {resp['step_description']}"
            return header
        if resp["action"] == "propose_file":
            header = "Propose a whole new characteristics file."
            header += f" {resp['step_description']}"
            return header
        if resp["action"] == "decline":
            header = f"Decline proposal {resp.get('proposal_id', '?')}."
            header += f" {resp['step_description']}"
            return header
        action = resp["action"].replace("_", " ").title()
        header = f"{action} {resp['thread_id']}."
        if resp.get("transcript_display_name"):
            header += (
                f" Transcript: {resp['transcript_display_name']}."
            )
        collected = resp["collected"]
        for need in resp["needs"]:
            key = need["name"]
            if key in collected and key != resp["step"]:
                header += f" {key.capitalize()}: {collected[key]!r}."
        header += f" {resp['step_description']}"
        return header

    def _format_prompt_context(self, resp):
        """The propose flow's context blocks for a prompt
        response: the groups (reason step), the group's notes
        and the characteristic's current entry (field step), the
        checked diff (confirm step). Returns lines, or []."""
        lines = []
        if resp.get("groups") is not None and resp.get("step") == "reason":
            lines.append("Rejection groups (largest first):")
            for g in resp["groups"]:
                lines.append(
                    f"  - {g['reason']} — {g['count']} threads")
                if g.get("sample_note"):
                    lines.append(f"    e.g. {g['sample_note']!r}")
        if (resp.get("step") == "field"
                and resp.get("characteristic") is not None):
            char = resp.get("characteristic") or {}
            notes = resp.get("reason_notes")
            if notes is not None:
                lines.append(
                    f"Notes for {resp['collected'].get('reason')} "
                    f"({len(notes)} threads):")
                for n in notes:
                    if n.get("note"):
                        lines.append(
                            f"  - {n['thread_id']}: {n['note']!r}")
                    else:
                        lines.append(f"  - {n['thread_id']}: (no note)")
            lines.append(
                f"Current {char.get('name', '?')} "
                f"(v{char.get('version', '?')}, "
                f"{char.get('polarity', '?')}, "
                f"weight {char.get('weight', '?')}):")
            lines.append(f"  Description: {char.get('description', '')}")
            lines.append(
                f"  Rejection: {char.get('rejection_reason', '')} — "
                f"{char.get('rejection_description', '')!r}")
            examples = char.get("examples") or []
            lines.append(
                "  Examples: " + "; ".join(repr(e) for e in examples))
        checked = resp.get("checked")
        if checked:
            lines.append(
                f"Checked — {checked['characteristic']}, from "
                f"{len(checked.get('event_ids') or [])} rejection "
                "events:")
            for c in checked["changes"]:
                lines.append(f"  {c['field']}:")
                lines.append(f"    old: {c.get('old')!r}")
                lines.append(f"    new: {c.get('new')!r}")
        return lines

    def _format_prompt_answer(self, resp):
        """The call that answers the current prompt step."""
        action = resp["action"]
        step = resp["step"]
        options = resp.get("step_options")
        if options:
            example = options[0]["value"]
            return f"s.{action}({example!r})"
        return f's.{action}("...")'

    def _render_loop(self, resp):
        """The loop-flavoured print: only the words, no calls."""
        kind = resp["kind"]
        lines = []
        if resp.get("note"):
            lines.append(resp["note"])
        if kind == "batch":
            lines.append(
                f"Batch: {len(resp['threads'])} threads to review "
                f"({resp['sort_by']} order, {resp['limit']} max)"
            )
            counts = {}
            if resp["section"] == "rejected":
                for s in resp["threads"]:
                    r = s.get("reason")
                    counts[r] = counts.get(r, 0) + 1
            for i, summary in enumerate(resp["threads"]):
                if resp["section"] == "rejected" and (
                        i == 0 or summary.get("reason") !=
                        resp["threads"][i - 1].get("reason")):
                    lines.append(self._rejected_group_header(
                        summary.get("reason"),
                        counts[summary.get("reason")]))
                lines.append(self._format_thread_line(
                    summary))
                lines.append("")
            if resp["section"] == "rejected":
                lines.append(
                    "Type 'propose' to propose a characteristics change."
                )
                others = [m["word"] for m in self._rejected_next()
                          if m["word"] != "propose"]
                lines.append(
                    "Or review another slice: "
                    + ", ".join(f"'{w}'" for w in others) + ".")
            else:
                lines.append(
                    "Type an id to open that thread, or 'next' to walk them."
                )
                if resp["sort_by"] != "date":
                    lines.append("Type 'recent' for the newest first.")
        elif kind == "batch_done":
            noun = "thread" if resp["threads"] == 1 else "threads"
            lines.append(
                f"Batch finished — {resp['threads']} {noun} in "
                f"this batch ({resp['section']})."
            )
            lines.append(self._format_tally())
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "thread":
            if resp.get("change"):
                change = resp["change"]
                lines.append(
                    f"Changed {change['field']} ({change['action']})"
                    + (
                        f" to {change['value']!r}"
                        if change.get("value") is not None else ""
                    )
                    + ". The thread re-prints, so you can keep "
                    "modifying."
                )
            title = resp.get("thread_title") or "(no title)"
            lines.append(
                f"{resp['thread_id']} — \"{title}\" "
                f"(score {resp.get('score')}, {resp['stage']}"
                + (" (modified)" if resp.get("modified") else "")
                + ")"
            )
            quote = resp.get("quote")
            lines.append(
                f"Quote: {quote!r}" if quote else "Quote: (none)"
            )
            if resp.get("transcript_display_name") or resp.get("transcript_id"):
                lines.append(
                    f"Transcript: {resp.get('transcript_display_name') or resp['transcript_id']}"
                )
            if resp.get("expanded"):
                lines.append(
                    "Expanded view — the stored thread is unchanged. "
                    "To keep the wider dialogue, modify it "
                    "(dialogue -> expand_forward / expand_backward)."
                )
            lines.append(self._format_dialogue(resp.get("dialogue") or []))
            lines.append(
                "You can: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
            if resp.get("pending"):
                lines.append(resp["pending"])
        elif kind == "prompt":
            lines.append(self._format_prompt_header(resp))
            lines.extend(self._format_prompt_context(resp))
            step_options = resp.get("step_options")
            if step_options:
                lines.append("---")
                for opt in step_options:
                    desc = opt.get("description") or ""
                    lines.append(
                        f"  - {opt['value']!r}"
                        + (f" — {desc}" if desc else "")
                    )
                lines.append(
                    "Type one of: "
                    + ", ".join(
                        repr(opt["value"])
                        for opt in step_options
                    )
                    + "."
                )
            else:
                lines.append(f"Type the {resp['step']}.")
            missing = [
                need["name"] for need in resp["needs"]
                if need["name"] not in resp["collected"]
            ]
            lines.append(
                f"Missing: {', '.join(missing) or 'none'}. "
                f"Next: {resp['step']}."
            )
        elif kind in ("rejected", "deferred"):
            verb = "Rejected" if kind == "rejected" else "Deferred"
            reason = resp.get("reason")
            lines.append(
                f"{verb} {resp['thread_id']}"
                + (f" — reason: {reason}." if reason else ".")
            )
            if resp.get("note"):
                lines.append(f"Note: {resp['note']}")
            lines.append("---")
            lines.append(f"Stage: {resp['stage']} (terminal).")
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "audio_ready":
            lines.append(
                f"Audio ready for {resp['thread_id']}. "
                f"Now {resp['stage']}."
            )
            needs = resp.get("asset_needs")
            if needs is None:
                lines.append(
                    "make_asset is the workflow's next step, but "
                    "this disc has no asset builder."
                )
            else:
                lines.append("make_asset needs:")
                for need in needs:
                    req = "required" if need["required"] else "optional"
                    lines.append(
                        f"  - {need['name']} ({req})"
                        + (f" — {need['description']}"
                           if need.get("description") else "")
                    )
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "asset_ready":
            lines.append(
                f"Asset ready for {resp['thread_id']}. "
                f"Now {resp['stage']}."
            )
            if resp.get("transcript_display_name"):
                lines.append(
                    f"Transcript: {resp['transcript_display_name']}"
                )
            lines.append(f"Asset: {resp['asset_path']}")
            if resp.get("event_desc"):
                lines.append(resp["event_desc"])
                if resp.get("clip_desc"):
                    lines.append("")
                    lines.append(resp["clip_desc"])
            for entry in resp.get("wrote_back") or []:
                lines.append(self._wrote_back_line(entry))
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "prepared":
            lines.append(
                f"Prepared for {resp['thread_id']}. "
                f"Now {resp['stage']} — the sweep renders it."
            )
            if resp.get("transcript_display_name"):
                lines.append(
                    f"Transcript: {resp['transcript_display_name']}"
                )
            lines.append(f"Folder: {resp['folder']}")
            if resp.get("event_desc"):
                lines.append(resp["event_desc"])
                if resp.get("clip_desc"):
                    lines.append("")
                    lines.append(resp["clip_desc"])
            if resp.get("cleaned"):
                lines.append(
                    f"Removed {resp['cleaned']} orphaned prepared "
                    f"folder{'s' if resp['cleaned'] != 1 else ''}."
                )
            for entry in resp.get("wrote_back") or []:
                lines.append(self._wrote_back_line(entry))
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "score":
            for line in self._score_lines(resp):
                lines.append(line)
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "last_sweep":
            lines.extend(self._last_sweep_lines(resp))
            if (resp.get("prepare") or resp.get("schedule")
                    or resp.get("stuck")):
                lines.append("Type an id to open that thread.")
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "agenda":
            lines.extend(self._agenda_lines(resp))
            if (resp.get("prepare") or resp.get("schedule")
                    or resp.get("remake") or resp.get("stuck")):
                if resp.get("prepare"):
                    lines.append(
                        "Type an id to open that thread, or 'next' "
                        "to walk the prepare list."
                    )
                else:
                    lines.append("Type an id to open that thread.")
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "recent_rejections":
            lines.extend(self._recent_rejections_lines(resp))
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "proposal_recorded":
            if resp.get("operation") == "file":
                names = ", ".join(
                    c["characteristic"] for c in resp["changes"])
                lines.append(
                    f"Proposal recorded: {resp['proposal_id']} — new "
                    f"file, {len(resp['changes'])} characteristics "
                    f"changed ({names}) "
                    f"({len(resp['event_ids'])} events cited)."
                )
            else:
                change = resp["changes"][0]
                lines.append(
                    f"Proposal recorded: {resp['proposal_id']} — "
                    f"{resp['characteristic']}.{change['field']} "
                    f"{change['action']} "
                    f"({len(resp['event_ids'])} events cited)."
                )
            lines.append(
                "The dictionary is unchanged until this proposal "
                "is implemented."
            )
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "impact":
            lines.append(resp["report"])
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "proposal_accepted":
            if resp.get("operation") == "file":
                lines.append(
                    f"Implemented: new characteristics file — "
                    f"dictionary v{resp['new_version']} "
                    f"({len(resp['changes'])} characteristics changed)."
                )
            else:
                change = resp["changes"][0]
                lines.append(
                    f"Implemented: {resp['characteristic']}.{change['field']} "
                    f"{change['action']} — dictionary "
                    f"v{resp['new_version']}."
                )
            lines.append(
                f"The {resp['event_count']} originating rejections "
                "are consumed and leave the review."
            )
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "proposal_declined":
            lines.append(
                f"Proposal declined: {resp['proposal_id']} — "
                f"{resp['note']}."
            )
            lines.append("The dictionary is unchanged.")
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "summary":
            result = resp["digest"]
            counts = result.get("counts", {})
            lines.append(
                f"Project: {result.get('project')}. "
                + ", ".join(
                    f"{count} {name.replace('_', ' ')}"
                    for name, count in counts.items()
                )
                + "."
            )
            lines.append(self._format_tally())
            viewed = resp["session"]["viewed_this_session"]
            lines.append(
                "Viewed this session: "
                + (", ".join(viewed) if viewed else "none yet.")
            )
            lines.extend(
                self._format_live_proposals(resp["session"]))
            if resp.get("pending"):
                lines.append(resp["pending"])
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "back":
            lines.append(resp.get("note") or "Nothing to go back to.")
            lines.append(
                "Next: " + ", ".join(
                    move["word"] for move in resp["next"]
                ) + "."
            )
        elif kind == "start":
            lines.append("No batch yet.")
            lines.append("Type:")
            for move in resp["next"]:
                lines.append(
                    f"  - {move['word']!r} — {move['label']}"
                )
            lines.append("Type 'quit' to stop.")
        elif kind == "help":
            lines.append("Commands: " + ", ".join(resp["commands"]) + ".")
            for item in resp.get("context", []):
                lines.append(f"  - {item}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # the loop's dispatch
    # ------------------------------------------------------------------

    def _is_top_level(self, line):
        """Whether a word is a top-level command (or a thread id)
        — the escape from a prompt flow."""
        if line in (
                "batch", "next", "prev", "reject", "modify", "defer",
                "expand", "score", "last_sweep", "agenda",
                "make_audio", "prepare", "make_asset",
                "impact", "accept", "decline",
                "back", "quit", "help"):
            return True
        # The subworkflows: every batch section (its own word)
        # and every flow entry.
        if line in BATCH_SECTIONS or line in FLOW_ENTRIES:
            return True
        return self._looks_like_thread_id(line)

    def _looks_like_thread_id(self, line):
        """A line that opens a thread: an id in the current batch,
        or any thread the disc knows."""
        if self.batch is not None:
            if any(s["id"] == line for s in self.batch["threads"]):
                return True
        try:
            return self.disc.get_thread(line) is not None
        except Exception:
            return False

    def _help_response(self):
        """The loop's help: the global commands plus what the
        current level offers."""
        commands = (
            ["batch", "next", "prev", "last_sweep"]
            + [word for word, _, _ in self._section_entries()
               if word != "batch"]
            + list(FLOW_ENTRIES)
            + ["back", "quit"]
        )
        context = []
        if self.pending is not None:
            step = self._prompt_step(self.pending)
            context.append(
                f"answering the {self.pending['action']} prompt "
                f"— next: {step['name']}"
            )
            context.append("'back' abandons the prompt")
        elif self._level == "thread" and self.current_id is not None:
            context.append(
                "on this thread: "
                + ", ".join(
                    self._available_actions_for(self.current_id)
                )
            )
        elif self._level == "batch":
            context.append("type a thread id to open it")
            context.append("'next' walks the batch")
        return self._respond(
            "help", commands=commands, context=context,
            next=[],
        )

    def _current_state_response(self):
        """The response for the state the loop is in now — for
        re-rendering after an error, so the user sees the options
        again. Never logs a view (the thread is already open)."""
        if self.pending is not None:
            return self._prompt_response()
        if self._level == "thread" and self.current_id is not None:
            thread = self._get_thread_or_raise(self.current_id)
            return self._thread_response(
                self.current_id, thread=thread)
        if self._level == "batch" and self.batch is not None:
            return self._respond(
                "batch",
                section=self.batch["section"],
                sort_by=self.batch["sort_by"],
                limit=self.batch["limit"],
                threads=self.batch["threads"],
                note=None,
                next=self._batch_next(),
            )
        return self._respond(
            "start",
            next=self._start_next(),
        )

    def _abandon_and_dispatch(self, line):
        """Abandon the pending prompt and run a top-level command
        instead — stating the abandonment in the response, so the
        user sees that the in-progress change was dropped."""
        note = self._abandon_pending()
        resp = self._dispatch_loop(line)
        if resp is not None and note is not None:
            existing = resp.get("note")
            resp["note"] = note if not existing else note + " " + existing
        return resp

    def _dispatch_loop(self, line):
        """One loop line, dispatched. Globals first (they escape
        any prompt); then a pending prompt's answer; then the
        top-level commands. Returns the response dict, or None
        for quit."""
        if line == "quit":
            return None
        if line == "help":
            return self._help_response()
        if line == "back":
            return self.back()
        if line == "summary":
            return self.summary()
        if line == "rejected":
            return self.next_batch(section="rejected")
        if line == "recent":
            # The review queue, newest first — the batch's other
            # sort. Section-specific date sorts stay a method call
            # (s.next_batch(section=..., sort_by="date")).
            return self.next_batch(sort_by="date")
        if line == "recent_rejected":
            return self.recent_rejections()
        if self.pending is not None:
            step = self._prompt_step(self.pending)
            if step["options"] is None and self._is_top_level(line):
                # A command word at a free-text step is the
                # command, not the value — a free-text value that
                # is exactly one command word is vanishingly
                # unlikely, and 'back' is the explicit escape.
                return self._abandon_and_dispatch(line)
            action = self.pending["action"]
            method = getattr(self, action)
            try:
                return method(line)
            except ValueError:
                # Not a valid answer: a top-level command abandons
                # the prompt and runs instead; anything else is
                # just an invalid answer (the loop re-prompts).
                if self._is_top_level(line):
                    return self._abandon_and_dispatch(line)
                raise
        if line == "batch":
            return self.next_batch()
        if line == "next":
            return self.next()
        if line == "prev":
            return self.prev()
        if line == "propose":
            return self.propose()
        if line == "propose_file":
            return self.propose_file()
        if line == "impact":
            return self.impact()
        if line == "accept":
            return self.accept()
        if line == "decline":
            return self.decline()
        if line in BATCH_SECTIONS:
            # A new section is a word with no other change; 'new'
            # is the batch word's alias.
            return self.next_batch(section=line)
        if line in ("reject", "modify", "defer", "expand", "score",
                    "last_sweep", "agenda", "make_audio",
                    "prepare", "make_asset"):
            return getattr(self, line)()
        if self._looks_like_thread_id(line):
            return self.show(line)
        raise ValueError(f"{line!r} is not one of the options here.")
