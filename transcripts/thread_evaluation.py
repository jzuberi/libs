"""The evaluation framework: decision record + derived thread state.

Extracted from DiscEngineTranscript (transcript_discovery.py) — the
engine owns the transcript -> thread -> asset lifecycle; this module
owns the evaluator's decisions and what can be derived from them.
It does not import the engine: the thread store is injected as
`thread_store` (an object with get_thread / get_threads /
save_threads), so the engine can pass itself without a circular
import, and the evaluation logic is independently testable.

What lives here:
- DecisionLog behaviour: the general-purpose log() (action=X is the
  single write path), thin reject/defer wrappers, and the daily
  evaluation files under {dpath_threads}/evaluations/.
- Derived state: thread_stage (rejected > asset_generated >
  audio_generated > deferred > viewed > unreviewed) and the
  stage-aware slices (review / audio / asset / deferred).
- Consistency: enforce_thread_consistency and the overlap rejection
  (a modified thread that incorporates another thread's turns makes
  that thread redundant).
The thread record is never updated with outcome signals — with one
exception: rejection sets active=False on the thread, so the
get_threads active filter alone excludes rejected threads. The event
still holds the reason and the history; active is only a lifecycle
flag. Editing happens only via thread_modify (details in edits.json).
"""

import copy
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path


class RejectionReview:
    """Rejected threads, grouped by reason, in a displayable form.

    Returned by ThreadEvaluation.review_rejections(). Groups the
    review_evaluations("rejected") entries by their reason, largest
    group first; rejections with no reason (a note only) form their
    own group under None. Behaves like the flat entry list for code
    (len(), iteration, indexing) and renders as readable text, so a
    bare call in the notebook shows the groups, counts, and notes
    instead of a dict. Entries keep the order review_evaluations
    returned them (score or timestamp) within each group.
    """

    def __init__(self, entries):
        self.groups = {}
        for e in entries:
            self.groups.setdefault(e.get("reason"), []).append(e)
        # Largest group first, so the biggest cluster reads first.
        self.groups = dict(sorted(
            self.groups.items(), key=lambda kv: len(kv[1]), reverse=True,
        ))
        self.entries = []
        for group in self.groups.values():
            self.entries.extend(group)

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __getitem__(self, index):
        return self.entries[index]

    @property
    def total(self):
        return len(self.entries)

    def _format_entry(self, entry):
        """One entry as readable lines: title, quote, note, when.

        The last line carries BOTH ids: the thread id (to look the
        thread up) and the event id (to reference the note — step 5
        takes event_ids, and a thread id does not identify the event).
        """
        lines = []
        score = entry.get("score")
        score = f"[{score}]" if isinstance(score, (int, float)) else "[—]"
        if entry.get("thread_missing"):
            lines.append(f"  {score} {entry.get('thread_id')} (thread missing from store)")
        else:
            title = entry.get("thread_title")
            quote = entry.get("quote")
            heading = title or quote or entry.get("thread_id")
            if title is None and len(heading) > 100:
                heading = heading[:97] + "..."
            lines.append(f"  {score} {heading}")
            if title is not None and quote and quote != title:
                quote = quote if len(quote) <= 100 else quote[:97] + "..."
                lines.append(f'    "{quote}"')
        note = entry.get("note")
        if note:
            lines.append(f"    note: {note}")
        ts = (entry.get("timestamp") or "")[:10]
        lines.append(f"    {ts} · thread {entry.get('thread_id')} · event {entry.get('event_id')}")
        return lines

    def __str__(self):
        lines = [f"Rejected threads ({self.total}) — grouped by reason", ""]
        for reason, group in self.groups.items():
            if reason is None:
                lines.append(
                    f"note only ({len(group)}) — rejected with a note, no taxonomy reason"
                )
            else:
                desc = group[0].get("reason_description") or ""
                lines.append(
                    f"{reason} ({len(group)}) — {desc}" if desc
                    else f"{reason} ({len(group)})"
                )
            for entry in group:
                lines.extend(self._format_entry(entry))
            lines.append("")
        return "\n".join(lines).rstrip("\n")

    __repr__ = __str__


def _normalize_single_line(value):
    """Collapse a pasted multi-line value into one line.

    Every run of whitespace (newlines, tabs, multiple spaces) becomes
    one normal space, and the ends are stripped — so a description or
    example written across lines in a notebook cell is accepted, not
    rejected. Returns the collapsed string, or None if the value is
    not a string or collapses to empty.
    """
    if not isinstance(value, str):
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


# Fields that are NOT editable. polarity is structural — it defines
# the scorer's inversion, so changing it is a redesign, not a
# refinement. rejection_reason and rejection_description are the
# taxonomy identity — the stable key that rejection events, review
# groupings, and proposals all reference.
_NOT_MODIFIABLE_FIELDS = ("polarity", "rejection_reason", "rejection_description")

# The diff's operations. edit is the original form (field changes
# within one existing characteristic); create adds a whole new
# characteristic; remove deletes one. A diff recorded before the
# extension has no operation key and is an edit.
_OPERATIONS = ("edit", "create", "remove")

# The loader's entry shape (minus the name, which is the dict key).
_ENTRY_FIELDS = ("polarity", "weight", "description",
                 "rejection_reason", "rejection_description", "examples")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _apply_characteristics_changes(characteristics, characteristic, changes):
    """Apply changes to a copy of one characteristic's entry.

    changes: [{field, action, value}] in order, applied to a
    working copy — any rule violation raises and the input is
    untouched. Per-field vocabulary: description / weight take 'set'
    only; examples take 'set' (whole list), 'add' (one example,
    duplicate raises), 'remove' (one example, absent raises, must
    leave >= 1). polarity, rejection_reason and rejection_description
    are not editable (a distinct error from an unknown field).
    Single-line values are normalized on the way in — a pasted
    multi-line string has its whitespace runs collapsed to single
    spaces — so a description or example written across lines is
    accepted, not rejected; only an empty or non-string value raises.
    Returns (normalized_changes, hypothetical_dict) where
    normalized_changes is [{field, action, value, old, new}].
    """
    if characteristic not in characteristics:
        raise ValueError(f"unknown characteristic: {characteristic!r}")
    if not isinstance(changes, list) or not changes:
        raise ValueError("changes must be a non-empty list")
    working = copy.deepcopy(characteristics)
    entry = working[characteristic]
    normalized = []
    for i, change in enumerate(changes):
        if not isinstance(change, dict):
            raise ValueError(f"change {i} must be a dict, got {change!r}")
        field = change.get("field")
        action = change.get("action", "set")
        value = change.get("value")
        if field not in entry:
            raise ValueError(
                f"'{characteristic}' has no field {field!r} "
                f"(expected one of {sorted(entry)})"
            )
        if field in _NOT_MODIFIABLE_FIELDS:
            raise ValueError(
                f"'{characteristic}.{field}' is not editable — "
                "polarity is structural and rejection_reason / "
                "rejection_description are the taxonomy identity"
            )
        old = copy.deepcopy(entry[field])
        if field == "description":
            if action != "set":
                raise ValueError(f"'description' only supports action 'set', got {action!r}")
            raw = value
            value = _normalize_single_line(value)
            if value is None:
                raise ValueError(f"'description' 'set' needs a non-empty single line, got {raw!r}")
            entry[field] = value
        elif field == "weight":
            if action != "set":
                raise ValueError(f"'weight' only supports action 'set', got {action!r}")
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"'weight' 'set' needs a positive integer, got {value!r}")
            entry[field] = value
        elif field == "examples":
            if action == "set":
                if not isinstance(value, list) or not value:
                    raise ValueError("examples 'set' needs a non-empty list")
                raw = value
                value = [_normalize_single_line(v) for v in value]
                if any(v is None for v in value):
                    raise ValueError(
                        "examples 'set' needs non-empty single-line examples, "
                        f"got {raw!r}")
                entry[field] = list(value)
            elif action == "add":
                raw = value
                value = _normalize_single_line(value)
                if value is None:
                    raise ValueError(f"examples 'add' needs a non-empty single line, got {raw!r}")
                if value in entry[field]:
                    raise ValueError(f"examples 'add': duplicate example {value!r}")
                entry[field] = entry[field] + [value]
            elif action == "remove":
                if not isinstance(value, str):
                    raise ValueError(f"examples 'remove' needs one example string, got {value!r}")
                if value not in entry[field]:
                    raise ValueError(f"examples 'remove': absent example {value!r}")
                if len(entry[field]) <= 1:
                    raise ValueError("examples 'remove': must leave at least one example")
                entry[field] = [e for e in entry[field] if e != value]
            else:
                raise ValueError(f"examples supports 'set'/'add'/'remove', got {action!r}")
        else:  # pragma: no cover - every entry field is covered above
            raise ValueError(f"no actions defined for field {field!r}")
        new = copy.deepcopy(entry[field])
        if old == new:
            raise ValueError(
                f"no-op change {i} for '{characteristic}.{field}': "
                f"action {action!r} leaves the value unchanged"
            )
        normalized.append({"field": field, "action": action,
                           "value": copy.deepcopy(value), "old": old, "new": new})
    return normalized, working


def _validate_new_entry(characteristics, name, entry):
    """Validate a proposed new characteristic entry, whole.

    Returns the normalized entry in the loader's shape
    {polarity, weight, description, rejection_reason,
    rejection_description, examples} — without the name, which is the
    dict key. The input entry may carry a "name" (it must match);
    unknown fields raise. Raises ValueError on any violation; the
    input is never mutated. Shared by the check and the apply, so the
    apply re-validates the diff's entry instead of trusting it.
    """
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"new characteristic name must be lowercase "
                         f"letters/digits/underscores, got {name!r}")
    if name in characteristics:
        raise ValueError(f"characteristic already exists: {name!r}")
    if not isinstance(entry, dict):
        raise ValueError(f"entry must be a dict, got {entry!r}")
    if "name" in entry and entry["name"] != name:
        raise ValueError(f"entry name {entry['name']!r} != {name!r}")
    unknown = sorted(set(entry) - set(_ENTRY_FIELDS) - {"name"})
    if unknown:
        raise ValueError(f"entry has unknown fields: {unknown}")
    missing = [f for f in _ENTRY_FIELDS if f not in entry]
    if missing:
        raise ValueError(f"entry is missing fields: {missing}")
    polarity = entry["polarity"]
    if polarity not in ("positive", "negative"):
        raise ValueError(f"polarity must be 'positive'/'negative', got {polarity!r}")
    weight = entry["weight"]
    if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
        raise ValueError(f"weight needs a positive integer, got {weight!r}")
    description = _normalize_single_line(entry["description"])
    if description is None:
        raise ValueError(
            f"description needs a non-empty single line, got {entry['description']!r}")
    reason = _normalize_single_line(entry["rejection_reason"])
    if reason is None:
        raise ValueError(
            f"rejection_reason needs a non-empty single line, got {entry['rejection_reason']!r}")
    if any(e.get("rejection_reason") == reason for e in characteristics.values()):
        raise ValueError(f"rejection_reason already used: {reason!r}")
    reason_desc = _normalize_single_line(entry["rejection_description"])
    if reason_desc is None:
        raise ValueError(
            f"rejection_description needs a non-empty single line, "
            f"got {entry['rejection_description']!r}")
    examples = entry["examples"]
    if not isinstance(examples, list) or not examples:
        raise ValueError("examples needs a non-empty list")
    normalized_examples = [_normalize_single_line(v) for v in examples]
    if any(v is None for v in normalized_examples):
        raise ValueError(
            f"examples need non-empty single-line examples, got {examples!r}")
    if len(set(normalized_examples)) != len(normalized_examples):
        raise ValueError(f"examples has duplicates: {examples!r}")
    return {"polarity": polarity, "weight": weight, "description": description,
            "rejection_reason": reason, "rejection_description": reason_desc,
            "examples": normalized_examples}


def _validate_event_ids(event_ids):
    if event_ids is None:
        event_ids = []
    if not isinstance(event_ids, list) or any(
            not isinstance(e, str) or not e for e in event_ids):
        raise ValueError("event_ids must be a list of non-empty strings")
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("duplicate event_ids")
    return list(event_ids)


def _characteristic_for_reason(characteristics, reason):
    matches = [name for name, entry in characteristics.items()
               if entry.get("rejection_reason") == reason]
    if not matches:
        raise ValueError(f"unknown rejection reason: {reason!r}")
    return matches[0]


def check_characteristics_change(characteristics, reason=None, changes=None,
                                 characteristics_version=None, event_ids=None,
                                 operation="edit", entry=None,
                                 characteristic=None):
    """Step 5 — check a proposed characteristics change.

    operation "edit" (default): the rejection reason the change
    addresses + a list of changes [{field, action, value}], the
    characteristic derived from the reason by rejection_reason
    lookup in the dictionary passed in, so the project comes from
    the dictionary (flat -> has_compelling_turn for SCOTUS,
    has_tension_or_turn for general). An unknown reason raises
    (overlaps_pursued maps to nothing, correctly); note-only groups
    have no reason and do not reach this step. A proposal with no
    rejection names the characteristic directly instead
    (reason None, characteristic= a name in the dictionary) — the
    same change validation, grounded in nothing. entry must be
    None. Existing positional calls (reason, changes, version) work
    unchanged. Returns {operation, reason, characteristic,
    characteristics_version, event_ids, changes: [{field, action,
    value, old, new}]} — old is the live value at check time, new
    is exactly what was written.

    operation "create": the entry (with a "name") is the payload;
    the reason is derived from the entry's rejection_reason; changes
    must be empty and reason must not be passed. Returns {operation,
    reason, characteristic, characteristics_version, event_ids,
    changes: [], entry: normalized entry}.

    operation "remove": the reason identifies the characteristic,
    or the characteristic is named directly (reason None);
    changes must be empty; entry must be None. Returns {operation,
    reason, characteristic, characteristics_version, event_ids,
    changes: []}.

    characteristics_version must be an int (the loader's version).
    event_ids is the list the diff is based on (default [] — a
    change with no originating events, visibly ungrounded). Any rule
    violation raises and nothing is returned. The hypothetical
    dictionary (the full dict with the diff applied) is NOT
    returned — it is derived from the live dictionary plus the
    diff, so rebuild it on demand with
    apply_characteristics_diff whenever something needs to evaluate
    against it.
    """
    if operation not in _OPERATIONS:
        raise ValueError(f"unknown operation: {operation!r} "
                         f"(expected one of {_OPERATIONS})")
    if not isinstance(characteristics_version, int):
        raise ValueError(
            f"characteristics_version must be an int, got {characteristics_version!r}")
    event_ids = _validate_event_ids(event_ids)
    if operation == "edit":
        if entry is not None:
            raise ValueError("operation 'edit' takes no entry — "
                             "use 'create' for a new characteristic")
        characteristic = _resolve_characteristic(
            characteristics, reason, characteristic, operation)
        normalized, _ = _apply_characteristics_changes(
            characteristics, characteristic, changes)
        return {"operation": "edit", "reason": reason,
                "characteristic": characteristic,
                "characteristics_version": characteristics_version,
                "event_ids": event_ids, "changes": normalized}
    if operation == "create":
        if characteristic is not None:
            raise ValueError("operation 'create' derives the "
                             "characteristic from the entry — do not "
                             "pass one")
        if changes:
            raise ValueError("operation 'create' takes no changes — "
                             "the entry is the payload")
        if reason is not None:
            raise ValueError("operation 'create' derives the reason from "
                             "the entry — do not pass one")
        if not isinstance(entry, dict) or "name" not in entry:
            raise ValueError("operation 'create' needs an entry dict with a 'name'")
        name = entry["name"]
        normalized_entry = _validate_new_entry(characteristics, name, entry)
        return {"operation": "create",
                "reason": normalized_entry["rejection_reason"],
                "characteristic": name,
                "characteristics_version": characteristics_version,
                "event_ids": event_ids, "changes": [],
                "entry": normalized_entry}
    # remove
    if entry is not None:
        raise ValueError("operation 'remove' takes no entry")
    if changes:
        raise ValueError("operation 'remove' takes no changes")
    characteristic = _resolve_characteristic(
        characteristics, reason, characteristic, operation)
    return {"operation": "remove", "reason": reason,
            "characteristic": characteristic,
            "characteristics_version": characteristics_version,
            "event_ids": event_ids, "changes": []}


def _resolve_characteristic(characteristics, reason, characteristic,
                            operation):
    """The characteristic an edit or remove targets: derived from
    the reason by rejection_reason lookup, or — for a proposal
    with no rejection (reason None) — the characteristic named
    directly, which must be in the dictionary. When both are
    given they must agree, so a caller cannot smuggle a change
    onto the wrong characteristic under a reason's name."""
    if reason is None:
        if characteristic is None:
            raise ValueError(
                f"operation {operation!r} needs a rejection reason "
                "or a characteristic")
        if characteristic not in characteristics:
            raise ValueError(
                f"unknown characteristic: {characteristic!r}")
        return characteristic
    derived = _characteristic_for_reason(characteristics, reason)
    if characteristic is not None and characteristic != derived:
        raise ValueError(
            f"characteristic {characteristic!r} does not match "
            f"reason {reason!r} ({derived!r})")
    return derived


def apply_characteristics_diff(characteristics, diff):
    """Rebuild the hypothetical dictionary from a diff, on demand.

    characteristics: the live dictionary to apply to. diff: a
    step-5 diff (or a proposal record — the same shape for the
    fields read here: operation, characteristic, changes, and entry
    for a create). operation is read with .get("operation", "edit")
    — diffs recorded before the extension have no operation key and
    are edits. Edit: the input changes are derived from the diff's
    normalized changes ({field, action, value} each) and applied to
    a copy; raises if the changes no longer apply cleanly. Create:
    the diff's entry is added under diff["characteristic"]
    (re-validated — the name must not be present, the reason must
    be unused). Remove: diff["characteristic"] is deleted (must be
    present). The live dict is untouched. Returns the hypothetical
    dictionary (the full dict with the diff applied).
    """
    operation = diff.get("operation", "edit")
    if operation == "edit":
        changes = [{"field": c["field"], "action": c["action"],
                    "value": c["value"]} for c in diff["changes"]]
        _, hypo = _apply_characteristics_changes(
            characteristics, diff["characteristic"], changes)
        return hypo
    if operation == "create":
        name = diff["characteristic"]
        entry = diff.get("entry")
        if not isinstance(entry, dict):
            raise ValueError("create diff needs an 'entry'")
        normalized = _validate_new_entry(characteristics, name, entry)
        hypo = copy.deepcopy(characteristics)
        hypo[name] = normalized
        return hypo
    if operation == "remove":
        name = diff["characteristic"]
        if name not in characteristics:
            raise ValueError(f"unknown characteristic: {name!r}")
        hypo = copy.deepcopy(characteristics)
        del hypo[name]
        return hypo
    raise ValueError(f"unknown operation: {operation!r}")


def diff_characteristics_dicts(live, new):
    """The per-characteristic diff between two dictionaries — the
    display diff for a full-file proposal. One entry per
    characteristic that differs: added (in new only), removed (in
    live only), or changed (only the fields that differ). Sorted
    by name, so the diff is deterministic. Empty when the
    dictionaries are identical. The entries are compared as
    loaded (the loader's normalized form), so a reworded
    description and a reweighted characteristic both show, and a
    field that only moved in the file does not."""
    fields = ("polarity", "weight", "description", "rejection_reason",
              "rejection_description", "examples")
    diff = []
    for name in sorted(set(live) | set(new)):
        if name not in live:
            diff.append({
                "characteristic": name, "change": "added",
                "fields": [{"field": f, "old": None,
                            "new": new[name].get(f)} for f in fields],
            })
        elif name not in new:
            diff.append({
                "characteristic": name, "change": "removed",
                "fields": [{"field": f, "old": live[name].get(f),
                            "new": None} for f in fields],
            })
        else:
            changed = [{"field": f, "old": live[name].get(f),
                        "new": new[name].get(f)}
                       for f in fields
                       if live[name].get(f) != new[name].get(f)]
            if changed:
                diff.append({"characteristic": name, "change": "changed",
                             "fields": changed})
    return diff


def _extract_header(text):
    """Text before the `version: N` line — the file's title prose."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^version: \d+$", line.strip()):
            return "\n".join(lines[:i]).rstrip("\n")
    raise ValueError("characteristics file has no version line")


class DiffImpact:
    """How a proposed dictionary change would land on a sample of threads.

    Returned by DiscEngineTranscript.get_diff_impact. originating —
    the threads the proposal's notes are on, judged live vs
    hypothetical in their own section (they are the case that
    motivated the change, so they are shown separately from the
    sample, not counted in it). newly_true — sampled threads where
    the proposal's characteristic boolean goes False -> True under
    the hypothetical dictionary; newly_false — True -> False;
    unchanged — sampled threads whose boolean did not change. A flip
    is the boolean changing; the score delta follows from it (the
    characteristic's weight times the change in its contribution)
    and is recorded per flipped thread as the consequence, not the
    criterion. threshold_crossings — sampled threads whose viability
    (score >= threshold) changes between the live and hypothetical
    dictionaries; this is the score-effects measure a create or
    remove needs, since it rescales every thread's score (max raw
    changes, so the multiplier changes) and the boolean flip alone
    does not show that. A boolean that exists under only one
    dictionary is None in the entry and counts as False for the flip
    classification, so for a create newly true = gained the
    characteristic and unchanged = does not show it, and for a
    remove newly false = lost it and unchanged = never had it. Each
    entry carries the thread's dialogue and the full evaluation under
    each dictionary — {thread_id, transcript_id, thread_title, quote,
    dialogue, live_boolean, hypothetical_boolean, live_score,
    hypothetical_score, live_characteristics, hypothetical_characteristics,
    live_qualified, hypothetical_qualified} — so the report shows
    what was actually judged, not just the counts. Renders as
    readable text, so print(report) in the notebook shows the
    deepdive instead of the one-line repr.
    """

    def __init__(self, proposal_id, reason, characteristic,
                 characteristics_version, sample_size, seed,
                 excluded_transcripts, newly_true, newly_false, unchanged,
                 originating=(), operation="edit", threshold=5,
                 changed=(), changed_characteristics=()):
        self.proposal_id = proposal_id
        self.operation = operation
        self.reason = reason
        self.characteristic = characteristic
        self.characteristics_version = characteristics_version
        self.sample_size = sample_size
        self.seed = seed
        self.threshold = threshold
        # Transcript ids are not consistently strings across projects
        # (House event ids are ints) — normalize to str here so the
        # report renders, whatever the engine stores.
        self.excluded_transcripts = [str(t) for t in excluded_transcripts]
        self.newly_true = list(newly_true)
        self.newly_false = list(newly_false)
        self.unchanged = list(unchanged)
        self.originating = list(originating)
        # A whole-file proposal has no single characteristic: its
        # flips are the sampled threads where at least one changed
        # characteristic's boolean moved (changed), and the names
        # that differ between the dictionaries
        # (changed_characteristics). Empty for a single-characteristic
        # proposal.
        self.changed = list(changed)
        self.changed_characteristics = list(changed_characteristics)

    @property
    def flips(self):
        return self.newly_true + self.newly_false + self.changed

    def __len__(self):
        return len(self.flips)

    def __iter__(self):
        return iter(self.flips)

    @property
    def threshold_crossings(self):
        """Sampled threads whose viability changes live -> hypo."""
        return [e for e in self.flips + self.unchanged
                if (e["live_score"] >= self.threshold)
                != (e["hypothetical_score"] >= self.threshold)]

    @property
    def summary(self):
        return {"sampled": self.sample_size,
                "originating": len(self.originating),
                "newly_true": len(self.newly_true),
                "newly_false": len(self.newly_false),
                "changed": len(self.changed),
                "unchanged": len(self.unchanged),
                "threshold_crossings": len(self.threshold_crossings)}

    def _format_evaluation(self, entry, prefix):
        """One dictionary's judgment as compact name=T/F pairs."""
        chars = entry.get(f"{prefix}_characteristics") or {}
        return " ".join(f"{name}={'T' if value else 'F'}"
                        for name, value in chars.items())

    def _format_entry(self, entry):
        title = entry.get("thread_title") or (entry.get("quote") or "")[:100] \
            or entry["thread_id"]
        if self.operation == "file":
            # No single boolean to arrow: the entry carries the
            # characteristics that flipped (flipped: [] means none
            # moved under the new file).
            flipped = entry.get("flipped") or []
            move = ("flipped: " + ", ".join(flipped)) if flipped \
                else "no flips"
            arrow = move
        else:
            live_b = entry["live_boolean"]
            hypo_b = entry["hypothetical_boolean"]
            arrow = (f"{'—' if live_b is None else live_b} → "
                     f"{'—' if hypo_b is None else hypo_b}")
        score = (f"{entry['live_score']:g} → "
                 f"{entry['hypothetical_score']:g}")
        lines = [f"  [{arrow} · {score}] {title}",
                 f"    {entry['thread_id']} · {entry['transcript_id']}"]
        quote = entry.get("quote")
        if quote:
            lines.append(f'    "{quote}"')
        lines.append("    dialogue:")
        for turn in entry.get("dialogue") or []:
            lines.append(f"      {turn.get('speaker', '?')}: {turn.get('content', '')}")
        lines.append(f"    live: {self._format_evaluation(entry, 'live')} "
                     f"· score {entry['live_score']:g} · "
                     f"qualified {entry['live_qualified']}")
        lines.append(f"    hypo: {self._format_evaluation(entry, 'hypothetical')} "
                     f"· score {entry['hypothetical_score']:g} · "
                     f"qualified {entry['hypothetical_qualified']}")
        return lines

    def __repr__(self):
        return (f"DiffImpact(proposal_id={self.proposal_id!r}, "
                f"operation={self.operation!r}, "
                f"flips={len(self)}, sampled={self.sample_size})")

    def __str__(self):
        if self.operation == "file":
            lines = [
                f"Diff impact — proposal {self.proposal_id} (file — "
                f"{len(self.changed_characteristics)} characteristics "
                f"changed) (characteristics "
                f"v{self.characteristics_version})",
                f"Sampled {self.sample_size} threads outside "
                f"{', '.join(self.excluded_transcripts)}"
                + (f" (seed {self.seed})" if self.seed is not None else ""),
                "",
                f"originating ({len(self.originating)}) — the threads the notes are on",
            ]
            for entry in self.originating:
                lines.extend(self._format_entry(entry))
            lines.append("")
            lines.append(f"changed ({len(self.changed)}) — at least one "
                         "characteristic flipped")
            for entry in self.changed:
                lines.extend(self._format_entry(entry))
            lines.append("")
            lines.append(f"unchanged ({len(self.unchanged)})")
            for entry in self.unchanged:
                lines.extend(self._format_entry(entry))
            lines.append("")
            s = self.summary
            lines.append(f"Summary: {s['sampled']} sampled · "
                         f"{s['originating']} originating · "
                         f"{s['changed']} changed · "
                         f"{s['unchanged']} unchanged · "
                         f"{s['threshold_crossings']} threshold crossings")
            return "\n".join(lines)
        lines = [
            f"Diff impact — proposal {self.proposal_id} ({self.operation})",
            f"{self.reason} → {self.characteristic} "
            f"(characteristics v{self.characteristics_version})",
            f"Sampled {self.sample_size} threads outside "
            f"{', '.join(self.excluded_transcripts)}"
            + (f" (seed {self.seed})" if self.seed is not None else ""),
            "",
            f"originating ({len(self.originating)}) — the threads the notes are on",
        ]
        for entry in self.originating:
            lines.extend(self._format_entry(entry))
        lines.append("")
        lines.append(f"newly true ({len(self.newly_true)}) — "
                     f"now show {self.characteristic}")
        for entry in self.newly_true:
            lines.extend(self._format_entry(entry))
        lines.append("")
        lines.append(f"newly false ({len(self.newly_false)}) — "
                     f"no longer show {self.characteristic}")
        for entry in self.newly_false:
            lines.extend(self._format_entry(entry))
        lines.append("")
        lines.append(f"unchanged ({len(self.unchanged)})")
        for entry in self.unchanged:
            lines.extend(self._format_entry(entry))
        lines.append("")
        s = self.summary
        lines.append(f"Summary: {s['sampled']} sampled · "
                     f"{s['originating']} originating · "
                     f"{s['newly_true']} newly true · "
                     f"{s['newly_false']} newly false · "
                     f"{s['unchanged']} unchanged · "
                     f"{s['threshold_crossings']} threshold crossings")
        return "\n".join(lines)


def _compact_impact_entry(entry):
    """One impact entry, JSON-safe and dialogue-free: the thread,
    the flips, and the scores — what the agenda and the stored
    impact view print. The dialogue stays out: it lives in the
    thread store, and the decision needs the flips and the
    scores, not the full text."""
    return {
        "thread_id": entry.get("thread_id"),
        "transcript_id": entry.get("transcript_id"),
        "thread_title": entry.get("thread_title"),
        "quote": entry.get("quote"),
        "flipped": list(entry.get("flipped") or []),
        "live_boolean": entry.get("live_boolean"),
        "hypothetical_boolean": entry.get("hypothetical_boolean"),
        "live_score": entry.get("live_score"),
        "hypothetical_score": entry.get("hypothetical_score"),
        "live_characteristics": dict(
            entry.get("live_characteristics") or {}),
        "hypothetical_characteristics": dict(
            entry.get("hypothetical_characteristics") or {}),
        "live_qualified": entry.get("live_qualified"),
        "hypothetical_qualified": entry.get("hypothetical_qualified"),
    }


class ThreadEvaluation:
    """The evaluator's decisions and the state derived from them.

    Constructed by the engine (or by a session / workflow layer) with
    the stores it reads and the thread store it updates. The engine
    passes itself as thread_store; the evaluation never imports the
    engine, so there is no circular import.
    """

    # Evaluation actions. Only these: view is an exposure, not a
    # decision; reject, modify and defer are the evaluator's
    # decisions. No accept (pursuing a thread as-is is implicit in
    # creating a clip for it), no clip_created / asset_created
    # (derived from the clip/asset stores).
    EVALUATION_ACTIONS = {"view", "reject", "modify", "defer"}

    # The one universal rejection reason. It is SYSTEM-only, not a
    # human choice: the system retires a thread when a pursued thread
    # absorbs its turns (reject_overlapping_threads /
    # enforce_thread_consistency), and it logs the event as evaluator
    # "system". It is NOT in EVALUATION_REASONS — a human evaluator
    # may not choose it; _build_evaluation_event raises if a
    # non-system evaluator tries. A thread whose dialogue is already
    # covered by a pursued thread is redundant, not low-quality, so
    # no characteristic maps to it (maps_to None). It is the same for
    # every project, so it lives here rather than in the per-project
    # characteristics files, and it never feeds feature discovery —
    # it is structural, not a quality judgment.
    UNIVERSAL_EVALUATION_REASONS = {
        "overlaps_pursued": {
            "description": (
                "This thread's dialogue is already covered by a "
                "pursued thread that was expanded to incorporate it."
            ),
            "maps_to": None,
        },
    }

    # The rejection taxonomy is NOT a separate class attribute — it is
    # derived from the characteristics in __init__ (see below), plus
    # the one universal reason above. Each characteristic carries its
    # rejection_reason + rejection_description, so every reason maps
    # to exactly the characteristic it lives on and the taxonomy
    # cannot drift from the dictionary. Apart from overlaps_pursued,
    # there are no unmapped reasons: a rejection that fits no
    # characteristic is recorded as a short note instead.
    def __init__(
        self,
        fs,
        dpath_threads,
        dpath_audio,
        dpath_assets,
        characteristics,
        characteristics_version,
        thread_store,
        evaluator="user",
        viability_threshold=5,
        characteristics_path=None,
    ):
        """Build the evaluation layer.

        fs: file ops. dpath_threads / dpath_audio / dpath_assets: the
        stores (threads live under dpath_threads, evaluations under
        dpath_threads/evaluations, edits at dpath_threads/edits.json).
        characteristics: the project's characteristics dictionary
        (each entry carries rejection_reason + rejection_description);
        characteristics_version: CHARACTERISTICS_VERSION.
        characteristics_path: where the dictionary was loaded from
        (the project's project_thread_characteristics.md, or the
        general file when the project file fell back) — the file
        implement_proposal writes to, so the caller does not have to
        pass it every time; None when the dictionary was set
        programmatically and no file is known. thread_store:
        an object with get_thread / get_threads / save_threads (the
        engine passes itself). evaluator: who is evaluating — always
        the user, set here rather than passed around per call; a
        per-call evaluator still overrides it, and reassigning
        evaluation.evaluator changes the default for later calls.
        viability_threshold: the score at or above which a thread was
        surfaced as viable (the same threshold the graph scores
        against).
        """
        self.fs = fs
        self.dpath_threads = dpath_threads
        self.dpath_audio = dpath_audio
        self.dpath_assets = dpath_assets
        self.dpath_evaluations = dpath_threads / "evaluations"
        self.dpath_proposals = dpath_threads / "proposals"
        self.fpath_threads_edits = dpath_threads / "edits.json"
        self.characteristics = characteristics
        self.characteristics_version = characteristics_version
        self.characteristics_path = (
            Path(characteristics_path) if characteristics_path is not None
            else None
        )
        self.thread_store = thread_store
        self.evaluator = evaluator
        self.viability_threshold = viability_threshold

        # The rejection taxonomy, derived from the characteristics
        # only — this is the HUMAN taxonomy, the reasons an evaluator
        # may choose. Each characteristic's rejection_reason is a
        # reason, mapping to itself. This resolves to the project's
        # dictionary, so a project's reasons always match its own
        # characteristics. The universal reasons (below) are NOT
        # merged in: they are applied by the system, not chosen by a
        # human, so they are not valid choices here. Apart from the
        # universal reasons, there are no unmapped reasons — a
        # rejection that fits no characteristic is recorded as a
        # short note instead.
        self.EVALUATION_REASONS = {
            entry["rejection_reason"]: {
                "description": entry["rejection_description"],
                "maps_to": name,
            }
            for name, entry in self.characteristics.items()
            if entry.get("rejection_reason") is not None
        }

    #
    # evaluation framework (Phase 2)
    #
    # Evaluations hold all downstream signal. The thread record is
    # never updated with outcome signals — with one exception:
    # rejection sets active=False on the thread, so the get_threads
    # active filter alone excludes rejected threads (no separate
    # rejected set to read). The event still holds the reason and the
    # history; active is only a lifecycle flag. Editing happens only
    # via thread_modify (details in edits.json). Each event snapshots
    # the score at evaluation time, so a later scorer change cannot
    # rewrite history. Events persist daily, one JSON list per day,
    # under {dpath_threads}/evaluations/YYYY-MM-DD.json.

    def _evaluation_fpath(self, day):
        """Path of the daily evaluations file for a day.

        day: a date, a datetime, or a "YYYY-MM-DD" string.
        """
        if isinstance(day, datetime):
            day = day.date()
        if hasattr(day, "isoformat"):
            day = day.isoformat()
        return self.dpath_evaluations / f"{day}.json"

    def _append_evaluation_events(self, events):
        """Append events to the daily files, grouped by event date.

        One read-write per day, so a batch of events (e.g. one review
        slice's views) lands in a single write when they share a day,
        and a backfilled event lands in its own day's file.
        """
        by_day = {}
        for ev in events:
            by_day.setdefault(ev["timestamp"][:10], []).append(ev)
        for day, day_events in by_day.items():
            fpath = self._evaluation_fpath(day)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            try:
                existing = self.fs.read_json(fpath)
            except FileNotFoundError:
                existing = []
            existing.extend(day_events)
            self.fs.write_json(fpath, existing)

    def _surfaced_as(self, thread):
        """Whether the thread was surfaced as viable or as exploration.

        Viable when its snapshot score meets the viability threshold
        (the same threshold the graph scores against); exploration
        otherwise (including unscored threads).
        """
        score = thread.get("score")
        if isinstance(score, (int, float)) and score >= self.viability_threshold:
            return "viable"
        return "exploration"

    def _build_evaluation_event(self, thread, action, reason=None, note=None,
                                batch_id=None, evaluator=None, surfaced_as=None,
                                timestamp=None, modifications=None, **extra):
        """Validate and build one evaluation event dict (does not write it).

        action must be in EVALUATION_ACTIONS. On reject, a reason from
        the taxonomy or a short note is required. The taxonomy is
        derived from the characteristics, so a reason's maps_to is
        correct by construction and needs no check here. Score,
        score_elements, score_version, generator and transcript_id are
        snapshotted from the thread; CHARACTERISTICS_VERSION from the
        characteristics passed in. The thread record is never touched.
        """
        if action not in self.EVALUATION_ACTIONS:
            raise ValueError(
                f"unknown evaluation action: {action!r} "
                f"(expected one of {sorted(self.EVALUATION_ACTIONS)})"
            )
        if evaluator is None:
            # the evaluator is always the user — set once as
            # evaluation.evaluator, not a per-call setting
            evaluator = getattr(self, "evaluator", None)
        if reason is not None:
            if reason in self.UNIVERSAL_EVALUATION_REASONS:
                # A universal reason is applied by the system, not
                # chosen by a human evaluator — only the system may
                # log it.
                if evaluator != "system":
                    raise ValueError(
                        f"reason {reason!r} is applied by the system, "
                        f"not a human evaluator "
                        f"(evaluator is {evaluator!r})"
                    )
            elif reason not in self.EVALUATION_REASONS:
                raise ValueError(
                    f"unknown evaluation reason: {reason!r} "
                    f"(expected one of {sorted(self.EVALUATION_REASONS)})"
                )
        if action == "reject":
            if reason is None and (note is None or not str(note).strip()):
                raise ValueError(
                    "a reject requires a reason from the taxonomy or a short note"
                )
        if timestamp is None:
            timestamp = datetime.now(timezone.utc).isoformat()
        elif isinstance(timestamp, datetime):
            timestamp = timestamp.isoformat()
        return {
            "event_id": uuid.uuid4().hex,
            "timestamp": timestamp,
            "evaluator": evaluator,
            "thread_id": thread["id"],
            "transcript_id": thread.get("transcript_id"),
            "generator": thread.get("generator"),
            "score": thread.get("score"),
            "score_elements": thread.get("score_elements"),
            "score_version": thread.get("score_version"),
            "characteristics_version": self.characteristics_version,
            "surfaced_as": surfaced_as if surfaced_as is not None else self._surfaced_as(thread),
            "action": action,
            "reason": reason,
            "note": note,
            "batch_id": batch_id if batch_id is not None else uuid.uuid4().hex,
            "modifications": modifications,
            **extra,
        }

    def log_evaluation(self, thread_id, action, reason=None, note=None,
                       batch_id=None, evaluator=None, surfaced_as=None,
                       timestamp=None, modifications=None, **extra):
        """Log one evaluation event for a thread. Returns the event.

        Validates the action/reason (see _build_evaluation_event),
        snapshots the thread's score at evaluation time, and appends
        the event to the day's file under {dpath_threads}/evaluations/.
        On reject, also sets the thread inactive (see
        _set_threads_inactive); every other action leaves the thread
        record alone. Pass timestamp to backfill an event into its own
        day's file.
        """
        thread = self.thread_store.get_thread(thread_id)
        if not thread:
            raise ValueError(f"log_evaluation: no thread with id {thread_id!r}")
        event = self._build_evaluation_event(
            thread, action, reason=reason, note=note, batch_id=batch_id,
            evaluator=evaluator, surfaced_as=surfaced_as,
            timestamp=timestamp, modifications=modifications, **extra,
        )
        self._append_evaluation_events([event])
        if action == "reject":
            # A rejected thread is inactive, so the get_threads
            # active filter alone excludes it. The event holds the
            # reason and the history; active is only a lifecycle flag.
            self._set_threads_inactive([thread_id])
        return event

    def reject_thread(self, thread, reason=None, note=None, evaluator=None, **extra):
        """Reject one thread. Returns the event.

        thread is a thread dict or a thread id. reason must be from
        the taxonomy (see evaluation.EVALUATION_REASONS), or pass a short
        note instead — at least one of the two is required. evaluator
        defaults to the evaluation's evaluator. A thin wrapper over
        log_evaluation, so the call reads the way you think about it.
        """
        thread_id = thread["id"] if isinstance(thread, dict) else thread
        return self.log_evaluation(
            thread_id, "reject", reason=reason, note=note,
            evaluator=evaluator, **extra,
        )

    def reject_threads(self, threads, reason=None, note=None, evaluator=None, **extra):
        """Reject several threads at once, sharing one batch_id. Returns the events.

        threads is a list of thread dicts or thread ids. All events
        share one generated batch_id and land in a single write, so a
        bulk reject is distinguishable from individually-chosen
        reasons. Fails before writing anything if the reason is
        unknown or a thread id is missing.
        """
        batch_id = uuid.uuid4().hex
        events = []
        for t in threads:
            thread_id = t["id"] if isinstance(t, dict) else t
            thread = self.thread_store.get_thread(thread_id)
            if not thread:
                raise ValueError(f"reject_threads: no thread with id {thread_id!r}")
            events.append(self._build_evaluation_event(
                thread, "reject", reason=reason, note=note,
                batch_id=batch_id, evaluator=evaluator, **extra,
            ))
        self._append_evaluation_events(events)
        # A rejected thread is inactive, so the get_threads active
        # filter alone excludes it.
        self._set_threads_inactive([e["thread_id"] for e in events])
        return events

    def defer_thread(self, thread, note=None, evaluator=None, **extra):
        """Defer one thread from review. Returns the event.

        thread is a thread dict or a thread id. An optional short
        note may say why it is set aside. Defer is not a rejection:
        the thread stays active and may still become an asset — it
        is only removed from the review slice. A thin wrapper over
        log_evaluation.
        """
        thread_id = thread["id"] if isinstance(thread, dict) else thread
        return self.log_evaluation(
            thread_id, "defer", note=note,
            evaluator=evaluator, **extra,
        )

    def defer_threads(self, threads, note=None, evaluator=None, **extra):
        """Defer several threads at once, sharing one batch_id. Returns the events.

        threads is a list of thread dicts or thread ids. All events
        share one generated batch_id and land in a single write.
        Fails before writing anything if a thread id is missing.
        Deferred threads stay active (defer is not a rejection).
        """
        batch_id = uuid.uuid4().hex
        events = []
        for t in threads:
            thread_id = t["id"] if isinstance(t, dict) else t
            thread = self.thread_store.get_thread(thread_id)
            if not thread:
                raise ValueError(f"defer_threads: no thread with id {thread_id!r}")
            events.append(self._build_evaluation_event(
                thread, "defer", note=note,
                batch_id=batch_id, evaluator=evaluator, **extra,
            ))
        self._append_evaluation_events(events)
        return events

    def _set_threads_inactive(self, thread_ids):
        """Set active=False on the given threads, in one write.

        The single place that moves a rejection onto the thread
        record. Only threads still active are written, so the call
        is idempotent. The reject event still holds the reason and
        the history; active is only a lifecycle flag.
        """
        updated = []
        for tid in thread_ids:
            thread = self.thread_store.get_thread(tid)
            if thread is not None and thread.get("active", True):
                thread["active"] = False
                updated.append(thread)
        if updated:
            self.thread_store.save_threads(updated)
        return updated

    def reject_overlapping_threads(self, thread, evaluator="system", **extra):
        """Reject threads whose dialogue overlaps the given thread.

        When a thread is modified — usually expanded — to incorporate
        turns that belong to another thread in the same transcript,
        that other thread is now redundant: its content is already
        covered by this pursued thread. Reject it with the universal
        overlaps_pursued reason. This is a system action, so it logs
        as evaluator "system" by default — overlaps_pursued is not a
        reason a human evaluator may choose. Only active threads in
        the same transcript are considered — a rejected thread is
        inactive, so the active filter already excludes it — and the
        given thread itself is never rejected. Returns the reject
        events (empty list when nothing overlaps).
        """
        dialogue_ids = {r["id"] for r in thread.get("dialogue", [])}
        if not dialogue_ids:
            return []
        thread_id = thread.get("id")
        transcript_id = thread.get("transcript_id")
        overlapping = []
        for other in self.thread_store.get_threads(filter={
            "transcript_id": transcript_id,
            # active defaults to True when the field is missing
            "active": lambda v: v is True or v is None,
            # never the thread itself
            "id": lambda v: v != thread_id,
        }):
            other_ids = {r["id"] for r in other.get("dialogue", [])}
            if dialogue_ids & other_ids:
                overlapping.append(other)
        if not overlapping:
            return []
        return self.reject_threads(
            overlapping, reason="overlaps_pursued",
            evaluator=evaluator, **extra,
        )

    def _audio_thread_ids(self):
        """Thread ids that have an audio clip in the clip store.

        Scans the clip metadata files under dpath_audio; each clip's
        metadata carries the thread_id it was cut for. A thread with
        a clip has downstream work — and a thread with an asset
        necessarily has a clip, so this also covers assets. Returns a
        set (empty if the audio store does not exist yet). A single
        unreadable file is skipped, never fatal.
        """
        ids = set()
        if not self.dpath_audio.exists():
            return ids
        for fpath in self.dpath_audio.rglob("*.json"):
            try:
                meta = self.fs.read_json(fpath)
            except Exception:
                continue
            tid = meta.get("thread_id") if isinstance(meta, dict) else None
            if isinstance(tid, str):
                ids.add(tid)
        return ids

    def _asset_thread_ids(self):
        """Thread ids that have an asset in the asset store.

        Scans the asset info files under dpath_assets; each carries
        the thread_id it was built for. All three projects write
        asset_info.json now; quote_info.json is the old Earnings
        name, still scanned so existing Earnings assets resolve.
        Returns a set (empty if the asset store does not exist yet).
        A single unreadable file is skipped, never fatal. Only NEW
        assets carry thread_id (the fix went in 2026-11-14); an
        older asset file without one is invisible here, so its
        thread still reads as audio_generated.
        """
        ids = set()
        if not self.dpath_assets.exists():
            return ids
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in self.dpath_assets.rglob(name):
                try:
                    info = self.fs.read_json(fpath)
                except Exception:
                    continue
                tid = info.get("thread_id") if isinstance(info, dict) else None
                if isinstance(tid, str):
                    ids.add(tid)
        return ids

    def _latest_asset_mtimes(self):
        """Latest asset creation time per thread id, as epoch seconds.

        From the asset info files' mtimes (asset_info.json, plus the old Earnings
        quote_info.json — the same files _asset_thread_ids scans). The latest mtime
        per thread is the latest render: a re-render into a new folder supersedes the
        old one, and an orphaned folder never counts. Returns {} if the asset store
        does not exist yet. A single unreadable file or failed stat is skipped, never
        fatal.
        """
        mtimes = {}
        if not self.dpath_assets.exists():
            return mtimes
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in self.dpath_assets.rglob(name):
                try:
                    info = self.fs.read_json(fpath)
                    mtime = fpath.stat().st_mtime
                except Exception:
                    continue
                tid = info.get("thread_id") if isinstance(info, dict) else None
                if not isinstance(tid, str):
                    continue
                if tid not in mtimes or mtime > mtimes[tid]:
                    mtimes[tid] = mtime
        return mtimes

    def get_latest_asset_folder(self, thread_id):
        """The folder holding a thread's latest rendered asset,
        or None. Latest by asset info file mtime — a re-render
        into a new folder supersedes the old one. Only assets
        written after 2026-11-14 carry thread_id, so an older
        asset is invisible here."""
        if not self.dpath_assets.exists():
            return None
        latest = None
        latest_mtime = None
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in self.dpath_assets.rglob(name):
                try:
                    info = self.fs.read_json(fpath)
                    mtime = fpath.stat().st_mtime
                except Exception:
                    continue
                if not isinstance(info, dict):
                    continue
                if info.get("thread_id") != thread_id:
                    continue
                if latest_mtime is None or mtime > latest_mtime:
                    latest_mtime = mtime
                    latest = fpath.parent
        return latest

    def get_asset_caption(self, folder):
        """A rendered asset's caption lines: [event_desc,
        clip_desc].

        Read from the asset's asset_info.json, falling back to
        asset_config.json (a prepared folder that was rendered
        keeps both; a direct make_asset folder has only the info
        file). Only present, non-empty strings print — an engine
        whose schema has no event_desc (Earnings) gives just
        the clip line, and an asset with neither gives []. A
        missing or unreadable folder is [] too, never fatal:
        the agenda is a listing, and a missing caption must not
        break it."""
        if not folder:
            return []
        folder = Path(folder)
        for name in ("asset_info.json", "asset_config.json"):
            try:
                info = self.fs.read_json(folder / name)
            except Exception:
                continue
            if not isinstance(info, dict):
                continue
            lines = []
            for key in ("event_desc", "clip_desc"):
                value = info.get(key)
                if isinstance(value, str) and value.strip():
                    lines.append(value)
            return lines
        return []

    def _prepared_folders(self):
        """Latest prepared folder per thread id: {thread_id: (asset_id, folder)}.

        A prepared folder holds asset_config.json (written by the
        prepare step) but no rendered asset yet — no asset_info.json
        (or old Earnings quote_info.json) for that asset_id. The
        latest prepared folder per thread wins by the config file's
        mtime; a re-prepare into a new folder supersedes the old
        one. Returns {} if the asset store does not exist yet. A
        single unreadable file or failed stat is skipped, never
        fatal. Only the folder matters here — the sweep reads the
        stored config from it and renders.
        """
        if not self.dpath_assets.exists():
            return {}
        rendered = set()
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in self.dpath_assets.rglob(name):
                try:
                    info = self.fs.read_json(fpath)
                except Exception:
                    continue
                aid = info.get("asset_id") if isinstance(info, dict) else None
                if isinstance(aid, str):
                    rendered.add(aid)
        prepared = {}
        for fpath in self.dpath_assets.rglob("asset_config.json"):
            try:
                config = self.fs.read_json(fpath)
                mtime = fpath.stat().st_mtime
            except Exception:
                continue
            if not isinstance(config, dict):
                continue
            tid = config.get("thread_id")
            aid = config.get("asset_id")
            if not isinstance(tid, str) or not isinstance(aid, str):
                continue
            if aid in rendered:
                continue
            if tid not in prepared or mtime > prepared[tid][2]:
                prepared[tid] = (aid, fpath.parent, mtime)
        return {tid: (aid, folder) for tid, (aid, folder, _) in prepared.items()}

    def get_last_sweep_report(self):
        """The latest sweep report for this disc, or None.

        Sweep reports live in <dpath_assets.parent>/sweep_reports/
        <date>.json, one per UTC date, written by sweep_disc on a
        real run (a dry run writes nothing). The latest file wins
        by name — the ISO date sorts lexicographically. An
        unreadable or non-dict file is skipped, never fatal.
        Returns None when the sweep has not run for this disc yet.
        """
        reports_dir = self.dpath_assets.parent / "sweep_reports"
        if not reports_dir.exists():
            return None
        for fpath in sorted(reports_dir.glob("*.json"), reverse=True):
            try:
                report = self.fs.read_json(fpath)
            except Exception:
                continue
            if isinstance(report, dict):
                return report
        return None

    def _modified_thread_ids(self):
        """Thread ids with a modification recorded in edits.json.

        modify_thread records the edit here and does not log a
        modify evaluation event, so the modified flag is derived
        from this file, not from the evaluation log. Returns a set
        (empty if no edits file exists yet).
        """
        try:
            edits = self.fs.read_json(self.fpath_threads_edits)
        except FileNotFoundError:
            return set()
        return {
            e.get("id") for e in edits
            if isinstance(e, dict) and isinstance(e.get("id"), str)
        }

    def _modified_times(self):
        """Last-modification time per modified thread id.

        From edits.json's modified_at (ISO UTC, stamped by
        modify_thread on each persisted edit). An entry written
        before the stamp exists maps to None and sorts last.
        Returns a dict (empty if no edits file exists yet).
        """
        try:
            edits = self.fs.read_json(self.fpath_threads_edits)
        except FileNotFoundError:
            return {}
        return {
            e.get("id"): e.get("modified_at")
            for e in edits
            if isinstance(e, dict) and isinstance(e.get("id"), str)
        }

    def _stage_inputs(self):
        """One read of everything stage derivation needs.

        Returns (actions_by_thread, audio_ids, asset_ids,
        modified_ids): actions_by_thread maps each thread id to the
        set of evaluation actions logged for it; audio_ids /
        asset_ids are the thread ids with a clip / an asset;
        modified_ids are the thread ids with an entry in edits.json.
        The slice methods call this once and share the lookups
        instead of re-reading the stores per thread.
        """
        actions_by_thread = {}
        for e in self.get_evaluations():
            actions_by_thread.setdefault(e["thread_id"], set()).add(e["action"])
        return (
            actions_by_thread,
            self._audio_thread_ids(),
            self._asset_thread_ids(),
            self._modified_thread_ids(),
        )

    def _stage_of(self, thread_id, actions_by_thread, audio_ids, asset_ids):
        """Stage for one thread id from precomputed lookups.

        Thread state is derived, never a stored field. Precedence:
        rejected > asset_generated > audio_generated > deferred >
        viewed > unreviewed. A deferred thread that later gets
        audio is audio_generated, not deferred; a rejected thread
        stays rejected whatever else happened.
        """
        actions = actions_by_thread.get(thread_id, set())
        if "reject" in actions:
            return "rejected"
        if thread_id in asset_ids:
            return "asset_generated"
        if thread_id in audio_ids:
            return "audio_generated"
        if "defer" in actions:
            return "deferred"
        if "view" in actions:
            return "viewed"
        return "unreviewed"

    def thread_stage(self, thread):
        """The pipeline stage of one thread, derived from events + stores.

        thread is a thread dict or a thread id. Returns one of
        rejected, asset_generated, audio_generated, deferred,
        viewed, unreviewed. Precedence: rejected > asset_generated
        > audio_generated > deferred > viewed > unreviewed.
        """
        thread_id = thread["id"] if isinstance(thread, dict) else thread
        actions_by_thread, audio_ids, asset_ids, _ = self._stage_inputs()
        return self._stage_of(thread_id, actions_by_thread, audio_ids, asset_ids)

    def is_modified(self, thread_id):
        """Whether a thread has a modification recorded in edits.json.

        Modify marks a thread as pursued: it keeps its stage (it is
        still viewed / unreviewed until it gains audio or an asset),
        but it leaves the review queue — a thread in review is acted
        on by modifying, deferring, or rejecting it, and a modified
        thread belongs in the audio slice, not review. modify_thread
        records the edit in edits.json and does not log a modify
        evaluation event.
        """
        return thread_id in self._modified_thread_ids()

    def _overlap_loser(self, a, b, progress=None):
        """The thread to retire when a and b overlap.

        Retire the one that has gone less far in the pipeline: a
        thread with downstream work (an audio clip, which an asset
        implies) is kept over one without, and a reviewed thread is
        kept over an unreviewed one. Progress rank: 2 = has audio,
        1 = reviewed (a view or modify event), 0 = unreviewed. When
        progress ties, the higher-scored thread is kept (a missing
        score sorts lowest). When score ties, the thread that starts
        earliest is kept — its smallest dialogue id is the smallest —
        because it has more context and can be expanded out. Final
        tie → larger id (deterministic).
        """
        progress = progress or {}
        a_prog = progress.get(a.get("id"), 0)
        b_prog = progress.get(b.get("id"), 0)
        if a_prog != b_prog:
            return a if a_prog < b_prog else b
        a_score = a.get("score")
        b_score = b.get("score")
        a_score = a_score if isinstance(a_score, (int, float)) else float("-inf")
        b_score = b_score if isinstance(b_score, (int, float)) else float("-inf")
        if a_score != b_score:
            return a if a_score < b_score else b
        a_min = min((r["id"] for r in a.get("dialogue", [])), default=float("inf"))
        b_min = min((r["id"] for r in b.get("dialogue", [])), default=float("inf"))
        if a_min != b_min:
            return a if a_min > b_min else b
        return a if a.get("id", "") > b.get("id", "") else b

    def enforce_thread_consistency(self, dry_run=True):
        """Check the thread population and retire violators.

        Two invariants, applied in order:
        1. Rejected ⇒ inactive. A thread with a reject event must
           have active=False; one still active is set inactive. No
           new event — the reject event already exists.
        2. No overlapping active threads. No two active threads in
           the same transcript may share a dialogue turn id. When
           they do, one is retired (see _overlap_loser): the one
           that has gone less far, then the lower-scored one, then
           the one that starts later. Retirement logs a reject
           event with reason overlaps_pursued and evaluator "system",
           and sets active=False.

        The overlap pass repeats until clean: retiring one thread can
        expose another overlap. Pairs are considered in id order so
        the result is deterministic. dry_run defaults to True, so a
        bare call only reports what would be fixed; pass
        dry_run=False to actually retire threads. Returns a report
        dict: {"checked", "deactivated", "retired", "dry_run"} —
        retired is a list of {"thread_id", "reason", "overlaps"}
        entries.
        """
        threads = self.thread_store.get_threads(sort_by=None)
        report = {
            "checked": len(threads),
            "deactivated": [],
            "retired": [],
            "dry_run": dry_run,
        }

        # Evaluation events, read once: rejected ids drive check 1,
        # view/modify events feed the progress rank in check 2.
        all_events = self.get_evaluations()
        rejected_ids = {
            e["thread_id"] for e in all_events
            if e.get("action") == "reject"
        }
        reviewed_ids = {
            e["thread_id"] for e in all_events
            if e.get("action") in ("view", "modify")
        }

        # 1. Rejected ⇒ inactive.
        to_deactivate = sorted(
            t.get("id") for t in threads
            if t.get("id") in rejected_ids and t.get("active", True)
        )
        if to_deactivate:
            report["deactivated"] = to_deactivate
            if not dry_run:
                self._set_threads_inactive(to_deactivate)
            by_id = {t.get("id"): t for t in threads}
            for tid in to_deactivate:
                if tid in by_id:
                    by_id[tid]["active"] = False

        # 2. No overlapping active threads (same transcript).
        # Progress ranks, for the tiebreaker: a thread that has gone
        # further (an audio clip — which an asset implies — or a
        # review) is kept over one that has not.
        audio_ids = self._audio_thread_ids()
        progress = {}
        for t in threads:
            tid = t.get("id")
            if tid in audio_ids:
                progress[tid] = 2
            elif tid in reviewed_ids:
                progress[tid] = 1
            else:
                progress[tid] = 0
        id_sets = {
            t.get("id"): {r["id"] for r in t.get("dialogue", [])}
            for t in threads
        }
        while True:
            active = [t for t in threads if t.get("active", True)]
            active.sort(key=lambda t: t.get("id", ""))
            pair = None
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    a, b = active[i], active[j]
                    if a.get("transcript_id") != b.get("transcript_id"):
                        continue
                    if id_sets.get(a.get("id"), set()) & id_sets.get(b.get("id"), set()):
                        pair = (a, b)
                        break
                if pair is not None:
                    break
            if pair is None:
                break
            a, b = pair
            loser = self._overlap_loser(a, b, progress=progress)
            winner = b if loser is a else a
            report["retired"].append({
                "thread_id": loser.get("id"),
                "reason": "overlaps_pursued",
                "overlaps": winner.get("id"),
            })
            if not dry_run:
                self.reject_threads(
                    [loser], reason="overlaps_pursued",
                    evaluator="system",
                )
            # Keep the in-memory population in sync so the loop can
            # terminate. In dry_run this only simulates the fix — the
            # store is untouched.
            loser["active"] = False

        print(
            f"consistency: {report['checked']} threads checked, "
            f"{len(report['deactivated'])} rejected-but-active deactivated, "
            f"{len(report['retired'])} overlapping retired"
            + (" (dry run — nothing changed)" if dry_run else "")
        )
        return report

    def get_evaluations(self, thread_id=None, action=None, reason=None,
                        start_date=None, end_date=None):
        """Read evaluation events, optionally filtered.

        Reads the daily files under {dpath_threads}/evaluations/ — all
        of them, or only those in [start_date, end_date] when given
        ("YYYY-MM-DD" strings or dates). Filters by thread_id, action
        and reason. Returns events sorted by timestamp.
        """
        if not self.dpath_evaluations.exists():
            return []
        start = start_date.isoformat() if hasattr(start_date, "isoformat") else start_date
        end = end_date.isoformat() if hasattr(end_date, "isoformat") else end_date
        events = []
        for fpath in sorted(self.dpath_evaluations.glob("*.json")):
            day = fpath.stem
            if start is not None and day < start:
                continue
            if end is not None and day > end:
                continue
            events.extend(self.fs.read_json(fpath))
        if thread_id is not None:
            events = [e for e in events if e.get("thread_id") == thread_id]
        if action is not None:
            events = [e for e in events if e.get("action") == action]
        if reason is not None:
            events = [e for e in events if e.get("reason") == reason]
        events.sort(key=lambda e: e.get("timestamp", ""))
        return events

    def review_threads(self, limit=20, sort_by="score", evaluator=None, log_views=True, **filter):
        """Review a slice of threads, with views logged.

        Stage-aware: only threads whose stage is unreviewed or
        viewed. A rejected thread is inactive (rejection sets
        active=False), so the active filter is the whole exclusion
        for rejections; deferred threads are excluded by stage
        (defer removes a thread from review until it is pursued or
        revisited from the deferred list); threads with audio or an
        asset are past review and excluded by stage. Modified
        threads are excluded too — a thread in review is acted on
        by modifying, deferring, or rejecting it, and a modified
        thread is pursued: it belongs in the audio slice, not
        review. Sorted by sort_by (highest score / most recent
        first) and limited to N. Logs one view event per thread in
        the slice, all sharing one batch_id, in a single write,
        and returns the threads. View logging lives here, not in
        get_threads (which non-human callers use too).
        log_views=False returns the same slice without logging
        view events — for non-human callers that read the slice
        without a user viewing the threads (the digest, the app's
        queue listing). A thread whose view is not logged is not
        treated as viewed: stage is derived from events, so it
        stays in the review slice.
        """
        merged = dict(filter or {})
        # active defaults to True when the field is missing
        merged.setdefault("active", lambda v: v is True or v is None)
        threads = self.thread_store.get_threads(
            filter=merged, sort_by=sort_by, reverse=True,
        )
        actions_by_thread, audio_ids, asset_ids, modified_ids = self._stage_inputs()
        threads = [
            t for t in threads
            if self._stage_of(t.get("id"), actions_by_thread, audio_ids, asset_ids)
            in ("unreviewed", "viewed")
            and t.get("id") not in modified_ids
        ]
        sliced = threads[:limit]
        if log_views and sliced:
            batch_id = uuid.uuid4().hex
            events = [
                self._build_evaluation_event(
                    t, "view", batch_id=batch_id, evaluator=evaluator,
                )
                for t in sliced
            ]
            self._append_evaluation_events(events)
        return sliced

    def get_deferred_threads(self, limit=20, sort_by="score"):
        """Threads deferred from review, for revisiting.

        Stage-aware: only threads whose stage is still deferred.
        A deferred thread stays active — defer is not a rejection,
        and the thread may still become an asset — so this list is
        derived from the defer events, not the active flag. Once a
        deferred thread gains audio or an asset it has been pursued
        and leaves this list (its stage is audio_generated or
        asset_generated, not deferred). Returns active deferred
        threads, sorted by sort_by (highest score first) and
        limited to N. Does not log views.
        """
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by=sort_by, reverse=True,
        )
        actions_by_thread, audio_ids, asset_ids, _ = self._stage_inputs()
        deferred = [
            t for t in threads
            if self._stage_of(t.get("id"), actions_by_thread, audio_ids, asset_ids)
            == "deferred"
        ]
        return deferred[:limit]

    def get_audio_threads(self, limit=20, sort_by="score"):
        """Threads ready for audio generation, for the audio slice.

        A thread is ready when it has been reviewed (viewed) or
        pursued (modified) and has no audio or asset yet, and is
        not rejected or deferred. Deferred threads are not in this
        slice — they live in the deferred list until revisited, and
        a revisited deferred thread gets audio directly. Sorted by
        sort_by (highest score first) and limited to N. Does not
        log views.
        """
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by=sort_by, reverse=True,
        )
        actions_by_thread, audio_ids, asset_ids, modified_ids = self._stage_inputs()
        ready = []
        for t in threads:
            tid = t.get("id")
            stage = self._stage_of(tid, actions_by_thread, audio_ids, asset_ids)
            if stage == "viewed" or (stage == "unreviewed" and tid in modified_ids):
                ready.append(t)
        return ready[:limit]

    def get_asset_threads(self, limit=20, sort_by="score"):
        """Threads ready for asset generation, for the asset slice.

        A thread is ready when it has audio and no asset yet —
        and no prepared folder: a prepared thread is already
        queued for the sweep (its prompting is done) and lives
        in the prepared slice, so listing it here would ask the
        human to prompt it all over again. Sorted by sort_by
        (highest score first) and limited to N. Does not log views.
        """
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by=sort_by, reverse=True,
        )
        actions_by_thread, audio_ids, asset_ids, _ = self._stage_inputs()
        prepared = self._prepared_folders()
        ready = [
            t for t in threads
            if self._stage_of(t.get("id"), actions_by_thread, audio_ids, asset_ids)
            == "audio_generated"
            and t.get("id") not in prepared
        ]
        return ready[:limit]

    def get_postable_threads(self, limit=20):
        """Threads with a rendered asset, ready to post, for the
        agenda's schedule section.

        A thread is postable when its stage is asset_generated —
        it has an asset_info.json (or old Earnings
        quote_info.json). Live, not from a sweep report: an asset
        stays postable until it is re-made or the thread is
        rejected, whichever sweep made it and whenever. Newest
        first, by the latest asset's render date — the agenda
        runs often, so the freshest assets surface first
        (oldest-first would hide what was just created).
        Limited to N. Does not log views.
        """
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by="score", reverse=True,
        )
        actions_by_thread, audio_ids, asset_ids, _ = self._stage_inputs()
        ready = [
            t for t in threads
            if self._stage_of(t.get("id"), actions_by_thread, audio_ids, asset_ids)
            == "asset_generated"
        ]
        mtimes = self._latest_asset_mtimes()
        # Newest first; the sort is stable, so threads whose
        # assets share a render date keep score order. A
        # postable thread always has an asset file, so a missing
        # mtime (0) only ever sorts last, never first.
        ready.sort(key=lambda t: mtimes.get(t.get("id"), 0), reverse=True)
        return ready[:limit]

    def get_prepared_threads(self, limit=20, sort_by="score"):
        """Threads with a prepared asset folder and no asset yet, for the prepared slice.

        A thread is prepared when its latest prepared folder
        (asset_config.json, written by the prepare step) has no
        rendered asset for that asset_id. The folder is the
        sweep's gen-asset queue: the sweep renders the stored
        config from it. A thread prepared twice with different
        values has only its latest folder here; a re-prepare
        with unchanged values lands in the same folder as the
        rendered asset, so it is not queued again. Active only.
        Sorted by sort_by (highest score first) and limited to N.
        Does not log views.
        """
        prepared = self._prepared_folders()
        if not prepared:
            return []
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by=sort_by, reverse=True,
        )
        return [t for t in threads if t.get("id") in prepared][:limit]

    def _modified_ready(self):
        """Modified threads that need (re)generating work, with the
        reason each is owed work: [(thread, reason)].

        A thread is in when it has a modification recorded in
        edits.json AND either it has no audio clip (first audio,
        or the clips were deleted by a dialogue/quote edit) —
        "edited, no audio yet" — or its latest asset predates its
        last modification (the asset is stale — the render
        happened before the edit) — "edited after the asset was
        made". A modify from before the asset was made is already
        in the asset, so it stays out; a modified audio-only
        thread with no asset stays out too — its clips are good
        and make_asset is the next step, offered from
        audio_generated. Active only — a rejected thread is
        inactive and stays out. Deferred threads are NOT
        excluded: a deferred modified thread is still a candidate
        to build from.
        The asset time is the latest asset_info.json mtime (a
        re-render into a new folder supersedes the old one; an
        orphaned folder never counts). An edit with no stamp
        cannot prove it is newer, so it only gets in through the
        no-audio side. Unsorted — the callers sort. Does not log
        views.
        """
        threads = self.thread_store.get_threads(
            filter={"active": lambda v: v is True or v is None},
            sort_by="score", reverse=True,
        )
        times = self._modified_times()
        _, audio_ids, _, _ = self._stage_inputs()
        asset_mtimes = self._latest_asset_mtimes()

        def _modified_epoch(iso):
            if not isinstance(iso, str):
                return None
            try:
                parsed = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            except ValueError:
                return None
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()

        ready = []
        for t in threads:
            tid = t.get("id")
            if tid not in times:
                continue
            if tid not in audio_ids:
                ready.append((t, "edited, no audio yet"))
                continue
            mtime = asset_mtimes.get(tid)
            if mtime is None:
                continue
            epoch = _modified_epoch(times.get(tid))
            if epoch is not None and epoch > mtime:
                ready.append((t, "edited after the asset was made"))
        return ready

    def get_modified_threads(self, limit=20, sort_by="modified"):
        """Modified threads that need (re)generating work, for choosing one to work from.

        The derivation lives in _modified_ready; this is the
        slice over it. Sorted by sort_by: "modified" (the
        edits.json modified_at, most recent first; entries
        without a stamp sort last) or "score" (highest first).
        Does not log views.
        """
        if sort_by not in ("modified", "score"):
            raise ValueError(
                f"unknown sort_by: {sort_by!r} "
                "(expected 'modified' or 'score')"
            )
        ready = self._modified_ready()
        if sort_by == "modified":
            times = self._modified_times()
            ready.sort(
                key=lambda pair: (
                    times.get(pair[0].get("id")) or "",
                    pair[0].get("id") or ""),
                reverse=True,
            )
        else:
            def _score_key(pair):
                score = pair[0].get("score")
                return score if isinstance(score, (int, float)) else float("-inf")
            ready.sort(
                key=lambda pair: (_score_key(pair), pair[0].get("id") or ""),
                reverse=True,
            )
        return [t for t, _ in ready][:limit]

    def get_remake_threads(self, limit=20):
        """The re-make list with the reason each thread is owed
        work: [{"thread": thread, "reason": str}] — the agenda's
        re-make section. Same derivation as
        get_modified_threads (see _modified_ready); sorted by
        modification time, most recent first, entries without a
        stamp last. Does not log views.
        """
        ready = self._modified_ready()
        times = self._modified_times()
        ready.sort(
            key=lambda pair: (
                times.get(pair[0].get("id")) or "",
                pair[0].get("id") or ""),
            reverse=True,
        )
        return [{"thread": t, "reason": r}
                for t, r in ready][:limit]

    def _asset_infos_by_thread(self):
        """Asset info records grouped by thread id.

        Scans asset_info.json under dpath_assets only — quote_info.json
        (the old Earnings name) is deliberately not read. Returns
        {thread_id: [asset, ...]} where each asset is
        {asset_id, title, folder, fpath_asset, fpath_slide_png}.
        A single unreadable file is skipped, never fatal. Only new
        assets carry thread_id; older ones without it are invisible.
        """
        infos = {}
        if not self.dpath_assets.exists():
            return infos
        for fpath in self.dpath_assets.rglob("asset_info.json"):
            try:
                info = self.fs.read_json(fpath)
            except Exception:
                continue
            if not isinstance(info, dict):
                continue
            tid = info.get("thread_id")
            if not isinstance(tid, str):
                continue
            infos.setdefault(tid, []).append({
                "asset_id": info.get("asset_id"),
                "title": info.get("title"),
                "folder": str(fpath.parent),
                "fpath_asset": info.get("fpath_asset"),
                "fpath_slide_png": info.get("fpath_slide_png"),
            })
        return infos

    def _consumed_event_ids(self):
        """Event ids already acted on: the originating notes of every
        implemented proposal. A rejection event that motivated a
        dictionary change is consumed — the loop has addressed it,
        so it leaves the rejection review unless include_consumed.
        Proposed and rejected proposals consume nothing."""
        consumed = set()
        for proposal in self.list_proposals(status="implemented"):
            for note in proposal.get("originating_notes") or []:
                event_id = note.get("event_id")
                if event_id:
                    consumed.add(event_id)
        return consumed

    def _proposal_thread_ids(self):
        """Thread ids referenced by any proposal's originating notes.
        A proposal's notes are the evidence that motivated a
        dictionary change; deleting the thread leaves the proposal
        referencing nothing. Used by aggressive_rescore to keep
        proposal evidence intact. All statuses — even a rejected
        proposal's notes are evidence of why it was considered."""
        ids = set()
        for proposal in self.list_proposals():
            for note in proposal.get("originating_notes") or []:
                tid = note.get("thread_id")
                if tid:
                    ids.add(tid)
        return ids

    def _human_rejected_thread_ids(self):
        """Thread ids with at least one HUMAN rejection — a reject
        event whose reason is not a universal/system reason. A
        quality reason (flat, too_technical, ...) or a note with no
        reason is a human judgment; overlaps_pursued is the system
        retiring a thread for overlap, not human intervention. A
        thread the system retired is not kept for being rejected —
        only a thread a human rejected is. Used by aggressive_rescore."""
        ids = set()
        for e in self.get_evaluations(action="reject"):
            if e.get("reason") not in self.UNIVERSAL_EVALUATION_REASONS:
                ids.add(e["thread_id"])
        return ids

    def _recently_viewed_thread_ids(self, days):
        """Thread ids viewed within the last `days` days — a view
        event whose timestamp is at or after now minus days. A
        viewed thread is one a human has started on; the drop
        keeps it so a batch left half-finished is not wiped
        overnight. days <= 0 means none (the keep is off). An
        unreadable timestamp is skipped, never fatal."""
        if days <= 0:
            return set()
        cutoff = datetime.now(timezone.utc).timestamp() - days * 86400
        ids = set()
        for e in self.get_evaluations(action="view"):
            stamp = e.get("timestamp")
            if not isinstance(stamp, str):
                continue
            try:
                parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            if parsed.timestamp() >= cutoff:
                ids.add(e["thread_id"])
        return ids

    def review_evaluations(self, kind, limit=20, sort_by="score",
                           transcript_id=None, start_date=None,
                           end_date=None, include_dialogue=False,
                           include_system=False, include_consumed=False):
        """Review past decisions: rejections, or threads that became assets.

        kind="rejected": one entry per rejected thread, using its latest
        reject event — thread id, transcript id, thread_title, quote,
        score (the snapshot from the event, so it survives a missing
        thread), reason, reason_description, note, timestamp, evaluator,
        batch_id, event_id, thread_missing. A thread missing from the
        store still shows up; that is the point — the event holds the
        decision. event_id links the entry back to its originating
        event, so a proposal can cite the notes it came from.
        kind="assets": one entry per thread with at least one asset —
        thread id, transcript id, thread_title, quote, score (live,
        from the thread), timestamp (the thread's most recent evaluation
        event, or None — asset_info.json carries no timestamp, so there
        is no asset time), assets (list of {asset_id, title, folder,
        fpath_asset, fpath_slide_png}), asset_count. A thread missing
        from the store is skipped: without the thread there is nothing
        useful to review. Read-only: logs no view events.
        sort_by="score" (highest first, unscored / missing lowest) or
        "timestamp" (most recent first). For rejections the timestamp is
        the reject event's; for assets it is the thread's most recent
        evaluation event, and a thread with no events sorts last.
        transcript_id filters both kinds. start_date / end_date
        ("YYYY-MM-DD") filter rejections by event day; for assets they
        raise ValueError rather than being silently ignored.
        include_dialogue=True adds the thread's dialogue to each entry.
        include_system=True also counts the universal background
        reason overlaps_pursued (applied automatically when a
        pursued thread absorbs another's turns): a rejected thread
        whose only rejection is an overlap appears in the review,
        and an asset thread's timestamp may be its overlap event.
        By default those events are excluded — they are not human
        decisions.
        Rejections already acted on are excluded too: an event that
        is an originating note of an implemented proposal is
        consumed — the dictionary change it motivated has landed,
        so it leaves the review. include_consumed=True brings those
        events back. Filtered before picking the latest event, so a
        thread with a consumed latest rejection and an earlier
        unconsumed one still shows the earlier one.
        """
        if kind not in ("rejected", "assets"):
            raise ValueError(
                f"unknown review kind: {kind!r} (expected 'rejected' or 'assets')"
            )
        if sort_by not in ("score", "timestamp"):
            raise ValueError(
                f"unknown sort_by: {sort_by!r} (expected 'score' or 'timestamp')"
            )
        if kind == "assets" and (start_date is not None or end_date is not None):
            raise ValueError(
                "start_date / end_date do not apply to kind='assets': "
                "asset_info.json carries no timestamp"
            )

        if kind == "rejected":
            events = self.get_evaluations(
                action="reject", start_date=start_date, end_date=end_date,
            )
            if not include_system:
                # overlaps_pursued is the universal background reason,
                # applied automatically when a pursued thread absorbs
                # another thread's turns (reject_overlapping_threads /
                # enforce_thread_consistency) — not a human decision,
                # so it is not part of the rejection review unless
                # asked for. Filtered before picking the latest event,
                # so a thread with both a human rejection and a later
                # overlap still shows its human rejection.
                events = [e for e in events
                          if e.get("reason") != "overlaps_pursued"]
            if not include_consumed:
                # A rejection event that motivated an implemented
                # proposal has been addressed — it leaves the review
                # unless asked for. Filtered before picking the
                # latest event, so a thread with a consumed latest
                # rejection and an earlier unconsumed one still shows
                # the earlier one.
                consumed = self._consumed_event_ids()
                events = [e for e in events
                          if e.get("event_id") not in consumed]
            if transcript_id is not None:
                events = [e for e in events
                          if e.get("transcript_id") == transcript_id]
            # Latest reject per thread wins (events arrive sorted by
            # timestamp, so a later event overwrites an earlier one).
            latest = {}
            for e in events:
                latest[e["thread_id"]] = e
            entries = []
            for tid, e in latest.items():
                thread = self.thread_store.get_thread(tid)
                reason = e.get("reason")
                entry = {
                    "event_id": e.get("event_id"),
                    "thread_id": tid,
                    "transcript_id": e.get("transcript_id"),
                    "thread_title": thread.get("thread_title") if thread else None,
                    "quote": thread.get("quote") if thread else None,
                    "score": e.get("score"),
                    "reason": reason,
                    "reason_description": (
                        (self.EVALUATION_REASONS.get(reason)
                         or self.UNIVERSAL_EVALUATION_REASONS.get(reason)
                         or {}).get("description")
                        if reason else None
                    ),
                    "note": e.get("note"),
                    "timestamp": e.get("timestamp"),
                    "evaluator": e.get("evaluator"),
                    "batch_id": e.get("batch_id"),
                    "thread_missing": thread is None,
                }
                if include_dialogue and thread:
                    entry["dialogue"] = thread.get("dialogue")
                entries.append(entry)
        else:
            # No asset timestamp exists (asset_info.json carries none), so
            # the timestamp is the thread's most recent evaluation event
            # (usually its last review). Threads with no events sort last.
            # The background overlap reason is excluded here too, unless
            # include_system — a retirement is not the thread being
            # evaluated, so it should not drive the timestamp.
            latest_ts = {}
            for e in self.get_evaluations():
                if not include_system and e.get("reason") == "overlaps_pursued":
                    continue
                tid = e.get("thread_id")
                ts = e.get("timestamp") or ""
                if ts > latest_ts.get(tid, ""):
                    latest_ts[tid] = ts
            infos_by_thread = self._asset_infos_by_thread()
            entries = []
            for tid, assets in infos_by_thread.items():
                thread = self.thread_store.get_thread(tid)
                if thread is None:
                    continue
                if transcript_id is not None and thread.get("transcript_id") != transcript_id:
                    continue
                entry = {
                    "thread_id": tid,
                    "transcript_id": thread.get("transcript_id"),
                    "thread_title": thread.get("thread_title"),
                    "quote": thread.get("quote"),
                    "score": thread.get("score"),
                    "timestamp": latest_ts.get(tid) or None,
                    "assets": assets,
                    "asset_count": len(assets),
                }
                if include_dialogue:
                    entry["dialogue"] = thread.get("dialogue")
                entries.append(entry)

        if sort_by == "score":
            def _score_key(entry):
                score = entry.get("score")
                return score if isinstance(score, (int, float)) else float("-inf")
            entries.sort(key=_score_key, reverse=True)
        else:
            entries.sort(key=lambda e: e.get("timestamp") or "", reverse=True)
        return entries[:limit]

    def get_recent_rejections(self, limit=20):
        """The most recent rejections, newest first. One entry per
        rejected thread (its latest reject event) — the same entries
        as the rejection review, but in time order instead of
        grouped by reason. Thin wrapper over
        review_evaluations("rejected", sort_by="timestamp")."""
        return self.review_evaluations(
            "rejected", limit=limit, sort_by="timestamp")

    def review_rejections(self, **kwargs):
        """Review rejected threads, grouped by reason.

        Thin wrapper over review_evaluations("rejected"): same
        entries, grouped by reason into a RejectionReview — largest
        group first, note-only rejections in their own group. The
        review renders as readable text and behaves like the flat
        entry list for code (len(), iteration, indexing).
        """
        return RejectionReview(self.review_evaluations("rejected", **kwargs))

    def review_assets(self, **kwargs):
        """Review threads that became assets. Thin wrapper over review_evaluations."""
        return self.review_evaluations("assets", **kwargs)

    #
    #
    # characteristics proposals (notes -> characteristics loop, v0)
    #
    # A proposal is a structured diff against the characteristics
    # dictionary the evaluation was built with — never an edited
    # file. Proposals live in {dpath_threads}/proposals/, one JSON
    # file per proposal, sibling to evaluations/ (proposals are not
    # events). The steps, in order: review_rejections (the cluster)
    # -> check_characteristics_change (step 5, the diff — the
    # hypothetical dictionary is rebuilt on demand with
    # apply_characteristics_diff) -> record_proposal (step 6, the
    # record) -> get_diff_impact on the engine (impact analysis) ->
    # implement_proposal / reject_proposal (the decision, manual).
    # Dictionary changes are forward-looking: old threads keep the
    # scores from the version they were judged under. No project
    # key on the record — the proposals folder is already
    # per-project under the project's dpath_threads.

    def _proposal_fpath(self, proposal_id):
        return self.dpath_proposals / f"{proposal_id}.json"

    def _save_proposal(self, record):
        fpath = self._proposal_fpath(record["id"])
        fpath.parent.mkdir(parents=True, exist_ok=True)
        self.fs.write_json(fpath, record)

    def get_proposal(self, proposal_id):
        """Load one proposal by id. Raises FileNotFoundError when unknown."""
        return self.fs.read_json(self._proposal_fpath(proposal_id))

    def list_proposals(self, status=None):
        """All proposals, most recent first; optionally only one status."""
        if not self.dpath_proposals.exists():
            return []
        proposals = [
            self.fs.read_json(fpath)
            for fpath in sorted(self.dpath_proposals.glob("*.json"))
        ]
        if status is not None:
            proposals = [p for p in proposals if p.get("status") == status]
        proposals.sort(key=lambda p: p.get("created") or "", reverse=True)
        return proposals

    def _resolve_originating_events(self, event_ids):
        """The originating notes for a list of event ids — every id
        must exist and be a rejection. Returns (notes, reasons):
        notes [{event_id, thread_id, note}] in event_ids order,
        reasons the distinct reasons cited (None included when a
        note-only event is cited). The caller decides whether the
        reasons must agree (one reason per edit/remove) or may span
        (a create, or a whole file, can be motivated under several
        reasons at once)."""
        events = {e.get("event_id"): e for e in self.get_evaluations()}
        notes = []
        reasons = set()
        for event_id in event_ids:
            event = events.get(event_id)
            if event is None:
                raise ValueError(f"unknown event_id: {event_id!r}")
            if event.get("action") != "reject":
                raise ValueError(
                    f"event {event_id!r} is not a rejection "
                    f"(action {event.get('action')!r})")
            reasons.add(event.get("reason"))
            notes.append({"event_id": event_id,
                          "thread_id": event.get("thread_id"),
                          "note": event.get("note")})
        return notes, reasons

    def record_proposal(self, diff):
        """Step 6 — record a step-5 diff as a proposal.

        diff: the normalized diff from check_characteristics_change
        ({operation, reason, characteristic, characteristics_version,
        event_ids, changes}, plus entry for a create). The event_ids
        are resolved against this evaluation's events: every id must
        exist and every event must be a rejection. For edit and
        remove, all must share the diff's reason. For create, the
        events cannot share the diff's reason (it is new) — and they
        may span several reasons among themselves, since a missing
        dimension can surface under more than one reason; the
        distinct reasons are stored on the record as
        motivating_reasons (a sorted list, empty when the create
        has no events). The originating notes [{event_id,
        thread_id, note}] are kept in event_ids order (note as
        stored, possibly None). An empty event_ids records with
        notes [] — a change with no originating events, visibly
        ungrounded. Returns the record {id, operation,
        characteristics_version, characteristic, reason, changes,
        originating_notes, status: "proposed", created} (plus entry
        and motivating_reasons for a create), saved to
        {dpath_proposals}/<id>.json.
        """
        for key in ("reason", "characteristic", "characteristics_version",
                    "event_ids", "changes"):
            if key not in diff:
                raise ValueError(f"diff needs {key!r}, got {sorted(diff)}")
        operation = diff.get("operation", "edit")
        if operation not in _OPERATIONS:
            raise ValueError(f"unknown operation: {operation!r}")
        if not isinstance(diff["event_ids"], list) or any(
                not isinstance(e, str) or not e for e in diff["event_ids"]):
            raise ValueError("diff event_ids must be a list of non-empty strings")
        if len(set(diff["event_ids"])) != len(diff["event_ids"]):
            raise ValueError("duplicate event_ids in diff")
        if operation == "create":
            if not isinstance(diff.get("entry"), dict):
                raise ValueError("create diff needs an 'entry'")
            if diff["changes"]:
                raise ValueError("create diff must have empty changes")
        else:
            if "entry" in diff:
                raise ValueError(f"operation {operation!r} takes no entry")
            if operation == "edit" and not diff["changes"]:
                raise ValueError("diff needs at least one change")
            if operation == "remove" and diff["changes"]:
                raise ValueError("remove diff must have empty changes")
        notes, reasons = self._resolve_originating_events(
            diff["event_ids"])
        if operation == "create":
            # A create is motivated by a missing dimension, and that
            # dimension can surface under several reasons at once
            # (e.g. flat + hard_to_follow + too_technical all
            # pointing at the same gap) — so the originating events
            # may span reasons. They are stored as the sorted list
            # motivating_reasons (empty when the create is
            # ungrounded, i.e. no events).
            motivating_reasons = sorted(
                r for r in reasons if r is not None)
        else:
            # An edit or remove targets one characteristic, which
            # maps to one reason — so its originating events must
            # all share the diff's reason.
            if len(reasons) > 1:
                raise ValueError(
                    "originating events span several reasons "
                    f"{sorted(r for r in reasons if r is not None)} — "
                    "one reason per proposal")
            if reasons and next(iter(reasons)) != diff["reason"]:
                raise ValueError(
                    f"originating events are reason {next(iter(reasons))!r}, "
                    f"diff is reason {diff['reason']!r}")
            motivating_reasons = None
        record = {
            "id": uuid.uuid4().hex,
            "operation": operation,
            "characteristics_version": diff["characteristics_version"],
            "characteristic": diff["characteristic"],
            "reason": diff["reason"],
            "changes": copy.deepcopy(diff["changes"]),
            "originating_notes": notes,
            "status": "proposed",
            "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        if operation == "create":
            record["entry"] = copy.deepcopy(diff["entry"])
            record["motivating_reasons"] = motivating_reasons
        self._save_proposal(record)
        return record

    def _load_file_draft(self, path):
        """Load a draft characteristics file and derive its diff
        against the live dictionary — the validation propose_file
        and the sweep's dry run share. The strict loader fails
        loud on a malformed file; the draft's version must be the
        live version or one ahead (a draft built from an older
        file is stale, anything further ahead is confused); an
        identical file has nothing to propose. Returns
        (file_version, new_dict, changes)."""
        from file_ops.utils import read_characteristics_markdown
        file_version, new_dict = read_characteristics_markdown(path)
        live_version = self.characteristics_version
        if file_version not in (live_version, live_version + 1):
            raise ValueError(
                f"new file is v{file_version}, live dictionary is "
                f"v{live_version} — the draft must be a rewrite of "
                f"the live file (v{live_version}, or v{live_version + 1} "
                f"anticipating the bump)")
        changes = diff_characteristics_dicts(
            self.characteristics, new_dict)
        if not changes:
            raise ValueError(
                "the new file is identical to the live dictionary — "
                "nothing to propose")
        return file_version, new_dict, changes

    def propose_file(self, path, event_ids=None):
        """Propose a whole new characteristics file, drafted outside
        the step-by-step flow — the LLM's rewrite of the live
        dictionary against the recent rejections. The file is loaded
        through the strict loader (a malformed file fails loud
        here, before anything is recorded), and its version must be
        the live version or one ahead — a draft built from an older
        file is stale, and anything further ahead is confused, so
        both raise. The diff against the live dictionary is derived
        (added / removed / changed characteristics, field by
        field); an identical file raises — there is nothing to
        propose. The record is one proposal (operation "file") whose
        content is the full new dictionary, so impact judges the
        file as a unit and implement writes it as a unit. The
        originating events may span reasons, like a create — a
        rewrite can be motivated under several reasons at once —
        and are stored as motivating_reasons. The record also
        carries source_path — where the draft was proposed from —
        so the sweep can tell a draft it already proposed (or one
        already declined) from a new one, and the agenda can show
        the draft's name. Returns the record
        {id, operation: "file", characteristics_version,
        file_version, source_path, characteristic: None,
        reason: None, changes
        (the derived diff), new_dictionary, originating_notes,
        motivating_reasons, status: "proposed", created}, saved to
        {dpath_proposals}/<id>.json. The dictionary is unchanged
        until the proposal is implemented."""
        event_ids = _validate_event_ids(event_ids)
        file_version, new_dict, changes = self._load_file_draft(path)
        live_version = self.characteristics_version
        notes, reasons = self._resolve_originating_events(event_ids)
        record = {
            "id": uuid.uuid4().hex,
            "operation": "file",
            "characteristics_version": live_version,
            "file_version": file_version,
            "source_path": str(path),
            "characteristic": None,
            "reason": None,
            "changes": changes,
            "new_dictionary": copy.deepcopy(new_dict),
            "originating_notes": notes,
            "motivating_reasons": sorted(
                r for r in reasons if r is not None),
            "status": "proposed",
            "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        self._save_proposal(record)
        return record

    def store_proposal_impact(self, proposal_id, impact):
        """Store a computed DiffImpact on a proposal, so the
        morning agenda can show it without re-judging. The stored
        form is the compact one the session prints — the summary
        counts plus the originating, newly true/false or changed,
        and threshold-crossing entries, dialogue dropped (the
        unchanged entries are a count only: the compact view
        never lists them one by one). The impact must have been
        computed against the proposal's own version — a stale
        impact raises instead of being stored. Re-storing
        replaces a previous impact (a re-run after a failed first
        attempt). The record must still be "proposed": a decided
        proposal's impact is history, not a pending decision.
        Returns the updated record."""
        record = self.get_proposal(proposal_id)
        if record.get("status") != "proposed":
            raise ValueError(
                f"proposal {proposal_id} is already "
                f"{record.get('status')} — its impact is not stored")
        if impact.characteristics_version != record.get(
                "characteristics_version"):
            raise ValueError(
                f"impact was computed against characteristics v"
                f"{impact.characteristics_version}, proposal is v"
                f"{record.get('characteristics_version')} — re-compute "
                f"against the proposal's version")
        record["impact"] = {
            "summary": dict(impact.summary),
            "characteristics_version": impact.characteristics_version,
            "computed_at": datetime.now(timezone.utc).isoformat().replace(
                "+00:00", "Z"),
            "originating": [_compact_impact_entry(e)
                            for e in impact.originating],
            "newly_true": [_compact_impact_entry(e)
                           for e in impact.newly_true],
            "newly_false": [_compact_impact_entry(e)
                            for e in impact.newly_false],
            "changed": [_compact_impact_entry(e)
                        for e in impact.changed],
            "threshold_crossings": [_compact_impact_entry(e)
                                    for e in impact.threshold_crossings],
        }
        self._save_proposal(record)
        return record

    def implement_proposal(self, proposal_id, characteristics_path=None):
        """Decision — implement a proposed characteristics change.

        The decision itself is the user's (this only carries it
        out). characteristics_path is where to write: the file the
        dictionary was loaded from (self.characteristics_path, set
        by the engine) by default — pass a path only to write
        somewhere else (a copy, a test). When neither is set, the
        call raises instead of guessing where the dictionary lives.
        Guards, all loud: the proposal must still be
        "proposed" (deciding twice raises); the live file's version
        must equal the proposal's (a stale diff raises — re-propose
        against the new version); the step-5 check is re-run from
        the record (from its changes for an edit, from its entry
        for a create, from its reason for a remove) and must produce
        the same normalized changes or entry (a file edited by hand
        without a version bump is caught here). Then the live file
        is archived as <stem>.v<version>.md next to it and the new
        dictionary is written with version + 1, preserving the live
        file's header prose (the writer round-trips through the
        loader). The record becomes "implemented" with the new
        version and timestamp. Consequence: the running engine does
        NOT hot-reload — it loaded the dictionary at import time, so
        the new version takes effect on the next import/restart. Old
        threads keep their old scores.
        """
        record = self.get_proposal(proposal_id)
        if record.get("status") != "proposed":
            raise ValueError(
                f"proposal {proposal_id} is already {record.get('status')}")
        if characteristics_path is None:
            characteristics_path = self.characteristics_path
        if characteristics_path is None:
            raise ValueError(
                "no characteristics file known — pass characteristics_path, "
                "or set evaluation.characteristics_path to the file the "
                "dictionary was loaded from")
        from file_ops.utils import (
            read_characteristics_markdown,
            write_characteristics_markdown,
        )
        live_version, live = read_characteristics_markdown(characteristics_path)
        if live_version != record["characteristics_version"]:
            raise ValueError(
                f"stale proposal: built against characteristics v"
                f"{record['characteristics_version']}, live file is "
                f"v{live_version} — re-propose against v{live_version}")
        operation = record.get("operation", "edit")
        if operation == "file":
            # The whole file is the proposal: the stored dictionary
            # is the hypothetical one. The re-check is that the
            # derived diff still matches the record — a hand-edited
            # record is caught here, and a hand-edited live file is
            # caught by the version guard above.
            new_dict = record.get("new_dictionary")
            if not isinstance(new_dict, dict):
                raise ValueError("file proposal needs a 'new_dictionary'")
            if diff_characteristics_dicts(live, new_dict) != record.get("changes"):
                raise ValueError(
                    "file proposal changes no longer match the live "
                    "dictionary — re-propose")
            hypo = new_dict
        else:
            if operation == "edit":
                changes = [{"field": c["field"], "action": c["action"],
                            "value": c["value"]} for c in record["changes"]]
                diff = check_characteristics_change(
                    live, record["reason"], changes, live_version,
                    event_ids=record.get("event_ids") or [],
                    characteristic=record["characteristic"])
                if diff["changes"] != record["changes"]:
                    raise ValueError("proposal changes no longer match the live "
                                     "dictionary — re-propose")
            elif operation == "create":
                diff = check_characteristics_change(
                    live, operation="create",
                    entry={**(record.get("entry") or {}),
                           "name": record["characteristic"]},
                    characteristics_version=live_version,
                    event_ids=record.get("event_ids") or [])
                if diff["entry"] != record.get("entry"):
                    raise ValueError("proposal entry no longer matches the live "
                                     "dictionary — re-propose")
            elif operation == "remove":
                check_characteristics_change(
                    live, record["reason"], None, live_version,
                    operation="remove", event_ids=record.get("event_ids") or [],
                    characteristic=record["characteristic"])
            else:
                raise ValueError(f"unknown operation: {operation!r}")
            hypo = apply_characteristics_diff(live, record)
        fpath = Path(characteristics_path)
        archived = fpath.with_name(f"{fpath.stem}.v{live_version}{fpath.suffix}")
        shutil.copy(fpath, archived)
        header = _extract_header(fpath.read_text(encoding="utf-8"))
        write_characteristics_markdown(fpath, hypo, live_version + 1,
                                       header=header)
        record["status"] = "implemented"
        record["implemented_version"] = live_version + 1
        record["implemented_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self._save_proposal(record)
        return record

    def reject_proposal(self, proposal_id, note):
        """Decision — reject a proposed characteristics change.

        The decision itself is the user's (this only records it).
        The proposal must still be "proposed" (deciding twice
        raises). The note is required — the verdict rationale is the
        point of recording the rejection. The record becomes
        "rejected" with the note and timestamp; no file changes,
        the dictionary is untouched. A rejected proposal stays on
        file as the record that the direction was considered.
        """
        record = self.get_proposal(proposal_id)
        if record.get("status") != "proposed":
            raise ValueError(
                f"proposal {proposal_id} is already {record.get('status')}")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("a rejection needs a short note — the verdict "
                             "rationale is the point of recording it")
        record["status"] = "rejected"
        record["rejected_note"] = note
        record["rejected_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self._save_proposal(record)
        return record
