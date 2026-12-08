"""Thread modification: pure functions for editing a thread dict.

Apply edit transactions (dialogue expand/trim, quote set/clear,
tags/notes add/remove/clear, active set) to a working copy; any rule
violation raises ModifyError and the original is left untouched.
No engine state — operates on plain thread dicts and transcripts.
Stdlib only.
"""

import copy
import difflib
import re

class ModifyError(ValueError):
    pass

# ----------------------------------------------------------------------
# Generic check helpers
# ----------------------------------------------------------------------

def _require(cond, msg):
    if not cond:
        raise ModifyError(msg)


def _require_set(action, field):
    _require(action == "set", f"{field} only supports 'set'")


def _require_str(value, field, min_chars, max_chars):
    _require(isinstance(value, str), f"{field} value must be a single string")
    _require(
        min_chars <= len(value) <= max_chars,
        f"{field} entries must be {min_chars}-{max_chars} chars, got {value!r}",
    )


def _require_bool(value, field):
    _require(isinstance(value, bool), f"{field} must be True or False")


# ----------------------------------------------------------------------
# Quote helpers: fuzzy-restore the verbatim dialogue text
# ----------------------------------------------------------------------

def _norm(text):
    """Lowercase, drop punctuation, collapse whitespace. Comparison only."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def restore_quote(quote, dialogue, threshold=0.8, slack=2):
    """
    Find the verbatim substring of the dialogue that best matches `quote`,
    tolerating small deviations in case, punctuation, and a word or two
    added/dropped. Returns the dialogue's own wording (original case and
    punctuation). Raises ModifyError if nothing clears `threshold`.

    A quote never spans two dialogue records: the fast path, the short-quote
    check, and the window search all operate within a single record, so the
    returned text is always a substring of one record's content.
    """
    _require(isinstance(quote, str) and bool(quote.strip()),
             "quote must be a non-empty string")

    # Fast path: already verbatim somewhere in the dialogue
    for r in dialogue:
        if quote in r["content"]:
            return quote

    target = _norm(quote)
    target_words = target.split()

    # Very short quotes are too ambiguous to fuzz — strict (normalized) check
    if len(target_words) < 3:
        for r in dialogue:
            if target in _norm(r["content"]):
                return quote
        raise ModifyError(f"quote {quote!r} not found in dialogue")

    lo = max(1, len(target_words) - slack)
    hi = len(target_words) + slack

    best_text, best_score = None, 0.0
    for r in dialogue:
        words = r["content"].split()
        for size in range(lo, hi + 1):
            for i in range(0, len(words) - size + 1):
                window_text = " ".join(words[i:i + size])
                score = difflib.SequenceMatcher(
                    None, target, _norm(window_text)
                ).ratio()
                if score > best_score:
                    best_text, best_score = window_text, score

    _require(best_score >= threshold,
             f"no dialogue span matches quote (best score {best_score:.2f} "
             f"< threshold {threshold})")
    return best_text


def _quote_fits(quote, dialogue):
    """True if an already-stored quote still sits inside a single record
    (compared normalized, so case/punctuation drift doesn't matter)."""
    if not quote:
        return True
    target = _norm(quote)
    return any(target in _norm(r["content"]) for r in dialogue)


# ----------------------------------------------------------------------
# Dialogue helper
# ----------------------------------------------------------------------

def _transcript_pos(dialogue, transcript):
    """Map dialogue ids to positions, and each dialogue id to its record's
    position in the full transcript."""
    pos = {r["id"]: n for n, r in enumerate(transcript)}
    ids = [r["id"] for r in dialogue]
    _require(all(i in pos for i in ids), "dialogue ids not found in transcript")
    return pos


# Fraction of a dialogue record's normalized text that must be found, in
# order, inside its transcript record to treat the two as the same record
# (the dialogue version trimmed and/or lightly edited). Deliberately
# stricter than the quote threshold: this decides record identity.
RESTORE_THRESHOLD = 0.9


# A dialogue record with this many words or fewer carries too little text
# evidence for a fuzzy score alone to vouch for it; speaker agreement with
# the transcript record is required as corroboration.
SHORT_RECORD_WORDS = 6


def _word_containment(needle_words, haystack_words):
    """Fraction of the needle's words matched, in order, among the
    haystack's words. A trimmed subset scores 1.0 however short it is;
    edits and reorderings lower the score. Word-level (not char-level) so
    one filler word costs one unit at any record length."""
    if not needle_words:
        return 1.0
    blocks = difflib.SequenceMatcher(None, needle_words, haystack_words,
                                     autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(needle_words)


def _required_containment(n_words):
    """Pass bar for the restore check, by dialogue-record word count.
    Mid-length records get a one-word allowance — a single filler-word
    difference is noise there but would swamp a percentage threshold.
    Very short records must match fully: with two words, allowing one
    miss means passing on half the evidence."""
    if n_words <= 2:
        return 1.0
    if n_words < 10:
        return (n_words - 1) / n_words
    return RESTORE_THRESHOLD


def _restore_boundary(dialogue, transcript, first):
    """
    If the boundary record is its transcript record possibly trimmed or
    lightly edited, restore the full content and return the dialogue; the
    expansion is then consumed. Returns None if the boundary already holds
    its full transcript text.

    The comparison is fuzzy word containment over normalized text (see
    _norm): whitespace, case, punctuation, and cut-mark ellipses don't
    count as differences. Short records also require speaker agreement —
    a few generic words match almost anything, so text alone can't vouch
    for them. A restore always writes the transcript's verbatim content.
    """
    boundary = dialogue[0] if first else dialogue[-1]
    full = transcript[_transcript_pos(dialogue, transcript)[boundary["id"]]]
    d_text, f_text = _norm(boundary["content"]), _norm(full["content"])
    if d_text == f_text:
        return None
    d_words = d_text.split()
    if len(d_words) <= SHORT_RECORD_WORDS:
        _require(
            _norm(boundary.get("speaker", "")) == _norm(full.get("speaker", "")),
            f"dialogue record {boundary['id']} speaker does not match the transcript",
        )
    _require(
        _word_containment(d_words, f_text.split())
        >= _required_containment(len(d_words)),
        f"dialogue record {boundary['id']} content does not match the transcript",
    )
    restored = copy.deepcopy(full)
    out = list(dialogue)
    out[0 if first else -1] = restored
    return out


def _modify_dialogue(dialogue, action, value, transcript):
    _require(dialogue, "dialogue is empty")
    ids = [r["id"] for r in dialogue]

    if action in ("expand_backward", "expand_forward"):
        _require(transcript is not None, f"{action} needs the full transcript")
        first = action == "expand_backward"
        # A trimmed boundary record is restored to its full content first;
        # only a boundary already at full text pulls in the adjacent record.
        restored = _restore_boundary(dialogue, transcript, first)
        if restored is not None:
            return restored
        pos = _transcript_pos(dialogue, transcript)
        n = pos[ids[0]] if first else pos[ids[-1]]
        m = n - 1 if first else n + 1
        _require(0 <= m < len(transcript),
                 f"{action}: no record {'before' if first else 'after'} the dialogue")
        neighbor = copy.deepcopy(transcript[m])
        return ([neighbor] + dialogue) if first else (dialogue + [neighbor])

    if action == "trim_start_index":
        _require(isinstance(value, int), "trim_start_index needs an integer id")
        if value in ids:
            return dialogue[ids.index(value):]
        # Outside the dialogue: the id must be in the transcript, at
        # or before the dialogue's first record — the dialogue grows
        # backward to it. An id past the dialogue's last record would
        # empty the dialogue; an id inside a gap is not a boundary.
        _require(transcript is not None,
                 "trim_start_index to an id outside the dialogue needs the full transcript")
        pos = _transcript_pos(dialogue, transcript)
        _require(value in pos,
                 f"trim_start_index must be an id in the transcript, got {value!r}")
        _require(pos[value] <= pos[ids[-1]],
                 "trim_start_index must be at or before the dialogue's last record")
        _require(pos[value] < pos[ids[0]],
                 "trim_start_index id is inside a gap in the dialogue")
        first = pos[ids[0]]
        return ([copy.deepcopy(transcript[n])
                 for n in range(pos[value], first)] + dialogue)

    if action == "trim_end_index":
        _require(isinstance(value, int), "trim_end_index needs an integer id")
        if value in ids:
            return dialogue[: ids.index(value) + 1]
        _require(transcript is not None,
                 "trim_end_index to an id outside the dialogue needs the full transcript")
        pos = _transcript_pos(dialogue, transcript)
        _require(value in pos,
                 f"trim_end_index must be an id in the transcript, got {value!r}")
        _require(pos[value] >= pos[ids[0]],
                 "trim_end_index must be at or after the dialogue's first record")
        _require(pos[value] > pos[ids[-1]],
                 "trim_end_index id is inside a gap in the dialogue")
        last = pos[ids[-1]]
        return (dialogue + [copy.deepcopy(transcript[n])
                            for n in range(last + 1, pos[value] + 1)])

    if action == "trim_start_string":
        _require(isinstance(value, str) and bool(value),
                 "trim_start_string needs a non-empty string")
        for n, r in enumerate(dialogue):
            k = r["content"].find(value)
            if k >= 0:
                first = copy.deepcopy(r)
                first["content"] = r["content"][k:]
                return [first] + dialogue[n + 1:]
        raise ModifyError(f"{value!r} not found in dialogue")

    if action == "trim_end_string":
        _require(isinstance(value, str) and bool(value),
                 "trim_end_string needs a non-empty string")
        for n in range(len(dialogue) - 1, -1, -1):
            k = dialogue[n]["content"].rfind(value)
            if k >= 0:
                last = copy.deepcopy(dialogue[n])
                last["content"] = dialogue[n]["content"][: k + len(value)]
                return dialogue[:n] + [last]
        raise ModifyError(f"{value!r} not found in dialogue")

    raise ModifyError(f"unknown dialogue action: {action!r}")


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------

def _modify_thread(thread, transactions, transcript=None,
                  tag_min=2, tag_max=32, note_min=1, note_max=500,
                  title_min=3, title_max=120,
                  quote_threshold=0.8):
    """
    Apply edit transactions to a thread dict, return a new thread.

    Each transaction: {"field": ..., "action": ..., "value": ...}
    Applied in order to a working copy; any rule violation raises
    ModifyError and the original thread is left untouched.

    Editable fields — one line per action, example value where one is needed:

    dialogue (expand and outside-trim actions require `transcript`):
    expand_backward  — no value (restores a trimmed first record, else
                        pulls the preceding transcript record)
    expand_forward   — no value (same, at the last record)
    trim_start_index — 26 (a transcript id: trims turns before it, or
                        grows the dialogue backward to it when it
                        precedes the current first turn)
    trim_end_index   — 28 (a transcript id: trims turns after it, or
                        grows the dialogue forward to it when it
                        follows the current last turn)
    trim_start_string — "In terms of why launch" (a string in the dialogue)
    trim_end_string  — "for a long time" (end uses the last match)

    quote:
    set   — "They want exposure to crypto and they've wanted spot exposure"
            (fuzzy-restored against the dialogue; raises below threshold)
    clear — no value (also clears quote_reason)

    thread_title (the thread's own headline, 3-120 chars by default):
    set   — "CFO warns of softer demand ahead" (stored as given, no
            verbatim check — it is a headline, not dialogue text)
    clear — no value

    tags (one string per transaction, 2-32 chars by default):
    add    — "crypto" (duplicate add raises)
    remove — "crypto" (absent tag raises)
    clear  — no value

    notes (one string per transaction, 1-500 chars by default):
    add    — "CEO frames demand as client choice." (duplicates allowed)
    remove — "CEO frames demand as client choice." (first occurrence only)
    clear  — no value

    active:
    set — True (must be True or False)

    Not modifiable: id, ticker, company, date, quarter, year,
    quote_reason, center_of_gravity. The transcript's `title` field
    (e.g. the House hearing title, carried on the thread via metakeys)
    is also not modifiable — the editable headline is `thread_title`.
    quote_reason has no action of its own — it auto-clears when the quote changes, is cleared, or is
    orphaned by dialogue edits.

    If a batch changes the dialogue and a pre-existing quote no longer
    fits inside any single record, the quote (and quote_reason)
    auto-clear. If the quote was set in that same batch, an orphaned
    quote is a ModifyError.
    """


    t = copy.deepcopy(thread)
    dialogue_changed = False
    quote_set = False   # the quote was explicitly set during this batch

    for txn in transactions:
        field = txn["field"]
        action = txn.get("action")   # each field defines its own default
        value = txn.get("value")

        if field == "dialogue":
            t["dialogue"] = _modify_dialogue(t["dialogue"], action, value, transcript)
            dialogue_changed = True

        elif field == "quote":
            if action == "clear":
                t["quote"] = ""
                if "quote_reason" in t:
                    t["quote_reason"] = ""
            else:
                _require_set(action or "set", field)
                # Fuzzy check AND repair: stores the dialogue's verbatim wording
                restored = restore_quote(value, t["dialogue"], threshold=quote_threshold)
                if restored != t["quote"] and "quote_reason" in t:
                    t["quote_reason"] = ""   # the reason described the old quote
                t["quote"] = restored
                quote_set = True

        elif field == "thread_title":
            if action == "clear":
                t["thread_title"] = ""
            else:
                _require_set(action or "set", field)
                _require_str(value, field, title_min, title_max)
                t["thread_title"] = value

        elif field == "tags":
            if action == "clear":
                t["tags"] = []
            elif action in (None, "add"):
                _require_str(value, field, tag_min, tag_max)
                _require(value not in t["tags"], f"tag {value!r} already present")
                t["tags"] = t["tags"] + [value]
            elif action == "remove":
                _require(isinstance(value, str), "tags remove value must be a string")
                _require(value in t["tags"], f"tag {value!r} not present")
                t["tags"] = [x for x in t["tags"] if x != value]
            else:
                raise ModifyError(
                    "tags supports 'add', 'remove', 'clear' — one string per action")

        elif field == "notes":
            if action == "clear":
                t["notes"] = []
            elif action in (None, "add"):
                _require_str(value, field, note_min, note_max)
                t["notes"] = t["notes"] + [value]
            elif action == "remove":
                _require(isinstance(value, str), "notes remove value must be a string")
                _require(value in t["notes"], f"note {value!r} not present")
                notes = list(t["notes"])
                notes.remove(value)   # first occurrence only; notes may repeat
                t["notes"] = notes
            else:
                raise ModifyError(
                    "notes supports 'add', 'remove', 'clear' — one string per action")

        elif field == "active":
            _require_set(action or "set", field)
            _require_bool(value, field)
            t["active"] = value

        else:
            raise ModifyError(f"field {field!r} is not modifiable")

    # The quote is derived from the dialogue: if the dialogue moved and the
    # stored quote no longer fits inside any single record, it's stale.
    # A quote set during THIS batch is a request, not derived data — if the
    # batch's own dialogue edits orphaned it, that's an error, not a cleanup.
    if dialogue_changed and t.get("quote") and not _quote_fits(t["quote"], t["dialogue"]):
        _require(not quote_set,
                 "quote set in this batch no longer fits the dialogue after "
                 "the batch's dialogue edits — fix the quote or the edits, "
                 "or clear the quote explicitly")
        t["quote"] = ""
        if "quote_reason" in t:
            t["quote_reason"] = ""

    return t
