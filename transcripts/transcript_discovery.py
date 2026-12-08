import sys
import copy
import difflib
import inspect
import re
import html
import unicodedata
import random
import uuid
import hashlib
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from file_ops import FileOps, jsonable, list_files, str_id, get_records
from file_ops.utils import normalize_transcript_text
from custom_algos.text import align_token_span

sys.path.append('/Users/pense/projects/libs/audio/')
import audio_utils as au

from thread_tools import gen_empty_thread

from transcript_tools import expand_dialogue as _expand_dialogue_records
from transcript_tools import dialogue_is_interesting

from thread_modify import (
    _modify_thread,
    _norm,
    _word_containment,
    _required_containment,
)

from thread_evaluation import (
    ThreadEvaluation,
    DiffImpact,
    check_characteristics_change,
    apply_characteristics_diff,
)

from thread_format import format_thread as _format_thread
from thread_format import format_threads as _format_threads

_EXHAUSTIVE_REASONS = ("no_active_turns", "yield_exhausted", "frontier_empty", "budget_exhausted")

from thread_search_graph import ThreadSearchGraph, ThreadPlanner, ThreadScorer, IdeationState

from typing import Any, Dict, Optional, List

from ragstore import (
    RAGStore,
    ChromaBackend,
    LMStudioEmbeddingService,
)

from interpretive import (
    LayerStorage,
)

rag_embedding_model = "nomic-embed-text-v1.5"
rag_embedding_url = "http://localhost:1234/v1/embeddings"

embeddings = LMStudioEmbeddingService(
    model=rag_embedding_model,
    url=rag_embedding_url
)

def embed_fn(texts: List[str]):
    return embeddings.embed_texts(texts)

fs_init = FileOps()


def _manual_thread_id(transcript_id, dialogue_ids):
    """Deterministic id for a manual thread, sha256[:16] like
    gen_thread_id. Payload is the transcript id + the sorted dialogue
    turn ids. Distinct from generator ids (which also mix in generator
    metadata) — deterministic, so re-adding the same dialogue
    produces the same id."""
    payload = json.dumps(
        {"transcript_id": transcript_id, "dialogue_ids": sorted(dialogue_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _dialogue_record_fits(dialogue_text, transcript_text):
    """True if the dialogue text fits the transcript record (the
    dialogue version trimmed and/or lightly edited). Same bar as the
    restore check in thread_modify: normalized word containment >=
    the required bar for the dialogue text's word count."""
    needle = _norm(dialogue_text).split()
    haystack = _norm(transcript_text).split()
    return _word_containment(needle, haystack) >= _required_containment(len(needle))


def _verify_dialogue_against_transcript(dialogue, transcript):
    """Verify every dialogue record has a corresponding transcript
    record. First by turn id (same id + content fits), then by content
    (any transcript record whose content fits the dialogue text).
    Raises ValueError naming the first record with no match. Catches
    dialogue from an old project whose turns were renumbered,
    re-segmented, or dropped in the new transcript."""
    by_id = {r["id"]: r for r in transcript}
    for record in dialogue:
        text = record["content"]
        # 1. same turn id, content fits
        t = by_id.get(record["id"])
        if t is not None and _dialogue_record_fits(text, t["content"]):
            continue
        # 2. content search across the transcript
        if any(
            _dialogue_record_fits(text, cand["content"])
            for cand in transcript
        ):
            continue
        raise ValueError(
            "add_manual_thread: dialogue record id={!r} has no "
            "corresponding transcript record: {!r}".format(
                record["id"], text[:100]
            )
        )


def _repair_norm_text(s):
    """Collapse whitespace for a robust verbatim-span check."""
    return " ".join(str(s).split())


def _weighted_pick(items, weights, k, rng):
    """Pick k items without replacement, weighted by weights (a
    parallel list, all positive). Efraimidis & Spirakis A-ES keys:
    key = U ** (1 / w) for U uniform in (0, 1); take the k largest
    keys. A larger weight means a larger key on average, so the
    item is more likely to be picked — but every item keeps a
    nonzero chance."""
    scored = [(rng.random() ** (1.0 / w), item)
              for item, w in zip(items, weights)]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


def _is_manual_thread(thread):
    """A thread the user specified by hand, not one the search found.
    add_manual_thread sets quote_reason 'manual thread' by default
    ('reconstructed from asset' for the reconstruction path). As a
    fallback, a thread with no score and no generator never went
    through the scorer and never came from a generator — created by
    hand. The generator check matters: old generated threads predate
    scoring and carry no score, but they do carry a generator, so
    score alone would misclassify them as manual."""
    qr = (thread.get("quote_reason") or "").strip()
    if qr in ("manual thread", "reconstructed from asset"):
        return True
    return (thread.get("score") is None
            and thread.get("score_elements") is None
            and thread.get("generator") is None)


_REPAIR_MATCH_THRESHOLD = 0.85
_REPAIR_MIN_COVERAGE = 0.5
_REPAIR_MIN_SPAN_SHARE = 0.2


def _repair_match_text(s):
    """Text for content matching: whitespace-collapsed, casefolded."""
    return _repair_norm_text(s).casefold()


def _repair_best_match(old_text, candidates, start_idx):
    """Best-matching new turn at or after start_idx.

    candidates: [(record, match_text)] in transcript order. Returns
    (index, ratio); index is None when nothing is comparable. Pairs
    whose lengths differ too much to reach the threshold are skipped
    without running SequenceMatcher — a ratio >= 0.85 needs min/max
    length >= ~0.74, so the gate cannot miss a pass.
    """
    old = _repair_match_text(old_text)
    if not old:
        return None, 0.0
    best_idx, best_ratio = None, 0.0
    for idx in range(start_idx, len(candidates)):
        _, new_text = candidates[idx]
        if min(len(old), len(new_text)) < 0.7 * max(len(old), len(new_text)):
            continue
        ratio = difflib.SequenceMatcher(None, old, new_text).ratio()
        if ratio > best_ratio:
            best_idx, best_ratio = idx, ratio
    return best_idx, best_ratio


def _repair_fix_quote(thread, old_by_id, new_for_old):
    """Verify the thread's quote still fits its source record's new
    content, fixing it when the fix is exact.

    old_by_id: {old turn id: old content} (pre-repair dialogue).
    new_for_old: {old turn id: new transcript record, or list of records
    when the old turn split} (the turn(s) each old turn was re-synced
    to). Returns True when the quote was changed, False when it already
    fit. Raises ValueError when the quote fits nowhere — the thread is
    not intact, manual review needed. The quote's source is found in the
    OLD dialogue, so a re-sync that moved the turns (content path) still
    checks the quote against the turn it actually came from.
    """
    quote = thread.get("quote")
    if not quote:
        return False
    src_id = None
    for tid, old_content in old_by_id.items():
        if _repair_norm_text(quote) in _repair_norm_text(old_content):
            src_id = tid
            break
    if src_id is None:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} quote has no "
            f"source record in the thread's dialogue — manual "
            f"review needed"
        )
    new_records = new_for_old[src_id]
    if not isinstance(new_records, list):
        new_records = [new_records]
    if not new_records:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} quote's source turn "
            f"{src_id!r} was dropped in the repair — manual review needed"
        )
    new_content = (
        new_records[0]["content"]
        if len(new_records) == 1
        else " ".join(r["content"] for r in new_records)
    )
    if _repair_norm_text(quote) in _repair_norm_text(new_content):
        return False
    old_content = old_by_id[src_id]
    removed = (
        old_content[len(new_content):]
        if old_content.startswith(new_content)
        else ""
    )
    stripped = quote
    if removed and quote.endswith(removed):
        stripped = quote[: -len(removed)].rstrip()
    if (
        stripped != quote
        and _repair_norm_text(stripped) in _repair_norm_text(new_content)
    ):
        thread["quote"] = stripped
        return True
    # The re-processed transcript may have normalized its formatting
    # (see normalize_transcript_text). Try the quote with the same
    # normalization; if it fits its source record, keep the
    # normalized form.
    normalized = normalize_transcript_text(quote)
    if (
        normalized != quote
        and _repair_norm_text(normalized) in _repair_norm_text(new_content)
    ):
        thread["quote"] = normalized
        return True
    if len(new_records) == 1:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} quote no "
            f"longer fits turn {src_id!r} after re-processing "
            f"— manual review needed"
        )
    raise ValueError(
        f"repair: thread {thread.get('id')!r} quote no "
        f"longer fits turns {[r['id'] for r in new_records]!r} after re-processing "
        f"— manual review needed"
    )


def _repair_thread_by_id(thread, by_id):
    """Re-sync one thread by turn id. Returns (thread, changed,
    turns_changed, quote_fixed). Raises ValueError when a turn id is
    missing, or when the quote no longer fits — the caller falls back
    to content matching. Works on a deep copy; the input is not
    mutated.
    """
    new_thread = copy.deepcopy(thread)
    old_by_id = {d["id"]: d["content"] for d in thread.get("dialogue", [])}
    new_for_old = {}
    changed = False
    turns_changed = 0
    for rec in new_thread.get("dialogue", []):
        tid = rec["id"]
        if tid not in by_id:
            raise ValueError(
                f"repair: thread {thread.get('id')!r} references turn "
                f"{tid!r}, which is not in the new transcript — turn "
                f"ids changed"
            )
        new = by_id[tid]
        new_for_old[tid] = new
        if rec.get("speaker") != new["speaker"] or rec.get("content") != new["content"]:
            rec["speaker"] = new["speaker"]
            rec["content"] = new["content"]
            changed = True
            turns_changed += 1
    quote_fixed = _repair_fix_quote(new_thread, old_by_id, new_for_old)
    return new_thread, changed or quote_fixed, turns_changed, quote_fixed


def _repair_thread_by_content(thread, transcript, candidates):
    """Re-sync one thread by content: align the old dialogue against the
    new transcript as two sequences.

    Returns (thread, changed, turns_changed, quote_fixed, turns_dropped).
    The thread's dialogue turn ids change to the matched new ids. Raises
    ValueError when the thread does not appear intact in the new
    transcript. Works on a deep copy; the input is not mutated.

    One alignment call places the whole old dialogue: its tokens,
    concatenated in order, are aligned against the new transcript's
    tokens with align_token_span, and the best span is the anchor
    region. The new dialogue is the covered turns' turns, in
    transcript order — a thread cannot be non-sequential, so
    per-turn matching that could scatter its turns across the
    transcript is gone. A dropped turn contributes nothing, so the
    dialogue can never jump to where a dropped turn lives. Splits and
    merges fall out of the coverage: an old turn's tokens can cover
    several new turns, and several old turns can share one.

    The anchor must cover at least half the old dialogue's tokens
    (_REPAIR_MIN_COVERAGE): each old turn is checked against the
    span's tokens, and a turn that does not clear
    _REPAIR_MATCH_THRESHOLD there is dropped from the repaired
    thread (reported as turns_dropped, visible in the dry-run
    preview). Each covered turn's sub-span is bounded to the turns
    its tokens really land in — a turn counts only if it holds at
    least a fifth of the sub-span's tokens (_REPAIR_MIN_SPAN_SHARE),
    so a trailing fragment ("MR." / "JUSTICE" left by the old
    speaker split) matching a token in the next turn cannot drag the
    dialogue one turn past its real end. Below half coverage the
    thread raises instead of repairing to a placement that is not
    mostly the thread. The quote is checked against the repaired
    dialogue; a quote whose source turn was dropped raises.
    """
    new_thread = copy.deepcopy(thread)
    old_dialogue = thread.get("dialogue", [])
    old_by_id = {d["id"]: d["content"] for d in old_dialogue}
    # Flat token list of the new transcript, for the span alignment.
    new_tokens = []
    token_turn = []
    for ci, (_, text) in enumerate(candidates):
        toks = text.split()
        new_tokens.extend(toks)
        token_turn.extend([ci] * len(toks))
    anchor_tokens = _repair_match_text(
        " ".join(d.get("content", "") for d in old_dialogue)
    ).split()
    if not anchor_tokens:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} has an empty dialogue — "
            f"nothing to align"
        )
    if not new_tokens:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} transcript is empty — "
            f"nothing to align against"
        )
    # 1. One sequence alignment places the whole old dialogue. The span
    #    is the anchor region — not the dialogue itself: the DP places
    #    every anchor token somewhere, so leftover tokens from a dropped
    #    turn can drag the span's end into unrelated turns. The dialogue
    #    is built below, from the covered turns only.
    score, s, e = align_token_span(anchor_tokens, new_tokens)
    if s is None:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} has no placement in the "
            f"new transcript (span score {score / len(anchor_tokens):.2f}) — "
            f"the thread does not appear intact; manual review needed"
        )
    span_tokens = new_tokens[s:e + 1]
    # 2. Per-turn coverage inside the span: each old turn's tokens
    #    against the span's tokens. A turn that does not clear the
    #    threshold there is dropped.
    new_for_old = {}
    covered_tokens = 0
    turns_changed = 0
    turns_dropped = 0
    covered_idxs = []
    for old_rec in old_dialogue:
        old_tokens = _repair_match_text(old_rec.get("content", "")).split()
        if not old_tokens:
            new_for_old[old_rec["id"]] = []
            turns_dropped += 1
            turns_changed += 1
            continue
        tscore, ts, te = align_token_span(old_tokens, span_tokens)
        if ts is None or tscore / len(old_tokens) < _REPAIR_MATCH_THRESHOLD:
            new_for_old[old_rec["id"]] = []
            turns_dropped += 1
            turns_changed += 1
            continue
        abs_s, abs_e = s + ts, s + te
        turn_idxs = []
        for t in range(abs_s, abs_e + 1):
            ci = token_turn[t]
            if not turn_idxs or turn_idxs[-1] != ci:
                turn_idxs.append(ci)
        # Bound the sub-span to the turns the old turn's tokens really
        # land in. The DP prefers a weak match over a gap, so a trailing
        # fragment ("MR." / "JUSTICE" left by the old speaker split) can
        # match a token in the next turn and drag the sub-span one turn
        # past the real end. A turn counts only if it holds a real share
        # of the sub-span's tokens: at least a fifth. A fragment holds
        # exactly one token, a small share, so it cannot pull the
        # dialogue into the next turn; a split half holds about half.
        sub_len = te - ts + 1
        turn_counts = {}
        for t in range(abs_s, abs_e + 1):
            ci = token_turn[t]
            turn_counts[ci] = turn_counts.get(ci, 0) + 1
        turn_idxs = [
            ci
            for ci in turn_idxs
            if turn_counts[ci] / sub_len >= _REPAIR_MIN_SPAN_SHARE
        ]
        if not turn_idxs:
            new_for_old[old_rec["id"]] = []
            turns_dropped += 1
            turns_changed += 1
            continue
        records = [candidates[ci][0] for ci in turn_idxs]
        new_for_old[old_rec["id"]] = records
        covered_tokens += len(old_tokens)
        covered_idxs.extend(turn_idxs)
        if (
            len(records) != 1
            or records[0]["id"] != old_rec.get("id")
            or records[0].get("speaker") != old_rec.get("speaker")
            or records[0].get("content") != old_rec.get("content", "")
        ):
            turns_changed += 1
    coverage = covered_tokens / len(anchor_tokens)
    if coverage < _REPAIR_MIN_COVERAGE:
        raise ValueError(
            f"repair: thread {thread.get('id')!r} best placement covers only "
            f"{coverage:.2f} of the dialogue — the thread does not appear "
            f"intact; manual review needed"
        )
    # The new dialogue is the covered turns' turns, in transcript order,
    # deduped — the thread's own turns, re-id'd. A dropped turn
    # contributes nothing, so the dialogue can never jump to where a
    # dropped turn lives.
    new_dialogue = []
    for ci in sorted(set(covered_idxs)):
        record = candidates[ci][0]
        new_dialogue.append(
            {"id": record["id"], "speaker": record["speaker"], "content": record["content"]}
        )
    new_thread["dialogue"] = new_dialogue
    changed = turns_changed > 0 or len(new_dialogue) != len(old_dialogue)
    # 3. The quote must fit the repaired dialogue; the source turn's
    #    records are consulted only for the exact trim/normalize fixes.
    quote = new_thread.get("quote")
    if quote:
        joined = _repair_norm_text(" ".join(r["content"] for r in new_dialogue))
        if _repair_norm_text(quote) in joined:
            quote_fixed = False
        else:
            quote_fixed = _repair_fix_quote(new_thread, old_by_id, new_for_old)
    else:
        quote_fixed = False
    return new_thread, changed or quote_fixed, turns_changed, quote_fixed, turns_dropped


def _repair_threads_from_transcript(transcript, threads):
    """Re-sync thread dialogue from a re-processed transcript.

    transcript: the NEW transcript.json records, [{id, speaker, content}].
    threads: the thread dicts from the store.
    Returns (repaired_threads, report). repaired_threads is a deep copy;
    the input is not mutated. report has 'threads_changed',
    'turns_changed', 'quotes_fixed', 'threads_remapped',
    'turns_dropped'.

    Per thread, two attempts, in order. First by turn id: copy speaker
    and content from the transcript record with the same id, then verify
    the quote still fits its source record's new content. That is the
    fast path, and it is all a Mc-style re-process needs — the turn ids
    are unchanged, only a speaker label moved.

    When the id path fails — a turn id is missing, or the quote no
    longer fits (the ids shifted upstream, so the same id is now a
    different turn) — fall back to sequence alignment: the old
    dialogue's tokens, concatenated in order, are aligned against
    the new transcript's tokens with align_token_span, and the best
    span is the anchor. The new dialogue is the covered turns' turns,
    consecutive by construction, so a thread can never come back
    non-sequential. Splits and merges fall out of the coverage: an old
    turn's tokens can cover several new turns, and several old turns
    can share one. The anchor must cover at least half the old
    dialogue's tokens; a turn outside it is dropped (reported as
    turns_dropped, visible in the dry-run preview), and below half
    coverage the thread raises instead of repairing to a placement
    that is not mostly the thread. The quote is checked against the
    repaired dialogue; a quote whose source turn was dropped raises.
    A thread whose quote fits nowhere raises ValueError — it does
    not appear intact in the new transcript, and guessing would be
    worse than stopping.
    """
    by_id = {r["id"]: r for r in transcript}
    candidates = [
        (r, _repair_match_text(r.get("content", ""))) for r in transcript
    ]
    repaired = []
    report = {"threads_changed": 0, "turns_changed": 0, "quotes_fixed": 0, "threads_remapped": 0, "turns_dropped": 0}
    for thread in threads:
        try:
            new_thread, changed, turns_changed, quote_fixed = _repair_thread_by_id(
                thread, by_id
            )
            remapped = False
            turns_dropped = 0
        except ValueError:
            new_thread, changed, turns_changed, quote_fixed, turns_dropped = _repair_thread_by_content(
                thread, transcript, candidates
            )
            remapped = True
        repaired.append(new_thread)
        if changed:
            report["threads_changed"] += 1
        report["turns_changed"] += turns_changed
        report["turns_dropped"] += turns_dropped
        if quote_fixed:
            report["quotes_fixed"] += 1
        if remapped:
            report["threads_remapped"] += 1
    return repaired, report


def format_config_schema(schema):
    """Render a {name: {required, type, description}} field-spec dict
    as a readable listing. General: works for any schema in this
    shape, not just asset configs."""
    lines = []
    for required, label in ((True, "required"), (False, "optional")):
        names = [k for k, s in schema.items() if bool(s.get("required")) == required]
        if not names:
            continue
        lines.append(f"{label}:")
        for name in names:
            spec = schema[name]
            t = spec.get("type")
            tname = getattr(t, "__name__", str(t)) if t is not None else "?"
            lines.append(f"  {name} ({tname}) - {spec.get('description', '')}")
    return "\n".join(lines)


def asset_schema_from_registry(registry):
    """The gen_asset_config schema derived from an asset registry:
    the in_config rows, each as {required, type, description}.
    The registry is the source of truth (the project's registry
    Markdown file); the schema is what the config validator reads.
    """
    return {
        name: {
            "required": spec["required"],
            "type": str,
            "description": spec["description"],
        }
        for name, spec in registry.items()
        if spec.get("in_config", True)
    }


def format_modify_schema(schema):
    """Render a modify schema ({fields: {field: {description,
    default, actions: {action: {description, value}}}}, not_modifiable:
    [...]}) as a readable listing. `value` is the expected type for
    the action's value, or None when the action takes no value;
    `default` is the action used when a transaction omits one."""
    lines = []
    for field, spec in schema["fields"].items():
        lines.append(f"{field} - {spec.get('description', '')}")
        default = spec.get("default")
        for action, aspec in spec["actions"].items():
            value = aspec.get("value")
            if value is None:
                vlabel = "no value"
            else:
                vlabel = getattr(value, "__name__", str(value))
            default_mark = ", default" if action == default else ""
            lines.append(
                f"  {action} ({vlabel}{default_mark}) - {aspec.get('description', '')}"
            )
    not_mod = schema.get("not_modifiable") or []
    if not_mod:
        lines.append(f"not modifiable: {', '.join(not_mod)}")
    return "\n".join(lines)


class _BoundConfigMethod:
    """The bound form of a config-building method: callable as
    normal, and carries .describe() / .validate() for its schema."""

    def __init__(self, instance, fn, schema_attr):
        self._instance = instance
        self._fn = fn
        self._schema_attr = schema_attr

    def __call__(self, *args, **kwargs):
        return self._fn(self._instance, *args, **kwargs)

    def describe(self):
        return format_config_schema(getattr(self._instance, self._schema_attr))

    def validate(self, config):
        # Same contract as the old _validate_asset_config: collect
        # ALL problems and raise one ValueError listing them, so the
        # caller fixes everything in one pass.
        method_name = self._fn.__name__
        schema = getattr(self._instance, self._schema_attr)
        problems = []
        if not isinstance(config, dict):
            raise TypeError(
                f"{method_name}: config must be a dict, got "
                f"{type(config).__name__}: {config!r}"
            )
        for key, spec in schema.items():
            if key not in config:
                if spec["required"]:
                    problems.append(
                        f"missing required key: '{key}' "
                        f"({spec['description']})"
                    )
                continue
            value = config[key]
            expected = spec["type"]
            if not isinstance(value, expected):
                problems.append(
                    f"'{key}' must be {expected.__name__}, got "
                    f"{type(value).__name__}: {value!r}"
                )
                continue
            if isinstance(value, str) and not value.strip():
                problems.append(f"'{key}' must be a non-empty string")
        for key in config:
            if key not in schema:
                problems.append(
                    f"unknown key: '{key}' (not in {self._schema_attr})"
                )
        if problems:
            raise ValueError(
                f"{method_name}: invalid config:\n"
                + "\n".join(f"  - {p}" for p in problems)
            )


class _ConfigMethodDescriptor:
    def __init__(self, fn, schema_attr):
        self.fn = fn
        self.schema_attr = schema_attr
        self.__name__ = getattr(fn, "__name__", None)
        self.__doc__ = getattr(fn, "__doc__", None)

    def __get__(self, instance, owner):
        if instance is None:
            return self
        return _BoundConfigMethod(instance, self.fn, self.schema_attr)


def config_method(schema_attr):
    """Decorator for a config-building method. The method stays
    callable as normal; accessing it on an instance returns a bound
    form that also carries .describe() and .validate() for the schema
    named by schema_attr (an attribute on the instance)."""
    def decorator(fn):
        return _ConfigMethodDescriptor(fn, schema_attr)
    return decorator


class _BoundModifyMethod:
    """The bound form of a modify method: callable as normal, and
    carries .describe() / .validate() for its schema."""

    def __init__(self, instance, fn, schema_attr):
        self._instance = instance
        self._fn = fn
        self._schema_attr = schema_attr

    def __call__(self, *args, **kwargs):
        return self._fn(self._instance, *args, **kwargs)

    def describe(self):
        return format_modify_schema(getattr(self._instance, self._schema_attr))

    def validate(self, changes):
        # Structural only: known field, known action, value of the
        # right kind (or no value where none is allowed). The deep
        # checks (quote fits the dialogue, tag present, id in the
        # dialogue) still happen in the modify itself. Collects ALL
        # problems and raises one ValueError, so the caller fixes
        # everything in one pass.
        method_name = self._fn.__name__
        schema = getattr(self._instance, self._schema_attr)
        fields = schema["fields"]
        problems = []
        if not isinstance(changes, list):
            raise TypeError(
                f"{method_name}: changes must be a list, got "
                f"{type(changes).__name__}: {changes!r}"
            )
        for i, txn in enumerate(changes):
            if not isinstance(txn, dict):
                problems.append(f"transaction {i} must be a dict, got {txn!r}")
                continue
            field = txn.get("field")
            if field not in fields:
                problems.append(
                    f"transaction {i}: unknown field {field!r} "
                    f"(not in {self._schema_attr})"
                )
                continue
            spec = fields[field]
            action = txn.get("action") or spec.get("default")
            if action is None:
                problems.append(
                    f"transaction {i}: field {field!r} needs an action"
                )
                continue
            actions = spec["actions"]
            if action not in actions:
                problems.append(
                    f"transaction {i}: field {field!r} does not support "
                    f"action {action!r} (supports "
                    f"{', '.join(actions)})"
                )
                continue
            expected = actions[action].get("value")
            value = txn.get("value")
            if expected is None:
                if value is not None:
                    problems.append(
                        f"transaction {i}: {field!r} {action!r} takes no "
                        f"value, got {value!r}"
                    )
            elif value is None or not isinstance(value, expected):
                problems.append(
                    f"transaction {i}: {field!r} {action!r} needs a "
                    f"{expected.__name__}, got {value!r}"
                )
        if problems:
            raise ValueError(
                f"{method_name}: invalid changes:\n"
                + "\n".join(f"  - {p}" for p in problems)
            )


class _ModifyMethodDescriptor:
    def __init__(self, fn, schema_attr):
        self.fn = fn
        self.schema_attr = schema_attr
        self.__name__ = getattr(fn, "__name__", None)
        self.__doc__ = getattr(fn, "__doc__", None)

    def __get__(self, instance, owner):
        if instance is None:
            return self
        return _BoundModifyMethod(instance, self.fn, self.schema_attr)


def modify_method(schema_attr):
    """Decorator for a modify method. The method stays callable as
    normal; accessing it on an instance returns a bound form that
    also carries .describe() and .validate() for the schema named
    by schema_attr (an attribute on the instance)."""
    def decorator(fn):
        return _ModifyMethodDescriptor(fn, schema_attr)
    return decorator


# The workflow, as the single source of truth for the class
# docstring: step -> [(display path, one-line description,
# signature or None)]. The display path is how the user calls it
# ("disc.gen_threads", "disc.evaluation.review_threads").
# signature None means derive the inputs from the live method via
# inspect, so a signature change updates help() with no edit here.
# A string means use it as-is — for project methods the base class
# does not define (gen_asset_config / gen_asset); their signatures
# are identical across projects. Rendering validates that every
# derivable method exists, so a rename or removal fails loud at
# import instead of silently leaving a dead name in help().
WORKFLOW = [
    ("Discover", [
        ("disc.gen_threads",
         "Find candidate threads in a transcript.", None),
        ("disc.update",
         "Refresh the datasource, then generate threads for transcripts with none yet.", None),
    ]),
    ("Review", [
        ("disc.evaluation.review_threads",
         "Threads awaiting review (unreviewed/viewed, unmodified).", None),
        ("disc.format_threads",
         "Render threads for reading.", None),
        ("disc.evaluation.log_evaluation",
         "Log a view / reject / modify / defer.", None),
    ]),
    ("Modify", [
        ("disc.modify_thread",
         "Apply edit transactions; see modify_thread.describe() for the vocabulary.", None),
        ("disc.expand_dialogue",
         "Expand a thread's dialogue from the transcript.", None),
    ]),
    ("Audio", [
        ("disc.evaluation.get_audio_threads",
         "Threads ready for audio.", None),
        ("disc.get_or_gen_thread_audio_paths",
         "Full + hook clip paths; generates if missing.", None),
        ("disc.clear_audio_cache",
         "Delete cached clips so they regenerate.", None),
    ]),
    ("Assets", [
        ("disc.evaluation.get_asset_threads",
         "Threads ready for an asset (audio done, no asset yet).", None),
        ("disc.gen_asset_config",
         "Build the asset config; see gen_asset_config.describe().",
         "(thread_id, config)"),
        ("disc.gen_asset",
         "Render the asset (slide + clip).",
         "(asset_config, upscale_factor=1, force=False)"),
        ("disc.get_asset_info",
         "Asset info records already built for a thread.", None),
    ]),
    ("Repair / rescore", [
        ("disc.repair_threads_from_transcript",
         "Re-sync dialogue after a re-process.", None),
        ("disc.rescore_thread",
         "Re-judge and re-score one thread under the current dictionary.", None),
        ("disc.global_thread_drop",
         "Keep threads with progress, delete the rest, clear their search state.", None),
        ("disc.remove_threads",
         "Delete threads from the store.", None),
        ("disc.backfill_thread_titles",
         "Generate titles for untitled threads.", None),
    ]),
    ("Loop", [
        ("disc.evaluation.review_rejections",
         "Rejected threads, grouped by reason.", None),
        ("disc.get_diff_impact",
         "What a characteristics change would do.", None),
        ("disc.evaluation.record_proposal",
         "Record a characteristics change proposal.", None),
        ("disc.evaluation.implement_proposal",
         "Apply a proposed change (version guard, archives the old file).", None),
        ("disc.evaluation.reject_proposal",
         "Reject a proposal (note required).", None),
    ]),
]


def _workflow_signature(cls, path):
    """inspect.signature for a WORKFLOW path, without self.

    "disc.gen_threads" resolves on cls; "disc.evaluation.X"
    resolves on ThreadEvaluation. A descriptor-wrapped method
    (modify_thread) resolves to its underlying function via .fn.
    Raises AttributeError if the method is not there — a rename or
    removal must update WORKFLOW, it cannot silently go stale.
    """
    rest = path[5:]  # strip "disc."
    if rest.startswith("evaluation."):
        target = ThreadEvaluation
        name = rest[len("evaluation."):]
    else:
        target = cls
        name = rest
    method = getattr(target, name)  # raises AttributeError if missing
    fn = getattr(method, "fn", method)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    return str(sig.replace(parameters=params))


def _render_workflow_doc(cls):
    """Render WORKFLOW into the class docstring.

    Each entry's inputs come from the live method signature, so a
    signature change updates help() with no edit to WORKFLOW.
    Entries with an explicit signature string render as-is.
    """
    lines = ["Transcript -> thread -> asset.", ""]
    for step, entries in WORKFLOW:
        lines.append(f"{step}:")
        for path, desc, sig in entries:
            if sig is None:
                sig = _workflow_signature(cls, path)
            lines.append(f"  {path}{sig} — {desc}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _is_weight_only_proposal(proposal):
    """Whether a proposal only changes weights (no definition change).

    A weight-only edit changes only the numbers in the dictionary —
    the characteristic's description, examples, and polarity are
    untouched. The LLM's scorer prompt carries no weights
    (render_score_criteria(show_weights=False)), so the prompt is
    identical under the live and hypothetical dictionaries and the
    LLM's booleans cannot change. The impact is then just the score
    recompute from the stored elements — no LLM call is needed.
    A create or remove, or an edit touching any field but weight,
    is not weight-only: the definition can change, so the booleans
    can flip and the LLM re-judge is required.
    """
    if proposal.get("operation") == "file":
        # The derived diff: every change is a "changed" with only
        # the weight field differing — no adds, no removes, no
        # definition change.
        changes = proposal.get("changes") or []
        return bool(changes) and all(
            c.get("change") == "changed" and c.get("fields")
            and all(f.get("field") == "weight" for f in c["fields"])
            for c in changes)
    if proposal.get("operation", "edit") != "edit":
        return False
    changes = proposal.get("changes") or []
    return bool(changes) and all(
        c.get("field") == "weight" for c in changes)


class DiscoveryEngineTranscript:

    ASSET_CONFIG_SCHEMA = {}

    # The modify_thread vocabulary: the editable fields, the actions
    # each supports, and what each action's value must be. This is
    # the source of truth for modify_thread.describe() / .validate();
    # it must match _modify_thread's dispatch in thread_modify.py.
    # The tag range reflects the engine's tag_min=3 override in
    # modify_thread (the _modify_thread default is 2).
    MODIFY_THREAD_SCHEMA = {
        "fields": {
            "dialogue": {
                "description": "The thread's dialogue turns. Expand actions need the full transcript.",
                "default": None,
                "actions": {
                    "expand_backward": {
                        "description": "Restore a trimmed first record, else pull the preceding transcript record.",
                        "value": None,
                    },
                    "expand_forward": {
                        "description": "Same, at the last record.",
                        "value": None,
                    },
                    "trim_start_index": {
                        "description": "Set the dialogue's first turn to the given transcript id — trims turns before it, or grows the dialogue backward to it when it precedes the current first turn.",
                        "value": int,
                    },
                    "trim_end_index": {
                        "description": "Set the dialogue's last turn to the given transcript id — trims turns after it, or grows the dialogue forward to it when it follows the current last turn.",
                        "value": int,
                    },
                    "trim_start_string": {
                        "description": "Drop text before the first occurrence of the string.",
                        "value": str,
                    },
                    "trim_end_string": {
                        "description": "Drop text after the last occurrence of the string.",
                        "value": str,
                    },
                },
            },
            "quote": {
                "description": "The thread's quote, a verbatim span of one dialogue record.",
                "default": "set",
                "actions": {
                    "set": {
                        "description": "Fuzzy-restored against the dialogue; raises below threshold 0.8. Clears quote_reason when the quote changes.",
                        "value": str,
                    },
                    "clear": {
                        "description": "Clear the quote (also clears quote_reason).",
                        "value": None,
                    },
                },
            },
            "thread_title": {
                "description": "The thread's own headline, 3-120 chars.",
                "default": "set",
                "actions": {
                    "set": {
                        "description": "Stored as given, no verbatim check — it is a headline, not dialogue text.",
                        "value": str,
                    },
                    "clear": {
                        "description": "Clear the title.",
                        "value": None,
                    },
                },
            },
            "tags": {
                "description": "One string per transaction, 3-32 chars. Set-like: a duplicate add raises.",
                "default": "add",
                "actions": {
                    "add": {
                        "description": "Add the tag.",
                        "value": str,
                    },
                    "remove": {
                        "description": "Remove the tag (absent tag raises).",
                        "value": str,
                    },
                    "clear": {
                        "description": "Remove all tags.",
                        "value": None,
                    },
                },
            },
            "notes": {
                "description": "One string per transaction, 1-500 chars. Log-like: duplicates allowed.",
                "default": "add",
                "actions": {
                    "add": {
                        "description": "Add the note.",
                        "value": str,
                    },
                    "remove": {
                        "description": "Remove the first occurrence (absent note raises).",
                        "value": str,
                    },
                    "clear": {
                        "description": "Remove all notes.",
                        "value": None,
                    },
                },
            },
            "active": {
                "description": "Whether the thread is active.",
                "default": "set",
                "actions": {
                    "set": {
                        "description": "Set active True or False.",
                        "value": bool,
                    },
                },
            },
        },
        "not_modifiable": [
            "id", "ticker", "company", "date", "quarter", "year",
            "quote_reason", "center_of_gravity", "title",
        ],
    }

    # General thread characteristics, loaded from the Markdown file
    # alongside this module. This is the seed/default vocabulary;
    # each project engine owns its own dictionary and overrides
    # these class attributes with its project-specific file.
    # Negatives are signals, not vetoes — they feed a prediction
    # of asset-generation likelihood and do not block validation.
    # Bump the version in the file whenever the dictionary changes.
    CHARACTERISTICS_VERSION, THREAD_CHARACTERISTICS = fs_init.utils.read_characteristics_markdown(
        Path(__file__).parent / "general_thread_characteristics.md"
    )
    # Where the dictionary above was loaded from. Project engines
    # override this alongside THREAD_CHARACTERISTICS with their
    # project file; the evaluation keeps it so implement_proposal
    # knows which file to write without the caller passing it.
    CHARACTERISTICS_PATH = Path(__file__).parent / "general_thread_characteristics.md"
    # Where the thread workflow file lives: the general workflow
    # sits next to this module. A project engine overrides
    # WORKFLOW_PATH with its project_thread_workflow.md, which
    # replaces the general file wholesale when present; __init__
    # loads it, warning and falling back to the general file
    # when the project file is missing or unreadable — the same
    # pattern as the characteristics dictionary above.
    WORKFLOW_PATH = Path(__file__).parent / "general_thread_workflow.md"
    # The evaluation framework lives in thread_evaluation.py
    # (ThreadEvaluation). The engine owns the transcript -> thread ->
    # asset lifecycle; the evaluation layer owns the evaluator's
    # decisions and the state derived from them. The engine holds an
    # instance as self.evaluation (built in __init__, after the graph)
    # and delegates to it for the modify overlap hook and the startup
    # consistency check. Callers use disc.evaluation.<method> for
    # review / reject / defer / stage / slices.

    def __init__(
        self,
        name: str,
        datasource,
        thread_generators=None,
        fs=None,
        llm_call=None,
        au=None,
        config=None,
        llm_backend_name = 'llama-3.1-8b-instruct',
    ):
        self.name = name

        # source material
        self.datasource = datasource

        # generation
        self.thread_generators = thread_generators or []

        # shared services
        self.fs = fs
        self.llm_call = llm_call
        self.au = au

        self.llm_backend_name = llm_backend_name

        # config
        self.config = config or {}

        # root
        fs.ensure_dir(fs.root)
        self.root = fs.root


        # storage
        self.dpath_threads = self.root / "threads" 
        self.fpath_threads = self.dpath_threads / "generated.json"
        self.fpath_threads_edits = self.dpath_threads / "edits.json"
        self.dpath_evaluations = self.dpath_threads / "evaluations"

        
        self.dpath_audio = self.root / "audio_cache"
        self.dpath_assets = self.root / "assets"
        self.dpath_rag = self.root / "rag"

        self.dpath_rag_threads = self.dpath_rag / "threads"
        self.dpath_rag_transcript = self.dpath_rag / "transcript"

        folders = [
            self.dpath_threads,
            self.dpath_evaluations,
            self.dpath_audio,
            self.dpath_assets,
            self.dpath_rag_threads,
            self.dpath_rag_transcript,
        ]

        for d in folders:
            
            self.fs.ensure_dir(d)

        # retrieval
        self.rag_transcript = self.get_rag('transcript','date')
        self.rag_thread = self.get_rag('threads','date')

        # initialize thread search graph

        # The scorer is configured with this project's characteristics
        # dictionary (self.THREAD_CHARACTERISTICS resolves to the
        # subclass's project file, or the general dictionary inherited
        # from the base). Its criteria text is passed into the graph
        # config so the planner sees the same viability rubric.
        scorer = ThreadScorer(characteristics=self.THREAD_CHARACTERISTICS)
        self.thread_search_graph = ThreadSearchGraph(
            llm=self.llm_call,
            generators=self.thread_generators,
            thread_planner = ThreadPlanner(),
            thread_scorer=scorer,
            get_transcript=self.get_transcript,
            get_threads=self.get_threads,
            save_threads=self.save_threads,
            fs=self.fs,
            graph_dir=self.dpath_threads,
            config={
                "viability_threshold": 5,
                "viability_criteria": scorer.render_score_criteria(show_weights=True),
            },
        )

        # The evaluation layer (thread_evaluation.py): the evaluator's
        # decisions and the state derived from them. Built after the
        # graph so the viability threshold is available; the engine
        # passes itself as the thread store. Callers use
        # disc.evaluation.<method> for review / reject / defer /
        # stage / slices.
        self.evaluation = ThreadEvaluation(
            fs=self.fs,
            dpath_threads=self.dpath_threads,
            dpath_audio=self.dpath_audio,
            dpath_assets=self.dpath_assets,
            characteristics=self.THREAD_CHARACTERISTICS,
            characteristics_version=self.CHARACTERISTICS_VERSION,
            characteristics_path=getattr(self, "CHARACTERISTICS_PATH", None),
            thread_store=self,
            viability_threshold=getattr(
                self.thread_search_graph, "viability_threshold", 5
            ),
        )

        # Thread workflow (general_thread_workflow.md): the states
        # and transitions for review -> audio -> asset, loaded from
        # the Markdown file so the workflow is config, not code.
        # self.WORKFLOW_PATH resolves to the subclass override when
        # a project engine sets it; a missing or unreadable project
        # file warns and falls back to the general workflow.
        try:
            self.workflow_version, self.workflow = fs_init.utils.read_workflow_markdown(
                self.WORKFLOW_PATH
            )
        except Exception as e:
            print(
                f"warning: could not load {self.WORKFLOW_PATH} "
                f"({e}); using general thread workflow"
            )
            self.workflow_version, self.workflow = fs_init.utils.read_workflow_markdown(
                Path(__file__).parent / "general_thread_workflow.md"
            )

        # Startup consistency check: report any rejected-but-active
        # or overlapping threads. Runs in dry-run mode (the
        # default), so it only reports — call
        # enforce_thread_consistency with dry_run=False to actually
        # retire threads.
        self.evaluation.enforce_thread_consistency()

    def get_rag(self, rag_name, time_field=None, reset=False):

        source_backend = ChromaBackend.from_registry(
            self.name,
            rag_name, 
        )

        if reset:
            source_backend.reset()

        if time_field:

            source_rag = RAGStore(
                source_backend, 
                embeddings, 
                time_field=time_field,
            )
        else:
            source_rag = RAGStore(
                source_backend, 
                embeddings, 
            )

        source_storage = LayerStorage(
            rag=source_rag,
            llm_backend_name = self.llm_backend_name
        )

        return source_storage


    def update_disc_data(self):
        """
        Update Disc-owned indexes and metadata from the datasource.
        """
        pass

    def stats(self):
        """
        Return summary statistics.
        """
        pass

    #
    # transcript discovery
    #

    def query_transcripts(
        self,
        query=None,
        metadata_filter=None,
        limit=20,
    ):
        """
        Search datasource transcripts.
        """
        pass

    def get_transcript(
        self,
        transcript_id,
    ):
        """
        Convenience wrapper around datasource.

        Turn content arrives normalized: DataSourceBase.get_transcript
        normalizes every record's content, so this wrapper no longer
        does it — one owner, not two.
        """
        return self.datasource.get_transcript(transcript_id)

    def _log_id_for(self, transcript_id):
        """The log record id for a transcript id. The base: the id
        itself — the log record IS the transcript. SCOTUS overrides
        this to the docket (its log record is per-case, not
        per-argument)."""
        return transcript_id

    def _log_metadata_value(self, transcript_id, key):
        """One value from the transcript's log record metadata, or
        None.

        The registry's case-owned fields (display_name,
        event_desc) live in the log record's metadata, which
        get_transcript's meta does NOT carry — so every
        case-owned read goes through here, never a hand-rolled
        retrieve_log. _log_id_for maps the transcript id to its
        log record id. Only a non-empty string counts as stored;
        anything else reads as unset. Never raises: a missing
        record, or a datasource without retrieve_log, reads as
        None."""
        try:
            log_id = self._log_id_for(transcript_id)
            retrieve = getattr(self.datasource, "retrieve_log", None)
            if not callable(retrieve):
                return None
            log = retrieve({"id": log_id}) or {}
            value = (log.get("metadata") or {}).get(key)
            if isinstance(value, str) and value.strip():
                return value
            return None
        except Exception:
            return None

    def get_transcript_display_name(self, transcript_id):
        """Human name for a transcript, for the session to print
        when the user is deciding an asset config (the main thing
        being the transcript's or case's name). The stored display
        name first (the name the user chose for this transcript,
        read from the log record via _log_metadata_value), else
        the id itself — the base knows no per-project name field,
        so project engines override with the name their metadata
        carries (SCOTUS: case_name; House/Senate: hearing title;
        Earnings: company + quarter/year). Never raises: a
        display name must not break the asset flow, so any
        failure falls back to the id."""
        try:
            display = self._log_metadata_value(
                transcript_id, "display_name")
            if display:
                return display
        except Exception:
            pass
        return transcript_id

    #
    # thread generation
    #


    def gen_threads(
        self,
        transcript_id,
        search_budget='auto',
        ignore_tombstones=False,
        fresh=False,
    ):

        # Tombstone read: already searched exhaustively, found nothing.

        if ignore_tombstones is False:
            existing = self.get_threads(filter={"transcript_id": transcript_id})
            tombstones = [t for t in existing if not t.get("dialogue")]
            if tombstones:
                covered = {t.get("generator") for t in tombstones}
                if covered >= {gen.name for gen in self.thread_generators}:
                    return tombstones
                # Otherwise fall through to the graph: the uncovered
                # generators have never had their say on this transcript.
                # A single tombstone is per-generator, not per-transcript —
                # PAGP 65464e4e8b99df36 has two distinct tombstones,
                # one per generator.


        result = self.thread_search_graph.run(
            transcript_id,
            search_budget=search_budget,
            fresh=fresh,
            reset_yield=ignore_tombstones and not fresh,
        )


        viable = result.get("viable_threads", []) if result else []
        if viable:
            return viable

        # Tombstone write: only on exhaustive completion, never on a
        # budget cut-off — budget_exhausted means the search stopped
        # early, not that the transcript is fruitless.
        if result and result.get("completed_reason") in _EXHAUSTIVE_REASONS:
            _, transcript_meta = self.get_transcript(transcript_id)
            empties = []
            for gen in self.thread_generators:
                meta = dict(transcript_meta)
                meta["generator"] = gen.name
                empties.append(
                    gen_empty_thread(
                        meta, gen.id_doc_meta, transcript_id,
                    )
                )
            self.save_threads(empties)
            return empties

        return viable

    def _transcript_ids_for_update(self):
        """Every transcript id the datasource holds, most recent first,
        for the update sweep. The base returns the log record ids —
        for House and Earnings the log id IS the transcript id.
        SCOTUS overrides this: its log id is a docket, but a
        transcript is one argument (docket_date), and a case can hold
        several."""
        logs = self.datasource.retrieve_logs(sort_by="date", reverse=True)
        return [log["id"] for log in logs]

    def _free_turns(self, transcript_id, threads=None):
        """Turns in the transcript not yet used by any thread's
        dialogue — the room a new search has to find threads. Returns
        0 when the transcript is missing, or when tombstones cover
        every generator (gen_threads would return immediately without
        searching). Turn ids are compared as strings, so an int/str
        mismatch between the transcript and the thread store does not
        hide free turns. threads may be passed in (already fetched)
        to avoid re-reading the store; every thread counts, even a
        rejected one — its turns were consumed by the search."""
        if threads is None:
            threads = self.get_threads(
                filter={"transcript_id": (
                    lambda v, tid=transcript_id: str(v) == str(tid)
                )},
                sort_by=None,
            )
        if self.thread_generators:
            tombstone_gens = {t.get("generator") for t in threads
                              if not t.get("dialogue")}
            if tombstone_gens >= {g.name for g in self.thread_generators}:
                return 0
        result = self.get_transcript(transcript_id)
        if not result:
            return 0
        transcript, _ = result
        used = set()
        for t in threads:
            for rec in t.get("dialogue") or []:
                used.add(str(rec.get("id")))
        turn_ids = {str(rec.get("id")) for rec in transcript}
        return len(turn_ids - used)

    def _transcript_quality(self, threads, rejected_ids,
                            actions_by_thread, audio_ids, asset_ids):
        """Quality signal for a transcript: the mean score of its
        threads, discounted by the human rejection rate. No threads
        -> 5.0 (neutral, no evidence either way). A transcript whose
        evaluated threads were all human-rejected scores near 0 —
        don't bother. Floored at 0.1 so the weight stays positive
        (a zero weight would break the weighted pick)."""
        if not threads:
            return 5.0
        scores = [t.get("score") for t in threads
                  if t.get("score") is not None]
        mean = sum(scores) / len(scores) if scores else 5.0
        evaluated = 0
        rejected = 0
        for t in threads:
            stage = self.evaluation._stage_of(
                t["id"], actions_by_thread, audio_ids, asset_ids)
            if stage != "unreviewed":
                evaluated += 1
                if t["id"] in rejected_ids:
                    rejected += 1
        rate = rejected / evaluated if evaluated else 0.0
        return max(mean * (1.0 - rate), 0.1)

    def _pick_transcripts(self, ids, max_transcripts, min_free_turns,
                          recency_decay, rng):
        """Choose which transcripts to search. Eligible = at least
        min_free_turns free turns. Weight = quality x recency: the
        quality signal (mean score, discounted by the human
        rejection rate) times recency_decay ** position in the
        most-recent-first list, so quality and recency carry equal
        weight and neither dominates. The pick is a weighted random
        sample, not top-N — that is the coverage: lower-weight
        transcripts keep a real chance, so the night's set spans a
        range instead of concentrating on the few richest ones.
        Returns (chosen, no_room, errors). errors maps transcript
        id -> message for transcripts that could not be read or
        scored — a bad record is a per-item failure, never a reason
        to stop the pick; those transcripts never reach generation.
        """
        actions_by_thread, audio_ids, asset_ids, _ = \
            self.evaluation._stage_inputs()
        rejected_ids = self.evaluation._human_rejected_thread_ids()
        eligible = []
        no_room = []
        errors = {}
        for tid in ids:
            try:
                threads = self.get_threads(
                    filter={"transcript_id": (
                        lambda v, tid=tid: str(v) == str(tid)
                    )},
                    sort_by=None,
                )
                if self._free_turns(tid, threads) < min_free_turns:
                    no_room.append(tid)
                    continue
                quality = self._transcript_quality(
                    threads, rejected_ids, actions_by_thread,
                    audio_ids, asset_ids)
            except Exception as e:  # noqa: BLE001 - one bad transcript
                # must not stop the pick; the error is in the report
                errors[tid] = str(e)
                continue
            eligible.append((tid, quality))
        if max_transcripts is not None and len(eligible) > max_transcripts:
            weights = [quality * (recency_decay ** i)
                       for i, (_, quality) in enumerate(eligible)]
            chosen = _weighted_pick(
                [tid for tid, _ in eligible], weights,
                max_transcripts, rng)
        else:
            chosen = [tid for tid, _ in eligible]
        return chosen, no_room, errors

    def update(self, search_budget=2, dry_run=True,
               max_transcripts=10, min_free_turns=10,
               recency_decay=0.9, seed=None):
        """Daily update: refresh the datasource, then generate threads
        for the transcripts most worth searching. This is the cron
        job: new data in, new threads out — and max_transcripts is
        the only way new threads reach the user the next day, so the
        choice of transcripts is the choice of tomorrow's review.

        Calls self.datasource.update() — each datasource defines its
        own refresh+ingest steps (SCOTUS sweeps the current term,
        House / Earnings refresh the index then run incremental) —
        then picks transcripts to search from the datasource's list
        (most recent first).

        Room is free turns: the transcript's turn ids minus the turn
        ids already used by existing threads' dialogue. A transcript
        is eligible when it has at least min_free_turns free turns
        (default 10) and tombstones do not cover every generator.
        A transcript with some threads but plenty of free turns is
        eligible; a transcript with no threads but no room is not.
        gen_threads resumes the search (fresh=False), so it continues
        from where the last search left off rather than starting
        over.

        The pick weights quality and coverage equally. Weight =
        quality x recency, where quality is the mean score of the
        transcript's threads discounted by the human rejection rate
        (a transcript whose evaluated threads were all rejected
        scores near 0 — don't bother) and recency is
        recency_decay ** position in the most-recent-first list.
        The pick is a weighted random sample, not top-N — that is
        the coverage: lower-weight transcripts keep a real chance,
        so the night's set spans a range instead of concentrating
        on the few richest ones. max_transcripts caps the pick
        (default 10, a fixed cap; None means all eligible).
        seed makes the pick deterministic (for testing); None uses
        system randomness.

        Idempotent: a transcript that already has threads is NOT
        skipped just for having them — only for having no room — so
        a failed or partial run catches up the next day. It never
        re-generates or rescores threads that already exist (that is
        rescore_thread / global_thread_drop, run separately when the
        dictionary changes). A transcript whose generation fails is
        recorded in errors and does not stop the rest of the sweep.
        A transcript that cannot be read or scored at pick time is
        recorded in errors the same way, and never reaches
        generation.

        dry_run=True (default) changes nothing: it skips the
        datasource update and the generation, and reports the
        transcripts that would be chosen. dry_run=False runs the
        update and the generation. search_budget defaults to 2 (a
        small budget per transcript, so the daily run covers more
        transcripts instead of searching one exhaustively).
        Returns {updated, checked, generated, errors, skipped,
        no_room, would_generate, status} — updated is the datasource
        update's return value (None in dry run), generated maps
        transcript_id -> number of threads found, errors maps
        transcript_id -> error message, no_room lists the
        transcripts skipped for having too few free turns.
        """
        rng = random.Random(seed)
        if dry_run:
            ids = self._transcript_ids_for_update()
            chosen, no_room, errors = self._pick_transcripts(
                ids, max_transcripts, min_free_turns, recency_decay, rng)
            return {
                "updated": None,
                "checked": len(ids),
                "generated": {},
                "errors": errors,
                "would_generate": chosen,
                "no_room": no_room,
                "skipped": len(ids) - len(chosen),
                "status": "dry-run",
            }
        updated = self.datasource.update()
        generated = {}
        errors = {}
        ids = self._transcript_ids_for_update()
        chosen, no_room, pick_errors = self._pick_transcripts(
            ids, max_transcripts, min_free_turns, recency_decay, rng)
        errors.update(pick_errors)
        for tid in chosen:
            try:
                found = self.gen_threads(tid, search_budget=search_budget)
            except Exception as e:  # noqa: BLE001 - one bad transcript
                # must not stop the sweep; the error is in the report
                errors[tid] = str(e)
                continue
            generated[tid] = len(found) if found else 0
        return {
            "updated": updated,
            "checked": len(ids),
            "generated": generated,
            "errors": errors,
            "would_generate": [],
            "no_room": no_room,
            "skipped": len(ids) - len(chosen),
            "status": "done",
        }

    def get_diff_impact(self, proposal, sample_size=1, seed=None):
        """Impact analysis: what would change if a proposal were live.

        proposal: the record from disc.evaluation.record_proposal
        ({id, operation, reason, characteristic,
        characteristics_version, event_ids, changes, originating_notes,
        status}, plus entry and motivating_reasons for a create). The
        step-5 check is re-run (the proposal still applies cleanly
        to the live dictionary — from its changes for an edit, from
        its entry for a create, from its reason for a remove), and
        the hypothetical dictionary is rebuilt from the proposal
        with apply_characteristics_diff. The report has two parts.
        (1) The originating threads — the ones the proposal's notes
        are on, judged live vs hypothetical in their own section, so
        the report shows whether the change fixes the case that
        motivated it. (2) A random sample of the ACTIVE threads,
        excluding the originating transcripts (from the proposal's
        originating notes) — this part measures whether the change
        generalizes to threads it was not written for, and whether
        it breaks anything elsewhere; sample_size defaults to 1
        (DEBUG default, set 2026-11-18 to keep LLM use down while
        debugging — restore to 10 when done), and a population
        smaller than the requested size is taken whole, reporting the
        actual count. Each thread in both parts is judged twice with
        the real validator (same llm_call, live vs hypothetical
        dictionary) — 2 LLM calls per thread — and the scorer turns
        the booleans into totals. A flip is the proposal
        characteristic's boolean changing; the score delta follows
        from it and is recorded per thread as the consequence, not
        the criterion. A boolean that exists under only one
        dictionary is None in the entry and counts as False for the
        flip classification (a create gains the characteristic, a
        remove loses it). The report also counts threshold crossings
        — sampled threads whose viability changes — the
        score-effects measure a create or remove needs, since it
        rescales every thread's score. Read-only: changes no scores
        and no threads. Every entry carries the thread's dialogue
        and the full evaluation under each dictionary, so the report
        shows what was actually judged. Returns a DiffImpact
        (thread_evaluation.py).

        Weight-only proposals skip the LLM entirely: a weight
        change does not alter the scorer prompt (weights are not
        in it), so the booleans cannot change — the thread's
        stored score_elements serve for both dictionaries and the
        two scores are recomputed from them. A thread with no
        stored elements, or elements that no longer match the
        live dictionary, falls back to ONE LLM judge call, whose
        booleans serve for both dictionaries (the prompt is the
        same under both). A definition change (description,
        examples, create, remove) always re-judges twice, as
        before.
        """
        live = self.evaluation.characteristics
        version = self.evaluation.characteristics_version
        operation = proposal.get("operation", "edit")
        if operation == "file":
            # The whole file is the proposal: the stored dictionary
            # is the hypothetical one. The staleness guard is the
            # same as implement's — a file drafted against an older
            # dictionary is re-proposed, not judged.
            if version != proposal.get("characteristics_version"):
                raise ValueError(
                    f"stale proposal: built against characteristics v"
                    f"{proposal.get('characteristics_version')}, live is "
                    f"v{version} — re-propose against v{version}")
            hypo = proposal["new_dictionary"]
            changed = [c["characteristic"]
                       for c in proposal.get("changes") or []]
            char = None
        else:
            if operation == "edit":
                changes = [{"field": c["field"], "action": c["action"],
                            "value": c["value"]} for c in proposal["changes"]]
                check_characteristics_change(
                    live, proposal["reason"], changes, version,
                    event_ids=proposal.get("event_ids") or [],
                    characteristic=proposal["characteristic"])
            elif operation == "create":
                check_characteristics_change(
                    live, operation="create",
                    entry={**(proposal.get("entry") or {}),
                           "name": proposal["characteristic"]},
                    characteristics_version=version,
                    event_ids=proposal.get("event_ids") or [])
            elif operation == "remove":
                check_characteristics_change(
                    live, proposal["reason"], None, version,
                    operation="remove", event_ids=proposal.get("event_ids") or [],
                    characteristic=proposal["characteristic"])
            else:
                raise ValueError(f"unknown operation: {operation!r}")
            hypo = apply_characteristics_diff(live, proposal)
            char = proposal["characteristic"]
            changed = [char]
        scorer_live = ThreadScorer(characteristics=live)
        scorer_hypo = ThreadScorer(characteristics=hypo)
        weight_only = _is_weight_only_proposal(proposal)

        def judge(thread):
            dialogue = thread.get("dialogue") or []
            dialogue_str = "\n".join(
                f"{r.get('speaker', '?')}: {r.get('content', '')}"
                for r in dialogue)
            if weight_only:
                # The scorer prompt carries no weights, so it is
                # identical under both dictionaries and the LLM's
                # booleans cannot change. Reuse the thread's
                # stored score_elements — no LLM call, just the
                # two score recomputes. A thread with no stored
                # elements, or elements that no longer match the
                # live dictionary (a missing/unknown characteristic
                # or a non-bool value fails the scorer's own
                # validation), falls back to ONE LLM judge call:
                # its booleans serve for both dictionaries, since
                # the prompt is the same under both.
                elements = thread.get("score_elements")
                if elements is not None:
                    try:
                        scorer_live.score_thread_elements(elements)
                    except ValueError:
                        elements = None
                if elements is not None:
                    positives = [n for n, e in live.items()
                                 if e.get("polarity") == "positive"]
                    qualified = any(elements.get(n) for n in positives)
                    live_out = {"characteristics": elements,
                                "qualified": qualified}
                    hypo_out = live_out
                else:
                    out = dialogue_is_interesting(
                        dialogue_str, self.llm_call, characteristics=live)
                    live_out = hypo_out = out
            else:
                live_out = dialogue_is_interesting(
                    dialogue_str, self.llm_call, characteristics=live)
                hypo_out = dialogue_is_interesting(
                    dialogue_str, self.llm_call, characteristics=hypo)
            live_b = live_out["characteristics"].get(char)
            hypo_b = hypo_out["characteristics"].get(char)
            flipped = [n for n in changed
                       if bool(live_out["characteristics"].get(n))
                       != bool(hypo_out["characteristics"].get(n))]
            live_score, _ = scorer_live.score_thread_elements(
                live_out["characteristics"])
            hypo_score, _ = scorer_hypo.score_thread_elements(
                hypo_out["characteristics"])
            return {"thread_id": thread["id"],
                    "transcript_id": thread.get("transcript_id"),
                    "thread_title": thread.get("thread_title", ""),
                    "quote": thread.get("quote", ""),
                    "dialogue": dialogue,
                    "live_boolean": live_b, "hypothetical_boolean": hypo_b,
                    "flipped": flipped,
                    "live_score": live_score,
                    "hypothetical_score": hypo_score,
                    "live_characteristics": live_out["characteristics"],
                    "hypothetical_characteristics": hypo_out["characteristics"],
                    "live_qualified": live_out["qualified"],
                    "hypothetical_qualified": hypo_out["qualified"]}

        originating_threads = []
        seen = set()
        for note in proposal.get("originating_notes") or []:
            tid = note.get("thread_id")
            if tid in seen:
                continue
            seen.add(tid)
            thread = self.get_thread(tid)
            if thread is not None:
                originating_threads.append(thread)
        originating = [judge(t) for t in originating_threads]
        excluded = {t.get("transcript_id") for t in originating_threads}
        population = [t for t in self.get_threads(filter={"active": True},
                                                  sort_by=None)
                      if t.get("transcript_id") not in excluded]
        rng = random.Random(seed)
        n = min(sample_size, len(population))
        sampled = rng.sample(population, n) if n else []
        newly_true, newly_false, unchanged = [], [], []
        changed_entries = []
        for thread in sampled:
            entry = judge(thread)
            if operation == "file":
                # No single boolean to classify by: a thread counts
                # as changed when at least one changed
                # characteristic's boolean moved, and the entry
                # carries which ones.
                if entry["flipped"]:
                    changed_entries.append(entry)
                else:
                    unchanged.append(entry)
            else:
                live_b = bool(entry["live_boolean"])
                hypo_b = bool(entry["hypothetical_boolean"])
                if not live_b and hypo_b:
                    newly_true.append(entry)
                elif live_b and not hypo_b:
                    newly_false.append(entry)
                else:
                    unchanged.append(entry)
        return DiffImpact(
            proposal_id=proposal["id"], operation=operation,
            reason=proposal["reason"],
            characteristic=char, characteristics_version=version,
            sample_size=len(sampled), seed=seed,
            excluded_transcripts=sorted(excluded),
            newly_true=newly_true, newly_false=newly_false,
            unchanged=unchanged, originating=originating,
            changed=changed_entries, changed_characteristics=changed,
            threshold=self.evaluation.viability_threshold)


    #
    # thread discovery
    #

    def get_threads(self, filter=None, sort_by='date', reverse=False):
        fpath = Path(self.fpath_threads)

        if not fpath.exists():
            fpath.parent.mkdir(parents=True, exist_ok=True)
            self.fs.write_json(fpath, [])

        threads = self.fs.read_json(
            self.fpath_threads
        )


        if filter:
            threads = self.fs.utils.filter_records(threads, filter)


        if sort_by is not None:

            def _key(rec):
                value = self.fs.utils._metadata_value(rec, sort_by)
                if value is None:
                    return None
                if sort_by == "date":
                    return self.fs.utils._parse_date(value, rec.get("id"), sort_by)
                return value
            valued = []
            missing = []
            for rec in threads:
                key = _key(rec)
                if key is None:
                    missing.append(rec)
                else:
                    valued.append((key, rec))
            valued.sort(key=lambda pair: pair[0], reverse=reverse)
            threads = [rec for _, rec in valued] + missing



        return(threads)
        

    def get_thread(
        self,
        thread_id,
    ):
        threads = self.fs.read_json(
            self.fpath_threads
        )
        
        return self.fs.utils.get_record(threads, 'id', thread_id)

    def _transcript_title(self, thread):
        """Best human title for a thread's transcript.

        The stored display name first (the name the user chose
        for this transcript), then the transcript metadata via
        the datasource (case name, title, company, name —
        whichever the project carries), then falls back to the
        thread's own title-ish fields, then the transcript_id.
        Best-effort: any failure returns None and the formatter
        falls back to the transcript_id.
        """
        transcript_id = thread.get("transcript_id")
        if transcript_id:
            try:
                display = self._log_metadata_value(
                    transcript_id, "display_name")
            except Exception:
                display = None
            if display:
                return display
        get_metadata = getattr(self.datasource, "get_metadata", None)
        if callable(get_metadata) and transcript_id:
            try:
                meta = get_metadata(transcript_id)
            except Exception:
                meta = None
            if isinstance(meta, dict):
                for field in ("case_name", "title", "company", "name"):
                    value = meta.get(field)
                    if isinstance(value, str) and value.strip():
                        return value
        return None

    def format_thread(self, thread, title=None):
        """Render one thread as readable text.

        thread is a thread dict or a thread id. Shows the id, the
        transcript title (from the metadata when available, else the
        transcript_id), the quote, and the dialogue as SPEAKER:
        content lines. Pass title to override the resolved title.
        """
        if isinstance(thread, str):
            thread = self.get_thread(thread)
            if not thread:
                raise ValueError(f"format_thread: no thread with id {thread!r}")
        if title is None:
            title = self._transcript_title(thread)
        return _format_thread(thread, title=title)

    def format_threads(self, threads, title_fn=None):
        """Render a list of threads as readable text.

        threads is a list of thread dicts (or ids). title_fn, when
        given, is a callable taking a thread and returning a title
        string (or None); otherwise each thread's title is resolved
        from its transcript metadata. Threads are separated by a
        divider line.
        """
        resolved = []
        for t in threads:
            if isinstance(t, str):
                t = self.get_thread(t)
                if not t:
                    raise ValueError(f"format_threads: no thread with id {t!r}")
            resolved.append(t)
        if title_fn is None:
            title_fn = self._transcript_title
        return _format_threads(resolved, title_fn=title_fn)

    def expand_dialogue(self, thread_id, expand_chars=2000):
        thread = self.get_thread(thread_id)
        transcript, _ = self.datasource.get_transcript(thread["transcript_id"])
        return _expand_dialogue_records(thread["dialogue"], transcript, expand_chars=expand_chars)

    @modify_method("MODIFY_THREAD_SCHEMA")
    def modify_thread(
        self,
        thread_id,
        changes,
        replace=False,
    ):

        """
        Apply edit transactions to a thread dict, return a new thread.

        Each transaction: {"field": ..., "action": ..., "value": ...}
        Applied in order to a working copy; any rule violation raises
        ModifyError and the original thread is left untouched.
        See modify_thread.describe() for the full field/action
        vocabulary.

        If a batch changes the dialogue and a pre-existing quote no
        longer fits inside any single record, the quote (and
        quote_reason) auto-clear. If the quote was set in that same
        batch, an orphaned quote is a ModifyError.

        quote_reason has no action of its own — it auto-clears when
        the quote changes, is cleared, or is orphaned by dialogue
        edits. The transcript's `title` field (e.g. the House hearing
        title, carried on the thread via metakeys) is not modifiable —
        the editable headline is `thread_title`.
"""

        thread = self.get_thread(thread_id)
    
        if not thread:
            print('no thread id')
            
            return None
    
        transcript,_ = self.datasource.get_transcript(
            thread['transcript_id']
        )
    
    
        new_thread = _modify_thread(
            thread,
            changes,
            transcript=transcript,
            tag_min=3,
            tag_max=32,
            note_min=1,
            note_max=500,
            title_min=3,
            title_max=120,
            quote_threshold=0.8
        )

        # Did the audio-affecting fields actually change? The clips
        # are cut from the dialogue/quote, so only a change to one
        # of those makes the cached audio stale. A tags, notes,
        # thread_title, or active change leaves the audio alone.
        # (Compare the working copy against the original — a no-op
        # dialogue/quote transaction doesn't count.)
        audio_stale = (
            new_thread.get('dialogue') != thread.get('dialogue')
            or new_thread.get('quote') != thread.get('quote')
        )

        if replace:
            new_thread = self.replace_thread(thread_id, new_thread)

            save_changes = {
                'id':thread_id,
                'changes':changes,
                # The last-modification time, for the modified
                # review (sorted most recent first). Upsert
                # overwrites it, so re-modifying refreshes it;
                # entries written before this stamp sort last.
                'modified_at': datetime.now(timezone.utc).isoformat(),
            }
            
            self.fs.upsert_json_records(
                self.fpath_threads_edits,
                [save_changes],
                key="id",
            )

            # A modification can grow the dialogue to incorporate turns
            # that belong to another thread in the same transcript.
            # That thread is now redundant — its content is already
            # covered by this pursued thread — so the evaluation layer
            # rejects it with the universal overlaps_pursued reason.
            # Only runs on a persisted modification (replace=True); a
            # preview (replace=False) changes nothing in the store.
            rejected = self.evaluation.reject_overlapping_threads(new_thread)
            if rejected:
                print(
                    "rejected overlapping threads: "
                    + ", ".join(e["thread_id"] for e in rejected)
                )

            # A dialogue/quote change makes this thread's cached
            # audio stale, so delete it and let it regenerate fresh
            # on the next get_or_gen_thread_audio_paths. Only on a
            # persisted modification (replace=True); a preview
            # changes nothing in the store, so its audio stays
            # valid. (Clips whose metadata lacks a thread_id —
            # older clips — are not matched; see clear_audio_cache.)
            if audio_stale:
                deleted = self.clear_audio_cache(
                    thread_id=thread_id, dry_run=False
                )
                if deleted:
                    print(
                        "deleted stale audio clips: "
                        + ", ".join(deleted)
                    )

        return(new_thread)

    def rescore_thread(self, thread_id):
        """Re-judge and re-score one thread against the current characteristics dictionary.

        The dictionary evolves, so a thread's stored score goes stale.
        This re-runs the scorer: the LLM judges each characteristic
        under the current definitions (one repair retry for missing
        fields), then the score, elements, reasons, and breakdown are
        recomputed and persisted. It also stamps the thread with the
        characteristics version it was scored under, so stale threads
        are findable — a thread whose characteristics_version is older
        than the live dictionary needs a rescore.

        Judges against the characteristics the engine was built with:
        re-import the engine after a dictionary change, or the rescore
        uses the old definitions (no hot-reload).

        Returns the updated thread, or None if the thread is missing.
        A rescore that drops a thread below threshold updates the score
        only — it does not change active/stage; rejection stays a
        separate decision. A scorer failure raises loud (the stored
        score is left untouched).
        """
        thread = self.get_thread(thread_id)

        if not thread:
            print('no thread id')

            return None

        score_dict = self.thread_search_graph.thread_scorer.score(
            thread, self.llm_call)
        thread.update(score_dict)
        thread["characteristics_version"] = self.CHARACTERISTICS_VERSION
        self.save_threads([thread])
        return thread

    def global_thread_drop(self, dry_run=True,
                           keep_rejected=True, keep_manual=True,
                           keep_deferred=True, keep_viewed_days=7):
        """Global thread drop: keep threads with progress, delete the
        rest, and clear their search state. Step 1 of a rebuild —
        regeneration is disc.update(), not this method.

        The dictionary evolves, so the store goes stale — most stored
        threads are unreviewed candidates with no investment in them.
        Instead of re-judging every stale thread (rescore_thread, one
        at a time), this keeps the threads that have earned their keep
        and deletes the rest. The nightly update() then regenerates
        threads for the dropped transcripts, picking them by room and
        by quality x recency (10 a night by default), so the rebuild
        is spread out and the best transcripts come back first —
        instead of one massive fresh sweep that regenerates
        everything at once.

        A thread is kept if ANY of:
          - it has an asset or an audio clip (downstream work exists)
          - it is modified (an entry in edits.json)
          - it is referenced by a proposal's originating notes — the
            evidence for a dictionary change; deleting it leaves the
            proposal referencing nothing. Always kept.
          - it was rejected by a HUMAN and keep_rejected (default
            True) — a quality reason or a note. A thread the system
            retired for overlap (overlaps_pursued) is NOT human
            intervention and is not kept for being rejected.
          - it was deferred by a human and keep_deferred (default
            True)
          - it is manual and keep_manual (default True)
          - it was viewed within the last keep_viewed_days days
            (default 7) — a thread a human has started on but not
            decided yet, e.g. a batch left half-finished. Viewing
            alone is the weakest keep: it sits last in the chain,
            so a viewed thread with an asset, audio, an edit, a
            proposal, or a decision is kept for that instead. Pass
            keep_viewed_days=0 to turn the keep off.

        The first four are structural — deleting one orphans another
        data object (an asset, a clip, an edit record, a proposal).
        The last three are human decisions: set the flag False to
        delete those threads too. Their evaluation events stay in the
        log, orphaned but tolerated; the decision itself is lost. The
        keep check is on the underlying sets and actions, not the
        stage: a thread with an asset that was also rejected stages
        as "rejected", but it is still kept for the asset, and a
        thread the system retired for overlap is not kept just
        because its stage is "rejected".

        Deleting the threads is not enough: the graph's saved search
        state for an affected transcript still records the old
        search (which turns were used, a possibly exhausted
        frontier), so a later update() resuming from it would miss
        the freed turns. This also deletes the state file for each
        affected transcript, so the next gen_threads seeds fresh
        from the transcript minus the threads that remain — a true
        re-search, with no need for fresh=True or ignore_tombstones.
        Tombstones are deleted with the rest (they are not in any
        keep set), so there is no tombstone early-return to skip.

        dry_run=True (default) reports what would happen and changes
        nothing. dry_run=False deletes the threads and their state
        files. Returns {total, kept, deleted, keep_reasons,
        deleted_ids, affected_transcripts, state_files_deleted,
        retired_overlaps, status}. Finish the rebuild with
        disc.update() — it generates threads for the dropped
        transcripts (they now have room) and picks them by
        quality, so the best ones come back first.

        Before the keep pass, the drop retires overlapping
        threads (enforce_thread_consistency): an overlap retired
        here is not kept for being rejected — overlaps_pursued
        is a system reason, not a human decision — so it is
        deleted with the rest unless another keep holds it (a
        retired modified thread, for instance, is kept for the
        edit and survives as inactive). The pass runs dry on a
        dry run, so the dry-run report lists what would be
        retired without changing anything.
        """
        ev = self.evaluation
        # Retire overlaps first, so the drop sees the store as
        # it will be. The pass runs dry on a dry run.
        consistency = ev.enforce_thread_consistency(dry_run=dry_run)
        retired_overlaps = [r["thread_id"]
                            for r in consistency["retired"]]
        threads = self.get_threads(sort_by=None)
        # One read of the stage inputs, shared across threads — the
        # same pattern the slice methods use (thread_stage re-reads
        # the stores per call, which is too slow for a whole-store
        # pass).
        actions, audio_ids, asset_ids, modified_ids = ev._stage_inputs()
        proposal_ids = ev._proposal_thread_ids()
        human_rejected_ids = ev._human_rejected_thread_ids()
        viewed_ids = ev._recently_viewed_thread_ids(keep_viewed_days)
        keep, delete_ids, affected = {}, [], set()
        for t in threads:
            tid = t["id"]
            if tid in asset_ids:
                keep[tid] = "asset_generated"
            elif tid in audio_ids:
                keep[tid] = "audio_generated"
            elif tid in modified_ids:
                keep[tid] = "modified"
            elif tid in proposal_ids:
                keep[tid] = "proposal"
            elif tid in human_rejected_ids and keep_rejected:
                keep[tid] = "rejected"
            elif "defer" in actions.get(tid, set()) and keep_deferred:
                keep[tid] = "deferred"
            elif _is_manual_thread(t) and keep_manual:
                keep[tid] = "manual"
            elif tid in viewed_ids:
                keep[tid] = "viewed"
            else:
                delete_ids.append(tid)
                affected.add(t.get("transcript_id"))

        keep_reasons = {}
        for reason in keep.values():
            keep_reasons[reason] = keep_reasons.get(reason, 0) + 1
        report = {
            "total": len(threads),
            "kept": len(keep),
            "deleted": len(delete_ids),
            "keep_reasons": keep_reasons,
            "deleted_ids": delete_ids,
            "affected_transcripts": sorted(affected, key=str),
            "state_files_deleted": [],
            "retired_overlaps": retired_overlaps,
            "status": "dry-run" if dry_run else "done",
        }
        if dry_run:
            return report
        if delete_ids:
            self.remove_threads(thread_ids=delete_ids, dry_run=False)
        # Clear the saved search state for the affected transcripts,
        # so the next gen_threads (via update()) seeds fresh from
        # the transcript minus the threads that remain. State is
        # just search progress; deleting it loses nothing.
        state_dir = Path(self.thread_search_graph.dpath_state)
        for transcript_id in sorted(affected, key=str):
            state_path = state_dir / f"{transcript_id}.json"
            if state_path.exists():
                state_path.unlink()
                report["state_files_deleted"].append(transcript_id)
        return report

    def replace_thread(
        self,
        thread_id,
        new_thread
    ):
        thread = self.get_thread(thread_id)
    
        if not thread:
            print('no thread id')
            
            return None

        if new_thread['id'] != thread_id:
            print('thread id is not in new thread')
            return None

        self.fs.upsert_json_records(
            self.fpath_threads,
            [new_thread],
            key="id",
        )

        print('successfully replaced thread')

        thread = self.get_thread(thread_id)

        return(thread)

    def save_thread(self, new_thread):

        self.fs.upsert_json_records(
            self.fpath_threads,
            [new_thread],
            key="id",
        )

    def save_threads(self, new_threads):
    
        self.fs.upsert_json_records(
            self.fpath_threads,
            new_threads,
            key="id",
        )

    def remove_threads(self, transcript_id=None, thread_ids=None, dry_run=True):
        """Delete threads from the threads file.

        Scope (exactly one):
        - transcript_id: every thread with that transcript_id.
        - thread_ids: the threads with those ids (a list — a bare
          string raises).
        Neither / both given raises ValueError — there is no
        delete-everything scope.

        Transcript ids are compared as str (they can be stored as
        int or str). dry_run=True (default) only reports what
        would be removed. Returns a dict {transcript_id /
        thread_ids, removed_ids, kept_count, status} with status
        "would-remove" / "removed" / "none-found".

        Only the threads file is rewritten. Evaluation events for
        removed threads are orphaned (never read again); graph
        state keeps its tombstones (regenerate with fresh=True or
        ignore_tombstones=True); audio clips and assets stay on
        disk (see clear_audio_cache).
        """
        if transcript_id is not None and thread_ids is not None:
            raise ValueError(
                "remove_threads: pass at most one of "
                "transcript_id / thread_ids"
            )
        if transcript_id is None and thread_ids is None:
            raise ValueError(
                "remove_threads: pass transcript_id or thread_ids"
            )

        all_threads = self.get_threads(sort_by=None)
        if transcript_id is not None:
            tid = str(transcript_id)
            doomed = [t for t in all_threads if str(t.get("transcript_id")) == tid]
            scope = {"transcript_id": transcript_id}
        else:
            if isinstance(thread_ids, str):
                raise ValueError(
                    "remove_threads: thread_ids must be a list of "
                    "ids — pass [thread_id] for a single thread"
                )
            wanted = set(thread_ids)
            doomed = [t for t in all_threads if t.get("id") in wanted]
            scope = {"thread_ids": list(thread_ids)}

        removed_ids = [t.get("id") for t in doomed]
        if not removed_ids:
            return {
                **scope,
                "removed_ids": [],
                "kept_count": len(all_threads),
                "status": "none-found",
            }

        if dry_run:
            return {
                **scope,
                "removed_ids": removed_ids,
                "kept_count": len(all_threads) - len(removed_ids),
                "status": "would-remove",
            }

        doomed_ids = set(removed_ids)
        keep = [t for t in all_threads if t.get("id") not in doomed_ids]
        self.fs.write_json(self.fpath_threads, keep)
        return {
            **scope,
            "removed_ids": removed_ids,
            "kept_count": len(keep),
            "status": "removed",
        }


    def add_manual_thread(
        self,
        transcript_id,
        dialogue,
        quote,
        thread_id=None,
        quote_reason=None,
        center_of_gravity=None,
        thread_title=None,
        tags=None,
        notes=None,
    ):
        """Add a manually specified thread to the store, return its id.

        A manual thread is one the user specified directly (dialogue +
        quote) instead of one the search discovered. Minimal inputs:
        transcript_id, dialogue (list of {id, speaker, content}), and
        quote. The id is deterministic — sha256[:16] over the
        transcript id + sorted dialogue turn ids — unless thread_id is
        given, which reconstructs a thread that already has an id
        (e.g. one from an old-project asset).

        The quote must be a verbatim span of one dialogue record;
        raises ValueError otherwise. The dialogue must also correspond
        to the transcript: every record needs a matching transcript
        record (by turn id first, then by content, at the restore
        bar); raises ValueError naming the first unmatched record.
        Upserts by id, so re-adding the same dialogue is a no-op.
        thread_title is the thread's own headline (optional); when
        omitted it is "" and can be set later via modify_thread or
        backfill_thread_titles. It is NOT auto-generated here — a
        manual thread is user-specified.
        Does NOT retire overlapping threads or generate audio — the
        caller does that (see evaluation.reject_overlapping_threads
        and get_or_gen_thread_audio_paths).
        """
        if not dialogue:
            raise ValueError("add_manual_thread: dialogue is empty")
        if not quote:
            raise ValueError("add_manual_thread: quote is empty")
        for record in dialogue:
            if "id" not in record or "content" not in record:
                raise ValueError(
                    "add_manual_thread: every dialogue record needs "
                    "'id' and 'content'"
                )
        if not any(quote in record["content"] for record in dialogue):
            raise ValueError(
                "add_manual_thread: quote is not a verbatim span of "
                "one dialogue record"
            )

        # The dialogue must correspond to the transcript: every record
        # needs a matching transcript record (by turn id first, then by
        # content). Catches dialogue from an old project whose turns
        # were renumbered, re-segmented, or dropped in the new
        # transcript. Raises ValueError naming the first unmatched
        # record.
        transcript, _ = self.get_transcript(transcript_id)
        _verify_dialogue_against_transcript(dialogue, transcript)

        if thread_id is None:
            thread_id = _manual_thread_id(
                transcript_id, [record["id"] for record in dialogue]
            )

        thread = {
            "id": thread_id,
            "transcript_id": transcript_id,
            "dialogue": dialogue,
            "quote": quote,
            "quote_reason": (
                quote_reason if quote_reason is not None else "manual thread"
            ),
            "center_of_gravity": (
                center_of_gravity if center_of_gravity is not None else quote
            ),
            "thread_title": thread_title if thread_title is not None else "",
            "tags": list(tags) if tags is not None else [],
            "notes": list(notes) if notes is not None else [],
            "active": True,
        }
        self.save_threads([thread])
        return thread_id

    def backfill_thread_titles(self, transcript_id=None, thread_ids=None, dry_run=True):
        """Generate titles for threads that lack one, via the title stage.

        Scope: at most one of transcript_id / thread_ids; neither means
        every thread in the store without a title. thread_ids is a list
        of ids — a bare string raises. Only threads whose
        thread_title is missing or empty are titled; threads that
        already have one are skipped. dry_run=True (default) only
        reports what would be titled — no LLM calls.

        The title comes from the same title stage the generators use
        (the first generator that has one), so the prompt — including
        any project guidance/examples bound into it — matches new
        threads. The dialogue is rendered the same way generation
        renders it, and the thread's center_of_gravity is passed as
        the grounding context. A thread whose title call fails is
        reported as "failed: ..." and the rest still run. Returns a
        list of {thread_id, title, status}.
        """
        if transcript_id is not None and thread_ids is not None:
            raise ValueError(
                "backfill_thread_titles: pass at most one of "
                "transcript_id / thread_ids"
            )

        title_func = None
        for gen in self.thread_generators:
            for stage in getattr(gen, "stages", []) or []:
                if stage.get("name") == "title":
                    title_func = stage.get("func")
                    break
            if title_func is not None:
                break
        if title_func is None:
            raise ValueError(
                "backfill_thread_titles: no generator has a 'title' stage"
            )

        results = []
        if thread_ids is not None:
            if isinstance(thread_ids, str):
                raise ValueError(
                    "backfill_thread_titles: thread_ids must be a "
                    "list of ids — pass [thread_id] for a single thread"
                )
            threads = []
            for tid in thread_ids:
                thread = self.get_thread(tid)
                if thread is None:
                    results.append(
                        {"thread_id": tid, "title": "", "status": "skipped: not found"}
                    )
                else:
                    threads.append(thread)
        elif transcript_id is not None:
            threads = self.get_threads(
                filter={"transcript_id": str(transcript_id)}, sort_by=None
            )
        else:
            threads = self.get_threads(sort_by=None)

        to_save = []
        for thread in threads:
            tid = thread.get("id")
            existing = thread.get("thread_title")
            if isinstance(existing, str) and existing.strip():
                results.append(
                    {"thread_id": tid, "title": existing, "status": "skipped: already titled"}
                )
                continue
            dialogue = thread.get("dialogue") or []
            if not dialogue:
                results.append(
                    {"thread_id": tid, "title": "", "status": "skipped: no dialogue"}
                )
                continue
            if dry_run:
                results.append(
                    {"thread_id": tid, "title": "", "status": "would-title"}
                )
                continue
            dialogue_text = "\n".join(
                f"{rec.get('id')}. {rec.get('speaker', '?')}: {rec.get('content', '')}"
                for rec in dialogue
            )
            try:
                resp = title_func(
                    dialogue_text,
                    self.llm_call,
                    thread.get("center_of_gravity") or None,
                )
                title = (resp or {}).get("title", "") or ""
            except Exception as e:
                results.append(
                    {"thread_id": tid, "title": "", "status": f"failed: {e!r}"}
                )
                continue
            if not (isinstance(title, str) and title.strip()):
                results.append(
                    {"thread_id": tid, "title": "", "status": "failed: empty title"}
                )
                continue
            thread["thread_title"] = title
            to_save.append(thread)
            results.append({"thread_id": tid, "title": title, "status": "titled"})
        if to_save:
            self.save_threads(to_save)
        return results

    def repair_threads_from_transcript(self, transcript_id=None, thread_ids=None, dry_run=True):
        """Re-sync stored threads' dialogue against the current transcript.

        Use after re-processing a transcript (e.g. the McNAMARA
        speaker-split fix, a reingest). No LLM, no regeneration —
        thread ids, scores and evaluation events are untouched when
        the turn ids are unchanged. When the re-process shifted the
        turn ids, the repair falls back to aligning the old dialogue
        against the new transcript as two sequences (see
        _repair_threads_from_transcript): one placement anchors the
        thread, turns outside it are dropped, and a thread whose
        placement covers less than half its dialogue raises instead
        of guessing.

        Scope: at most one of transcript_id / thread_ids; neither means
        every thread in the store. thread_ids is a list of ids (a
        single thread is thread_ids=[thread_id] — a bare string
        raises). Threads are grouped by transcript and repaired
        against their own transcript. dry_run=True (default) only
        reports what would change. Returns a dict {scope,
        threads_changed, turns_changed, quotes_fixed,
        threads_remapped, turns_dropped, threads_errored, errors,
        status} with status "would-repair" / "repaired" /
        "no-changes" / "errors" ("errors" when nothing could be
        repaired because every thread errored). errors maps thread id
        -> message for threads that do not appear intact in the new
        transcript (a turn has no content match, or a quote fits
        nowhere, or a quote has no source record) — those threads
        are skipped, not repaired, and one bad thread no longer
        aborts the run. Only threads that actually changed
        are written, and only when dry_run is False. In dry-run mode
        the dict also carries "repaired_threads": the would-be-saved
        thread dicts, so the remap can be inspected (e.g.
        disc.format_thread(result["repaired_threads"][0])) before
        applying it.

        Raises ValueError (fail loud) if a thread id is not found.
        """
        if transcript_id is not None and thread_ids is not None:
            raise ValueError(
                "repair_threads_from_transcript: pass at most one of "
                "transcript_id / thread_ids"
            )

        if thread_ids is not None:
            if isinstance(thread_ids, str):
                raise ValueError(
                    "repair_threads_from_transcript: thread_ids must be a "
                    "list of ids — pass [thread_id] for a single thread"
                )
            threads = []
            for tid in thread_ids:
                thread = self.get_thread(tid)
                if thread is None:
                    raise ValueError(
                        f"repair_threads_from_transcript: no thread {tid!r}"
                    )
                threads.append(thread)
            scope = {"thread_ids": thread_ids}
        elif transcript_id is not None:
            threads = self.get_threads(
                filter={"transcript_id": str(transcript_id)}, sort_by=None
            )
            scope = {"transcript_id": transcript_id}
        else:
            threads = self.get_threads(sort_by=None)
            scope = {"transcript_id": None}

        by_transcript = {}
        for thread in threads:
            by_transcript.setdefault(thread.get("transcript_id"), []).append(thread)

        report = {"threads_changed": 0, "turns_changed": 0, "quotes_fixed": 0, "threads_remapped": 0, "turns_dropped": 0, "threads_errored": 0, "errors": {}}
        to_save = []
        for tid, group in by_transcript.items():
            try:
                result = self.get_transcript(tid)
                if not result:
                    raise ValueError(f"no transcript {tid!r}")
                transcript, _ = result
            except Exception as e:  # noqa: BLE001 - one unreadable
                # transcript must not stop the repair of the rest;
                # every thread on it is recorded, like a bad thread
                for thread in group:
                    report["threads_errored"] += 1
                    report["errors"][thread.get("id")] = str(e)
                continue
            # One thread at a time: a thread that does not appear
            # intact in the new transcript (orphaned quote, below-half
            # coverage) is recorded in errors and skipped, so it
            # cannot abort the repair of the rest — the same pattern
            # update() uses per transcript. The module function keeps
            # its fail-loud contract per thread.
            for thread in group:
                try:
                    repaired, group_report = _repair_threads_from_transcript(transcript, [thread])
                except ValueError as e:  # noqa: BLE001 - one bad thread must not stop the run
                    report["threads_errored"] += 1
                    report["errors"][thread.get("id")] = str(e)
                    continue
                for key in ("threads_changed", "turns_changed", "quotes_fixed", "threads_remapped", "turns_dropped"):
                    report[key] += group_report[key]
                if repaired[0] != thread:
                    to_save.append(repaired[0])

        if not to_save:
            status = "errors" if report["errors"] else "no-changes"
        elif dry_run:
            status = "would-repair"
        else:
            self.save_threads(to_save)
            status = "repaired"

        result = {"scope": scope, **report, "status": status}
        if dry_run and to_save:
            result["repaired_threads"] = to_save
        return result


    #
    # audio
    #

    def get_transcript_repr_audio(
        self,
        transcript_id
    ):
        
        transcript_record = self.datasource.retrieve_log({'id':transcript_id})

        transcript_reprs = transcript_record.get("_reprs",{})
    
        audio = transcript_reprs.get('audio','')        
        audio_id = transcript_reprs.get('audio_id','')
        
        status = {
            'audio':audio,
            'audio_id':audio_id,
        }
        
        return(status)

    def add_transcript_repr_audio(
        self,
        transcript_id,
        repr_audio,
    ):
        
        self.datasource.add_repr_audio(
            transcript_id, 
            repr_audio
        )

    def process_transcript_repr_audio(
        self,
        transcript_id,
        transcribe=True
    ):

        self.datasource.process_audio(
            transcript_id, 
            transcribe=transcribe
        )

    def has_transcription(self, transcript_id):
        """Whether a transcription exists for this transcript —
        the timed text the clipper reads. A pure check: it never
        downloads, transcribes, or heals anything, so it is safe
        to ask before deciding to transcribe. (It does NOT call
        get_transcript_repr_audio_paths: that method downloads
        and transcribes when the audio id is missing.)

        Web audio: the audio record's transcription_path names a
        file under the audio datasource's base dir. YouTube: the
        transcription is transcribed.json in the video's
        directory. Either way the file must actually be on disk
        — a pointer alone is not enough."""
        transcript_record = self.datasource.retrieve_log(
            {'id': transcript_id}
        )
        if not transcript_record:
            return False
        audio = transcript_record.get('_reprs', {}).get('audio', '')
        audio_id = transcript_record.get('_reprs', {}).get('audio_id', '')
        if not audio or not audio_id:
            return False
        if 'youtube' not in audio:
            audio_record = self.datasource.ds_audio_web.retrieve_log(
                {'id': audio_id}
            )
            if not audio_record:
                return False
            rpath_trans = audio_record.get('metadata', {}).get(
                'transcription_path', '').replace('./', '')
            if not rpath_trans:
                return False
            return Path(
                self.datasource.ds_audio_web.base_dir + rpath_trans
            ).exists()
        audio_record = self.datasource.ds_audio_yt.retrieve_log(
            {'id': audio_id}
        )
        if not audio_record:
            return False
        rpath = audio_record.get('metadata', {}).get(
            'video_id', '').replace('./', '')
        if not rpath:
            return False
        try:
            files = self.fs.utils.list_files(
                self.datasource.ds_audio_yt.base_dir / rpath)
        except OSError:
            return False
        return any('transcribed.json' in str(r) for r in files)

    def has_audio_source(self, transcript_id):
        """Whether the transcript has an audio source attached —
        the URL the audio is downloaded from (_reprs['audio']).
        A pure check: it never downloads or writes anything, so
        it is safe to ask before deciding to add one. (The audio
        being downloaded already is a different question — that
        is _reprs['audio_id'], set by process_audio.)"""
        transcript_record = self.datasource.retrieve_log(
            {'id': transcript_id}
        )
        if not transcript_record:
            return False
        return bool(
            (transcript_record.get('_reprs', {}) or {}).get('audio', '')
        )

    def transcribe(self, transcript_id):
        """Transcribe this transcript's audio the project way and
        return the transcription file path. Downloads the audio
        first when it is not there yet (that is what
        process_audio does with transcribe=True). Fails loud when
        there is no audio to transcribe, or the transcription
        still is not there afterwards."""
        result = self.datasource.process_audio(
            transcript_id, transcribe=True)
        if result is None:
            raise ValueError(
                f"no audio for {transcript_id!r} — nothing to transcribe")
        if not self.has_transcription(transcript_id):
            raise ValueError(
                f"transcription for {transcript_id!r} still missing "
                "after transcribing")
        return str(self.get_transcript_repr_audio_paths(
            transcript_id)['fpath_transcription'])

    def get_transcript_repr_audio_paths(
        self,
        transcript_id,
    ):

        transcript_audio_paths = {
            'fpath_audio':'',
            'fpath_transcription':'',
        }
        
        transcript_record = self.datasource.retrieve_log(
            {'id':transcript_id}
        )
        
        if not transcript_record:
            return transcript_audio_paths

        audio = transcript_record.get('_reprs',{}).get('audio','')
        audio_id = transcript_record.get('_reprs',{}).get('audio_id','')
        
        if not audio:
            print('repr audio not found')
            return transcript_audio_paths

        if not audio_id:

            self.process_transcript_repr_audio(
                transcript_id, 
                transcribe=True
            )

            status = self.get_transcript_repr_audio(transcript_id)
            audio_id = status['audio_id']
            

        if 'youtube' not in audio:

            audio_record = self.datasource.ds_audio_web.retrieve_log(
                {'id':audio_id}
            )

            if not audio_record:
                return transcript_audio_paths

            audio_meta = audio_record.get('metadata',{})

            rpath_audio = audio_meta.get('audio_path','').replace('./','')
            rpath_trans = audio_meta.get('transcription_path','').replace('./','')

            # Initialised: a record with no paths must read as
            # missing ('') instead of raising UnboundLocalError
            # below (a dropped pointer, not a broken call).
            fpath_audio = ''
            fpath_trans = ''

            if bool(rpath_audio):

                fpath_audio = self.datasource.ds_audio_web.base_dir + rpath_audio


            if bool(rpath_trans):

                fpath_trans = self.datasource.ds_audio_web.base_dir + rpath_trans

        else:

            audio_record = self.datasource.ds_audio_yt.retrieve_log(
                {'id':audio_id}
            )

            if not audio_record:
                return transcript_audio_paths

            rpath = audio_record['metadata']['video_id'].replace('./','')
            
            fpaths_audio = self.fs.utils.list_files(self.datasource.ds_audio_yt.base_dir / rpath)
            
            fpath_trans = next((r for r in fpaths_audio if 'transcribed.json' in str(r)),None)

            fpath_audio = next((r for r in fpaths_audio if '.mp3' in str(r)),None)     

        transcript_audio_paths['fpath_audio']=fpath_audio
        transcript_audio_paths['fpath_transcription']=fpath_trans

        
        return transcript_audio_paths

    def get_or_gen_thread_audio_paths(
        self,
        thread_id,
        force=False,
    ):
        """Return the thread's full + hook clip paths, generating
        them if missing. force=True re-cuts both clips from the
        current audio/transcript even when cached clips exist
        (e.g. the transcript was re-ingested and the timings
        changed but the dialogue text — and so the clip ids —
        did not)."""
        thread = self.get_thread(thread_id)
        transcript_id = thread['transcript_id']
        if not self.has_transcription(transcript_id):
            raise ValueError(
                f"no transcription for {transcript_id!r} — run "
                f"disc.transcribe({transcript_id!r}) first")
        transcript_audio_paths = self.get_transcript_repr_audio_paths(
            transcript_id
        )
        
        clip_response = au.get_or_create_clip(
            self.dpath_audio,
            self.name,
            thread['transcript_id'],
            thread['dialogue'],
            thread['quote'],
            transcript_audio_paths['fpath_audio'],
            transcript_audio_paths['fpath_transcription'],
            self.fs,
            clip_meta = {'thread_id':thread_id},
            verbose=False,
            force=force
        )
        
        return(clip_response)

    def clear_audio_cache(self, thread_id=None, transcript_id=None, dry_run=True):
        """Delete cached audio clips so they regenerate fresh.

        Scope (at most one):
        - thread_id: only the clips whose metadata thread_id matches.
        - transcript_id: only the clips for that transcript.
        - neither: all cached clips under dpath_audio.

        The Whisper *_transcript.json files are never deleted — they
        are the timing source, not clips. Clips are identified by
        their metadata (type "full" or "hook"); both the metadata
        JSON and the audio file are deleted. Clips whose metadata
        lacks a thread_id (older clips) are not matched by a
        thread_id scope. dry_run=True (default) only reports what
        would be deleted. Returns the list of deleted (or
        would-be-deleted) file paths as strings.
        """
        if thread_id is not None and transcript_id is not None:
            raise ValueError(
                "clear_audio_cache: pass at most one of "
                "thread_id / transcript_id"
            )

        dpath_audio = Path(self.dpath_audio)
        to_delete = []
        for meta_path in sorted(dpath_audio.rglob("*.json")):
            if meta_path.name.endswith("_transcript.json"):
                continue
            try:
                metadata = json.loads(meta_path.read_text())
            except Exception:
                continue
            if not isinstance(metadata, dict):
                continue
            if metadata.get("type") not in ("full", "hook"):
                continue
            if thread_id is not None and metadata.get("thread_id") != thread_id:
                continue
            if transcript_id is not None and str(
                metadata.get("transcript_id")
            ) != str(transcript_id):
                continue
            to_delete.append(meta_path)
            audio_path = metadata.get("audio_path")
            if audio_path:
                to_delete.append(Path(audio_path))

        to_delete = sorted({str(p) for p in to_delete if Path(p).exists()})
        if dry_run:
            return to_delete
        for p in to_delete:
            Path(p).unlink(missing_ok=True)
        return to_delete

    #
    # assets
    #

    def get_asset_info(self, thread_id):
        """Asset info records for a thread.

        Scans the asset info files under dpath_assets; each carries
        the thread_id it was built for. All three projects write
        asset_info.json now; quote_info.json is the old Earnings
        name, still scanned so existing Earnings assets resolve. One
        thread can have several assets (different configs render
        into different asset folders), so this returns a list of the
        parsed info dicts — empty when the thread has no assets. A
        single unreadable file is skipped, never fatal. Only NEW
        assets carry thread_id (the fix went in 2026-11-14); an
        older asset file without one is invisible here, so its
        thread's assets will not show up.
        """
        infos = []
        if not self.dpath_assets.exists():
            return infos
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in self.dpath_assets.rglob(name):
                try:
                    info = self.fs.read_json(fpath)
                except Exception:
                    continue
                if isinstance(info, dict) and info.get("thread_id") == thread_id:
                    infos.append(info)
        return infos

    def start_session(self):
        """Open a session (the doorway) over this disc.

        The session is the application layer — it owns the
        sitting's state (viewed threads, current thread/batch,
        pending prompt), the viewed-this-session gate, and
        applying transitions. It lives in thread_session.py,
        not here; this is only the factory, so a sitting is
        created from the disc it sits over. The import is lazy
        so this module never depends on the session module at
        import time. The free function start_session(disc) in
        thread_session.py does the same thing.
        """
        from thread_session import ThreadSession
        return ThreadSession(self)


# The class docstring is generated, not hand-written: it renders
# WORKFLOW (above) with live method signatures, so help(disc)
# always shows the current inputs. Set here, after the class
# exists, because rendering inspects the class's own methods.
# __doc__ is NOT inherited (a subclass with no docstring gets
# __doc__ = None), so each project engine sets its own __doc__
# to this at the end of its file.
DiscoveryEngineTranscript.__doc__ = _render_workflow_doc(DiscoveryEngineTranscript)

# Backwards-compatible alias (2026-11-26): the base class was
# DiscEngineTranscript. It is now DiscoveryEngineTranscript —
# the transcript kind of the DiscoveryEngine family, alongside
# the new DiscoveryEngineDocument. The old name still works so
# existing imports (per-source engines, harnesses, evaluation)
# keep running; new code should use DiscoveryEngineTranscript.
DiscEngineTranscript = DiscoveryEngineTranscript
