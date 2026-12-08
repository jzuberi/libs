
import copy
import re




def merge_by_speaker(rows):
    
    merged = []
    current = None

    for r in rows:
        if current is None:
            current = r.copy()
            continue

        if r["speaker_name"] == current["speaker_name"]:
            # merge text
            current["content"] += " " + r["content"]
            # update end time
            if('end_sec' in r.keys()):
                current["end_sec"] = r["end_sec"]
        else:
            merged.append(current)
            current = r.copy()

    if current:
        merged.append(current)

    # reindex ids
    for i, r in enumerate(merged, start=1):
        r["id"] = i

    return merged

def dialogue_is_question(dialogue: str, llm_call):
    """
    Classifier for whether a dialogue is an analyst question directed
    to a company representative on an earnings call, conference, or similar event.
    """

    PROMPT = f"""
You are determining whether a dialogue is a QUESTION
from an ANALYST to a COMPANY REPRESENTATIVE.

You are given the dialogue:

{dialogue}

### WHAT COUNTS AS A QUESTION

A dialogue IS a question if:

- The primary purpose is to obtain information.
- An analyst is asking management, executives, or company representatives something.
- The dialogue contains one or more direct questions.
- The dialogue is phrased as a request for explanation, clarification, outlook, expectations, reasoning, plans, performance, strategy, risks, or future developments.

Examples:
- "Can you talk about demand trends this quarter?"
- "What drove the margin improvement?"
- "How should we think about guidance next year?"
- "Could you elaborate on inventory levels?"
- "Why did revenue accelerate in Europe?"

### WHAT DOES NOT COUNT

A dialogue is NOT a question if:

- It is primarily an answer from management.
- It is commentary, narrative, or explanation without seeking information.
- It is an operator introduction or transition.
- It is a greeting, thank you, or closing remark.
- It consists mainly of statements, even if a question mark is absent or there is only a rhetorical phrase.

Examples:
- "Revenue grew 10% year over year due to strong demand."
- "Thanks for joining us today."
- "Let me provide some context on our strategy."
- "We expect margins to improve next quarter."

### TASK

Determine whether the dialogue is primarily an analyst question directed at a company representative.

Return JSON with:

{{
  "question": true or false,
  "reason": "short explanation"
}}
"""

    resp = llm_call(PROMPT)

    return {
        "question": getattr(resp, "question", False),
        "reason": getattr(resp, "reason", "")
    }

def dialogue_is_interesting(dialogue: str, llm_call, characteristics=None):
    """
    Classifier for whether a dialogue is worth pursuing as a thread.

    characteristics: {name: {"polarity": "positive"|"negative",
    "description": str, "examples": [str, str]}}. When supplied, the
    dialogue is judged against the thread characteristics dictionary
    (the generator binds its project's dictionary). When None, falls
    back to the legacy general-interest rubric, so existing callers
    that pass only (dialogue, llm_call) keep the old behavior.

    Returns {"qualified": bool, "reason": str,
             "characteristics": {name: bool}}.
    In the characteristics path, "qualified" is computed in code:
    True when the dialogue has at least one positive characteristic.
    Negative characteristics are recorded as signals; they do not
    block validation. In the legacy fallback, "characteristics" is {}.
    """

    if characteristics is None:
        return _dialogue_is_interesting_general(dialogue, llm_call)

    char_lines = []
    for name, entry in characteristics.items():
        char_lines.append(
            f"- {name} ({entry['polarity']}): {entry['description']}\n"
            f"  Examples: {'; '.join(entry['examples'])}"
        )
    characteristics_text = "\n".join(char_lines)

    field_lines = "\n".join(
        f'  "{name}": true or false,'
        for name in characteristics
    )

    PROMPT = f"""
You are judging whether a dialogue is worth pursuing as a thread,
against the thread characteristics below. Assume the audience is generally interested in the material.

You are given the dialogue:
{dialogue}

### CHARACTERISTICS
{characteristics_text}

### TASK
For each characteristic, judge whether the dialogue HAS it (true/false).
A characteristic is present only on clear evidence; when in doubt, false.
Dialogue does not need all positive characteristics but generally should have positive characteristics.

Return JSON with:
{{
{field_lines}
  "reason": "short explanation of the overall judgment, naming the positive characteristics found"
}}
"""

    resp = llm_call(PROMPT)

    present = {
        name: bool(getattr(resp, name, False))
        for name in characteristics
    }

    positives = [
        name for name, entry in characteristics.items()
        if entry["polarity"] == "positive"
    ]
    qualified = any(present[name] for name in positives)

    return {
        "qualified": qualified,
        "reason": getattr(resp, "reason", ""),
        "characteristics": present,
    }


def _dialogue_is_interesting_general(dialogue, llm_call):
    """
    Legacy general-interest classifier (pre-characteristics).
    Preserved verbatim for backward compatibility; the only addition
    is "characteristics": {} in the return, so the shape matches
    the characteristics path.
    """

    PROMPT = f"""
You are determining whether a dialogue is INTERESTING TO A GENERAL AUDIENCE.

GENERAL AUDIENCE means:
People who are not experts in any technical field.
They are interested in general topics such as consumer topics, consumer brands, future plans, innovation, etc. 
and topics that would be interesting to a general audience.

You are given the dialogue:
{dialogue}

### WHAT COUNTS AS GENERAL-INTEREST
A dialogue is general-interest if it includes ANY of the following:
- Named Entities: Consumer brands or products or people or other entities
- Interesting Topics: Fashion, Food, Technology, Sports, Politics, Society, Consumer Behavior
- Creative or interesting topics such as any innovation
- Brand messaging, marketing campaigns, or product launches
- Humor, absurdity, playful exaggeration, or quirky/memorable phrasing

### WHAT DOES NOT COUNT
A dialogue is NOT general-interest if it is:
- Focused on internal corporate mechanics or operational details
- Focused on financial metrics, margins, segment performance, or investor language
- Technical, specialized, or jargon-heavy
- Procedural or administrative (e.g., “next question please”)

### TASK
Determine whether the dialogue is interesting to a general audience.

Return JSON with:
{{
  "qualified": true or false,
  "reason": "short explanation"
}}
"""

    resp = llm_call(PROMPT)

    return {
        "qualified": getattr(resp, "qualified", False),
        "reason": getattr(resp, "reason", ""),
        "characteristics": {},
    }


def get_record(records, key, value, unique=True):

    matches = [r for r in records if r.get(key) == value]

    if not matches:
        return None

    if unique and len(matches) > 1:
        raise ValueError(
            f"Expected exactly one record where {key!r} == {value!r}, "
            f"found {len(matches)}"
        )

    return matches[0]

def _norm(text):
    return " ".join(text.split())


def _is_trimmed_subset(content, transcript_content):
    """True if content is transcript_content with '...' omissions.

    Split on '...' / '…' and require every remaining fragment to
    appear in the transcript text, in order. With no '...' this is
    a plain containment check.
    """
    frags = [_norm(f) for f in re.split(r"\.{3}|…", content)]
    frags = [f for f in frags if f]
    if not frags:
        return False
    hay = _norm(transcript_content)
    at = 0
    for frag in frags:
        idx = hay.find(frag, at)
        if idx == -1:
            return False
        at = idx + len(frag)
    return True


def expand_dialogue(dialogue, transcript, expand_chars=2000):
    """Return dialogue expanded with neighbouring transcript turns.

    dialogue / transcript are plain lists of {id, speaker, content}.
    expand_chars is the target total content chars (original turns
    are never truncated). Adds one top, one bottom, alternating,
    until target or transcript runs out. A turn that would overshoot
    is sentence-truncated: top keeps its tail, bottom keeps its head.
    """
    if expand_chars <= 0:
        raise ValueError(f"expand_chars must be > 0, got {expand_chars}")
    if not dialogue:
        raise ValueError("dialogue is empty")

    transcript = sorted(transcript, key=lambda r: r["id"])
    pos = {r["id"]: i for i, r in enumerate(transcript)}

    ids = [c["id"] for c in dialogue]
    missing = [i for i in ids if i not in pos]
    if missing:
        raise ValueError(f"dialogue ids not in transcript: {missing}")

    start = min(pos[i] for i in ids)
    end = max(pos[i] for i in ids)

    expanded = [copy.deepcopy(c) for c in dialogue]

    # Restore-first, per the settled thread_modify expand rule: a
    # trimmed boundary record is restored to its full transcript
    # text before counting toward expand_chars or pulling neighbours.
    # Full-text boundaries are unaffected; a genuinely different
    # (edited, not trimmed) record is left as-is.
    # Trimmed text carries a literal '...' where text was cut, so
    # the check splits on '...' first — the raw content with '...'
    # in it is never a substring of the transcript text.
    for _i in {0, len(expanded) - 1}:
        _rec = transcript[pos[expanded[_i]["id"]]]
        if _is_trimmed_subset(expanded[_i]["content"], _rec["content"]):
            expanded[_i]["content"] = _rec["content"]

    total = sum(len(c["content"]) for c in expanded)
    if total >= expand_chars:
        return expanded

    top = start - 1
    bottom = end + 1
    while total < expand_chars and (top >= 0 or bottom < len(transcript)):
        if top >= 0:
            rec = transcript[top]
            top -= 1
            content = rec["content"]
            if len(content) > expand_chars - total:
                content = _truncate_tail(content, expand_chars - total)
            expanded.insert(0, {"id": rec["id"], "speaker": rec["speaker"], "content": content})
            total += len(content)
        if total >= expand_chars:
            break
        if bottom < len(transcript):
            rec = transcript[bottom]
            bottom += 1
            content = rec["content"]
            if len(content) > expand_chars - total:
                content = _truncate_head(content, expand_chars - total)
            expanded.append({"id": rec["id"], "speaker": rec["speaker"], "content": content})
            total += len(content)

    return expanded



def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _truncate_head(text, max_chars):
    """Keep leading complete sentences fitting in max_chars."""
    sents = _sentences(text)
    out, total = [], 0
    for s in sents:
        add = len(s) + (1 if out else 0)
        if total + add <= max_chars:
            out.append(s)
            total += add
        else:
            break
    if out:
        return " ".join(out)
    return sents[0] if sents else text


def _truncate_tail(text, max_chars):
    """Keep trailing complete sentences fitting in max_chars."""
    sents = _sentences(text)
    out, total = [], 0
    for s in reversed(sents):
        add = len(s) + (1 if out else 0)
        if total + add <= max_chars:
            out.append(s)
            total += add
        else:
            break
    if out:
        return " ".join(reversed(out))
    return sents[-1] if sents else text

