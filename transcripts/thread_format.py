"""Format threads for reading.

The thread-fetching methods return full thread dicts (dialogue records,
score_elements, and so on) — good for code, noisy for a person. These
functions render a thread (or a list of threads) as readable text:
the id, the transcript title (or transcript_id), the thread's own
headline (thread_title, when set), the quote, and the dialogue as
SPEAKER: content lines. Pure functions, stdlib only.
"""

# Thread fields that can carry a human title, in priority order.
_TITLE_FIELDS = ("title", "case_name", "company", "name")


def _thread_title(thread, title=None):
    """Best title for a thread: an explicit title, else a title-ish
    field on the thread dict, else the transcript_id."""
    if title:
        return str(title)
    for field in _TITLE_FIELDS:
        value = thread.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return str(thread.get("transcript_id", ""))


def format_thread(thread, title=None):
    """Render one thread dict as readable text.

    thread: a thread dict. title: an explicit title (e.g. the case
    name from the transcript metadata); when omitted, a title-ish
    field on the thread is used, else the transcript_id.
    """
    tid = thread.get("id", "?")
    transcript = _thread_title(thread, title=title)
    score = thread.get("score")
    header = f"Thread {tid}"
    if transcript:
        header += f" — {transcript}"
    if isinstance(score, (int, float)):
        header += f"  (score {score})"
    lines = [header]
    # The thread's own headline (thread_title), distinct from the
    # transcript title in the header above. Shown only when set.
    thread_title = thread.get("thread_title")
    if isinstance(thread_title, str) and thread_title.strip():
        lines.append(f"Title: {thread_title.strip()}")
    quote = thread.get("quote")
    if isinstance(quote, str) and quote.strip():
        lines.append(f'Quote: "{quote.strip()}"')
    dialogue = thread.get("dialogue") or []
    if dialogue:
        lines.append("Dialogue:")
        for rec in dialogue:
            speaker = rec.get("speaker", "?")
            content = (rec.get("content") or "").strip()
            lines.append(f"  {speaker}: {content}")
    return "\n".join(lines)


def format_threads(threads, title_fn=None):
    """Render a list of thread dicts as readable text.

    threads: a list of thread dicts. title_fn: an optional callable
    taking a thread and returning a title string (or None); when
    omitted, each thread's own title fields / transcript_id are used.
    Threads are separated by a divider line.
    """
    parts = []
    for thread in threads:
        title = title_fn(thread) if title_fn is not None else None
        parts.append(format_thread(thread, title=title))
    return "\n\n---\n\n".join(parts)
