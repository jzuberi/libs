from file_ops import FileOps, jsonable, list_files, str_id
import re
import difflib

import logging

logger = logging.getLogger(__name__)

def longest_turns(
    transcript,
    max_turns=None,
    id_key="id",
    content_key="content",
):
    """Return the longest individual turns, longest-first.

    Length is word count of the turn's content. Turns are returned as
    single-id lists, longest-first (ties keep id order), capped at
    max_turns (None means no cap). Single-id lists keep the same contract
    as the segment tools, so the result plugs into the same downstream
    (get_thread_dialogue_segments).
    """
    if max_turns is not None and max_turns < 0:
        raise ValueError(f"max_turns must be >= 0 or None, got {max_turns}")

    records = sorted(transcript, key=lambda r: r[id_key])
    ranked = sorted(
        records,
        key=lambda r: len(r[content_key].split()),
        reverse=True,
    )  # stable: ties keep id order

    windows = [[r[id_key]] for r in ranked]
    if max_turns is None:
        return windows
    return windows[:max_turns]


def segment_transcript_multispeaker(
    transcript,
    max_speakers=2,
    max_threads=None,
    id_key="id",
    speaker_key="speaker",
):
    """Segment a transcript into speaker-bounded windows of turn ids.

    Each returned window has exactly max_speakers distinct speakers and
    consecutive ids. At a speaker-boundary split, the boundary turn appears
    in both windows (one-turn overlap, max_speakers >= 2 only). Windows
    that never reach max_speakers speakers are dropped and counted.
    Windows are returned longest-first (ties keep transcript order),
    capped at max_threads (None means no cap).
    """
    if max_speakers < 1:
        raise ValueError(f"max_speakers must be >= 1, got {max_speakers}")
    if max_threads is not None and max_threads < 0:
        raise ValueError(f"max_threads must be >= 0 or None, got {max_threads}")

    records = sorted(transcript, key=lambda r: r[id_key])

    threads = []
    current_ids = []
    speakers = set()
    last_id = None
    last_speaker = None
    dropped_stretches = 0
    dropped_turns = 0

    for rec in records:
        row_id = rec[id_key]
        speaker = rec[speaker_key]

        if last_id is None:
            current_ids = [row_id]
            speakers = {speaker}
            last_id = row_id
            last_speaker = speaker
            continue

        new_speakers = speakers | {speaker}

        # already at max_speakers, new speaker appears → split at boundary
        if len(speakers) == max_speakers and speaker not in speakers:
            threads.append(current_ids)
            if max_speakers >= 2:
                # start new thread including last row and current row
                current_ids = [last_id, row_id]
                speakers = {last_speaker, speaker}
            else:
                # max_speakers == 1: the boundary turn belongs to the
                # previous speaker, so it can't overlap into this window
                current_ids = [row_id]
                speakers = {speaker}
            last_id = row_id
            last_speaker = speaker
            continue

        # normal consecutiveness
        if row_id == last_id + 1 and len(new_speakers) <= max_speakers:
            current_ids.append(row_id)
            speakers = new_speakers
        else:
            if len(speakers) == max_speakers:
                threads.append(current_ids)
            else:
                dropped_stretches += 1
                dropped_turns += len(current_ids)

            current_ids = [row_id]
            speakers = {speaker}

        last_id = row_id
        last_speaker = speaker

    if current_ids and len(speakers) == max_speakers:
        threads.append(current_ids)
    elif current_ids:
        dropped_stretches += 1
        dropped_turns += len(current_ids)

    if dropped_stretches:
        logger.warning(
            "dropped %d stretches (%d turns) with fewer than %d speakers",
            dropped_stretches, dropped_turns, max_speakers,
        )

    threads_sorted = sorted(threads, key=len, reverse=True)
    if max_threads is None:
        return threads_sorted
    return threads_sorted[:max_threads]



class ThreadGeneratorBase:
    """Basic shape for a transcript thread engine.

    Subclasses implement the three methods. Callers (the graph, or
    manual use) program against this shape, not the subclass internals.
    """

    def __init__(self, fpath_threads, datasource, llm_call):
        self.fpath_threads = fpath_threads
        self.datasource = datasource
        self.llm_call = llm_call

    def _extract_candidates(self, transcript_id, active_turn_ids=None):
        """Return candidate thread segments for a transcript."""
        raise NotImplementedError

    def _validate_candidate(self, transcript_id, thread_candidate, verbose=False):
        """Validate one candidate; return a list of threads (possibly empty)."""
        raise NotImplementedError

    def generate(self, transcript_id, verbose=True, active_turn_ids=None):
        """Generate (or return existing) threads for a transcript."""
        raise NotImplementedError






def values_in_order(data: dict, key_names: list[str]) -> list:
    """
    Return [data[k] for k in key_names] if every key exists and has a
    non-empty value. Raises ValueError otherwise.
    """
    values = []
    for key in key_names:
        if key not in data:
            raise ValueError(f"Missing key: {key!r}")
        value = data[key]
        if value is None or (hasattr(value, "__len__") and len(value) == 0) or value == "":
            raise ValueError(f"Empty value for key: {key!r}")
        values.append(value)
    return values

def gen_thread_id(dialogue_ids, transcript_meta, id_keynames, transcript_id):

    dialogue_ids = sorted(str(c) for c in dialogue_ids)

    dialogue_ids_str = ','.join(dialogue_ids)

    meta_list = [
        str(c) for c in 
        values_in_order(
            transcript_meta,
            id_keynames,
        )
    ]

    thread_id = str_id(
        '.'.join(
            meta_list + [dialogue_ids_str] + [str(transcript_id)]
        )
    )

    return(thread_id)
    

def gen_empty_thread(meta, keynames, transcript_id, metakeys=None):

    empty_thread = {
        'transcript_id':transcript_id,
        'dialogue':[],
        'quote':'',
        'quote_reason':'',
        'center_of_gravity':'',
        'thread_title':'',
        'tags':[],
        'notes':[],
        'active':False,
    }

    thread_id = gen_thread_id(
        [], 
        meta, 
        keynames,
        transcript_id,
    )

    empty_thread['id']=thread_id

    if metakeys:

        metakeys = set(metakeys).intersection(set(meta.keys()))

        meta = {k: v for k, v in meta.items() if k in metakeys}

    empty_thread.update(meta)

    return(empty_thread)


def run_content_generation(
    doc_info,
    thread_segments, 
    stages,
    llm_call,
    verbose=False
    ):
    
    thread_content_list = []
        
    for s in thread_segments:
    
        dialogue_str = s['text']
        dialogue_block = s['dialogue']

        content_resp = get_thread_content(
            dialogue_block, 
            llm_call, 
            stages,
            doc_info = doc_info,
            verbose=verbose
        )

        if content_resp['quote'] is not None:

            thread_content_list.extend(
                [content_resp]
            )

    return(thread_content_list)

def get_thread_content(
    dialogue_block,
    llm_call,
    stages,
    doc_info = None,
    verbose=False,
):
    MIN_WORDS = 100

    thread_content = {
        "dialogue": dialogue_block,
        "quote": None,
        "quote_reason": None,
        "center_of_gravity": None,
    }

    if not dialogue_block:
        return thread_content

    word_count = sum(
        len(c["content"].split())
        for c in dialogue_block
    )

    if word_count < MIN_WORDS:
        return thread_content

    dialogue_str = "\n".join(
        f"{c['id']}. {c['speaker']}: {c['content']}"
        for c in dialogue_block
    )

    if doc_info:
        dialogue_str = doc_info + '\n' + dialogue_str

    dialogue_response = process_text_llm_meta(
        dialogue_str, 
        llm_call, 
        stages
    )

    if verbose:
        print(dialogue_response)

    quote = dialogue_response.get("has_quote")

    if not quote:
        return thread_content

    line_response = get_line_number_from_quote(
        dialogue_str,
        quote,
    )

    if not line_response.get("found"):
        return thread_content

    return {
        "dialogue": dialogue_block,
        "quote": quote,
        "quote_reason": dialogue_response.get("has_quote_reason"),
        "center_of_gravity": dialogue_response.get("is_qualified_reason"),
        "thread_title": dialogue_response.get("has_title") or "",
    }


def process_text_llm_meta(text, llm_call, stages):
    VALID_KINDS = frozenset({
        "classifier",
        "extractor",
    })

    meta = {
        "error": ""
    }

    # validate and initialize schema
    for i, stage in enumerate(stages):
        name = stage.get("name", "<missing>")
        kind = stage.get("kind")

        if kind not in VALID_KINDS:
            raise ValueError(
                f"Stage {i} ({name}) has invalid kind: {kind}"
            )

        if kind == "classifier":
            meta[f"is_{name}"] = False
            meta[f"is_{name}_reason"] = ""

        elif kind == "extractor":
            meta[f"has_{name}"] = ""
            meta[f"has_{name}_reason"] = ""

    try:
        text = str(text).strip()

        if not text:
            return meta

        for stage in stages:
            name = stage["name"]
            kind = stage["kind"]
            func = stage["func"]

            has_residual_input = stage.get('residual_input',None)

            if has_residual_input and has_residual_input in meta.keys():
                resp = func(text, llm_call, meta.get(has_residual_input))
            else:
                resp = func(text, llm_call)

            if kind == "classifier":
                result = bool(
                    resp.get(f"{name}", False)
                )

                meta[f"is_{name}"] = result
                meta[f"is_{name}_reason"] = resp.get(
                    "reason",
                    ""
                )

                # classifiers are gates
                if not result:
                    break

            elif kind == "extractor":
                meta[f"has_{name}"] = str(
                    resp.get(f"{name}", "")
                ).strip()

                meta[f"has_{name}_reason"] = resp.get(
                    "reason",
                    ""
                )

    except Exception as e:
        meta["error"] = repr(e)

    return meta



def extract_quote_single_pass(
        thread_dialogue: str,
        llm_call,
        center_of_gravity: str,
        min_words=5,
        max_words=30,
        ):
    
    """
    Minimal version of generate_quote_from_center_of_gravity.
    No retries, no chooser, no diagnostics.
    One LLM call → fuzzy restore → strict verbatim check → return.
    """

    full_text = thread_dialogue.strip()
    transcript_words = full_text.split()

    # -----------------------------
    # Fuzzy restore verbatim
    # -----------------------------
    def fuzzy_restore_verbatim(llm_quote: str) -> str:
        """
        Substring-aware fuzzy restore.
        Finds the best matching substring inside each dialogue line.
        """
    
        llm_words = llm_quote.split()
        if len(llm_words) < 3:
            return llm_quote
    
        lines = full_text.split("\n")
        best_match = None
        best_score = 0.0
    
        target_len = len(llm_words)
    
        for line in lines:
            words = line.strip().split()
    
            # Slide a window over the line
            for i in range(0, len(words) - target_len + 1):
                window = words[i:i + target_len]
                window_text = " ".join(window)
    
                score = difflib.SequenceMatcher(
                    None,
                    llm_quote.lower(),
                    window_text.lower()
                ).ratio()
    
                if score > best_score:
                    best_score = score
                    best_match = window_text
    
        return best_match if best_match else llm_quote

    # -----------------------------
    # Single prompt
    # -----------------------------
    PROMPT = f"""
You are selecting a VERBATIM quote from the dialogue.

Center of gravity:
\"\"\"{center_of_gravity}\"\"\"

Dialogue:
\"\"\"{full_text}\"\"\"

### GOAL
Choose a short, vivid, memorable quote strongly driven by the center_of_gravity.
The quote must be meaningful and compelling to a general audience.

### STRICT REQUIREMENTS
- MUST be an exact verbatim substring from the dialogue.
- MUST contain explicit lexical evidence of the center_of_gravity.
- MUST be between {min_words} and {max_words} words.
- MUST NOT include speaker names.
- MUST be vivid and independently engaging.

### PREFER QUOTES THAT
- ask **specific, high‑stakes questions**
- contain **specific actors or entities** (e.g., companies, institutions, technologies, laws)
- articulate **clear stakes** (e.g., safety, exploitation, accountability)
- include **recognizable nouns** that anchor the quote in reality
- express **tension, challenge, or scrutiny** related to the center_of_gravity
- would make sense to someone who has never encountered the whole dialogue

### EXAMPLES
(abstract patterns demonstrating the desired qualities)

1. “What you have is a voting rule that harms somebody relative to what's come before”
2. “People's Republic of China, which continues to pursue its self-declared near-Arctic ambitions, is rapidly expanding”
3. “Why should consumers trust Youtube when repeated investigations show failures to protect vulnerable users?”

Respond with JSON:
{{
  "quote": "the short verbatim quote",
  "reason": "why this quote is vivid and aligned"
}}
"""



    resp = llm_call(PROMPT)
    
    raw_quote = getattr(resp, "quote", "") or ""
    raw_reason = getattr(resp, "reason", "") or ""

    # -----------------------------
    # Fuzzy restore
    # -----------------------------
    restored = fuzzy_restore_verbatim(raw_quote).strip()
    

    # -----------------------------
    # Reject fuzzy restore if too far from LLM quote
    # -----------------------------
    
    similarity = difflib.SequenceMatcher(
        None,
        raw_quote.lower(),
        restored.lower()
    ).ratio()

    if similarity < 0.7:
        return {
            "quote": "",
            "reason": "Fuzzy restore mismatch; best match too far from LLM quote.",
        }

    # -----------------------------
    # Prefer raw_quote if it is already verbatim
    # -----------------------------
    if raw_quote in full_text:
        final_quote = raw_quote.strip()
    else:
        final_quote = restored.strip()

    # -----------------------------
    # One line per turn: "id. SPEAKER: content". The speaker label is
    # the text between the id and the first colon; the turn's content
    # is everything after it. A line with no "id. " head carries no
    # label, so its first colon (if any) belongs to the content.
    # -----------------------------
    lines = full_text.split("\n")
    speakers = set()
    contents = []
    for line in lines:
        if ":" in line:
            head, _, rest = line.partition(":")
            first, _, speaker = head.partition(". ")
            if first.strip().isdigit() and speaker.strip():
                speakers.add(speaker.strip())
                contents.append(rest.strip())
                continue
        contents.append(line)

    # -----------------------------
    # Strip a leading speaker label from the final quote. The LLM
    # sometimes returns "Speaker: <span>" despite the prompt, and the
    # raw-quote branch used to store it as-is — the strip only ran on
    # the restored branch. Only a name that actually speaks in this
    # dialogue counts as a label, so a colon inside the quote itself
    # ("the ratio is 3:1") is not one. Longest name first, so
    # "Senator Husted" wins over "Senator".
    # -----------------------------
    stripped = final_quote
    changed = True
    while changed:
        changed = False
        for speaker in sorted(speakers, key=len, reverse=True):
            prefix = speaker + ":"
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):].strip()
                changed = True
                break
    final_quote = stripped

    # -----------------------------
    # Hard verbatim check: the quote must sit inside ONE turn's
    # content. The joined text carries speaker labels and line breaks,
    # so a label-carrying or turn-spanning quote passes a joined-string
    # check while no single record contains it — which is how a thread
    # reaches the store with a quote the repair cannot place.
    # -----------------------------
    if not any(final_quote in content for content in contents):
        return {
            "quote": "",
            "reason": "LLM output was not a verbatim substring of one dialogue turn.",
        }

    # -----------------------------
    # Word count check
    # -----------------------------
    wc = len(final_quote.split())
    if wc < min_words or wc > max_words:
        return {
            "quote": "",
            "reason": f"Quote had {wc} words, outside allowed range.",
        }

    return {
        "quote": final_quote,
        "reason": raw_reason,
    }

# ---------------------------------------------------------------------------
# Thread titles.
#
# A title is a short headline for the exchange, written by the LLM as a
# review aid: it tells a reviewer what the thread is about at a glance,
# where the quote alone does not. It is display only — it never enters
# the thread id hash.
#
# A good title differs by project, so the prompt has two overridable
# slots: guidance (what makes a good title) and examples. The general
# defaults below apply everywhere; a concrete generator overrides them
# via its title_guidance / title_examples class attributes, bound into
# the stage func with partial (same pattern as characteristics into
# dialogue_is_interesting).
# ---------------------------------------------------------------------------

TITLE_GUIDANCE = """- A short headline for the exchange, 3 to 8 words.
- Names what the exchange is about: the topic, the claim, or the turn — specific enough to tell this thread apart from other threads in the same transcript.
- Use concrete nouns: the people, companies, laws, or issues actually discussed.
- Do NOT repeat the quote verbatim, do NOT include speaker names, do NOT end with a period, do NOT wrap it in quotation marks.
- A title that could fit any thread in the transcript is a bad title."""

TITLE_EXAMPLES = [
    "CFO warns of softer demand ahead",
    "Justice probes the limits of the statute",
    "Witness disputes the committee's timeline",
]

TITLE_MAX_CHARS = 120


def _clean_title(raw_title):
    """Normalize an LLM title: strip whitespace and surrounding quotes,
    collapse inner whitespace, cap at TITLE_MAX_CHARS on a word
    boundary. Returns "" when nothing usable remains."""
    if not isinstance(raw_title, str):
        return ""
    title = " ".join(raw_title.strip().split())
    if len(title) >= 2 and title[0] == title[-1] and title[0] in ("\"", "'", "\u201c", "\u2018"):
        title = title[1:-1].strip()
    if len(title) > TITLE_MAX_CHARS:
        cut = title[:TITLE_MAX_CHARS].rsplit(" ", 1)[0].strip()
        title = cut if cut else title[:TITLE_MAX_CHARS].strip()
    return title


def generate_thread_title(
    dialogue_text,
    llm_call,
    context=None,
    guidance=None,
    examples=None,
):
    """Write a short headline for one thread's exchange.

    dialogue_text is the dialogue as "id. SPEAKER: content" lines (the
    same text the quote stage sees). context is the center-of-gravity
    reason when available (the title stage's residual_input) — what the
    thread is about, used to ground the title. guidance and examples
    override the general defaults; None means use them.

    Returns {"title": ..., "reason": ...} — the extractor contract for
    a stage named "title" (process_text_llm_meta reads resp["title"]).
    A failed or empty LLM title returns {"title": "", ...}; the thread
    keeps an empty title and can be backfilled later.
    """

    guidance = guidance if guidance is not None else TITLE_GUIDANCE
    examples = examples if examples is not None else TITLE_EXAMPLES

    context_block = (
        f"\nCenter of gravity:\n\"\"\"{context}\"\"\"\n"
        if isinstance(context, str) and context.strip()
        else ""
    )

    examples_block = "\n".join(
        f"{i + 1}. {example}" for i, example in enumerate(examples)
    )

    PROMPT = f"""
You are titling a short exchange from a transcript.
{context_block}
Dialogue:
\"\"\"{dialogue_text.strip()}\"\"\"

### GOAL
Write a short headline for this exchange — the title a reviewer would use to tell it apart from other threads in the same transcript.

### GUIDANCE
{guidance}

### EXAMPLES
{examples_block}

Respond with JSON:
{{
  "title": "the short headline",
  "reason": "why this title fits the exchange"
}}
"""

    resp = llm_call(PROMPT)

    raw_title = getattr(resp, "title", "") or ""
    raw_reason = getattr(resp, "reason", "") or ""

    return {
        "title": _clean_title(raw_title),
        "reason": raw_reason,
    }


def get_line_number_from_quote(thread_dialogue: str, quote: str):
    """
    Given a verbatim quote and the full dialogue,
    return the numbered line in which the quote appears.
    """

    lines = thread_dialogue.split("\n")
    stripped_quote = quote.strip()

    for line in lines:
        if stripped_quote in line:
            # Extract leading number before the period
            m = re.match(r"^\s*(\d+)\.", line)
            if m:
                return {
                    "found": True,
                    "line_number": int(m.group(1)),
                    "line_text": line,
                }
            else:
                return {
                    "found": True,
                    "line_number": None,
                    "line_text": line,
                }

    return {
        "found": False,
        "reason": "Quote not found verbatim in dialogue."
    }



def get_thread_dialogue_segments(transcript, id_list, max_words=300, max_segments=None):
    """
    Build sentence-aware dialogue segments from a list of ids.
    transcript is a list of dicts, each with keys: "id", "speaker", "content".
    Each segment accumulates > max_words worth of content.
    Segments remerge sentences by ID in the final output.
    """

    # ------------------------------------------------------------
    # Subfunction: deterministic sentence splitter
    # ------------------------------------------------------------
    def split_into_sentences(text):
        if not isinstance(text, str):
            return []
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [p for p in parts if p]

    # ------------------------------------------------------------
    # Subfunction: build final text + records for each segment
    # ------------------------------------------------------------
    def build_results(by_id, segments, max_words):

        results = []

        for chunk in segments:
            id_to_sentences = {}   # <-- remerge sentences by ID
            total_words = 0

            for i in chunk:
                speaker = by_id[i]["speaker"]
                text = by_id[i]["content"]
                if not isinstance(text, str):
                    text = ""

                sentences = split_into_sentences(text)

                for sent in sentences:
                    words = sent.split()
                    wc = len(words)

                    # Truncation boundary
                    if total_words + wc > max_words:
                        remaining = max_words - total_words
                        truncated = " ".join(words[:remaining]) + "..."

                        id_to_sentences.setdefault(i, []).append(truncated)
                        total_words += remaining
                        break

                    # Full sentence fits
                    id_to_sentences.setdefault(i, []).append(sent)
                    total_words += wc

                    if total_words == max_words:
                        break

                if total_words >= max_words:
                    break

            # Build final text + records (remerged by ID)
            lines = []
            records = []

            for i in chunk:
                if i not in id_to_sentences:
                    continue

                speaker = by_id[i]["speaker"]
                merged_text = " ".join(id_to_sentences[i])

                line_text = f"{i}. {speaker}: {merged_text}"
                lines.append(line_text)

                records.append({
                    "id": i,
                    "speaker": speaker,
                    "content": merged_text
                })

            results.append({
                "text": "\n".join(lines),
                "dialogue": records
            })

        return results

    # ------------------------------------------------------------
    # Main logic: sentence-aware segmentation
    # ------------------------------------------------------------
    by_id = {rec["id"]: rec for rec in transcript}

    segments = []
    current_ids = []
    current_words = 0

    for i in id_list:
        if i not in by_id:
            continue

        text = by_id[i]["content"]
        if not isinstance(text, str):
            text = ""

        sentences = split_into_sentences(text)
        sentence_word_counts = [len(s.split()) for s in sentences]

        # Add sentences one by one
        for sent, wc in zip(sentences, sentence_word_counts):

            # If adding this sentence exceeds the chunk limit → new chunk
            if current_words + wc > max_words and current_ids:
                segments.append(current_ids)

                # Enforce max segment limit
                if max_segments is not None and len(segments) >= max_segments:
                    return build_results(by_id, segments, max_words)

                current_ids = []
                current_words = 0
                break
            else:
                if i not in current_ids:
                    current_ids.append(i)
                current_words += wc

    # Add final chunk if allowed
    if current_ids and (max_segments is None or len(segments) < max_segments):
        segments.append(current_ids)

    return build_results(by_id, segments, max_words)