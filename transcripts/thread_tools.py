from file_ops import FileOps, jsonable, list_files, str_id
import re
import difflib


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

    dialogue_ids = [str(c) for c in dialogue_ids]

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
        dialogue_block = s['records']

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
The quote must carry enough context to be meaningful and compelling to a general audience.

### STRICT REQUIREMENTS
- MUST contain a question
- MUST be an exact verbatim substring from the dialogue.
- MUST be between {min_words} and {max_words} words.
- MUST NOT include speaker names.
- MUST contain explicit lexical evidence of the center_of_gravity.
- MUST be vivid and independently engaging.

### PREFER QUOTES THAT
- ask **specific, high‑stakes questions**
- contain **specific actors or entities** (e.g., companies, institutions, technologies, laws)
- articulate **clear stakes** (e.g., safety, exploitation, accountability)
- include **recognizable nouns** that anchor the quote in reality
- express **tension, challenge, or scrutiny** related to the center_of_gravity
- would make sense to someone who has never seen the hearing

### EXAMPLES
(abstract patterns demonstrating the desired qualities)

1. “How are small businesses expected to comply with EPA when the SBA has not provided clear guidance?”
2. “What assurances can the State Department give that ISIS is not in Syria?”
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
    # Strip speaker prefix if present
    # -----------------------------
    if ":" in restored:
        restored = restored.split(":", 1)[1].strip()


    # -----------------------------
    # Prefer raw_quote if it is already verbatim
    # -----------------------------
    if raw_quote in full_text:
        final_quote = raw_quote.strip()
    else:
        final_quote = restored.strip()

    # -----------------------------
    # Hard verbatim check
    # -----------------------------
    if final_quote not in full_text:
        return {
            "quote": "",
            "reason": "LLM output was not a verbatim substring.",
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
                "records": records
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