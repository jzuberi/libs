"""Shared Congress transcript-turn layer (House + Senate).

One copy of the turn logic both Congress datasources used to carry
separately: the stored-turns read, the reprocess that materializes
turns from the raw file, the metadata read, and the whole
segmentation library (speaker-line detection, the [continuing]
split, the segmenter, the quote helpers). The two copies were
byte-identical except for one fix — the Senate's
normalize-before-segmenting in reprocess_segments (2026-11-27) —
which the House copy never got, so House turns materialized from
the pristine raw file carried raw text (LaTeX `` / '' quotes,
entities). The normalize call lives in the one copy here, so a fix
lands once, for both.

The datasources use this as a mixin:
    class DataSourceCongressHouseTranscripts(
        CongressTranscriptMixin, AudioReprMixin, DataSourceBase):
The mixin supplies _get_transcript_records (the hook
DataSourceBase.get_transcript wraps with normalization),
reprocess_segments, and get_metadata; it needs only what
DataSourceBase already provides (base_dir, fs, retrieve_logs).
"""
import copy
import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from file_ops import list_files
from file_ops.utils import normalize_transcript_text


"""
PROBABLY NEED TO MAKE THIS INTO A LIBRARY AT SOME POINT
"""






IDEAL_DIALOGUE = {
    "avg_line_length": 56,
    "avg_whitespace_ratio": 0.15,
    "avg_uppercase_ratio": 0.038,
    "avg_non_alnum_ratio": 0.028,
}


HONORIFICS = {
    "Mr", "Ms", "Mrs", "Dr",
    "Rep", "Representative",
    "Senator",
    "Secretary",
    "Administrator",
    "Chairman",
    "Mayor",
    "Senator",
    "Ambassador",
    "Reverend",
    "Governor",
    "AG",
    "Chair",
    "Doctor",
    "Admiral",
    "General",
}

EXCEPTIONS = {
    "The Chairman",
    "The Chairwoman",
    "The Chair",
}

# Exact-match special speaker triggers
PREPARED_SPEAKER_STRINGS = {
    "Prepared Statement",
    "prepared statement",
    "opening statement",
    "Opening Statement",
    # Add more exact strings here
}




def split_lines(raw_text: str) -> list[str]:
    return [line.rstrip() for line in raw_text.splitlines()]

def chunk_blocks(lines: list[str]) -> list[list[str]]:
    blocks = []
    current = []

    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line.strip())

    if current:
        blocks.append(current)

    return blocks


def compute_chunk_features(chunk):
    """
    Compute purely structural features for a transcript chunk.
    No booleans, no regex, no semantic detection.
    Returns a dictionary of numeric signals.
    """

    num_lines = len(chunk)

    # total characters
    total_chars = sum(len(line) for line in chunk)
    avg_line_length = total_chars / num_lines if num_lines > 0 else 0

    # whitespace ratio (spaces + tabs)
    whitespace_chars = sum(
        sum(1 for c in line if c.isspace())
        for line in chunk
    )
    avg_whitespace_ratio = whitespace_chars / total_chars if total_chars > 0 else 0

    # uppercase ratio
    uppercase_chars = sum(
        sum(1 for c in line if c.isupper())
        for line in chunk
    )
    alpha_chars = sum(
        sum(1 for c in line if c.isalpha())
        for line in chunk
    )
    avg_uppercase_ratio = uppercase_chars / alpha_chars if alpha_chars > 0 else 0

    # non-alphanumeric ratio
    non_alnum_chars = sum(
        sum(1 for c in line if not c.isalnum() and not c.isspace())
        for line in chunk
    )
    avg_non_alnum_ratio = non_alnum_chars / total_chars if total_chars > 0 else 0

    return {
        "num_lines": num_lines,
        "avg_line_length": avg_line_length,
        "avg_whitespace_ratio": avg_whitespace_ratio,
        "avg_uppercase_ratio": avg_uppercase_ratio,
        "avg_non_alnum_ratio": avg_non_alnum_ratio,
    }

def dialogue_distance(features):
    """
    Compute normalized Euclidean distance between a chunk's structural
    features and the ideal spoken-dialogue feature vector.
    """

    ratios = []

    for key, ideal_value in IDEAL_DIALOGUE.items():
        chunk_value = features[key]

        # Normalize feature
        normalized = chunk_value / ideal_value if ideal_value != 0 else 1.0
        ratios.append(normalized)

    # Ideal normalized vector is [1,1,1,1]
    distance = math.sqrt(sum((r - 1.0)**2 for r in ratios))
    return distance

def get_dialogue_like(features, threshold=2):
    return dialogue_distance(features) < threshold



def is_speaker_line(prev_line, line, continuing=False):
    line = line.strip()

    # --- Prepared Statement Exception (exact match, no lowercase) ---
    for trigger in PREPARED_SPEAKER_STRINGS:
        if trigger in line:
            return True

    # 1. Previous line must end a statement
    if prev_line:
        last = prev_line.rstrip()
        if last and (last[-1].islower() or last[-1].isspace()):
            return False

    # 2. Must contain a period (speaker name ends at first period)
    if "." not in line:
        return False

    before_period, after_period = line.split(".", 1)
    before_period = before_period.strip()
    after_period = after_period.strip()

    # Must have spoken text after the name
    if after_period.strip() == "":
        return False

    words = before_period.split()
    if not words:
        return False

    # 3. Exceptions: "The Chairman", etc.
    if " ".join(words[:2]) in EXCEPTIONS:
        return True

    # 4. Honorific + Name
    honorific = words[0].rstrip(".")
    if honorific not in HONORIFICS:
        return False

    # --- KEEP YOUR CHECK, but make it correct ---
    after_honorific = line[len(words[0])+1:].strip()

    # NEW: ensure the *first* period belongs to the name segment,
    # not to a full sentence like "Mfume is a very dear friend..."
    first_period_index = after_honorific.find(".")
    if first_period_index == -1:
        return False

    name_segment = after_honorific[:first_period_index].strip()
    name_tokens = name_segment.split()

    # Must have at least one name token
    if not name_tokens:
        return False

    # Reject long sequences (sentences disguised as names)
    if len(name_tokens) > 4:
        return False

    # All name tokens must start with uppercase (no "is", "a", "very")
    for tok in name_tokens:
        if not tok[0].isupper():
            return False

    # PROPOSAL: extract name from after_period instead of before_period
    name_words = after_period.split()
    if not name_words:
        return False

    # First word after the name must start with a capital letter —
    # unless this is a [continuing] resume, which picks up
    # mid-sentence ("Senator Moody [continuing]. in these ...").
    if not continuing and not name_words[0][0].isupper():
        return False
    
    return True


def is_reasonable_speaker_name(name: str) -> bool:
    tokens = name.split()
    if len(tokens) < 2:
        return False

    name_tokens = tokens[1:]
    if len(name_tokens) > 4:
        return False

    for tok in name_tokens:
        if not tok[0].isupper():
            return False

    return True




def extract_speaker(line):
    line = line.strip()

    # Prepared Statement Exception: speaker is the whole line
    for trigger in PREPARED_SPEAKER_STRINGS:
        if trigger in line:
            return line

    # --- Find honorific exactly as it appears in the line ---
    words = line.split()
    if not words:
        return line.split(".", 1)[0]

    honorific_token = words[0]  # keep punctuation exactly as-is
    honorific = honorific_token.rstrip(".")
    if honorific not in HONORIFICS:
        return line.split(".", 1)[0]

    # --- Substring AFTER the honorific token (preserve original punctuation) ---
    remainder = line[len(honorific_token):].strip()

    # --- Name is everything up to the next period ---
    parts = remainder.split(".", 1)
    name = parts[0].strip()

    # --- Return everything before name INCLUDING name, exactly as in the line ---
    return f"{honorific_token} {name}"


# A resumed speaker is printed as "Mr. SMITH [continuing]. ..." — the
# marker sits in the name segment, before the period that ends the
# name, so both is_speaker_line (its name tokens must start
# uppercase) and is_reasonable_speaker_name reject the line ("["
# is not uppercase) and the resumed speech is appended to whoever
# was speaking. Strip the marker only from the name segment (up to
# the first period after the first word); a [continuing] in spoken
# content is left alone.
_CONTINUING_MARKER_RE = re.compile(r"\s*\[continuing\]", re.IGNORECASE)


def _strip_continuing_marker(line):
    words = line.split()
    if not words:
        return line
    rest = line[len(words[0]):]
    dot = rest.find(".")
    if dot == -1:
        return line
    head, tail = rest[:dot], rest[dot:]
    return words[0] + _CONTINUING_MARKER_RE.sub("", head) + tail


# An inline [continuing] attribution: the resumed speaker's name
# sits mid-line, after an interjection ("Yes. Senator Moody
# [continuing]. ..."). The attribution is an honorific + 1-4
# capitalized name tokens + the marker + the closing period.
# Built from HONORIFICS so the two stay in sync.
_INLINE_CONTINUING_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(h) + r"\.?" for h in sorted(HONORIFICS, key=len, reverse=True))
    + r")\s+((?:[A-Z][A-Za-z'-]*\s+){0,3}[A-Z][A-Za-z'-]*)\s*(?i:\[continuing\])\."
)


def _split_inline_continuing(line):
    """Split a line at an inline [continuing] attribution.

    "Yes. Senator Moody [continuing]. ..." ->
    ("Yes.", "Senator Moody [continuing]. ...").
    Returns (line, None) when the attribution is at the start of
    the line (the normal speaker-line path handles it) or absent.
    """
    m = _INLINE_CONTINUING_RE.search(line)
    if m is None or m.start() == 0:
        return line, None
    return line[:m.start()].rstrip(), line[m.start():]


def segment_speakers(s3):
    speaker_turns = []
    current_speaker = None
    current_lines = []
    prev_line = ""

    for chunk in s3:
        for line in chunk:
            stripped = line.strip()
            # A [continuing] attribution can sit mid-line, after an
            # interjection ("Yes. Senator Moody [continuing]. ...").
            # Split the line there: the text before the attribution
            # stays with the current speaker, the attribution starts
            # a new turn below.
            head, resumed = _split_inline_continuing(stripped)
            if resumed is not None:
                if current_speaker is not None and head:
                    current_lines.append(head)
                if head:
                    prev_line = head
                stripped = resumed

            # Strip a [continuing] marker from the speaker header
            # before either speaker gate runs — both gates reject
            # the "[" token. If the cleaned line is not a speaker
            # line, the original (marker intact) is appended below.
            cleaned = _strip_continuing_marker(stripped)
            continuing = _CONTINUING_MARKER_RE.search(stripped) is not None

            if is_speaker_line(prev_line, cleaned, continuing=continuing):
                candidate = extract_speaker(cleaned)

                if not is_reasonable_speaker_name(candidate):
                    if current_speaker is not None:
                        current_lines.append(stripped)
                    prev_line = stripped
                    continue

                if current_speaker is not None:
                    speaker_turns.append({
                        "speaker": current_speaker,
                        "lines": current_lines
                    })

                current_speaker = candidate

                # Use the extracted speaker string to cut off the name
                if cleaned.startswith(current_speaker):
                    remainder = cleaned[len(current_speaker):].lstrip(" .")
                else:
                    # Fallback: if something is off, use period split
                    if "." in cleaned:
                        remainder = cleaned.split(".", 1)[1].strip()
                    else:
                        remainder = ""

                current_lines = [remainder] if remainder else []

            else:
                if current_speaker is not None:
                    current_lines.append(stripped)

            prev_line = stripped

    if current_speaker is not None:
        speaker_turns.append({
            "speaker": current_speaker,
            "lines": current_lines
        })

    return speaker_turns



def gen_transcript_segments(transcript_text:str):
    
    s1 = split_lines(transcript_text)
    s2 = chunk_blocks(s1)
    
    chunk_features_map = {}
    dialogue_start_index = None
    
    for i, chunk in enumerate(s2):
        features = compute_chunk_features(chunk)
        distance = dialogue_distance(features)
        is_dialogue_like = get_dialogue_like(features)
    
        chunk_features_map[i] = {
            "features": features,
            "distance": distance,
            "is_dialogue_like": is_dialogue_like,
        }
    
        if is_dialogue_like and features["num_lines"] > 5:
            dialogue_start_index = i
            break
    
    s3 = copy.deepcopy(s2[dialogue_start_index:])
    transcript_segments = segment_speakers(s3)

    return(transcript_segments)


def normalize(t):
    return re.sub(r'[^a-z0-9 ]+', '', t.lower()).strip()

def uncommon_tokens(text, freq_dict, rarity_threshold=0.15):
    tokens = normalize(text).split()
    return [t for t in tokens if freq_dict.get(t, 0) <= rarity_threshold]

def build_frequency(segments):
    counter = Counter()
    for seg in segments:
        for line in seg["lines"]:
            for tok in normalize(line).split():
                counter[tok] += 1
    total = sum(counter.values()) or 1
    return {k: v/total for k, v in counter.items()}

def best_guess_segment_for_quote(
    quote,
    segments,
    strong_threshold=0.60,
    weak_threshold=0.30
):
    quote_clean = normalize(quote)
    freq_dict = build_frequency(segments)

    # ---------------------------------------------------------
    # Build segment-level candidates (JOINED LINES)
    # ---------------------------------------------------------
    seg_candidates = []  # (seg_idx, joined_text, ratio)

    for seg_idx, seg in enumerate(segments):
        joined = " ".join(seg["lines"]).strip()
        joined_norm = normalize(joined)

        if not joined_norm:
            continue

        ratio = SequenceMatcher(None, joined_norm, quote_clean).ratio()
        seg_candidates.append((seg_idx, joined_norm, ratio))

    if not seg_candidates:
        return {
            "segment_index": None,
            "confidence": "no-content",
            "score": 0.0,
            "segment": None
        }

    # ---------------------------------------------------------
    # Tier 1: Strong match (ONLY similarity)
    # ---------------------------------------------------------
    strong = [c for c in seg_candidates if c[2] >= strong_threshold]

    if strong:
        strong.sort(key=lambda x: x[2], reverse=True)
        seg_idx, text, score = strong[0]
        return {
            "segment_index": seg_idx,
            "confidence": "strong",
            "score": score,
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 2: Rare-anchor match
    # ---------------------------------------------------------
    rare_tokens = uncommon_tokens(quote, freq_dict)
    rare_candidates = []

    for seg_idx, text, ratio in seg_candidates:
        tokens = text.split()
        rare_overlap = set(tokens) & set(rare_tokens)
        substantive_overlap = [
            w for w in tokens
            if len(w) > 5 and w in quote_clean.split() and w != w.upper()
        ]

        if rare_overlap and substantive_overlap:
            acronym_boost = sum(1 for w in rare_overlap if w.isupper())
            hyphen_boost = sum(1 for w in rare_overlap if "-" in w)
            score = 0.8 * ratio + 0.3 * (len(rare_overlap) +
                                         2*acronym_boost +
                                         2*hyphen_boost)
            rare_candidates.append(
                (seg_idx, text, score, rare_overlap, substantive_overlap)
            )

    if rare_candidates:
        rare_candidates.sort(key=lambda x: x[2], reverse=True)
        seg_idx, text, score, ro, so = rare_candidates[0]
        return {
            "segment_index": seg_idx,
            "confidence": "rare-anchor",
            "score": score,
            "rare_overlap": list(ro),
            "substantive_overlap": list(so),
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 3: Weak similarity
    # ---------------------------------------------------------
    seg_candidates.sort(key=lambda x: (x[2], len(x[1].split())), reverse=True)
    seg_idx, text, score = seg_candidates[0]

    if score >= weak_threshold:
        return {
            "segment_index": seg_idx,
            "confidence": "weak",
            "score": score,
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 4: Very weak fallback (ALWAYS RETURNS)
    # ---------------------------------------------------------
    return {
        "segment_index": seg_idx,
        "confidence": "very-weak",
        "score": score,
        "segment": segments[seg_idx]
    }

def get_event_transcript_segmented(event_id, ds_transcripts):

    e_info = ds_transcripts.get_hearing_info(
        str(event_id)
    )
    
    event_transcript_segmented = gen_transcript_segments(
        e_info['transcript_text']
    )

    return(event_transcript_segmented)


def normalize_text(s: str) -> str:
    # Unicode normalize
    s = unicodedata.normalize("NFKC", s)

    # LaTeX quotes -> standard double quotes. Must come before
    # the backtick -> ' replacement and the collapse below, so
    # `` and '' become " (not '). Keeps matching consistent
    # now that stored transcripts carry standard quotes.
    s = s.replace("``", '"')
    s = s.replace("''", '"')

    # Replace common weird characters
    replacements = {
        "“": '"', "”": '"',
        "‘": "'", "’": "'",
        "`": "'",
        "—": "-", "–": "-",
        "\u00A0": " ",   # non-breaking space
    }
    for bad, good in replacements.items():
        s = s.replace(bad, good)

    # Collapse repeated quotes/apostrophes
    # Handles '', "" , '''', “””, etc.
    s = re.sub(r"['\"]{2,}", lambda m: m.group(0)[0], s)

    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    return s

def get_transcript_segment(
    seed_quote,
    event_id,
    ds_transcripts,
    min_words=40
):
    """
    Find the best segment for the quote, then expand backward/forward
    until the combined text has at least `min_words`.
    Normalize text while constructing the segment.
    """
    
    event_transcript_segmented = get_event_transcript_segmented(
        event_id, 
        ds_transcripts
    )

    # ---------------------------------------------------------
    # Locate the best segment
    # ---------------------------------------------------------
    segment_loc = best_guess_segment_for_quote(
        seed_quote, 
        event_transcript_segmented,
        strong_threshold=0.60,
        weak_threshold=0.30
    )
    
    segment_num = segment_loc['segment_index']

    # ---------------------------------------------------------
    # Start with a small slice around the segment
    # ---------------------------------------------------------
    start = max(segment_num - 1, 0)
    end   = min(segment_num + 1, len(event_transcript_segmented))

    # ---------------------------------------------------------
    # Helper to compute word count of the slice
    # ---------------------------------------------------------
    def slice_word_count(s, e):
        total = 0
        for item in event_transcript_segmented[s:e]:
            raw = " ".join(item["lines"])
            clean = normalize_text(raw)
            total += len(clean.split())
        return total

    # ---------------------------------------------------------
    # Expand until we reach min_words
    # ---------------------------------------------------------
    while slice_word_count(start, end) < min_words:

        expanded = False

        # expand backward
        if start > 0:
            start -= 1
            expanded = True

        # expand forward
        if end < len(event_transcript_segmented):
            end += 1
            expanded = True

        if not expanded:
            break

    # ---------------------------------------------------------
    # Build final slice with normalized "content"
    # ---------------------------------------------------------
    transcript_slice_result = []

    for item in event_transcript_segmented[start:end]:
        raw_text = " ".join(item["lines"])
        clean_text = normalize_text(raw_text)

        new_item = {k: v for k, v in item.items() if k != "lines"}
        new_item["content"] = clean_text

        transcript_slice_result.append(new_item)

    return transcript_slice_result


class CongressTranscriptMixin:
    """Turn layer for the Congress datasources.

    Owns the transcript read (as the _get_transcript_records hook),
    the reprocess that materializes turns, and the metadata read.
    Turn ids are positional; normalization changes characters, not
    boundaries, so a reprocess never shifts the ids existing
    threads were built from.
    """

    def _get_transcript_records(self, transcript_id):
        """Hook for DataSourceBase.get_transcript: return
        (records, meta) for one transcript. The base
        normalizes every record's content; this hook
        returns the stored turns (or live-segments the
        normalized transcript text when there are none)."""

        dpath_event = self.base_dir / str(transcript_id)
        fpath_norm = dpath_event / 'normalized.json'
        
        has_normalized_json = fpath_norm in list_files(dpath_event)
        
        if not has_normalized_json:
            return None
            
        norm = self.fs.read_json(fpath_norm)

        transcript_meta = {
            k: v for k, v in norm.items()
            if k not in {"transcript_text", "turns"}
        }

        # Stored turns (materialized by reprocess_segments) win over
        # live segmentation: a logic update does not silently shift
        # turn ids under existing threads. No stored turns yet means
        # live-segment the transcript text with the current logic.
        if norm.get("turns"):
            return list(norm["turns"]), transcript_meta

        transcript_segments = gen_transcript_segments(
            norm['transcript_text']
        )

        transcript = []
        for seg in transcript_segments:
            speaker = seg["speaker"]
    
            transcript.append({
                "speaker": speaker,
                "content": ' '.join(seg["lines"]),
                "id": len(transcript) + 1  # simple sequential ID
            })

        return transcript, transcript_meta

    def reprocess_segments(self, event_ids=None, dry_run=True):
        """Re-run the current speaker segmentation over the stored
        raw text and materialize the turns into normalized.json.

        The honorific splitting logic (gen_transcript_segments)
        changes over time. Turns are materialized — stored in
        normalized.json under "turns" — so a logic update does not
        silently shift turn ids under existing threads.
        get_transcript reads the stored turns when present and only
        live-segments when there are none. Run this after updating
        the splitting logic, to apply the new logic to the stored
        transcripts. No download: it reads raw_transcript.txt
        (falling back to normalized.json's transcript_text) and
        rewrites normalized.json.

        Turn ids are positional, so a logic change that merges or
        splits a turn shifts the ids after it — threads built from
        the old turns will need repair (disc.repair_threads_from_
        transcript) or regeneration. The report lists how many turns
        each event has, so you can see which events changed.

        event_ids None means every event in the log. dry_run=True
        (default) reports what would change without writing.
        Returns {reprocessed, unchanged, no_text, status} —
        reprocessed maps event_id -> number of turns written.
        """
        if event_ids is None:
            event_ids = [log["id"] for log in self.retrieve_logs()]
        reprocessed = {}
        unchanged = []
        no_text = []
        for event_id in event_ids:
            event_dir = Path(str(self.base_dir)) / str(event_id)
            norm_path = event_dir / "normalized.json"
            if not norm_path.exists():
                no_text.append(event_id)
                continue
            raw_path = event_dir / "raw_transcript.txt"
            if raw_path.exists():
                text = raw_path.read_text(encoding="utf-8")
            else:
                norm = self.fs.read_json(norm_path)
                text = norm.get("transcript_text")
            if not text:
                no_text.append(event_id)
                continue
            # Normalize before segmenting (2026-11-27): the raw file
            # is pristine, so turns materialized from it would carry
            # raw text (LaTeX `` / '' quotes, entities) — the same
            # gap the Senate text migration fixed. apply_update
            # normalizes the working copy at ingest; reprocess_
            # segments must do the same here, or a re-run undoes
            # the migration's turn fix. Safe for turn ids:
            # normalization changes characters, not boundaries.
            # Idempotent, so the normalized.json fallback is a no-op.
            text = normalize_transcript_text(text)
            segments = gen_transcript_segments(text)
            turns = []
            for seg in segments:
                turns.append({
                    "speaker": seg["speaker"],
                    "content": ' '.join(seg["lines"]),
                    "id": len(turns) + 1,
                })
            norm = self.fs.read_json(norm_path)
            if norm.get("turns") == turns:
                unchanged.append(event_id)
                continue
            if not dry_run:
                norm["turns"] = turns
                self.fs.write_json(norm_path, norm)
            reprocessed[event_id] = len(turns)
        return {
            "reprocessed": reprocessed,
            "unchanged": unchanged,
            "no_text": no_text,
            "status": "dry-run" if dry_run else "done",
        }

    def get_metadata(self, transcript_id):
        """Metadata dict for one event (normalized.json, minus
        transcript_text) — the same dict get_transcript returns
        as its second value. Returns None if there is no
        normalized.json. This is what the disc engine's
        _transcript_title reads, so thread display titles come
        from here, not from the thread record's stored title."""
        dpath_event = self.base_dir / str(transcript_id)
        fpath_norm = dpath_event / 'normalized.json'

        has_normalized_json = fpath_norm in list_files(dpath_event)

        if not has_normalized_json:
            return None

        norm = self.fs.read_json(fpath_norm)

        return {
            k: v for k, v in norm.items()
            if k not in {"transcript_text", "turns"}
        }
