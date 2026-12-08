"""Fuzzy locating and matching of short spans in long text.

Shared core behind two current callers: ``audio_utils`` (finding a
clip/quote inside a long Whisper transcription) and the transcript repair
(finding a thread's turns inside a re-processed transcript).

Each function keeps its own text normalization. Normalization depends on
the text being normalized, so there is deliberately no single shared
normalizer here -- callers normalize, then call these.

``align_token_span`` is the dynamic-programming alignment core. It works
on pre-normalized token lists and returns the best-scoring span plus its
score. Divide the score by ``len(anchor_tokens)`` for a 0-1 value; a low
score means "not in there". The caller decides the threshold.
"""

import re
import unicodedata
from difflib import SequenceMatcher


def align_token_span(anchor_tokens, text_tokens, gap_penalty=-0.3):
    """Dynamic-programming alignment of a short token list against a long one.

    Allows gaps, missing words, insertions, deletions, paraphrasing.
    Extracted from ``audio_utils.anchor_alignment``: same DP, same
    penalties, same backtrack. The only differences are that this takes
    token lists (the caller normalizes and, for audio, maps indices back
    to timestamps) and that it drops ``anchor_alignment``'s
    ``mismatch_penalty`` parameter, which that function accepts but never
    uses.

    Args:
        anchor_tokens: the short span to find, already normalized.
        text_tokens: the long token list to search, already normalized.
        gap_penalty: score for a gap on either side (negative).

    Returns:
        (best_score, start_idx, end_idx): best alignment score and the
        inclusive span of ``text_tokens`` it covers. ``start_idx`` and
        ``end_idx`` are None when no text token is used.
    """
    if not anchor_tokens:
        raise ValueError("align_token_span: anchor_tokens is empty")
    if not text_tokens:
        raise ValueError("align_token_span: text_tokens is empty")

    def token_similarity(a, b):
        """Fuzzy similarity between two tokens."""
        return SequenceMatcher(None, a, b).ratio()

    A = len(anchor_tokens)
    T = len(text_tokens)

    # DP matrix: score[i][j] = best alignment score ending at anchor i, transcript j
    score = [[0.0] * (T + 1) for _ in range(A + 1)]
    back = [[None] * (T + 1) for _ in range(A + 1)]

    best_score = float("-inf")
    best_pos = (None, None)

    for i in range(1, A + 1):
        for j in range(1, T + 1):
            sim = token_similarity(anchor_tokens[i - 1], text_tokens[j - 1])

            # Match / substitution
            match_score = score[i - 1][j - 1] + sim

            # Gap in anchor (transcript has extra word)
            gap_in_anchor = score[i][j - 1] + gap_penalty

            # Gap in transcript (anchor has extra word)
            gap_in_transcript = score[i - 1][j] + gap_penalty

            # Choose best
            best = max(match_score, gap_in_anchor, gap_in_transcript)

            score[i][j] = best

            if best == match_score:
                back[i][j] = (i - 1, j - 1)
            elif best == gap_in_anchor:
                back[i][j] = (i, j - 1)
            else:
                back[i][j] = (i - 1, j)

            # Track best endpoint
            if best > best_score:
                best_score = best
                best_pos = (i, j)

    # Backtrack to find transcript span
    i, j = best_pos
    used_transcript_indices = []

    while i > 0 and j > 0:
        pi, pj = back[i][j]
        if pj != j:  # transcript index used
            used_transcript_indices.append(j - 1)
        i, j = pi, pj

    if not used_transcript_indices:
        return best_score, None, None

    start_idx = min(used_transcript_indices)
    end_idx = max(used_transcript_indices)

    return best_score, start_idx, end_idx


def fuzzy_hook_match(hook_text: str, full_text: str, min_ratio: float = 0.8) -> bool:
    

    # -----------------------------
    # Subfunction: normalization
    # -----------------------------
    def norm(s: str) -> str:
        s = s.lower()
        s = unicodedata.normalize("NFKD", s)
        s = s.encode("ascii", "ignore").decode("ascii")
        return re.sub(r"[^a-z0-9]+", " ", s).strip()

    # -----------------------------
    # Subfunction: token overlap
    # -----------------------------
    def token_overlap(h: str, f: str) -> bool:
        h_tokens = set(norm(h).split())
        f_tokens = set(norm(f).split())
        if not h_tokens:
            return False
        return len(h_tokens & f_tokens) / len(h_tokens) >= min_ratio

    # -----------------------------
    # Fast path: normalized substring
    # -----------------------------
    h_norm = norm(hook_text)
    f_norm = norm(full_text)

    if h_norm in f_norm:
        return True

    # -----------------------------
    # Cheap fallback: token overlap
    # -----------------------------
    return token_overlap(hook_text, full_text)


def qual_fuzzy_match(str1: str, str2: str, threshold: float = 0.7):
    
    def normalize(text: str) -> str:
        """
        Remove spaces and special characters, keep only alphanumerics.
        Lowercase for consistency.
        """
        return re.sub(r'[^a-z0-9]', '', text.lower())
    """
    Compare two strings ignoring spaces and special characters.
    Returns (match_decision, similarity_score).
    """
    s1 = normalize(str1)
    s2 = normalize(str2)
    score = SequenceMatcher(None, s1, s2).ratio()
    
    return (score >= threshold, score)


def normalize(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    """Normalize and split into tokens."""
    return normalize(text).split()

def token_similarity(tokens_a, tokens_b):
    """Token-level fuzzy similarity."""
    return SequenceMatcher(None, tokens_a, tokens_b).ratio()

def closest_candidate(reference, candidates: dict):
    """
    Given a reference string and a dict of {name: candidate_string},
    return the key whose candidate is closest to the reference.
    """

    ref_tokens = tokenize(reference)

    best_key = None
    best_score = -1
    all_scores = {}

    for name, cand in candidates.items():
        cand_tokens = tokenize(cand)
        score = token_similarity(ref_tokens, cand_tokens)
        all_scores[name] = score

        if score > best_score:
            best_score = score
            best_key = name

    return best_key, best_score, all_scores
