"""custom_algos: a single source of custom algorithms for all projects.

Submodules group algorithms by area. ``custom_algos.text`` holds fuzzy
locating and matching of short spans in long text.
"""

from .text import (
    align_token_span,
    closest_candidate,
    fuzzy_hook_match,
    normalize,
    qual_fuzzy_match,
    token_similarity,
    tokenize,
)

__all__ = [
    "align_token_span",
    "closest_candidate",
    "fuzzy_hook_match",
    "normalize",
    "qual_fuzzy_match",
    "token_similarity",
    "tokenize",
]
