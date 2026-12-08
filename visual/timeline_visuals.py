"""timeline_visuals.py — the generic timeline-asset library.

One JSON list of events powers both views: the full timeline
(nofocus — spine + event list) and the deep dive (focus — header
+ spine + the focused event's card). The library is agnostic:
it knows nothing about SCOTUS, cases, or filings. A project
hands its brand in through the config — colours, fonts, kicker,
title — the way the SCOTUS project hands its brand to gen_asset.

Slice 1 (this file, 2026-11-27): the static render plus the
config. `timeline_asset_config(...)` builds and validates the
config; `generate_timeline_asset(config, out_dir)` renders the
two poster PNGs and writes `asset_info.json`. Slice 2 (not yet
built) moves the animation in — layers, sweeps, typewriter,
audio mix — reusing these same builders.

The settled design extracted here comes from the timeline
notebook (`timeline_step5_notebook.py`, vision cell): the Step 1
ring spine (direction D, gradient sky -> violet, rings with
halo and rim, focus as a filled disc, future as hollow grey
outlines, progress read with a muted track), the card language
(symbol -> detail -> speaker -> source -> timestamp, event name
NOT in the card), the fitted title sizes (case : detail ratio
1.5, detail capped at 48), and the centred focus / top-anchored
nofocus compositions. The older Batch A-G layout (labels on the
spine, blue card) is superseded and deliberately NOT in this
library — it stays in the notebook only.

Lives next to `slides.py` in libs/visual and imports it the same
way the notebook does (`sys.path` must include that directory).
Stdlib + Pillow + slides only in this slice — no moviepy, no
audio; those arrive with slice 2.

No `if __name__ == "__main__":` block (his rule — he runs
things in a notebook).
"""

import json
import re
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import slides
from slides import SlideRenderer


# ----------------------------------------------------------------
# Settled knobs (defaults). Every one is a design decision from
# the notebook, with its history in the comments there; the
# config can override any of them, so tuning still happens in
# the notebook call (e.g. timeline_asset_config(..., fill_alpha=130))
# and the library just holds the settled defaults.
# ----------------------------------------------------------------
DEFAULT_STYLE = {
    # Canvas and framing.
    "canvas_width": 1080,
    "canvas_height": 1920,
    "padding": 80,
    "background_rgb": [10, 20, 40],
    "navy_hex": "#0a1428",
    "light": "#e2e8f0",
    "grey": "#94a3b8",
    # Event-colour progression along time, sky -> violet.
    "event_c0": "#38bdf8",
    "event_c1": "#a78bfa",
    # Spine geometry. The band is 280px tall (raised from 240
    # on 2026-12-05) so the spine sits in the middle with room
    # for labels both above and below it — the event names
    # alternate sides, which doubles the horizontal room per
    # label.
    "spine_band_h": 280,
    # Side margin for the spine (2026-12-05): the first and
    # last dots sit this far from the frame edge, so the
    # timeline doesn't run into the edges. Raised from the
    # hardcoded 80 — at 80 the end labels reached to within
    # ~15px of the frame.
    "spine_margin_x": 120,
    # Edge margin for the spine labels (2026-12-05): a label's
    # edge never comes closer than this to the frame edge.
    # The clamp uses the label's own half-width plus this.
    # 0 since 2026-12-08: with the real measured width, a 40px
    # margin pushed "Petition Filed" right of its dot (the dot
    # is at spine_margin_x=120 and the label is ~281px wide,
    # so it cannot centre on the dot at all unless it runs to
    # the frame edge); the end labels now centre on their dots
    # as far as the frame allows.
    "label_edge_margin": 0,
    # Gap between the spine band and the card (2026-12-05,
    # raised from the hardcoded 40): the below-spine labels
    # live in the band's lower half, and the card sits further
    # down so they have breathing room. Tightened 80 -> 60 on
    # 2026-12-07 to give the card back the room the docket
    # line and the bigger spine labels took; 60 -> 40 on
    # 2026-12-08 to bring the card closer to the timeline so
    # the window can run longer downward.
    "spine_card_gap": 40,
    # Gap between the header and the timeline (2026-12-05):
    # the gap_after on the last header block (the subtitle
    # when there is one, the title when there isn't). The
    # title and the timeline were too close at the old
    # values (28 with no subtitle, 48 after a subtitle), so
    # this is 80 — and the header divider below sits in it,
    # so the total header-to-spine distance is this plus the
    # divider block (24) plus divider_spine_gap. Tightened
    # 80 -> 60 on 2026-12-07 (see spine_card_gap).
    "header_spine_gap": 60,
    # Gap between the header divider and the spine band
    # (2026-12-05): the gap_after on the divider block.
    # Tightened 40 -> 30 on 2026-12-07 (see spine_card_gap).
    "divider_spine_gap": 30,
    # The header divider (2026-12-05): a very subtle
    # horizontal line between the header and the timeline,
    # visible on the left and fading to transparent on the
    # right. header_divider_alpha is the left end's opacity
    # (it fades to 0 at the right edge); show_header_divider
    # turns the line off entirely (the gap stays).
    "header_divider_alpha": 0.35,
    "show_header_divider": True,
    "spine_line_thickness": 6,
    "ring_r": 20,
    "ring_stroke": 6,
    "focus_r": 30,
    "halo_pad": 10,
    "halo_alpha": 0.14,
    "focus_halo_alpha": 0.45,
    "focus_halo_pad": 18,
    "outer_border_width": 1.5,
    "outer_border_gap": 0,
    "outer_border_lighten": 0.5,
    "track_color": "#475569",
    "future_outline_color": "#64748b",
    "future_outline_width": 2,
    "focus_label_size": 44,
    "focus_label_gap": 40,
    "focus_label_clamp": 180,
    # Non-focus spine labels (2026-12-05): in the focus view
    # every event's name sits by its dot. The focus event is
    # white bold at focus_label_size; the others are greyed out
    # (the muted grey, regular weight) at this size. 36px —
    # the same size as the focus label (raised from 28 on
    # 2026-12-05, when the greyed-out names still read as
    # small). The focus is now marked by colour (white) and
    # weight (bold) alone, not size; the alternating sides
    # leave room for all of them at 36px. A label wider than
    # its slot wraps onto two lines at " / " instead of
    # crowding its neighbour (see spine_elements).
    "spine_label_size": 44,
    # Nofocus list geometry (spine + event list, one SVG).
    "list_height": 1480,
    "list_spine_y": 60,
    "list_top": 200,
    "list_bottom": 1430,
    "list_dot_r": 10,
    "list_name_size": 44,
    "list_date_size": 28,
    # Header. These are the RENDERED sizes now that g is capped
    # at 1.0 (2026-11-28) — g no longer inflates them, so the
    # logical sizes have to carry the full size. 40/42 (up from
    # 28/30) still fit the 26-12 kicker/subtitle on one line
    # (measured max one-line sizes 45/47 at a 920px width), with
    # headroom for a somewhat longer string.
    "kicker_size": 40,
    # Gap between the title and the subtitle (2026-12-05, raised
    # from the hardcoded 10 — the title and subtitle read as one
    # block). A knob, so it can be tuned per asset. Tightened
    # 28 -> 20 on 2026-12-07 (see spine_card_gap).
    "title_subtitle_gap": 20,
    "subtitle_size": 42,
    "kicker_color_rgb": [56, 189, 248],
    # Title / detail fitting (inviolable ratio, capped detail).
    # The case name : detail ratio (the typographic hierarchy:
    # detail = title / ratio). The library default is 1.5; a
    # project sets its own through its brand (or a knob) — the
    # ratio is the project's visual identity, not a library
    # internal. SCOTUS uses 2.6 (a ~30% smaller detail).
    "title_detail_ratio": 1.5,
    "detail_max_size": 48,
    # The title's maximum RENDERED (effective) size — the size
    # the title actually appears at on the poster (logical size
    # x g), not the logical size the fit scans. The fit picks the
    # largest effective size that fits in two lines, and for a
    # short title that can be very large (a 12-char title fitted
    # at logical 120). Capping the effective size keeps a short
    # title from rendering huge. 120 keeps the sample ("Smith v.
    # United States", effective ~112) and the 26-12 short title
    # (~90) unchanged, and reins in the short-title cases.
    "title_max_size": 120,
    # The title fit's minimum global scale: a candidate title
    # size is accepted only if the layout's scale g is at least
    # this. 1.0 means no scale-down at all; 0.8 (the default,
    # set 2026-11-28) allows the layout to shrink up to 20% to
    # fit a long title (a real case name) in two lines, rather
    # than failing the fit.
    "title_min_g": 0.8,
    # The global scale's maximum: g never grows past this.
    # 1.0 (the default, set 2026-11-28) makes g a pressure
    # valve only — it shrinks when there is too much content
    # and never inflates a short layout (which is what made
    # the title huge and the header wrap). Passed through to
    # slides.py's renderer as layout_spec["max_scale"]; None
    # means no cap (the old scale-up behaviour).
    "max_scale": 1.0,
    # Card.
    "card_width": 920,
    "card_margin_x": 80,
    "card_radius": 32,
    "card_padding": 40,
    # Card bottom padding (2026-12-07): the box extends
    # further down than the sides/top, so the card reads
    # taller and fills the frame below the text. The poster's
    # chunk card is short (only the first window), so extra
    # bottom room keeps it from looking small. Tune it — a
    # larger value pushes the box further down.
    "card_padding_bottom": 100,
    "card_border_width": 2,
    "card_shadow_offset": [0, 10],
    "card_shadow_blur": 16,
    "card_shadow_alpha": 80,
    "fill_alpha": 130,
    # Detail font sizes (2026-12-07): direct overrides so the
    # user can tune them in the brand instead of going back
    # and forth. None means "derive it" (the old behaviour).
    # detail_size — the detail text itself, exact (no step-down
    # when set). detail_source_size — the header at the top
    # (source/speaker/date), exact. Both are brand keys.
    "detail_size": None,
    "detail_source_size": None,
    # Gap between detail lines in the card (2026-12-07):
    # tightened from slides' default 10 to 6 so more lines
    # fit in the window, then back to 10 on 2026-12-08 —
    # 6 was too tight for 56px bold across 8 lines. The
    # window is set by the line cap, not the gap, so 10 costs
    # no lines. A brand key, so it can be tuned per project
    # alongside the detail sizes.
    "detail_line_gap": 10,
    # Scroll mode for long excerpts (2026-12-07): when the
    # detail is longer than this many words, the video scrolls
    # it instead of showing it all at once — a wall of tiny
    # text is unreadable. The poster shows only the video's
    # own first window at the readable detail size, not the
    # whole text; the video carries the full text by scrolling.
    # The window scrolls up as the typewriter types, so the
    # current line stays visible. The threshold is the same 55
    # words where the detail font hits its smallest step.
    "scroll_words_threshold": 55,
    # Poster chunk cap (2026-12-07): the poster shows the
    # video's first window, but never more than this many
    # lines. A long first window makes the card so tall that
    # the layout scales everything down to fit — the text ends
    # up small anyway. Capping the chunk keeps the font large;
    # readability wins over an exact window match (the fade
    # masks the size difference). Tune it — fewer lines, larger
    # text; more lines, smaller text. Raised 6 -> 8 on
    # 2026-12-08 so the window runs longer downward.
    "poster_max_lines": 8,
    # Step 6 — text-driven duration (the text is the centre of
    # gravity, so the duration comes from the text, not audio).
    "reading_wps": 3.0,
    "spine_draw_s": 1.0,
    "node_s": 0.15,
    "hold_s": 1.0,
    # Animation speeds (slice 2), split at the typewriter:
    # intro_speed is how fast the spine/timeline appears
    # (header, track, sweeps, label, card background); type_speed
    # is how fast the typing goes (each keystroke, and the
    # metadata fade + hold after it). 1.0 is the designed pace
    # for each.
    "intro_speed": 5.0,
    "type_speed": 1.0,
    # Poster hold + fade (2026-12-07): the poster (the opening
    # chunk) holds fully visible for poster_hold_s, then fades
    # out over poster_fade_s, and the scroll/typing begins
    # after the fade. The fade is a dissolve, not a hard cut,
    # so the poster's chunk gives way to the scrolling text
    # without a jump.
    "poster_hold_s": 0.1,
    "poster_fade_s": 0.5,
    # Audio gain (slice 2): scales just the typewriter keys and
    # the spacebar (not the gavel or the room tone). 1.0 is the
    # recorded level, 0.2 is 20% of it.
    # Sound gains (1.0 = the recorded level). The background
    # (gavel + room tone) plays at full volume; the key and
    # spacebar clicks are the user's own recordings, gained
    # down to 0.2. These replaced the single type_gain, which
    # scaled keys and spaces together and left the background
    # ungained. A project sets them through its brand.
    "background_gain": 1.0,
    "key_gain": 0.2,
    "space_gain": 0.2,
    # The keystroke fade (2026-12-07): for a long excerpt the
    # clicks run for a long time, and the same few recorded
    # clicks repeated hundreds of times wear thin. The clicks
    # fade down over the first key_fade_s seconds of typing,
    # from full gain to key_fade_floor, then hold at the floor
    # — prominent while the typewriter is established, then a
    # quiet texture under the room tone while the viewer reads.
    # The gavel and room tone are not faded. 0.3 keeps the
    # clicks audible (they are already at key_gain 0.2, so the
    # floor is 6% of the recorded level). key_fade_s 0 (or
    # floor 1.0) disables the fade.
    "key_fade_s": 5.0,
    "key_fade_floor": 0.3,
    # The music bed (2026-12-07): the gain for the bed file
    # in the sounds dir, when one is present. 0.15 keeps it a
    # quiet layer under the typing and the room tone. No bed
    # file means no bed (load_sounds leaves it None and the
    # mix is unchanged), so the bed is added or removed by
    # dropping the file in or out of the sounds dir.
    "bed_gain": 0.15,
    # The bed's filename in the sounds dir (2026-12-07).
    # Default "bed.wav"; a project that keeps the piece's own
    # name (e.g. "Gymnopédie No. 1.wav") sets this to that
    # filename, in its brand or per asset.
    "bed_file": "bed.wav",
    # The subtitle is a short description of the case, not a
    # paragraph. The config validation caps it at this many
    # characters, so a long subtitle can't push the header
    # tall enough to shrink the whole asset (or break the
    # title fit). A project can allow a longer subtitle by
    # raising this through its brand.
    "subtitle_max_chars": 250,
}

FONT_CANDIDATES = {
    "regular": [
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "bold": [
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
}


def resolve_fonts(fonts=None, candidates=None):
    """Resolve {"regular": path, "bold": path} TTFs.

    A caller-supplied dict wins as-is (missing paths fail loud
    in the renderer); otherwise the first existing candidate
    per face wins, exactly as the notebook did.
    """
    if fonts is not None:
        return dict(fonts)
    candidates = candidates or FONT_CANDIDATES
    resolved = {}
    for name, paths in candidates.items():
        for p in paths:
            if Path(p).exists():
                resolved[name] = p
                break
        else:
            raise FileNotFoundError(
                f"No TTF found for font '{name}'. "
                "Pass fonts={'regular': ..., 'bold': ...}."
            )
    return resolved


# Style keys that hold a colour: they must be #rrggbb, so a
# typo'd colour ("navy" instead of "#0a1428") fails at config
# time instead of breaking the render later.
_COLOUR_KEYS = {"navy_hex", "event_c0", "event_c1",
                "track_color", "future_outline_color"}
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def resolve_style(overrides=None):
    """The settled defaults with caller overrides applied.

    Unknown override keys fail loud — a typo'd knob must not
    silently do nothing — and colour knobs must be #rrggbb.
    """
    style = dict(DEFAULT_STYLE)
    for key, value in (overrides or {}).items():
        if key not in style:
            raise ValueError(
                f"timeline_visuals: unknown style knob {key!r} "
                f"(see DEFAULT_STYLE)"
            )
        if (key in _COLOUR_KEYS
                and not (isinstance(value, str)
                         and _HEX_RE.match(value))):
            raise ValueError(
                f"timeline_visuals: style knob {key!r} must be a "
                f"#rrggbb colour, got {value!r}"
            )
        style[key] = value
    return style


# ----------------------------------------------------------------
# Events: validation and focus normalisation.
# ----------------------------------------------------------------
def _event_sort_key(e):
    """Sort by date; an event with no date (an unreached stage)
    sorts last. The sort is stable, so dateless events keep
    their input order — the stage order the caller built."""
    return e.get("date") or "9999-12-31"


def _is_unreached(e):
    """Whether an event is a stage that has not happened yet
    (a greyed-out node). Explicit flag only: an event is
    unreached iff it carries reached=False."""
    return e.get("reached") is False


def validate_events(events, focus=None):
    """Fail loud on a bad event list; return the events sorted
    by date (stable: same date keeps input order; dateless
    events sort last, in input order).

    Each event needs id and name; date is required for a
    reached event, and optional for an unreached one (an
    event with reached=False is a stage that has not happened
    yet — it has no date, and it renders greyed out). kind
    defaults to "description"; a quote MUST have a speaker (a
    quote is something someone said). desc is required only
    for the focus event(s): the card, the duration, and the
    animation only ever read the focus event's desc. A
    non-focus event is rendered as a dot (spine) and a name +
    date row (list), so it needs no desc — id, date, and name
    are enough. A focus=None config needs no desc at all.
    (focus is the raw focus — a string, a list of ids, or
    None — and an unknown focus id fails loud here, via
    normalise_focus.) A focus event must be reached: you
    cannot focus a stage that has not happened.
    """
    if not isinstance(events, list) or not events:
        raise ValueError(
            "timeline_visuals: events must be a non-empty list"
        )
    problems = []
    seen = set()
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            problems.append(f"event {i} must be a dict, got {e!r}")
            continue
        for key in ("id", "name"):
            if not e.get(key):
                problems.append(
                    f"event {i} is missing {key!r}: {e!r}"
                )
        if not _is_unreached(e) and not e.get("date"):
            problems.append(
                f"event {i} is missing 'date': {e!r} "
                "(a reached event needs a date; an unreached "
                "one sets reached=False)"
            )
        if e.get("id") in seen:
            problems.append(f"duplicate event id {e.get('id')!r}")
        seen.add(e.get("id"))
        if e.get("kind", "description") == "quote" and not e.get("speaker"):
            problems.append(
                f"event {e.get('id')!r} is kind 'quote' but has no "
                "speaker — a quote must say who said it"
            )
        if e.get("kind") not in (None, "quote", "description"):
            problems.append(
                f"event {e.get('id')!r} has unknown kind "
                f"{e.get('kind')!r}"
            )
    if problems:
        raise ValueError(
            "timeline_visuals: invalid events:\n"
            + "\n".join(f"  - {p}" for p in problems)
        )
    # The focus ids (fail loud on an unknown focus id). An
    # unreached focus is the sharper error, so it is checked
    # first: an unreached stage has no desc either, and the
    # missing-desc message would hide the real problem (the
    # stage has not happened). Then desc is required only for
    # the (reached) focus events. A non-focus event with a
    # desc keeps it (it is stored in asset_info.json); one
    # without is fine.
    focus_ids = normalise_focus(events, focus)
    unreached_focus = [e["id"] for e in events
                       if e["id"] in focus_ids and _is_unreached(e)]
    if unreached_focus:
        raise ValueError(
            "timeline_visuals: invalid events:\n"
            + "\n".join(f"  - focus event {fid!r} is unreached "
                        "(reached=False) — a focus has to be a "
                        "stage that happened"
                        for fid in unreached_focus)
        )
    missing = [e["id"] for e in events
               if e["id"] in focus_ids and not e.get("desc")]
    if missing:
        raise ValueError(
            "timeline_visuals: invalid events:\n"
            + "\n".join(f"  - focus event {fid!r} is missing 'desc'"
                        for fid in missing)
        )
    # Normalise every desc's whitespace (2026-12-07): the
    # card's wrap_text splits on ANY whitespace and rejoins
    # with single spaces, so a desc with newlines or double
    # spaces — as a PDF excerpt arrives — does not join back
    # to itself. _card_text_layer finds the detail by that
    # join, so an unnormalised desc raised StopIteration
    # there (and the keystroke count, taken from the raw
    # desc, would not match the typed stream either).
    # Collapsing whitespace here makes the stored desc the
    # text the card actually displays, and keeps the lookup
    # and the keystrokes consistent.
    for e in events:
        if e.get("desc"):
            e["desc"] = " ".join(e["desc"].split())
    return sorted(events, key=_event_sort_key)


def normalise_focus(events, focus):
    """Focus as a list of event ids: None -> [], "e5" -> ["e5"],
    ["e1", "e5"] stays. Unknown ids fail loud."""
    by_id = {e["id"] for e in events}
    if focus is None:
        focus_ids = []
    elif isinstance(focus, str):
        focus_ids = [focus]
    else:
        focus_ids = list(focus)
    for fid in focus_ids:
        if fid not in by_id:
            raise ValueError(
                f"timeline_visuals: unknown focus id {fid!r}"
            )
    return focus_ids


# ----------------------------------------------------------------
# Colour helpers.
# ----------------------------------------------------------------
def _lerp_hex(c1, c2, t):
    """Blend two #rrggbb colours; t=0 -> c1, t=1 -> c2."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def _hex_to_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def _lighter(rgb, t=0.5):
    return [round(c + (255 - c) * t) for c in rgb]


def event_color(i, n, style):
    return _lerp_hex(style["event_c0"], style["event_c1"],
                     i / (n - 1) if n > 1 else 0.0)


# ----------------------------------------------------------------
# Spine: the Step 1 ring spine (direction D) as SVG elements.
# ----------------------------------------------------------------
def _label_text_width(text, size, weight, fonts):
    """Width of a spine label in px, or None when it cannot be
    measured (no fonts). Measured with the real font, not the
    0.55em-per-char estimate — the estimate overstates narrow
    names ("Petition Filed" measures 281px against an estimate
    of 339px at 44px), which pushes the first label right of
    its dot. Falls back to the estimate when fonts is None.
    """
    if not fonts:
        return None
    path = fonts.get("bold" if weight == "bold" else "regular")
    if not path:
        return None
    try:
        font = ImageFont.truetype(str(path), int(size))
    except Exception:
        return None
    return font.getlength(text)


def spine_elements(events, focus_id=None, style=None, width=1080,
                   spine_y=100, max_dot=None, gradient_end=None,
                   show_label=True, show_gradient=True,
                   show_track=True, min_dot=0, fonts=None):
    """The spine + nodes (+ focus label) as SVG elements — defs,
    line, halo circles, ring dots / the filled focus dot / the
    hollow future outlines — to embed inside an <svg>.

    focus_id=None -> all reached rings equal and opaque, full
    gradient line, no label (the nofocus spine); otherwise the
    focus is a filled disc, the rings before it are the normal
    coloured rings (opaque, as in nofocus), the rings after it
    are hollow grey outlines (a step that has not happened
    yet), and the line reads as progress: a muted track across
    the whole span with the gradient drawn only from the start
    to the focused dot. An event with reached=False is a stage
    that has not happened yet: it renders as a hollow grey
    outline (the "future" role) in BOTH views, and in the
    nofocus view the gradient stops at the last reached dot
    with the muted track running past it. The stage parameters
    (min_dot/max_dot/gradient_end/show_label/show_gradient/
    show_track) are animation only; the defaults reproduce the
    static spine.
    """
    style = style or dict(DEFAULT_STYLE)
    ordered = sorted(events, key=_event_sort_key)
    n = len(ordered)
    x1, x2 = (style["spine_margin_x"],
              width - style["spine_margin_x"])
    focus_i = next((i for i, e in enumerate(ordered)
                    if e["id"] == focus_id), None)
    focus_cx = (None if focus_i is None else
                x1 if n == 1 else x1 + focus_i * (x2 - x1) / (n - 1))
    parts = [
        "<defs>",
        f'<linearGradient id="spine-line" gradientUnits="userSpaceOnUse" '
        f'x1="{x1}" y1="0" x2="{x2}" y2="0">',
        f'<stop offset="0" stop-color="{style["event_c0"]}" />',
        f'<stop offset="1" stop-color="{style["event_c1"]}" />',
        "</linearGradient>",
    ]

    def _role(i):
        # An unreached stage is "future" in both views: it has
        # not happened yet, whatever the focus is.
        if _is_unreached(ordered[i]):
            return "future"
        if focus_i is None:
            return "nofocus"
        if i == focus_i:
            return "focus"
        return "past" if i < focus_i else "future"

    for i in range(n):
        if _role(i) == "future":
            continue
        if i < min_dot:
            continue
        if max_dot is not None and i > max_dot:
            continue
        col = event_color(i, n, style)
        a = (style["focus_halo_alpha"] if _role(i) == "focus"
             else style["halo_alpha"])
        parts.append(
            f'<radialGradient id="halo-{i}">'
            f'<stop offset="0" stop-color="{col}" stop-opacity="{a}" />'
            f'<stop offset="1" stop-color="{col}" stop-opacity="0" />'
            f"</radialGradient>")
    parts.append("</defs>")
    # Halos first (behind the line and the rings). Future dots
    # have none, and neither do dots outside [min_dot, max_dot].
    for i, e in enumerate(ordered):
        if _role(i) == "future":
            continue
        if i < min_dot:
            continue
        if max_dot is not None and i > max_dot:
            continue
        cx = x1 if n == 1 else x1 + i * (x2 - x1) / (n - 1)
        # The focus halo is wider than the rings' (focus_halo_pad
        # vs halo_pad), so the filled dot's glow stands out.
        r = ((style["focus_r"] + style["focus_halo_pad"])
             if e["id"] == focus_id
             else style["ring_r"] + style["halo_pad"])
        parts.append(
            f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{r}" '
            f'fill="url(#halo-{i})" />')
    # Line. Nofocus: the full gradient line. Focus: a progress
    # read — the muted track across the whole span, then the
    # gradient only from the start to the focused dot. The gradient
    # is userSpaceOnUse across the full span, so the progress
    # segment shows sky -> the focus event's colour, matching the
    # dots it passes.
    if focus_cx is None:
        grad_end = x2 if gradient_end is None else gradient_end
        if show_gradient:
            # Unreached stages: the gradient is the progress so
            # far — it stops at the last reached dot, and the
            # muted track runs past it to the end. All reached:
            # the full gradient, as before. An explicit
            # gradient_end (the animation's sweep) wins.
            if gradient_end is None and show_track:
                reached = [i for i, e in enumerate(ordered)
                           if not _is_unreached(e)]
                if reached and max(reached) < n - 1:
                    last_x = (x1 if n == 1 else
                            x1 + max(reached) * (x2 - x1) / (n - 1))
                    parts.append(
                        f'<line x1="{x1}" y1="{spine_y}" x2="{x2}" y2="{spine_y}" '
                        f'stroke="{style["track_color"]}" stroke-width="{style["spine_line_thickness"]}" />')
                    grad_end = last_x
            parts.append(
                f'<line x1="{x1}" y1="{spine_y}" x2="{grad_end:.0f}" y2="{spine_y}" '
                f'stroke="url(#spine-line)" stroke-width="{style["spine_line_thickness"]}" />')
    else:
        if show_track:
            parts.append(
                f'<line x1="{x1}" y1="{spine_y}" x2="{x2}" y2="{spine_y}" '
                f'stroke="{style["track_color"]}" stroke-width="{style["spine_line_thickness"]}" />')
        if show_gradient:
            grad_end = focus_cx if gradient_end is None else gradient_end
            parts.append(
                f'<line x1="{x1}" y1="{spine_y}" x2="{grad_end:.0f}" y2="{spine_y}" '
                f'stroke="url(#spine-line)" stroke-width="{style["spine_line_thickness"]}" />')
    # Dots. A navy mask disc goes under each dot first: without it
    # the line shows through the hollow centre. Past/nofocus rings
    # are the coloured ring (navy centre = negative space) with a
    # slim near-white rim just outside it; the focus is a filled
    # disc with the same rim; future dots are a plain hollow grey
    # outline — navy disc, thin grey stroke, no rim, no halo.
    for i, e in enumerate(ordered):
        if i < min_dot:
            continue
        if max_dot is not None and i > max_dot:
            continue
        cx = x1 if n == 1 else x1 + i * (x2 - x1) / (n - 1)
        col = event_color(i, n, style)
        role = _role(i)
        if role == "future":
            mask_r = (style["ring_r"]
                      + style["future_outline_width"] / 2 + 1)
            parts.append(
                f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{mask_r:.2f}" '
                f'fill="{style["navy_hex"]}" />')
            parts.append(
                f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{style["ring_r"]}" '
                f'fill="{style["navy_hex"]}" fill-opacity="1" '
                f'stroke="{style["future_outline_color"]}" '
                f'stroke-width="{style["future_outline_width"]}" />')
            continue
        if role == "focus":
            disc = (f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{style["focus_r"]}" '
                    f'fill="{col}" />')
            edge = style["focus_r"]
        else:
            disc = (f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{style["ring_r"]}" '
                    f'fill="{style["navy_hex"]}" fill-opacity="1" stroke="{col}" '
                    f'stroke-width="{style["ring_stroke"]}" />')
            edge = style["ring_r"] + style["ring_stroke"] / 2
        rim_r = (edge + style["outer_border_gap"]
                 + style["outer_border_width"] / 2)
        mask_r = rim_r + style["outer_border_width"] / 2
        rim_col = _lerp_hex(col, "#ffffff",
                            style["outer_border_lighten"])
        parts.append(
            f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{mask_r:.2f}" '
            f'fill="{style["navy_hex"]}" />')
        parts.append(disc)
        parts.append(
            f'<circle cx="{cx:.0f}" cy="{spine_y}" r="{rim_r:.2f}" '
            f'fill="none" stroke="{rim_col}" '
            f'stroke-width="{style["outer_border_width"]}" />')
    # Spine labels (2026-12-05): in the focus view, every
    # event's name sits by its dot — alternating above and
    # below the spine (even indices above, odd below). The
    # focus event is white bold at the focus label size; every
    # other event is greyed out (the muted grey, regular
    # weight, smaller) — visible, but clearly not the focus.
    # The card no longer carries the event name, so these
    # labels are where the viewer learns which step each dot
    # is. Alternating doubles the horizontal room per label
    # (same-side labels are two dots apart), which is what
    # lets them run at 28px without crowding. Each label's
    # centre is clamped to its own estimated half-width, so an
    # edge label stays on-frame without being pushed further
    # inward than it has to be (the old fixed clamp crowded the
    # edge labels into their neighbours). A label wider than
    # its slot (the dot spacing, less a margin) wraps onto two
    # lines at " / " — the only stage name that needs it is
    # "Opinion / Dissent", and the break is a natural one, so
    # the rule is generic, not a special case. Lines stack
    # downward from the label's baseline on both sides. Gated
    # by show_label, like the old focus-only label; the nofocus
    # view (focus None) has no spine labels — its list below
    # carries the names.
    # Labels are gated by show_label ONLY — never by the
    # min_dot/max_dot stage range. The animation's label
    # layer passes max_dot=-1 to suppress the dots (no index
    # satisfies i <= -1), and that same filter used to
    # suppress every label too, so the label layer came out
    # blank and no event names ever appeared in the video.
    # The labels reveal all at once (one layer, one fade),
    # so there is no per-label range to honour.
    if focus_i is not None and show_label:
        above_y = spine_y - style["focus_r"] - style["focus_label_gap"]
        below_y = spine_y + style["focus_r"] + style["focus_label_gap"]
        slot = ((x2 - x1) / (n - 1) - 20) if n > 1 else width
        for i, e in enumerate(ordered):
            cx = x1 if n == 1 else x1 + i * (x2 - x1) / (n - 1)
            if i == focus_i:
                size = style["focus_label_size"]
                weight = "bold"
                fill = "#ffffff"
            else:
                size = style["spine_label_size"]
                weight = "normal"
                fill = style["grey"]
            # Half-width: the measured text width when fonts
            # are available, else the 0.55em-per-char estimate.
            # The estimate overstates narrow names, which is
            # what pushed "Petition Filed" right of its dot.
            name = e["name"]
            lines = [name]
            if (len(name) * size * 0.55 > slot
                    and " / " in name):
                head, tail = name.split(" / ", 1)
                lines = [head + " /", tail]
            _measured = None
            if fonts:
                _w = [_label_text_width(ln, size, weight, fonts)
                      for ln in lines]
                if all(w is not None for w in _w):
                    _measured = max(_w) / 2
            half = (_measured if _measured is not None else
                    max(len(ln) for ln in lines) * size * 0.55 / 2)
            edge = style["label_edge_margin"]
            label_cx = min(max(cx, edge + half),
                           width - edge - half)
            base_y = above_y if i % 2 == 0 else below_y
            for j, ln in enumerate(lines):
                parts.append(
                    f'<text x="{label_cx:.0f}" '
                    f'y="{base_y + j * size * 1.2:.0f}" '
                    f'font-family="sans-serif" font-weight="{weight}" '
                    f'font-size="{size}" fill="{fill}" '
                    f'text-anchor="middle">{ln}</text>')
    return "\n".join(parts)


def header_divider_svg(style=None, width=1080, height=24):
    """The header divider (2026-12-05): a very subtle
    horizontal line that sits between the header and the
    timeline. It starts visible on the left (the muted grey
    at header_divider_alpha) and fades to transparent on the
    right, so it marks where the header ends without
    competing with the spine. 2px thick, inset 80px each
    side, centred vertically in a 24px block. The fade is an
    SVG linearGradient in userSpaceOnUse, so it runs the
    full width of the line."""
    style = style or dict(DEFAULT_STYLE)
    x1 = 80
    x2 = width - 80
    y = (height - 2) // 2
    alpha = style["header_divider_alpha"]
    col = style["grey"]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}">\n'
        f'  <defs><linearGradient id="hdrfade" '
        f'gradientUnits="userSpaceOnUse" x1="{x1}" y1="0" '
        f'x2="{x2}" y2="0">\n'
        f'    <stop offset="0" stop-color="{col}" '
        f'stop-opacity="{alpha}"/>\n'
        f'    <stop offset="1" stop-color="{col}" '
        f'stop-opacity="0"/>\n'
        f'  </linearGradient></defs>\n'
        f'  <rect x="{x1}" y="{y}" width="{x2 - x1}" height="2" '
        f'fill="url(#hdrfade)"/>\n'
        f'</svg>')


def focus_spine_svg(events, focus_id, style=None, width=1080,
                    height=280, fonts=None, **stage):
    """Spine for the focus asset: the shared ring spine in a
    band. Stage parameters pass through to spine_elements (the
    animation renders the spine in layers); the defaults give
    the static spine. fonts ({"regular", "bold"} paths) lets
    the label clamp measure the real text width; without it
    the clamp falls back to the 0.55em-per-char estimate.
    """
    style = style or dict(DEFAULT_STYLE)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}">\n'
        + spine_elements(events, focus_id=focus_id, style=style,
                         width=width, spine_y=height // 2,
                         fonts=fonts, **stage)
        + "\n</svg>")


def list_svg(events, style=None, width=1080, height=None,
             spine_y=None, top=None, bottom=None):
    """Spine at the top (no labels) + the event list below, one
    SVG. Rows are spaced to fill the height, so the frame fills
    from the top instead of floating centred. The vision cell
    calls it with a shorter height so a header fits above it."""
    style = style or dict(DEFAULT_STYLE)
    height = style["list_height"] if height is None else height
    spine_y = style["list_spine_y"] if spine_y is None else spine_y
    top = style["list_top"] if top is None else top
    bottom = style["list_bottom"] if bottom is None else bottom
    ordered = sorted(events, key=_event_sort_key)
    n = len(ordered)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             spine_elements(events, focus_id=None, style=style,
                            width=width, spine_y=spine_y)]
    # List rows, evenly spaced from top to bottom. Each row: a
    # dot in the event's colour, the name (bold, white), and the
    # date under it (smaller, grey). An unreached stage is
    # greyed out: a grey dot, the name in the muted grey (not
    # bold white), and no date line (it has no date yet).
    for i, e in enumerate(ordered):
        y = top if n == 1 else top + i * (bottom - top) / (n - 1)
        if _is_unreached(e):
            col = style["future_outline_color"]
            name_fill = style["grey"]
            name_weight = "normal"
            date_text = ""
        else:
            col = event_color(i, n, style)
            name_fill = style["light"]
            name_weight = "bold"
            date_text = _human_date(e.get("date"))
        parts.append(
            f'<circle cx="120" cy="{y + 10:.0f}" r="{style["list_dot_r"]}" fill="{col}" />')
        parts.append(
            f'<text x="160" y="{y:.0f}" font-family="sans-serif" '
            f'font-weight="{name_weight}" font-size="{style["list_name_size"]}" fill="{name_fill}">{e["name"]}</text>')
        parts.append(
            f'<text x="160" y="{y + 52:.0f}" font-family="sans-serif" '
            f'font-size="{style["list_date_size"]}" fill="{style["grey"]}">{date_text}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ----------------------------------------------------------------
# Header and card.
# ----------------------------------------------------------------
def header_blocks(title, kicker, subtitle, case_size, style=None):
    """The asset framing: kicker, title (fitted size), subtitle.
    The title is the asset's headline — the case name for a
    SCOTUS asset, anything else for another project."""
    style = style or dict(DEFAULT_STYLE)
    blocks = []
    if kicker:
        blocks.append({"type": "text", "text": kicker, "font": "regular",
                       "size": style["kicker_size"],
                       "color": style["kicker_color_rgb"], "align": "left",
                       "gap_after": 12})
    # The last header block carries the header-to-timeline
    # gap (header_spine_gap); the title-to-subtitle gap
    # (title_subtitle_gap) only applies when a subtitle
    # follows the title.
    blocks.append({"type": "text", "text": title, "font": "bold",
                   "size": case_size, "color": [255, 255, 255],
                   "align": "left",
                   "gap_after": (style["title_subtitle_gap"] if subtitle
                                 else style["header_spine_gap"])})
    if subtitle:
        blocks.append({"type": "text", "text": subtitle, "font": "regular",
                       "size": style["subtitle_size"],
                       "color": [226, 232, 240], "align": "left",
                       "gap_after": style["header_spine_gap"]})
    return blocks


def _human_date(iso):
    """An ISO date ("2026-12-04") as a human date ("Dec 4, 2026").

    Returns "" for a missing date and the input unchanged when
    it is not an ISO date, so a render never fails on a date it
    cannot read. Used for the card header and the nofocus list,
    so both posters show the same format.
    """
    if not iso:
        return ""
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return iso
    return f"{d:%b} {d.day}, {d.year}"


def card_block(event, events, fonts, style=None, detail_base=None,
               symbol=None, detail_words=None, show_meta=True):
    """The focus card in the event's own colour. The card's
    universal language, top to bottom:
      source    — a short identifier for the verifiable
                  reference that backs the event up. At the top
                  (2026-12-07) so the audience knows the
                  document before reading a long quote.
      speaker   — who said it, in the header with the source.
                  REQUIRED when kind is "quote" — a quote is
                  something someone said, so it must have a
                  speaker (fail loud if it doesn't). A
                  description has no speaker.
      timestamp — the time element (the event's date), in the
                  header with the source.
      symbol    — type marker for the detail, derived from the
                  event's kind (a quote gets the quote mark; a
                  description gets none). An explicit symbol
                  argument overrides the kind.
      detail    — the event's detail: the quote, or the
                  description of the event.
    Nothing stays in the bottom metadata — the source, speaker,
    and date all moved to the top (2026-12-07). The event's
    name is NOT in the card — the spine's focus label is where
    the viewer learns which step this is.

    detail_base overrides the fitted size (the fit's trial
    layouts pass the candidate's implied base). detail_words /
    show_meta are animation only: detail_words shows only the
    first N words of the detail (the typewriter), and
    show_meta=False hides the speaker/source/timestamp until
    the detail is fully typed.
    """
    style = style or dict(DEFAULT_STYLE)
    if detail_base is None:
        raise ValueError(
            "timeline_visuals: card_block needs detail_base — "
            "fit it with fit_title_sizes first"
        )
    kind = event.get("kind", "description")
    if kind == "quote" and not event.get("speaker"):
        raise ValueError(
            f"timeline card: event {event.get('id')} is kind 'quote' "
            "but has no speaker — a quote must say who said it")
    if symbol is None:
        # The detail is always quoted text — an excerpt from a
        # filed doc or a transcript — so the quote mark is
        # always shown, not only for kind="quote" (spoken).
        # A description (brief) has no speaker, but it is still
        # a quote, so it still gets the mark.
        symbol = "\u201c"
    ordered = sorted(events, key=_event_sort_key)
    idx = [ev["id"] for ev in ordered].index(event["id"])
    rgb = _hex_to_rgb(event_color(idx, len(ordered), style))
    tint = _lighter(rgb)
    # The detail's font steps down as the detail gets longer, so a
    # long quote fits the card without the whole slide scaling down
    # (which would shrink the title and the spine). The steps are
    # derived from detail_base, so the ratio is enforced in one
    # place: stepping down only grows the ratio, never below the
    # minimum. Floor detail_base - 16 — below that the detail
    # would approach the speaker's size and the hierarchy would
    # break.
    detail_words_all = event["desc"].split()
    if detail_words is None:
        detail_shown = event["desc"]
    else:
        detail_shown = " ".join(detail_words_all[:detail_words])
    words = len(detail_shown.split())
    if (style.get("detail_size") is not None
            and detail_words is not None):
        # Direct override (2026-12-07, brand key): the user
        # sets the detail font size exactly, no step-down.
        # Poster chunk only — the full detail (detail_words
        # None, the video's measured card) still uses the
        # step-down, because that card is only geometry for
        # the scroll viewport: at the explicit size its detail
        # block would be as tall as the scroll text, the
        # window would equal the line count, and the scroll
        # would die (and the tall card would scale the whole
        # layout down). The visible text — poster chunk and
        # scroll — is at the explicit size; the viewport stays
        # small so scrolling engages.
        detail_size = style["detail_size"]
    elif detail_words is not None:
        # Poster chunk: always the readable size. The chunk is
        # already sized to the video's first window, so it fits
        # by construction — stepping it down by word count
        # defeats the point (a long first window would shrink
        # to the smallest size, which is what the user saw).
        # The word-count steps below are only for the full
        # detail (detail_words=None, the video's measured card),
        # where a long text needs to fit the card.
        detail_size = detail_base
    elif words <= 30:
        detail_size = detail_base
    elif words <= 55:
        detail_size = detail_base - 8
    else:
        detail_size = detail_base - 16
    # Ellipsis on a truncated chunk (2026-12-07): the poster
    # shows only the first window, so a "..." at the end of
    # the chunk tells the audience the quote continues in the
    # video. Only when the detail was actually cut (the chunk
    # is shorter than the full text) — a short detail shown
    # whole gets no ellipsis. Attached to the last word, so it
    # does not add a word or change the size step. The video's
    # measured card uses detail_words=None (full text), so it
    # never gets the ellipsis.
    if (detail_words is not None
            and detail_words < len(detail_words_all)):
        detail_shown = detail_shown + "..."
    # The header size: a direct override (brand key) wins;
    # otherwise derive it from the detail, so the hierarchy is
    # preserved by construction (header = detail * 32/56, with
    # a floor so it stays readable when the detail is small).
    # Computed here, before the lines, because the header (now
    # at the top) uses meta_size.
    if style.get("detail_source_size") is not None:
        meta_size = style["detail_source_size"]
    else:
        meta_size = max(28, round(detail_base * 32 / 56))
    lines = []
    if show_meta:
        # All source info at the top (2026-12-07): the source
        # (document), the speaker (if any), and the date — so
        # the audience knows the document, who said it, and
        # when, before reading a long quote. One uniform header
        # block at meta_size, all bold except the date. (In
        # _card_text_layer a line before the detail is drawn
        # whole from the start, so the header appears with the
        # symbol at t_text0, before the typing.) Nothing stays
        # in the bottom metadata.
        lines.append({"text": event.get("source", event["name"]),
                      "font": "bold",
                      "size": meta_size, "color": [226, 232, 240],
                      "gap_after": 12})
        if event.get("speaker"):
            lines.append({"text": event["speaker"], "font": "bold",
                          "size": meta_size, "color": [255, 255, 255],
                          "gap_after": 12})
        lines.append({"text": _human_date(event["date"]), "font": "regular",
                      "size": meta_size, "color": [226, 232, 240],
                      "gap_after": 12})
    if symbol:
        # White, not the event tint (2026-12-07): the tint
        # washed out against the card, so the quote mark read
        # as absent. White matches the detail text and is
        # unmistakable.
        lines.append({"text": symbol, "font": "bold", "size": 120,
                      "color": [255, 255, 255], "gap_after": -40})
    if detail_shown:
        lines.append({"text": detail_shown, "font": "bold",
                      "size": detail_size,
                      "line_gap": style["detail_line_gap"],
                      "color": [255, 255, 255], "gap_after": 48})
    # No bottom metadata — the source, speaker, and date all
    # moved to the top (2026-12-07).
    return {"type": "card", "bg_color": rgb,
            "margin_x": style["card_margin_x"],
            "radius": style["card_radius"],
            "padding": style["card_padding"],
            "padding_bottom": style["card_padding_bottom"],
            "gap_after": 60,
            "align": "left",
            "border_color": tint,
            "border_width": style["card_border_width"],
            "shadow_offset": style["card_shadow_offset"],
            "shadow_blur": style["card_shadow_blur"],
            "shadow_alpha": style["card_shadow_alpha"],
            "gradient_top": tint,
            "fill_alpha": style["fill_alpha"],
            "lines": lines}


# ----------------------------------------------------------------
# Title fitting.
# ----------------------------------------------------------------
def fit_title_sizes(build_blocks, fonts, style=None, lo=30,
                    title_index=1):
    """Largest EFFECTIVE title size that renders on at most two
    lines. Scans candidate logical sizes: for each, the detail's
    base follows from the ratio (DETAIL = CASE /
    title_detail_ratio), capped at detail_max_size, the layout is
    built and the renderer's scale pass is run, and the title
    block's line count and effective size (size * g) are
    recorded. Picks the candidate with the largest effective size
    among those with at most two lines, g >= title_min_g
    (0.8 by default — a modest scale-down is allowed, so a long
    title can fit rather than failing the fit), and effective
    size <= title_max_size (120 by default — a short title
    would otherwise fit at a very large size). A binary search
    on the logical size does not work here: past a point the
    layout scales DOWN (g < 1) to fit the taller content, so a
    larger logical size renders smaller — the effective size is
    not monotonic in the logical size. The scale pass only
    measures (no rasterisation), so the scan is fast.

    build_blocks(case_size, detail_base) -> the block list for a
    trial layout; title_index is the title block's position in
    it (1 when a kicker precedes it, 0 when there is no kicker).
    Fit on the focus layout (the tightest: it carries the card,
    so its g is the largest); a size that fits in two lines there
    fits in two lines in the other states too, whose g is smaller.
    Returns (title_size, detail_base).
    """
    style = style or dict(DEFAULT_STYLE)
    img = Image.new("RGB", (style["canvas_width"],
                            style["canvas_height"]))
    draw = ImageDraw.Draw(img)
    hi = round(style["detail_max_size"] * style["title_detail_ratio"])
    best = None  # (logical size, detail base, effective size)
    for size in range(lo, hi + 1):
        detail_base = min(style["detail_max_size"],
                          max(1, round(size / style["title_detail_ratio"])))
        spec = {"background_color": style["background_rgb"],
                "padding": style["padding"],
                "default_text_color": [226, 232, 240],
                "vertical_center": True,
                "max_scale": style["max_scale"],
                "fonts": fonts, "blocks": build_blocks(size, detail_base)}
        r = SlideRenderer(spec, canvas_size=(style["canvas_width"],
                                             style["canvas_height"]))
        measured, _, _ = r.global_scale_pass(draw)
        # When the user sets detail_size explicitly (brand key),
        # the card height is fixed by that size, not by the
        # title — so g is set by the detail, not the title, and
        # requiring g >= title_min_g would fail for any title
        # size. He chose the size, so the g floor doesn't
        # apply; the fit only needs the title to wrap to two
        # lines. Otherwise (derived size) the g floor stands.
        _g_ok = (style.get("detail_size") is not None
                 or r.global_scale >= style["title_min_g"])
        if (len(measured[title_index]["lines"]) > 2
                or not _g_ok):
            continue
        eff = size * r.global_scale
        if eff > style["title_max_size"]:
            continue
        if best is None or eff > best[2]:
            best = (size, detail_base, eff)
    if best is None:
        raise ValueError("timeline title fit: no size fits in two "
                         f"lines with g >= {style['title_min_g']} — "
                         "the title is too long for the frame")
    return best[0], best[1]


# ----------------------------------------------------------------
# Step 6 — text-driven duration.
# ----------------------------------------------------------------
def timeline_duration(events, focus, style=None):
    """duration = spine draw + nodes + card reading + hold.

    The text is the centre of gravity, so the duration comes
    from the text, not from an audio clip. The animation feeds
    the animator a silent clip of exactly this length — the
    duration is decided first, the audio fitted to it.

    This is the MULTI-CLIP total: the reading time sums the
    desc words across ALL focus ids, because a future
    multi-focus animation will produce one clip per focus
    event and this field is their total. It is NOT the length
    of the single clip the library produces today (that is
    duration_clip_s, the first focus event's clip only). A
    list-focus config therefore reports a duration_focus_s
    larger than its one clip — that is the design, not a bug.
    """
    style = style or dict(DEFAULT_STYLE)
    ordered = sorted(events, key=_event_sort_key)
    focus_ids = normalise_focus(ordered, focus)
    words = sum(len(next(e for e in ordered if e["id"] == fid)["desc"].split())
                for fid in focus_ids)
    return (style["spine_draw_s"] + style["node_s"] * len(ordered)
            + words / style["reading_wps"] + style["hold_s"])


# ----------------------------------------------------------------
# Config — in the gen_asset mould.
# ----------------------------------------------------------------
TIMELINE_ASSET_CONFIG_SCHEMA = {
    "events": {
        "required": True,
        "type": list,
        "description": "The timeline: a list of {id, date, name} "
                       "events, each with kind 'quote' (needs speaker) "
                       "or 'description' and a source. desc (the "
                       "detail) is required only for the focus "
                       "event(s) — a non-focus event is rendered as "
                       "a dot and a name + date row, so it needs no "
                       "desc.",
    },
    "focus": {
        "required": True,
        "type": (str, list, type(None)),
        "description": "The focused event id (a string), a list of "
                       "ids for a multi-focus preset, or None for the "
                       "full-timeline view only.",
    },
    "title": {
        "required": True,
        "type": str,
        "description": "Per-asset title, shown in the header — the case "
                       "name for a SCOTUS asset, any headline otherwise.",
    },
    "asset_name": {
        "required": True,
        "type": str,
        "description": "The project's name for this asset — the folder "
                       "name (slugified) and the asset's identity. "
                       "Assigned by the project, because the project "
                       "is the one that knows what makes this asset "
                       "distinct from another asset for the same case "
                       "or event (a different quote, a different "
                       "angle). REQUIRED: omitting it fails loud at "
                       "config build, rather than silently deriving "
                       "a name that could collide. Reusing a name "
                       "for a different config re-renders that "
                       "folder in place (the cache compares the "
                       "stored config and re-renders on a mismatch).",
    },
    "kicker": {
        "required": False,
        "type": str,
        "description": "Small line above the title, e.g. 'SUPREME COURT "
                       "· OCTOBER TERM 2025'. Omitted from the header "
                       "when absent.",
    },
    "subtitle": {
        "required": False,
        "type": str,
        "description": "Line under the title, e.g. the date span and "
                       "event count. Omitted when absent.",
    },
    "style": {
        "required": False,
        "type": dict,
        "description": "Brand / knob overrides (see DEFAULT_STYLE): "
                       "colours, fonts are separate, fill_alpha, "
                       "title_detail_ratio, detail_max_size, etc. "
                       "Unknown keys fail loud.",
    },
    "fonts": {
        "required": False,
        "type": dict,
        "description": "Font paths {'regular': ..., 'bold': ...}. "
                       "Defaults resolve Arial on a Mac, DejaVu "
                       "elsewhere (see FONT_CANDIDATES).",
    },
    "sounds_dir": {
        "required": False,
        "type": (str, Path),
        "description": "The project's sounds dir (gavel.wav, "
                       "room.wav, key_*.wav, space_*.wav) — "
                       "defaults to the timeline_sounds folder "
                       "next to the library. A path, so it is "
                       "NOT in the asset_id (like the font "
                       "paths, it differs by machine for the "
                       "same recordings).",
    },
}


def _format_config_schema(schema):
    lines = []
    for field, spec in schema.items():
        req = "required" if spec["required"] else "optional"
        t = spec["type"]
        tname = (t.__name__ if isinstance(t, type)
                 else " / ".join(x.__name__ for x in t))
        lines.append(f"{field} ({req}, {tname}) - {spec['description']}")
    return "\n".join(lines)


class TimelineAssetConfig:
    """The asset config for one timeline asset.

    Required: events, focus, title. The style is resolved to
    its full settled defaults + overrides and the fonts to
    paths. Validation runs when the config is built — a config
    object that exists is a valid config — and .validate() is
    the same check, callable explicitly and re-run by generate.
    The config reads like a dict (config["events"],
    config.get("focus")) so the renderers need no special
    access, and it carries .describe() (a one-line summary)
    and .validate() as methods.
    """
    _FIELDS = ("events", "focus", "title", "asset_name", "kicker",
               "subtitle", "style", "fonts", "sounds_dir")

    def __init__(self, events, focus, title, asset_name=None,
                 kicker=None, subtitle=None, style=None, fonts=None,
                 sounds_dir=None):
        self.events = events
        self.focus = focus
        self.title = title
        # Required: a missing asset_name fails loud in
        # validate() (the schema marks it required), rather
        # than silently deriving a name that could collide.
        self.asset_name = asset_name
        self.kicker = kicker
        self.subtitle = subtitle
        self.style = resolve_style(style)
        self.fonts = resolve_fonts(fonts)
        # Default: the timeline_sounds folder next to this
        # module, in the visual library folder — the same folder
        # timeline_audio.default_sounds_dir() returns. The
        # library and its sounds travel together.
        self.sounds_dir = (str(Path(sounds_dir).expanduser())
                           if sounds_dir is not None
                           else str(Path(__file__).parent
                                    / "timeline_sounds"))
        self.validate()

    def __getitem__(self, key):
        if key not in self._FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def __contains__(self, key):
        return key in self._FIELDS

    def __iter__(self):
        return iter(self._FIELDS)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def as_dict(self):
        return {k: getattr(self, k) for k in self._FIELDS}

    def describe(self):
        """One-line summary of the asset this config builds."""
        focus = self.focus
        focus_s = ("none" if focus is None else
                   ",".join([focus] if isinstance(focus, str)
                            else list(focus)))
        s = (f"timeline asset {self.asset_name!r} · "
             f"{self.title!r} · "
             f"{len(self.events)} events · focus {focus_s}")
        if self.kicker:
            s += f" · kicker {self.kicker!r}"
        print(s)
        return s

    def validate(self):
        _validate_timeline_asset_config(self.as_dict())


# Brand keys (the project's visual identity) -> the style
# keys they set. The library's defaults are the SCOTUS look;
# a project that passes its own brand gets its own look.
# The brand is colours AND the typographic hierarchy: the
# title:detail ratio is the project's identity too, not a
# library internal — a project that wants a smaller (or
# larger) detail sets its ratio in its brand. (A ratio key
# maps to itself; a colour key maps to its style key.)
_BRAND_TO_STYLE = {"navy": "navy_hex",
                   "spine_start": "event_c0",
                   "spine_end": "event_c1",
                   "title_detail_ratio": "title_detail_ratio",
                   "background_gain": "background_gain",
                   "key_gain": "key_gain",
                   "space_gain": "space_gain",
                   "key_fade_s": "key_fade_s",
                   "key_fade_floor": "key_fade_floor",
                   "bed_gain": "bed_gain",
                   "bed_file": "bed_file",
                   "subtitle_max_chars": "subtitle_max_chars",
                   "detail_size": "detail_size",
                   "detail_source_size": "detail_source_size",
                   "detail_line_gap": "detail_line_gap",
                   "spine_label_size": "spine_label_size",
                   "focus_label_size": "focus_label_size"}


def timeline_asset_config(events, focus, title, asset_name=None,
                          kicker=None, subtitle=None, brand=None,
                          fonts=None, style=None, sounds_dir=None,
                          **knobs):
    """Build the asset config for one timeline asset.

    Required: events, focus, title, asset_name. Returns a
    TimelineAssetConfig (validated at construction).

    asset_name: the project's name for this asset — the
        folder name (slugified) and the asset's identity.
        REQUIRED: omitting it fails loud at config build
        (a ValueError listing the missing field), rather
        than silently deriving a name. The project assigns
        it because only the project knows what makes this
        asset distinct from another asset for the same case
        or event (a different quote, a different angle).
        Reusing a name for a different config re-renders
        that folder in place.
    brand: the project's visual identity, e.g.
        {"navy": "#0a1428", "spine_start": "#38bdf8",
         "spine_end": "#a78bfa"} — unknown brand keys fail loud.
    knobs: tuning overrides by name (fill_alpha=130, ...),
        merged over the brand and the defaults. Unknown knob
        names fail loud (see resolve_style). style= is the same
        overrides as one dict, for callers that already have
        one; it and **knobs must not both set the same key.
    sounds_dir: the project's sounds dir (the recordings for
        the mp4's audio). Defaults to the timeline_sounds folder
        next to the library.
    """
    merged = {}
    if brand:
        for bkey, value in brand.items():
            if bkey not in _BRAND_TO_STYLE:
                raise ValueError(
                    f"timeline_asset_config: unknown brand key "
                    f"{bkey!r} (known: {sorted(_BRAND_TO_STYLE)})"
                )
            merged[_BRAND_TO_STYLE[bkey]] = value
    if style:
        for key, value in style.items():
            if key in merged:
                raise ValueError(
                    f"timeline_asset_config: style key {key!r} is "
                    "already set by brand — pass it once"
                )
            merged[key] = value
    for key, value in knobs.items():
        if key in merged:
            raise ValueError(
                f"timeline_asset_config: knob {key!r} is already "
                "set by brand/style — pass it once"
            )
        merged[key] = value
    return TimelineAssetConfig(events, focus, title, asset_name,
                               kicker, subtitle, merged, fonts,
                               sounds_dir)


def _describe_timeline_asset_config():
    return _format_config_schema(TIMELINE_ASSET_CONFIG_SCHEMA)


def _validate_timeline_asset_config(config):
    # Same contract as the engine's config validation: collect
    # ALL problems and raise one ValueError listing them, so the
    # caller fixes everything in one pass.
    problems = []
    if not isinstance(config, dict):
        raise TypeError(
            "timeline_asset_config: config must be a dict, got "
            f"{type(config).__name__}: {config!r}"
        )
    for key, spec in TIMELINE_ASSET_CONFIG_SCHEMA.items():
        if key not in config:
            if spec["required"]:
                problems.append(
                    f"missing required key: '{key}' "
                    f"({spec['description']})"
                )
            continue
        value = config[key]
        if value is None and not spec["required"]:
            continue  # optional field left unset (kicker/subtitle)
        if not isinstance(value, spec["type"]):
            problems.append(
                f"'{key}' must be {spec['type']}, got "
                f"{type(value).__name__}: {value!r}"
            )
            continue
        if isinstance(value, str) and not value.strip():
            problems.append(f"'{key}' must be a non-empty string")
    for key in config:
        if key not in TIMELINE_ASSET_CONFIG_SCHEMA:
            problems.append(
                f"unknown key: '{key}' (not in "
                "TIMELINE_ASSET_CONFIG_SCHEMA)"
            )
    # The subtitle is a short description of the case, not a
    # paragraph: cap its length, so a long subtitle can't push
    # the header tall enough to shrink the whole asset (or
    # break the title fit, which only constrains the title's
    # lines, not the subtitle's). The cap is a style knob
    # (subtitle_max_chars, default 250), so a project can
    # allow a longer subtitle through its brand.
    subtitle = config.get("subtitle")
    if subtitle is not None:
        max_chars = config["style"]["subtitle_max_chars"]
        if len(subtitle) > max_chars:
            problems.append(
                f"'subtitle' is {len(subtitle)} chars, over the "
                f"{max_chars}-char max — keep it a short "
                "description of the case"
            )
    if problems:
        raise ValueError(
            "timeline_asset_config: invalid config:\n"
            + "\n".join(f"  - {p}" for p in problems)
        )
    # Deep checks the type check can't see: events and focus.
    # validate_events takes the focus so it can require desc
    # only for the focus event(s) (and fail loud on an unknown
    # focus id, via normalise_focus).
    validate_events(config["events"], config.get("focus"))


def _slugify(text, max_len=50):
    """A filesystem-safe slug: lowercase, runs of characters
    that are not letters, digits, underscores, or hyphens
    become one hyphen, no leading/trailing separators,
    truncated to max_len. An empty result becomes "asset"
    (e.g. a title of pure punctuation). Underscores are kept:
    the project uses them as meaningful separators in an
    asset_name (case / focus event / angle), so collapsing
    them to hyphens would erase the part boundaries. A run
    of two or more separators (mixed hyphens and underscores,
    e.g. from " -- " in messy input) collapses to one hyphen;
    a single underscore between parts is left alone."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(text).lower())
    slug = re.sub(r"[-_]{2,}", "-", slug).strip("-_")
    return slug[:max_len].strip("-_") or "asset"


def asset_id_for_config(config):
    """The asset's folder name: the project's asset_name,
    slugified (e.g. "smith-v-united-states_sotomayor-quote").
    The name is the identity — the project assigns it,
    because only the project knows what makes this asset
    distinct from another asset for the same case or event
    (a different quote, a different angle). There is no
    content hash in the folder name: the event list is not
    a principled identity (it is a selection the project
    constructs), and even case + event id are not enough
    (several assets can be made for one event), so deriving
    the id from content would bake an ad-hoc construct into
    the name.

    Change detection is the cache's job, not the folder
    name's: generate_timeline_asset compares the stored
    config in asset_info.json (events, focus, title,
    kicker, subtitle, style, asset_name) against the
    current config and re-renders in place on a mismatch,
    so a tuning change or a content change with force=False
    still produces a fresh render instead of returning the
    stale one. Reusing a name for a genuinely different
    asset overwrites that folder — the project owns the
    name, so it owns the collision.

    A missing asset_name fails loud at config build (the
    schema marks it required) — there is no silent fallback
    to a derived name, because a derived name could
    silently collide two assets for the same event.
    """
    name = config.get("asset_name")
    if not name:
        raise ValueError(
            "asset_id_for_config: the config has no "
            "'asset_name' — the project must name the asset "
            "(see timeline_asset_config)"
        )
    return _slugify(name)


# ----------------------------------------------------------------
# Static render (slice 1): poster PNGs + asset_info.json.
# ----------------------------------------------------------------
def _render_poster(blocks, fonts, style, vertical_center, out_dir,
                   label):
    spec = {"background_color": style["background_rgb"],
            "padding": style["padding"],
            "default_text_color": [226, 232, 240],
            "vertical_center": vertical_center,
            "max_scale": style["max_scale"],
            "fonts": fonts, "blocks": blocks}
    renderer = SlideRenderer(
        spec, canvas_size=(style["canvas_width"],
                           style["canvas_height"]))
    bg, fg, _ = renderer.render_layers_with_slots(
        output_bg_path=str(out_dir / f"poster_bg_{label}.png"),
        output_fg_path=str(out_dir / f"poster_fg_{label}.png"))
    combined = Image.alpha_composite(bg.convert("RGBA"), fg).convert("RGB")
    combined.save(out_dir / f"poster_{label}.png")
    return renderer.global_scale


def generate_timeline_asset(config, out_dir, force=False,
                            poster_only=False):
    """Render the asset for one timeline config.

    Writes into out_dir/<asset_id>/, where the asset_id is
    the project's asset_name slugified (the project's name
    for the asset is its identity — see asset_id_for_config):
        poster_focus.png      the focus poster (header + spine + card)
        poster_nofocus.png    the full-timeline poster (header + spine + list)
        poster_bg_*/poster_fg_*  the two layers per poster
        spine_focus.svg / spine_list_nofocus.svg
        clip.mp4              the animated reel (focus only; 1080x1920
                              with audio) — slice 2
        clip_audio.wav        the soundtrack alone (for listening/tuning)
        asset_info.json       the config (Paths stringified) + fitted sizes

    A focus=None asset has no focus poster and no mp4 (the
    animation is the focus slide). When force is False (the
    default), return the existing asset without re-rendering
    if everything it needs already exists. Returns
    {"asset_id", "out_dir", "poster_focus", "poster_nofocus",
    "clip_mp4", "clip_audio", "asset_info", "title_size",
    "detail_base_size", "duration_focus_s", "duration_clip_s"}.
    duration_focus_s is the multi-clip total across all focus
    ids; duration_clip_s is the length of the single clip
    actually produced (the first focus event only). They differ
    for a list-focus config, by design.

    poster_only: render just the posters (focus + nofocus)
    and skip the animation, the soundtrack, and the mp4
    entirely — the video encode is the expensive part (minutes
    and memory), while the posters render in seconds. Use it
    to see what an asset will look like before investing the
    compute in the clip. clip_mp4, clip_audio, and
    duration_clip_s are None in the return (and in
    asset_info.json) for a poster-only run. A later full run
    (poster_only=False) builds the clip; the posters are
    re-rendered then, which is cheap.
    """
    config.validate()
    events = validate_events(config["events"], config.get("focus"))
    focus_ids = normalise_focus(events, config.get("focus"))
    style = config["style"]
    fonts = config["fonts"]
    asset_id = asset_id_for_config(config)
    # Expand "~" (Path() does NOT do this): a "~/Desktop/..."
    # out_dir must land in the real home directory. Without
    # the expansion, PIL saves to a literal "~" directory in
    # the notebook's working directory, while moviepy's
    # ImageClip (via imageio) expands "~" and looks in the
    # real home — so the layers exist but the clip can't find
    # them (FileNotFoundError on bg.png, the first ImageClip).
    asset_dir = Path(out_dir).expanduser() / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    poster_focus = asset_dir / "poster_focus.png"
    poster_nofocus = asset_dir / "poster_nofocus.png"
    clip_mp4 = asset_dir / "clip.mp4"
    clip_audio = asset_dir / "clip_audio.wav"
    info_path = asset_dir / "asset_info.json"
    # A focus=None asset has no focus poster and no mp4; only
    # require the files that apply. A poster-only run needs
    # just the posters — the clip is never required, and the
    # return reports no clip even if one exists on disk from
    # an earlier full run.
    needed = [poster_nofocus]
    if focus_ids:
        needed += [poster_focus]
        if not poster_only:
            needed += [clip_mp4]
    if (not force and info_path.exists()
            and all(p.exists() for p in needed)):
        info = json.loads(info_path.read_text())
        # The folder name is the project's asset_name, not a
        # content hash, so the cache must compare the FULL
        # stored config against the current one — a different
        # config reusing the same name, or any content or
        # tuning change, must re-render in place instead of
        # silently returning the stale rendering. A missing
        # field (an asset_info.json from before that field
        # was recorded) counts as a mismatch. When anything
        # differs, fall through and re-render in place,
        # overwriting the posters (and the clip, unless
        # poster_only). fonts and sounds_dir are NOT compared:
        # they are machine-specific paths for the same
        # recordings/faces, not the asset.
        config_matches = (
            info.get("asset_name") == config.get("asset_name")
            and info.get("events") == events
            and info.get("focus") == focus_ids
            and info.get("title") == config.get("title")
            and info.get("kicker") == config.get("kicker")
            and info.get("subtitle") == config.get("subtitle")
            and info.get("style") == config["style"])
        if config_matches:
            return {"asset_id": asset_id, "out_dir": str(asset_dir),
                    "poster_focus": (str(poster_focus)
                                     if focus_ids else None),
                    "poster_nofocus": str(poster_nofocus),
                    "clip_mp4": (str(clip_mp4)
                                 if focus_ids and not poster_only
                                 else None),
                    "clip_audio": (str(clip_audio)
                                   if focus_ids and not poster_only
                                   and clip_audio.exists()
                                   else None),
                    "asset_info": str(info_path),
                    "title_size": info["title_size"],
                    "detail_base_size": info["detail_base_size"],
                    "duration_focus_s": info["duration_focus_s"],
                    # .get: asset_info.json files written before
                    # duration_clip_s existed have no such key.
                    # None on a poster-only run: no clip was made.
                    "duration_clip_s": (info.get("duration_clip_s")
                                        if not poster_only else None)}

    # Fit the title sizes once, on the focus layout (the tightest
    # — it carries the card, so its g is the largest). Every state
    # uses the fitted sizes, so the title/detail ratio is the same
    # everywhere. With no focus there is no card, so fit on the
    # nofocus layout (header + list) instead — fitting on the
    # header alone fails, because the short layout scales up so
    # far (g ~ 2.5) that the title wraps to 3-4 lines at every
    # candidate size and no size passes the two-line cap.
    focus_event = None
    if focus_ids:
        focus_event = next(e for e in events if e["id"] == focus_ids[0])
    spine_path = asset_dir / "spine_focus.svg"
    if focus_ids:
        spine_path.write_text(focus_spine_svg(events, focus_ids[0],
                                              style, fonts=fonts))
    list_path = asset_dir / "spine_list_nofocus.svg"
    list_path.write_text(list_svg(events, style))
    divider_path = asset_dir / "header_divider.svg"
    if style["show_header_divider"]:
        divider_path.write_text(header_divider_svg(style))
    # The title block is index 1 when a kicker precedes it,
    # index 0 when there is no kicker.
    title_index = 0 if not config.get("kicker") else 1

    def _divider_block():
        # The header divider, between the header and the
        # timeline (a 24px block with the 2px line centred).
        # Omitted when show_header_divider is off — the
        # header_spine_gap still separates header and spine.
        if not style["show_header_divider"]:
            return []
        return [{"type": "svg", "path": str(divider_path),
                 "width": style["canvas_width"], "height": 24,
                 "gap_after": style["divider_spine_gap"]}]

    def _focus_blocks(case_size, detail_base, detail_words=None):
        blocks = header_blocks(config["title"], config.get("kicker"),
                               config.get("subtitle"), case_size, style)
        if focus_event is not None:
            blocks += _divider_block() + [
                {"type": "svg", "path": str(spine_path),
                 "width": style["canvas_width"],
                 "height": style["spine_band_h"],
                 "gap_after": style["spine_card_gap"]},
                card_block(focus_event, events, fonts, style,
                           detail_base=detail_base,
                           detail_words=detail_words)]
        return blocks

    def _nofocus_blocks(case_size, detail_base):
        return header_blocks(config["title"], config.get("kicker"),
                             config.get("subtitle"), case_size, style) \
            + _divider_block() + [
            {"type": "svg", "path": str(list_path),
             "width": style["canvas_width"],
             "height": style["list_height"], "gap_after": 0}]

    if focus_event is not None:
        title_size, detail_base = fit_title_sizes(
            _focus_blocks, fonts, style, title_index=title_index)
    else:
        title_size, detail_base = fit_title_sizes(
            _nofocus_blocks, fonts, style, title_index=title_index)

    # The focus poster: header + spine + the focused event's card
    # in that event's colour, centred. When the detail is long
    # enough to scroll in the video (> scroll_words_threshold),
    # the poster shows only the first window at the readable
    # size instead of the whole text shrunk small — the video
    # carries the full text by scrolling, so the poster is the
    # opening, not the record. The chunk is the video's own
    # first window (from _focus_layout's scroll info), not a
    # fixed word count, so the poster's window is the same size
    # as the video's window after the fade — a fixed count left
    # the poster window smaller than the video's. Short details
    # show whole. The symbol and source are unaffected.
    if focus_event is not None:
        _poster_words = None
        _div_path = (divider_path if style["show_header_divider"]
                     else None)
        _layout = _focus_layout(config, title_size, detail_base,
                                spine_path, _div_path)
        _si = _layout["scroll_info"]
        if _si is not None:
            # The chunk the layout's two-pass probe settled on
            # (chunk_words): the first window's words, trimmed
            # so the card's "..." does not push it past the
            # window. Using the layout's count — not a fresh
            # count of the scroll lines — keeps the poster the
            # same chunk the video card was built from.
            _poster_words = _layout["chunk_words"]
        _render_poster(
            _focus_blocks(title_size, detail_base,
                          detail_words=_poster_words),
            fonts, style, True, asset_dir, "focus")
    # The nofocus poster: header + the redesign spine and list,
    # shorter so the header fits above it, top-anchored. The list
    # SVG was written before the fit (the fit reads it).
    _render_poster(
        _nofocus_blocks(title_size, detail_base),
        fonts, style, False, asset_dir, "nofocus")

    # --- the mp4 (slice 2, focus only): the silent video from
    # the animation, the soundtrack mixed from its keystroke
    # schedule, muxed together and verified to carry audio. ---
    clip_mp4_s = None
    clip_audio_s = None
    duration_clip_s = None
    # The video encode is the expensive part; a poster-only
    # run skips it (and the soundtrack) entirely, so the
    # posters are all that is built. clip_mp4_s, clip_audio_s,
    # and duration_clip_s stay None.
    if focus_event is not None and not poster_only:
        import timeline_audio
        anim = animate_focus_asset(config, title_size, detail_base,
                                   poster_focus, asset_dir)
        # The length of the clip actually produced (the first
        # focus event only). Distinct from duration_focus_s,
        # which is the multi-clip total across all focus ids.
        duration_clip_s = anim["total"]
        video_only = asset_dir / "video_only.mp4"
        anim["video"].write_videofile(
            str(video_only), codec="libx264", bitrate="10000k",
            fps=30, audio=False, verbose=False, logger=None)
        sounds = timeline_audio.load_sounds(
            config["sounds_dir"],
            background_gain=style["background_gain"],
            key_gain=style["key_gain"],
            space_gain=style["space_gain"],
            bed_gain=style["bed_gain"],
            bed_file=style["bed_file"])
        mix = timeline_audio.mix_soundtrack(
            anim["keystrokes"], anim["type_start"], anim["total"],
            sounds, key_fade_s=style["key_fade_s"],
            key_fade_floor=style["key_fade_floor"])
        timeline_audio.write_wav(mix, clip_audio)
        timeline_audio.mux_and_verify(video_only, clip_audio, clip_mp4)
        video_only.unlink()
        clip_mp4_s = str(clip_mp4)
        clip_audio_s = str(clip_audio)

    duration_focus = (timeline_duration(events, focus_ids, style)
                      if focus_ids else None)
    info = {"asset_id": asset_id,
            "asset_name": config.get("asset_name"),
            "events": events,
            "focus": focus_ids,
            "title": config["title"],
            "kicker": config.get("kicker"),
            "subtitle": config.get("subtitle"),
            "style": style,
            "fonts": {k: str(v) for k, v in fonts.items()},
            "sounds_dir": config.get("sounds_dir"),
            "title_size": title_size,
            "detail_base_size": detail_base,
            "duration_focus_s": duration_focus,
            "duration_clip_s": duration_clip_s,
            "clip_mp4": clip_mp4_s,
            "clip_audio": clip_audio_s}
    info_path.write_text(json.dumps(info, indent=2, default=str))
    return {"asset_id": asset_id, "out_dir": str(asset_dir),
            "poster_focus": (str(poster_focus)
                             if focus_event is not None else None),
            "poster_nofocus": str(poster_nofocus),
            "clip_mp4": clip_mp4_s,
            "clip_audio": clip_audio_s,
            "asset_info": str(info_path),
            "title_size": title_size,
            "detail_base_size": detail_base,
            "duration_focus_s": duration_focus,
            "duration_clip_s": duration_clip_s}


# ----------------------------------------------------------------
# Animation (slice 2) — the focus slide, animated.
#
# The static poster is the finished slide; the animation is that
# slide coming together, then the card's detail typing in. The
# order: the header fades in; the muted track fades in; the
# gradient and the past dots sweep in left-to-right (a mask
# reveals them, so each dot appears in turn as the line reaches
# it); the focus dot lands, the label fades in, and the future
# dots sweep in the same way (sequentially, not all at once);
# the card appears at ONE fixed size — its background is a
# separate layer at the final geometry, and only the text types
# in, character by character with seeded human variance. The
# metadata fades in at the end, over the still-visible detail;
# hold. The poster frame is the first frame (0.1s), so when
# the file is double-clicked the complete image is what shows
# before playback.
#
# The animation is built from layers (transparent PNGs at the
# final geometry), assembled as a MoviePy CompositeVideoClip.
# It returns the silent video clip plus the keystroke schedule
# ({char, t, dur, space} + type_start + total duration) — the
# one narrow interface the audio reads (timeline_audio.py).
# generate_timeline_asset writes the silent video, mixes the
# audio from the schedule, and muxes them into clip.mp4.
#
# The focus dot is static (the pulse was reverted — it looked
# awful); the glow comes from a stronger, wider halo instead
# (focus_halo_alpha 0.45, focus_halo_pad 18).
# ----------------------------------------------------------------
from moviepy.editor import ImageClip, CompositeVideoClip, VideoClip
import numpy as np
import random as _random


def _render_layer(blocks, fonts, style, g_forced, out_path,
                  y_offset=0):
    """Render a transparent fg layer (no background composite)
    at a forced global_scale. Like _render_poster but returns
    the fg only, so layers stack in MoviePy. y_offset shifts
    the whole layer down (the header is rendered top-anchored
    on its own, but in the centred full layout it sits lower —
    pass the centring offset so it lands where the full layout
    puts it)."""
    spec = {"background_color": style["background_rgb"],
            "padding": style["padding"],
            "default_text_color": [226, 232, 240],
            "vertical_center": False,
            "max_scale": style["max_scale"],
            "fonts": fonts, "blocks": blocks}
    renderer = SlideRenderer(
        spec,
        canvas_size=(style["canvas_width"], style["canvas_height"]))
    img = Image.new("RGB",
                    (style["canvas_width"], style["canvas_height"]))
    draw = ImageDraw.Draw(img)
    measured, padding, frame, _, _, _ = renderer.measure_blocks(
        draw, g_forced)
    renderer.global_scale = g_forced

    def _forced_pass(draw, _m=measured, _p=padding, _f=frame):
        renderer.global_scale = g_forced
        return _m, _p, _f
    renderer.global_scale_pass = _forced_pass
    _, fg, _ = renderer.render_layers_with_slots()
    if y_offset:
        canvas = Image.new(
            "RGBA",
            (style["canvas_width"], style["canvas_height"]),
            (0, 0, 0, 0))
        canvas.alpha_composite(fg.convert("RGBA"), (0, int(y_offset)))
        fg = canvas
    fg.save(out_path)
    return out_path


def _rasterise_spine_layer(svg_str, y, height_px, out_path,
                           canvas_width=1080, canvas_height=1920):
    """Rasterise a spine SVG string (cairosvg, the same call the
    svg block makes) and paste it onto a transparent canvas at
    y. The spine's x is 0 (canvas wide, centred)."""
    import cairosvg
    import io
    png_bytes = cairosvg.svg2png(
        bytestring=svg_str.encode("utf-8"),
        output_width=canvas_width, output_height=int(height_px))
    svg_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    canvas = Image.new("RGBA", (canvas_width, canvas_height),
                       (0, 0, 0, 0))
    canvas.alpha_composite(svg_img, (0, int(y)))
    canvas.save(out_path)
    return out_path


def _card_bg_layer(card_measured, card_y, out_path,
                   canvas_width=1080, canvas_height=1920):
    """The card's background only — shadow, gradient fill,
    border — at the final geometry, no text. A copy of slides.py's
    card background drawing (the text loop is left out), using
    the measured card dict, so it matches the static card
    exactly."""
    m = card_measured
    y = card_y
    W, H = canvas_width, canvas_height
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    x1 = m["margin_x"]
    x2 = W - m["margin_x"]
    radius = min(m["radius"], (x2 - x1) / 2, m["height"] / 2)
    card_w = max(1, int(x2 - x1))
    card_h = max(1, int(m["height"]))
    if m.get("shadow_alpha", 0) > 0:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(
            [x1 + m["shadow_ox"], y + m["shadow_oy"],
             x2 + m["shadow_ox"], y + m["height"] + m["shadow_oy"]],
            radius=radius,
            fill=(*m["shadow_color"][:3], m["shadow_alpha"]))
        if m["shadow_blur"] > 0:
            from PIL import ImageFilter
            layer = layer.filter(
                ImageFilter.GaussianBlur(radius=m["shadow_blur"]))
        img.alpha_composite(layer)
    if m.get("gradient_top"):
        top = tuple(m["gradient_top"][:3])
        bot = tuple(m["bg_color"][:3])
        grad = Image.new("RGBA", (1, 256))
        grad.putdata([
            tuple(int(top[c] + (bot[c] - top[c]) * i / 255)
                  for c in range(3)) + (255,)
            for i in range(256)])
        grad = grad.resize((card_w, card_h))
        if m.get("fill_alpha", 255) < 255:
            grad.putalpha(m["fill_alpha"])
        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            [0, 0, card_w - 1, card_h - 1], radius=radius, fill=255)
        img.paste(grad, (int(x1), int(y)), mask)
    else:
        fill = tuple(m["bg_color"][:3])
        if m.get("fill_alpha", 255) < 255:
            fill = fill + (m["fill_alpha"],)
        draw.rounded_rectangle([x1, y, x2, y + m["height"]],
                               radius=radius, fill=fill)
    if m.get("border_color") and m.get("border_width", 0) > 0:
        draw.rounded_rectangle([x1, y, x2, y + m["height"]],
                               radius=radius,
                               outline=m["border_color"],
                               width=int(max(1, m["border_width"])))
    img.save(out_path)
    return out_path


def _scroll_info(card_measured, card_y, focus_event, detail_base,
                 style, g_anim, renderer):
    """Scroll-mode info for a long detail, or None.

    Engages when the detail is longer than
    style["scroll_words_threshold"] words. The scroll font is
    the readable detail size (detail_base), not the
    stepped-down size the full-text card uses, and the detail
    is re-wrapped at that font in the card's inner width. The
    window is the number of scroll lines shown at once:
    style["poster_max_lines"], when the detail has that many
    lines (2026-12-08: it was derived from the measured
    detail block's height, which capped the window below the
    line cap for a 56px detail, so raising the cap alone added
    no lines). The video's card is rebuilt from the same
    chunk as the poster, so the viewport (window *
    scroll_line_h) fills the chunk card's detail block by
    construction. Returns None when the detail is short
    enough to show whole.
    """
    desc = " ".join(focus_event["desc"].split())
    if len(desc.split()) <= style["scroll_words_threshold"]:
        return None
    m = card_measured
    # The scroll font: detail_base at the animation's scale.
    scroll_font = renderer.load_font(
        "bold", int(max(1, detail_base * g_anim)))
    base_h = (scroll_font.getbbox("Ag")[3]
              - scroll_font.getbbox("Ag")[1])
    # The detail's line gap (style["detail_line_gap"]), at the
    # animation scale — the same gap the card's detail line
    # uses, so the scroll lines pack exactly like the poster
    # chunk. (It was hardcoded to slides' default 10; when
    # the detail gap tightened to 6 on 2026-12-07 the scroll
    # line stayed tall, so the window shrank a line and the
    # viewport no longer filled the detail block.)
    scroll_line_h = base_h + style["detail_line_gap"] * g_anim
    draw = ImageDraw.Draw(
        Image.new("RGB", (style["canvas_width"],
                          style["canvas_height"])))
    scroll_lines = renderer.wrap_text(
        desc, scroll_font, int(m["inner_w"]), draw)
    # The detail viewport: walk the measured card's blocks to
    # the detail block (the one whose lines join back to the
    # desc). Its y-range is the viewport the window fills.
    ty = card_y + m["pad_top"]
    detail_top = None
    detail_h = None
    last_top = None
    for cl in m["lines"]:
        last_top = ty
        if " ".join(cl["lines"]) == desc:
            detail_top = ty
            detail_h = len(cl["lines"]) * cl["line_h"]
            break
        ty += len(cl["lines"]) * cl["line_h"] + cl["gap_after"]
    if detail_top is None or not detail_h:
        # Chunk card (2026-12-07): the video's card is built
        # from the first lines only, so no block joins back to
        # the full desc. The detail is always the last block
        # in the card (source, speaker, date, symbol, detail),
        # so use it — last_top is its top (ty itself has
        # already advanced past it, so it must not be used).
        cl = m["lines"][-1]
        detail_top = last_top
        detail_h = len(cl["lines"]) * cl["line_h"]
    if detail_top is None or not detail_h:
        return None
    # The window is the line cap, not the measured block's
    # height (2026-12-08): the chunk card is built to this
    # many lines, so the viewport fills it by construction.
    # Fewer scroll lines than the cap shows them all.
    window = max(1, min(len(scroll_lines),
                        style["poster_max_lines"]))
    vp_h = window * scroll_line_h
    return {"lines": scroll_lines, "font": scroll_font,
            "line_h": scroll_line_h, "top": detail_top,
            "window": window, "vp_h": vp_h, "desc": desc}


def _chunk_words_for_window(lines, n, renderer, scroll_font_base,
                            g_anim, inner_w):
    """Word count of the first n scroll lines, trimmed so the
    chunk plus the card's "..." wraps to at most n lines.

    The card appends "..." to a truncated chunk (card_block),
    and that extra width can spill a word to a new line, so a
    chunk cut from n scroll lines can render as n+1 lines in
    the card (2026-12-08: 9 lines against a window of 8 in the
    ~200-word default case, after the detail gap went to 10).
    Re-wrap the chunk with "..." at the scroll font and drop
    words from the end until it fits. Returns the word count
    (the card takes the first that many words of the desc and
    appends "..." itself).
    """
    words = " ".join(lines[:n]).split()
    if not words:
        return 0
    scroll_font = renderer.load_font(
        "bold", int(max(1, scroll_font_base * g_anim)))
    draw = ImageDraw.Draw(
        Image.new("RGB", (renderer.canvas_size[0],
                          renderer.canvas_size[1])))
    while len(words) > 1:
        text = " ".join(words[:-1] + [words[-1] + "..."])
        if len(renderer.wrap_text(text, scroll_font, int(inner_w),
                                  draw)) <= n:
            break
        words = words[:-1]
    return len(words)


def _card_text_layer(card_measured, card_y, focus_event, nchars,
                     show_meta, out_path,
                     canvas_width=1080, canvas_height=1920,
                     scroll=None):
    """The card's text only (no background), on a transparent
    canvas, at the measured positions. nchars = how many
    characters of the detail are shown (0 = the symbol alone);
    show_meta adds the speaker/source/timestamp. The detail's
    wrapped lines come from the measured card, so the characters
    land exactly where the static card puts them; the text is
    drawn character by character in order across the wrapped
    lines (the stream is the wrapped lines joined by single
    spaces, which reconstructs the detail). The symbol and
    metadata are drawn whole."""
    m = card_measured
    y = card_y
    W, H = canvas_width, canvas_height
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    x1 = m["margin_x"]
    x2 = W - m["margin_x"]
    ty = y + m["pad_top"]
    # The detail is the line whose wrapped lines join back to
    # the event's desc (its index shifts when there is no
    # symbol). Lines before it are the symbol (drawn whole,
    # always); lines after it are the metadata (drawn whole,
    # only when show_meta). The detail is the only line that
    # types in. The comparison is against the whitespace-
    # normalised desc (validate_events collapses it, but a
    # card built without validation could still carry the raw
    # form) — wrap_text splits on any whitespace, so the
    # wrapped lines only ever join back to the normalised
    # text, and comparing against the raw desc raised
    # StopIteration on a PDF excerpt with line breaks.
    _desc = " ".join(focus_event["desc"].split())
    try:
        _detail_i = next(
            li for li, cl in enumerate(m["lines"])
            if " ".join(cl["lines"]) == _desc)
    except StopIteration:
        # Chunk card (2026-12-07): the video's card holds only
        # the first lines, so no block joins back to the full
        # desc. The detail is always the last block in the card.
        _detail_i = len(m["lines"]) - 1
    # Characters of the detail shown so far, counted across the
    # wrapped lines (the stream is the lines joined by single
    # spaces). For each wrapped line, draw the prefix of it that
    # falls within the first nchars characters of the stream.
    shown = 0
    for li, cl in enumerate(m["lines"]):
        is_detail = (li == _detail_i)
        if is_detail and scroll is not None:
            # Scroll mode (2026-12-07, fluid 2026-12-07): the
            # detail is re-wrapped at the readable scroll font
            # and shown through a viewport (the measured detail
            # block's y-range, which the window fills). The
            # scroll offset is CONTINUOUS, not a per-line jump:
            # it is the typing position (current line + the
            # fraction of it typed) minus the window, so the
            # lines glide up a little with every character
            # instead of all jumping when a new line starts.
            # The current line starts at the bottom row and
            # drifts up as it is typed; the offset is clamped
            # so the last line ends at the bottom row. The
            # stream is the scroll lines joined by single
            # spaces, so it is the same desc the keystrokes
            # count, and the +1 after a line is its joining
            # space, as in the non-scroll path. The lines are
            # drawn on a viewport-sized image and pasted in, so
            # a line sliding off the top is clipped at the
            # viewport edge instead of spilling above the card.
            s_lines = scroll["lines"]
            s_font = scroll["font"]
            s_lh = scroll["line_h"]
            win = scroll["window"]
            # The line the nchars-th character falls in, and
            # how far through it the typing is.
            s_shown = 0
            cur = len(s_lines) - 1
            for si, sline in enumerate(s_lines):
                if nchars <= s_shown + len(sline):
                    cur = si
                    break
                s_shown += len(sline) + 1
            chars_before = sum(len(s_lines[j]) + 1
                              for j in range(cur))
            typed_in_cur = max(
                0, min(len(s_lines[cur]), nchars - chars_before))
            frac = (typed_in_cur / len(s_lines[cur])
                    if s_lines[cur] else 0.0)
            offset = cur - win + 1 + frac
            offset = max(0.0, min(offset, len(s_lines) - win))
            # The viewport: capped to the window (2026-12-07),
            # not the full measured detail block — the window
            # is capped at poster_max_lines so the video shows
            # the same lines as the poster, and the viewport
            # must be that tall or extra lines would show.
            # scroll["vp_h"] = window * scroll line height.
            vp_h = scroll["vp_h"]
            vp = Image.new("RGBA",
                           (int(m["inner_w"]), int(vp_h)),
                           (0, 0, 0, 0))
            vp_draw = ImageDraw.Draw(vp)
            first = max(0, int(offset))
            s_shown = sum(len(s_lines[j]) + 1
                          for j in range(first))
            for si in range(first, cur + 1):
                sline = s_lines[si]
                w = vp_draw.textlength(sline, font=s_font)
                tx = slides._align_x(m["align"], 0, m["inner_w"], w)
                k = max(0, min(len(sline), nchars - s_shown))
                if k > 0:
                    vp_draw.text((tx, (si - offset) * s_lh),
                                 sline[:k], font=s_font,
                                 fill=cl["color"])
                s_shown += len(sline) + 1
            img.alpha_composite(
                vp, (int(x1 + m["pad_x"]), int(scroll["top"])))
            # Advance ty past the measured detail block, so the
            # metadata lands at its measured position (right
            # below the viewport the window fills).
            ty += len(cl["lines"]) * cl["line_h"]
        else:
            for line in cl["lines"]:
                w = draw.textlength(line, font=cl["font"])
                tx = slides._align_x(m["align"], x1 + m["pad_x"],
                                     x2 - m["pad_x"], w)
                if not is_detail:
                    # Symbol (before the detail) always; metadata
                    # (after it) only when show_meta.
                    if li < _detail_i or show_meta:
                        draw.text((tx, ty), line, font=cl["font"],
                                  fill=cl["color"])
                else:
                    # Detail: the first max(0, min(len(line),
                    # nchars - shown)) characters of this wrapped
                    # line. The +1 after a line is the joining space
                    # (a keystroke that draws nothing — it is the
                    # gap before the next line's first character).
                    k = max(0, min(len(line), nchars - shown))
                    if k > 0:
                        draw.text((tx, ty), line[:k], font=cl["font"],
                                  fill=cl["color"])
                    shown += len(line) + 1
                ty += cl["line_h"]
        ty += cl["gap_after"]
    img.save(out_path)
    return out_path


def _make_keystrokes(detail, type_speed, seed=7):
    """One keystroke per character of the detail, letters and
    spaces separately, with human variance. A space is its own
    keystroke (it draws nothing — it is the gap before the next
    word's first letter — and it gets its own sound when audio
    is added). The timing is a seeded RNG, so the same run
    gives the same typing: most keys are quick, a word's first
    letter hesitates a little, and about one key in ten pauses
    longer, the way a person does. Returns (keystrokes,
    type_duration). Each entry: the character, its start time
    in the typewriter, its duration, and whether it is a space.
    """
    rng = _random.Random(seed)
    keystrokes = []
    tk = 0.0
    for ci, ch in enumerate(detail):
        if ch == " ":
            dur = rng.uniform(0.03, 0.06)
            is_space = True
        else:
            dur = rng.uniform(0.04, 0.08)
            # A word's first letter hesitates a little.
            if ci == 0 or detail[ci - 1] == " ":
                dur += rng.uniform(0.0, 0.04)
            # About one key in ten pauses longer.
            if rng.random() < 0.10:
                dur += rng.uniform(0.08, 0.16)
            is_space = False
        dur /= type_speed
        keystrokes.append({"char": ch, "t": tk, "dur": dur,
                           "space": is_space})
        tk += dur
    return keystrokes, tk


def _alpha_of(path):
    return (np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
            .astype(float) / 255.0)


def _sweep_mask(alpha, sweep_dur, x0, x1, clip_dur):
    """A mask that reveals a layer left-to-right over sweep_dur.
    The mask carries the layer's OWN alpha, not a plain 0/1 —
    set_mask replaces the PNG's alpha, so a plain mask makes
    the layer's transparent areas opaque black (the RGB there
    is black). The mask is the layer's alpha clipped to the
    left of the sweep edge, as a float 0.0/1.0 array (MoviePy
    masks are floats — a uint8 0/255 mask is read as a colour
    and tints the frame blue). After the sweep the edge caps
    at the end, so the layer stays fully visible."""
    def _frame(t):
        edge = x0 + (x1 - x0) * min(1.0, max(0.0, t / sweep_dur))
        arr = alpha.copy()
        arr[:, int(edge):] = 0.0
        return arr
    return VideoClip(_frame, ismask=True, duration=clip_dur)


def _focus_layout(config, title_size, detail_base, spine_path,
                  divider_path):
    """The focus slide's measured layout, probed once.

    Builds the full stack (header + divider + spine + card),
    CENTRED at the forced g — the same framing as the poster —
    and returns the geometry every layer needs: the card's
    measured block and y, the animation scale, the probe
    renderer, the spine/card positions, and the scroll info
    (None for a short detail). generate uses it before the
    poster (to size the first chunk to the real window);
    animate uses it for the layers. spine_path / divider_path
    are already-written SVG files (divider_path may be None
    when the divider is hidden).
    """
    config.validate()
    events = validate_events(config["events"], config.get("focus"))
    focus_ids = normalise_focus(events, config.get("focus"))
    style = config["style"]
    fonts = config["fonts"]
    ordered = sorted(events, key=_event_sort_key)
    focus_i = [e["id"] for e in ordered].index(focus_ids[0])
    focus_event = ordered[focus_i]
    W = style["canvas_width"]
    H = style["canvas_height"]
    divider_blocks = []
    if divider_path is not None:
        divider_blocks = [{"type": "svg", "path": str(divider_path),
                           "width": W, "height": 24,
                           "gap_after": style["divider_spine_gap"]}]
    def _measure(detail_words):
        # Build the full stack (header + divider + spine + card)
        # and measure it at the forced g. detail_words=None is
        # the full detail; a count is the poster chunk (the first
        # lines only). Returns the probe and all the geometry the
        # layers need.
        blocks = header_blocks(config["title"], config.get("kicker"),
                               config.get("subtitle"), title_size, style) \
            + divider_blocks + [
            {"type": "svg", "path": str(spine_path),
             "width": W, "height": style["spine_band_h"],
             # The same gap the poster uses (spine_card_gap, 80):
             # a different gap here makes this probe's stack
             # shorter than the poster's, so the vertical centring
             # puts the animation's spine ~19px below the poster's
             # (and its card ~19px above) — the spine visibly jumps
             # when the poster hold ends.
             "gap_after": style["spine_card_gap"]},
            card_block(focus_event, events, fonts, style,
                       detail_base=detail_base,
                       detail_words=detail_words)]
        spec = {"background_color": style["background_rgb"],
                "padding": style["padding"],
                "default_text_color": [226, 232, 240],
                "vertical_center": True,
                "max_scale": style["max_scale"],
                "fonts": fonts, "blocks": blocks}
        probe = SlideRenderer(spec, canvas_size=(W, H))
        probe_img = Image.new("RGB", (W, H))
        probe.global_scale_pass(ImageDraw.Draw(probe_img))
        g_anim = probe.global_scale
        probe_draw = ImageDraw.Draw(probe_img)
        measured, pad, frame, _, _, _ = probe.measure_blocks(
            probe_draw, g_anim)
        pos = probe.compute_positions(measured, pad, frame)
        # The layout is centred, so every y is shifted down from
        # the top-anchored position by the same amount: the first
        # block's centred y minus safe_top. safe_top is the SCALED
        # padding (pad, 80*g — not the raw 80).
        center_offset = pos[0] - pad
        # The spine and card indices are NOT fixed: the header is
        # 1-3 blocks (kicker and subtitle are optional), so the
        # spine is at index 1, 2, or 3 and the card one after it.
        # Find them by block type — pos is aligned with measured,
        # one y per block in order. (Hardcoding pos[3]/pos[4] is
        # what broke a no-kicker/no-subtitle config: with only the
        # case in the header, the spine is pos[1] and the card
        # pos[2], and pos[3] is out of range.)
        # The header divider is ALSO an svg block (24px), so the
        # spine is the TALLEST svg block (spine_band_h, 280) —
        # find it by height, not by being the first svg. The
        # divider is the other svg block (if shown).
        spine_i = max((i for i, m in enumerate(measured)
                       if m["type"] == "svg"),
                      key=lambda i: measured[i]["height"])
        divider_i = next((i for i, m in enumerate(measured)
                          if m["type"] == "svg" and i != spine_i),
                         None)
        card_i = next(i for i, m in enumerate(measured)
                      if m["type"] == "card")
        spine_y = pos[spine_i]
        card_y = pos[card_i]
        card_measured = next(m for m in measured if m["type"] == "card")
        # The spine's drawn height is the svg block's MEASURED
        # height, not spine_band_h*g: the svg block is width-capped
        # at the canvas, so its height scales down proportionally.
        spine_h = measured[spine_i]["height"]
        return {"probe": probe, "g_anim": g_anim,
                "measured": measured, "pos": pos,
                "center_offset": center_offset,
                "spine_i": spine_i, "divider_i": divider_i,
                "card_i": card_i, "spine_y": spine_y,
                "card_y": card_y, "card_measured": card_measured,
                "spine_h": spine_h}

    # The scroll font is the explicit detail_size when set
    # (the visible text, so poster and video match) — but the
    # measured card still uses the fitted detail_base with its
    # step-down, so the viewport stays small and the window
    # stays smaller than the line count (scrolling engages).
    # Passing the explicit size into the card as well made the
    # viewport as tall as the scroll text, so the window
    # equalled the line count and the scroll died.
    _scroll_font_base = (style["detail_size"] if style.get("detail_size") is not None
                         else detail_base)
    # Pass 1: the full-detail card, to compute the scroll info
    # (the scroll lines and the window).
    m = _measure(None)
    scroll_info = _scroll_info(m["card_measured"], m["card_y"],
                               focus_event, _scroll_font_base, style,
                               m["g_anim"], m["probe"])
    if scroll_info is not None:
        # Pass 2 (2026-12-07): the video's card is the same
        # chunk as the poster's — the first min(window,
        # poster_max_lines) scroll lines — so the card is
        # exactly as tall as the poster's and the scroll text
        # fills it. A full-detail card is taller than the
        # 6-line viewport, so the text sat in the top half
        # with the bottom empty. Re-measure with the chunk
        # card and recompute the scroll viewport against it
        # (the detail block is found by the last-block
        # fallback in _scroll_info, since the chunk's lines
        # do not join back to the full desc). Iterate: the
        # chunk was cut from the pass-1 lines, but the pass-2
        # scale can re-wrap it to a different line count, so
        # re-cut from the current lines and rebuild until the
        # chunk word count stops changing (at most 3 passes).
        # The cut uses _chunk_words_for_window, not a raw
        # count of the first n scroll lines: the card appends
        # "..." to the chunk, and that extra width can spill
        # it past n lines. The final chunk count is returned
        # (chunk_words) so the poster uses the same chunk the
        # video card was built from.
        _chunk_words_final = None
        for _ in range(3):
            _n = min(scroll_info["window"], style["poster_max_lines"])
            _chunk_words = _chunk_words_for_window(
                scroll_info["lines"], _n, m["probe"],
                _scroll_font_base, m["g_anim"],
                m["card_measured"]["inner_w"])
            m = _measure(_chunk_words)
            _chunk_words_final = _chunk_words
            scroll_info = _scroll_info(m["card_measured"], m["card_y"],
                                       focus_event, _scroll_font_base, style,
                                       m["g_anim"], m["probe"])
            if scroll_info is None:
                break
            _n2 = min(scroll_info["window"], style["poster_max_lines"])
            _chunk_words2 = _chunk_words_for_window(
                scroll_info["lines"], _n2, m["probe"],
                _scroll_font_base, m["g_anim"],
                m["card_measured"]["inner_w"])
            if _chunk_words2 == _chunk_words:
                break
    return {"card_measured": m["card_measured"], "card_y": m["card_y"],
            "g_anim": m["g_anim"], "renderer": m["probe"],
            "center_offset": m["center_offset"],
            "spine_y": m["spine_y"], "spine_h": m["spine_h"],
            "divider_i": m["divider_i"], "spine_i": m["spine_i"],
            "card_i": m["card_i"], "pos": m["pos"], "measured": m["measured"],
            "scroll_info": scroll_info,
            "chunk_words": _chunk_words_final if scroll_info is not None else None,
            "focus_event": focus_event, "focus_i": focus_i,
            "g_anim": m["g_anim"], "renderer": m["probe"],
            "center_offset": m["center_offset"],
            "spine_y": m["spine_y"], "spine_h": m["spine_h"],
            "divider_i": m["divider_i"], "spine_i": m["spine_i"],
            "card_i": m["card_i"], "pos": m["pos"], "measured": m["measured"],
            "scroll_info": scroll_info,
            "focus_event": focus_event, "focus_i": focus_i,
            "ordered": ordered, "events": events,
            "focus_ids": focus_ids}


def animate_focus_asset(config, title_size, detail_base,
                        poster_path, out_dir):
    """Build the focus-slide animation for one asset.

    Returns {"video": CompositeVideoClip (silent), "keystrokes":
    [...], "type_start": seconds, "total": seconds,
    "layer_dir": Path}. The video is silent — generate mixes
    the audio from the keystroke schedule and muxes it in.
    The poster (poster_path) is the first frame (0.1s).
    Layers are written under out_dir/anim_layers/.

    Requires a focus: a focus=None config has no card to type,
    so it has no animation (generate skips it).
    """
    config.validate()
    events = validate_events(config["events"], config.get("focus"))
    focus_ids = normalise_focus(events, config.get("focus"))
    if not focus_ids:
        raise ValueError(
            "animate_focus_asset: the config has no focus — the "
            "animation is the focus slide (one event's card "
            "typing in); a focus=None asset has no mp4")
    style = config["style"]
    fonts = config["fonts"]
    ordered = sorted(events, key=_event_sort_key)
    n = len(ordered)
    focus_i = [e["id"] for e in ordered].index(focus_ids[0])
    focus_event = ordered[focus_i]
    W = style["canvas_width"]
    H = style["canvas_height"]
    intro_speed = style["intro_speed"]
    type_speed = style["type_speed"]

    # Expand "~" (see generate_timeline_asset): animate can
    # be called directly with a "~/..." out_dir, and the same
    # PIL/imageio split would bite.
    layer_dir = Path(out_dir).expanduser() / "anim_layers"
    layer_dir.mkdir(parents=True, exist_ok=True)

    # --- the full layout, measured once (the source of truth
    # for every layer's geometry): the header, the spine and
    # the full card, CENTRED at the forced g — the same framing
    # as the poster, so the video doesn't jump up when it
    # starts. ---
    spine_full_path = layer_dir / "spine_anim_full.svg"
    spine_full_path.write_text(
        focus_spine_svg(events, focus_ids[0], style, fonts=fonts))
    # The header divider (2026-12-05): the same divider block
    # the poster puts between the header and the spine, so the
    # animation's layout — and its spine/card positions — match
    # the poster exactly. Without it the video's spine would
    # sit higher than the poster's and the first frame would
    # jump when playback starts.
    divider_path = None
    if style["show_header_divider"]:
        divider_path = layer_dir / "header_divider.svg"
        divider_path.write_text(header_divider_svg(style))
    _layout = _focus_layout(config, title_size, detail_base,
                            spine_full_path, divider_path)
    g_anim = _layout["g_anim"]
    probe = _layout["renderer"]
    measured = _layout["measured"]
    pos = _layout["pos"]
    center_offset = _layout["center_offset"]
    spine_i = _layout["spine_i"]
    divider_i = _layout["divider_i"]
    card_i = _layout["card_i"]
    spine_y = _layout["spine_y"]
    card_y = _layout["card_y"]
    card_measured = _layout["card_measured"]
    spine_h = _layout["spine_h"]
    scroll_info = _layout["scroll_info"]

    # --- render the layers ---
    # Header (transparent fg; it is the first block, so its y is
    # safe_top and rendering it alone puts it in the right place).
    header_path = _render_layer(
        header_blocks(config["title"], config.get("kicker"),
                      config.get("subtitle"), title_size, style),
        fonts, style, g_anim, layer_dir / "header.png",
        y_offset=center_offset)
    # Header divider (2026-12-05): the same fading line as
    # the poster, rasterised at the divider block's measured
    # position and height. Static — it rides with the header.
    divider_png = None
    if divider_i is not None:
        divider_png = _rasterise_spine_layer(
            header_divider_svg(style), pos[divider_i],
            measured[divider_i]["height"], layer_dir / "divider.png",
            canvas_width=W, canvas_height=H)
    # Spine variants, rasterised straight from their SVG strings.
    track_path = _rasterise_spine_layer(
        focus_spine_svg(events, focus_ids[0], style, max_dot=-1,
                        show_gradient=False, show_label=False),
        spine_y, spine_h, layer_dir / "track.png",
        canvas_width=W, canvas_height=H)
    progress_path = _rasterise_spine_layer(
        # The gradient + past dots + the filled focus dot
        # (static — the pulse was reverted, it looked awful).
        focus_spine_svg(events, focus_ids[0], style,
                        max_dot=focus_i, show_gradient=True,
                        show_track=False, show_label=False),
        spine_y, spine_h, layer_dir / "progress.png",
        canvas_width=W, canvas_height=H)
    label_path = _rasterise_spine_layer(
        focus_spine_svg(events, focus_ids[0], style, max_dot=-1,
                        show_gradient=False, show_track=False,
                        show_label=True, fonts=fonts),
        spine_y, spine_h, layer_dir / "label.png",
        canvas_width=W, canvas_height=H)
    future_path = _rasterise_spine_layer(
        focus_spine_svg(events, focus_ids[0], style,
                        min_dot=focus_i + 1, show_gradient=False,
                        show_track=False, show_label=False),
        spine_y, spine_h, layer_dir / "future.png",
        canvas_width=W, canvas_height=H)
    # Card background (fixed size) and the typewriter.
    cardbg_path = _card_bg_layer(card_measured, card_y,
                                 layer_dir / "card_bg.png",
                                 canvas_width=W, canvas_height=H)

    # --- the keystrokes: one per character of the detail. ---
    keystrokes, type_dur = _make_keystrokes(focus_event["desc"],
                                            type_speed)
    # The visible characters (not spaces), in order, with the
    # character count each one brings the text to. A frame is
    # rendered per visible character; its duration runs to the
    # next visible character, so the spaces are absorbed into
    # the gap before the next letter (the pause you hear as a
    # space).
    vis = [(i + 1, k["t"]) for i, k in enumerate(keystrokes)
           if not k["space"]]
    text_paths = []
    for nc, _ in vis:
        text_paths.append(_card_text_layer(
            card_measured, card_y, focus_event, nc, False,
            layer_dir / f"text_{nc}.png",
            canvas_width=W, canvas_height=H, scroll=scroll_info))
    text_paths.append(_card_text_layer(
        card_measured, card_y, focus_event, len(focus_event["desc"]),
        True, layer_dir / "text_meta.png",
        canvas_width=W, canvas_height=H, scroll=scroll_info))

    # --- assemble ---
    # Beats (seconds at speed 1.0). The intro — header, track,
    # progress sweep, label, future sweep, card background — is
    # divided by intro_speed; the typing (keystrokes) and the
    # metadata fade + hold after it are divided by type_speed.
    t_header = 0.0
    t_track = 0.5 / intro_speed
    t_prog = 0.8 / intro_speed
    prog_dur = 1.2 / intro_speed
    t_label = t_prog + prog_dur
    t_fut = t_label + 0.3 / intro_speed
    fut_dur = 0.8 / intro_speed
    t_cardbg = t_fut + fut_dur
    t_text0 = t_cardbg + 0.3 / intro_speed
    # The symbol appears at t_text0; the first character lands
    # 0.2s later, then each character at its keystroke time.
    type_start = t_text0 + 0.2 / type_speed
    t_meta = type_start + type_dur + 0.3 / type_speed
    total = t_meta + 0.4 / type_speed + 1.0 / type_speed
    # The dot x-coordinates (x1=spine_margin_x,
    # x2=width-spine_margin_x, evenly spaced — must match
    # spine_elements, which is what draws the dots).
    _m = style["spine_margin_x"]
    dot_x = [_m + i * (W - _m - _m) / (n - 1) for i in range(n)]
    focus_x = dot_x[focus_i]
    # The sweep's edge must clear a dot's OUTER edge, not stop
    # at its centre — otherwise the dot is cut in half. A ring's
    # halo reaches ring_r + halo_pad past its centre and the
    # focus disc's halo reaches focus_r + focus_halo_pad, so the
    # progress sweep runs from a ring halo before the first dot
    # to a focus halo past the focus, and the future sweep to a
    # ring halo past the last dot.
    ring_halo = style["ring_r"] + style["halo_pad"]
    focus_halo = style["focus_r"] + style["focus_halo_pad"]

    clips = []
    # Solid navy background, the full duration.
    bg_path = layer_dir / "bg.png"
    Image.new("RGB", (W, H),
              tuple(style["background_rgb"])).save(bg_path)
    clips.append(ImageClip(str(bg_path)).set_duration(total))
    clips.append(ImageClip(str(header_path)).set_start(t_header)
                 .set_duration(total - t_header)
                 .crossfadein(0.5 / intro_speed))
    # The divider rides with the header (same start and fade —
    # it is the header's bottom edge, so it arrives with it).
    if divider_png is not None:
        clips.append(ImageClip(str(divider_png)).set_start(t_header)
                     .set_duration(total - t_header)
                     .crossfadein(0.5 / intro_speed))
    clips.append(ImageClip(str(track_path)).set_start(t_track)
                 .set_duration(total - t_track)
                 .crossfadein(0.3 / intro_speed))
    prog_clip = (ImageClip(str(progress_path)).set_start(t_prog)
                 .set_duration(total - t_prog))
    prog_clip = prog_clip.set_mask(_sweep_mask(
        _alpha_of(progress_path), prog_dur, dot_x[0] - ring_halo,
        focus_x + focus_halo, total - t_prog))
    clips.append(prog_clip)
    clips.append(ImageClip(str(label_path)).set_start(t_label)
                 .set_duration(total - t_label)
                 .crossfadein(0.3 / intro_speed))
    # Future dots: the same sweep, from the focus to a ring halo
    # past the last dot.
    fut_clip = (ImageClip(str(future_path)).set_start(t_fut)
                .set_duration(total - t_fut))
    fut_clip = fut_clip.set_mask(_sweep_mask(
        _alpha_of(future_path), fut_dur, focus_x,
        dot_x[-1] + ring_halo, total - t_fut))
    clips.append(fut_clip)
    clips.append(ImageClip(str(cardbg_path)).set_start(t_cardbg)
                 .set_duration(total - t_cardbg)
                 .crossfadein(0.3 / intro_speed))
    # Typewriter: one frame per visible character, each popping
    # in at its keystroke time (a hard cut — a keypress is
    # instant, no fade). Each frame holds the text so far, and
    # lasts only until the next character, so at any moment just
    # one text frame is active (the spaces are absorbed into the
    # gap before the next letter — the pause you hear as a
    # space). The symbol-only frame runs first, then the
    # characters, then the metadata fades in.
    symbol_path = _card_text_layer(
        card_measured, card_y, focus_event, 0, False,
        layer_dir / "text_symbol.png",
        canvas_width=W, canvas_height=H, scroll=scroll_info)
    clips.append(ImageClip(str(symbol_path)).set_start(t_text0)
                 .set_duration(type_start - t_text0))
    for ji, ((nc, kt), tp) in enumerate(zip(vis, text_paths)):
        start = type_start + kt
        if ji + 1 < len(vis):
            end = type_start + vis[ji + 1][1]
        else:
            # The LAST typed frame stays to the end of the
            # video, so the detail is still there while the
            # metadata fades in over it (the metadata frame
            # carries the same detail text in white, so white
            # over white stays white and the detail never
            # disappears — only the speaker, source and
            # timestamp fade in). Ending it at t_meta made the
            # detail vanish for the 0.4s fade.
            end = total
        clips.append(ImageClip(str(tp)).set_start(start)
                     .set_duration(end - start))
    clips.append(ImageClip(str(text_paths[-1])).set_start(t_meta)
                 .set_duration(total - t_meta)
                 .crossfadein(0.4 / type_speed))
    # Poster: the opening chunk is the first frame, so when the
    # file is double-clicked the readable opening is what shows
    # before playback. It holds for poster_hold_s, then fades
    # out over poster_fade_s — a dissolve, not a hard cut — and
    # the scroll/typing begins after the fade (type_start is
    # well past the fade's end). It is appended last so it draws
    # on top.
    _poster_total = style["poster_hold_s"] + style["poster_fade_s"]
    _poster_clip = (ImageClip(str(poster_path)).set_start(0)
                    .set_duration(_poster_total))
    if style["poster_fade_s"] > 0:
        _poster_clip = _poster_clip.crossfadeout(
            style["poster_fade_s"])
    clips.append(_poster_clip)

    video = CompositeVideoClip(clips, size=(W, H)).set_duration(total)
    return {"video": video, "keystrokes": keystrokes,
            "type_start": type_start, "total": total,
            "layer_dir": layer_dir,
            "beats": {"t_prog": t_prog, "prog_dur": prog_dur,
                      "t_fut": t_fut, "fut_dur": fut_dur,
                      "t_meta": t_meta, "type_dur": type_dur}}
