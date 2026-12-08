"""How a project calls the timeline_visuals library to get an asset.

This is the calling code for the library (timeline_visuals.py),
slice 2 (2026-11-27): the config, validation, the static poster
render, and the animated mp4 with audio.

The shape mirrors generate_asset (the gen_asset mould):

  * a project builds a config with timeline_asset_config(...),
  * generate_timeline_asset(config, out_dir) builds the asset,
  * the asset lives in its own folder, named by the project's
    asset_name (slugified), holding the two posters, the mp4,
    and asset_info.json.

Two things the config carries that gen_asset's dict did not need to
spell out:

  * brand — the project's visual identity (colours, fonts). The
    library is general; the brand comes from the project. The
    library's defaults are the SCOTUS look, because that is the
    only design built so far — a project that passes no brand
    gets that look. A project that passes its own brand gets
    its own look.
  * knob overrides — tuning values (fill_alpha, halo alpha/pad,
    speeds) passed as keyword arguments. Tuning stays in the
    project, not in the library, so a project can re-tune
    without touching the library.
"""

from timeline_visuals import timeline_asset_config, generate_timeline_asset

# ------------------------------------------------------------------
# Example 1 — SCOTUS: a project providing its brand.
# ------------------------------------------------------------------

# The brand is the project's, not the library's. These are the
# values settled in the notebook (v13/v14): navy background, sky
# to violet progression. Fonts join the brand the same way.
# The brand also carries the typographic hierarchy: the
# title:detail ratio. The library default is 1.5; SCOTUS uses
# 2.6, which makes the detail ~30% smaller (it was reading too
# big next to the title). A project that wants a different
# detail size sets its own ratio here, in its brand — the ratio
# is the project's identity, not a library internal.
SCOTUS_BRAND = {
    "navy": "#0a1428",
    "spine_start": "#38bdf8",   # sky
    "spine_end": "#a78bfa",     # violet
    "title_detail_ratio": 2.6,
    # Sound: the background (gavel + room tone) at full volume,
    # the key and spacebar clicks gained down. Turn the
    # background down or the keys up here, in the brand.
    "background_gain": 1.0,
    "key_gain": 0.2,
    "space_gain": 0.2,
}

# The 9 sample events from the notebook (stand-in case "Smith v.
# United States"). e5 is a real Sotomayor quote (Return Mail Inc.
# v. USPS, 2019, transcript pp. 30-31); the rest are descriptions.
EVENTS = [
    {"id": "e1", "date": "2025-09-02", "name": "Petition filed",
     "desc": "The petitioners ask the Court to hear the case, saying the lower courts split on the question.",
     "kind": "description", "source": "Petition"},
    {"id": "e2", "date": "2025-10-06", "name": "Cert granted",
     "desc": "The Court agrees to hear the case, limited to the first question presented.",
     "kind": "description", "source": "Orders list"},
    {"id": "e3", "date": "2025-11-14", "name": "Opening brief filed",
     "desc": "The petitioners file their opening brief, laying out the argument in full.",
     "kind": "description", "source": "Opening brief"},
    {"id": "e4", "date": "2025-12-19", "name": "Response brief filed",
     "desc": "The respondents answer, defending the judgment below.",
     "kind": "description", "source": "Response brief"},
    {"id": "e5", "date": "2026-01-12", "name": "Oral Argument",
     "desc": "It does seem like the deck is stacked against a private citizen who is dragged into these proceedings.",
     "kind": "quote", "speaker": "Justice Sotomayor",
     "source": "Argument transcript"},
    {"id": "e6", "date": "2026-02-09", "name": "Reply brief filed",
     "desc": "The petitioners reply, narrowing the dispute to the point the justices kept returning to.",
     "kind": "description", "source": "Reply brief"},
    {"id": "e7", "date": "2026-03-02", "name": "Amicus briefs filed",
     "desc": "Friends of the court file on both sides, including three former officials.",
     "kind": "description", "source": "Amicus briefs"},
    {"id": "e8", "date": "2026-04-20", "name": "Conference",
     "desc": "The justices meet in private to discuss the case and take a preliminary vote.",
     "kind": "description", "source": "Docket"},
    {"id": "e9", "date": "2026-06-29", "name": "Opinion issued",
     "desc": "The Court decides, 6-3, and the opinion sets the rule going forward.",
     "kind": "description", "source": "Court opinion"},
]

# Note: desc is required only for the focus event(s). The
# sample events above all carry a desc, but a project building
# its timeline from a data model (e.g. a SCOTUS docket) only
# needs id, date, and name for the context events — the card,
# the duration, and the animation only ever read the focus
# event's desc. A non-focus event without a desc validates
# fine; a focus event without one fails loud.
config = timeline_asset_config(
    events=EVENTS,
    focus="e5",                       # None, one id, or a list of ids
    title="Smith v. United States",   # required; the asset title
    # asset_name: REQUIRED — the project's name for the asset,
    # the folder name (slugified) and the asset's identity.
    # Omitting it fails loud. The project assigns it, because
    # only the project knows what makes this asset distinct
    # from another asset for the same case or event. Here:
    # the case, the focus event (oral argument), and the angle
    # (the Sotomayor quote — the speaker is what distinguishes
    # this asset from another asset for the same argument).
    asset_name="smith-v-united-states_oral-argument_sotomayor",
    kicker="SUPREME COURT \u00b7 OCTOBER TERM 2025",
    subtitle="Sep 2, 2025 \u2013 Jun 29, 2026 \u00b7 9 events",
    brand=SCOTUS_BRAND,
    fill_alpha=130,                   # knob override (tuned by James)
)

# What the config is: config.describe() prints a one-line summary
# (title, event count, focus, brand, overrides). Validation runs
# when the config is built — timeline_asset_config raises loud on
# a bad event (missing id/date/desc, duplicate id, quote without
# speaker) or an unknown focus id — so a config object that exists
# is a valid config. config.validate() is the same check, callable
# explicitly, and generate() runs it again, so a bad config never
# renders. New rules go in that one validation function as they
# are defined over time (title length, detail length, knob ranges,
# brand colour format, ...); they are never split across the
# config and the renderer.
config.describe()
config.validate()

asset = generate_timeline_asset(config, out_dir="~/Desktop/timeline_assets")

# What comes back — a dict, and the asset in its own folder:
#   <out_dir>/<asset_id>/
#       poster_focus.png    the focus poster (header + spine + card)
#       poster_nofocus.png  the full-timeline poster (header + spine + list)
#       clip.mp4            the animated reel (1080x1920, with audio)
#       clip_audio.wav      the soundtrack alone (for listening/tuning)
#       asset_info.json     the config, stringified (for reproducibility)
# asset["asset_id"] — the folder name: the project's asset_name
#   slugified, e.g. smith-v-united-states_oral-argument_sotomayor.
#   The name is the identity, assigned by the project (see the
#   asset_name comment above). There is no content hash in the
#   folder name: the event list is not a principled identity
#   (it is a selection the project constructs), and even case +
#   event id are not enough (several assets can be made for one
#   event). Change detection is the cache's job: generate
#   compares the stored config in asset_info.json (events,
#   focus, title, kicker, subtitle, style, asset_name) against
#   the current config and re-renders in place on a mismatch,
#   so a tuning change or a content change with force=False
#   still produces a fresh render. Reusing a name for a
#   genuinely different asset overwrites that folder.
# asset["poster_focus"] / asset["poster_nofocus"] — the poster paths
#   (poster_focus is None when the config has no focus).
# asset["clip_mp4"] / asset["clip_audio"] — the reel and its
#   soundtrack (both None when the config has no focus — the
#   animation is the focus slide, so a focus=None asset has no mp4).
# asset["title_size"] / asset["detail_base_size"] — the fitted sizes.
# asset["duration_focus_s"] — the text-driven duration.
print(asset["asset_id"])
print(asset["poster_focus"])
print(asset["poster_nofocus"])
print(asset["clip_mp4"])

# Re-running the same call returns the existing asset without
# re-rendering (force=False, the default). Pass force=True to
# re-render in place.
asset = generate_timeline_asset(config, out_dir="~/Desktop/timeline_assets",
                                force=True)

# ------------------------------------------------------------------
# Example 2 — minimal: a project that passes no brand and no knobs.
# It gets the library defaults (the SCOTUS look) and the default
# tuning. Only events, focus, title, and asset_name are required.
# ------------------------------------------------------------------

minimal = timeline_asset_config(
    events=EVENTS,
    focus=["e1", "e5", "e9"],         # preset: first, middle, last
    title="Smith v. United States",
    # asset_name is required even here — the preset (first,
    # middle, last) is what this asset is.
    asset_name="smith-v-united-states_first-middle-last",
)
minimal_asset = generate_timeline_asset(minimal, out_dir="~/Desktop/timeline_assets")

# ------------------------------------------------------------------
# Poster only: render just the posters, skip the clip. The video
# encode is the expensive part (minutes and memory); the posters
# render in seconds. Use it to see what an asset will look like
# before investing the compute in the reel. clip_mp4, clip_audio,
# and duration_clip_s are None. A later full run (poster_only
# omitted) builds the clip; the posters are re-rendered then,
# which is cheap.
# ------------------------------------------------------------------

poster_asset = generate_timeline_asset(
    config, out_dir="~/Desktop/timeline_assets", poster_only=True)
# poster_asset["poster_focus"] / ["poster_nofocus"] — the posters.
# poster_asset["clip_mp4"] is None; no clip.mp4 is written.
