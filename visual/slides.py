import copy
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import manim_graph
from upscale_creative import upscale_image, upscale_video

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
import cairosvg, io
import numpy as np

from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, ColorClip
import xml.etree.ElementTree as ET

# ------------------------------------------------------------
# Easing helpers (quick win: smoother motion)
# ------------------------------------------------------------
# All take t in [0, 1] and return a value in [0, 1] (ease_out_back
# overshoots slightly past 1, which is the point — a pop that
# settles). Use them wherever a value moves from A to B over time
# instead of a linear interpolation.

def ease_linear(t):
    return t


def ease_in_out(t):
    """Smoothstep: slow at both ends, fast in the middle."""
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def ease_out(t):
    """Fast start, gentle landing."""
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) * (1 - t)


def ease_in(t):
    """Gentle start, fast finish."""
    t = max(0.0, min(1.0, t))
    return t * t


def ease_out_back(t, s=1.70158):
    """Overshoots past 1 then settles back — a pop. s controls the
    overshoot (1.70158 is the classic value)."""
    t = max(0.0, min(1.0, t))
    t -= 1
    return 1 + (s + 1) * t * t * t + s * t * t


def smooth_pulse(t, freq):
    """A smooth 0..1 oscillation with the same period as the old
    triangle pulse (one full cycle per 2/freq seconds), starting at
    1 and dipping to 0 — but sinusoidal, so it eases instead of
    snapping at the turning points."""
    return 0.5 + 0.5 * math.cos(math.pi * freq * t)


# ------------------------------------------------------------
# Waveform (shared by SlideAnimator and ScrollSlide)
# ------------------------------------------------------------
def audio_amplitudes(audio_clip, n_bars, samples_per_bar=32):
    """Amplitude envelope of an audio clip, one value per bar (0..1).
    Samples the audio via get_frame (NOT to_soundarray — that is
    broken for long clips with the installed numpy: MoviePy passes
    a generator to np.vstack, which newer numpy rejects with
    "arrays to stack must be passed as a sequence"). Uses RMS energy
    per window (the standard loudness measure); raises loud if the
    audio cannot be read or is constant.

    The values are stretched to span the full range (the quietest
    window maps near 0, the loudest to 1), so the bars visibly vary
    even for steady, compressed speech. The goal is variance in bar
    length, not a faithful amplitude reading. The 5th/95th
    percentiles (not the raw min/max) keep a single loud pop or
    silent gap from compressing the rest."""
    duration = getattr(audio_clip, "duration", None)
    if duration is None or duration <= 0:
        raise ValueError("audio_amplitudes: audio clip has no duration.")
    n_samples = n_bars * samples_per_bar
    # The reported duration can run slightly past the audio the reader
    # can actually serve (container duration vs decodable frames — on
    # an 80s clip the last sample, 19.5ms before the reported end,
    # already raised IndexError in the reader). Sample up to a small
    # margin before the end instead; the envelope is coarse (128
    # bars), so 0.1s is immaterial, and the margin scales down for
    # short clips.
    margin = min(0.1, duration * 0.05)
    tt = np.linspace(0, duration - margin, n_samples, endpoint=False)
    # get_frame(t) returns one sample per channel. Collect them and
    # average over channels to a mono envelope.
    frames = []
    for t in tt:
        try:
            f = audio_clip.get_frame(float(t))
        except Exception as e:
            raise ValueError(
                "audio_amplitudes: could not read audio sample at "
                f"t={float(t):.3f} ({type(e).__name__}: {e})."
            ) from e
        frames.append(np.atleast_1d(np.asarray(f, dtype=float)))
    arr = np.abs(np.array(frames, dtype=float))  # (n_samples, n_channels)
    mono = arr.mean(axis=1)
    # RMS per bar window.
    amps = np.zeros(n_bars)
    for i in range(n_bars):
        lo = i * samples_per_bar
        hi = (i + 1) * samples_per_bar
        amps[i] = np.sqrt((mono[lo:hi] ** 2).mean())
    # Stretch to the full range. Dividing by the max alone leaves a
    # steady signal clustered near 1.0 (all bars the same length);
    # subtracting the floor first spreads it out.
    lo = np.percentile(amps, 5)
    hi = np.percentile(amps, 95)
    if hi <= lo:
        raise ValueError(
            "audio_amplitudes: audio is constant "
            f"(5th percentile {lo:.4g} == 95th {hi:.4g}); "
            "no amplitude variation to draw."
        )
    amps = (amps - lo) / (hi - lo)
    return np.clip(amps, 0.1, 1.0)


def waveform_clip(audio_clip, duration, frame_size, spec):
    """An audio waveform along the bottom: vertical bars whose heights
    follow the audio envelope, the played portion bright and the rest
    dim. spec is a dict {color, height, y, bars} (or a color tuple).
    y defaults to 10px above the bottom edge. The clip is transparent
    outside the bars (via a mask clip), so the slide's background
    shows through instead of a black strip. Note: the frame must be
    RGB with a separate mask — a VideoClip whose make_frame returns
    RGBA does NOT composite in this MoviePy version (blit tries to
    broadcast 4 channels into 3 and raises)."""
    if isinstance(spec, (tuple, list)):
        spec = {"color": tuple(spec)}
    color = np.array(spec.get("color", (255, 255, 255)), dtype=float)
    height = int(spec.get("height", 60))
    W, H = frame_size
    y = spec.get("y", H - height - 10)
    n_bars = int(spec.get("bars", 64))
    amps = audio_amplitudes(audio_clip, n_bars)
    bar_w = max(1, W // n_bars)

    # Bar geometry is time-independent (only the brightness changes
    # as bars become "played"), so compute it once.
    bar_rects = []
    for i, amp in enumerate(amps):
        bh = max(1, int(amp * height))
        x0 = i * bar_w
        x1 = min(W, x0 + max(1, bar_w - 2))
        y0 = (height - bh) // 2
        bar_rects.append((x0, x1, y0, bh))

    def make_frame(t):
        frac = max(0.0, min(1.0, t / max(duration, 1e-6)))
        played = int(n_bars * frac)
        img = np.zeros((height, W, 3), dtype=np.uint8)
        for i, (x0, x1, y0, bh) in enumerate(bar_rects):
            # played bars are full color; upcoming bars are dim
            c = color if i < played else color * 0.35
            img[y0:y0 + bh, x0:x1] = c.astype(np.uint8)
        return img

    def make_mask(t):
        # 1.0 where a bar is, 0.0 elsewhere. Time-independent.
        mask = np.zeros((height, W), dtype=float)
        for (x0, x1, y0, bh) in bar_rects:
            mask[y0:y0 + bh, x0:x1] = 1.0
        return mask

    from moviepy.editor import VideoClip
    clip = (
        VideoClip(make_frame, duration=duration)
        .set_position((0, y))
        .set_start(0)
    )
    mask_clip = VideoClip(make_mask, duration=duration, ismask=True)
    return clip.set_mask(mask_clip)


class SlideAnimator:
    def __init__(self, png_path, slot_geometries, audio_clip,
                 push_in=1.0, settle_in=0.0, progress_bar=None,
                 waveform=None, background_path=None, ken_burns=None):
        self.png_path = png_path
        self.slot_geometries = slot_geometries
        self.audio_clip = audio_clip
        self.duration = audio_clip.duration

        # Quick wins (all opt-in; defaults reproduce the old behavior):
        # push_in: final zoom factor for a slow push-in on the whole
        #   slide (1.0 = off, e.g. 1.05 = zoom to 105% over the clip).
        # settle_in: seconds of fade + scale-up at the start (0 = off).
        # progress_bar: None = off, or a dict {color, height, y} (y
        #   defaults to the bottom of the frame) — a thin bar that
        #   fills left to right over the clip.
        # waveform: None = off, or a dict {color, height, y, bars} —
        #   an audio waveform along the bottom, played portion bright.
        # background_path: path to a background-layer PNG (from
        #   SlideRenderer.render_layers). When set, png_path is the
        #   transparent foreground layer, and the background is
        #   composited underneath it (instead of being baked into
        #   the base PNG). None = the old single-PNG behavior.
        # ken_burns: None = off, or a zoom factor (e.g. 1.08) or a
        #   dict {zoom, pan} (pan is an (dx, dy) pixel drift) — a
        #   slow zoom (+ drift) on the background layer only. Needs
        #   background_path; ignored without it.
        self.push_in = push_in
        self.settle_in = settle_in
        self.progress_bar = progress_bar
        self.waveform = waveform
        self.background_path = background_path
        self.ken_burns = ken_burns

        print("\n[SlideAnimator.__init__]")
        print("  png_path:", self.png_path)
        print("  duration (audio):", self.duration)
        print("  slots keys:", list(self.slot_geometries.keys()))

    # ------------------------------------------------------------
    # Correct fade logic for RGBA clips
    # ------------------------------------------------------------
    def apply_animation_relative(self, clip, anim):
        print("\n[apply_animation_relative] ENTER")

        animation_type = anim.get("type")

        # ------------------------------------------------------------
        # MASK-BASED ANIMATIONS
        # ------------------------------------------------------------
        if animation_type == "pulse" or "in" in anim or "out" in anim:

            mask = clip.mask

            if mask is None:
                mask = (
                    ImageClip(
                        np.ones((clip.h, clip.w), dtype=float)
                    )
                    .set_duration(self.duration)
                )

            # --------------------------------------------------------
            # Fade in
            # --------------------------------------------------------
            if "in" in anim:
                a = anim["in"]
                mask = mask.fadein(a.get("duration", 0.4))

            # --------------------------------------------------------
            # Fade out
            # --------------------------------------------------------
            if "out" in anim:
                a = anim["out"]
                mask = mask.fadeout(a.get("duration", 0.6))

            # --------------------------------------------------------
            # Pulse (smooth sine oscillation, not a triangle wave)
            # --------------------------------------------------------
            if animation_type == "pulse":

                freq = anim.get("frequency", 8.0)
                min_alpha = anim.get("min", 0.7)
                max_alpha = anim.get("max", 1.0)

                def pulse_alpha(gf, t):

                    alpha = min_alpha + (max_alpha - min_alpha) * smooth_pulse(t, freq)

                    alpha = max(0.0, min(1.0, alpha))

                    return gf(t) * alpha

                mask = mask.fl(pulse_alpha)

            clip = clip.set_mask(mask)

        # ------------------------------------------------------------
        # WOBBLE (smooth sine sway, not a piecewise triangle)
        # ------------------------------------------------------------
        elif animation_type == "wobble":

            amplitude = anim.get("amplitude", 20)
            frequency = anim.get("frequency", 0.15)

            def wobble_angle(t):
                return amplitude * math.sin(2 * math.pi * frequency * t)

            clip = clip.rotate(
                wobble_angle,
                resample="bilinear",
                expand=True
            )

        print("[apply_animation_relative] EXIT")
        return clip

    # ------------------------------------------------------------
    # Quick wins: scale, progress bar, waveform
    # ------------------------------------------------------------
    def _base_scale(self, t):
        """Scale factor for the base clip at time t: the settle-in
        (0.98 -> 1.0, eased) times the push-in (1.0 -> push_in,
        eased). Both are 1.0 when their feature is off, so the
        default is exactly the old behavior."""
        scale = 1.0
        if self.settle_in and self.settle_in > 0:
            if t < self.settle_in:
                scale *= 0.98 + 0.02 * ease_out(t / self.settle_in)
        if self.push_in and self.push_in != 1.0:
            scale *= 1.0 + (self.push_in - 1.0) * ease_in_out(
                t / max(self.duration, 1e-6)
            )
        return scale

    def _audio_amplitudes(self, n_bars):
        """Amplitude envelope of this clip's audio (see the module-level
        audio_amplitudes)."""
        return audio_amplitudes(self.audio_clip, n_bars)

    def _progress_bar_clip(self, frame_size):
        """A thin bar along the bottom that fills left to right over
        the clip. progress_bar is a dict {color, height, y} (y
        defaults to the bottom of the frame)."""
        spec = self.progress_bar
        if isinstance(spec, (tuple, list)):
            spec = {"color": tuple(spec)}
        color = tuple(spec.get("color", (255, 255, 255)))
        height = int(spec.get("height", 8))
        W, H = frame_size
        y = spec.get("y", H - height)

        def make_frame(t):
            frac = max(0.0, min(1.0, t / max(self.duration, 1e-6)))
            img = np.zeros((height, W, 3), dtype=np.uint8)
            fill_w = int(W * frac)
            if fill_w > 0:
                img[:, :fill_w] = color
            return img

        from moviepy.editor import VideoClip
        return (
            VideoClip(make_frame, duration=self.duration)
            .set_position((0, y))
            .set_start(0)
        )

    def _waveform_clip(self, frame_size):
        """The waveform overlay for this clip (see the module-level
        waveform_clip)."""
        return waveform_clip(
            self.audio_clip, self.duration, frame_size, self.waveform
        )


    def _ken_burns_clip(self, frame_size):
        """An animated background clip: the background layer slowly
        zooming in (and optionally drifting), eased. ken_burns is a
        zoom factor (e.g. 1.08) or a dict {zoom, pan} where pan is an
        (dx, dy) pixel drift over the clip. The zoom is centred on
        the frame; the pan shifts it. Returns an ImageClip sized to
        the frame (the composite crops the overshoot)."""
        spec = self.ken_burns
        if isinstance(spec, (int, float)):
            spec = {"zoom": float(spec)}
        zoom = float(spec.get("zoom", 1.08))
        pan = spec.get("pan", (0, 0))
        dx, dy = float(pan[0]), float(pan[1])
        W, H = frame_size
        duration = self.duration

        def scale(t):
            return 1.0 + (zoom - 1.0) * ease_in_out(
                t / max(duration, 1e-6)
            )

        def position(t):
            frac = ease_in_out(t / max(duration, 1e-6))
            s = scale(t)
            # centre the zoomed image, then drift by the pan
            x = W * (1 - s) / 2 + dx * frac
            y = H * (1 - s) / 2 + dy * frac
            return (x, y)

        return (
            ImageClip(self.background_path)
            .set_duration(duration)
            .set_start(0)
            .resize(scale)
            .set_position(position)
        )


    # ------------------------------------------------------------
    # Build final composite clip
    # ------------------------------------------------------------
    def build(self):
        print("\n[SlideAnimator.build] BEGIN")
        print("  duration:", self.duration)

        # Base PNG. In layered mode (background_path set) this is the
        # transparent foreground layer; otherwise it is the combined
        # slide PNG, as before.
        base = (
            ImageClip(self.png_path)
            .set_duration(self.duration)
            .set_start(0)
            .set_audio(self.audio_clip)
        )

        # Frame size is the base PNG's size BEFORE any rescale.
        # _base_scale starts at 0.98 when settle_in is on, and
        # resize() takes the clip's size from the scale at t=0 —
        # reading base.w/base.h after the resize pinned the
        # composite to 1058x1881 instead of 1080x1920 (caught
        # 2026-11-24, timeline Step 7). The composite is pinned
        # to the frame size so the push-in overshoot is cropped,
        # not so the frame shrinks to the settle-in start.
        frame_size = (base.w, base.h)

        # Settle-in + push-in: a time-varying scale on the base clip.
        # When both are off _base_scale returns 1.0, so the clip is
        # untouched (the old behavior). The settle-in also fades in.
        if (self.settle_in and self.settle_in > 0) or (
            self.push_in and self.push_in != 1.0
        ):
            base = base.resize(self._base_scale)
        if self.settle_in and self.settle_in > 0:
            base = base.fadein(self.settle_in)

        overlays = []

        for name, geo in self.slot_geometries.items():
            print("\n[SlideAnimator.build] slot:", name)
            print("  geo:", geo)

            if geo["type"] != "svg":
                continue

            png_bytes = cairosvg.svg2png(
                url=geo["path"],
                output_width=geo["width"],
                output_height=geo["height"]
            )
            svg_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

            clip = ImageClip(np.array(svg_img)).set_position((geo["x"], geo["y"]))
            clip = clip.set_duration(self.duration).set_start(0)

            anim = geo.get("animate")
            if anim:
                clip = self.apply_animation_relative(clip, anim)

            overlays.append(clip)

        print("\n[SlideAnimator.build] overlays count:", len(overlays))

        # Progress bar and waveform (both opt-in, off by default).
        # frame_size was captured above, before the rescale.
        if self.progress_bar:
            overlays.append(self._progress_bar_clip(frame_size))
        if self.waveform:
            overlays.append(self._waveform_clip(frame_size))

        # Layered mode: the background goes underneath the foreground
        # (base). Without a background_path the base is the combined
        # PNG, as before. ken_burns=None means a static background
        # (the docstring says None = off, but build() used to call
        # _ken_burns_clip whenever a background_path was set, so
        # None raised AttributeError on spec.get — this branch is
        # the actual off path).
        layers = [base] + overlays
        if self.background_path:
            if self.ken_burns is None:
                bg = (
                    ImageClip(self.background_path)
                    .set_duration(self.duration)
                    .set_start(0)
                )
            else:
                bg = self._ken_burns_clip(frame_size)
            layers = [bg] + layers

        # Explicit size: the base may be rescaled (push-in / settle-in),
        # so pin the composite to the frame size instead of letting it
        # follow the base clip's size.
        comp = CompositeVideoClip(layers, size=frame_size)
        print("[SlideAnimator.build] END")

        return comp



def mask_svg_to_circle(input_path, rgb=(0,0,0), output_path=None):
    """
    Apply a perfectly smooth circular fade near the edges of an SVG,
    fading toward the given RGB tuple. The center remains fully original.
    """

    tree = ET.parse(input_path)
    root = tree.getroot()

    ET.register_namespace("", "http://www.w3.org/2000/svg")

    # Extract viewBox
    viewBox = root.get("viewBox")
    if not viewBox:
        raise ValueError("SVG must have a viewBox to compute circle mask.")

    min_x, min_y, width, height = map(float, viewBox.split())

    # Slightly smaller circle to avoid clipping
    base_r = min(width, height) / 2
    r = base_r * 0.90   # <-- shrink circle a bit more

    cx = min_x + width / 2
    cy = min_y + height / 2

    # Ensure <defs> exists
    defs = root.find("{http://www.w3.org/2000/svg}defs")
    if defs is None:
        defs = ET.SubElement(root, "defs")

    # ---------------------------------------------------------
    # Smooth feather mask using Gaussian blur + gamma correction
    # ---------------------------------------------------------
    mask = ET.SubElement(defs, "mask", {"id": "circleFadeMask"})

    # Hard circle (will be blurred)
    hard_circle = ET.SubElement(
        mask,
        "circle",
        {
            "cx": str(cx),
            "cy": str(cy),
            "r": str(r),
            "fill": "white"
        }
    )

    # Feather filter with expanded region
    filt = ET.SubElement(
        defs,
        "filter",
        {
            "id": "featherFilter",
            "x": "-20%",
            "y": "-20%",
            "width": "140%",
            "height": "140%",
            "color-interpolation-filters": "sRGB"
        }
    )

    # Larger blur radius → smoother fade
    ET.SubElement(
        filt,
        "feGaussianBlur",
        {
            "in": "SourceGraphic",
            "stdDeviation": str(r * 0.20)  # smoother feather
        }
    )

    # Gamma correction → removes banding
    comp = ET.SubElement(filt, "feComponentTransfer")
    ET.SubElement(comp, "feFuncA", {
        "type": "gamma",
        "exponent": "1.8",   # smoother falloff curve
        "amplitude": "1"
    })

    # Apply filter to circle
    hard_circle.set("filter", "url(#featherFilter)")

    # ---------------------------------------------------------
    # Background rectangle filled with fade color
    # ---------------------------------------------------------
    fade_color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
    bg_rect = ET.Element(
        "rect",
        {
            "x": str(min_x),
            "y": str(min_y),
            "width": str(width),
            "height": str(height),
            "fill": fade_color
        }
    )

    # ---------------------------------------------------------
    # Wrap original content in masked group
    # ---------------------------------------------------------
    masked_group = ET.Element("g", {"mask": "url(#circleFadeMask)"})

    for child in list(root):
        if child.tag.endswith("defs"):
            continue
        root.remove(child)
        masked_group.append(child)

    root.append(bg_rect)
    root.append(masked_group)

    # Save output
    if output_path is None:
        output_path = input_path.replace(".svg", "_circle_fade.svg")

    tree.write(output_path)
    return output_path


def render_graph_slot(*, geom, payload, output_path):
    """
    Slot renderer that mirrors GraphSlide's graph rendering behavior.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    params = {
        "width": int(geom["width"]),
        "height": int(geom["height"]),
        "data_x": payload["data_x"],
        "data_y": payload["data_y"],
        "x_axis_title": payload.get("x_axis_title", ""),
        "y_axis_title": payload.get("y_axis_title", ""),
        "theme": payload.get("theme", "dark"),
    }

    # Mirror GraphSlide: merge graph_options if present
    params.update(payload.get("graph_options", {}))
    
    print('---')
    print(out_path)
    print(params)

    manim_graph.render_graph(
        graph_type=payload["graph_type"],
        params=params,
        output_path=str(out_path)
    )


SLOT_RENDERERS = {}

SLOT_RENDERERS["graph"] = render_graph_slot

def render_raw_video(geom, payload, output_path):
    clip = VideoFileClip(payload["path"])
    try:
        clip.write_videofile(output_path, codec="libx264", audio=False)
    finally:
        clip.close()

SLOT_RENDERERS["raw_video"] = render_raw_video


def normalize_color(c):
    if isinstance(c, list):
        return tuple(c)
    return c

def _block_align(block):
    align = block.get("align", "center")
    if align not in ("left", "center", "right"):
        raise ValueError(
            f"Unknown align {align!r}; expected 'left', 'center', or 'right'"
        )
    return align


def _align_x(align, safe_left, safe_right, w):
    if align == "left":
        return safe_left
    if align == "right":
        return safe_right - w
    return safe_left + (safe_right - safe_left - w) // 2

# Characters that never belong in user-facing text: C0 controls, DEL,
# zero-width / bidi marks, BOM.
_INVISIBLE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)

_SIMPLE_ESCAPES = {
    '"': '"', "'": "'", "\\": "\\", "/": "/",
    "n": " ", "t": " ", "r": " ",
}


_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\([\"'\\/ntr])")


def _unescape_once(s):
    def repl(m):
        if m.group(1) is not None:  # \uXXXX -> the actual character
            return chr(int(m.group(1), 16))
        return _SIMPLE_ESCAPES[m.group(2)]
    return _ESCAPE_RE.sub(repl, s)


def normalize_display_text(s):
    """Remove escape artifacts and invisible characters from display text.

    Collapses backslash escapes repeatedly, so double-encoded strings
    like \\\"Nude Awakening\\\" become "Nude Awakening". Drops control,
    zero-width, bidi, and BOM characters, then tidies whitespace.
    Non-strings pass through unchanged.
    """
    if not isinstance(s, str):
        return s
    prev = None
    for _ in range(3):  # enough for double/triple-encoded output
        s = _unescape_once(s)
        if s == prev:
            break
        prev = s
    s = _INVISIBLE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s


class SlideRenderer:
    
    def __init__(self, layout_spec, canvas_size, scale=1):
        self.spec = layout_spec
        # Deep-copy the blocks: normalizing text below must not mutate
        # the caller's layout_spec (it may be reused for another render).
        self.blocks = copy.deepcopy(layout_spec["blocks"])

        for b in self.blocks:
            if b.get('type') in ('text', 'text_and_background'):
                if b.get('text'):
                    b['text'] = normalize_display_text(b['text'])
            elif b.get('type') == 'rich_text':
                for sp in b.get('spans', []):
                    if sp.get('text'):
                        sp['text'] = normalize_display_text(sp['text'])
            elif b.get('type') == 'card':
                for ln in b.get('lines', []):
                    if ln.get('text'):
                        ln['text'] = normalize_display_text(ln['text'])


        # -----------------------------------
        # Logical canvas (unscaled)
        # canvas_size = (width, height or None)
        # -----------------------------------
        self.logical_canvas = canvas_size
        self.scale = scale

        w, h = canvas_size

        # Width must always be concrete
        if w is None:
            raise ValueError("SlideRenderer requires a concrete canvas width.")

        # Height may be None (measurement mode)
        if h is None:
            # Store width scaled, height None
            self.canvas_size = (int(w * scale), None)
        else:
            # Normal fixed-size mode
            self.canvas_size = (int(w * scale), int(h * scale))

        # -----------------------------
        # Font registry
        # -----------------------------
        self.fonts = layout_spec.get("fonts", {})
        self.default_font = self.fonts.get("courier")
        self.default_bold = self.fonts.get("courier_bold")

        # -----------------------------
        # Base layout settings
        # (these will be scaled by global g)
        # -----------------------------
        self.base_padding = layout_spec.get("padding", 100)
        self.base_max_width_factor = layout_spec.get("max_width_factor", 1)

        # Vertical centring (added 2026-11-24, timeline Batch D):
        # opt-in via layout_spec["vertical_center"]; default off,
        # so existing callers are unchanged. When on, the whole
        # flow is shifted down so the leftover space is split
        # evenly top and bottom instead of all sitting at the
        # bottom. Ignored when an anchor block is present (the
        # anchor already fixes absolute positions).
        self.vertical_center = bool(layout_spec.get("vertical_center", False))

        self.default_color = normalize_color(
            layout_spec.get("default_text_color", [255, 255, 255])
        )
        self.default_line_gap = layout_spec.get("default_line_gap", 10)


        # -----------------------------
        # Frame settings (also scaled by g)
        # -----------------------------
        frame = layout_spec.get("frame")
        if frame:
            self.base_frame = {
                "color": normalize_color(frame.get("color")),
                "thickness": frame.get("thickness", 8),
                "radius": frame.get("radius", 50),
                "inset": frame.get("inset", 40),
            }
        else:
            self.base_frame = None

        # -----------------------------
        # Global scale factor g
        # (starts at 1.0, shrinks until layout fits)
        # -----------------------------
        self.global_scale = 1.0

        # Maximum scale (opt-in via layout_spec["max_scale"];
        # default None = no cap, so existing callers are
        # unchanged). The timeline library sets 1.0: g was
        # built as a pressure valve for overflow (scale DOWN
        # when there is too much content), but the scale-up
        # inflates everything when there is little content
        # (a huge title, a wrapping header). Capping g at 1.0
        # makes it a pressure valve only — it never grows.
        self.max_scale = layout_spec.get("max_scale")

        # text minimum size clamp (E2)
        self.min_text_px = 1
        
    # ------------------------------------------------------------
    # Font loader
    # ------------------------------------------------------------
    def load_font(self, font_name, size):
        path = self.fonts.get(font_name)
        if path is None:
            if font_name == "courier_bold":
                path = self.default_bold
            else:
                path = self.default_font
        return ImageFont.truetype(path, size)
        
        
    # ------------------------------------------------------------
    # Apply global scale g to all layout parameters
    # ------------------------------------------------------------
    def scale_layout(self, g):
        # scaled padding
        padding = self.base_padding * g

        # scaled frame
        if self.base_frame:
            frame = {
                "color": self.base_frame["color"],
                "thickness": max(1, self.base_frame["thickness"] * g),
                "radius": self.base_frame["radius"] * g,
                "inset": self.base_frame["inset"] * g,
            }
        else:
            frame = None

        return padding, frame
    
    # ------------------------------------------------------------
    # Text wrapping
    # ------------------------------------------------------------
    def wrap_text(self, text, font, max_width, draw):
        words = text.split()
        lines = []
        current = ""

        for w in words:
            trial = (current + " " + w).strip()
            if draw.textlength(trial, font=font) <= max_width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = w

        if current:
            lines.append(current)

        return lines

    # ------------------------------------------------------------
    # Measure all blocks at scale g
    # ------------------------------------------------------------
    def measure_blocks(self, draw, g):
        measured = []

        # scaled padding + frame
        padding, frame = self.scale_layout(g)

        # ------------------------------------------------------------
        # SAFE AREA (width + height)
        # ------------------------------------------------------------
        safe_left = padding
        safe_right = self.canvas_size[0] - padding
        safe_top = padding
        safe_bottom = self.canvas_size[1] - padding

        if frame:
            inset = frame["inset"] + frame["thickness"]
            safe_left += inset
            safe_right -= inset
            safe_top += inset
            safe_bottom -= inset

        safe_width = max(1, safe_right - safe_left)
        safe_height = max(1, safe_bottom - safe_top)

        # ------------------------------------------------------------
        # MAX TEXT WIDTH (inside safe area)
        # ------------------------------------------------------------
        max_width = int(safe_width * self.base_max_width_factor)

        for idx, block in enumerate(self.blocks):
            btype = block["type"]

            # -----------------------------
            # TEXT
            # -----------------------------
            if btype == "text":
                base_size = block.get("size", 60)
                size = max(self.min_text_px, base_size * g)

                font_name = block.get("font", "courier")
                line_gap = block.get("line_gap", self.default_line_gap) * g

                font = self.load_font(font_name, int(max(1, size)))
                lines = self.wrap_text(block["text"], font, max_width, draw)
                max_line_width = max(
                    (draw.textlength(line, font=font) for line in lines),
                    default=0,
                )

                base_h = font.getbbox("Ag")[3] - font.getbbox("Ag")[1]
                line_h = base_h + line_gap
                total_h = len(lines) * line_h

                measured.append({
                    "align": _block_align(block),
                    "type": "text",
                    "index": idx,
                    "lines": lines,
                    "font": font,
                    "line_h": line_h,
                    "height": total_h,
                    "max_line_width": max_line_width,
                    "color": normalize_color(block.get("color", self.default_color)),
                    "gap_after": block.get("gap_after", 20) * g,
                    "animate": block.get("animate")
                })
            elif btype == "text_and_background":
                base_size = block.get("size", 60)
                size = max(self.min_text_px, base_size * g)

                font_name = block.get("font", "courier")
                font = self.load_font(font_name, int(size))

                # wrap text
                lines = self.wrap_text(block["text"], font, max_width, draw)

                # measure text height
                base_h = font.getbbox("Ag")[3] - font.getbbox("Ag")[1]
                line_gap = block.get("line_gap", self.default_line_gap) * g
                line_h = base_h + line_gap
                text_height = len(lines) * line_h

                # background padding (scaled)
                pad_top = block.get("padding_top", 40) * g
                pad_bottom = block.get("padding_bottom", 40) * g

                total_height = pad_top + text_height + pad_bottom

                measured.append({
                    "type": "text_and_background",
                    "lines": lines,
                    "font": font,
                    "line_h": line_h,
                    "height": total_height,
                    "bg_color": normalize_color(block.get("bg_color", [0,0,0])),
                    "pad_top": pad_top,
                    "pad_bottom": pad_bottom,
                    "color": normalize_color(block.get("color", self.default_color)),
                    "gap_after": block.get("gap_after", 20) * g
                })

            # -----------------------------
            # CARD (added 2026-11-24, timeline Option B)
            # -----------------------------
            # One distinct surface: a rounded rectangle, inset
            # from the canvas edges by margin_x, holding several
            # text lines (each its own font/size/color) with
            # padding inside. Unlike stacked text_and_background
            # blocks this is a single rect, so there are no seams
            # and the corners are rounded once, on the card.
            elif btype == "card":
                margin_x = block.get("margin_x", 0) * g
                radius = block.get("radius", 0) * g
                pad = block.get("padding", 40) * g
                pad_top = block.get("padding_top", block.get("padding", 40)) * g
                pad_bottom = block.get("padding_bottom", block.get("padding", 40)) * g
                # Text width is the card's inner width: canvas
                # minus the margins on both sides, minus padding.
                inner_w = max(1, self.canvas_size[0] - 2 * margin_x - 2 * pad)

                card_lines = []
                max_line_width = 0
                for ln in block.get("lines", []):
                    size = max(self.min_text_px, ln.get("size", 60) * g)
                    font = self.load_font(ln.get("font", "courier"), int(size))
                    wrapped = self.wrap_text(ln["text"], font, int(inner_w), draw)
                    max_line_width = max(
                        max_line_width,
                        max((draw.textlength(wl, font=font) for wl in wrapped),
                            default=0),
                    )
                    base_h = font.getbbox("Ag")[3] - font.getbbox("Ag")[1]
                    line_gap = ln.get("line_gap", self.default_line_gap) * g
                    card_lines.append({
                        "lines": wrapped,
                        "font": font,
                        "line_h": base_h + line_gap,
                        "color": normalize_color(
                            ln.get("color", self.default_color)),
                        # Gap after this line inside the card; the
                        # last line's gap is not counted in the
                        # height (it is dead space after the card's
                        # content, same lesson as Batch D).
                        "gap_after": ln.get("gap_after", 0) * g,
                    })

                text_h = sum(len(cl["lines"]) * cl["line_h"]
                             for cl in card_lines)
                gaps_h = sum(cl["gap_after"] for cl in card_lines[:-1])
                total_height = pad_top + text_h + gaps_h + pad_bottom

                # Polish / depth knobs (added 2026-11-24, timeline
                # Batch G). All optional; absent means the flat card
                # as before. border_width, shadow offsets and blur
                # are distances, so they scale with g; alpha and
                # colours do not.
                shadow_offset = block.get("shadow_offset", [0, 0])
                measured.append({
                    "type": "card",
                    "lines": card_lines,
                    "height": total_height,
                    "max_line_width": max_line_width,
                    "bg_color": normalize_color(block.get("bg_color", [0, 0, 0])),
                    "margin_x": margin_x,
                    "radius": radius,
                    "pad_top": pad_top,
                    "pad_bottom": pad_bottom,
                    "pad_x": pad,
                    "inner_w": inner_w,
                    "gap_after": block.get("gap_after", 20) * g,
                    "border_color": (normalize_color(block["border_color"])
                                     if block.get("border_color") else None),
                    "border_width": max(0, block.get("border_width", 0)) * g,
                    "shadow_ox": shadow_offset[0] * g,
                    "shadow_oy": shadow_offset[1] * g,
                    "shadow_blur": max(0, block.get("shadow_blur", 0)) * g,
                    "shadow_alpha": max(0, min(255, int(block.get("shadow_alpha", 0)))),
                    "shadow_color": normalize_color(block.get("shadow_color", [0, 0, 0])),
                    "gradient_top": (normalize_color(block["gradient_top"])
                                     if block.get("gradient_top") else None),
                    # Translucent fill (2026-11-24, polish tuning):
                    # 255 is the solid card as before; lower lets
                    # the background show through the blue, which
                    # mutes it. An opacity, not a distance, so it
                    # does not scale with g.
                    "fill_alpha": max(0, min(255, int(block.get("fill_alpha", 255)))),
                    # Text alignment inside the card (2026-11-24):
                    # "left" / "center" / "right", default "center"
                    # (the card as built so far). Validated by
                    # _block_align, like the other text blocks.
                    "align": _block_align(block),
                })

            # -----------------------------
            # RICH TEXT
            # -----------------------------
            # ------------------------------------------------------------
            # RICH TEXT BLOCK (with wrapping)
            # ------------------------------------------------------------
            elif btype == "rich_text":
                spans = block["spans"]
                
                lines = []
                current_line = []
                current_width = 0
                max_ascent = 0
                max_descent = 0

                def push_line():
                    if current_line:
                        line_height = max_ascent + max_descent
                        lines.append({
                            "spans": current_line.copy(),
                            "width": current_width,
                            "height": line_height,
                        })

                for sp in spans:
                    size = max(self.min_text_px, sp["size"] * g)
                    font = self.load_font(sp["font"], int(size))

                    words = sp["text"].split(" ")
                    for i, word in enumerate(words):
                        token = word + (" " if i < len(words) - 1 else "")
                        w = draw.textlength(token, font=font)

                        if current_line and (current_width + w > max_width):
                            push_line()
                            current_line = []
                            current_width = 0
                            max_ascent = 0
                            max_descent = 0

                        current_line.append({
                            "text": token,
                            "font": font,
                            "width": w,
                            "height": font.getbbox(token)[3] - font.getbbox(token)[1],
                            "color": sp.get("color", [255,255,255]),
                            "ascent": font.getmetrics()[0],
                            "descent": font.getmetrics()[1],
                        })

                        current_width += w
                        max_ascent = max(max_ascent, font.getmetrics()[0])
                        max_descent = max(max_descent, font.getmetrics()[1])


                push_line()

                total_height = sum(line["height"] for line in lines)
                max_line_width = max((line["width"] for line in lines), default=0)

                measured.append({
                    "align": _block_align(block),
                    "type": "rich_text",
                    "lines": lines,
                    "width": max_line_width,
                    "height": total_height,
                    "gap_after": block.get("gap_after", 20) * g,
                    "animate": block.get("animate")
                })



            # -----------------------------
            # SVG
            # -----------------------------
            elif btype == "svg":
                scale = block.get("scale", 0.1) * g
                target_w = max(1, int(self.canvas_size[0] * scale))
                target_h = target_w
                # Non-square SVG (added 2026-11-24, timeline spine):
                # a block may carry explicit "width" and "height"
                # (logical px, scaled by g like other dimensions),
                # or an "aspect" (height / width). Without either,
                # behaviour is unchanged: a square sized by scale.
                if "width" in block and "height" in block:
                    target_w = max(1, int(block["width"] * g))
                    target_h = max(1, int(block["height"] * g))
                elif "aspect" in block:
                    target_h = max(1, int(target_w * float(block["aspect"])))
                # Cap (added 2026-11-24, timeline spine): an SVG must
                # never grow wider than the canvas, however far the
                # global scale-up goes. Without this, a full-width
                # SVG is drawn centred at x=(W-width)//2 < 0 and
                # cropped at both sides — the spine's edge nodes
                # and labels vanish ("Cert granted" -> "granted").
                # Height scales proportionally, so the aspect holds.
                max_w = self.canvas_size[0]
                if target_w > max_w:
                    target_h = max(1, int(target_h * max_w / target_w))
                    target_w = max_w

                measured.append({
                    "type": "svg",
                    "index": idx,
                    "path": block["path"],
                    "width": target_w,
                    "height": target_h,
                    "gap_after": block.get("gap_after", 20) * g,
                    "animate": block.get("animate")
                })


            # -----------------------------
            # DIVIDER
            # -----------------------------
            elif btype == "divider":
                thickness = max(1, block.get("thickness", 4) * g)

                measured.append({
                    "type": "divider",
                    "index": idx,
                    "width_factor": block.get("width_factor", 0.7),
                    "thickness": thickness,
                    "height": thickness,
                    "color": normalize_color(block.get("color", self.default_color)),
                    "gap_after": block.get("gap_after", 20) * g
                })

            # -----------------------------
            # SPACER
            # -----------------------------
            elif btype == "spacer":
                measured.append({
                    "type": "spacer",
                    "index": idx,
                    "height": block.get("height", 40) * g,
                    "gap_after": 0
                })

            # -----------------------------
            # SLOT
            # -----------------------------
            elif btype == "slot":
                height = block.get("height", 400) * g
                measured.append({
                    "type": "slot",
                    "index": idx,
                    "slot_name": block["slot_name"],
                    "height": height,
                    "gap_after": block.get("gap_after", 20) * g
                })

            # -----------------------------
            # ANCHOR
            # -----------------------------
            # Zero-height marker: the next block starts at this
            # absolute y (canvas pixels), instead of continuing the
            # vertical flow. Give "y" in pixels, or "y_fraction"
            # (0-1) as a fraction of the canvas height. The anchor
            # itself draws nothing. Anchors are in final canvas
            # coordinates — they are NOT scaled by g — so a layout
            # that uses them should size its blocks to fit at g=1
            # (see global_scale_pass, which skips the scale-up when
            # anchors are present).
            elif btype == "anchor":
                if "y" in block:
                    anchor_y = int(block["y"])
                elif "y_fraction" in block:
                    anchor_y = int(float(block["y_fraction"]) * self.canvas_size[1])
                else:
                    raise ValueError(
                        "anchor block needs 'y' (pixels) or "
                        "'y_fraction' (0-1)"
                    )
                measured.append({
                    "type": "anchor",
                    "index": idx,
                    "height": 0,
                    "gap_after": 0,
                    "anchor_y": anchor_y,
                })

            # Fail loud (added 2026-11-24): an unknown block type
            # used to fall through every branch and be silently
            # dropped — no error, no block. That cost a round trip
            # when the timeline card block ran against a stale
            # slides.py that had no "card" branch: the card simply
            # never appeared. A typo'd or newer-than-slides type
            # must raise here instead of vanishing.
            else:
                raise ValueError(
                    f"SlideRenderer: unknown block type {btype!r} "
                    f"(block index {idx})"
                )

        return measured, padding, frame, safe_height, safe_left, safe_right

    # ------------------------------------------------------------
    # Compute total vertical height of measured blocks
    # ------------------------------------------------------------
    def compute_total_height(self, measured):
        return sum(m["height"] + m.get("gap_after", 0) for m in measured)

    # ------------------------------------------------------------
    # Global scaling loop (U1): scale UP first, then DOWN if needed
    # with width constraints for text and rich_text
    # ------------------------------------------------------------
    def global_scale_pass(self, draw):
        

        # --- helper: compute max line width across all blocks ---
        def compute_max_line_width(measured_blocks):
            max_w = 0
            for m in measured_blocks:
                t = m["type"]
                if t == "text":
                    max_w = max(max_w, m.get("max_line_width", 0))
                elif t == "rich_text":
                    for line in m["lines"]:
                        max_w = max(max_w, line["width"])
                elif t == "card":
                    # The card's lines wrap at its narrower inner
                    # width, so the scale-up must respect them or
                    # the text can overflow the card.
                    max_w = max(max_w, m.get("max_line_width", 0))
            return max_w

        # --- 1) Measure at g = 1.0 ---
        
        g = 1.0
        measured, padding, frame, safe_height, safe_left, safe_right = self.measure_blocks(draw, g)
        drawable_height = safe_height

        total_h = self.compute_total_height(measured)

        # ------------------------------------------------------------
        # SAFE AREA WIDTH (must match measure_blocks + draw_blocks)
        # ------------------------------------------------------------

        safe_width = safe_right - safe_left
        raw_max_width = int(safe_width * self.base_max_width_factor)

        max_line_width = compute_max_line_width(measured)

        # --- 2) Scale UP until ~95% height fill, but only if width is safe ---
        # Anchored layouts position blocks absolutely, so scaling up
        # would move them off their anchors — skip the scale-up when
        # any anchor block is present (g stays 1.0). The scale-down
        # in step 3 still applies as an overflow safety net.
        target_fill = 0.95 * drawable_height
        has_anchor = any(m["type"] == "anchor" for m in measured)

        if not has_anchor and total_h < target_fill and max_line_width <= raw_max_width:
            for _ in range(200):  # safety cap
                g *= 1.05  # scale UP
                # Cap g at max_scale when set (the timeline
                # library sets 1.0): g is a pressure valve
                # for overflow, not a way to inflate a short
                # layout. Clamp and stop once the cap is hit.
                if self.max_scale is not None and g > self.max_scale:
                    g = self.max_scale
                measured, padding, frame, safe_height, safe_left, safe_right = self.measure_blocks(draw, g)
                total_h = self.compute_total_height(measured)
                max_line_width = compute_max_line_width(measured)
                # Thresholds move with g: padding scales with g, so
                # the safe area (and the height/width limits) grow
                # as g shrinks. Recompute them from the current
                # measurement, or the width check chases a fixed
                # number while the text re-wraps to fill it.
                drawable_height = safe_height
                target_fill = 0.95 * drawable_height
                raw_max_width = int((safe_right - safe_left) * self.base_max_width_factor)

                # stop if height target reached OR width exceeded
                if total_h >= target_fill or max_line_width > raw_max_width:
                    break
                # stop once the cap is hit (g is clamped above,
                # so this fires on the iteration that reaches it)
                if self.max_scale is not None and g >= self.max_scale:
                    break

        # --- 3) If height OR width overflow, scale DOWN ---
        if total_h > drawable_height or max_line_width > raw_max_width:
            for _ in range(200):
                g *= 0.95  # scale DOWN
                measured, padding, frame, safe_height, safe_left, safe_right = self.measure_blocks(draw, g)
                total_h = self.compute_total_height(measured)
                max_line_width = compute_max_line_width(measured)
                drawable_height = safe_height
                raw_max_width = int((safe_right - safe_left) * self.base_max_width_factor)

                # stop when BOTH height and width fit
                if total_h <= drawable_height and max_line_width <= raw_max_width:
                    break

        # --- 4) Save final scale ---
        self.global_scale = g
        return measured, padding, frame

    # ------------------------------------------------------------
    # Compute vertical positions for measured blocks
    # ------------------------------------------------------------
    def compute_positions(self, measured, padding, frame):
        safe_top = padding
        safe_bottom = self.canvas_size[1] - padding

        if frame:
            safe_top += frame["inset"] + frame["thickness"]
            safe_bottom -= frame["inset"] + frame["thickness"]

        drawable_height = max(1, safe_bottom - safe_top)

        total_h = self.compute_total_height(measured)

        # If content still exceeds drawable height (rare with D2/E2),
        # compress gaps proportionally.
        if total_h > drawable_height:
            overflow = total_h - drawable_height
            gap_blocks = [m for m in measured if m.get("gap_after", 0) > 0]
            total_gaps = sum(m.get("gap_after", 0) for m in gap_blocks)

            if total_gaps > 0:
                for m in gap_blocks:
                    g = m["gap_after"]
                    shrink = overflow * (g / total_gaps)
                    m["gap_after"] = max(0, g - shrink)

            total_h = self.compute_total_height(measured)

        # Now compute positions. With vertical_center, start the
        # flow lower so the leftover space is split evenly top
        # and bottom; otherwise it all sits at the bottom.
        # Skipped when an anchor block is present.
        # The shift uses the visual height — total_h minus the
        # trailing gap_after of the last block, which is dead
        # space after the content, not content. Counting it
        # would leave the content visibly high with a bigger
        # gap at the bottom than at the top.
        y = safe_top
        visual_h = total_h
        if measured:
            visual_h = total_h - measured[-1].get("gap_after", 0)
        if (getattr(self, "vertical_center", False)
                and visual_h < drawable_height
                and not any(m["type"] == "anchor" for m in measured)):
            y = safe_top + (drawable_height - visual_h) / 2
        positions = []
        for m in measured:
            # An anchor resets the flow: the next block starts at
            # the anchor's absolute y instead of continuing below
            # the previous block. The anchor itself takes no space.
            if m["type"] == "anchor":
                y = m["anchor_y"]
                positions.append(y)
                continue
            positions.append(y)
            y += m["height"] + m.get("gap_after", 0)

        return positions

    # ------------------------------------------------------------
    # Draw all blocks at their computed positions
    # ------------------------------------------------------------
    def draw_blocks(self, draw, img, measured, positions, padding, frame):
        W, H = self.canvas_size
        self.slot_geometries = {}

        for m, y in zip(measured, positions):
            btype = m["type"]

            # -----------------------------
            # TEXT
            # -----------------------------
            if btype == "text":
                safe_left = padding
                safe_right = W - padding
                if frame:
                    safe_left += frame["inset"] + frame["thickness"]
                    safe_right -= frame["inset"] + frame["thickness"]

                safe_width = safe_right - safe_left

                for line in m["lines"]:
                    w = draw.textlength(line, font=m["font"])
                    x = _align_x(m["align"], safe_left, safe_right, w)
                    draw.text((x, y), line, font=m["font"], fill=m["color"])
                    y += m["line_h"]

            elif btype == "text_and_background":
                x1 = 0
                x2 = W

                draw.rectangle(
                    [x1, y, x2, y + m["height"]],
                    fill=m["bg_color"]
                )

                safe_width = x2 - x1
                ty = y + m["pad_top"]

                for line in m["lines"]:
                    w = draw.textlength(line, font=m["font"])
                    tx = x1 + (safe_width - w) // 2
                    draw.text((tx, ty), line, font=m["font"], fill=m["color"])
                    ty += m["line_h"]

            # -----------------------------
            # CARD (added 2026-11-24, timeline Option B)
            # -----------------------------
            elif btype == "card":
                x1 = m["margin_x"]
                x2 = W - m["margin_x"]
                # Radius can't exceed half the card's smaller side;
                # PIL clamps it, but cap explicitly so the shape is
                # predictable at any scale.
                radius = min(m["radius"], (x2 - x1) / 2, m["height"] / 2)
                card_w = max(1, int(x2 - x1))
                card_h = max(1, int(m["height"]))

                # Shadow first, under the card: an offset dark
                # rounded rect on its own layer, blurred, then
                # composited onto the image. Blur is what makes it
                # a soft shadow rather than a hard offset shape.
                # (Polish, Batch G.)
                if m.get("shadow_alpha", 0) > 0:
                    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    ImageDraw.Draw(layer).rounded_rectangle(
                        [x1 + m["shadow_ox"], y + m["shadow_oy"],
                         x2 + m["shadow_ox"], y + m["height"] + m["shadow_oy"]],
                        radius=radius,
                        fill=(*m["shadow_color"][:3], m["shadow_alpha"]))
                    if m["shadow_blur"] > 0:
                        layer = layer.filter(
                            ImageFilter.GaussianBlur(radius=m["shadow_blur"]))
                    # Composite, don't paste: pasting the layer with
                    # itself as the mask applies its alpha twice
                    # (once as the mask, once as the source alpha)
                    # and the shadow comes out far fainter than the
                    # alpha says. alpha_composite is exact on RGBA;
                    # the RGB render path has no alpha channel, so
                    # paste there darkens by the mask, which is the
                    # same visual result.
                    if img.mode == "RGBA":
                        img.alpha_composite(layer)
                    else:
                        img.paste(layer, (0, 0), layer)

                # Fill: a vertical gradient (gradient_top -> bg),
                # masked to the rounded rect, or the flat bg colour
                # when no gradient_top is set. (Polish, Batch G.)
                if m.get("gradient_top"):
                    top = tuple(m["gradient_top"][:3])
                    bot = tuple(m["bg_color"][:3])
                    grad = Image.new("RGBA", (1, 256))
                    grad.putdata([
                        tuple(int(top[c] + (bot[c] - top[c]) * i / 255)
                              for c in range(3)) + (255,)
                        for i in range(256)])
                    grad = grad.resize((card_w, card_h))
                    # Translucent fill: a constant alpha over the
                    # whole gradient. The mask paste below blends
                    # the alpha band too, so the card shows the
                    # background through the blue.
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
                    draw.rounded_rectangle(
                        [x1, y, x2, y + m["height"]],
                        radius=radius,
                        fill=fill
                    )

                # Border: a thin outline in a slightly different
                # colour. (Polish, Batch G.)
                if m.get("border_color") and m.get("border_width", 0) > 0:
                    draw.rounded_rectangle(
                        [x1, y, x2, y + m["height"]],
                        radius=radius,
                        outline=m["border_color"],
                        width=int(max(1, m["border_width"])))

                ty = y + m["pad_top"]
                for cl in m["lines"]:
                    for line in cl["lines"]:
                        w = draw.textlength(line, font=cl["font"])
                        tx = _align_x(m["align"], x1 + m["pad_x"],
                                      x2 - m["pad_x"], w)
                        draw.text((tx, ty), line, font=cl["font"],
                                  fill=cl["color"])
                        ty += cl["line_h"]
                    ty += cl["gap_after"]

            # -----------------------------
            # RICH TEXT (wrapped)
            # -----------------------------
            elif btype == "rich_text":
                for line in m["lines"]:
                    safe_left = padding
                    safe_right = W - padding
                    if frame:
                        safe_left += frame["inset"] + frame["thickness"]
                        safe_right -= frame["inset"] + frame["thickness"]

                    safe_width = safe_right - safe_left
                    x = _align_x(m["align"], safe_left, safe_right, line["width"])

                    for sp in line["spans"]:
                        draw.text(
                            (x, y),
                            sp["text"],
                            font=sp["font"],
                            fill=tuple(sp["color"])
                        )
                        x += sp["width"]

                    y += line["height"]

            # -----------------------------
            # SVG
            # -----------------------------
            elif btype == "svg":
                print("\n[DEBUG] SVG block:")
                print("  path:", m["path"])
                print("  requested width:", m["width"])
                print("  requested height:", m["height"])
                print("  scale:", m.get("scale"))

                # If animated → DO NOT draw into PNG
                if m.get("animate"):
                    x = max(0, (W - m["width"]) // 2)
                    print("  computed x:", x)
                    print("  computed y:", int(y))

                    self.slot_geometries[f"svg_{m['index']}"] = {
                        "type": "svg",
                        "x": x,
                        "y": int(y),
                        "width": m["width"],
                        "height": m["height"],
                        "path": m["path"],
                        "animate": m.get("animate"),
                    }

                    continue

                # Otherwise → STATIC SVG → draw normally
                png_bytes = cairosvg.svg2png(
                    url=m["path"],
                    output_width=m["width"],
                    output_height=m["height"]
                )
                svg_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

                x = (W - m["width"]) // 2
                # Composite, don't paste: pasting the layer with
                # itself as the mask applies its alpha twice (once
                # in the RGB blend, once in the alpha blend), so a
                # 0.5-opacity SVG element came out at ~0.1 over
                # the background. Same double-alpha bug as the
                # card shadow (Batch G). alpha_composite is exact
                # on RGBA; paste is kept for the RGB render() path.
                if img.mode == "RGBA":
                    img.alpha_composite(svg_img, (x, int(y)))
                else:
                    img.paste(svg_img, (x, int(y)), svg_img)




            # -----------------------------
            # DIVIDER
            # -----------------------------
            elif btype == "divider":
                line_w = int(W * m["width_factor"])
                x1 = (W - line_w) // 2
                x2 = x1 + line_w
                draw.line((x1, y, x2, y), fill=m["color"], width=int(m["thickness"]))

            # -----------------------------
            # SPACER
            # -----------------------------
            elif btype == "spacer":
                pass

            # -----------------------------
            # ANCHOR
            # -----------------------------
            # Zero-height marker — it only repositions the flow in
            # compute_positions and draws nothing.
            elif btype == "anchor":
                pass

            # -----------------------------
            # SLOT
            # -----------------------------
            elif btype == "slot":
                content_width = W - 2 * padding
                x = padding

                self.slot_geometries[m["slot_name"]] = {
                    "x": x,
                    "y": y,
                    "width": content_width,
                    "height": m["height"],
                }

            # Fail loud (added 2026-11-24): same rule as
            # measure_blocks — an unknown measured type must raise
            # instead of being silently skipped. Measured blocks
            # normally come from measure_blocks, which already
            # raises, so this is belt-and-braces for anything that
            # calls draw_blocks directly.
            else:
                raise ValueError(
                    f"SlideRenderer: unknown block type {btype!r} in draw"
                )

    # ------------------------------------------------------------
    # Main render entry point
    # ------------------------------------------------------------
    def _build_background(self):
        """The background layer only: solid background color with the
        optional background image blended over it. Returns an RGBA
        image (no foreground). Used by render() and render_layers().

        If the layout spec has a "background_split" dict, draw a
        two-tone background instead: {"top_color": (r, g, b),
        "bottom_color": (r, g, b), "split": 0.5} fills the canvas
        from the top to split * height with top_color and the rest
        with bottom_color. The solid color and background image are
        skipped in that case."""

        # ------------------------------------------------------------
        # Two-tone split background (e.g. a party-color top field
        # over a navy bottom field). Takes precedence over the solid
        # color / background image below.
        # ------------------------------------------------------------
        split = self.spec.get("background_split")

        if split:
            top = normalize_color(split.get("top_color", [0, 0, 0]))
            bottom = normalize_color(split.get("bottom_color", [0, 0, 0]))
            frac = float(split.get("split", 0.5))
            if not (0.0 < frac < 1.0):
                raise ValueError(
                    f"background_split split must be between 0 and 1, "
                    f"got {frac}"
                )

            top_rgba = (*top, 255) if len(top) == 3 else top
            bottom_rgba = (*bottom, 255) if len(bottom) == 3 else bottom

            img = Image.new("RGBA", self.canvas_size, bottom_rgba)
            split_y = int(self.canvas_size[1] * frac)
            draw = ImageDraw.Draw(img)
            draw.rectangle(
                [0, 0, self.canvas_size[0], split_y],
                fill=top_rgba,
            )
            return img

        # ------------------------------------------------------------
        # Start with solid background color
        # ------------------------------------------------------------
        bg = normalize_color(
            self.spec.get("background_color", [0, 0, 0])
        )

        if len(bg) == 3:
            bg_rgba = (*bg, 255)
        elif len(bg) == 4:
            bg_rgba = bg
        else:
            raise ValueError(
                f"background_color must have 3 or 4 channels, got {bg}"
            )

        img = Image.new(
            "RGBA",
            self.canvas_size,
            bg_rgba,
        )


        # ------------------------------------------------------------
        # Optional background image
        # (supports transparency)
        # ------------------------------------------------------------
        bg_image_path = self.spec.get("background_image")

        if bg_image_path:

            bg_img = Image.open(bg_image_path).convert("RGBA")

            bg_img = ImageOps.fit(
                bg_img,
                self.canvas_size,
                method=Image.Resampling.LANCZOS,
            )

            blend_weight = self.spec.get(
                "background_image_blend_weight",
                0.6,
            )

            if not (0.0 <= blend_weight <= 1.0):
                raise ValueError(
                    f"background_image_blend_weight must be between 0 and 1, "
                    f"got {blend_weight}"
                )

            if blend_weight < 1.0:

                r, g, b, a = bg_img.split()

                a = a.point(
                    lambda p: int(p * blend_weight)
                )

                bg_img.putalpha(a)

            img = Image.alpha_composite(
                img,
                bg_img,
            )

        return img

    def _draw_foreground(self, img):
        """Draw the frame and blocks onto img. img may be RGB (the
        normal render) or RGBA transparent (a foreground layer).
        Sets self.slot_geometries (via draw_blocks), same as before."""
        draw = ImageDraw.Draw(img)

        # global scaling pass
        measured, padding, frame = self.global_scale_pass(draw)

        # compute positions
        positions = self.compute_positions(measured, padding, frame)

        # draw frame
        if frame:

            inset = frame["inset"]
            thickness = frame["thickness"]
            radius = frame["radius"]
            color = frame["color"]

            x1 = inset
            y1 = inset
            x2 = self.canvas_size[0] - inset
            y2 = self.canvas_size[1] - inset

            draw.rounded_rectangle(
                [x1, y1, x2, y2],
                radius=radius,
                outline=color,
                width=int(thickness)
            )

        # draw blocks
        self.draw_blocks(draw, img, measured, positions, padding, frame)

    def render(self, output_path=None):
        # Background, then foreground on top — same output as before.
        img = self._build_background()

        # Continue rendering in RGB as before
        img = img.convert("RGB")
        self._draw_foreground(img)

        # save if requested
        if output_path:
            img.save(output_path)

        return img

    def render_layers(self):
        """Return (background, foreground) as separate images, so the
        background can be animated independently (Ken Burns) and the
        foreground composited on top. background is the background
        color + image as an RGB image; foreground is the frame +
        blocks as an RGBA image with transparency. Sets
        self.slot_geometries, same as render()."""
        bg = self._build_background().convert("RGB")
        fg = Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))
        self._draw_foreground(fg)
        return bg, fg

    def render_layers_with_slots(self, output_bg_path=None, output_fg_path=None):
        """Like render_with_slots, but for layers: renders the
        background and foreground separately (saving each if a path
        is given) and returns (bg_img, fg_img, slot_geometries)."""
        bg, fg = self.render_layers()
        if output_bg_path:
            bg.save(output_bg_path)
        if output_fg_path:
            fg.save(output_fg_path)
        return bg, fg, getattr(self, "slot_geometries", {})

    # ------------------------------------------------------------
    # Render + return slot geometries
    # ------------------------------------------------------------
    def render_with_slots(self, output_path=None):
        img = self.render(output_path=output_path)
        return img, getattr(self, "slot_geometries", {})




def composite_slide_with_slots(
    *,
    static_png,
    slot_videos,        # dict: slot_name → video_path
    slot_geometries,    # dict: slot_name → {x, y, width, height}
    output_path
):
    """
    Composites the static PNG with one or more slot videos using MoviePy.
    Each slot video is resized and positioned according to its geometry.
    """
    if not slot_videos:
        raise ValueError(
            "composite_slide_with_slots: no slot videos to composite"
        )

    # Load the first slot to get duration + fps
    first_video_path = next(iter(slot_videos.values()))
    first_clip = VideoFileClip(first_video_path)
    duration = first_clip.duration
    fps = first_clip.fps

    # Background static image
    background = (
        ImageClip(static_png)
        .set_duration(duration)
        .set_fps(fps)
    )

    layers = [background]

    # Add each slot video
    for slot_name, video_path in slot_videos.items():
        geom = slot_geometries[slot_name]

        clip = (
            VideoFileClip(video_path)
            .resize((geom["width"], geom["height"]))
            .set_position((geom["x"], geom["y"]))
        )

        layers.append(clip)

    # Composite all layers
    final = CompositeVideoClip(layers)

    # Export
    final.write_videofile(
        output_path,
        codec="libx264",
        fps=fps,
        audio=False,
        preset="veryslow",
        bitrate="20M",
        ffmpeg_params=[
            "-crf", "8",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-level", "4.2",
        ],
    )



class DynamicSlide:
    """
    A general-purpose slide that:
    - renders a static PNG via SlideRenderer
    - extracts slot geometries
    - renders dynamic content for each slot via SLOT_RENDERERS
    - composites static + dynamic
    - optionally upscales the final output
    """

    def __init__(
        self,
        *,
        layout_spec: dict,
        slot_payloads: dict,   # slot_name → payload dict
        output_dir: str,
        scale: int = 3,
        upscale: int = 2,
        slide_index: int = 1
    ):
        self.layout_spec = layout_spec
        self.slot_payloads = slot_payloads
        self.output_dir = Path(output_dir)
        self.scale = scale
        self.upscale = upscale
        self.slide_index = slide_index

        # Paths (filled in by _prepare_paths)
        self.fpath_image = None
        self.fpath_composite = None
        self.fpath_final = None
        self.slot_video_paths = {}
        self.slot_geometries = {}

    # ------------------------------------------------------------
    # Path preparation
    # ------------------------------------------------------------
    def _prepare_paths(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.slide_index}"

        self.fpath_image = self.output_dir / f"{prefix}_static.png"
        self.fpath_composite = self.output_dir / f"{prefix}_composite.mp4"
        self.fpath_final = self.output_dir / f"{prefix}_final.mp4"

    # ------------------------------------------------------------
    # Static slide rendering
    # ------------------------------------------------------------
    def _render_static(self):
        
        canvas_size = (
            self.layout_spec.get("canvas_width", 1080),
            self.layout_spec.get("canvas_height", 1920)
        )

        # inject scale into the spec so SlideRenderer sees it
        spec = {**self.layout_spec, "scale": self.scale}

        renderer = SlideRenderer(spec, canvas_size=canvas_size, scale = self.scale)
        img, slot_geometries = renderer.render_with_slots(
            output_path=str(self.fpath_image)
        )

        self.slot_geometries = slot_geometries


    # ------------------------------------------------------------
    # Render each slot’s dynamic content
    # ------------------------------------------------------------
    def _render_slots(self):
        
        for slot_name, payload in self.slot_payloads.items():
            slot_type = payload["type"]
            slot_renderer = SLOT_RENDERERS[slot_type]

            if slot_name not in self.slot_geometries:
                raise ValueError(
                    f"DynamicSlide: no geometry for slot {slot_name!r} — "
                    "the layout has no slot block with that name"
                )
            geom = self.slot_geometries[slot_name]
            video_name = f"{self.slide_index}_{slot_name}.mp4"
            
            video_path = self.output_dir / f"{video_name}"
            
            slot_renderer(
                geom=geom,
                payload=payload,
                output_path=str(video_path)
            )

            self.slot_video_paths[slot_name] = str(video_path)

    # ------------------------------------------------------------
    # Composite static + dynamic
    # ------------------------------------------------------------
    def _composite(self):
        
        composite_slide_with_slots(
            static_png=str(self.fpath_image),
            slot_videos=self.slot_video_paths,
            slot_geometries=self.slot_geometries,
            output_path=str(self.fpath_composite)
        )

    # ------------------------------------------------------------
    # Upscale final output
    # ------------------------------------------------------------
    def _upscale(self):
        if self.upscale > 1:
            upscale_video(
                str(self.fpath_composite),
                str(self.fpath_final),
                scale_factor=self.upscale
            )
        else:
            self.fpath_final = self.fpath_composite

    # ------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------
    def render(self):
        self._prepare_paths()
        self._render_static()
        self._render_slots()
        self._composite()
        self._upscale()
        return str(self.fpath_final)



class ScrollSlide:
    """
    A behavior class that uses SlideRenderer to create a tall slide
    and then animates it vertically over time.
    """

    def __init__(
        self,
        layout_spec,
        canvas_size,
        scale=1.0,
    ):
        self.layout_spec = layout_spec
        
        self.canvas_size = (
            int(canvas_size[0] * scale),
            int(canvas_size[1] * scale)
        )
        self.scale = scale
        
        canvas_height = measure_slide_height(
            layout_spec, 
            self.canvas_size[0], 
            scale=1.0
        )

        self.renderer = SlideRenderer(
            layout_spec=layout_spec,
            canvas_size=(self.canvas_size[0], canvas_height),
            scale=scale,
        )

    @staticmethod
    def build_transcript_blocks(
        segments,
        speaker_font="bold",
        speaker_size=50,
        speaker_color=[255, 255, 0],
        content_font="regular",
        content_size=50,
        content_color=[255, 255, 255],
        gap_after=20,
    ):
        blocks = []

        for seg in segments:
            blocks.append({
                "type": "rich_text",
                "spans": [
                    {
                        "text": seg["speaker"],
                        "font": speaker_font,
                        "size": speaker_size,
                        "color": speaker_color,
                    },
                    {
                        "text": seg["content"],
                        "font": content_font,
                        "size": content_size,
                        "color": content_color,
                    }
                ],
                "gap_after": gap_after,
                "align":'left'
            })
        return blocks

    # ------------------------------------------------------------
    # Render tall static slide (main content)
    # ------------------------------------------------------------
    def render_static(self):
        img = self.renderer.render()
        return img, img.size[1]

    # ------------------------------------------------------------
    # Build MoviePy scroll clip
    # ------------------------------------------------------------
    def to_clip(
        self,
        duration=None,
        audio=None,
        extra_silence=0.0,
        bg_color=(0, 0, 0),
        waveform=None,
    ):
        # waveform: None = off, or a dict {color, height, y, bars} —
        # an audio waveform along the bottom, played portion bright.
        # Needs the audio clip (passed here) to derive the envelope.

        # ------------------------------------------------------------
        # 1. Render main tall slide
        # ------------------------------------------------------------
        main_img, main_height = self.render_static()

        # Trim empty bottom space
        main_img = trim_bottom_empty_space(
            main_img,
            bg_color=self.layout_spec["background_color"]
        )
        main_height = main_img.size[1]

        # ------------------------------------------------------------
        # 2. OPTIONAL INTRO IMAGE (full width)
        # ------------------------------------------------------------
        intro_spec = self.layout_spec.get("intro_image")
        intro_height = 0
        intro_fg = None

        if intro_spec is not None:

            intro_layout = {
                "background_color": self.layout_spec["background_color"],
                "padding": intro_spec.get("padding", self.layout_spec.get("padding", 40)),
                "fonts": self.layout_spec["fonts"],
                "blocks": [
                    {
                        "type": "svg",
                        "path": intro_spec["path"],
                        "gap_after": intro_spec.get("gap_after", 40),
                        "scale": intro_spec.get("scale", 0.25)
                    }
                ]
            }

            intro_height = measure_slide_height(
                intro_layout,
                self.canvas_size[0],
                scale=1.0
            )

            intro_renderer = SlideRenderer(
                layout_spec=intro_layout,
                canvas_size=(self.canvas_size[0], intro_height),
                scale=self.scale
            )

            # The intro SVG is rendered as its own transparent
            # foreground layer (not baked into the tall image), so it
            # can animate independently as it scrolls out of view.
            _, intro_fg = intro_renderer.render_layers()
            text_height = intro_height + main_height

        else:
            text_height = main_height

        # The tall scrolling image is the transcript only (the intro
        # SVG is a separate clip below, synced to the same scroll).
        img = main_img

        # ------------------------------------------------------------
        # 4. Save tall image for MoviePy
        # ------------------------------------------------------------
        # Temp files live in the system temp dir (not the CWD) so two
        # ScrollSlides cannot collide and nothing is left behind.
        fd, temp_path = tempfile.mkstemp(suffix="_scrollslide.png")
        os.close(fd)
        img.save(temp_path)

        txt_clip = ImageClip(temp_path)

        # Determine duration
        if duration is None:
            duration = (
                audio.duration + extra_silence
                if audio is not None
                else 8.0
            )

        W, H = self.canvas_size

        # Scroll math (for the combined intro + transcript content).
        if intro_spec is not None:
            y_start = 400
        else:
            y_start = 1500

        y_end = H - text_height - 450

        def scroll_y(t):
            progress = min(max(t / duration, 0.0), 1.0)
            return y_start + progress * (y_end - y_start)

        # The transcript scrolls with its top intro_height below the
        # combined content's top (where the intro SVG sits).
        def transcript_position(t):
            return ("center", scroll_y(t) + intro_height)

        txt_clip = txt_clip.set_duration(duration).set_position(transcript_position)

        # Background
        background = ColorClip(
            size=self.canvas_size,
            color=self.layout_spec["background_color"],
            duration=duration
        )

        overlay_clips = [background, txt_clip]

        # ------------------------------------------------------------
        # 4b. INTRO SVG (own clip, synced to the scroll, wobbling
        # while it is visible)
        # ------------------------------------------------------------
        # The SVG fills the dead space between the scroll header and
        # the transcript, scrolls up with the text, and disappears
        # behind the header after ~10-15s. It gets a gentle wobble
        # (a slow rocking rotation, same as the intro slide's SVG)
        # while it is on screen — not an exit animation.
        if intro_spec is not None and intro_fg is not None:
            anim = intro_spec.get("animate") or {}
            wobble_amp = anim.get("amplitude", 3)
            wobble_freq = anim.get("frequency", 0.20)

            def wobble_angle(t):
                return wobble_amp * math.sin(2 * math.pi * wobble_freq * t)

            def svg_position(t):
                return ("center", scroll_y(t))

            svg_clip = (
                ImageClip(np.array(intro_fg))
                .set_duration(duration)
                .rotate(wobble_angle, resample="bilinear", expand=True)
                .set_position(svg_position)
            )
            overlay_clips.append(svg_clip)

        # ------------------------------------------------------------
        # 5. HEADER OVERLAY (updated with auto-fit + centering)
        # ------------------------------------------------------------
        header_spec = self.layout_spec.get("header")

        if header_spec is not None:

            forced_height = header_spec.get("height", 400)
            y_offset = 0
            font_size = header_spec.get("size", 40)


            # Build header layout with adjustable font size
            def build_header_layout(size):

                bg_header_color = header_spec.get("bg_color", [0,0,0])
                top_margin_pct = header_spec.get("top_margin_pct", 0.6)

                return {
                    "background_color": header_spec.get("bg_color", [0,0,0]),
                    "padding": header_spec.get("padding", 40),
                    "fonts": self.layout_spec["fonts"],
                    "blocks": [
                        {
                            "type": "text",
                            "text": "H",
                            "font": header_spec.get("font", "regular"),
                            "size": 1,
                            "color": bg_header_color,
                            "gap_after": int(forced_height*top_margin_pct),
                            "vertical_align": "center"
                        },
                        {
                            "type": "text",
                            "text": header_spec["text"],
                            "font": header_spec.get("font", "regular"),
                            "size": size,
                            "color": header_spec.get("color", [255,255,255]),
                            "gap_after": 1,
                            "vertical_align": "center"
                        }
                    ]
                }

            # Auto-fit text if forced height is provided
            if forced_height is not None:
                forced_height = min(forced_height, H)

                while True:
                    header_layout = build_header_layout(font_size)
                    measured_height = measure_slide_height(header_layout, W, scale=1.0)

                    if measured_height <= forced_height or font_size <= 10:
                        canvas_height = forced_height
                        break

                    font_size -= 4  # shrink step

            else:
                header_layout = build_header_layout(font_size)
                canvas_height = measure_slide_height(header_layout, W, scale=1.0)

            # Render header
            header_renderer = SlideRenderer(
                layout_spec=header_layout,
                canvas_size=(self.canvas_size[0], canvas_height),
                scale=self.scale
            )

            header_img = header_renderer.render()

            fd, temp_header_path = tempfile.mkstemp(suffix="_scrollslide_header.png")
            os.close(fd)
            header_img.save(temp_header_path)

            header_clip = (
                ImageClip(temp_header_path)
                .set_position(("center", y_offset))
                .set_duration(duration)
            )

            overlay_clips.append(header_clip)

        # ------------------------------------------------------------
        # Waveform overlay (opt-in): audio envelope along the bottom,
        # played portion bright. Needs the audio clip to derive it.
        # ------------------------------------------------------------
        if waveform is not None and audio is not None:
            overlay_clips.append(
                waveform_clip(audio, duration, self.canvas_size, waveform)
            )

        # ------------------------------------------------------------
        # Final composite
        # ------------------------------------------------------------
        scroll_clip = CompositeVideoClip(overlay_clips)

        if audio is not None:
            scroll_clip = scroll_clip.set_audio(audio)

        return scroll_clip



def measure_slide_height(layout_spec, width, scale=1.0):
    TEMP_HEIGHT = 100000

    renderer = SlideRenderer(
        layout_spec=layout_spec,
        canvas_size=(width, TEMP_HEIGHT),
        scale=scale
    )

    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)

    g = scale
    measured, padding, frame, safe_height, safe_left, safe_right = \
        renderer.measure_blocks(draw, g)

    return renderer.compute_total_height(measured)

def trim_bottom_empty_space(img, bg_color, margin=550):
    """
    Trim bottom empty space but keep a safety margin so text isn't cut off.
    margin = number of extra pixels to keep below the last detected content row.
    """
    # Normalize bg_color to RGB
    if len(bg_color) == 4:
        bg_color = bg_color[:3]

    arr = np.array(img)
    h = arr.shape[0]

    # Find last non-background row
    mask = np.any(arr != bg_color, axis=2)
    rows_with_content = np.where(mask.any(axis=1))[0]

    if len(rows_with_content) == 0:
        return img  # nothing to trim

    last_content_row = rows_with_content[-1]

    # Add safety margin (but don't exceed image height)
    end_row = min(last_content_row + margin, h - 1)

    trimmed = arr[:end_row+1, :, :]
    return Image.fromarray(trimmed)
