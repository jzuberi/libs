"""timeline_audio — the audio for timeline assets.

The timeline's audio is sound design, not source audio: a gavel
bang opens the clip, a quiet room tone runs underneath, and a
typewriter key (or spacebar) sounds on each keystroke of the
typewriter. It does NOT use audio_utils — that library is for
source audio (Whisper transcription, Demucs separation, aligning
a transcript to a recording, cutting clips out of it), and the
timeline needs none of that. The mix here is numpy + stdlib
wave + MoviePy AudioArrayClip, then ffmpeg muxes the WAV onto
the silent video and ffprobe verifies the mp4 has an audio
stream (a silent mp4 must never pass as done).

The visual and the audio talk through ONE narrow interface: the
keystroke schedule — the list of {char, t, dur, space} the
animation computes, plus the type start and the total duration.
The audio mixer takes only that schedule (plus the sound dir
and the gain) and returns the mixed WAV. The visual needs
nothing from the audio.

The sound FILES live in the timeline_sounds folder next to
this module (in the visual library folder), so the library and
its sounds travel together. The config carries sounds_dir and
defaults to that folder; a project only passes sounds_dir if
it keeps its own recordings somewhere else. Adding more
key_N.wav / space_N.wav files to the sounds dir picks them up
automatically (glob). The credits live in SOUNDS_CREDITS here
and in timeline_sounds/README.md (kept in sync).

Lives next to timeline_visuals.py in libs/visual. Stdlib +
numpy + moviepy + ffmpeg/ffprobe only — no torch, no Demucs,
no audio_utils, so the asset build does not inherit the
audio library's C-level leak.

No `if __name__ == "__main__":` block (his rule — he runs
things in a notebook).
"""

import json
import random as _random
import subprocess
import wave
from pathlib import Path

import numpy as np

# The mix sample rate. Every sound file must be this rate;
# _load_wav fails loudly otherwise.
SR = 44100

# Sources (all Freesound, free to use; CC-BY ones need the
# author credited if the asset is published). The credits
# travel with the sound dir — a project that swaps in its own
# recordings updates this dict.
SOUNDS_CREDITS = {
    "gavel.wav": "zerolagtime (Freesound 70070), C-SPAN",
    "key.wav": "yottasounds (Freesound 380137), CC0",
    "spacebar.wav": "magedu (Freesound 277299), CC-BY",
    "room.wav": "blouhond (Freesound 163604), CC-BY",
    # The bed is Satie's Gymnopédie No. 1, Robin Alciatore
    # (Musopen), public domain. The file is named for the
    # piece ("Gymnopédie No. 1.wav") and the library loads it
    # by that name via the bed_file knob (default "bed.wav").
    "bed.wav": "Erik Satie, Gymnopédie No. 1, Robin Alciatore "
               "(Musopen), public domain",
}


def default_sounds_dir():
    """The sounds dir: the timeline_sounds folder next to this
    module, in the visual library folder. The library and its
    sounds travel together; a project that keeps its own
    recordings elsewhere passes sounds_dir explicitly."""
    return Path(__file__).parent / "timeline_sounds"


def _load_wav(sounds_dir, name):
    """Load a mono WAV from the sounds dir as a float array
    (-1..1). Fails loudly if the file is missing or the wrong
    sample rate, so a silent mix never sneaks through."""
    p = Path(sounds_dir) / name
    if not p.exists():
        raise FileNotFoundError(
            f"timeline audio: {name} is missing — put it in "
            f"{sounds_dir} (credit: {SOUNDS_CREDITS.get(name, '?')})")
    w = wave.open(str(p), "rb")
    sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
    if sr != SR:
        raise ValueError(
            f"timeline audio: {name} is {sr} Hz, expected {SR} Hz")
    a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float) / 32768.0
    return a.reshape(-1, ch).mean(axis=1)


def load_sounds(sounds_dir, background_gain=1.0, key_gain=0.2,
                space_gain=0.2, bed_gain=0.15, bed_file="bed.wav"):
    """Load the sounds for one asset's soundtrack.

    Returns {"gavel": array, "room": array,
             "keys": [arrays], "spaces": [arrays],
             "bed": array or None}. The key and spacebar sounds
    are loaded by glob (key_*.wav, space_*.wav), so adding
    more files picks them up automatically. Each group has its
    own gain (1.0 is the recorded level): background_gain
    scales the gavel and the room tone (the background
    sounds), key_gain the key clicks, space_gain the
    spacebar clicks, bed_gain the music bed. bed_file is the
    bed's filename in the sounds dir (default "bed.wav"); a
    project that keeps the piece's own name (e.g.
    "Gymnopédie No. 1.wav") passes it here. The bed is
    OPTIONAL: it is loaded only if that file exists in the
    sounds dir, and sounds["bed"] is None without it, so an
    asset without a bed still builds and the bed can be added
    or removed by dropping the file in or out. bed_gain 0.15
    keeps it a quiet layer under the typing and the room tone.
    """
    # Expand "~" (Path() does NOT do this): a "~/Desktop/..."
    # sounds_dir must land in the real home directory.
    sounds_dir = Path(sounds_dir).expanduser()
    gavel = _load_wav(sounds_dir, "gavel.wav") * background_gain
    room = _load_wav(sounds_dir, "room.wav") * background_gain
    keys = [_load_wav(sounds_dir, p.name) * key_gain
            for p in sorted(sounds_dir.glob("key_*.wav"))]
    spaces = [_load_wav(sounds_dir, p.name) * space_gain
              for p in sorted(sounds_dir.glob("space_*.wav"))]
    if not keys or not spaces:
        raise FileNotFoundError(
            "timeline audio: no key_*.wav / space_*.wav in "
            f"{sounds_dir} — put the clipped key and spacebar "
            "recordings there")
    bed = None
    if (sounds_dir / bed_file).exists():
        bed = _load_wav(sounds_dir, bed_file) * bed_gain
    return {"gavel": gavel, "room": room,
            "keys": keys, "spaces": spaces, "bed": bed}


def _add_at(mix, sound, t, sr=SR):
    """Add a mono sound into both channels of the stereo mix
    at time t (seconds)."""
    s = int(round(t * sr))
    e = min(s + len(sound), len(mix))
    if s < len(mix):
        mix[s:e, 0] += sound[:e - s]
        mix[s:e, 1] += sound[:e - s]


def mix_soundtrack(keystrokes, type_start, total_duration, sounds,
                   pick_seed=11, key_fade_s=5.0, key_fade_floor=0.3):
    """Mix the soundtrack for one asset from the keystroke
    schedule.

    keystrokes: the animation's list of {char, t, dur, space}
        (t is the time within the typewriter; the absolute
        time is type_start + t).
    type_start: when the typewriter starts in the video.
    total_duration: the video's total duration (the mix covers
        exactly this long).
    sounds: the dict from load_sounds.
    pick_seed: the RNG seed for picking which key/space sound
        plays each keystroke — a separate seed from the
        keystroke-timing one, so changing the picks doesn't
        retime the typing.
    key_fade_s / key_fade_floor: the keystroke fade (2026-12-07).
        The clicks fade linearly from full gain to
        key_fade_floor over the first key_fade_s seconds of
        typing, then hold at the floor — prominent while the
        typewriter is established, then a quiet texture under
        the room tone while the viewer reads, so a long excerpt
        does not repeat the same few clicks at full volume for
        half a minute. The gavel and room tone are not faded.
        key_fade_s 0 (or a floor of 1.0) disables the fade.

    Returns the stereo mix as a float numpy array (n, 2),
    clipped to [-0.95, 0.95]. The room tone is looped to cover
    the video; the gavel opens at t=0; one key or spacebar
    sound is picked at random per keystroke.
    """
    mix = np.zeros((int(total_duration * SR), 2))
    # Bed (2026-12-07): the music bed, looped to cover the
    # video, mixed first so it sits under everything (room
    # tone, gavel, keystrokes on top). Only when a bed.wav
    # was loaded — sounds["bed"] is None without one, and the
    # mix is unchanged.
    bed = sounds.get("bed")
    if bed is not None:
        bed_full = np.tile(
            bed, int(np.ceil(len(mix) / len(bed))))[:len(mix)]
        mix[:, 0] += bed_full
        mix[:, 1] += bed_full
    # Room tone: loop the 15s recording to cover the video.
    room = sounds["room"]
    n_room = len(mix)
    room_full = np.tile(room, int(np.ceil(n_room / len(room))))[:n_room]
    mix[:, 0] += room_full
    mix[:, 1] += room_full
    _add_at(mix, sounds["gavel"], 0.0)
    rng_pick = _random.Random(pick_seed)
    for k in keystrokes:
        pool = sounds["spaces"] if k["space"] else sounds["keys"]
        # The fade: linear from 1.0 to the floor over the first
        # key_fade_s seconds of typing (k["t"] is the time
        # within the typewriter), then hold at the floor.
        if key_fade_s and key_fade_s > 0 and key_fade_floor < 1.0:
            f = 1.0 - (1.0 - key_fade_floor) * min(
                1.0, k["t"] / key_fade_s)
        else:
            f = 1.0
        _add_at(mix, rng_pick.choice(pool) * f, type_start + k["t"])
    return np.clip(mix, -0.95, 0.95)


def write_wav(mix, out_path, sr=SR):
    """Write a stereo mix array to a WAV file (via MoviePy's
    AudioArrayClip, as the notebook does). Returns out_path."""
    # AudioArrayClip is NOT exported by moviepy.editor in 1.0.3 —
    # import it from moviepy.audio.AudioClip.
    from moviepy.audio.AudioClip import AudioArrayClip
    clip = AudioArrayClip(mix, fps=sr).set_duration(len(mix) / sr)
    clip.write_audiofile(str(out_path), fps=sr, verbose=False, logger=None)
    return Path(out_path)


def mux_and_verify(video_only_path, wav_path, out_path):
    """Mux a WAV onto a silent mp4 with ffmpeg (video copied,
    audio as AAC), then verify with ffprobe that the result has
    an audio stream. A silent mp4 must never pass as done —
    this raises loudly if the mux fails or the audio stream
    is missing. Returns out_path."""
    mux = subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-i", str(video_only_path), "-i", str(wav_path),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
         "-shortest", str(out_path)],
        capture_output=True, text=True)
    if mux.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed:\n{mux.stderr}")
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", str(out_path)],
        capture_output=True, text=True)
    streams = json.loads(probe.stdout)["streams"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if not audio:
        raise RuntimeError(
            "the muxed mp4 has no audio stream — the audio was "
            f"not attached (the mix is in {Path(wav_path).name})")
    return Path(out_path)
