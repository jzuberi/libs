from pathlib import Path
from typing import Any, Dict, List, Optional
import os, sys

import subprocess
import re

from dataclasses import dataclass

from file_ops import FileOps, jsonable, list_files, str_id
from ingestion import DataSourceBase
from ingestion.core.types import IngestionTask
from ingestion.core.utils import sanitize_filename, url_id


import os
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter, Retry


sys.path.append('/Users/pense/projects/libs/audio/')
import audio_utils as au

@dataclass
class VideoEntry:
    id: str
    title: str
    url: str
    duration: int | None
    channel: str | None


"""
from .models import VideoEntry
"""

home_dir = './'
path_home_dir = Path(home_dir)
fs = FileOps(path_home_dir)

import hashlib

def download_stream(
    url: str,
    dest_path: str,
    chunk_size: int = 1024 * 1024,
    expected_sha256: str | None = None,
    max_retries: int = 5,
    timeout: int = 10,
):
    """Deterministic streaming downloader using requests."""
    if os.path.exists(dest_path):
        return dest_path

    tmp_path = dest_path + ".tmp"

    retry = Retry(
        total=max_retries,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))

    with session.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()

        hasher = hashlib.sha256()

        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    hasher.update(chunk)

        if expected_sha256:
            digest = hasher.hexdigest()
            if digest != expected_sha256:
                os.remove(tmp_path)
                raise ValueError(
                    f"SHA-256 mismatch: expected {expected_sha256}, got {digest}"
                )

    os.replace(tmp_path, dest_path)
    return dest_path



def download_mp3(url: str, out_dir: str, title: str) -> Path:
    """
    Unified downloader:
    - If URL is YouTube → use yt-dlp
    - Else → stream the media file using requests
    - Then convert to MP3 using ffmpeg (48kbps, mono, 22kHz)
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_title = sanitize_filename(title)
    mp3_path = out_dir / f"{safe_title}.mp3"

    if mp3_path.exists():
        return mp3_path
    
    # Use streaming downloader for direct media URLs
    # Save original file before ffmpeg conversion
    original_path = out_dir / f"{safe_title}_orig"
    download_stream(url, str(original_path))
    downloaded = original_path

    # Convert to MP3 (compressed)
    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", str(downloaded),
        "-vn",
        "-acodec", "libmp3lame",
        "-b:a", "48k",
        "-ar", "22050",
        "-ac", "1",
        str(mp3_path)
    ], check=True)

    downloaded.unlink()
    return mp3_path


def clean_and_compress_mp3(input_path: str, output_dir: str, title: str) -> Path:
    """
    Enhance clarity + reduce size.
    - High-pass filter (removes mud)
    - Speech EQ (adds crispness)
    - Light compression (evens volume)
    - RNNoise (removes background noise)
    - MP3 48k mono (about 1/3 size)
    """
    input_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_title = sanitize_filename(title)
    out_path = out_dir / f"{safe_title}_clean.mp3"

    # Skip if already processed
    if out_path.exists():
        return out_path

    # ffmpeg filter chain for crisp speech
    filter_chain = (
        "highpass=f=120,"
        "equalizer=f=3000:t=q:w=1:g=3,"
        "acompressor=threshold=-20dB:ratio=3:attack=5:release=100,"
        "afftdn"
    )
    
    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-af", filter_chain,
        "-acodec", "libmp3lame",
        "-b:a", "48k",
        "-ar", "22050",
        "-ac", "1",
        str(out_path)
    ], check=True)

    return out_path

def get_or_run_transcription(
        audio_path, 
        fpath_transcribed, 
        fs, 
        au, 
        overwrite=False
    ):

    """
    Deterministic transcription wrapper:
    - Coerces paths to Path objects.
    - If JSON exists, return it.
    - Otherwise run Whisper on chunks and write JSON.
    """

    # Coerce to Path if needed
    audio_path = Path(audio_path)
    fpath_transcribed = Path(fpath_transcribed)

    if(overwrite is False):
        
        # If transcription already exists, skip Whisper
        if fpath_transcribed.exists():
            return fpath_transcribed

    # Ensure directory exists
    fpath_transcribed.parent.mkdir(parents=True, exist_ok=True)

    # Run Whisper on chunks
    merged_segments = au.run_whisper_on_chunks(audio_path)

    # Write JSON
    fs.write_json(fpath_transcribed, merged_segments)

    return fpath_transcribed


def fetch_web_audio(
        urls: List, 
        base_dir: str, 
        transcribe: bool=False
    ) -> List[Dict[str, Any]]:
    
    """
    Given a list of web video records (each containing url, channel, title),
    download audio, run transcription, and return structured ingestion results.
    """

    results = []

    for url in urls:

        # deterministic ID
        url_hash = url_id(url)

        # deterministic folder
        dpath = Path(base_dir) / url_hash

        # deterministic audio filename
        fname_audio = url_hash

        # download audio
        audio_path = download_mp3(url, dpath, fname_audio)

        if transcribe:

            # transcription path
            fpath_transcribed = dpath / f"{url_hash}.json"

            # run or load transcription
            fpath_transcribed = get_or_run_transcription(
                audio_path,
                fpath_transcribed,
                fs,
                au,
            )
        else:
            fpath_transcribed = None

        # info path
        fpath_info = dpath / f"{url_hash}_info.json"

        # metadata
        audio_info = {
            "url": url,
        }

        fs.write_json(fpath_info, audio_info)

        # return ingestion-style result
        # (transcription_path is None, not the string 'None',
        # when transcribe=False)
        results.append({
            "id": url_hash,
            "url": url,
            "audio_path": str(audio_path).replace(str(base_dir),'./'),
            "transcription_path": str(fpath_transcribed).replace(str(base_dir),'./') if fpath_transcribed else None,
            "info_path": str(fpath_info).replace(str(base_dir),'./'),
            "status": "downloaded" if audio_path else "error",
        })

    return results


class DataSourceWebAudio(DataSourceBase):
    """
    Ingestion source for web audio + transcription.

    Migrated to DataSourceBase v2: fetch() is pure task
    selection (no download, no log write); the download moved
    to apply_update(). Task/log id is url_id(url), same as
    the old fetch_web_audio result id, so existing log files
    stay readable.

    fetch() requires:
        mode="single_video", url=<url>, transcribe=<bool>

    run() supports:
        src.run(mode="single_video", url=my_url)
    """

    def __init__(
        self,
        name: str,
        base_dir: str,
        log_path: str,
        destination_root: Optional[str] = None,
        fs: Any = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        # destination_root is kept only so old call sites keep
        # working; destination was removed from the base and
        # this value is ignored.
        super().__init__(
            name=name,
            log_path=log_path,
            fs=fs or globals()["fs"],
            config=config,
        )

        self.base_dir = base_dir

        # Ensure log file exists and contains a valid JSON list.
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not log_file.exists():
            self.fs.write_json(log_file, [])

    def update(self):
        pass

    def get_url_info(self, web_url):

        log_web = self.retrieve_log({'id': url_id(web_url)})

        if not log_web:

            return {}

        meta = log_web['metadata']
        audio_rel = meta.get('audio_path') or ''
        trans_rel = meta.get('transcription_path') or ''
        # transcription_path may be None (or the old 'None' string)
        if trans_rel in (None, 'None'):
            trans_rel = ''
        # audio_path is './/<hash>/<hash>.mp3' (pre-existing
        # double slash from replace(base_dir, './')). Strip the
        # leading slashes after removing './' so Path-joining
        # does not treat it as absolute and drop base_dir.
        def _join(rel):
            return Path(str(self.base_dir).rstrip('/') + '/' + rel.replace('./', '').lstrip('/'))
        fpath_audio = _join(audio_rel)
        fpath_transcribed = _join(trans_rel) if trans_rel else None

        url_response = {
            'id': url_id(web_url),
            'fpath_audio': fpath_audio if fpath_audio.exists() else None,
            'fpath_transcribed': fpath_transcribed if fpath_transcribed and fpath_transcribed.exists() else None,
        }

        return url_response

    def transcribe(self, url):

        if not url:
            raise ValueError("single_video mode requires url")

        query_response = self.query_datasource({'url': url})

        if not query_response:
            raise ValueError("no existing record of url to transcribe, download first")

        log_record = query_response[0]
        log_id = log_record['metadata']['id']

        dpath_url = Path(self.base_dir) / log_id

        if not dpath_url.exists():
            raise ValueError("url directory does not exist: " + str(dpath_url))

        dpath_url_files = list_files(dpath_url)

        mp3_path = next((p for p in dpath_url_files if p.suffix.lower() == ".mp3"), None)

        if not mp3_path:
            raise ValueError("no .mp3 file in directory")

        fpath_transcribed = dpath_url / (log_id + '.json')

        fpath_transcribed = au.get_or_run_transcription(
            mp3_path,
            fpath_transcribed,
            self.fs,
        )

        print("transcription successful")

        self.edit_log(
            log_id,
            ['metadata', 'transcription_path'],
            './' + log_id + '/' + log_id + '.json',
        )

        return fpath_transcribed

    # ------------------------------------------------------------
    # FETCH (PURE TASK SELECTION — no download, no log write)
    # ------------------------------------------------------------
    def fetch(
        self,
        mode: str,
        url: str,
        transcribe: bool = False,
    ) -> List[IngestionTask]:

        if mode != "single_video":
            raise ValueError(f"Unsupported mode: {mode}")

        if not url:
            raise ValueError("need to provide url")

        # No download here — apply_update() does it. The
        # transcribe flag is carried in metadata for apply.
        # title=url keeps the old log name (which was the url).
        task: IngestionTask = {
            "id": url_id(url),
            "status": "pending",
            "metadata": {
                "url": url,
                "title": url,
                "transcribe": transcribe,
                "source": "web",
                "mode": mode,
            },
        }

        return [task]

    # ------------------------------------------------------------
    # APPLY (REAL INGESTION — download happens here)
    # ------------------------------------------------------------
    def apply_update(self):
        metadata = self.context.metadata
        url = metadata["url"]

        results = fetch_web_audio(
            [url],
            self.base_dir,
            transcribe=metadata.get("transcribe", False),
        )
        item = results[0]
        if item["status"] != "downloaded":
            # Base _run_task catches this and writes an error
            # item record; fetch no longer pre-marks error tasks.
            raise RuntimeError(f"download failed for {url}: {item['status']}")

        metadata.update({
            "id": item["id"],
            "audio_path": item["audio_path"],
            "transcription_path": item["transcription_path"],
            "info_path": item["info_path"],
            "downloaded": True,
        })

        # No manual log write: finalize() writes the item record
        # from context.metadata.
        return metadata
