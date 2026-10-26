from pathlib import Path
from typing import Any, Dict, List, Optional
import os, sys

import hashlib
import subprocess
import re

from dataclasses import dataclass

from file_ops import FileOps, jsonable, list_files, str_id
from ingestion import DataSourceBase
from ingestion.core.types import IngestionTask


import os
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import hashlib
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



def sanitize_filename(name: str) -> str:
    """Make a safe deterministic filename."""
    return re.sub(r"[^\w\-]+", "_", name).strip("_")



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


def url_id(url: str) -> str:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return h[:16]   # 16 chars = 64 bits of collision resistance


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
        results.append({
            "id": url_hash,
            "url": url,
            "audio_path": str(audio_path).replace(str(base_dir),'./'),
            "transcription_path": str(fpath_transcribed).replace(str(base_dir),'./'),
            "info_path": str(fpath_info).replace(str(base_dir),'./'),
            "status": "downloaded" if audio_path else "error",
        })

    return results


class DataSourceWebAudio(DataSourceBase):
    """
    Ingestion source for YouTube audio + transcription.

    fetch() requires:
        mode="records", vrecords=[{url, channel, title}, ...]

    run() supports:
        src.run(mode="records", vrecords=my_list)
    """

    def __init__(
        self,
        name: str,
        base_dir: str,
        log_path: str,
        destination_root: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name, log_path, config)

        self.base_dir = base_dir
        self.destination = None

        # DO NOT override log_path — use the one passed in
        # self.log_path = log_path  # already set by base class

    # ------------------------------------------------------------
    # FETCH PHASE → call helper + build tasks + write logs
    # ------------------------------------------------------------

    def get_url_info(self, web_url):
    
        log_web = self.retrieve_log({'id':str_id(web_url)})

        if not log_web:

            return {}

        fpath_audio = self.base_dir + log_web['metadata']['audio_path'].replace('./','')
        fpath_transcribed = self.base_dir + log_web['metadata']['transcription_path'].replace('./','')

        url_response = {
            'id':str_id(web_url),
            'fpath_audio':fpath_audio if Path(fpath_audio).exists() else None,
            'fpath_transcribed':fpath_transcribed if Path(fpath_transcribed).exists() else None,
        }

        return url_response

    def transcribe(self, url):
    
        if not url:
            raise ValueError("single_video mode requires url")

        query_response = self.query_datasource({'url':url})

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
            fs,
        )

        print("transcription successful")

        log_record = self.retrieve_log(
            {'id':log_id}
        )

        log_record['metadata']['transcription_path'] = './' + log_id + '/' + log_id + '.json'

        fs.upsert_json_records(
            self.log_path,
            [log_record],
            key="id",
        )

        return(fpath_transcribed)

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

        # 🔥 USE YOUR FUNCTION DIRECTLY
        results = fetch_web_audio(
            [url], 
            self.base_dir, 
            transcribe=transcribe
        )

        tasks: List[IngestionTask] = []
        download_log: List[Dict[str, Any]] = []

        for item in results:
            status = item["status"]

            # Normalize status
            if status == "downloaded":
                task_status = "pending"
            else:
                task_status = "error"

            metadata = {
                "url": item["url"],
                "audio_path": item["audio_path"],
                "transcription_path": item["transcription_path"],
                "info_path": item["info_path"],
                "source": "web",
                "mode": mode,
            }

            destination_info = {
                "source_path": item["audio_path"],
                "filename": f"{item['id']}.mp3",
            }

            task: IngestionTask = {
                "status": task_status,
                "metadata": metadata,
                "destination_info": destination_info,
            }

            if task_status == "error":
                task["error"] = status

            tasks.append(task)

            # canonical log entry
            log_entry = {
                "id": item["id"],
                "name": " ".join([item["url"]]),
                "text": " ".join([item["url"]]),
                "metadata": {
                    **item,
                    "downloaded": (task_status == "pending"),
                },
            }

            download_log.append(log_entry)

        # deterministic log write
        fs.upsert_json_records(
            self.log_path,
            download_log,
            key="id",
        )

        return tasks

    # ------------------------------------------------------------
    # APPLY PHASE (optional)
    # ------------------------------------------------------------
    def apply_update(self):
        return self.context.metadata
