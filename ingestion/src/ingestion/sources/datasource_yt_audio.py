import yt_dlp
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path


import sys, os, re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import hashlib
import requests
from requests.adapters import HTTPAdapter, Retry

import hashlib

from ..core.base import DataSourceBase
from ..core.types import IngestionTask
from ..core.logs import make_log_entry

from file_ops import FileOps, jsonable, list_files, str_id


sys.path.append('/Users/pense/projects/libs/audio/')

import audio_utils as au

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

    # Detect YouTube URLs
    hostname = urlparse(url).hostname or ""
    is_youtube = "youtube" in hostname or "youtu.be" in hostname

    if is_youtube:
        # Use yt-dlp for YouTube sources
        temp_path = out_dir / f"{safe_title}.%(ext)s"

        # Two attempts, in order. The difference between the manual
        # test that worked and the pipeline that didn't is the
        # cookies: the manual `yt-dlp -f "251-20"` run passed no
        # cookies and YouTube served the visionos client, whose
        # formats need no JS challenge; the pipeline run passed
        # --cookies-from-browser chrome (3707 cookies) and YouTube
        # served the web_embedded / tv clients, whose formats are
        # SABR-only and need the n challenge — which the solver
        # cannot solve on the current player JS (2026-11-24:
        # "a.addOnDisposeCallback is not a function"). So attempt 1
        # is bare yt-dlp, exactly like the manual test: no cookies,
        # no user-agent override, no JS solver. Attempt 2 is the
        # old full set (cookies + JS solver) for videos that do
        # need a logged-in session or a challenge solved. If both
        # fail, the last error raises, loud, so apply_update
        # records it instead of silently producing nothing.
        attempts = [
            [
                "yt-dlp",
                "-f", "bestaudio/best",
                "-o", str(temp_path),
                url,
            ],
            [
                "yt-dlp",
                "--cookies-from-browser", "chrome",
                "--user-agent", (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "--js-runtimes", "node",
                "--remote-components", "ejs:github",
                "--force-ipv4",
                "-f", "bestaudio/best",
                "-o", str(temp_path),
                url,
            ],
        ]
        last_error = None
        for args in attempts:
            try:
                subprocess.run(args, check=True)
                last_error = None
                break
            except subprocess.CalledProcessError as e:
                last_error = e
        if last_error is not None:
            raise last_error

        downloaded = next(out_dir.glob(f"{safe_title}.*"))

    else:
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


class YouTubeAudioAdapter:
    """
    Adapter for YouTube audio ingestion:
      - parse_video(url)
      - fetch_channel_index(url)
      - download_audio(url, out_dir, title)
      - normalize(video_record, audio_path)
    """

    # ------------------------------------------------------------
    # INTERNAL: yt-dlp metadata extractor
    # ------------------------------------------------------------
    def _extract(self, url: str) -> Dict[str, Any]:
        ydl_opts = {
            "quiet": True,
            "skip_download": True,
            "extract_flat": False,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=False)

    # ------------------------------------------------------------
    # PICK BEST THUMBNAIL
    # ------------------------------------------------------------
    def _best_thumbnail(self, thumbnails: List[Dict[str, Any]]) -> str | None:
        if not thumbnails:
            return None
        sorted_thumbs = sorted(thumbnails, key=lambda t: t.get("preference", 0))
        return sorted_thumbs[-1]["url"]

    # ------------------------------------------------------------
    # SINGLE VIDEO METADATA
    # ------------------------------------------------------------
    def parse_video(self, url: str) -> Dict[str, Any]:
        info = self._extract(url)

        raw_date = info.get("upload_date")
        publish_date = None
        if raw_date:
            publish_date = datetime.strptime(raw_date, "%Y%m%d").date().isoformat()

        return {
            "video_id": info.get("id"),
            "title": info.get("title"),
            "description": info.get("description"),
            "channel_id": info.get("channel_id"),
            "channel_url": info.get("channel_url"),
            "channel_name": info.get("channel"),
            "publish_date": publish_date,
            "duration": info.get("duration"),
            "thumbnail": self._best_thumbnail(info.get("thumbnails", [])),
            "original_url": url,
        }

    # ------------------------------------------------------------
    # FETCH TAB (videos / streams / live)
    # ------------------------------------------------------------
    def _fetch_tab(self, base: str, tab: str):
        url = base.rstrip("/") + f"/{tab}"
        opts = {
            "quiet": True,
            "extract_flat": True,
            "skip_download": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            try:
                data = ydl.extract_info(url, download=False)
                return data.get("entries", [])
            except Exception:
                return []

    # ------------------------------------------------------------
    # CHANNEL INDEX (ALL VIDEOS)
    # ------------------------------------------------------------
    def fetch_channel_index(self, channel_url: str) -> List[Dict[str, Any]]:
        info = self._extract(channel_url)
        channel_id = info.get("channel_id")
        channel_name = info.get("channel")
        base = info.get("channel_url") or channel_url.rstrip("/")

        video_entries = self._fetch_tab(base, "videos")
        stream_entries = self._fetch_tab(base, "streams")
        live_entries = self._fetch_tab(base, "live")

        all_entries = video_entries + stream_entries + live_entries

        records = []
        seen = set()

        for e in all_entries:
            video_id = e.get("id")
            if not video_id or video_id in seen:
                continue
            seen.add(video_id)

            ts = e.get("timestamp")
            publish_date = None
            if ts:
                publish_date = datetime.utcfromtimestamp(ts).date().isoformat()

            url = e.get("url") or f"https://www.youtube.com/watch?v={video_id}"

            records.append({
                "video_id": video_id,
                "title": e.get("title", ""),
                "publish_date": publish_date,
                "duration": e.get("duration"),
                "original_url": url,
                "channel_id": channel_id,
                "channel_name": channel_name,
            })

        return records

    # ------------------------------------------------------------
    # DOWNLOAD AUDIO (delegates to your unified downloader)
    # ------------------------------------------------------------
    def download_audio(self, url: str, out_dir: Path, title: str) -> Path:
        """
        Wrapper around your unified download_mp3() function.
        """
        return download_mp3(url, str(out_dir), title)

    # ------------------------------------------------------------
    # NORMALIZE (FINAL INGESTION SCHEMA)
    # ------------------------------------------------------------
    def normalize(self, video_record: Dict[str, Any], audio_path: str) -> Dict[str, Any]:
        """
        Works for both parse_video() and channel_index records.
        """
        return {
            "video_id": video_record["video_id"],
            "title": video_record["title"],
            "channel_id": video_record["channel_id"],
            "channel_name": video_record["channel_name"],
            "channel_url": video_record.get("channel_url"),
            "publish_date": video_record.get("publish_date"),
            "description": video_record.get("description"),
            "duration": video_record.get("duration"),
            "thumbnail": video_record.get("thumbnail"),
            "audio_path": audio_path,
            "original_url": video_record["original_url"],
        }

class DataSourceYoutubeAudio(DataSourceBase):
    """
    Minimal ingestion datasource for YouTube audio.
    """

    def __init__(
        self,
        name: str,
        adapter: Any,
        log_path: str,
        index_record_path: str,
        base_dir: str,
        config: Dict[str, Any] = None,
    ):
        super().__init__(name=name, log_path=log_path, config=config)
        self.adapter = adapter
        self.index_record_path = index_record_path
        self.base_dir = Path(base_dir)

        # --- Ensure log file exists and contains valid JSON list ---
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not log_file.exists():
            fs.write_json(log_file, [])   # MUST be a list

        # --- Ensure index file exists and contains valid JSON dict ---
        index_file = Path(index_record_path)
        index_file.parent.mkdir(parents=True, exist_ok=True)
        if not index_file.exists():
            fs.write_json(index_file, {})   # MUST be a dict

        # --- Ensure base_dir exists ---
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_url_info(self, yt_url):

        log_yt = self.retrieve_log({'id':str_id(yt_url)})

        if not log_yt:

            return {}

        dpath_yt = self.base_dir / log_yt['metadata']['video_id']
        yt_url_files = list_files(dpath_yt)

        fpath_audio = next((p for p in yt_url_files if p.suffix.lower() == ".mp3"), None)
        fpath_transcribed = next((p for p in yt_url_files if "transcribed.json" == p.name.lower()), None)

        url_response = {
            'id':str_id(yt_url),
            'fpath_audio':fpath_audio,
            'fpath_transcribed':fpath_transcribed,
        }

        return url_response

    # No ingest_log override (deliberate — do not re-add one):
    # the v2 base persists _item_records, built from task
    # metadata with id = str_id(url). The old override iterated
    # self._logs — the event entries in v2 — so a completed
    # download never wrote an item record and transcribe()'s
    # original_url query found nothing (2026-11-29, LC75900).

    def transcribe(self, url):

        if not url:
            raise ValueError("single_video mode requires url")

        query_response = self.query_datasource({'original_url':url})

        if not query_response:
            raise ValueError("no existing record of url to transcribe, download first")

        log_record = query_response[0]
        url_dir = log_record.get('metadata').get('event_dir')
        dpath_url = (self.base_dir / url_dir.replace('./',''))

        if not dpath_url.exists():
            raise ValueError("url directory does not exist: " + str(dpath_url))

        
        dpath_url_files = list_files(dpath_url)
        mp3_path = next((p for p in dpath_url_files if p.suffix.lower() == ".mp3"), None)

        if not mp3_path:
            raise ValueError("no .mp3 file in directory")

        fpath_transcribed = mp3_path.with_name("transcribed.json")

        fpath_transcribed = au.get_or_run_transcription(
            mp3_path,
            fpath_transcribed,
            fs,
        )

        url_id = log_record['id']
        log = self.retrieve_log({'id':url_id})
        log['metadata']['transcription_path'] = fpath_transcribed

        fs.upsert_json_records(
            self.log_path,
            [log],
            key="id",
        )

        print("transcription successful")



        return(fpath_transcribed)

    # ------------------------------------------------------------
    # FETCH (PURE TASK SELECTION)
    # ------------------------------------------------------------
    def fetch(self, mode: str, **kwargs) -> List[Dict[str, Any]]:

        if mode == "single_video":
            url = kwargs.get("url")
            if not url:
                raise ValueError("single_video mode requires url")

            task_list = [self._make_task_from_url(url)]
            print('task_list')
            print(task_list)
            return task_list


        if mode == "channel_index":
            url = kwargs.get("url")
            if not url:
                raise ValueError("channel_index mode requires url")
            return self._refresh_channel_index(url)

        if mode == "video_from_index":
            video_id = kwargs.get("video_id")
            if not video_id:
                raise ValueError("video_from_index mode requires video_id")
            return [self._make_task_from_index(video_id)]

        raise ValueError(f"Unknown mode: {mode}")

    # ------------------------------------------------------------
    # TASK BUILDERS
    # ------------------------------------------------------------
    def _make_task_from_url(self, url: str) -> Dict[str, Any]:

        info = self.adapter.parse_video(url)
        video_id = info["video_id"]

        event_dir = str(self.base_dir / video_id)

        return {
            # v2 base requires "id" on every task (loud validation in
            # run(), before any task runs). It must be str_id(url),
            # not video_id: the log record for this video is looked
            # up by that hash everywhere downstream (get_url_info
            # and get_audio_info both retrieve_log({"id":
            # str_id(url)}), and the base ingest_log persists the
            # item record under it.
            "id": str_id(url),
            "status": "pending",
            "metadata": {
                "video_id": video_id,
                "original_url": url,
                "channel_id": info["channel_id"],
                "title": info["title"],
                "event_dir": event_dir.replace(str(self.base_dir),'.'),
                "index_store_path": self.index_record_path.replace(str(self.base_dir),'.'),
            },
        }

    def _make_task_from_index(self, video_id: str) -> Dict[str, Any]:
        index_file = Path(self.index_record_path)
        index_records = fs.read_json(index_file) or {}

        record = index_records.get(video_id)
        if not record:
            raise ValueError(f"Video {video_id} not found in index")

        event_dir = str(self.base_dir / video_id)

        return {
            # Same id rule as _make_task_from_url: v2 base requires
            # "id", and it must be str_id(original_url) so the log
            # record is found by get_url_info / get_audio_info.
            "id": str_id(record["original_url"]),
            "status": "pending",
            "metadata": {
                "video_id": video_id,
                "original_url": record["original_url"],
                "channel_id": record["channel_id"],
                "title": record["title"],
                "event_dir": event_dir.replace(str(self.base_dir),'.'),
                "index_store_path": self.index_record_path.replace(str(self.base_dir),'.'),
            },
        }

    # ------------------------------------------------------------
    # CHANNEL INDEX (DISCOVERY ONLY)
    # ------------------------------------------------------------
    def _refresh_channel_index(self, url: str) -> List[Dict[str, Any]]:
        records = self.adapter.fetch_channel_index(url)

        index_file = Path(self.index_record_path)
        index_records = fs.read_json(index_file) or {}

        for r in records:
            index_records[r["video_id"]] = r

        fs.write_json(index_file, jsonable(index_records))

        return []  # discovery only

    # ------------------------------------------------------------
    # APPLY (REAL INGESTION)
    # ------------------------------------------------------------
    def apply_update(self):

        metadata = self.context.metadata

        video_id = metadata["video_id"]
        url = metadata["original_url"]
        title = metadata["title"]

        event_dir = Path(self.base_dir) / metadata["event_dir"].replace('./','')
        event_dir.mkdir(parents=True, exist_ok=True)

        # 1. Download audio
        audio_path = self.adapter.download_audio(url, event_dir, title)
        metadata["audio_path"] = audio_path

        # 2. Parse full metadata
        video_info = self.adapter.parse_video(url)

        # 3. Normalize
        audio_path_relative = str(audio_path).replace(str(self.base_dir),"./")

        normalized = self.adapter.normalize(video_info, audio_path_relative)

        # 4. Save normalized only
        fs.write_json(event_dir / "normalized.json", jsonable(normalized))

        # ------------------------------------------------------------
        # NEW: Log destination_info explicitly
        # ------------------------------------------------------------
        self.add_log(
            make_log_entry(
                title,
                "applied",
                {
                    "metadata": metadata,
                }
            )
        )

        return {
            "id": video_id,
            "video_id": video_id,
            "event_dir": str(event_dir),
            "original_url": url,
            "channel_id": video_info["channel_id"],
            "audio_path":audio_path,
        }

    def get_log_metadata(self, log_record):
    
            meta = log_record['metadata'].copy()

            log_record.update(meta)
    
            return log_record


    def get_audio_info(self, audio_id):

        transcript_audio_paths = {
            'fpath_audio':None,
            'fpath_transcription':None,
        }

        audio_record = self.retrieve_log(
            {'id':audio_id}
        )

        if not audio_record:
            print('no record with audio_id: ' + str(audio_id))
            return transcript_audio_paths
        
        rpath = audio_record['metadata']['video_id'].replace('./','')
        
        fpaths_audio = fs.utils.list_files(self.base_dir / rpath)
        
        fpath_trans = next((r for r in fpaths_audio if 'transcribed.json' in str(r)),None)

        fpath_audio = next((r for r in fpaths_audio if '.mp3' in str(r)),None)     

        transcript_audio_paths['fpath_audio']=fpath_audio
        transcript_audio_paths['fpath_transcription']=fpath_trans

        return transcript_audio_paths


