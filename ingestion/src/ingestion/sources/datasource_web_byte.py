import hashlib
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

import requests
from requests.adapters import HTTPAdapter, Retry

from file_ops import FileOps
from ingestion import DataSourceBase
from ingestion.core.types import IngestionTask
from ingestion.core.utils import url_id


def filename_from_url(url: str, default: str) -> str:
    """Original filename from a URL path, e.g. '25-459_i425.pdf'.

    Falls back to `default` when the URL has no usable basename
    (query-only URL, trailing slash, ...).
    """
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    return name or default


def download_stream(
    url: str,
    dest_path: str,
    chunk_size: int = 1024 * 1024,
    expected_sha256: str | None = None,
    max_retries: int = 5,
    timeout: int = 10,
) -> str:
    """Deterministic streaming downloader using requests.

    Writes to dest_path + '.tmp' then os.replace, so a failed
    download never leaves a partial file at dest_path.
    Returns dest_path, and the response Content-Type.
    """
    if os.path.exists(dest_path):
        return dest_path, None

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
        content_type = r.headers.get("Content-Type")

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
    return dest_path, content_type


class DataSourceWebByte(DataSourceBase):
    """
    Ingestion source for generic binary files by URL (PDFs,
    MP3s, briefs, ...). No conversion, no transcription —
    the file is stored exactly as downloaded, under its
    original filename.

    Migrated to DataSourceBase v2: fetch() is pure task
    selection (no download, no log write); the download moved
    to apply_update(). Task/log id is url_id(url), so a URL
    keeps the same id on re-run.

    The download itself is the public helper download_file(),
    so another datasource (e.g. DataSourceScotus) can call it
    directly with its own destination instead of going through
    run(): the file lands in the caller's folder, and only the
    caller writes a log record.

    fetch() requires:
        mode="single_file", url=<url>, filename=<optional>

    run() supports:
        src.run(mode="single_file", url=my_url)
    """

    repr_slots: List[str] = ["file"]

    def __init__(
        self,
        name: str,
        base_dir: str,
        log_path: str,
        fs: Any = None,
        config: Optional[Dict[str, Any]] = None,
        sleep_range: tuple | None = None,
    ):
        super().__init__(
            name=name,
            log_path=log_path,
            fs=fs or FileOps(Path("./")),
            config=config,
        )

        self.base_dir = base_dir
        # Pacing for downloads, e.g. (5, 10): a random pause
        # of 5-10s before each real download. None = no pause.
        # The pause is only taken when the file does NOT
        # already exist — a skip-if-exists never sleeps.
        self.sleep_range = sleep_range

        # Ensure log file exists and contains a valid JSON list.
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not log_file.exists():
            self.fs.write_json(log_file, [])

    def update(self):
        pass

    # ------------------------------------------------------------
    # DOWNLOAD HELPER — the shared implementation. apply_update()
    # is a thin wrapper around this; other datasources call it
    # directly with their own dest_dir.
    # ------------------------------------------------------------
    def download_file(
        self,
        url: str,
        dest_dir: str | Path,
        filename: str | None = None,
        sleep_range: tuple | None = None,
    ) -> Path:
        """Download `url` into `dest_dir`, preserving the original
        filename unless one is given. Skips the download if the
        file already exists. Returns the Path.

        sleep_range, e.g. (5, 10), pauses for a random
        5-10s before the download (politeness pacing for
        sweeps). Falls back to self.sleep_range when not
        given. No pause is taken on a skip-if-exists.

        No log write, no record — the caller owns the log.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        fname = filename or filename_from_url(url, url_id(url))
        dest_path = dest_dir / fname

        if dest_path.exists():
            return dest_path

        pause = sleep_range if sleep_range is not None else self.sleep_range
        if pause is not None:
            time.sleep(random.uniform(pause[0], pause[1]))

        dest_path, _content_type = download_stream(url, str(dest_path))
        return Path(dest_path)

    # ------------------------------------------------------------
    # FETCH (PURE TASK SELECTION — no download, no log write)
    # ------------------------------------------------------------
    def fetch(
        self,
        mode: str,
        url: str,
        filename: str | None = None,
    ) -> List[IngestionTask]:

        if mode != "single_file":
            raise ValueError(f"Unsupported mode: {mode}")

        if not url:
            raise ValueError("need to provide url")

        # No download here — apply_update() does it. The
        # filename override is carried in metadata for apply.
        task: IngestionTask = {
            "id": url_id(url),
            "status": "pending",
            "metadata": {
                "url": url,
                "title": filename or filename_from_url(url, url),
                "filename": filename,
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

        dest_dir = Path(self.base_dir) / self.context.task_id
        fpath = self.download_file(
            url,
            dest_dir,
            filename=metadata.get("filename"),
        )

        metadata.update({
            "id": self.context.task_id,
            "filepath": str(fpath).replace(str(self.base_dir), "./").lstrip("/"),
            "filename": fpath.name,
            "size_bytes": fpath.stat().st_size,
            "downloaded": True,
        })

        # No manual log write: finalize() writes the item record
        # from context.metadata.
        return metadata

    def _reprs_for(self, apply_result: Any = None) -> Dict[str, str]:
        meta = self.context.metadata
        if meta.get("url"):
            return {"file": meta["url"]}
        return {}
