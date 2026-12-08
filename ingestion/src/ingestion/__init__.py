# ingestion/__init__.py — v2
# Changes vs the old init:
# - FolderDestination removed: destination.py is gone, the base
#   no longer uses a destination (subclasses place files in
#   apply_update()). Any code still importing FolderDestination
#   will fail loudly instead of silently doing nothing.
# - dense16 moved: it now lives in .core.logs, not .core.base.
# - Added v2 exports: AudioReprMixin, LogRecord, IndexRecord,
#   Adapter, make_item_record, url_id, sanitize_filename.

from .core.base import DataSourceBase
from .core.context import ApprovalState, UpdateContext
from .core.logs import dense16, make_event_entry, make_item_record
from .core.audio_repr import AudioReprMixin
from .core.types import (
    Adapter,
    DestinationInfo,
    EventLogEntry,
    IndexRecord,
    IngestionTask,
    LogRecord,
    TaskStatus,
)
from .core.utils import sanitize_filename, url_id
from .sources.datasource_yt_audio import YouTubeAudioAdapter, DataSourceYoutubeAudio
from .sources.datasource_web_audio import DataSourceWebAudio
from .sources.datasource_web_byte import DataSourceWebByte
from .sources.datasource_earnings_transcript import DataSourceEarningsTranscript, StockAnalysisAdapter, extract_tickers_by_date
from .sources.datasource_congress_house_transcripts import DataSourceCongressHouseTranscripts, HouseTranscriptsAdapter
from .sources.datasource_congress_senate_transcripts import DataSourceCongressSenateTranscripts, SenateTranscriptsAdapter

from .sources.datasource_scotus import DataSourceScotus, ScotusOralArgumentAdapter



__all__ = [
    "DataSourceBase",
    "ApprovalState",
    "UpdateContext",
    "IngestionTask",
    "DestinationInfo",
    "TaskStatus",
    "LogRecord",
    "IndexRecord",
    "EventLogEntry",
    "Adapter",
    "dense16",
    "make_item_record",
    "make_event_entry",
    "AudioReprMixin",
    "url_id",
    "sanitize_filename",
    "YouTubeAudioAdapter",
    "DataSourceYoutubeAudio",
    "DataSourceWebAudio",
    "DataSourceEarningsTranscript",
    "StockAnalysisAdapter",
    "DataSourceCongressHouseTranscripts",
    "HouseTranscriptsAdapter",
    "extract_tickers_by_date",
    "DataSourceWebByte",
    "DataSourceScotus",
    "ScotusOralArgumentAdapter",
    "DataSourceCongressSenateTranscripts",
    "SenateTranscriptsAdapter",
]
