"""AudioReprMixin — for datasources whose log records carry
an audio representation (House, Earnings).

This is NOT in DataSourceBase: YT/Web audio datasources don't
need it. Mix it in above the base:

    class HouseDataSource(AudioReprMixin, DataSourceBase):
        repr_slots = ["audio", "audio_id"]

Expects the host to provide, as House/Earnings already do:
- self.ds_audio_yt / self.ds_audio_web, each with
  run(mode="single_video", url=...), transcribe(url),
  get_url_info(url) -> {"id": ..., "fpath_audio": ...}
- DataSourceBase's retrieve_log / get_repr / set_repr /
  _metadata_extension hook.
"""
from typing import Any, Dict


class AudioReprMixin:
    repr_slots = ["audio", "audio_id"]

    def _metadata_extension(self, log_record):
        # Kept separate from any subclass extension that also
        # adds has_transcript etc.: if a subclass overrides this
        # too, it should call super()._metadata_extension().
        return {
            "has_audio_repr": self.has_repr(log_record["id"], "audio"),
            "has_audio_id": self.has_repr(log_record["id"], "audio_id"),
        }

    def get_repr_audio(self, event_id):
        return self.get_repr(event_id, "audio")

    def add_repr_audio(self, transcript_id, value):
        return self.set_repr(transcript_id, "audio", value)

    def update_audio_repr(self, event_id, url_audio):
        return self.set_repr(event_id, "audio", url_audio)

    def process_audio(self, transcript_id, transcribe=False):
        log_record = self.retrieve_log({"id": transcript_id})
        if not log_record:
            raise ValueError("transcript id not found")

        log_meta = self.get_log_metadata(log_record)
        if not log_meta["has_audio_repr"]:
            return None

        link_audio = log_meta["_reprs"]["audio"]
        ds_audio = self.ds_audio_yt if "youtube" in link_audio else self.ds_audio_web

        ds_audio.run(mode="single_video", url=link_audio)
        if transcribe:
            ds_audio.transcribe(link_audio)
        audio_info = ds_audio.get_url_info(link_audio)
        if audio_info.get("fpath_audio"):
            self.set_repr(transcript_id, "audio_id", audio_info["id"])
        return audio_info
