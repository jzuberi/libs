from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Any, Callable
import os, sys
import re
import shutil

from pathlib import Path
from datetime import date
import json


from ingestion import DataSourceBase
from ingestion.core.audio_repr import AudioReprMixin
from ingestion.sources.congress_transcript import CongressTranscriptMixin
from ingestion.core.types import IngestionTask

from file_ops import FileOps, jsonable, list_files
from file_ops.utils import normalize_transcript_text

home_dir = '/Users/pense/projects/'
path_home_dir = Path(home_dir)
fs = FileOps(path_home_dir)

# ------------------------------------------------------------
# Title normalization (hearing titles arrive ALL CAPS from
# congress.gov). Title-case: capitalize each word's first letter,
# except minor words (short articles / conjunctions /
# prepositions), which stay lowercase. The first word is always
# capitalized, "I" is always capitalized, and known acronyms stay
# all-caps. Idempotent.
#
# Why minor words, not pure length: a length rule would wrongly
# lowercase short content words like "Act" (Patriot Act), "War",
# "Tax". The minor-words set is the standard title-case set, all
# 3 letters or fewer. Extend MINOR_WORDS / ACRONYMS as new words
# show up in titles.
# ------------------------------------------------------------
MINOR_WORDS = {
    "a", "an", "the",
    "and", "but", "or", "nor", "for", "so", "yet",
    "as", "at", "by", "in", "of", "on", "to", "up",
    "via", "per", "vs",
}

ACRONYMS = {
    "USA", "US", "UK", "EU", "UN", "NATO", "ASEAN", "USMCA",
    "FBI", "CIA", "DOJ", "DHS", "DOD", "IRS", "EPA", "FDA",
    "SEC", "FCC", "FTC", "NASA", "NSA", "TSA", "ICE", "ATF",
    "DEA", "DEI", "CDC", "NIH", "FEMA", "SBA", "VA", "HUD", "DOE",
    "DOT", "HHS", "OMB", "GAO", "CBO", "CRS", "COVID", "AI",
    "GPS", "DNA", "CJIS", "CFIUS", "CISA", "CBP", "USCIS",
    "FAA", "FERC", "FINRA", "MSRB", "NVRA", "OSHA", "NHTSA",
    "CFPB", "CFTC", "FECA", "FLSA", "ERISA", "FERPA", "PPRA",
    "EBSA", "NAHLN", "SRMA", "VBA", "VHA", "VISN", "BIE",
    "EHR", "EHRM", "USAID", "USDA", "CCP", "PRC", "CPC",
    "DNC", "RNC", "JFK", "MLK", "DOGE", "IP", "IRA", "ISS",
    "NCAA", "NIL", "NLRB", "NPR", "PBS", "NGO", "TBI",
    "UAS", "WIOA", "CTE", "SBIR", "STTR", "SBLC", "CEASE",
    "ACES", "ALS", "AAM", "CDL", "EAP", "FL", "TX", "GA", "II", "III", "IV",
}

# Words whose correct casing is neither all-caps nor title case,
# so neither ACRONYMS nor the default rule can fix them:
# FirstNet is a camelCase brand, LERs keeps a lowercase s.
# Checked on the lowercased core.
EXACT_CASE = {
    "firstnet": "FirstNet",
    "lers": "LERs",
}

# Matching surrounding quote pairs to strip. Only a pair that
# opens AND closes the title is removed; inner quotes (like the
# apostrophe in "Court's") are untouched. Repeatedly, so a
# double-wrapped title loses both layers.
QUOTE_PAIRS = {
    "\u201c": "\u201d",  # curly double
    '"': '"',            # straight double
    "\u2018": "\u2019",  # curly single
    "'": "'",            # straight single
    "\u00ab": "\u00bb",  # guillemet
}


def _strip_surrounding_quotes(s):
    s = s.strip()
    stripped = True
    while stripped:
        stripped = False
        for open_q, close_q in QUOTE_PAIRS.items():
            if len(s) >= 2 and s.startswith(open_q) and s.endswith(close_q):
                s = s[1:-1].strip()
                stripped = True
                break
    return s


def _title_word(word, is_first):
    # Hyphenated: each part gets the rule, but the first part is
    # always capitalized ("RE-ELECTION" -> "Re-Election").
    if "-" in word:
        parts = word.split("-")
        return "-".join(
            _title_word(p, is_first=(is_first and i == 0))
            for i, p in enumerate(parts)
        )
    # Split off leading/trailing punctuation; casing applies to
    # the alphabetic core only.
    m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9][A-Za-z0-9']*)([^A-Za-z0-9]*)$", word)
    if not m:
        return word
    pre, core, post = m.groups()
    if core.upper() in ACRONYMS:
        return pre + core.upper() + post
    if core.lower() in EXACT_CASE:
        return pre + EXACT_CASE[core.lower()] + post
    # Fiscal-year words: "Fy26" -> "FY26" (the digits stop the
    # acronym check from matching, and title-casing gives "Fy26").
    m_fy = re.match(r"(?i)^fy(\d+)$", core)
    if m_fy:
        return pre + "FY" + m_fy.group(1) + post
    if core.upper() == "I":
        return pre + "I" + post
    if is_first or core.lower() not in MINOR_WORDS:
        return pre + core[:1].upper() + core[1:].lower() + post
    return pre + core.lower() + post


def normalize_title(title):
    """Title-case a hearing title. Strips surrounding quotes
    first, then title-cases. Idempotent."""
    if not title:
        return title
    title = _strip_surrounding_quotes(title)
    words = title.split()
    return " ".join(_title_word(w, i == 0) for i, w in enumerate(words))


# process_audio routes on "youtube" in the URL (yt-dlp path) vs
# anything else (web path), so a youtu.be short link would be
# misrouted to the web downloader. Canonicalize short links to
# the full watch form everywhere a URL enters the repr.
_YOUTUBE_SHORT_RE = re.compile(r"https?://youtu\.be/([A-Za-z0-9_-]+)")


def _normalize_youtube_url(url):
    if not isinstance(url, str):
        return ''
    url = url.strip()
    m = _YOUTUBE_SHORT_RE.match(url)
    if m:
        return f"https://www.youtube.com/watch?v={m.group(1)}"
    return url


class HouseTranscriptsAdapter:
    name = "house"

    def __init__(
        self,
        base_url: str = "https://www.congress.gov",
        index_table_selector: str = "table.browse-committee-hearingTranscripts",
        text_suffix: str = "/text",
    ):
        self.base_url = base_url.rstrip("/")
        self.index_table_selector = index_table_selector
        self.text_suffix = text_suffix

    def describe(self) -> Dict[str, Any]:
        return {
            "name": "house",
            "base_url": self.base_url,
        }

    

    # ------------------------------------------------------------
    # PARSE INDEX (public)
    # ------------------------------------------------------------
    def parse_index(self, html: str) -> List[Dict[str, Any]]:
        if not html:
            return []

        soup = BeautifulSoup(html, "html.parser")
        table = soup.select_one(self.index_table_selector)
        if not table:
            return []

        items: List[Dict[str, Any]] = []

        for row in table.select("tbody tr[role='row']"):
            cells = row.find_all("td")
            if len(cells) < 5:
                continue

            # Event ID + detail URL
            event_cell = cells[0]
            link = event_cell.find("a", href=True)
            if not link:
                continue

            try:
                event_id = int(event_cell.get("data-text"))
            except Exception:
                try:
                    event_id = int(link.get_text(strip=True).split()[-1])
                except Exception:
                    continue

            rel = link["href"]
            detail_url = (
                f"{self.base_url}{rel}"
                if rel.startswith("/")
                else rel
            )

            # Date
            date_str = cells[1].get_text(strip=True)
            try:
                date_obj = datetime.strptime(date_str, "%m/%d/%Y").date()
            except Exception:
                continue

            # Title
            title = cells[2].get_text(strip=True)

            # Committee
            committee_cell = cells[3]
            committee_link = committee_cell.find("a")
            committee = (
                committee_link.get_text(strip=True)
                if committee_link
                else committee_cell.get_text(strip=True)
            )

            # Related items
            related_items: List[Dict[str, str]] = []
            for a in cells[4].find_all("a", href=True):
                label = a.get_text(strip=True)
                rel = a["href"]
                url = (
                    f"{self.base_url}{rel}"
                    if rel.startswith("/")
                    else rel
                )
                related_items.append({"label": label, "url": url})

            items.append({
                "event_id": event_id,
                "date": date_obj,
                "title": title,
                "committee": committee,
                "detail_url": detail_url,
                "related_items": related_items,
            })

        return items

    # ------------------------------------------------------------
    # INTERNAL: PARSE EVENT PAGE
    # ------------------------------------------------------------
    def _parse_event_page(self, html: str) -> Dict[str, Any]:
        if not html:
            return {}

        soup = BeautifulSoup(html, "html.parser")

        # Title
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 else None

        # Overview table
        overview_table = soup.select_one("div.overview table.standard01")
        committee = None
        subcommittee = None
        date_obj = None
        location = None
        committee_website = None
        transcript_url = None

        if overview_table:
            for row in overview_table.select("tr"):
                header = row.find("th")
                value = row.find("td")
                if not header or not value:
                    continue

                label = header.get_text(strip=True).lower()

                if label == "committee:":
                    link = value.find("a")
                    committee = link.get_text(strip=True) if link else value.get_text(strip=True)

                elif label == "subcommittee:":
                    subcommittee = value.get_text(strip=True)

                elif label == "date:":
                    try:
                        date_obj = datetime.strptime(value.get_text(strip=True), "%m/%d/%Y").date()
                    except Exception:
                        pass

                elif label == "location:":
                    location = value.get_text(strip=True)

                elif label == "website:":
                    link = value.find("a")
                    committee_website = link["href"] if link else None

                elif label == "transcript:":
                    link = value.find("a", href=True)
                    if link:
                        rel = link["href"]
                        transcript_url = (
                            f"{self.base_url}{rel}"
                            if rel.startswith("/")
                            else rel
                        )

        # Video
        video_info = {}
        iframe = soup.select_one("section.videos iframe")
        if iframe and iframe.has_attr("src"):
            embed_url = iframe["src"]
            video_id = embed_url.split("/embed/")[-1].split("?")[0]
            youtube_url = f"https://www.youtube.com/watch?v={video_id}"

            video_info = {
                "title": iframe.get("title"),
                "youtube_url": youtube_url,
                "embed_url": embed_url,
            }

        # Supporting docs
        supporting_docs: List[Dict[str, Any]] = []
        for li in soup.select("section.supportingDocs ul.plain li"):
            pdf_link = li.find("a", href=True)
            pdf_url = None
            pdf_label = None

            if pdf_link:
                rel = pdf_link["href"]
                pdf_url = (
                    f"{self.base_url}{rel}"
                    if rel.startswith("/")
                    else rel
                )
                pdf_label = pdf_link.get_text(strip=True)

            description = li.get_text(" ", strip=True)
            if pdf_label:
                description = description.split(pdf_label)[0].strip()

            added_span = li.find("span")
            added_timestamp = added_span.get_text(strip=True) if added_span else None

            supporting_docs.append({
                "description": description,
                "pdf_url": pdf_url,
                "pdf_label": pdf_label,
                "added_timestamp": added_timestamp,
            })

        return {
            "title": title,
            "committee": committee,
            "subcommittee": subcommittee,
            "date": date_obj,
            "location": location,
            "committee_website": committee_website,
            "transcript_url": transcript_url,
            "video_info": video_info,
            "supporting_docs": supporting_docs,
        }

    # ------------------------------------------------------------
    # INTERNAL: PARSE TRANSCRIPT PAGE
    # ------------------------------------------------------------
    def _parse_transcript_page(self, html: str) -> Dict[str, Any]:
        if not html:
            return {}

        soup = BeautifulSoup(html, "html.parser")

        header = soup.select_one("h2.primary")
        transcript_title = header.get_text(" ", strip=True) if header else None

        audio_link = soup.select_one("a[aria-label='Listen']")
        audio_listen_url = audio_link["href"] if audio_link and audio_link.has_attr("href") else None

        pdf_link = soup.select_one("div.cdg-summary-wrapper a[href]")
        transcript_pdf_url = None
        if pdf_link:
            rel = pdf_link["href"]
            transcript_pdf_url = (
                f"{self.base_url}{rel}"
                if rel.startswith("/")
                else rel
            )

        pre = soup.select_one("pre")
        transcript_text = pre.get_text("\n", strip=True) if pre else None

        return {
            "transcript_title": transcript_title,
            "transcript_text": transcript_text,
            "transcript_pdf_url": transcript_pdf_url,
            "audio_listen_url": audio_listen_url,
        }

    # ------------------------------------------------------------
    # PARSE DETAIL (public)
    # ------------------------------------------------------------
    def _extract_transcript_url(self, soup):
        """
        Extract transcript URL from the event page <table class="standard01">.
        If not found, fall back to canonical URL or canonical + '/text'.
        """
    
        # ------------------------------------------------------------
        # 1. Primary: find transcript link in the table
        # ------------------------------------------------------------
        for tr in soup.select("table.standard01 tr"):
            th = tr.find("th")
            if not th:
                continue
    
            label = th.get_text(strip=True)
            if "Transcript" in label:
                a = tr.find("a", href=True)
                if a:
                    href = a["href"]
                    if href.startswith("/"):
                        return f"https://www.congress.gov{href}"
                    return href
    
        # ------------------------------------------------------------
        # 2. Fallback: use canonical URL
        # ------------------------------------------------------------
        canonical = soup.find("link", rel="canonical")
        if canonical and canonical.get("href"):
            base = canonical["href"].rstrip("/")
    
            # If canonical already ends with /text, use it directly
            if base.endswith("/text"):
                return base
    
            # Otherwise append /text
            return f"{base}/text"
    
        return None


        
    def parse_detail(
        self,
        event_html: str,
        discovery: Dict[str, Any],
        fetch_fn: Callable,
    ) -> Dict[str, Any]:
    
        if not event_html:
            raise ValueError("Event HTML is empty")
    
        soup = BeautifulSoup(event_html, "html.parser")
    
        # ------------------------------------------------------------
        # INTERNAL: Extract transcript URL from the event page
        # ------------------------------------------------------------
        transcript_url = self._extract_transcript_url(soup)
        if not transcript_url:
            
            raise ValueError("Transcript URL missing from event page")
    
        # Fetch transcript HTML
        transcript_html = fetch_fn(transcript_url)
        if not transcript_html:
            raise ValueError(f"Failed to fetch transcript page: {transcript_url}")
    
        # Parse event metadata (your existing internal method)
        event_meta = self._parse_event_page(event_html)
    
        # Parse transcript metadata (your existing internal method)
        transcript_meta = self._parse_transcript_page(transcript_html)
    
        # Merge everything
        return {
            **discovery,
            "subcommittee": event_meta.get("subcommittee"),
            "location": event_meta.get("location"),
            "committee_website": event_meta.get("committee_website"),
            "video_info": event_meta.get("video_info"),
            "supporting_docs": event_meta.get("supporting_docs"),
            "transcript_title": transcript_meta.get("transcript_title"),
            "transcript_text": transcript_meta.get("transcript_text"),
            "transcript_pdf_url": transcript_meta.get("transcript_pdf_url"),
            "audio_listen_url": transcript_meta.get("audio_listen_url"),
            "transcript_url": transcript_url,
        }



    # ------------------------------------------------------------
    # NORMALIZE (public)
    # ------------------------------------------------------------
    def normalize(self, discovery: Dict[str, Any], detail: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "event_id": discovery["event_id"],
            "source_url": discovery["detail_url"],
            "title": normalize_title(discovery["title"]),
            "date": discovery["date"],
            "committee": discovery["committee"],
            "subcommittee": detail.get("subcommittee"),
            "location": detail.get("location"),
            "related_items": discovery.get("related_items", []),
            "committee_website": detail.get("committee_website"),
            "video_info": detail.get("video_info",{}),
            "supporting_docs": detail.get("supporting_docs", []),
            "transcript_title": detail.get("transcript_title"),
            "transcript_text": detail.get("transcript_text"),
            "transcript_text_url": detail.get("transcript_url"),
            "transcript_pdf_url": detail.get("transcript_pdf_url"),
            "audio_listen_url": detail.get("audio_listen_url"),
            "summary": f"{discovery['committee']} hearing on {discovery['date']}",
        }


class DataSourceCongressHouseTranscripts(CongressTranscriptMixin, AudioReprMixin, DataSourceBase):
    """
    Ingestion subclass for House hearing transcripts.
    Clean + minimal version:
    - fetch(): discovery + task selection
    - apply_update(): ingest ONE hearing, save normalized only

    Migrated to DataSourceBase v2. Natural id is the Congress
    event_id (int) — kept as-is so existing log files stay
    readable. Audio handling comes from AudioReprMixin.
    """
    repr_slots = ["audio", "audio_id"]

    def __init__(
        self,
        name: str,
        adapter: Any,            # HouseHearingsAdapter
        get_url_fn,              # HTTP fetcher: must accept ONLY (url)
        ds_audio_yt,
        ds_audio_web,
        log_path: str,
        index_path: str,  # persistent index store
        base_dir: str,           # where normalized files go
        fs: Any = None,
        config: Dict[str, Any] = None,
    ):
        super().__init__(
            name=name,
            log_path=log_path,
            index_path=index_path,
            fs=fs or globals()["fs"],
            adapter=adapter,
            config=config,
        )

        self.ds_audio_yt = ds_audio_yt
        self.ds_audio_web = ds_audio_web
        self.get_url_fn = get_url_fn
        self.base_dir = Path(base_dir)

    def update(self, max_tasks=5):

        self.run(
            mode="refresh_index",
        )

        results = self.run(
            mode="incremental",
            max_tasks=max_tasks
        )

        return results

    # get_repr_audio / process_audio / update_audio_repr come
    # from AudioReprMixin.

    def _reprs_for(self, apply_result=None):
        # At finalize time normalized.json has just been written
        # by apply_update(), so the audio URL is available here.
        # This replaces the old ingest_log override.
        url_audio = self.get_repr_audio_from_norm(self.context.task_id)
        return {"audio": url_audio} if url_audio else {}

    def _metadata_extension(self, log_record):
        ext = super()._metadata_extension(log_record)
        event_id = str(log_record['id'])
        fpath_hearing = self.base_dir / event_id / "normalized.json"
        ext["has_transcript"] = fpath_hearing.exists()
        return ext

    def get_repr_audio_from_norm(self, event_id):

        dpath_event = self.base_dir / str(event_id)
        fpath_norm = dpath_event / 'normalized.json'

        has_normalized_json = fpath_norm in list_files(dpath_event)

        if has_normalized_json:
            norm = self.fs.read_json(fpath_norm)

            try:
                url_audio = norm.get('video_info', {}).get('youtube_url', '')

                if isinstance(url_audio, str) and url_audio:
                    return _normalize_youtube_url(url_audio)
            except Exception:
                pass

        # Fallback: hand-maintained video links, for the many
        # House hearings whose congress.gov page carries no video.
        # The scraped video_info wins when present; this only
        # fills gaps. The log's _reprs (written at ingest via
        # _reprs_for) is the single source of truth downstream —
        # this method is the ingest-time resolver, not a live
        # read path.
        return self._manual_video_url(event_id)

    def _manual_video_url(self, event_id):
        """YouTube URL for one event from the hand-maintained
        video_links.json ({event_id: youtube_url}), '' when the
        file or the entry is missing. Lives at
        <data dir>/video_links.json — next to, not inside, the
        hearings dir — so a re-ingest (which rewrites
        normalized.json) can never clobber it. Keys are strings;
        House event ids are ints, so the lookup is str()."""
        fpath_links = Path(self.base_dir).parent / "video_links.json"
        if not fpath_links.exists():
            return ''
        try:
            links = json.loads(fpath_links.read_text(encoding="utf-8"))
        except Exception:
            return ''
        url = links.get(str(event_id), '')
        if not isinstance(url, str) or not url:
            return ''
        return _normalize_youtube_url(url)



    # ------------------------------------------------------------
    # INTERNAL: ensure index store exists
    # ------------------------------------------------------------
    def _ensure_index_store(self):
        path = Path(self.index_path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fs.write_json(path, [])  # initialize empty index list

    def _ensure_log_store(self):
        path = Path(self.log_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if not path.exists():
            self.fs.write_json(path, [])
            return

        # file exists: ensure valid JSON
        try:
            with path.open("r", encoding="utf-8") as f:
                json.load(f)
        except json.JSONDecodeError:
            self.fs.write_json(path, [])

    def get_hearing_info(self, event_id: str = None):

        if event_id is not None:

            fpath_hearing = self.base_dir / str(event_id) / 'normalized.json'

            h = self.fs.read_json(fpath_hearing)

            if h:

                return(h)

            else:
                raise ValueError(f"No record for event_id")

        raise ValueError(f"Need event_id")


    # ------------------------------------------------------------
    # FETCH (PURE TASK SELECTION)
    # ------------------------------------------------------------
    
    def fetch(self, mode="incremental", max_tasks=1, **kwargs) -> List[IngestionTask]:
        """
        Default behavior:
            - DO NOT scrape index_url
            - Load existing persistent index only
    
        New mode:
            - mode="refresh_index": scrape index_url, upsert, return []
        """
    
        self._ensure_index_store()
        self._ensure_log_store()
    
        # ------------------------------------------------------------
        # MODE: refresh_index → scrape + upsert + return no tasks
        # ------------------------------------------------------------
        if mode == "refresh_index":

            index_html = self.get_url_fn(self.config["index_url"])

            new_records = self.adapter.parse_index(index_html)

            # IndexRecord shape: id is the event_id, source_url
            # is canonical; committee/detail/related live in
            # metadata. Date is stored as an ISO string.
            index_records = []
            for rec in new_records:
                d = rec.get("date")
                if isinstance(d, date):
                    d = d.isoformat()
                index_records.append({
                    "id": rec["event_id"],
                    "title": normalize_title(rec["title"]),
                    "date": d,
                    "source_url": rec["detail_url"],
                    "metadata": {
                        "event_id": rec["event_id"],
                        "committee": rec.get("committee"),
                        "detail_url": rec["detail_url"],
                        "related_items": rec.get("related_items", []),
                    },
                })

            self.upsert_index_records(index_records)
            return []


        # ------------------------------------------------------------
        # DEFAULT: load existing index only
        # ------------------------------------------------------------

        # read_index() handles both the v2 list form and legacy
        # records (event_id/detail_url top-level).
        index_records = [self._discovery(r) for r in self.read_index()]

        # Load existing ingested IDs
        existing_ids = {log["id"] for log in self.retrieve_logs()}

        # Compute unprocessed
        unprocessed = [r for r in index_records if r["event_id"] not in existing_ids]

        # Sort newest first
        unprocessed.sort(key=lambda r: r["date"], reverse=True)

        # ------------------------------------------------------------
        # Existing modes
        # ------------------------------------------------------------
        if mode == "full_index":
            return []

        if mode == "single_item":
            event_id = kwargs.get("event_id")
            # Compare as str: index/log ids can be int 74264
            # or str "74264" depending on how they were stored,
            # and == would miss the match.
            rec = next(
                (r for r in index_records
                 if str(r["event_id"]) == str(event_id)),
                None,
            )
            if rec is None:
                # Fall back to the log: an event that was already
                # ingested may no longer be in the index (the
                # index page only lists recent hearings), but its
                # log metadata already has every discovery field
                # apply_update() needs.
                log = next(
                    (l for l in self.retrieve_logs()
                     if str(l["id"]) == str(event_id)),
                    None,
                )
                if log is None:
                    raise ValueError(
                        f"Event {event_id} not found in index or log"
                    )
                rec = self._discovery({
                    "event_id": log["id"],
                    "date": log["metadata"].get("date"),
                    "title": log["metadata"].get("title"),
                    "committee": log["metadata"].get("committee"),
                    "detail_url": log["metadata"].get("detail_url"),
                    "related_items": log["metadata"].get("related_items", []),
                })
            return [self._make_task(rec)]

        if mode == "incremental":
            return [self._make_task(r) for r in unprocessed[:max_tasks]]

        raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def _discovery(record):
        """Normalize a v2 IndexRecord or a legacy index record
        to the discovery dict apply_update() expects."""
        meta = record.get("metadata") or {}
        event_id = record.get("event_id") or record.get("id")
        # Normalize "74264" -> 74264: log ids are ints, and an
        # int/str mismatch would make incremental re-ingest an
        # already-logged event (and single_item miss it).
        if isinstance(event_id, str) and event_id.isdigit():
            event_id = int(event_id)
        return {
            "event_id": event_id,
            "date": record.get("date"),
            "title": record.get("title"),
            "committee": record.get("committee") or meta.get("committee"),
            "detail_url": record.get("detail_url") or record.get("source_url"),
            "related_items": record.get("related_items") or meta.get("related_items", []),
        }


    # ------------------------------------------------------------
    # TASK BUILDER
    # ------------------------------------------------------------
    def _make_task(self, record):
        # record is a discovery dict (see _discovery).
        # Task/log id is the Congress event_id (int) — kept
        # as-is so existing log files stay readable.
        event_id = record["event_id"]
        return {
            "id": event_id,
            "status": "pending",
            "metadata": record
        }


    # ------------------------------------------------------------
    # APPLY (REAL INGESTION)
    # ------------------------------------------------------------
    
    def apply_update(self):
        metadata = self.context.metadata
    
        detail_url = metadata["detail_url"]
        event_id = metadata["event_id"]
        event_dir = Path(str(self.base_dir / str(event_id)))
    
        # ------------------------------------------------------------
        # CLEAN OLD ARTIFACTS
        # ------------------------------------------------------------
        if event_dir.exists():
            for child in event_dir.iterdir():
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    shutil.rmtree(child)
        else:
            event_dir.mkdir(parents=True, exist_ok=True)
    
        # ------------------------------------------------------------
        # FETCH EVENT HTML
        # ------------------------------------------------------------

        print(detail_url)

        event_html = self.get_url_fn(
            detail_url
        )
    
        # Parse detail
        detail = self.adapter.parse_detail(
            event_html, 
            metadata, 
            self.get_url_fn
        )
    
        # Normalize
        normalized = self.adapter.normalize(metadata, detail)

        # Log description comes from the normalized summary
        # ("<committee> hearing on <date>").
        metadata["description"] = normalized.get("summary", "")

        # Raw transcript first, from the PRISTINE text — never
        # modified: the copy the working normalized.json is
        # restored from. Written once; never overwritten, so a
        # bad migration can never destroy the original text.
        raw_path = event_dir / "raw_transcript.txt"
        raw_text = normalized.get("transcript_text")
        if raw_text is not None and not raw_path.exists():
            raw_path.write_text(raw_text, encoding="utf-8")

        # Then normalize the WORKING copy, so every consumer —
        # engine, generators, repair — sees clean text from
        # birth, and no per-project migration is ever needed
        # again for new ingests. The normalizer lives in
        # file_ops.utils, shared by every datasource.
        if normalized.get("transcript_text"):
            normalized["transcript_text"] = normalize_transcript_text(
                normalized["transcript_text"]
            )

        # Save normalized only
        self.fs.write_json(event_dir / "normalized.json", jsonable(normalized))
    
        return {
            "id": event_id,
            "event_id": event_id,
            "event_dir": str(event_dir),
            "detail_url": detail_url,
            "transcript_url": detail["transcript_url"],
        }
