from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Any, Callable
import os, sys
import re

from pathlib import Path
from datetime import date
import json


from ingestion import DataSourceBase
from ingestion.core.audio_repr import AudioReprMixin
from ingestion.core.types import IngestionTask

from file_ops import FileOps, jsonable, list_files
from file_ops.utils import normalize_transcript_text

home_dir = '/Users/pense/projects/'
path_home_dir = Path(home_dir)
fs = FileOps(path_home_dir)

# ------------------------------------------------------------
# Senate hearing transcripts (congress.gov).
#
# Structure verified live 2026-11-22 on the 119th-Congress list
# and two hearing pages (S.Hrg.119-214 Agriculture, S.Hrg.119-450
# Judiciary). Same bones as the House datasource, four
# differences that shape this file:
#
# 1. The id is the LC code, not a number. Senate event pages are
#    senate-event/LC75039/text. The hearing number (S.Hrg.119-214)
#    is NOT a unique key: multi-part hearings (S.Hrg.119-75
#    Part 5/6/8) share one number. Log/task id is the LC id
#    (a string, e.g. "LC75039").
# 2. The list links go STRAIGHT to the /text page. There is no
#    separate detail page with a Transcript row to click (the bare
#    detail URL redirects to /text), so parse_detail is a single
#    fetch, not the House two-fetch flow.
# 3. NO video on the pages. No YouTube iframe, no videos section,
#    no supporting-docs section. video_info is always {} in the
#    scraped record. Audio comes from hand-maintained YouTube
#    links instead: data_senate/video_links.json, {LC id:
#    youtube_url}, consulted as a fallback by
#    get_repr_audio_from_norm (and stored on the log repr at
#    ingest via _reprs_for, like House). The page's "Listen"
#    control is a ReadSpeaker text-to-speech endpoint, NOT hearing
#    audio — captured as readspeaker_url for reference and
#    deliberately NOT wired to the audio repr. Links added after
#    ingest are applied with the standalone apply_video_links()
#    helper (it calls ds.update_audio_repr); the read path never
#    consults the links file live — the log's _reprs is the
#    single source of truth for reprs.
# 4. The overview has no Subcommittee or Location rows; it has
#    Committee / Date / Website plus an optional Related Items
#    row. Column order on the list page: Hearing Number |
#    Hearing Date | Hearing Title | Committee | Related Items.
#
# Unverified, handled defensively: the list table's class
# (the House parser keys off table.browse-committee-hearing-
# Transcripts) — parse_index finds the table by its header
# text instead, with that selector as a fallback. The
# transcript block reads as a <pre> (same rendering as the
# House pages) but the tag was inferred from the rendered
# page, not read from raw source — if no <pre> is found,
# parse_detail raises loud rather than ingesting an empty
# transcript. The PDF label drifts ("PDF (3MB)" became
# "PDF (10MB)" within a day, href unchanged) — the parser
# matches the .pdf href, never the label.
#
# GPO lag: Senate transcripts appear on the list only after
# GPO publishes them, often months after the hearing. The
# incremental sweep (newest first, max_tasks=5) is the same
# as House; expect a thin stream, not a flood.
# ------------------------------------------------------------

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


# Senate-only title cleanup: some title cells carry the hearing
# number as a prefix ("S.Hrg. 119-156 — SEPARATING FACT FROM
# FICTION..."). It duplicates the hearing_number field, so strip
# it BEFORE normalize_title (which would mangle "S.Hrg." into
# "S.hrg."). Applied to the list title only; transcript_title
# ("Text: S.Hrg. ...") is kept as-is, like House.
_HEARING_PREFIX_RE = re.compile(r"^\s*S\.Hrg\.\s*\d+-\d+\s*[—–\-]\s*")


def _strip_hearing_prefix(title):
    if not title:
        return title
    return _HEARING_PREFIX_RE.sub("", title)


# List link hrefs look like
# /event/119th-congress/senate-event/LC75039/text
_LC_ID_RE = re.compile(r"senate-event/([^/]+)")


def _lc_id_from_href(href):
    if not href:
        return None
    m = _LC_ID_RE.search(href)
    return m.group(1) if m else None


# Hearing-number cell text looks like "S.Hrg.119-214" or
# "S.Hrg.119-75 Part 6". Returns (base number, part or None,
# congress or None). The base number is kept exactly as printed
# (including a leading zero, e.g. S.Hrg.119-055).
_HEARING_NUMBER_RE = re.compile(
    r"^(S\.Hrg\.\s*\d+-\d+)\s*(Part\s+\d+)?", re.IGNORECASE
)
_CONGRESS_RE = re.compile(r"S\.Hrg\.\s*(\d+)-", re.IGNORECASE)


def _parse_hearing_number(cell_text):
    text = (cell_text or "").strip()
    m = _HEARING_NUMBER_RE.match(text)
    if not m:
        return text or None, None, None
    hearing_number = re.sub(r"\s+", "", m.group(1))
    part = m.group(2) or None
    m_congress = _CONGRESS_RE.match(text)
    congress = int(m_congress.group(1)) if m_congress else None
    return hearing_number, part, congress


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


class SenateTranscriptsAdapter:
    name = "senate"

    def __init__(
        self,
        base_url: str = "https://www.congress.gov",
    ):
        self.base_url = base_url.rstrip("/")

    def describe(self) -> Dict[str, Any]:
        return {
            "name": "senate",
            "base_url": self.base_url,
        }

    # ------------------------------------------------------------
    # PARSE INDEX (public)
    # ------------------------------------------------------------
    def _find_index_table(self, soup):
        """The hearings table, found by its headers, not its
        class: the table's class was not verifiable from the
        live pages, so key off the header row ("Hearing Number"
        + "Hearing Date"). Falls back to the House selector in
        case the class does match after all."""
        for table in soup.find_all("table"):
            header_texts = [
                th.get_text(strip=True) for th in table.select("thead th")
            ]
            if not header_texts:
                first_row = table.select_one("tr")
                if first_row:
                    header_texts = [
                        c.get_text(strip=True)
                        for c in first_row.find_all(["th", "td"])
                    ]
            if "Hearing Number" in header_texts and "Hearing Date" in header_texts:
                return table
        return soup.select_one("table.browse-committee-hearingTranscripts")

    def parse_index(self, html: str) -> List[Dict[str, Any]]:
        if not html:
            return []

        soup = BeautifulSoup(html, "html.parser")
        table = self._find_index_table(soup)
        if not table:
            return []

        # Rows may or may not carry role="row"; take every row
        # with cells and skip the header (no <td> cells).
        rows = table.select("tbody tr") or table.select("tr")

        items: List[Dict[str, Any]] = []

        for row in rows:
            cells = row.find_all("td")
            if len(cells) < 5:
                continue

            # Hearing number + LC id + detail URL, all from the
            # first cell's link: href
            # /event/119th-congress/senate-event/LC75039/text.
            # The link goes straight to the /text page.
            number_cell = cells[0]
            link = number_cell.find("a", href=True)
            if not link:
                continue

            event_id = _lc_id_from_href(link["href"])
            if not event_id:
                continue

            hearing_number, part, congress = _parse_hearing_number(
                link.get_text(strip=True)
            )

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
            if not related_items:
                # Plain-text related items (e.g. "PN624-2"):
                # keep the label, no URL to follow.
                text = cells[4].get_text(strip=True)
                if text:
                    related_items.append({"label": text, "url": None})

            items.append({
                "event_id": event_id,
                "hearing_number": hearing_number,
                "part": part,
                "congress": congress,
                "date": date_obj,
                "title": title,
                "committee": committee,
                "detail_url": detail_url,
                "related_items": related_items,
            })

        return items

    # ------------------------------------------------------------
    # INTERNAL: PARSE TEXT PAGE (the /text page IS the detail
    # page — no separate event page, no Transcript link to
    # follow, no video, no supporting docs)
    # ------------------------------------------------------------
    def _parse_text_page(self, html: str) -> Dict[str, Any]:
        if not html:
            return {}

        soup = BeautifulSoup(html, "html.parser")

        # Overview table: find the table with a Committee row.
        # Rows are Committee / Date / Website / Related Items
        # (Related Items only when a nomination or bill is
        # attached). No Subcommittee or Location rows on Senate
        # pages.
        committee = None
        date_obj = None
        committee_website = None
        related_items_text = None

        for table in soup.find_all("table"):
            rows = table.select("tr")
            labels = {
                (r.find("th").get_text(strip=True).lower()
                 if r.find("th") else "")
                for r in rows
            }
            if "committee:" not in labels:
                continue
            for row in rows:
                header = row.find("th")
                value = row.find("td")
                if not header or not value:
                    continue
                label = header.get_text(strip=True).lower()
                if label == "committee:":
                    link = value.find("a")
                    committee = (
                        link.get_text(strip=True)
                        if link else value.get_text(strip=True)
                    )
                elif label == "date:":
                    try:
                        date_obj = datetime.strptime(
                            value.get_text(strip=True), "%m/%d/%Y"
                        ).date()
                    except Exception:
                        pass
                elif label == "website:":
                    link = value.find("a")
                    committee_website = link["href"] if link else None
                elif label == "related items:":
                    related_items_text = value.get_text(" ", strip=True)
            break

        # Transcript title: the h2 whose text starts with "Text:"
        # ("Text: S.Hrg. 119-214 — NOMINATION ..."). Which h2
        # carries class "primary" was not verifiable, so match
        # on the text, with h2.primary as a fallback.
        transcript_title = None
        for h2 in soup.find_all("h2"):
            text = h2.get_text(" ", strip=True)
            if text.startswith("Text:"):
                transcript_title = text
                break
        if transcript_title is None:
            header = soup.select_one("h2.primary")
            transcript_title = (
                header.get_text(" ", strip=True) if header else None
            )

        # Transcript text: the <pre> block. The tag was inferred
        # from the rendered page (one monospace block, preserved
        # line breaks, same as House) rather than read from raw
        # source — parse_detail raises if it is missing, so a
        # template change fails loud instead of ingesting empty.
        pre = soup.select_one("pre")
        transcript_text = pre.get_text("\n", strip=True) if pre else None

        # PDF: first link whose href ends .pdf. Never match on
        # the label ("PDF (3MB)" drifted to "PDF (10MB)" in a
        # day; the href is stable).
        transcript_pdf_url = None
        pdf_link = soup.select_one("a[href$='.pdf']")
        if pdf_link:
            rel = pdf_link["href"]
            transcript_pdf_url = (
                f"{self.base_url}{rel}"
                if rel.startswith("/")
                else rel
            )

        # "Listen" is a ReadSpeaker text-to-speech endpoint, NOT
        # hearing audio. Captured for reference only; nothing
        # below wires it to the audio repr.
        readspeaker_url = None
        for a in soup.find_all("a", href=True):
            if a.get_text(strip=True) == "Listen":
                href = a["href"]
                readspeaker_url = (
                    href if href.startswith("http")
                    else f"{self.base_url}{href}"
                    if href.startswith("/")
                    else href
                )
                break

        return {
            "committee": committee,
            "subcommittee": None,
            "date": date_obj,
            "location": None,
            "committee_website": committee_website,
            "related_items_text": related_items_text,
            "transcript_title": transcript_title,
            "transcript_text": transcript_text,
            "transcript_pdf_url": transcript_pdf_url,
            "readspeaker_url": readspeaker_url,
        }

    # ------------------------------------------------------------
    # PARSE DETAIL (public) — single fetch: the discovery
    # detail_url already IS the /text page.
    # ------------------------------------------------------------
    def parse_detail(
        self,
        text_html: str,
        discovery: Dict[str, Any],
    ) -> Dict[str, Any]:

        if not text_html:
            raise ValueError("Text page HTML is empty")

        page = self._parse_text_page(text_html)

        transcript_text = page.get("transcript_text")
        if not transcript_text:
            raise ValueError(
                f"No transcript text on the text page for "
                f"{discovery.get('event_id')}: the <pre> block "
                f"is missing (template change?) or the hearing "
                f"has no published transcript yet"
            )

        # Merge everything. The /text URL is both the detail
        # URL and the transcript URL.
        return {
            **discovery,
            "subcommittee": None,
            "location": None,
            "committee_website": page.get("committee_website"),
            "video_info": {},
            "supporting_docs": [],
            "transcript_title": page.get("transcript_title"),
            "transcript_text": transcript_text,
            "transcript_pdf_url": page.get("transcript_pdf_url"),
            "readspeaker_url": page.get("readspeaker_url"),
            "transcript_url": discovery["detail_url"],
        }

    # ------------------------------------------------------------
    # NORMALIZE (public)
    # ------------------------------------------------------------
    def normalize(self, discovery: Dict[str, Any], detail: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "event_id": discovery["event_id"],
            "hearing_number": discovery.get("hearing_number"),
            "part": discovery.get("part"),
            "congress": discovery.get("congress"),
            "source_url": discovery["detail_url"],
            "title": normalize_title(
                _strip_hearing_prefix(discovery["title"])
            ),
            "date": discovery["date"],
            "committee": discovery["committee"],
            "subcommittee": None,
            "location": None,
            "related_items": discovery.get("related_items", []),
            "committee_website": detail.get("committee_website"),
            "video_info": {},
            "supporting_docs": [],
            "transcript_title": detail.get("transcript_title"),
            "transcript_text": detail.get("transcript_text"),
            "transcript_text_url": detail.get("transcript_url"),
            "transcript_pdf_url": detail.get("transcript_pdf_url"),
            "audio_listen_url": None,
            "readspeaker_url": detail.get("readspeaker_url"),
            "summary": f"{discovery['committee']} hearing on {discovery['date']}",
        }


class DataSourceCongressSenateTranscripts(AudioReprMixin, DataSourceBase):
    """
    Ingestion subclass for Senate hearing transcripts.
    Clean + minimal version:
    - fetch(): discovery + task selection
    - apply_update(): ingest ONE hearing, save normalized only

    Migrated to DataSourceBase v2. Natural id is the congress.gov
    LC code (str, e.g. "LC75039") — the hearing number is not
    unique (multi-part hearings share one S.Hrg. number). Kept
    as a string; no int conversion anywhere (unlike House, whose
    event ids are ints).

    Audio: Senate transcript pages carry no video and no hearing
    audio — the only "Listen" control is a ReadSpeaker
    text-to-speech endpoint, which is NOT hearing audio and is
    deliberately not wired to the repr. Audio comes from
    hand-maintained YouTube links in data_senate/video_links.json
    ({LC id: youtube_url}): get_repr_audio_from_norm falls back
    to it when the scraped video_info is empty, _reprs_for stores
    the result on the log record at ingest, and links added after
    ingest are applied with the standalone apply_video_links()
    helper (ds.update_audio_repr). AudioReprMixin is still
    inherited so the class keeps the shared audio interface.
    """
    repr_slots = ["audio", "audio_id"]

    def __init__(
        self,
        name: str,
        adapter: Any,            # SenateTranscriptsAdapter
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
    # from AudioReprMixin. This replaces the old ingest_log override.

    def _reprs_for(self, apply_result=None):
        # At finalize time normalized.json has just been written
        # by apply_update(), so the audio URL is available here —
        # scraped video_info first (always empty for Senate), then
        # the hand-maintained video_links.json fallback, via
        # get_repr_audio_from_norm.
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

        # Fallback: hand-maintained video links. The scraped
        # video_info wins when present; this only fills gaps.
        # The log's _reprs (written at ingest via _reprs_for) is
        # the single source of truth downstream — this method is
        # the ingest-time resolver, not a live read path.
        return self._manual_video_url(event_id)

    def _manual_video_url(self, event_id):
        """YouTube URL for one event from the hand-maintained
        video_links.json ({event_id: youtube_url}), '' when the
        file or the entry is missing. Lives at
        <data dir>/video_links.json — next to, not inside, the
        hearings dir — so a re-ingest (which rewrites
        normalized.json) can never clobber it."""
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

    def get_transcript(self, transcript_id):

        dpath_event = self.base_dir / str(transcript_id)
        fpath_norm = dpath_event / 'normalized.json'

        has_normalized_json = fpath_norm in list_files(dpath_event)

        if not has_normalized_json:
            return None

        norm = self.fs.read_json(fpath_norm)

        transcript_meta = {
            k: v for k, v in norm.items()
            if k not in {"transcript_text", "turns"}
        }

        # Stored turns (materialized by reprocess_segments) win over
        # live segmentation: a logic update does not silently shift
        # turn ids under existing threads. No stored turns yet means
        # live-segment the transcript text with the current logic.
        if norm.get("turns"):
            return list(norm["turns"]), transcript_meta

        transcript_segments = gen_transcript_segments(
            norm['transcript_text']
        )

        transcript = []
        for seg in transcript_segments:
            speaker = seg["speaker"]

            transcript.append({
                "speaker": speaker,
                "content": ' '.join(seg["lines"]),
                "id": len(transcript) + 1  # simple sequential ID
            })

        return transcript, transcript_meta

    def reprocess_segments(self, event_ids=None, dry_run=True):
        """Re-run the current speaker segmentation over the stored
        raw text and materialize the turns into normalized.json.

        The honorific splitting logic (gen_transcript_segments)
        changes over time. Turns are materialized — stored in
        normalized.json under "turns" — so a logic update does not
        silently shift turn ids under existing threads.
        get_transcript reads the stored turns when present and only
        live-segments when there are none. Run this after updating
        the splitting logic, to apply the new logic to the stored
        transcripts. No download: it reads raw_transcript.txt
        (falling back to normalized.json's transcript_text) and
        rewrites normalized.json.

        Turn ids are positional, so a logic change that merges or
        splits a turn shifts the ids after it — threads built from
        the old turns will need repair (disc.repair_threads_from_
        transcript) or regeneration. The report lists how many turns
        each event has, so you can see which events changed.

        event_ids None means every event in the log. dry_run=True
        (default) reports what would change without writing.
        Returns {reprocessed, unchanged, no_text, status} —
        reprocessed maps event_id -> number of turns written.
        """
        if event_ids is None:
            event_ids = [log["id"] for log in self.retrieve_logs()]
        reprocessed = {}
        unchanged = []
        no_text = []
        for event_id in event_ids:
            event_dir = Path(str(self.base_dir)) / str(event_id)
            norm_path = event_dir / "normalized.json"
            if not norm_path.exists():
                no_text.append(event_id)
                continue
            raw_path = event_dir / "raw_transcript.txt"
            if raw_path.exists():
                text = raw_path.read_text(encoding="utf-8")
            else:
                norm = self.fs.read_json(norm_path)
                text = norm.get("transcript_text")
            if not text:
                no_text.append(event_id)
                continue
            # Normalize before segmenting (2026-11-27): the raw file
            # is pristine, so turns materialized from it would carry
            # raw text (LaTeX `` / '' quotes, entities) — the same
            # gap the Senate text migration fixed. apply_update
            # normalizes the working copy at ingest; reprocess_
            # segments must do the same here, or a re-run undoes
            # the migration's turn fix. Safe for turn ids:
            # normalization changes characters, not boundaries.
            # Idempotent, so the normalized.json fallback is a no-op.
            text = normalize_transcript_text(text)
            segments = gen_transcript_segments(text)
            turns = []
            for seg in segments:
                turns.append({
                    "speaker": seg["speaker"],
                    "content": ' '.join(seg["lines"]),
                    "id": len(turns) + 1,
                })
            norm = self.fs.read_json(norm_path)
            if norm.get("turns") == turns:
                unchanged.append(event_id)
                continue
            if not dry_run:
                norm["turns"] = turns
                self.fs.write_json(norm_path, norm)
            reprocessed[event_id] = len(turns)
        return {
            "reprocessed": reprocessed,
            "unchanged": unchanged,
            "no_text": no_text,
            "status": "dry-run" if dry_run else "done",
        }

    def get_metadata(self, transcript_id):
        """Metadata dict for one event (normalized.json, minus
        transcript_text) — the same dict get_transcript returns
        as its second value. Returns None if there is no
        normalized.json. This is what the disc engine's
        _transcript_title reads, so thread display titles come
        from here, not from the thread record's stored title."""
        dpath_event = self.base_dir / str(transcript_id)
        fpath_norm = dpath_event / 'normalized.json'

        has_normalized_json = fpath_norm in list_files(dpath_event)

        if not has_normalized_json:
            return None

        norm = self.fs.read_json(fpath_norm)

        return {
            k: v for k, v in norm.items()
            if k not in {"transcript_text", "turns"}
        }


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

            # IndexRecord shape: id is the LC code (str),
            # source_url is the /text page (the list links
            # straight to it); hearing number / part /
            # congress / committee / detail / related live in
            # metadata. Date is stored as an ISO string.
            index_records = []
            for rec in new_records:
                d = rec.get("date")
                if isinstance(d, date):
                    d = d.isoformat()
                index_records.append({
                    "id": rec["event_id"],
                    "title": normalize_title(
                        _strip_hearing_prefix(rec["title"])
                    ),
                    "date": d,
                    "source_url": rec["detail_url"],
                    "metadata": {
                        "event_id": rec["event_id"],
                        "hearing_number": rec.get("hearing_number"),
                        "part": rec.get("part"),
                        "congress": rec.get("congress"),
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
            # Compare as str: log ids are LC strings, but a
            # caller may pass the id with different casing or
            # whitespace; str() keeps the comparison honest.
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
                    "hearing_number": log["metadata"].get("hearing_number"),
                    "part": log["metadata"].get("part"),
                    "congress": log["metadata"].get("congress"),
                })
            return [self._make_task(rec)]

        if mode == "incremental":
            return [self._make_task(r) for r in unprocessed[:max_tasks]]

        raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def _discovery(record):
        """Normalize a v2 IndexRecord or a legacy index record
        to the discovery dict apply_update() expects.

        Unlike House, event ids are LC strings ("LC75039"),
        never ints — no int conversion here."""
        meta = record.get("metadata") or {}
        event_id = record.get("event_id") or record.get("id")
        return {
            "event_id": event_id,
            "hearing_number": (
                record.get("hearing_number")
                or meta.get("hearing_number")
            ),
            "part": record.get("part") or meta.get("part"),
            "congress": record.get("congress") or meta.get("congress"),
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
        # Task/log id is the congress.gov LC code (str, e.g.
        # "LC75039") — kept as-is so existing log files stay
        # readable.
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

        # No wipe. The event dir holds only normalized.json and
        # raw_transcript.txt; normalized.json is fully rewritten
        # below, and raw_transcript.txt is written only if absent
        # — so the "written once, never modified" rule actually
        # holds here, and a failed fetch/parse below preserves
        # the old files instead of emptying the dir. Deliberate
        # divergence from House, which wipes the dir first (so a
        # House re-ingest rewrites the raw from the fresh
        # download, and a failed one leaves the dir empty).
        event_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------
        # FETCH TEXT PAGE (the detail URL already IS the /text
        # page — one fetch, not the House two-fetch flow)
        # ------------------------------------------------------------

        print(detail_url)

        text_html = self.get_url_fn(
            detail_url
        )

        # Parse detail (single page)
        detail = self.adapter.parse_detail(
            text_html,
            metadata,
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


# ------------------------------------------------------------
# Speaker segmentation + transcript helpers below are copied
# verbatim from the House datasource
# (datasource_congress_house_transcripts.py). The segmentation
# is chamber-agnostic — HONORIFICS already includes Senator /
# Chairman, and GPO Senate transcripts use the same
# "Senator SMITH." / "The CHAIRMAN." format — so the logic is
# shared by copy, not by import, to keep this file
# self-contained the way the House file is. If the logic
# changes, change it in both files (or extract it into a
# library, as the House file itself suggests).
# ------------------------------------------------------------
"""
PROBABLY NEED TO MAKE THIS INTO A LIBRARY AT SOME POINT
"""



import copy, math

from difflib import SequenceMatcher
from collections import Counter

import re
import unicodedata

IDEAL_DIALOGUE = {
    "avg_line_length": 56,
    "avg_whitespace_ratio": 0.15,
    "avg_uppercase_ratio": 0.038,
    "avg_non_alnum_ratio": 0.028,
}


HONORIFICS = {
    "Mr", "Ms", "Mrs", "Dr",
    "Rep", "Representative",
    "Senator",
    "Secretary",
    "Administrator",
    "Chairman",
    "Mayor",
    "Senator",
    "Ambassador",
    "Reverend",
    "Governor",
    "AG",
    "Chair",
    "Doctor",
    "Admiral",
    "General",
}

EXCEPTIONS = {
    "The Chairman",
    "The Chairwoman",
    "The Chair",
}

# Exact-match special speaker triggers
PREPARED_SPEAKER_STRINGS = {
    "Prepared Statement",
    "prepared statement",
    "opening statement",
    "Opening Statement",
    # Add more exact strings here
}




def split_lines(raw_text: str) -> list[str]:
    return [line.rstrip() for line in raw_text.splitlines()]

def chunk_blocks(lines: list[str]) -> list[list[str]]:
    blocks = []
    current = []

    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line.strip())

    if current:
        blocks.append(current)

    return blocks


def compute_chunk_features(chunk):
    """
    Compute purely structural features for a transcript chunk.
    No booleans, no regex, no semantic detection.
    Returns a dictionary of numeric signals.
    """

    num_lines = len(chunk)

    # total characters
    total_chars = sum(len(line) for line in chunk)
    avg_line_length = total_chars / num_lines if num_lines > 0 else 0

    # whitespace ratio (spaces + tabs)
    whitespace_chars = sum(
        sum(1 for c in line if c.isspace())
        for line in chunk
    )
    avg_whitespace_ratio = whitespace_chars / total_chars if total_chars > 0 else 0

    # uppercase ratio
    uppercase_chars = sum(
        sum(1 for c in line if c.isupper())
        for line in chunk
    )
    alpha_chars = sum(
        sum(1 for c in line if c.isalpha())
        for line in chunk
    )
    avg_uppercase_ratio = uppercase_chars / alpha_chars if alpha_chars > 0 else 0

    # non-alphanumeric ratio
    non_alnum_chars = sum(
        sum(1 for c in line if not c.isalnum() and not c.isspace())
        for line in chunk
    )
    avg_non_alnum_ratio = non_alnum_chars / total_chars if total_chars > 0 else 0

    return {
        "num_lines": num_lines,
        "avg_line_length": avg_line_length,
        "avg_whitespace_ratio": avg_whitespace_ratio,
        "avg_uppercase_ratio": avg_uppercase_ratio,
        "avg_non_alnum_ratio": avg_non_alnum_ratio,
    }

def dialogue_distance(features):
    """
    Compute normalized Euclidean distance between a chunk's structural
    features and the ideal spoken-dialogue feature vector.
    """

    ratios = []

    for key, ideal_value in IDEAL_DIALOGUE.items():
        chunk_value = features[key]

        # Normalize feature
        normalized = chunk_value / ideal_value if ideal_value != 0 else 1.0
        ratios.append(normalized)

    # Ideal normalized vector is [1,1,1,1]
    distance = math.sqrt(sum((r - 1.0)**2 for r in ratios))
    return distance

def get_dialogue_like(features, threshold=2):
    return dialogue_distance(features) < threshold



def is_speaker_line(prev_line, line, continuing=False):
    line = line.strip()

    # --- Prepared Statement Exception (exact match, no lowercase) ---
    for trigger in PREPARED_SPEAKER_STRINGS:
        if trigger in line:
            return True

    # 1. Previous line must end a statement
    if prev_line:
        last = prev_line.rstrip()
        if last and (last[-1].islower() or last[-1].isspace()):
            return False

    # 2. Must contain a period (speaker name ends at first period)
    if "." not in line:
        return False

    before_period, after_period = line.split(".", 1)
    before_period = before_period.strip()
    after_period = after_period.strip()

    # Must have spoken text after the name
    if after_period.strip() == "":
        return False

    words = before_period.split()
    if not words:
        return False

    # 3. Exceptions: "The Chairman", etc.
    if " ".join(words[:2]) in EXCEPTIONS:
        return True

    # 4. Honorific + Name
    honorific = words[0].rstrip(".")
    if honorific not in HONORIFICS:
        return False

    # --- KEEP YOUR CHECK, but make it correct ---
    after_honorific = line[len(words[0])+1:].strip()

    # NEW: ensure the *first* period belongs to the name segment,
    # not to a full sentence like "Mfume is a very dear friend..."
    first_period_index = after_honorific.find(".")
    if first_period_index == -1:
        return False

    name_segment = after_honorific[:first_period_index].strip()
    name_tokens = name_segment.split()

    # Must have at least one name token
    if not name_tokens:
        return False

    # Reject long sequences (sentences disguised as names)
    if len(name_tokens) > 4:
        return False

    # All name tokens must start with uppercase (no "is", "a", "very")
    for tok in name_tokens:
        if not tok[0].isupper():
            return False

    # PROPOSAL: extract name from after_period instead of before_period
    name_words = after_period.split()
    if not name_words:
        return False

    # First word after the name must start with a capital letter —
    # unless this is a [continuing] resume, which picks up
    # mid-sentence ("Senator Moody [continuing]. in these ...").
    if not continuing and not name_words[0][0].isupper():
        return False
    
    return True


def is_reasonable_speaker_name(name: str) -> bool:
    tokens = name.split()
    if len(tokens) < 2:
        return False

    name_tokens = tokens[1:]
    if len(name_tokens) > 4:
        return False

    for tok in name_tokens:
        if not tok[0].isupper():
            return False

    return True




def extract_speaker(line):
    line = line.strip()

    # Prepared Statement Exception: speaker is the whole line
    for trigger in PREPARED_SPEAKER_STRINGS:
        if trigger in line:
            return line

    # --- Find honorific exactly as it appears in the line ---
    words = line.split()
    if not words:
        return line.split(".", 1)[0]

    honorific_token = words[0]  # keep punctuation exactly as-is
    honorific = honorific_token.rstrip(".")
    if honorific not in HONORIFICS:
        return line.split(".", 1)[0]

    # --- Substring AFTER the honorific token (preserve original punctuation) ---
    remainder = line[len(honorific_token):].strip()

    # --- Name is everything up to the next period ---
    parts = remainder.split(".", 1)
    name = parts[0].strip()

    # --- Return everything before name INCLUDING name, exactly as in the line ---
    return f"{honorific_token} {name}"


# A resumed speaker is printed as "Mr. SMITH [continuing]. ..." — the
# marker sits in the name segment, before the period that ends the
# name, so both is_speaker_line (its name tokens must start
# uppercase) and is_reasonable_speaker_name reject the line ("["
# is not uppercase) and the resumed speech is appended to whoever
# was speaking. Strip the marker only from the name segment (up to
# the first period after the first word); a [continuing] in spoken
# content is left alone.
_CONTINUING_MARKER_RE = re.compile(r"\s*\[continuing\]", re.IGNORECASE)


def _strip_continuing_marker(line):
    words = line.split()
    if not words:
        return line
    rest = line[len(words[0]):]
    dot = rest.find(".")
    if dot == -1:
        return line
    head, tail = rest[:dot], rest[dot:]
    return words[0] + _CONTINUING_MARKER_RE.sub("", head) + tail


# An inline [continuing] attribution: the resumed speaker's name
# sits mid-line, after an interjection ("Yes. Senator Moody
# [continuing]. ..."). The attribution is an honorific + 1-4
# capitalized name tokens + the marker + the closing period.
# Built from HONORIFICS so the two stay in sync.
_INLINE_CONTINUING_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(h) + r"\.?" for h in sorted(HONORIFICS, key=len, reverse=True))
    + r")\s+((?:[A-Z][A-Za-z'-]*\s+){0,3}[A-Z][A-Za-z'-]*)\s*(?i:\[continuing\])\."
)


def _split_inline_continuing(line):
    """Split a line at an inline [continuing] attribution.

    "Yes. Senator Moody [continuing]. ..." ->
    ("Yes.", "Senator Moody [continuing]. ...").
    Returns (line, None) when the attribution is at the start of
    the line (the normal speaker-line path handles it) or absent.
    """
    m = _INLINE_CONTINUING_RE.search(line)
    if m is None or m.start() == 0:
        return line, None
    return line[:m.start()].rstrip(), line[m.start():]


def segment_speakers(s3):
    speaker_turns = []
    current_speaker = None
    current_lines = []
    prev_line = ""

    for chunk in s3:
        for line in chunk:
            stripped = line.strip()
            # A [continuing] attribution can sit mid-line, after an
            # interjection ("Yes. Senator Moody [continuing]. ...").
            # Split the line there: the text before the attribution
            # stays with the current speaker, the attribution starts
            # a new turn below.
            head, resumed = _split_inline_continuing(stripped)
            if resumed is not None:
                if current_speaker is not None and head:
                    current_lines.append(head)
                if head:
                    prev_line = head
                stripped = resumed

            # Strip a [continuing] marker from the speaker header
            # before either speaker gate runs — both gates reject
            # the "[" token. If the cleaned line is not a speaker
            # line, the original (marker intact) is appended below.
            cleaned = _strip_continuing_marker(stripped)
            continuing = _CONTINUING_MARKER_RE.search(stripped) is not None

            if is_speaker_line(prev_line, cleaned, continuing=continuing):
                candidate = extract_speaker(cleaned)

                if not is_reasonable_speaker_name(candidate):
                    if current_speaker is not None:
                        current_lines.append(stripped)
                    prev_line = stripped
                    continue

                if current_speaker is not None:
                    speaker_turns.append({
                        "speaker": current_speaker,
                        "lines": current_lines
                    })

                current_speaker = candidate

                # Use the extracted speaker string to cut off the name
                if cleaned.startswith(current_speaker):
                    remainder = cleaned[len(current_speaker):].lstrip(" .")
                else:
                    # Fallback: if something is off, use period split
                    if "." in cleaned:
                        remainder = cleaned.split(".", 1)[1].strip()
                    else:
                        remainder = ""

                current_lines = [remainder] if remainder else []

            else:
                if current_speaker is not None:
                    current_lines.append(stripped)

            prev_line = stripped

    if current_speaker is not None:
        speaker_turns.append({
            "speaker": current_speaker,
            "lines": current_lines
        })

    return speaker_turns



def gen_transcript_segments(transcript_text:str):
    
    s1 = split_lines(transcript_text)
    s2 = chunk_blocks(s1)
    
    chunk_features_map = {}
    dialogue_start_index = None
    
    for i, chunk in enumerate(s2):
        features = compute_chunk_features(chunk)
        distance = dialogue_distance(features)
        is_dialogue_like = get_dialogue_like(features)
    
        chunk_features_map[i] = {
            "features": features,
            "distance": distance,
            "is_dialogue_like": is_dialogue_like,
        }
    
        if is_dialogue_like and features["num_lines"] > 5:
            dialogue_start_index = i
            break
    
    s3 = copy.deepcopy(s2[dialogue_start_index:])
    transcript_segments = segment_speakers(s3)

    return(transcript_segments)


def normalize(t):
    return re.sub(r'[^a-z0-9 ]+', '', t.lower()).strip()

def uncommon_tokens(text, freq_dict, rarity_threshold=0.15):
    tokens = normalize(text).split()
    return [t for t in tokens if freq_dict.get(t, 0) <= rarity_threshold]

def build_frequency(segments):
    counter = Counter()
    for seg in segments:
        for line in seg["lines"]:
            for tok in normalize(line).split():
                counter[tok] += 1
    total = sum(counter.values()) or 1
    return {k: v/total for k, v in counter.items()}

def best_guess_segment_for_quote(
    quote,
    segments,
    strong_threshold=0.60,
    weak_threshold=0.30
):
    quote_clean = normalize(quote)
    freq_dict = build_frequency(segments)

    # ---------------------------------------------------------
    # Build segment-level candidates (JOINED LINES)
    # ---------------------------------------------------------
    seg_candidates = []  # (seg_idx, joined_text, ratio)

    for seg_idx, seg in enumerate(segments):
        joined = " ".join(seg["lines"]).strip()
        joined_norm = normalize(joined)

        if not joined_norm:
            continue

        ratio = SequenceMatcher(None, joined_norm, quote_clean).ratio()
        seg_candidates.append((seg_idx, joined_norm, ratio))

    if not seg_candidates:
        return {
            "segment_index": None,
            "confidence": "no-content",
            "score": 0.0,
            "segment": None
        }

    # ---------------------------------------------------------
    # Tier 1: Strong match (ONLY similarity)
    # ---------------------------------------------------------
    strong = [c for c in seg_candidates if c[2] >= strong_threshold]

    if strong:
        strong.sort(key=lambda x: x[2], reverse=True)
        seg_idx, text, score = strong[0]
        return {
            "segment_index": seg_idx,
            "confidence": "strong",
            "score": score,
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 2: Rare-anchor match
    # ---------------------------------------------------------
    rare_tokens = uncommon_tokens(quote, freq_dict)
    rare_candidates = []

    for seg_idx, text, ratio in seg_candidates:
        tokens = text.split()
        rare_overlap = set(tokens) & set(rare_tokens)
        substantive_overlap = [
            w for w in tokens
            if len(w) > 5 and w in quote_clean.split() and w != w.upper()
        ]

        if rare_overlap and substantive_overlap:
            acronym_boost = sum(1 for w in rare_overlap if w.isupper())
            hyphen_boost = sum(1 for w in rare_overlap if "-" in w)
            score = 0.8 * ratio + 0.3 * (len(rare_overlap) +
                                         2*acronym_boost +
                                         2*hyphen_boost)
            rare_candidates.append(
                (seg_idx, text, score, rare_overlap, substantive_overlap)
            )

    if rare_candidates:
        rare_candidates.sort(key=lambda x: x[2], reverse=True)
        seg_idx, text, score, ro, so = rare_candidates[0]
        return {
            "segment_index": seg_idx,
            "confidence": "rare-anchor",
            "score": score,
            "rare_overlap": list(ro),
            "substantive_overlap": list(so),
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 3: Weak similarity
    # ---------------------------------------------------------
    seg_candidates.sort(key=lambda x: (x[2], len(x[1].split())), reverse=True)
    seg_idx, text, score = seg_candidates[0]

    if score >= weak_threshold:
        return {
            "segment_index": seg_idx,
            "confidence": "weak",
            "score": score,
            "segment": segments[seg_idx]
        }

    # ---------------------------------------------------------
    # Tier 4: Very weak fallback (ALWAYS RETURNS)
    # ---------------------------------------------------------
    return {
        "segment_index": seg_idx,
        "confidence": "very-weak",
        "score": score,
        "segment": segments[seg_idx]
    }

def get_event_transcript_segmented(event_id, ds_transcripts):

    e_info = ds_transcripts.get_hearing_info(
        str(event_id)
    )
    
    event_transcript_segmented = gen_transcript_segments(
        e_info['transcript_text']
    )

    return(event_transcript_segmented)


def normalize_text(s: str) -> str:
    # Unicode normalize
    s = unicodedata.normalize("NFKC", s)

    # LaTeX quotes -> standard double quotes. Must come before
    # the backtick -> ' replacement and the collapse below, so
    # `` and '' become " (not '). Keeps matching consistent
    # now that stored transcripts carry standard quotes.
    s = s.replace("``", '"')
    s = s.replace("''", '"')

    # Replace common weird characters
    replacements = {
        "“": '"', "”": '"',
        "‘": "'", "’": "'",
        "`": "'",
        "—": "-", "–": "-",
        "\u00A0": " ",   # non-breaking space
    }
    for bad, good in replacements.items():
        s = s.replace(bad, good)

    # Collapse repeated quotes/apostrophes
    # Handles '', "" , '''', “””, etc.
    s = re.sub(r"['\"]{2,}", lambda m: m.group(0)[0], s)

    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    return s

def get_transcript_segment(
    seed_quote,
    event_id,
    ds_transcripts,
    min_words=40
):
    """
    Find the best segment for the quote, then expand backward/forward
    until the combined text has at least `min_words`.
    Normalize text while constructing the segment.
    """
    
    event_transcript_segmented = get_event_transcript_segmented(
        event_id, 
        ds_transcripts
    )

    # ---------------------------------------------------------
    # Locate the best segment
    # ---------------------------------------------------------
    segment_loc = best_guess_segment_for_quote(
        seed_quote, 
        event_transcript_segmented,
        strong_threshold=0.60,
        weak_threshold=0.30
    )
    
    segment_num = segment_loc['segment_index']

    # ---------------------------------------------------------
    # Start with a small slice around the segment
    # ---------------------------------------------------------
    start = max(segment_num - 1, 0)
    end   = min(segment_num + 1, len(event_transcript_segmented))

    # ---------------------------------------------------------
    # Helper to compute word count of the slice
    # ---------------------------------------------------------
    def slice_word_count(s, e):
        total = 0
        for item in event_transcript_segmented[s:e]:
            raw = " ".join(item["lines"])
            clean = normalize_text(raw)
            total += len(clean.split())
        return total

    # ---------------------------------------------------------
    # Expand until we reach min_words
    # ---------------------------------------------------------
    while slice_word_count(start, end) < min_words:

        expanded = False

        # expand backward
        if start > 0:
            start -= 1
            expanded = True

        # expand forward
        if end < len(event_transcript_segmented):
            end += 1
            expanded = True

        if not expanded:
            break

    # ---------------------------------------------------------
    # Build final slice with normalized "content"
    # ---------------------------------------------------------
    transcript_slice_result = []

    for item in event_transcript_segmented[start:end]:
        raw_text = " ".join(item["lines"])
        clean_text = normalize_text(raw_text)

        new_item = {k: v for k, v in item.items() if k != "lines"}
        new_item["content"] = clean_text

        transcript_slice_result.append(new_item)

    return transcript_slice_result
