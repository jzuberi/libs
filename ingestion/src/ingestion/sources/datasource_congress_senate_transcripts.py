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
from ingestion.sources.congress_transcript import CongressTranscriptMixin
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


class DataSourceCongressSenateTranscripts(CongressTranscriptMixin, AudioReprMixin, DataSourceBase):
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
