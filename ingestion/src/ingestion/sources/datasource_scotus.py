"""SCOTUS ingestion, DataSourceBase v2.

Case-centric, not argument-centric:
- One log record per CASE, id = docket number (e.g. "25-459").
  Arguments live in metadata["arguments"], keyed by
  docket_date (e.g. "25-459_2026-10-14"), so a docket
  argued twice (Louisiana v. Callais, 24-109) is one
  case record with two argument entries, not two records.
- One index record per SOURCE per item: an orders record
  ("orders_25-459") and an oral-argument record
  ("oral_argument_25-459_2026-10-14") can both point at
  the same docket without colliding — and a future source
  that discovered the same argument would get yet another
  id, e.g. "docket_25-459_2026-10-14", instead of
  overwriting the oral-argument record.
- _reprs keys are facet-qualified, never bare "audio":
  oral_argument_audio, oral_argument_transcript_pdf, and
  date-suffixed variants when a facet repeats; the
  un-suffixed key is the latest argument's.
- The stored transcript is ONE file per argument:
  processed/transcript.json, a list of
  {id, speaker, content} records. No .txt, no by-speaker
  .csv — those were the old multi-transcript mess, and
  they are not brought forward.
- Ingestion is source-faithful only: download, parse,
  record. No LLM, no Whisper, no video at import time or
  in apply_update(). Postprocessing (metadata,
  transcription) is conceptually separate from ingestion
  but lives inside the datasource as specific modes —
  ds.postprocess("metadata", ...) and
  ds.postprocess("transcription", ...) — reading the
  case folder after ingest, never touching raw/ or
  transcript.json.

Adapters: one per source, held in self.adapters, selected
by mode in fetch(). Mode names the source:
    ds.run(mode="oral_argument", year="2026")
    ds.run(mode="oral_argument", docket_number="25-459")
    ds.run(mode="oral_argument", docket_number="24-109",
           date_argued="2025-10-15")
Orders (and later sources) are added as another adapter
+ another mode, not a second datasource. The docket mode
is the exception to the adapter pattern: it lives in
scotus_docket.py (imported lazily, only on mode="docket")
and is a deliberate explicit branch in fetch() /
apply_update(), not an entry in self.adapters — see
_fetch_docket and _apply_docket_update. It sweeps the
Orders index for newly granted cases, builds/refreshes
their timelines in docket_staging/ (next to data/), and
syncs them into data/; the argument path promotes a
staging case into data/ when it is ingested.
"""

import json
import math
import re
import shutil
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

import fitz


from file_ops import FileOps
from ingestion import DataSourceBase
from ingestion.core.types import IngestionTask
from ingestion.core.utils import sanitize_filename


# ------------------------------------------------------------------
# Dates
# ------------------------------------------------------------------

_DATE_FORMATS = ("%m/%d/%y", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%Y-%m-%d")


def parse_argued_date(value: str) -> str:
    """Parse a SCOTUS argued date ('10/14/26', 'October 14,
    2026', ...) to ISO 'YYYY-MM-DD'. Raises on bad input —
    a bad date is a loud failure, not a guessed one."""
    if not value:
        raise ValueError("empty date_argued")
    value = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"unrecognized date_argued: {value!r}")


def default_get_url_text(url: str, timeout: int = 30) -> str:
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    return resp.text


def case_slug(case_name: str) -> str:
    """'Salazar v. Paramount Global' -> 'salazar-v-paramount-global'."""
    slug = re.sub(r"[^a-z0-9]+", "-", (case_name or "").lower()).strip("-")
    return slug or "unknown-case"


# ------------------------------------------------------------------
# Adapter: oral arguments
# ------------------------------------------------------------------

class ScotusOralArgumentAdapter:
    """Oral-argument source: years page -> audio page for a
    year -> per-case detail page. Owns the SCOTUS URL
    patterns and the parsing of each page type.

    Discovery is multi-step, so the adapter has discover()
    in addition to the plain parse_* helpers: it walks
    years -> audio page -> detail page and returns
    IndexRecords. Still pure — no downloads, no writes.
    """

    name = "oral_argument"

    def __init__(
        self,
        base_url: str = "https://www.supremecourt.gov",
        get_url_fn=None,
        sleep_secs: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.get_url_fn = get_url_fn or default_get_url_text
        self.sleep_secs = sleep_secs
        # Failures from the most recent discover_year() call:
        # [{"link": ..., "error": ...}] for each detail page
        # that was skipped (bad/mismatched media, no identity).
        # Empty when the last sweep was clean.
        self.last_discover_failures = []

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "index_url": f"{self.base_url}/oral_arguments/argument_audio",
        }

    # -- URL helpers ------------------------------------------------
    @property
    def audio_index_url(self) -> str:
        return f"{self.base_url}/oral_arguments/argument_audio"

    def year_url(self, year: str) -> str:
        return f"{self.audio_index_url}/{year}"

    # -- Parsers (pure, html in -> records out) --------------------
    @staticmethod
    def parse_years(html: str) -> List[str]:
        """Year strings ('2026', '2025', ...) linked from the
        audio index page."""
        soup = BeautifulSoup(html, "html.parser")
        years = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if re.fullmatch(r"20\d\d", href):
                years.append(href)
        return sorted(set(years), reverse=True)

    @staticmethod
    def parse_audio_links(html: str, page_url: str) -> List[str]:
        """Detail-page URLs for one year's audio page."""
        soup = BeautifulSoup(html, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/audio/" in href.lower() or "/argument_audio/" in href.lower():
                links.append(urljoin(page_url, href))
        # Deduplicate, keep order.
        return list(dict.fromkeys(links))

    @staticmethod
    def parse_detail(html: str, page_url: str) -> Dict[str, Any]:
        """Meta + MP3/PDF links from a case detail page.

        Meta is scraped from the page text with the same
        markers the old code used: 'Docket Number:',
        'Date Argued:', and the case name after
        'Oral Argument - Audio'.
        """
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text()

        def _segment(marker: str) -> Optional[str]:
            idx = text.find(marker)
            if idx == -1:
                return None
            start = idx + len(marker)
            while start < len(text) and text[start].isspace():
                start += 1
            end = text.find("\n", start)
            if end == -1:
                end = len(text)
            return text[start:end].strip() or None

        # Case name is the line immediately before
        # "Docket Number:" on the detail page
        # ("Salazar v. Paramount Global\nDocket Number: ..."),
        # not after an "Oral Argument - Audio" marker.
        docket_number = _segment("Docket Number:")
        date_argued_raw = _segment("Date Argued:")
        case_name = None
        docket_idx = text.find("Docket Number:")
        if docket_idx != -1:
            before = text[:docket_idx].strip().splitlines()
            non_empty = [line.strip() for line in before if line.strip()]
            if non_empty:
                case_name = non_empty[-1]

        mp3_urls = []
        pdf_urls = []
        for a in soup.find_all("a", href=True):
            href = urljoin(page_url, a["href"])
            if href.lower().endswith(".mp3"):
                mp3_urls.append(href)
            elif href.lower().endswith(".pdf"):
                pdf_urls.append(href)

        return {
            "case_name": case_name,
            "docket_number": docket_number,
            "date_argued_raw": date_argued_raw,
            "audio_urls": sorted(set(mp3_urls)),
            "transcript_urls": sorted(set(pdf_urls)),
        }

    def _record_from_detail(
        self, detail: Dict[str, Any], link: str
    ) -> Dict[str, Any]:
        """IndexRecord for one parsed detail page, with the
        media links matched to the case's own docket number
        -- not the alphabetically first link on the page. A
        detail page can link other cases' media (Hoffmann's
        page linked Rutledge's PDF/MP3); taking sorted [0]
        silently ingested the wrong case. No match is loud,
        never a guess."""
        docket = detail["docket_number"]
        date_argued = parse_argued_date(detail["date_argued_raw"])
        pdf_urls = sorted(set(detail["transcript_urls"]))
        mp3_urls = sorted(set(detail["audio_urls"]))
        transcript_url = next(
            (u for u in pdf_urls if f"/{docket}_" in u), None
        )
        if transcript_url is None and pdf_urls:
            raise ValueError(
                f"detail page {link} has PDFs but none for "
                f"docket {docket}: {pdf_urls}"
            )
        audio_url = next(
            (u for u in mp3_urls if u.endswith(f"/{docket}.mp3")),
            None,
        )
        if audio_url is None and mp3_urls:
            raise ValueError(
                f"detail page {link} has MP3s but none for "
                f"docket {docket}: {mp3_urls}"
            )
        # Index id is SOURCE-QUALIFIED: "oral_argument_<docket>_<date>".
        # The index is upserted by id, so two sources that
        # discovered the same docket (or the same argument)
        # must never share an id, or one would overwrite
        # the other. The argument's own key inside the case
        # record is still just docket_date — that lives in
        # metadata["argument_id"], separate from the index id.
        return {
            "id": f"{self.name}_{docket}_{date_argued}",
            # "source" lives at the TOP level of the index
            # record, not only inside metadata — that is
            # how a reader (or a reader of the file) tells
            # which source discovered this record. It is
            # repeated in metadata for the lookup in fetch().
            "source": self.name,
            "title": detail["case_name"] or docket,
            "date": date_argued,
            "source_url": link,
            "metadata": {
                "source": self.name,
                "argument_id": f"{docket}_{date_argued}",
                "docket_number": docket,
                "case_name": detail["case_name"] or docket,
                "date_argued": date_argued,
                "transcript_url": transcript_url,
                "audio_url": audio_url,
            },
        }

    # -- Discovery (multi-step walk, still pure) -------------------
    def discover_year(self, year: str) -> List[Dict[str, Any]]:
        """IndexRecords for every argument listed for `year`.

        One bad detail page must not abort the whole sweep: a
        page whose media doesn't match its docket (Hoffmann's
        page linked Rutledge's PDF) is skipped and the rest of
        the year is still discovered. The skip is loud, never
        silent — each skipped page is printed as it happens,
        the failures are summarized at the end, and they are
        kept in self.last_discover_failures for inspection.
        A later sweep picks the page up once the Court fixes
        it. Only ValueError is caught (the no-identity and
        no-matching-media failures): a network or parse
        failure still aborts, so a systemic problem stays loud.
        """
        year_url = self.year_url(year)
        audio_links = self.parse_audio_links(
            self.get_url_fn(year_url), year_url
        )
        records = []
        failures = []
        for link in audio_links:
            if self.sleep_secs:
                time.sleep(self.sleep_secs)
            try:
                detail = self.parse_detail(self.get_url_fn(link), link)
                if not detail["docket_number"] or not detail["date_argued_raw"]:
                    # No usable identity on the detail page —
                    # skip loudly, not silently in the index.
                    raise ValueError(
                        f"detail page has no docket/date: {link}"
                    )
                records.append(self._record_from_detail(detail, link))
            except ValueError as e:
                failures.append({"link": link, "error": str(e)})
                print(f"discover_year: skipping {link}: {e}")
        self.last_discover_failures = failures
        if failures:
            print(
                f"discover_year: skipped {len(failures)} of "
                f"{len(audio_links)} detail pages for {year} "
                f"(see above; inspect adapter.last_discover_failures)"
            )
        return records

    def discover_years(self) -> List[str]:
        return self.parse_years(self.get_url_fn(self.audio_index_url))


# ------------------------------------------------------------------
# Transcript processing — pure functions on file paths.
# Ported from the old scotus.py, with the bad parts removed:
# - deterministic: no random sampling anywhere. The old
#   code used np.random.choice / random.sample to pick
#   pages for prefix/suffix and line-number detection;
#   same PDF could parse differently on re-run. Here the
#   sample is the FIRST pages, always.
# - output is transcript.json records only: no .txt, no
#   by-speaker .csv. Cleaning (filter + speaker
#   normalization) happens ONCE, at ingest, not at every
#   read downstream.
# ------------------------------------------------------------------

def normalize_pdf_text(text: str) -> str:
    text = text.replace("\t", " ")
    for ch in ("\u00a0", "\u2002", "\u2003", "\u2009"):
        text = text.replace(ch, " ")
    text = re.sub(r" {2,}", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def normalize_text(s: str) -> str:
    """Stored-content normalization: PDF-extracted turn text
    into clean stored content. Rebuilt from the old
    scotus.py normalize_text, keeping every step -- each
    one earned its place on the old, messier PDFs -- with
    the order made explicit and one addition: a soft
    hyphen between two letters rejoins the word instead
    of leaving a space in it.

    Steps, in order (the order matters):
    1. Soft hyphens: a soft hyphen between two letters
       is a word split across a line break -- rejoin it.
       Any other soft hyphen is deleted. Zero-width
       chars and the BOM are deleted outright.
    2. NFKC: folds ligatures, fullwidth, and other
       compatibility forms to their plain forms.
    3. Whitespace: collapse every run to one space.
       Must run before the control strip: \n is a
       control character, and stripping first eats line
       breaks and joins words ("hearargument").
    4. Control chars: only the non-whitespace remainder
       can still be here.
    Idempotent: normalizing normalized text changes
    nothing, so re-running is safe.
    """
    # 1. Soft hyphens + invisible chars.
    s = re.sub(r"([^\W\d_])\xad\s*([^\W\d_])", r"\1\2", s)
    s = re.sub(r"[\xad\u200b\u200c\u200d\ufeff]", "", s)
    # 2. Unicode compatibility.
    s = unicodedata.normalize("NFKC", s)
    # 3. Whitespace.
    s = re.sub(r"\s+", " ", s)
    # 4. Leftover control chars.
    s = re.sub(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]", "", s)
    return s.strip()


def _normalize_line(line: str) -> str:
    l = line.strip().lower()
    l = re.sub(r"\d+", "<NUM>", l)
    l = re.sub(r"\s+", " ", l)
    return l


def _is_informative(norm_line: str) -> bool:
    return bool(re.search(r"[a-z]", norm_line))


def detect_common_prefix_suffix_dynamic(
    pages: List[str],
    max_prefix: int = 50,
    max_suffix: int = 20,
    threshold: float = 0.5,
):
    n = len(pages)
    min_count = int(n * threshold)

    def common_in_window(k: int, from_start: bool):
        counter = Counter()
        for page in pages:
            lines = page.strip().splitlines()
            window = lines[:k] if from_start else lines[-k:]
            seen = set()
            for line in window:
                norm = _normalize_line(line)
                if norm not in seen:
                    counter[norm] += 1
                    seen.add(norm)
        return {line for line, c in counter.items() if c >= min_count}

    prefix_common = set()
    saw_informative = False
    for k in range(1, max_prefix + 1):
        new_set = common_in_window(k, from_start=True)
        informative_new = {s for s in new_set if _is_informative(s)}
        if informative_new:
            prefix_common = new_set
            saw_informative = True
        elif saw_informative:
            break

    suffix_common = set()
    saw_informative = False
    for k in range(1, max_suffix + 1):
        new_set = common_in_window(k, from_start=False)
        informative_new = {s for s in new_set if _is_informative(s)}
        if informative_new:
            suffix_common = new_set
            saw_informative = True
        elif saw_informative:
            break

    return prefix_common, suffix_common


def clean_page(page: str, common_prefixes, common_suffixes) -> str:
    cleaned = []
    for line in page.strip().splitlines():
        norm = _normalize_line(line)
        if norm in common_prefixes or norm in common_suffixes:
            continue
        cleaned.append(line.strip())
    return "\n".join(cleaned)


def _has_leading_line_numbers(pages: List[str], threshold: float = 0.55) -> bool:
    """Deterministic version of the old random-sample check:
    look at the first 10 pages, all lines."""
    lines = []
    for page in pages[:10]:
        lines.extend(page.splitlines())
    if not lines:
        return False
    count = sum(
        1 for line in lines
        if re.match(r"^\s*\d{1,3}\s+\S", line)
    )
    return (count / len(lines)) >= threshold


def _strip_leading_line_number(line: str) -> str:
    return re.sub(r"^\s*\d{1,3}\s+", "", line)


def split_transcript_by_speaker(transcript_text: str) -> List[Dict[str, str]]:
    """Split transcript text into speaker blocks.
    Returns [{"speaker": ..., "text": ...}]."""
    # The "Mc[A-Z]" alternative is for surnames like McNAMARA:
    # the PDF renders them "MR. McNAMARA:", and a plain
    # uppercase-only class stops at the lowercase "c", so the
    # split matched only "NAMARA:" and left "MR. Mc" trailing
    # in the previous turn. "Mc" must be tried before the
    # single uppercase char, or the "M" is consumed first
    # and the "c" still breaks the match.
    pattern = r"([A-Z](?:Mc[A-Z]|[A-Z \.\-ÁÉÍÓÚÑ])+:)"
    parts = re.split(pattern, transcript_text)
    blocks = []
    for i in range(1, len(parts), 2):
        speaker = parts[i].strip(": ").strip()
        text = parts[i + 1].strip()
        blocks.append({"speaker": speaker, "text": text})
    return blocks


def _proportion_upper(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def _proportion_non_alnum(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for c in s if not c.isalnum()) / len(s)


def _proportion_whitespace(s: str) -> float:
    if not s:
        return 1.0
    return sum(1 for c in s if c.isspace()) / len(s)


def _count_index_tokens(s: str) -> int:
    return len(re.findall(r"\b\w+\d*:\d+\b", s))


def filter_transcript_items(items, verbose=False):
    """Drop index dumps / spaced-out caps / junk blocks.
    Short strings (<=200 chars combined) are kept as-is."""
    filtered = []
    for item in items:
        text = item.get("text", "") or ""
        speaker = item.get("speaker", "") or ""
        combined = f"{speaker} {text}".strip()
        if text.strip() == "":
            continue
        if len(combined) <= 200:
            filtered.append(item)
            continue
        if _count_index_tokens(combined) > 20:
            continue
        if _proportion_whitespace(combined) > 0.35:
            continue
        if len(combined) >= 25 and _proportion_upper(combined) > 0.70:
            continue
        if _proportion_non_alnum(combined) > 0.45:
            continue
        filtered.append(item)
    return filtered


def normalize_speakers_in_list(items, min_canonical_freq=3, freq_ratio_threshold=5):
    """Replace low-frequency noisy speaker names with a
    high-frequency canonical one when the canonical name
    is a substring of the noisy name."""
    speakers = [item.get("speaker", "") for item in items]
    freq = Counter(speakers)
    canonical = [s for s, c in freq.items() if c >= min_canonical_freq]
    patterns = {
        c: re.compile(rf"\b{re.escape(c)}\b", flags=re.IGNORECASE)
        for c in canonical
    }
    replacement_map = {}
    for speaker, count in freq.items():
        if speaker in canonical:
            continue
        matches = [c for c, pat in patterns.items() if pat.search(speaker)]
        if not matches:
            continue
        best_match = max(matches, key=len)
        if freq[best_match] >= freq_ratio_threshold * count:
            replacement_map[speaker] = best_match
    return [
        {**item, "speaker": replacement_map.get(item.get("speaker", ""), item.get("speaker", ""))}
        for item in items
    ]


def process_pdf_to_records(pdf_path: str | Path) -> List[Dict[str, Any]]:
    """PDF -> cleaned transcript records [{id, speaker, content}].

    Pure function on a file path: fitz extract, strip
    common headers/footers (deterministic first-5-pages
    sample), strip leading line numbers if present,
    split by speaker, filter junk, normalize speakers.
    Turn id is the sequential index in the cleaned list.
    """
    doc = fitz.open(str(pdf_path))
    n = len(doc)

    # Deterministic sample: the FIRST 5 pages, not a random 5.
    sample_idx = list(range(min(5, n)))
    sample_pages = [
        normalize_pdf_text(doc[i].get_text()) for i in sample_idx
    ]
    prefixes, suffixes = detect_common_prefix_suffix_dynamic(
        sample_pages, max_prefix=50, max_suffix=20, threshold=0.7,
    )

    all_pages = [normalize_pdf_text(page.get_text()) for page in doc]
    cleaned = [clean_page(p, prefixes, suffixes) for p in all_pages]

    if _has_leading_line_numbers(cleaned):
        cleaned = [
            "\n".join(_strip_leading_line_number(l) for l in page.splitlines())
            for page in cleaned
        ]

    text = "\n".join(cleaned)
    blocks = split_transcript_by_speaker(text)

    # Content normalization, once, at ingest: the old
    # pipeline joined the transcript's lines with spaces
    # before splitting by speaker, so stored turns never
    # carried the PDF's line breaks or soft hyphens. The
    # new pipeline joins pages with "\n", so normalize
    # each block's text here — right after the split, so
    # the front-matter cut and the filter see the same
    # text the old code filtered.
    blocks = [
        {"speaker": b["speaker"], "text": normalize_text(b["text"])}
        for b in blocks
    ]

    # Drop front matter: appearances, contents, and the
    # "PROCEEDINGS" header block itself. Everything before
    # the first block containing PROCEEDINGS is not dialogue.
    # If no such block exists, keep everything — never drop
    # dialogue on a transcript that lacks the marker.
    for i, b in enumerate(blocks):
        if "PROCEEDINGS" in re.sub(r"\s+", "", b["text"].upper()):
            blocks = blocks[i + 1:]
            break

    blocks = filter_transcript_items(blocks)
    blocks = normalize_speakers_in_list(blocks)

    return [
        {"id": i, "speaker": b["speaker"], "content": b["text"]}
        for i, b in enumerate(blocks)
    ]


# ------------------------------------------------------------------
# Metadata postprocessing — pure functions + the LLM JSON contract.
#
# Same contract as the scorer/planner: JSON-only response with
# exact fields, prompt field order matching the schema, a
# reason field before any judgment field, parse + validate,
# ONE targeted repair retry asking only for the missing /
# malformed fields, second failure raises loud with the raw
# response attached. Never a silent fallback, never an
# invented value.
# ------------------------------------------------------------------

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_json(raw: Any) -> Dict[str, Any]:
    """LLM response -> dict. Accepts a JSON string (with or
    without surrounding prose), a dict, or a structured
    object (model_dump() / __dict__)."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end <= start:
                raise ValueError(f"LLM response is not JSON: {raw!r}")
            parsed = json.loads(text[start:end + 1])
        if not isinstance(parsed, dict):
            raise ValueError(
                f"LLM response is not a JSON object: {raw!r}"
            )
        return parsed
    if hasattr(raw, "model_dump") and callable(raw.model_dump):
        parsed = raw.model_dump()
        if isinstance(parsed, dict):
            return parsed
    if hasattr(raw, "__dict__") and isinstance(raw.__dict__, dict):
        return dict(raw.__dict__)
    raise ValueError(f"LLM response is not JSON: {raw!r}")


def _type_hint(kind: Any) -> Any:
    if kind is str:
        return "<string>"
    if kind is list:
        return ["<string>"]
    if isinstance(kind, tuple):
        return f"<one of: {', '.join(kind)} or null>"
    return "<string>"


def _validate_fields(data: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    """Problems with `data` against `spec`, as strings.
    Spec values are: str, list (of strings), a tuple of
    allowed values (None allowed), or a callable(v) -> bool."""
    problems = []
    for name, kind in spec.items():
        if name not in data:
            problems.append(f"missing field {name!r}")
            continue
        v = data[name]
        if kind is str:
            if not isinstance(v, str):
                problems.append(
                    f"field {name!r} must be a string, "
                    f"got {type(v).__name__}"
                )
        elif kind is list:
            if not isinstance(v, list) or not all(
                isinstance(x, str) for x in v
            ):
                problems.append(
                    f"field {name!r} must be a list of strings"
                )
        elif isinstance(kind, tuple):
            if v is not None and v not in kind:
                problems.append(
                    f"field {name!r} must be one of {kind} "
                    f"or null, got {v!r}"
                )
        elif callable(kind):
            if not kind(v):
                problems.append(f"field {name!r} failed validation")
    return problems


def _llm_json(prompt: str, spec: Dict[str, Any], llm_call) -> Dict[str, Any]:
    """One LLM call under the JSON contract. Returns only
    the spec fields. On a failed first response, ONE
    targeted repair retry asks only for the problem
    fields, merged over the good part of the first
    response. A second failure raises ValueError with
    both raw responses attached."""
    raw = llm_call(prompt)
    try:
        data = _extract_json(raw)
    except ValueError:
        data = {}
        problems = [f"response is not JSON: {str(raw)[:500]!r}"]
    else:
        problems = _validate_fields(data, spec)
    if not problems:
        return {k: data[k] for k in spec}

    problem_fields = []
    for p in problems:
        for name in spec:
            if f"{name!r}" in p and name not in problem_fields:
                problem_fields.append(name)
    if not problem_fields:
        problem_fields = list(spec)
    repair_prompt = (
        "Your previous response had these problems:\n"
        + "\n".join(f"- {p}" for p in problems)
        + "\nReturn ONLY a JSON object with exactly these fields:\n"
        + json.dumps(
            {k: _type_hint(spec[k]) for k in problem_fields}, indent=2
        )
        + '\nEvery field must be a "key": value pair.\n\n'
        + f"Previous response:\n{raw}"
    )
    raw2 = llm_call(repair_prompt)
    try:
        data2 = _extract_json(raw2)
    except ValueError:
        raise ValueError(
            "LLM response failed validation after repair: "
            f"{problems}; first response: {raw!r}; "
            f"repair response: {raw2!r}"
        )
    merged = {**data, **data2}
    problems2 = _validate_fields(merged, spec)
    if problems2:
        raise ValueError(
            "LLM response failed validation after repair: "
            f"{problems2}; first response: {raw!r}; "
            f"repair response: {raw2!r}"
        )
    return {k: merged[k] for k in spec}


_SUMMARY_SPEC = {
    "summary": lambda v: isinstance(v, str) and bool(v.strip()),
    "issues": list,
}


def _summary_prompt(case_name: str, turns_text: str) -> str:
    """Direct summary over the first turns: no seed
    extraction, no thread expansion — the summary is
    prompted on the transcript itself."""
    return (
        "You are forbidden from using outside knowledge. "
        "Based only on the case name and the transcript turns "
        "provided, summarize the case and what was argued. "
        "Do not infer or guess anything not in the turns.\n\n"
        f"Case Name:\n{case_name}\n\n"
        f"Transcript (first turns):\n{turns_text}\n\n"
        "Return ONLY a JSON object with exactly these fields, "
        "in this order:\n"
        "{\n"
        '  "summary": "<a few sentences: what the case is about '
        'and what was argued>",\n'
        '  "issues": ["<each legal question or issue as stated '
        'in the argument>"]\n'
        "}\n"
        'Every field must be a "key": value pair.'
    )


def analyze_speakers(
    transcript: List[Dict[str, Any]],
    block_size: int = 7,
    run_dom_threshold: float = 0.75,
    min_freq_ratio: float = 0.03,
) -> List[Dict[str, Any]]:
    """Port of the old get_transcript_speakers, off pandas
    and onto plain [{id, speaker, content}] records.
    Same thresholds (block_size 7 is what get_case_meta
    used) and the same structural classification:
    ADVOCATE_LIKE = one dominant cluster, JUSTICE_LIKE =
    multiple clusters spread across the transcript,
    ARTIFACT = the rest. One difference: the old version
    returned only the advocate-like names. This returns
    every classified speaker, so a wrong role guess is
    inspectable instead of silent. Deterministic: sorted
    by frequency desc, then name."""
    speakers = [r.get("speaker", "") for r in transcript]
    n = len(speakers)
    if n == 0:
        return []
    freq = Counter(speakers)
    freq_threshold = int(n * min_freq_ratio)
    blocks: Dict[str, set] = {}
    for i, s in enumerate(speakers):
        blocks.setdefault(s, set()).add(i // block_size)

    out = []
    for speaker, count in freq.items():
        if count < freq_threshold:
            continue
        bl = sorted(blocks[speaker])
        cluster_count = 1
        run_lengths = []
        run_len = 1
        for i in range(1, len(bl)):
            if bl[i] == bl[i - 1] + 1:
                run_len += 1
            else:
                run_lengths.append(run_len)
                run_len = 1
                cluster_count += 1
        run_lengths.append(run_len)
        max_run = max(run_lengths)
        n_blocks = len(bl)
        run_dom = max_run / n_blocks if n_blocks else 0.0
        if cluster_count <= 5 and run_dom >= run_dom_threshold:
            role = "advocate_like"
        elif cluster_count >= 3:
            role = "justice_like"
        else:
            role = "artifact"
        out.append({
            "name": speaker,
            "role": role,
            "n_turns": count,
            "frequency": count,
            "n_blocks": n_blocks,
            "cluster_count": cluster_count,
            "max_cluster_run": max_run,
            "run_dominance": round(run_dom, 3),
        })
    out.sort(key=lambda s: (-s["frequency"], s["name"]))
    return out


def _first_turns_text(
    transcript: List[Dict[str, Any]], max_words: int
) -> tuple:
    """First turns up to a max-words budget, cut at a turn
    boundary — never mid-turn. A turn that would exceed
    the budget is left out entirely; if no turn fits,
    the first turn is included whole. Returns
    (text, n_turns_used)."""
    total = 0
    used = []
    for rec in transcript:
        content = rec.get("content", "") or ""
        words = len(content.split())
        if used and total + words > max_words:
            break
        used.append(rec)
        total += words
    text = "\n".join(
        f"{r.get('speaker', '')}: {r.get('content', '')}" for r in used
    )
    return text, len(used)


# ------------------------------------------------------------------
# Transcription — port of the old run_whisper_on_chunks /
# transcribe_oral_argument, with the bad parts removed:
# - model path is a parameter, not the hardcoded LMStudio
#   path in the old code.
# - output is processed/whisper.json, not a per-file .csv +
#   audio_txt/index.csv registry. File existence is the
#   done-marker, same skip-if-exists pattern as downloads.
# - chunks go in a temp/ folder inside the argument's
#   processed/ dir (not the system temp dir, and not
#   raw/temp/ as the old code did). It is removed after
#   a successful run — 120s wavs are far larger than
#   the MP3, so leaving them would cost hundreds of MB
#   per argument. A failed run leaves temp/ in place
#   for inspection; re-running overwrites the same
#   chunk filenames.
# - mlx_whisper and pydub are imported lazily, inside the
#   functions that need them — importing this module never
#   requires them. Both loaders are module-level functions
#   so tests can stub them without a real model or audio.
# - word_timestamps defaults True: the point of
#   transcribing an MP3 you already have an official
#   transcript for is timing — aligning turns to audio
#   for clips — and that needs words, not segments.
#   Segment mode is still available via the parameter.
# ------------------------------------------------------------------

# Default Whisper model: the mlx-community turbo build
# under LMStudio's models dir. This is the one the old
# code hardcoded, and the one mlx_whisper can load — the
# xkeyC gguf build in the same folder is a llama.cpp
# format, not an mlx model. One place to change it.
DEFAULT_WHISPER_MODEL_PATH = (
    "/Users/pense/.lmstudio/models/mlx-community/"
    "whisper-large-v3-turbo"
)


def _discover_whisper_model(models_root=None) -> str | None:
    """Find the Whisper model under the LMStudio models
    dir (~/.lmstudio/models). Returns the path when
    exactly one directory with 'whisper' in its name is
    found, None when there is none, and raises listing
    the candidates when there are several — never guess
    between models. Discovery runs at postprocess time,
    not at __init__, so constructing the datasource never
    fails for want of a model."""
    root = Path(models_root) if models_root else Path.home() / ".lmstudio" / "models"
    if not root.exists():
        return None
    candidates = sorted({
        p for p in root.rglob("*")
        if p.is_dir() and "whisper" in p.name.lower()
        # GGUF builds are llama.cpp format, not mlx —
        # mlx_whisper cannot load them, so they are not
        # candidates at all.
        and "gguf" not in p.name.lower()
    })
    if len(candidates) == 1:
        return str(candidates[0])
    if len(candidates) > 1:
        raise ValueError(
            "several Whisper models found under "
            f"{root}: {[str(p) for p in candidates]}; "
            "pass model_path= explicitly"
        )
    return None


def _load_mp3(fpath):
    """AudioSegment for an MP3. pydub import lives here,
    not at module import time."""
    from pydub import AudioSegment
    return AudioSegment.from_mp3(str(fpath))


def _transcribe_chunk(wav_path, model_path, word_timestamps):
    """One mlx_whisper.transcribe call. Import lives here,
    not at module import time."""
    import mlx_whisper
    return mlx_whisper.transcribe(
        str(wav_path),
        path_or_hf_repo=model_path,
        word_timestamps=word_timestamps,
    )


def run_whisper_on_chunks(
    fpath,
    model_path,
    chunk_duration: int = 120000,
    overlap: int = 2000,
    sleep_duration: float = 5,
    word_timestamps: bool = True,
    verbose: bool = False,
    load_mp3=None,
    transcribe_chunk=None,
    temp_dir=None,
) -> List[Dict[str, Any]]:
    """MP3 -> timed [{text, start, end}] records.

    Chunks are 120s by default (what
    transcribe_oral_argument used, not run_whisper's
    60s default), each extended by `overlap` ms into the
    next chunk; chunk n's timestamps are offset by
    n * chunk_duration. The merge enforces monotonic
    timestamps (a start before the last end is pushed to
    last end + 0.01) and, in word mode, drops a word
    identical to the previous one — the overlap region
    is transcribed twice, and the duplicate is the
    second copy. Pure apart from the two loaders, which
    default to the real ones and can be stubbed.
    Returns segments in segment mode, words in word mode.

    temp_dir is where the chunk wavs live while
    transcribing; the caller passes the argument's
    processed/temp/ dir. It is removed after a
    successful run and left in place on failure, for
    inspection. None keeps the old TemporaryDirectory
    behaviour (direct callers / tests only).
    """
    load_mp3 = load_mp3 or _load_mp3
    transcribe_chunk = transcribe_chunk or _transcribe_chunk

    audio = load_mp3(fpath)
    audio_duration_ms = audio.duration_seconds * 1000
    num_splits = math.ceil(audio_duration_ms / chunk_duration)

    merged: List[Dict[str, Any]] = []
    last_end = 0.0
    last_word_text = None

    tempdir = Path(temp_dir) if temp_dir is not None else None
    own_tempdir = tempdir is None
    if own_tempdir:
        import tempfile
        tempdir = Path(
            tempfile.mkdtemp(prefix="whisper_chunks_")
        )
    tempdir.mkdir(parents=True, exist_ok=True)
    try:
        # Export chunks first, then transcribe.
        for n in range(num_splits):
            start = n * chunk_duration
            stop = (n + 1) * chunk_duration + overlap
            clip = audio[start:stop]
            clip.export(
                str(tempdir / f"short_test_clip_{n}.wav"),
                format="wav",
            )

        for n in range(num_splits):
            if verbose:
                print(f"Processing chunk {n + 1}/{num_splits}")

            offset = n * (chunk_duration / 1000.0)
            result = transcribe_chunk(
                tempdir / f"short_test_clip_{n}.wav",
                model_path,
                word_timestamps,
            )
            time.sleep(sleep_duration)

            if not word_timestamps:
                for seg in result["segments"]:
                    seg_start = seg["start"] + offset
                    seg_end = seg["end"] + offset
                    if seg_start < last_end:
                        seg_start = last_end + 0.01
                    if seg_end < seg_start:
                        seg_end = seg_start + 0.01
                    merged.append({
                        "text": seg["text"].strip(),
                        "start": seg_start,
                        "end": seg_end,
                    })
                    last_end = seg_end
                continue

            for seg in result["segments"]:
                for w in seg["words"]:
                    text = w["word"].strip()
                    if not text:
                        continue
                    # Dedupe on text, not timestamp jitter:
                    # the overlap region is transcribed twice.
                    if text == last_word_text:
                        continue
                    start = w["start"] + offset
                    end = w["end"] + offset
                    if start < last_end:
                        start = last_end + 0.01
                    if end < start:
                        end = start + 0.01
                    merged.append({
                        "text": text,
                        "start": start,
                        "end": end,
                    })
                    last_end = end
                    last_word_text = text
    except Exception:
        # Failed run: leave temp_dir in place for
        # inspection; re-running overwrites the same
        # chunk filenames.
        raise
    else:
        shutil.rmtree(tempdir, ignore_errors=True)

    return merged


# ------------------------------------------------------------------
# Datasource
# ------------------------------------------------------------------

class DataSourceScotus(DataSourceBase):
    """Case-centric SCOTUS datasource (see module docstring)."""

    repr_slots = [
        "oral_argument_audio",
        "oral_argument_transcript_pdf",
    ]

    def __init__(
        self,
        name: str,
        base_dir: str,          # cases root: .../scotus/cases
        log_path: str,          # .../scotus/scotus_log.json
        index_path: str,        # .../scotus/scotus_index.json
        ds_web_byte,            # DataSourceWebByte, for raw downloads
        adapters=None,          # {"oral_argument": ScotusOralArgumentAdapter(...)}
        fs=None,
        config=None,
        download_sleep_range: tuple = (5, 10),
        llm_call=None,          # callable(prompt) -> str; used by
                                # postprocessing and by the docket
                                # mode's fetch (the orders-index
                                # LLM fallback for unresolved
                                # grants). Optional: postprocess()
                                # takes a per-call override, and
                                # raises if neither is set.
        whisper_model_path=DEFAULT_WHISPER_MODEL_PATH,
                                # Only used by postprocess(
                                # "transcription"). Defaults to the
                                # mlx-community turbo build in the
                                # class (see
                                # DEFAULT_WHISPER_MODEL_PATH) — pass
                                # a different path, or None to fall
                                # back to discovery under
                                # ~/.lmstudio/models.
    ):
        super().__init__(
            name=name,
            log_path=log_path,
            index_path=index_path,
            fs=fs or FileOps(Path("./")),
            adapter=None,
            config=config,
        )

        self.base_dir = Path(base_dir)
        self.ds_web_byte = ds_web_byte
        self.adapters = adapters or {
            "oral_argument": ScotusOralArgumentAdapter(),
        }
        # Pacing between downloads on a sweep (e.g. a 2026
        # year run): a random pause in this range before
        # each real download, PDF and MP3 alike. A re-run
        # that skips existing files takes no pauses.
        self.download_sleep_range = download_sleep_range
        self.llm_call = llm_call
        self.whisper_model_path = whisper_model_path

        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not log_file.exists():
            self.fs.write_json(log_file, [])

    def describe(self) -> Dict[str, Any]:
        desc = super().describe()
        desc["adapters"] = {
            source: adapter.describe()
            for source, adapter in self.adapters.items()
        }
        # The docket mode is not an adapter (no entry above): it
        # lives in scotus_docket.py and is used only on
        # mode="docket" (see _fetch_docket / _apply_docket_update).
        desc["modes"] = ["oral_argument", "docket"]
        desc["postprocess_modes"] = ["metadata", "transcription"]
        desc["llm_call"] = self.llm_call is not None
        desc["whisper_model_path"] = self.whisper_model_path
        return desc

    # -- Case folders ------------------------------------------------
    def _case_dir(self, docket_number: str, case_name: str) -> Path:
        """Existing case dir for this docket if one is already
        on disk (matched by docket prefix, so a case-name
        change never orphans a folder); otherwise the new
        canonical path."""
        if self.base_dir.exists():
            for child in self.base_dir.iterdir():
                if child.is_dir() and child.name.startswith(f"{docket_number}_"):
                    return child
        return self.base_dir / f"{docket_number}_{case_slug(case_name)}"

    def get_case(self, docket_number: str) -> Dict[str, Any]:
        """The case dict (case.json) for one docket number.

        This is the datasource's case query: it finds the
        case through the log — the record for the docket
        carries the case folder in its metadata (case_dir,
        relative to base_dir) — falling back to the
        filesystem docket-prefix search (_case_dir, plus
        base_dir / "cases" when base_dir is the data root
        rather than the cases folder itself) when the log
        has no case folder recorded. Raises ValueError when
        the docket has no case anywhere. A case that is only
        in staging (not yet promoted to the data tree) is
        not found here — the datasource only reads the data
        tree."""
        # 1. The log: the datasource's own index. The record
        # for the docket carries the case folder.
        log = self.retrieve_log({"id": docket_number}) or {}
        meta = log.get("metadata") or {}
        case_dir = None
        case_dir_rel = meta.get("case_dir")
        if case_dir_rel:
            case_dir = (
                self.base_dir / case_dir_rel
                if not Path(case_dir_rel).is_absolute()
                else Path(case_dir_rel)
            )
            if not (case_dir / "case.json").exists():
                case_dir = None
        # 2. The filesystem: _case_dir finds an existing
        # folder by docket prefix under base_dir; also check
        # base_dir / "cases" when base_dir is the data root.
        if case_dir is None:
            found = Path(self._case_dir(
                docket_number, meta.get("case_name") or docket_number))
            if (found / "case.json").exists():
                case_dir = found
            else:
                cases_root = self.base_dir / "cases"
                if cases_root.is_dir():
                    for child in cases_root.iterdir():
                        if (child.is_dir()
                                and child.name.startswith(
                                    f"{docket_number}_")
                                and (child / "case.json").exists()):
                            case_dir = child
                            break
        if case_dir is None or not (case_dir / "case.json").exists():
            raise ValueError(
                f"no case for docket {docket_number} under "
                f"{self.base_dir} — not in the log and no "
                f"{docket_number}_* folder holding case.json in "
                f"{self.base_dir} or {self.base_dir / 'cases'}. "
                f"A case that is only in staging (not yet "
                f"promoted to the data tree) is not found here.")
        return self.fs.read_json(case_dir / "case.json")

    @staticmethod
    def _rel(path: Path, base: Path) -> str:
        try:
            return str(path.relative_to(base))
        except ValueError:
            return str(path)

    @staticmethod
    def _current_term_year() -> str:
        """The October Term year in progress now.

        A term starts in October, so Oct-Dec belong to that
        calendar year's term and Jan-Sep to the previous
        year's (e.g. Feb 2027 is still OT 2026).
        """
        now = datetime.now()
        return str(now.year if now.month >= 10 else now.year - 1)

    def update(self):
        """Refresh the index, then ingest what's new.

        Parameterless entry point (see DataSourceBase.update):
        the docket mode runs first (sweep the Orders index for
        newly granted cases, build/refresh their staging
        timelines, sync them into data/), then the oral-argument
        sweep of the current October Term year. fetch() with a
        year discovers it and upserts the index, and run()
        ingests only the arguments that are incomplete in
        the log — so a re-run is a no-op when nothing is new.
        Returns the concatenated per-task results (docket
        results first, then argument results). For a specific
        year, call run(mode="oral_argument", year="...")
        directly.
        """
        docket_results = self.run(mode="docket")
        argument_results = self.run(
            mode="oral_argument",
            year=self._current_term_year(),
        )
        return docket_results + argument_results

    # -- FETCH (pure discovery + index upsert, no downloads) -------
    def fetch(
        self,
        mode: str,
        year: str | None = None,
        docket_number: str | None = None,
        date_argued: str | None = None,
        max_tasks: int | None = None,
        max_lists: int | None = None,
        terms=None,
    ) -> List[IngestionTask]:
        if mode == "docket":
            return self._fetch_docket(
                docket_number=docket_number,
                max_tasks=max_tasks,
                max_lists=max_lists,
                terms=terms,
            )
        if mode == "reingest":
            return self._fetch_reingest(
                year=year,
                docket_number=docket_number,
                date_argued=date_argued,
                max_tasks=max_tasks,
            )
        if mode not in self.adapters:
            raise ValueError(
                f"Unknown mode/source: {mode!r} "
                f"(known: {sorted(self.adapters)})"
            )
        adapter = self.adapters[mode]

        if docket_number is not None:
            # Single argument: index lookup only. If the index
            # doesn't know the docket, raise — do not scrape.
            # Multiple arguments for one docket (Callais):
            # latest by date, unless date_argued picks one.
            records = [
                r for r in self.read_index()
                if (r.get("metadata") or {}).get("docket_number") == docket_number
                and (r.get("source") or (r.get("metadata") or {}).get("source")) == mode
            ]
            if not records:
                raise ValueError(
                    f"Docket {docket_number} not found in index "
                    f"(run mode={mode!r} with a year first)"
                )
            records.sort(key=lambda r: (r.get("metadata") or {}).get("date_argued", ""))
            if date_argued is not None:
                wanted = parse_argued_date(date_argued)
                records = [
                    r for r in records
                    if (r.get("metadata") or {}).get("date_argued") == wanted
                ]
                if not records:
                    raise ValueError(
                        f"Docket {docket_number} has no argument on {wanted}"
                    )
            rec = records[-1]
            tasks = [self._make_task(rec)]
        elif year is not None:
            # Year sweep: discover, upsert the index, then
            # tasks for arguments that are incomplete in the log.
            discovered = adapter.discover_year(str(year))
            self.upsert_index_records(discovered)
            tasks = [
                self._make_task(r) for r in discovered
                if not self._argument_complete(r)
            ]
            tasks.sort(key=lambda t: t["metadata"]["date_argued"])
        else:
            raise ValueError(
                "mode='oral_argument' needs year= or docket_number="
            )

        if max_tasks is not None:
            tasks = tasks[:max_tasks]
        return tasks

    # -- DOCKET MODE (scotus_docket.py; not an adapter) -----------
    # The docket mode is a deliberate explicit branch, not a
    # conforming adapter: fetch() gains a docket branch next to
    # reingest, and apply_update() branches on the task's source.
    # The seen-record the standalone pipeline kept as a file is
    # replaced by the index (one record per parsed list, id the
    # list URL, so zero-grant lists are remembered as seen).
    # grants.json is back in the staging root (the standalone
    # pipeline's file, keyed by docket): it is the grant registry
    # the mode reads and writes. The index holds no grant records.

    @staticmethod
    def _docket_module():
        """Import scotus_docket.py lazily, from this file's own
        directory. The datasource still imports fine if the
        module is absent; mode="docket" raises a clear error
        naming it instead."""
        import sys

        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        try:
            import scotus_docket
        except ImportError as exc:
            raise ImportError(
                "mode='docket' needs scotus_docket.py next to "
                "the datasource file"
            ) from exc
        return scotus_docket

    def _staging_root(self) -> Path:
        """The docket mode's staging root: the sibling folder
        docket_staging, next to data/ (base_dir is the cases
        root)."""
        return self._docket_module().staging_root_for(self.base_dir)

    def _fetch_docket(
        self,
        docket_number: str | None = None,
        max_tasks: int | None = None,
        max_lists: int | None = None,
        terms=None,
    ) -> List[IngestionTask]:
        """Docket-mode fetch: sweep the Orders index, record the
        new grants, repair any grants the sweep missed from the
        Granted & Noted List, return tasks. The sweep fetches only the index
        page and the list PDFs (discovery) and reads staging
        case.json files to decide each case's status; it downloads
        no reference PDFs and sleeps never.

        State lives in two places, by design: the index holds
        only the sweep cursor (orders_list records, so a list is
        never re-parsed), and grants.json in the staging root
        holds the grant registry (keyed by docket). The new grants
        a sweep finds are recorded into grants.json here, at
        discovery time — before any build runs — so a failed first
        build is retried on the next run: the list is already
        marked seen, so the sweep would never re-find the grant.
        That write is discovery bookkeeping, the same class as
        the index upsert below, not ingest. apply_update()
        upserts the grant again after a successful build
        (idempotent).

        - docket_number: one case only (grants.json lookup, like
          the oral_argument single-docket path). A targeted run
          forces the case as pending, even if closed — a
          refresh, like rebuild.
        - max_lists: parse at most this many new lists (most
          recent first); the rest stay unseen in the index and
          are picked up next run.
        - terms: full term years to sweep instead of the current
          term only (e.g. ["2025"] walks OT 2025 — the backfill;
          ["2026", "2025"] walks both). Each term's page is the
          index base + the two-digit suffix. None (the default)
          sweeps the current term only. The backfill builds the
          whole term's grants; decided cases land as closed and
          are skipped on refresh, and the carryover cases refresh
          normally. update() never passes terms.
        - max_tasks: cap the actionable tasks (builds first,
          then refreshes); closed cases are appended after the
          cap as "exists" tasks (they cost nothing).
        A list that fails to parse produces an "error" task (id
        the list URL) so the failure is visible in the run
        result; it is never marked seen, so the next run
        retries it.
        """
        docket_mod = self._docket_module()
        get_url_fn = self.adapters["oral_argument"].get_url_fn
        staging_root = self._staging_root()
        # One-time port (migration only, a no-op once grants.json
        # exists): the first mode build kept grants in the index;
        # write grants.json from those records so nothing is lost
        # in the move.
        docket_mod.port_index_grants(self.read_index(), staging_root)
        if docket_number is not None:
            grant = docket_mod.read_grants(staging_root).get(docket_number)
            if grant is None:
                raise ValueError(
                    f"Docket {docket_number} not found in grants.json "
                    "(run mode='docket' first)"
                )
            return [docket_mod.make_docket_task(grant, "pending")]

        seen_urls = {
            r["id"] for r in self.read_index()
            if (r.get("metadata") or {}).get("record_kind") == "orders_list"
        }
        known = docket_mod.read_grants(staging_root)
        records, sweep_report = docket_mod.sweep_orders_index(
            seen_urls=seen_urls,
            seen_dockets=set(known),
            fetch_index_fn=get_url_fn,
            llm_call=self.llm_call,
            max_lists=max_lists,
            terms=terms,
        )
        if records:
            self.upsert_index_records(records)
        # Record the newly swept grants now (see docstring): the
        # build below may fail, and the list is already seen.
        new_grants = {
            g["docket_number"]: g for g in sweep_report.get("grants", [])
        }
        if new_grants:
            docket_mod.record_grants(staging_root, list(new_grants.values()))

        # Repair: second discovery source (Granted & Noted List).
        # Runs even when the sweep is a no-op — that is the case it
        # exists for (a grant the sweep's parser missed on an
        # already-seen list). Repaired grants are ordinary grants:
        # recorded at discovery time, built like swept ones.
        repair_terms = terms
        if repair_terms is None:
            # Grants from the end of the previous term (long
            # conference, early-October orders, carryovers argued
            # this term) live on that term's index page, not the
            # current one — the repair must look at both, or it
            # can never match them.
            current = self._current_term_year()
            repair_terms = [current, str(int(current) - 1)]
        repair_grants, repair_records, repair_report = docket_mod.repair_missing_grants(
            known_dockets=set(docket_mod.read_grants(staging_root)),
            seen_urls=seen_urls,
            fetch_index_fn=get_url_fn,
            llm_call=self.llm_call,
            terms=repair_terms,
        )
        if repair_records:
            self.upsert_index_records(repair_records)
        repaired = {}
        if repair_grants:
            docket_mod.record_grants(staging_root, repair_grants)
            repaired = {g["docket_number"]: g for g in repair_grants}
        repair_summary = {
            "list_dockets": repair_report["list_dockets"],
            "missing": repair_report["missing"],
            "repaired": repair_report["repaired"],
            "unconfirmed": [u["docket"] for u in repair_report["unconfirmed"]],
        }

        # Tasks for every grant: the new ones are builds, the
        # known ones are refreshes (open), rebuilds (unbuilt) or
        # closed cases.
        builds, refreshes, closed = [], [], []
        for docket, grant in sorted({**known, **new_grants, **repaired}.items()):
            if docket in new_grants or docket in repaired:
                builds.append(grant)
                continue
            state = docket_mod.docket_case_state(staging_root, docket)
            if state == "unbuilt":
                builds.append(grant)
            elif state == "open":
                refreshes.append(grant)
            else:
                closed.append(grant)
        actionable = builds + refreshes
        if max_tasks is not None:
            actionable = actionable[:max_tasks]
        tasks = [docket_mod.make_docket_task(g, "pending") for g in actionable]
        tasks += [docket_mod.make_docket_task(g, "exists") for g in closed]
        # The repair counts ride on the repaired tasks' metadata (so
        # they land in those tasks' log records) — the run report's
        # only fetch-level surfacing is the tasks themselves, and
        # fetch must not log events (fetch purity).
        for task in tasks:
            if task["id"] in repaired:
                task["metadata"]["docket_repair"] = repair_summary
        # Sweep errors surface as error tasks (no apply, no log
        # record — _run_task logs them and returns them as errors).
        for err in sweep_report.get("errors", []):
            tasks.append({
                "id": err["url"],
                "status": "error",
                "metadata": {
                    "facet": "docket",
                    "source": "docket",
                    "record_kind": "orders_list",
                    "source_url": err["url"],
                    "error": err["error"],
                },
            })
        # Repair failures surface the same way. An unconfirmed
        # docket creates nothing and is retried on the next run; a
        # failed Granted-list fetch never blocks the sweep results.
        for u in repair_report.get("unconfirmed", []):
            tasks.append({
                "id": u["docket"],
                "status": "error",
                "metadata": {
                    "facet": "docket",
                    "source": "docket",
                    "docket_number": u["docket"],
                    "case_name": u.get("case_name"),
                    "record_kind": "repair_unconfirmed",
                    "error": u["reason"],
                    "docket_repair": repair_summary,
                },
            })
        for err in repair_report.get("errors", []):
            tasks.append({
                "id": err.get("url") or "docket_repair",
                "status": "error",
                "metadata": {
                    "facet": "docket",
                    "source": "docket",
                    "record_kind": "repair_error",
                    "source_url": err.get("url"),
                    "error": err.get("error"),
                    "docket_repair": repair_summary,
                },
            })
        return tasks

    def _apply_docket_update(self, metadata):
        """Apply one docket task: build/refresh the staging case
        for this docket, then sync it into data/ if a case
        already exists there. Returns the metadata (merged into
        the log record by _item_record); the per-run detail is
        logged as one docket event so it is in the run result."""
        docket_mod = self._docket_module()
        docket = metadata["docket_number"]
        staging_root = self._staging_root()

        def _download_ref(url, dest_dir, filename=None):
            # ds_web_byte.download_file returns a Path (or
            # raises); a failed reference download records a
            # download_error on the event instead of failing
            # the task. It skips files that already exist
            # (write-once), taking no pause for them.
            try:
                return self.ds_web_byte.download_file(
                    url, dest_dir, filename=filename,
                    sleep_range=self.download_sleep_range)
            except Exception:
                return None

        result = docket_mod.build_docket_case(
            docket, metadata, staging_root,
            get_url_fn=self.adapters["oral_argument"].get_url_fn,
            download_fn=_download_ref,
            llm_call=self.llm_call,
        )
        if not result.get("case_built"):
            # The case is not actually built (no cert_granted
            # event) — fail loud so the task is an error and is
            # retried on the next run, like the pipeline's
            # failed builds.
            raise RuntimeError(
                f"docket {docket}: no cert_granted event in case.json "
                f"({len(result.get('events', []))} events, "
                f"{len(result.get('skipped', []))} skipped)"
            )
        # The grant is confirmed in grants.json (idempotent — the
        # sweep already recorded it at discovery time, and this
        # upsert from the task metadata never clobbers the span
        # the sweep stored).
        docket_mod.record_grant(staging_root, metadata)
        sync = docket_mod.sync_staging_to_data(
            staging_root, self.base_dir, docket)
        summary = {
            "n_events": len(result.get("events", [])),
            "n_new_events": result.get("n_new_events", 0),
            "new_events": result.get("new_events", []),
            "n_downloaded": len(result.get("downloaded", [])),
            "n_documents_downloaded": len(
                result.get("documents_downloaded", [])),
            "n_skipped": len(result.get("skipped", [])),
            "synced": sync,
            # The miss report: rows the rules still miss. A refresh
            # that types nothing new still lists them, so the
            # promotion backlog stays visible until a rule covers it.
            "unclassified": result.get("unclassified", []),
            "needs_rule": result.get("needs_rule", []),
            "llm_typed": result.get("llm_typed", []),
            "proposed_rules": result.get("proposed_rules", []),
            "llm_failed": result.get("llm_failed", []),
        }
        self.log_event(
            "docket_refreshed" if not result.get("is_build") else "docket_built",
            task_id=docket,
            payload=summary,
        )
        metadata.update({
            "id": docket,
            "staging_case_dir": str(
                Path(result["case_dir"]).relative_to(staging_root)),
            "timeline": result["case"]["timeline"],
            "docket": summary,
        })
        return metadata

    def _promote_staging_case(self, docket, case_name):
        """Copy a staging case into data/ (the promotion), or
        None. A no-op when the docket module is absent, when
        there is no staging case, or when a data/ folder already
        exists for the docket — so the argument path works
        unchanged without the docket mode."""
        try:
            docket_mod = self._docket_module()
        except ImportError:
            return None
        return docket_mod.promote_staging_case(
            self._staging_root(), self.base_dir, docket, case_name)

    def _fetch_reingest(
        self,
        year: str | None = None,
        docket_number: str | None = None,
        date_argued: str | None = None,
        max_tasks: int | None = None,
    ) -> List[IngestionTask]:
        """Re-discover, then re-ingest only what moved.

        Detail pages can point at the wrong media (Hoffmann's
        page linked Rutledge's PDF/MP3), so the index is not
        a one-time truth -- reindexing is a recurring repair,
        and it belongs in the datasource, not in a notebook
        reaching into ds.adapters. This mode re-fetches the
        detail page(s), upserts the corrected index
        record(s), and returns tasks only for arguments
        whose transcript_url or audio_url changed. The
        download then re-runs for exactly those; unchanged
        arguments are left alone, and a second run with
        nothing changed returns no tasks.
        """
        adapter = self.adapters["oral_argument"]
        if docket_number is not None:
            old = [
                r for r in self.read_index()
                if (r.get("metadata") or {}).get("docket_number")
                == docket_number
                and (r.get("source")
                     or (r.get("metadata") or {}).get("source"))
                == "oral_argument"
            ]
            if not old:
                raise ValueError(
                    f"Docket {docket_number} not found in index "
                    "(run mode='oral_argument' with a year first)"
                )
            old.sort(
                key=lambda r: (r.get("metadata") or {}).get(
                    "date_argued", ""
                )
            )
            if date_argued is not None:
                wanted = parse_argued_date(date_argued)
                old = [
                    r for r in old
                    if (r.get("metadata") or {}).get("date_argued")
                    == wanted
                ]
                if not old:
                    raise ValueError(
                        f"Docket {docket_number} has no argument "
                        f"on {wanted}"
                    )
            rec = old[-1]
            source_url = rec.get("source_url")
            if not source_url:
                raise ValueError(
                    f"index record for {docket_number} has no "
                    "source_url to re-fetch (re-discover with a "
                    "year first)"
                )
            detail = adapter.parse_detail(
                adapter.get_url_fn(source_url), source_url
            )
            if not detail["docket_number"] or not detail[
                "date_argued_raw"
            ]:
                raise ValueError(
                    f"detail page has no docket/date: {source_url}"
                )
            if detail["docket_number"] != docket_number:
                raise ValueError(
                    f"detail page {source_url} now describes "
                    f"docket {detail['docket_number']}, not "
                    f"{docket_number}"
                )
            new_rec = adapter._record_from_detail(detail, source_url)
            self.upsert_index_records([new_rec])
            old_meta = rec.get("metadata") or {}
            new_meta = new_rec.get("metadata") or {}
            if (
                old_meta.get("transcript_url")
                == new_meta.get("transcript_url")
                and old_meta.get("audio_url")
                == new_meta.get("audio_url")
            ):
                return []
            tasks = [self._make_task(new_rec)]
        elif year is not None:
            old_by_id = {
                r.get("id"): r for r in self.read_index()
            }
            discovered = adapter.discover_year(str(year))
            self.upsert_index_records(discovered)
            tasks = []
            for r in discovered:
                old_rec = old_by_id.get(r.get("id"))
                if old_rec is None:
                    # Brand-new to the index: not a repair, the
                    # year sweep's job -- leave it alone.
                    continue
                old_meta = old_rec.get("metadata") or {}
                new_meta = r.get("metadata") or {}
                if (
                    old_meta.get("transcript_url")
                    != new_meta.get("transcript_url")
                    or old_meta.get("audio_url")
                    != new_meta.get("audio_url")
                ):
                    tasks.append(self._make_task(r))
            tasks.sort(key=lambda t: t["metadata"]["date_argued"])
        else:
            raise ValueError(
                "mode='reingest' needs year= or docket_number="
            )
        if max_tasks is not None:
            tasks = tasks[:max_tasks]
        return tasks

    def _argument_complete(self, index_record: Dict[str, Any]) -> bool:
        """True when this argument is already fully ingested:
        an entry in the case log record, with nothing missing
        and both files present on disk."""
        meta = index_record.get("metadata") or {}
        docket = meta.get("docket_number")
        date_argued = meta.get("date_argued")
        if not docket or not date_argued:
            return False
        log = self.retrieve_log({"id": docket})
        if not log:
            return False
        args = (log.get("metadata") or {}).get("arguments") or []
        entry = next(
            (a for a in args if a.get("date_argued") == date_argued), None
        )
        if entry is None or entry.get("missing"):
            return False
        for key in ("transcript_path", "audio_path"):
            rel = entry.get(key)
            if rel and not (self.base_dir / rel).exists():
                # Path is stored relative to the cases root;
                # a stored absolute path is checked as-is.
                if not Path(rel).exists():
                    return False
        return True

    @staticmethod
    def _make_task(index_record: Dict[str, Any]) -> IngestionTask:
        """Task id is the CASE id (docket number) — the log
        record is per-case. The argument is identified inside
        the task by argument_id (docket_date)."""
        meta = index_record.get("metadata") or {}
        # argument_id is the docket_date key, NOT the index id:
        # the index id is source-qualified
        # ("oral_argument_25-459_2026-10-14"), the argument key
        # is not ("25-459_2026-10-14"). Fall back to the index
        # id itself for index files written before the
        # source-qualified ids existed.
        argument_id = meta.get("argument_id") or index_record["id"]
        return {
            "id": meta["docket_number"],
            "status": "pending",
            "metadata": {
                "facet": "oral_argument",
                "source": index_record.get("source") or (meta.get("source")),
                "argument_id": argument_id,
                "docket_number": meta["docket_number"],
                "case_name": meta.get("case_name") or meta["docket_number"],
                "date_argued": meta["date_argued"],
                "transcript_url": meta.get("transcript_url"),
                "audio_url": meta.get("audio_url"),
                "source_url": index_record.get("source_url"),
            },
        }

    # -- APPLY --------------------------------------------------------
    def apply_update(self):
        metadata = self.context.metadata
        if (metadata.get("source") or metadata.get("facet")) == "docket":
            return self._apply_docket_update(metadata)
        docket = metadata["docket_number"]
        case_name = metadata["case_name"]
        date_argued = metadata["date_argued"]
        argument_id = metadata["argument_id"]

        # Docket-mode promotion (a copy, never a move): if the
        # docket mode built this case in staging and it has no
        # case folder in data/ yet, copy it in now so the
        # argument merges into the full timeline instead of
        # starting a bare case. No staging case, or a data/
        # folder already exists for the docket: a no-op. The
        # staging copy stays.
        self._promote_staging_case(docket, case_name)

        case_dir = self._case_dir(docket, case_name)
        argument_dir = case_dir / "oral_arguments" / date_argued
        raw_dir = argument_dir / "raw"
        processed_dir = argument_dir / "processed"
        raw_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        # Downloads (relaxed: at least one file must exist;
        # a missing one is recorded, not fatal).
        missing: List[str] = []
        transcript_path = None
        audio_path = None

        transcript_url = metadata.get("transcript_url")
        if transcript_url:
            fpath = self.ds_web_byte.download_file(
                transcript_url, raw_dir,
                sleep_range=self.download_sleep_range,
            )
            transcript_path = self._rel(fpath, self.base_dir)
        else:
            missing.append("transcript")

        audio_url = metadata.get("audio_url")
        if audio_url:
            fpath = self.ds_web_byte.download_file(
                audio_url, raw_dir,
                sleep_range=self.download_sleep_range,
            )
            audio_path = self._rel(fpath, self.base_dir)
        else:
            missing.append("audio")

        if transcript_path is None and audio_path is None:
            raise RuntimeError(
                f"argument {argument_id}: no transcript or audio URL "
                f"to download"
            )

        # Transcript: PDF -> transcript.json records only.
        transcript_json_path = None
        n_turns = None
        if transcript_path is not None:
            pdf_path = self.base_dir / transcript_path
            records = process_pdf_to_records(pdf_path)
            transcript_json_path = processed_dir / "transcript.json"
            self.fs.write_json(transcript_json_path, records)
            transcript_json_path = self._rel(transcript_json_path, self.base_dir)
            n_turns = len(records)

        argument_entry = {
            "argument_id": argument_id,
            "date_argued": date_argued,
            "transcript_url": transcript_url,
            "audio_url": audio_url,
            "transcript_filename": Path(transcript_path).name if transcript_path else None,
            "audio_filename": Path(audio_path).name if audio_path else None,
            "transcript_path": transcript_json_path,
            "audio_path": audio_path,
            "missing": missing,
            "n_turns": n_turns,
        }

        # case.json: merge, never overwrite wholesale.
        case_json_path = case_dir / "case.json"
        case_data: Dict[str, Any] = {}
        try:
            existing = self.fs.read_json(case_json_path)
            if isinstance(existing, dict):
                case_data = existing
        except Exception:
            case_data = {}
        case_data.update({
            "docket_number": docket,
            "case_name": case_name,
        })
        args = case_data.get("arguments") or []
        args = [a for a in args if a.get("date_argued") != date_argued]
        args.append(argument_entry)
        args.sort(key=lambda a: a.get("date_argued", ""))
        case_data["arguments"] = args
        timeline = case_data.get("timeline") or []
        timeline_entry = {
            "date": date_argued,
            "event": "oral_argument",
            "source_url": metadata.get("source_url"),
        }
        if timeline_entry not in timeline:
            timeline.append(timeline_entry)
            timeline.sort(key=lambda t: t.get("date", ""))
        case_data["timeline"] = timeline
        self.fs.write_json(case_json_path, case_data)

        metadata.update({
            "id": docket,
            "case_dir": self._rel(case_dir, self.base_dir),
            "argument": argument_entry,
            "arguments": args,
            "timeline": timeline,
        })
        return metadata

    # -- LOG RECORD: per-case, merged across arguments --------------
    def _item_record(self, status: str, description: str = "", apply_result: Any = None) -> Dict[str, Any]:
        from ingestion.core.logs import make_item_record

        meta = self.context.metadata
        docket = meta["docket_number"]
        case_name = meta["case_name"]

        # Merge with the existing case record, if any: arguments
        # accumulate, timeline accumulates, created_at is
        # preserved by ingest_log().
        existing = self.retrieve_log({"id": docket})
        old_meta = (existing or {}).get("metadata") or {}
        arguments = list(old_meta.get("arguments") or [])
        new_arg = meta.get("argument") or {}
        if new_arg:
            arguments = [
                a for a in arguments
                if a.get("date_argued") != new_arg.get("date_argued")
            ]
            arguments.append(new_arg)
            arguments.sort(key=lambda a: a.get("date_argued", ""))
        timeline = list(old_meta.get("timeline") or [])
        for entry in meta.get("timeline") or []:
            if entry not in timeline:
                timeline.append(entry)
        timeline.sort(key=lambda t: t.get("date", ""))

        merged_meta = dict(old_meta)
        merged_meta.update({
            "docket_number": docket,
            "case_name": case_name,
            "arguments": arguments,
            "timeline": timeline,
        })

        # _reprs: dated keys for every argument, un-suffixed
        # keys pointing at the LATEST argument.
        reprs: Dict[str, str] = {}
        for arg in arguments:
            d = arg.get("date_argued")
            if arg.get("audio_url"):
                reprs[f"oral_argument_audio_{d}"] = arg["audio_url"]
            if arg.get("transcript_url"):
                reprs[f"oral_argument_transcript_pdf_{d}"] = arg["transcript_url"]
        if arguments:
            latest = arguments[-1]
            if latest.get("audio_url"):
                reprs["oral_argument_audio"] = latest["audio_url"]
            if latest.get("transcript_url"):
                reprs["oral_argument_transcript_pdf"] = latest["transcript_url"]

        latest_date = arguments[-1]["date_argued"] if arguments else meta.get("date_argued")
        if not description:
            if (meta.get("source") or meta.get("facet")) == "docket" and not arguments:
                orders_date = meta.get("orders_date")
                description = (
                    f"{case_name}, cert granted {orders_date}"
                    if orders_date else f"{case_name}, cert granted"
                )
            else:
                description = f"{case_name}, argued {latest_date}"
        return make_item_record(
            id=docket,
            name=case_name,
            description=description,
            metadata=merged_meta,
            reprs=reprs,
            source=self.name,
            status=status,
        )

    # -- READ BACK: transcript in {id, speaker, content} form ------
    def resolve_argument_id(self, docket_number: str) -> str:
        """The full docket_date key ('25-459_2026-10-14')
        for a docket number. The docket is the center of
        gravity -- a user only has to put a docket number
        -- but a case can have several arguments (Callais,
        24-109, argued twice), so the technical id has to
        carry the date. With exactly one argument, that
        argument's key is returned. With several, the most
        recent argument (latest date_argued) is chosen and
        the choice is printed, so it is never silent.
        Raises when the docket has no case record or no
        arguments."""
        log = self.retrieve_log({"id": docket_number})
        if not log:
            raise ValueError(
                f"no case record for docket {docket_number}"
            )
        args = (log.get("metadata") or {}).get("arguments") or []
        if not args:
            raise ValueError(
                f"no arguments for docket {docket_number}"
            )
        if len(args) == 1:
            arg = args[0]
            return arg.get("argument_id") or (
                f"{docket_number}_{arg.get('date_argued')}"
            )
        dates = sorted(a.get("date_argued", "?") for a in args)
        latest = max(args, key=lambda a: a.get("date_argued", ""))
        latest_id = latest.get("argument_id") or (
            f"{docket_number}_{latest.get('date_argued')}"
        )
        print(
            f"docket {docket_number} has {len(args)} arguments "
            f"({', '.join(dates)}); using the most recent: {latest_id}"
        )
        return latest_id

    def _resolve_argument(
        self,
        argument_id: str | None = None,
        docket_number: str | None = None,
    ):
        """Resolve an argument to (docket, date_argued, entry,
        case_dir, argument_dir). argument_id may be the full
        docket_date key ('25-459_2026-10-14') or just the
        docket number ('25-459'): a bare docket resolves to
        its most recent argument (see resolve_argument_id),
        printing a note when the docket has several
        arguments, instead of guessing silently."""
        if argument_id is None:
            if docket_number is None:
                raise ValueError(
                    "need argument_id= or docket_number="
                )
            argument_id = docket_number
        if "_" in argument_id:
            docket, date_argued = argument_id.rsplit("_", 1)
        else:
            docket, date_argued = argument_id, None
        log = self.retrieve_log({"id": docket})
        if not log:
            raise ValueError(f"no case record for docket {docket}")
        args = (log.get("metadata") or {}).get("arguments") or []
        if date_argued is None:
            full = self.resolve_argument_id(docket)
            docket, date_argued = full.rsplit("_", 1)
        entry = next(
            (a for a in args if a.get("date_argued") == date_argued), None
        )
        if entry is None:
            raise ValueError(f"no transcript for argument {argument_id}")
        case_dir_rel = (log.get("metadata") or {}).get("case_dir")
        if case_dir_rel:
            case_dir = (
                self.base_dir / case_dir_rel
                if not Path(case_dir_rel).is_absolute()
                else Path(case_dir_rel)
            )
        else:
            case_dir = self._case_dir(
                docket, (log.get("metadata") or {}).get("case_name") or docket
            )
        argument_dir = case_dir / "oral_arguments" / date_argued
        return docket, date_argued, entry, case_dir, argument_dir

    def get_transcript(
        self, argument_id: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Transcript records for one argument, plus the
        argument's metadata. Returns (records, meta), the
        shape the disc engine expects (House and Earnings
        return the same pair). Accepts the full docket_date
        key or just the docket number (see
        resolve_argument_id). meta is the argument entry
        plus docket_number and case_name."""
        docket, date_argued, entry, _, _ = self._resolve_argument(argument_id)
        if not entry.get("transcript_path"):
            raise ValueError(f"no transcript for argument {argument_id}")
        rel = entry["transcript_path"]
        fpath = self.base_dir / rel if not Path(rel).is_absolute() else Path(rel)
        records = self.fs.read_json(fpath)
        if not isinstance(records, list):
            raise ValueError(f"transcript.json is not a list: {fpath}")
        log = self.retrieve_log({"id": docket}) or {}
        meta = {
            **entry,
            "docket_number": docket,
            "case_name": (
                (log.get("metadata") or {}).get("case_name")
                or log.get("name")
                or docket
            ),
        }
        return records, meta

    def get_metadata(self, argument_id: str) -> Dict[str, Any]:
        """Metadata dict for one argument
        (processed/metadata.json). Accepts the full
        docket_date key or just the docket number, like
        get_transcript. The log entry's metadata_path is
        the source of truth, but it can go missing -- a
        later re-ingest rebuilds the argument entry and
        drops the derived pointers -- so when the pointer
        is absent, or the file it names is gone, fall back
        to the conventional location (<argument_dir>/
        processed/metadata.json) and heal the pointer.
        Raises if the argument has no metadata anywhere --
        run postprocess("metadata", ...) or migrate it
        first -- and if the pointer exists but the file is
        missing on disk and there is no conventional file
        either."""
        docket, date_argued, entry, case_dir, argument_dir = (
            self._resolve_argument(argument_id)
        )
        rel = entry.get("metadata_path")
        fpath = None
        if rel:
            candidate = (
                self.base_dir / rel
                if not Path(rel).is_absolute()
                else Path(rel)
            )
            if candidate.exists():
                fpath = candidate
        if fpath is None:
            conventional = argument_dir / "processed" / "metadata.json"
            if conventional.exists():
                rel = self._rel(conventional, self.base_dir)
                self._set_metadata_path(
                    docket, date_argued, rel, case_dir
                )
                fpath = conventional
        if fpath is None:
            if rel:
                raise ValueError(
                    f"metadata file not found on disk: {rel}"
                )
            raise ValueError(
                f"no metadata for argument {docket}_{date_argued} "
                "(run postprocess('metadata') or migrate it)"
            )
        data = self.fs.read_json(fpath)
        if not isinstance(data, dict):
            raise ValueError(f"metadata.json is not a dict: {fpath}")
        return data

    def add_repr_audio(self, argument_id: str, audio_url: str) -> None:
        """Set the argument's audio_url — the MP3 link from the
        argument detail page, or one the user pasted — on the
        argument entry, in the log record and in case.json.
        This is the SCOTUS side of the engine's
        add_transcript_repr_audio, so the session's
        audio-source gate works here the same way it does for
        the mixin projects (where add_repr_audio sets
        _reprs['audio']). The URL is stored verbatim; the
        download itself happens on demand (process_audio /
        get_transcript_repr_audio_paths). Fails loud when the
        argument does not exist. Writes only when the URL
        actually changed."""
        docket, date_argued, entry, case_dir, argument_dir = (
            self._resolve_argument(argument_id)
        )
        self._set_argument_pointer(
            docket, date_argued, "audio_url", audio_url, case_dir
        )

    def get_transcription(self, argument_id: str) -> Dict[str, Any]:
        """Whisper transcription dict for one argument
        (processed/whisper.json). Accepts the full
        docket_date key or just the docket number, like
        get_transcript. The log entry's
        audio_transcript_path is the source of truth, but
        it can go missing -- a later re-ingest rebuilds
        the argument entry and drops the derived pointers
        -- so when the pointer is absent, or the file it
        names is gone, fall back to the conventional
        location (<argument_dir>/processed/whisper.json)
        and heal the pointer. Raises if the argument has
        no transcription anywhere -- run
        postprocess("transcription", ...) or migrate it
        first -- and if the pointer exists but the file is
        missing on disk and there is no conventional file
        either."""
        docket, date_argued, entry, case_dir, argument_dir = (
            self._resolve_argument(argument_id)
        )
        rel = entry.get("audio_transcript_path")
        fpath = None
        if rel:
            candidate = (
                self.base_dir / rel
                if not Path(rel).is_absolute()
                else Path(rel)
            )
            if candidate.exists():
                fpath = candidate
        if fpath is None:
            conventional = argument_dir / "processed" / "whisper.json"
            if conventional.exists():
                rel = self._rel(conventional, self.base_dir)
                self._set_argument_pointer(
                    docket,
                    date_argued,
                    "audio_transcript_path",
                    rel,
                    case_dir,
                )
                fpath = conventional
        if fpath is None:
            if rel:
                raise ValueError(
                    f"transcription file not found on disk: {rel}"
                )
            raise ValueError(
                f"no transcription for argument {docket}_{date_argued} "
                "(run postprocess('transcription') or migrate it)"
            )
        data = self.fs.read_json(fpath)
        if not isinstance(data, dict):
            raise ValueError(f"whisper.json is not a dict: {fpath}")
        return data

    # -- POSTPROCESSING: metadata + transcription ------------------
    def _set_argument_pointer(
        self,
        docket: str,
        date_argued: str,
        key: str,
        value: str,
        case_dir: Path,
    ) -> None:
        """Record a value on the argument entry — a derived
        file's relative path (e.g. metadata_path,
        audio_transcript_path) or a URL (audio_url) — in the
        log record and in case.json.
        Writes only when the value actually changed — a
        skip-if-exists re-run touches nothing. created_at
        is preserved (the log record is written whole);
        updated_at bumps, per base upsert semantics."""
        log = self.retrieve_log({"id": docket})
        if log:
            args = (log.get("metadata") or {}).get("arguments") or []
            entry = next(
                (a for a in args if a.get("date_argued") == date_argued),
                None,
            )
            if entry is not None and entry.get(key) != value:
                entry[key] = value
                log["updated_at"] = _utcnow_iso()
                self.fs.upsert_json_records(self.log_path, [log], key="id")
        case_json_path = case_dir / "case.json"
        try:
            case_data = self.fs.read_json(case_json_path)
        except Exception:
            return
        if not isinstance(case_data, dict):
            return
        args = case_data.get("arguments") or []
        entry = next(
            (a for a in args if a.get("date_argued") == date_argued), None
        )
        if entry is not None and entry.get(key) != value:
            entry[key] = value
            self.fs.write_json(case_json_path, case_data)

    def _set_metadata_path(
        self, docket: str, date_argued: str, rel: str, case_dir: Path
    ) -> None:
        self._set_argument_pointer(
            docket, date_argued, "metadata_path", rel, case_dir
        )

    def postprocess(
        self,
        mode: str,
        argument_id: str | None = None,
        docket_number: str | None = None,
        llm_call=None,
        force: bool = False,
        summary_max_words: int = 4000,
        model_path: str | None = None,
        word_timestamps: bool = True,
        chunk_duration: int = 120000,
        models_root: str | None = None,
    ) -> Dict[str, Any]:
        """Postprocessing mode for one argument: "metadata"
        (deterministic speakers + LLM speaker descriptions/
        side + direct summary, to processed/metadata.json)
        or "transcription" (Whisper on the raw MP3, to
        processed/whisper.json).

        Not part of run()/fetch()/apply_update(): there is
        no download, no task, nothing to approve. Skip-if-
        exists by default; force=True regenerates.
        llm_call / model_path default to the ones from
        __init__; each raises if neither is set. For
        transcription the model resolves as: explicit
        model_path > whisper_model_path from __init__ >
        discovery under ~/.lmstudio/models (exactly one
        Whisper model — several raises, none raises).
        Returns the metadata / transcription dict."""
        if mode not in ("metadata", "transcription"):
            raise ValueError(
                "Unknown postprocess mode: "
                f"{mode!r} (known: ['metadata', 'transcription'])"
            )
        docket, date_argued, entry, case_dir, argument_dir = (
            self._resolve_argument(argument_id, docket_number)
        )
        if mode == "metadata":
            llm = llm_call or self.llm_call
            if llm is None:
                raise ValueError(
                    "postprocess 'metadata' needs llm_call — pass it "
                    "here or set it in __init__"
                )
            return self._postprocess_metadata(
                docket, date_argued, entry, case_dir, argument_dir,
                llm, force, summary_max_words,
            )
        model = (
            model_path
            or self.whisper_model_path
            or _discover_whisper_model(models_root)
        )
        if model is None:
            raise ValueError(
                "postprocess 'transcription' needs a Whisper "
                "model: no model found under "
                "~/.lmstudio/models — pass model_path= or set "
                "whisper_model_path in __init__"
            )
        return self._postprocess_transcription(
            docket, date_argued, entry, case_dir, argument_dir,
            model, force, word_timestamps, chunk_duration,
        )

    def _postprocess_metadata(
        self,
        docket: str,
        date_argued: str,
        entry: Dict[str, Any],
        case_dir: Path,
        argument_dir: Path,
        llm,
        force: bool,
        summary_max_words: int,
    ) -> Dict[str, Any]:
        processed_dir = argument_dir / "processed"
        metadata_path = processed_dir / "metadata.json"
        rel = self._rel(metadata_path, self.base_dir)
        if metadata_path.exists() and not force:
            self._set_metadata_path(docket, date_argued, rel, case_dir)
            return self.fs.read_json(metadata_path)

        transcript, _ = self.get_transcript(f"{docket}_{date_argued}")
        log = self.retrieve_log({"id": docket}) or {}
        case_name = (
            (log.get("metadata") or {}).get("case_name")
            or log.get("name")
            or docket
        )

        # Deterministic speakers first — no LLM.
        speakers = analyze_speakers(transcript)

        # Direct summary over the first turns, max-words cap.
        turns_text, n_used = _first_turns_text(
            transcript, summary_max_words
        )
        summary = _llm_json(
            _summary_prompt(case_name, turns_text),
            _SUMMARY_SPEC,
            llm,
        )

        metadata = {
            "argument_id": f"{docket}_{date_argued}",
            "docket_number": docket,
            "case_name": case_name,
            "date_argued": date_argued,
            "speakers": speakers,
            "case_description": summary["summary"],
            "issues": summary["issues"],
            "provenance": {
                "generated_at": _utcnow_iso(),
                "model": (
                    getattr(llm, "model", None)
                    or getattr(llm, "__name__", None)
                    or "llm_call"
                ),
                "summary_prompt_version": "summary_v1",
                "summary_max_words": summary_max_words,
                "summary_turns_used": n_used,
                "source_transcript": entry.get("transcript_path"),
            },
        }
        processed_dir.mkdir(parents=True, exist_ok=True)
        self.fs.write_json(metadata_path, metadata)
        self._set_metadata_path(docket, date_argued, rel, case_dir)
        return metadata

    def _postprocess_transcription(
        self,
        docket: str,
        date_argued: str,
        entry: Dict[str, Any],
        case_dir: Path,
        argument_dir: Path,
        model_path: str,
        force: bool,
        word_timestamps: bool,
        chunk_duration: int,
    ) -> Dict[str, Any]:
        """Whisper on the raw MP3 for one argument, to
        processed/whisper.json. An argument with no audio
        raises — a transcript-only argument has nothing to
        transcribe, and that is a loud failure, not a
        silent skip. The audio file is resolved from the
        log entry's audio_path (relative to the cases
        root), never reconstructed from a filename."""
        processed_dir = argument_dir / "processed"
        whisper_path = processed_dir / "whisper.json"
        rel = self._rel(whisper_path, self.base_dir)
        if whisper_path.exists() and not force:
            self._set_argument_pointer(
                docket, date_argued, "audio_transcript_path",
                rel, case_dir,
            )
            return self.fs.read_json(whisper_path)

        audio_rel = entry.get("audio_path")
        if not audio_rel:
            raise ValueError(
                f"argument {docket}_{date_argued} has no audio "
                f"to transcribe (audio_path is missing)"
            )
        audio_path = (
            self.base_dir / audio_rel
            if not Path(audio_rel).is_absolute()
            else Path(audio_rel)
        )
        if not audio_path.exists():
            raise ValueError(
                f"argument {docket}_{date_argued} audio file "
                f"not found on disk: {audio_rel}"
            )

        records = run_whisper_on_chunks(
            audio_path,
            model_path,
            chunk_duration=chunk_duration,
            word_timestamps=word_timestamps,
            temp_dir=processed_dir / "temp",
        )
        result = {
            "argument_id": f"{docket}_{date_argued}",
            "docket_number": docket,
            "date_argued": date_argued,
            "unit": "word" if word_timestamps else "segment",
            "n_records": len(records),
            "records": records,
            "provenance": {
                "generated_at": _utcnow_iso(),
                "model": Path(model_path).name,
                "model_path": model_path,
                "chunk_duration_ms": chunk_duration,
                "overlap_ms": 2000,
                "word_timestamps": word_timestamps,
                "source_audio": audio_rel,
            },
        }
        processed_dir.mkdir(parents=True, exist_ok=True)
        self.fs.write_json(whisper_path, result)
        self._set_argument_pointer(
            docket, date_argued, "audio_transcript_path", rel, case_dir
        )
        return result
