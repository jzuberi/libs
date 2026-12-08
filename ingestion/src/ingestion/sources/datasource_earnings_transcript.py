import sys, os, time, re
from typing import List, Dict, Any, Optional
from pathlib import Path
from file_ops import FileOps, jsonable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from bs4 import BeautifulSoup
import json

import os
import re
import time
import random


from pathlib import Path
from typing import Any, Dict, List, Optional

from ingestion import DataSourceBase
from ingestion.core.audio_repr import AudioReprMixin
from ingestion.core.logs import make_item_record
from ingestion.core.types import IngestionTask
from ingestion.core.utils import url_id

import hashlib


home_dir = './'
path_home_dir = Path(home_dir)
fs = FileOps(path_home_dir)

sys.path.append('/Users/pense/projects/libs/transcripts/')

from transcript_tools import (
    merge_by_speaker,
)


sp500_tickers = [
    "MMM","AOS","ABT","ABBV","ACN","ADBE","AMD","AES","AFL","A",
    "APD","ABNB","AKAM","ALB","ARE","ALGN","ALLE","LNT","ALL","GOOGL",
    "GOOG","MO","AMZN","AMCR","AEE","AEP","AXP","AIG","AMT","AWK",
    "AMP","AME","AMGN","APH","ADI","ANSS","AON","APA","AAPL","AMAT",
    "APTV","ACGL","ADM","ANET","AJG","AIZ","T","ATO","ADSK","ADP",
    "AZO","AVB","AVY","AXON","BKR","BALL","BAC","BAX","BDX","BRK.B",
    "BBY","TECH","BIIB","BLK","BX","BK","BA","BKNG","BWA","BSX",
    "BMY","AVGO","BRO","BF.B","BLDR","BG","BXP","CHRW","CDNS","CZR",
    "CPT","CPB","COF","CAH","KMX","CCL","CARR","CAT","CBOE","CBRE",
    "CDW","COR","CNC","CNP","CF","CRL","SCHW","CHTR","CVX","CMG",
    "CB","CHD","CI","CINF","CTAS","CSCO","C","CFG","CLX","CME",
    "CMS","KO","CTSH","CL","CMCSA","CAG","COP","ED","STZ","CEG",
    "COO","CPRT","GLW","CPAY","CTVA","CSGP","COST","CTRA","CRWD","CCI",
    "CSX","CMI","CVS","DHR","DRI","DVA","DAY","DECK","DE","DELL",
    "DAL","DVN","DXCM","FANG","DLR","DFS","DG","DLTR","D","DPZ",
    "DOV","DOW","DHI","DTE","DUK","DD","EMN","ETN","EBAY","ECL",
    "EIX","EW","EA","ELV","EMR","ENPH","ETR","EOG","EPAM","EQT",
    "EFX","EQIX","EQR","ERIE","ESS","EL","EG","EVRG","ES","EXC",
    "EXPE","EXPD","EXR","XOM","FFIV","FDS","FICO","FAST","FRT","FDX",
    "FIS","FITB","FSLR","FE","FI","FMC","F","FTNT","FTV","FOXA",
    "FOX","BEN","FCX","GRMN","IT","GE","GEHC","GEV","GEN","GNRC",
    "GD","GIS","GM","GPC","GILD","GPN","GL","GDDY","GS","HAL",
    "HIG","HAS","HCA","DOC","HSIC","HSY","HES","HPE","HLT","HOLX",
    "HD","HON","HRL","HST","HWM","HPQ","HUBB","HUM","HBAN","HII",
    "IBM","IEX","IDXX","ITW","INCY","IR","PODD","INTC","ICE","IFF",
    "IP","IPG","INTU","ISRG","IVZ","INVH","IQV","IRM","JBHT","JBL",
    "JKHY","J","JNJ","JCI","JPM","JNPR","K","KVUE","KDP","KEY",
    "KEYS","KMB","KIM","KMI","KKR","KLAC","KHC","KR","LHX","LH",
    "LRCX","LW","LVS","LDOS","LEN","LLY","LIN","LYV","LKQ","LMT",
    "L","LOW","LULU","LYB","MTB","MPC","MKTX","MAR","MMC","MLM",
    "MAS","MA","MTCH","MKC","MCD","MCK","MDT","MRK","META","MET",
    "MTD","MGM","MCHP","MU","MSFT","MAA","MRNA","MHK","MOH","TAP",
    "MDLZ","MPWR","MNST","MCO","MS","MOS","MSI","NDAQ","NTAP","NFLX",
    "NEM","NWSA","NWS","NEE","NKE","NI","NDSN","NSC","NTRS","NOC",
    "NRG","NUE","NVDA","NVR","NXPI","ORLY","OXY","ODFL","OMC","ON",
    "OKE","ORCL","OTIS","PCAR","PKG","PLTR","PANW","PARA","PH","PAYX",
    "PAYC","PYPL","PNR","PEP","PFE","PCG","PM","PSX","PNW","PNC",
    "POOL","PPG","PPL","PFG","PG","PGR","PLD","PRU","PEG","PTC",
    "PSA","PHM","QRVO","PWR","QCOM","DGX","RL","RJF","RTX","O",
    "REG","REGN","RF","RSG","RMD","RVTY","ROK","ROL","ROP","ROST",
    "RCL","SPGI","CRM","SBAC","SLB","STX","SRE","NOW","SHW","SPG",
    "SWKS","SJM","SW","SNA","SOLV","SO","LUV","SWK","SBUX","STT",
    "STLD","STE","SYK","SMCI","SYF","SNPS","SYY","TMUS","TROW","TTWO",
    "TPR","TRGP","TGT","TEL","TDY","TER","TSLA","TXN","TPL","TXT",
    "TMO","TJX","TSCO","TT","TDG","TRV","TRMB","TFC","TYL","TSN",
    "USB","UBER","UDR","ULTA","UNP","UAL","UPS","URI","UNH","UHS",
    "VLO","VTR","VLTO","VRSN","VRSK","VZ","VRTX","VTRS","VICI","V",
    "VST","VMC","WRB","GWW","WAB","WBA","WMT","DIS","WBD","WM",
    "WAT","WEC","WFC","WELL","WST","WTW","WY","WSM","WDAY","WYNN",
    "XEL","XYL","YUM","ZBRA","ZBH","ZTS"
]

def dates_within(days=1, zone="America/Los_Angeles", anchor_date=None):
    
    """
    Return a list of ISO date strings for the previous `days` before `anchor_date`.
    Example:
        anchor_date = 2026-06-10, days=3
        -> ["2026-06-07", "2026-06-08", "2026-06-09", "2026-06-10"]
    """

    pacific = ZoneInfo(zone)

    if anchor_date is None:
        anchor_date = datetime.now(pacific).date()

    start_date = anchor_date - timedelta(days=days)

    result = []
    current = start_date
    
    while current <= anchor_date:
        result.append(current.isoformat())
        current += timedelta(days=1)

    return result


SYMBOL_REGEX = re.compile(r'\bs:"([^"]+)"')
COMPANY_REGEX = re.compile(r'\bn:"([^"]+)"')
DATE_REGEX = re.compile(r'\bdate:"([^"]+)"')


def extract_earnings_block(js_text: str) -> str:
    marker = "earnings:["

    start = js_text.find(marker)
    if start == -1:
        raise ValueError("earnings block not found")

    start = js_text.find("[", start)

    depth = 0
    i = start

    while i < len(js_text):
        ch = js_text[i]

        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return js_text[start:i + 1]

        i += 1

    raise ValueError("unterminated earnings array")

def extract_balanced(
    text: str,
    start_idx: int,
    open_char: str,
    close_char: str,
):
    """
    Given the index of an opening delimiter,
    return the full balanced block.
    """

    if (
        start_idx < 0
        or start_idx >= len(text)
        or text[start_idx] != open_char
    ):
        return None

    depth = 0

    for i in range(start_idx, len(text)):
        ch = text[i]

        if ch == open_char:
            depth += 1

        elif ch == close_char:
            depth -= 1

            if depth == 0:
                return text[start_idx:i + 1]

    return None


def extract_symbol_triples(earnings_block: str):
    """
    Returns:
        [
            (date, ticker, company_name),
            ...
        ]
    """

    triples = []

    pos = 0

    while True:

        date_match = DATE_REGEX.search(
            earnings_block,
            pos,
        )

        if not date_match:
            break

        date = date_match.group(1)

        #
        # Find the opening brace of the containing day object.
        #
        object_start = earnings_block.rfind(
            "{",
            0,
            date_match.start(),
        )

        if object_start == -1:
            pos = date_match.end()
            continue

        day_object = extract_balanced(
            earnings_block,
            object_start,
            "{",
            "}",
        )

        if not day_object:
            pos = date_match.end()
            continue

        #
        # Look for symbols:[ ... ]
        #
        symbols_pos = day_object.find("symbols:[")

        if symbols_pos != -1:

            array_start = day_object.find(
                "[",
                symbols_pos,
            )

            symbols_block = extract_balanced(
                day_object,
                array_start,
                "[",
                "]",
            )

            if symbols_block:

                tickers = SYMBOL_REGEX.findall(
                    symbols_block
                )

                names = COMPANY_REGEX.findall(
                    symbols_block
                )

                triples.extend(
                    (date, ticker, name)
                    for ticker, name in zip(
                        tickers,
                        names,
                    )
                )

        pos = object_start + len(day_object)

    return triples


def normalize_triples(triples):
    """
    Convert (date, ticker, name) triples into a flat list of dicts:

        [
            {"date": "...", "ticker": "...", "name": "..."},
            ...
        ]

    - preserves original ordering
    - dedupes per date by ticker
    - sorts by date ascending
    """
    grouped = {}

    for date, ticker, name in triples:
        lst = grouped.setdefault(date, [])
        if not any(entry["ticker"] == ticker for entry in lst):
            lst.append({
                "id":ticker + '_' + date,
                "date": date, 
                "ticker": ticker, 
                "name": name, 
                })

    # flatten in sorted date order
    output = []
    for date in sorted(grouped.keys()):
        output.extend(grouped[date])

    return output

def extract_tickers_by_date(html: str):

    soup = BeautifulSoup(html, "html.parser")
    scripts = soup.find_all("script")

    js_blob = None
    for script in scripts:
        text = script.get_text()
        if "earnings:[" in text:
            js_blob = text
            break

    if js_blob is None:
        raise ValueError("No script with earnings found")

    earnings_block = extract_earnings_block(js_blob)
    triples = extract_symbol_triples(earnings_block)
    normalized = normalize_triples(triples)

    return normalized

def download_earnings_transcript(
        adapter,
        get_url_fn,
        base_dir,
        ticker,
        transcript_url,
        jitter_min=9,
        jitter_max=11,
        fs=None,
    ):

    """
    Deterministic downloader for earnings call transcript HTML:
    - filename = {ticker}_{YYYY-MM-DD}_{sanitized_title}.html
    - if file exists → skip
    - validates URL
    - jitter delay only after successful download
    - returns (filepath, downloaded, status)
    """

    # --- Validate URL ---
    if not transcript_url.lower().startswith(("http://", "https://")):
        print(transcript_url)
        return None, False, "invalid_url"

    # --- Build directory ---
    ticker_dir = os.path.join(base_dir, ticker)
    os.makedirs(ticker_dir, exist_ok=True)

    # --- Deterministic filename ---
    url_hash = url_id(transcript_url)
    filename = f"{ticker}_{url_hash}.json"
    filepath = os.path.join(ticker_dir, filename)

    # --- Skip if already exists AND is non-empty ---
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            # If the JSON is an empty list, treat as "doesn't exist"
            if data == []:
                pass  # fall through and reprocess
            else:
                return filepath, False, "exists"

        except Exception:
            # Corrupt file → treat as doesn't exist
            pass

    # --- Attempt download ---
    try:
        url_html = get_url_fn(transcript_url)

        transcript_parsed = adapter.parse_transcript_fn(url_html)

        # --- If transcript is empty, skip upsert and return ---
        if not transcript_parsed:
            return None, False, "no_transcript"

        (fs or globals()["fs"]).upsert_json_records(
            filepath,
            transcript_parsed,
            key='id'
        )

        # Raw source HTML, never modified: the pristine copy the
        # parsed JSON is restored from. Written once; never
        # overwritten, so a bad migration can never destroy the
        # original source.
        raw_html_path = os.path.splitext(filepath)[0] + ".html"
        if not os.path.exists(raw_html_path):
            with open(raw_html_path, "w", encoding="utf-8") as f:
                f.write(url_html)

        # --- Jitter delay only after success ---
        time.sleep(random.uniform(jitter_min, jitter_max))

        return filepath, True, "downloaded"

    except Exception as e:
        print(e)
        return None, False, f"error: {e.__class__.__name__}"

def parse_transcript(html):
    soup = BeautifulSoup(html, "html.parser")

    # Final ordered list of transcript paragraphs
    ordered = []

    # --- 1. HTML PARAGRAPHS (PRIMARY SOURCE) ---
    articles = soup.find_all("article", id=lambda x: x and x.startswith("paragraph-"))

    for art in articles:
        # Speaker code (badge)
        badge = art.find("span")
        speaker_code = badge.get_text(strip=True) if badge else None

        # Speaker name
        header_ps = art.find_all(
            "p",
            class_=lambda c: c and "text-[12px]" in c and "font-medium" in c and "text-foreground" in c
        )
        speaker_name = header_ps[0].get_text(strip=True) if header_ps else None

        # Role
        role_ps = art.find_all(
            "p",
            class_=lambda c: c and "uppercase" in c and "tracking-wide" in c and "text-muted-foreground" in c
        )
        role = role_ps[0].get_text(strip=True) if role_ps else None

        # Transcript text (robust to extra classes like line-clamp-[18])
        text_p = art.find(
            "p",
            class_=lambda c: c and "whitespace-pre-line" in c and "text-[14px]" in c
        )
        text = text_p.get_text(" ", strip=True) if text_p else None

        if text:
            ordered.append({
                "speaker": speaker_code,
                "speaker_name": speaker_name,
                "role": role,
                "text": text,
                "source": "html"
            })

    # If HTML paragraphs exist, assign IDs and return
    if ordered:
        for i, chunk in enumerate(ordered, start=1):
            chunk["id"] = i
        return ordered

    # --- 2. FALLBACK: SCRIPT PARSING (SECONDARY SOURCE) ---
    chunks = []
    seen = set()

    scripts = soup.find_all("script")

    
    part1 = r"self\.__next_f\.push\("
    part2 = r"\s*\[\s*1\s*,\s*"
    part3 = r"\"([^\"]*)\""
    part4 = r"\s*\]\s*\)"

    pattern = re.compile(part1 + part2 + part3 + part4)

    def looks_like_text(s: str) -> bool:
        if len(s) < 20:
            return False
        if " " not in s:
            return False
        if not any(p in s for p in [".", ","]):
            return False
        return True

    for script in scripts:
        if not script.string:
            continue

        matches = pattern.findall(script.string)
        for raw in matches:
            cleaned = raw.encode("utf-8").decode("unicode_escape")
            cleaned = cleaned.replace("\\n", "\n").replace("\\t", " ").strip()

            if not looks_like_text(cleaned):
                continue

            if cleaned not in seen:
                seen.add(cleaned)
                chunks.append({
                    "speaker": None,
                    "speaker_name": None,
                    "role": None,
                    "text": cleaned,
                    "source": "script"
                })

    # Assign IDs to fallback chunks
    for i, chunk in enumerate(chunks, start=1):
        chunk["id"] = i

    return chunks



def dedupe_by_key(records, key):
    seen = set()
    result = []

    for rec in records:
        value = rec.get(key)
        if value not in seen:
            seen.add(value)
            result.append(rec)

    return result

def discover_transcripts_for_ticker(
        adapter,
        get_url_fn,
        ticker: str,
        max_links=2,
    ) -> List[Dict[str, Any]]:
    """
    Discovery only — no download. Returns transcript entries
    (ticker/company/date/quarter/year/transcript_url) for a
    ticker. fetch() uses this; the download happens in
    apply_update() via download_earnings_transcript().
    """
    url_indices = adapter.build_index_urls_fn(ticker)

    if not url_indices:
        return []

    html = get_url_fn(url_indices[0])

    if not html:
        return []

    entries = adapter.parse_index_fn(html)

    if not entries:
        return []

    entries = dedupe_by_key(entries, "transcript_href")
    results = []

    for entry in entries[:max_links]:
        date_str = entry.get("date")
        quarter = entry.get("quarter")
        year = entry.get("year")
        transcript_href = entry.get("transcript_href")
        company = entry.get("company")

        if not transcript_href:
            continue

        if adapter.base_url not in transcript_href:
            full_url = adapter.base_url.rstrip("/") + "/" + transcript_href.lstrip("/")
        else:
            full_url = transcript_href

        results.append({
            "ticker": ticker,
            "company": company,
            "date": date_str,
            "quarter": quarter,
            "year": year,
            "transcript_url": full_url,
        })

    return results


def fetch_transcripts_for_ticker(
        adapter,
        get_url_fn,
        ticker: str,
        base_dir: str,
        max_links=2,
        fs=None,
    ) -> List[Dict[str, Any]]:
    """
    Defensive transcript fetcher (discovery + download).
    Kept for direct use; fetch() no longer calls it —
    it uses discover_transcripts_for_ticker() and lets
    apply_update() do the download.
    """
    results = []
    for item in discover_transcripts_for_ticker(adapter, get_url_fn, ticker, max_links):
        filepath, downloaded, status = download_earnings_transcript(
            adapter, get_url_fn, base_dir, ticker, item["transcript_url"], fs=fs,
        )
        results.append({**item, "filepath": filepath, "downloaded": downloaded, "status": status})
    return results


class TranscriptSiteAdapter:
    """
    Website-specific logic for transcript ingestion.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        build_index_urls_fn,     # function(ticker) -> list of URLs
        parse_index_fn,          # function(html) -> entries
        parse_transcript_fn,     # function(html) -> parsed transcript
        normalize_href_fn=None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.build_index_urls_fn = build_index_urls_fn
        self.parse_index_fn = parse_index_fn
        self.parse_transcript_fn = parse_transcript_fn
        self.normalize_href_fn = normalize_href_fn or self.default_normalize

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "base_url": self.base_url,
        }

    def default_normalize(self, href: str) -> str:
        if href.startswith("http://") or href.startswith("https://"):
            return href
        if href.startswith("/"):
            return f"{self.base_url}{href}"
        return f"{self.base_url}/{href}"


class DataSourceEarningsTranscript(AudioReprMixin, DataSourceBase):
    """
    Ingestion source for earnings transcripts.

    fetch() requires parameters:
        mode="ticker", ticker="TTD"
        mode="recent", page=0

    run() supports:
        src.run(mode="ticker", ticker="TTD")
        src.run(mode="recent", page=0)
    """

    repr_slots = ["audio", "audio_id"]

    def __init__(
        self,
        name: str,
        adapter: TranscriptSiteAdapter,
        get_url_fn,
        ds_audio_yt,
        ds_audio_web,
        base_dir: str,
        log_path: str,
        index_path: str,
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
            index_path=index_path,
            fs=fs or globals()["fs"],
            adapter=adapter,
            config=config,
        )

        self.ds_audio_yt = ds_audio_yt
        self.ds_audio_web = ds_audio_web
        self.base_dir = base_dir
        self.get_url_fn = get_url_fn

    def update(self):

        self.run(
            mode="refresh_index"
        )

        results = self.run(
            mode="incremental",
            days_back=2,
            records_per_day=15
        )

        return results

    # add_repr_audio / process_audio / has_audio_repr /
    # has_audio_id come from AudioReprMixin.

    def _item_record(self, status: str, description: str = "", apply_result: Any = None):
        # Old log name/text, preserved: name "DPZ Q2 2026",
        # description "Domino's DPZ 2026-07-13 Q2 2026".
        m = self.context.metadata
        ticker_val = m.get("ticker") or ""
        quarter_val = m.get("quarter")
        year_val = m.get("year")
        return make_item_record(
            id=self.context.task_id,
            name=" ".join([ticker_val, 'Q' + str(quarter_val) if quarter_val is not None else "", str(year_val or "")]).strip(),
            description=description or " ".join([
                m.get("company") or "", ticker_val, m.get("date") or "",
                'Q' + str(quarter_val) if quarter_val is not None else "", str(year_val or ""),
            ]).strip(),
            metadata=dict(m),
            source=self.name,
            status=status,
        )

    # ------------------------------------------------------------
    # FETCH (PURE TASK SELECTION — discovery only, no download,
    # no log write). The download happens in apply_update().
    # ------------------------------------------------------------
    def fetch(
        self,
        mode: str,
        ticker: Optional[str] = None,
        days_back=1,
        records_per_day=1,
    ) -> List[IngestionTask]:

        if mode == "refresh_index":
            index_html = self.get_url_fn(self.config["index_url"])
            raw_records = extract_tickers_by_date(index_html)
            # IndexRecord shape: id is ticker_date, title is the
            # company name, source_url is the ticker transcripts
            # page; ticker/name live in metadata.
            index_records = []
            for rec in raw_records:
                ticker_val = rec.get("ticker")
                urls = self.adapter.build_index_urls_fn(ticker_val) if ticker_val else []
                index_records.append({
                    "id": rec["id"],
                    "title": rec.get("name") or ticker_val,
                    "date": rec.get("date"),
                    "source_url": urls[0] if urls else "",
                    "metadata": {"ticker": ticker_val, "name": rec.get("name")},
                })
            self.upsert_index_records(index_records)
            return []

        if mode == "ticker":
            if not ticker:
                raise ValueError("ticker is required when mode='ticker'")
            items = discover_transcripts_for_ticker(
                self.adapter, self.get_url_fn, ticker, max_links=2,
            )
            return [self._make_task(item, mode) for item in items]

        if mode == "incremental":
            index_records = self.read_index()
            list_dates = dates_within(days_back)
            tasks = []
            # Per-ticker fetch failures, recorded as error tasks (the
            # docket fetch's shape) so one bad ticker never stops the
            # day's fetch for every other ticker. (Robustness pass,
            # 2026-11-28; re-applied to the live file 2026-11-29 —
            # the first build landed on a stale pre-mixin copy.)
            fetch_errors = []
            for d in list_dates:
                ticker_records = [
                    r for r in index_records
                    if (r.get("date") == d)
                ]
                for r in ticker_records[:records_per_day]:
                    ticker_val = (r.get("metadata") or {}).get("ticker") or r.get("ticker")
                    if not ticker_val:
                        continue
                    try:
                        items = discover_transcripts_for_ticker(
                            self.adapter, self.get_url_fn, ticker_val,
                            max_links=records_per_day,
                        )
                        tasks.extend(self._make_task(item, mode) for item in items)
                    except Exception as e:
                        # One bad ticker (index page down, parse
                        # crash, malformed discovery) must not stop
                        # the day's fetch. The ticker is retried next
                        # run — still unprocessed in the index — and
                        # the failure is visible as an error task.
                        fetch_errors.append({
                            "id": f"earnings:{ticker_val}:{d}",
                            "status": "error",
                            "metadata": {
                                "ticker": ticker_val,
                                "date": d,
                                "source": self.adapter.name,
                                "mode": mode,
                                "error": f"{type(e).__name__}: {e}",
                            },
                        })
            tasks.extend(fetch_errors)
            return tasks

        raise ValueError(f"Unknown mode: {mode}")

    def _make_task(self, item, mode):
        transcript_url = item.get("transcript_url")
        if not transcript_url:
            raise ValueError(f"discovered transcript missing transcript_url: {item}")
        return {
            "id": url_id(transcript_url),
            "status": "pending",
            "metadata": {
                "ticker": item.get("ticker"),
                "company": item.get("company"),
                "date": item.get("date"),
                "quarter": item.get("quarter"),
                "year": item.get("year"),
                "transcript_url": transcript_url,
                "source": self.adapter.name,
                "mode": mode,
            },
        }

    # ------------------------------------------------------------
    # APPLY (REAL INGESTION — download happens here)
    # ------------------------------------------------------------
    def apply_update(self):
        metadata = self.context.metadata
        ticker_val = metadata["ticker"]
        transcript_url = metadata["transcript_url"]

        filepath, downloaded, status = download_earnings_transcript(
            self.adapter, self.get_url_fn, self.base_dir,
            ticker_val, transcript_url, fs=self.fs,
        )
        if status in ("no_transcript", "invalid_url") or (
            isinstance(status, str) and status.startswith("error")
        ):
            # Base _run_task catches this and writes an error
            # item record.
            raise RuntimeError(f"download failed for {transcript_url}: {status}")

        # "exists" is not an error here: the file is already
        # on disk, so finalize() writes a completed record
        # for it (downloaded=False in metadata).
        metadata.update({
            "filepath": filepath,
            "downloaded": downloaded,
            "status": status,
        })
        return metadata


    def _get_transcript_records(
        self,
        transcript_id,
    ):
    
        log_record = self.retrieve_log({'id':transcript_id})
        
        if not log_record:
            raise ValueError(f"Transcript not found: {transcript_id}")
        
        doc_meta = log_record.get("metadata", {})
        
        fpath = doc_meta.get("filepath")
        if not fpath:
            raise ValueError(
                f"No filepath found in metadata for transcript: {transcript_id}"
            )
        
        # load transcript
        transcript_raw = self.fs.read_json(fpath)
        
        if not isinstance(transcript_raw, list):
            raise ValueError(
                f"Expected transcript list, got {type(transcript_raw).__name__}"
            )

        transcript_raw = [
            {("content" if k == "text" else k): v for k, v in r.items()}
            for r in transcript_raw
        ]
        
        transcript = merge_by_speaker(
            transcript_raw
        )
    
        return transcript, doc_meta



def parse_stockanalysis_transcript(html):

    soup = BeautifulSoup(html, "html.parser")
    chunks = []
    chunk_id = 1

    # Each transcript block is a <div> with border-t (based on your snippet)
    blocks = soup.find_all("div", class_=lambda c: c and "border-t" in c)

    for block in blocks:
        # --- Speaker name ---
        speaker_name_tag = block.find("div", class_=lambda c: c and "text-lg" in c)
        speaker_name = speaker_name_tag.get_text(strip=True) if speaker_name_tag else None

        # --- Role ---
        role_tag = block.find("div", class_=lambda c: c and "text-sm" in c and "italic" in c)
        role = role_tag.get_text(strip=True) if role_tag else None

        # --- Transcript sentences ---
        spans = block.find_all("span", class_=lambda c: c and "transcript-sentence" in c)

        for span in spans:
            text = span.get_text(" ", strip=True)

            # Extract timestamps
            start_sec = span.get("data-start-sec")
            end_sec = span.get("data-end-sec")

            # Convert to float seconds
            try:
                seconds = float(start_sec) if start_sec else None
            except:
                seconds = None

            # Build chunk
            chunks.append({
                "id": chunk_id,
                "speaker": speaker_name,       # You can change this if you want speaker codes later
                "speaker_name": speaker_name,
                "role": role,
                "text": text,
                "source": "html",
                "start_sec": start_sec,        # raw string
                "end_sec": end_sec             # parsed float
            })

            chunk_id += 1

    return chunks

def parse_stockanalysis_index(html, max_links=10):

    soup = BeautifulSoup(html, "html.parser")
    RE_EARNINGS_CALL = re.compile(r"Earnings Call:\s*Q(\d+)\s+(\d{4})", re.I)

    # --- Extract company legalName from JSON-LD ---
    def extract_legal_name(data):
        """Recursively search for legalName in JSON-LD."""
        if isinstance(data, dict):
            if "legalName" in data:
                return data["legalName"]
            for v in data.values():
                ln = extract_legal_name(v)
                if ln:
                    return ln
        elif isinstance(data, list):
            for item in data:
                ln = extract_legal_name(item)
                if ln:
                    return ln
        return None

    company = None
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except Exception:
            continue

        ln = extract_legal_name(data)
        if ln:
            company = ln
            break

    results = []

    # --- Parse transcript links ---
    for a in soup.find_all("a", href=True):
        href = a["href"]

        if "/transcripts/" not in href:
            continue

        text = a.get_text(" ", strip=True)
        m = RE_EARNINGS_CALL.search(text)
        if not m:
            continue

        # Convert to ints
        quarter_int = int(m.group(1))
        year_int = int(m.group(2))

        parent = a.parent
        date = None

        if parent:
            date_span = parent.find("span", class_=lambda c: c and "text-sm" in c)
            if date_span:
                date = date_span.get_text(strip=True)

        results.append({
            "quarter": quarter_int,     # <-- now an int
            "year": year_int,           # <-- now an int
            "date": date,
            "company": company,
            "transcript_href": href,
            "raw_text": text,
        })

    return results[:max_links]


def StockAnalysisAdapter() -> TranscriptSiteAdapter:

    def build_index_urls_fn(ticker: str):
        return [f"https://www.stockanalysis.com/stocks/{ticker}/transcripts"]
        
    return TranscriptSiteAdapter(
        name="stockanalysis",
        base_url="https://www.stockanalysis.com",
        build_index_urls_fn=build_index_urls_fn,
        parse_index_fn=parse_stockanalysis_index,
        parse_transcript_fn=parse_stockanalysis_transcript,
    )

def is_after(date_str: str, target_str: str) -> bool:
    """
    Return True if date_str is strictly after target_str.
    Both inputs must be in YYYY-MM-DD format.
    """
    date = datetime.strptime(date_str, "%Y-%m-%d").date()
    target = datetime.strptime(target_str, "%Y-%m-%d").date()
    return date > target

def dedupe_transcripts(items):

    def parse_date(s: str) -> str:
        """
        Normalize various date formats into YYYY-MM-DD.
        Supports:
            - 'May 12, 2026'
            - 'Jul 10, 2026'
            - '2026-01-01'
            - UNIX timestamps (int or numeric string)
        """
        # Already ISO
        if isinstance(s, str) and len(s) == 10 and s[4] == "-" and s[7] == "-":
            return s

        # Timestamp (int or numeric string)
        if isinstance(s, (int, float)) or (isinstance(s, str) and s.isdigit()):
            ts = int(s)
            return datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

        # Month-name formats
        formats = [
            "%B %d, %Y",  # "May 12, 2026"
            "%b %d, %Y",  # "Jul 10, 2026"
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(s, fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                pass

        raise ValueError(f"Unrecognized date format: {s}")

    seen = {}
    results = []

    for item in items:
        md = item.get("metadata", {})

        ticker = md.get("ticker")
        company = md.get("company")
        quarter = md.get("quarter")
        year = md.get("year")
        filepath = md.get("filepath")
        date = md.get("date")

        # Skip incomplete entries
        if ticker is None or quarter is None or year is None:
            continue

        # Skip entries with missing filepath
        if not filepath:
            # You can log or print here if desired
            continue

        key = (ticker, year, quarter)

        if key in seen:
            continue

        seen[key] = True

        # Normalize date
        try:
            dt_out = parse_date(date)
        except Exception:
            # Skip bad date entries
            continue

        results.append({
            "ticker": ticker,
            "company": company,
            "quarter": quarter,
            "year": year,
            "filepath": filepath,
            "date": dt_out,
        })

    return results

