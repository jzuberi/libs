"""The docket mode for DataSourceScotus.

This module is the docket mode's engine. The datasource imports it
and uses it only on mode="docket"; it is not an adapter (there is
no entry for it in the datasource's adapters dict) and the disc
engine never touches it. It consolidates the four standalone
notebook modules (scotus_docket_adapter.py, scotus_orders_index.py,
scotus_orders_sweep.py, scotus_orders_pipeline.py) into the
fetch/apply split the datasource's base class requires:

* the discovery part (Orders index walk, list parsing) returns
  index records for the datasource to upsert (one per parsed
  list — the sweep cursor, so zero-grant lists are remembered
  as seen) and a report; the new grants it finds are returned
  in-memory in the report. The grant registry is grants.json in
  the staging root (the standalone pipeline's file, keyed by
  docket): the datasource's fetch() records the newly swept
  grants into it at discovery time, and apply_update() upserts
  the grant again after a successful build (idempotent). A grant
  is recorded before its build runs, so a failed first build is
  retried on the next run — the list is already marked seen, so
  the sweep would never re-find it.
* the build part (one docket) writes the staging case.json under
  <staging_root>/<docket>/case.json and downloads reference PDFs
  flat into <docket>/docket/raw/ (original filename, write-once).
  The datasource's apply_update() calls it for one docket task.

What it preserves from the standalone modules (all verified
against live pages): the proceedings-table parser (stdlib
html.parser, rows matched by the date pattern, no class/id
reliance), the classifier (singular/plural petitioner/applicant
rules, the IFP combined-grant rule, the null contract), the
event-id hash, the reference preference (Main Document, then
Petition, then inline "opinion", then any /opinions/ link, then
first PDF), the download policy (only opinion_issued,
judgment_issued and cert_granted references are downloaded;
amicus and all other briefs stay links-only), and the
Orders-list parser (sections by all-caps headings, shared plural
grant sentences, limited + IFP flags).

Design notes (settled by James, 2026-11-22):

* An event needs a reference URL or it is not an event. Rows with
  no reference land in "skipped" with a reason, never in the
  timeline.
* event is a snake_case best-effort label, nullable; a referenced
  entry matching no rule still becomes an event with event None,
  never a forced guess. title is the raw docket text verbatim.
* The cert_granted reference is the Orders list PDF; the
  oral_argument reference is the transcript PDF (supplied by the
  argument side, not by this module). The transcript PDF stays in
  oral_arguments/<date>/raw/; the Orders list PDF is downloaded
  into the case's docket/raw/.
* case_name comes from the grant's Orders-list caption verbatim
  (caps and all). The staging folder stays the bare docket number
  until the argument is ingested; promotion copies the staging
  folder into data/ as <docket>_<slug>/ and never deletes staging.
* The sync rule merges a staging timeline into a data/ case.json,
  deduped by event_id, never touching case_name or arguments[].
  The sync also copies the referenced PDFs into the data/ case's
  docket/raw/ so the merged references resolve, and rewrites
  their reference_path prefixes from the bare docket to the
  slugged folder name.
* The adapter-side LLM fallback is DEFERRED. The orders-index LLM
  fallback is kept (regex first, one batched llm_call, JSON-only,
  label-or-unknown, one repair retry, second failure raises loud).

Fetching: HTML fetches go through a get_url_fn (text). The
datasource passes its oral-argument adapter's get_url_fn
(robust_fetch in the live setup, requests by default); this
module never imports scrape_url (importing it spins up a
Playwright Chromium, which must not happen at datasource import
time). The module's own default fetcher is plain urllib. PDF
bytes always go through urllib, never through a text fetcher
(it would corrupt the binary) — the same split the datasource
makes for transcript/audio downloads.

Orders-list PDF text extraction uses fitz (already a datasource
dependency; no new dependency), and it MUST use
page.get_text("text", sort=True): the default get_text() splits
the docket number and the case name onto separate lines, which
breaks the line-based grant parser (0 grants on the real Jan 17,
2025 list). sort=True was verified to match pypdf exactly on all
six real lists checked (2025-01-17 and the five current-term
lists 2026-10-05, 2026-10-13, 2026-10-19, 2026-11-09,
2026-11-16).

No ``if __name__ == "__main__":`` block: this module is imported,
never run as a script (the user's notebook rule).
"""

import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from file_ops.utils import read_docket_rules_markdown

import fitz  # already a datasource dependency; see docstring for sort=True

__all__ = [
    "build_docket_case",
    "docket_case_state",
    "docket_case_is_built",
    "docket_case_is_open",
    "sweep_orders_index",
    "term_index_url",
    "discover_orders_lists",
    "create_orders_index",
    "parse_orders_text",
    "orders_text_from_pdf",
    "fetch_orders_pdf",
    "fetch_index_html",
    "fetch_docket_html",
    "parse_docket_html",
    "classify_event",
    "make_event_id",
    "list_index_record",
    "make_docket_task",
    "read_grants",
    "record_grant",
    "record_grants",
    "port_index_grants",
    "sync_staging_to_data",
    "promote_staging_case",
    "staging_root_for",
    "self_check",
]

DOCKET_URL = "https://www.supremecourt.gov/docket/docketfiles/html/public/{docket}.html"
# Pre-redesign scheme (e.g. OT2011, 11-551): the docket lives at
# /docketfiles/<docket>.htm instead. The current scheme 404s there,
# so fetch tries this one second. Where the cutoff falls is not
# known — trying both in order is cheaper than finding out.
DOCKET_URLS = [
    DOCKET_URL,
    "https://www.supremecourt.gov/docketfiles/{docket}.htm",
]
ORDERS_INDEX_URL = "https://www.supremecourt.gov/orders/ordersofthecourt/"
GRANTED_NOTED_LIST_URL = "https://www.supremecourt.gov/Orders/26grantednotedlist.pdf"


def term_index_url(term, base_url=ORDERS_INDEX_URL):
    """One term's Orders index page URL. `term` is a full term year
    (2025, "2025"); the page is the index base + the two-digit
    suffix ("25") — the term selector links on the index page are
    relative hrefs like '25', '26'. A two-digit year is accepted
    as-is; None means the current term, i.e. the bare base URL.
    Anything else raises ValueError."""
    if term is None:
        return base_url
    year = str(term).strip()
    if len(year) == 4 and year.isdigit():
        suffix = year[-2:]
    elif len(year) == 2 and year.isdigit():
        suffix = year
    else:
        raise ValueError(
            f"bad term {term!r}: expected a term year like 2025")
    return urllib.parse.urljoin(base_url, suffix)


USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"

# Reference PDFs are downloaded only for these event types.
# Everything else (petition, merits briefs, amicus, ...) stores the
# reference as a link only. Amicus stays links-only by this rule.
DOWNLOAD_EVENTS = frozenset({"opinion_issued", "judgment_issued", "cert_granted"})

# A case is open (still refreshable) until the judgment event arrives.
TERMINAL_EVENT = "judgment_issued"

# ---------------------------------------------------------------------------
# Fetch helpers (urllib defaults; the datasource injects its own fetcher)
# ---------------------------------------------------------------------------


def _urllib_get_url_text(url, timeout=60):
    """Plain urllib HTML fetch (text). The default get_url_fn; the
    datasource passes its oral-argument adapter's fetcher instead."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_orders_pdf(url, timeout=60):
    """Download an Orders list PDF as bytes (urllib). A text fetcher
    would corrupt the binary, so list PDFs never go through
    get_url_fn."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_index_html(url=ORDERS_INDEX_URL, timeout=60):
    """The Orders index page as text (urllib; the list links are in
    the raw HTML)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Docket page: parsing (from scotus_docket_adapter.py, verbatim logic)
# ---------------------------------------------------------------------------

_DOCKET_DATE_RE = re.compile(
    r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2} \d{4}$"
)
# One or two digit days: current pages zero-pad ("Oct 04 2024"),
# pre-redesign pages do not ("Dec 9 2011") — the \d{2} version
# silently dropped those rows, including the cert-granted row.


def make_event_id(docket_number, date_iso, event, reference_url):
    """sha256("docket|date|event|reference_url")[:16].

    `event` is in the hash (his formula), so reclassifying an event
    changes its id. `title` is deliberately NOT in the hash: docket
    text is unregulated free text, not a stable identifier.
    """
    raw = f"{docket_number}|{date_iso}|{event or ''}|{reference_url}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _parse_docket_date(text):
    """'Jan 17 2025' -> '2025-01-17'. Returns None if unparseable."""
    try:
        return datetime.strptime(text.strip(), "%b %d %Y").date().isoformat()
    except (ValueError, AttributeError):
        return None


class _DocketHTMLParser(HTMLParser):
    """Collects every table row, plus the header 'Title:' value.

    A cell is a list of segments: ("text", s) or ("link", anchor, href).
    A row is a proceedings row iff its first cell's text matches the
    date pattern. No class/id is used.
    """

    def __init__(self, base_url):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.rows = []            # list of list-of-cells
        self.case_title = None    # long-form title from the header table
        self._in_tr = False
        self._in_td = False
        self._in_a = False
        self._row = None          # list of cells for the current <tr>
        self._cell = None         # list of segments for the current <td>
        self._a_href = None
        self._a_text = None

    # -- tag handling -------------------------------------------------
    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._in_tr = True
            self._row = []
        elif tag == "td" and self._in_tr:
            self._in_td = True
            self._cell = []
        elif tag == "a" and self._in_td:
            self._in_a = True
            self._a_href = dict(attrs).get("href")
            self._a_text = ""
        elif tag == "br" and self._in_td:
            self._cell.append(("text", " "))

    def handle_endtag(self, tag):
        if tag == "a" and self._in_a:
            self._in_a = False
            href = self._a_href
            if href:
                href = urllib.parse.urljoin(self.base_url, href)
                self._cell.append(("link", (self._a_text or "").strip(), href))
            elif (self._a_text or "").strip():
                self._cell.append(("text", self._a_text))
            self._a_href = None
            self._a_text = None
        elif tag == "td" and self._in_td:
            self._in_td = False
            if self._cell is not None:
                self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._in_tr:
            self._in_tr = False
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if not self._in_td:
            return
        if self._in_a:
            self._a_text += data
        else:
            self._cell.append(("text", data))


def _cell_text(cell):
    """Plain text of a cell, link anchors included, whitespace collapsed."""
    parts = []
    for kind, *rest in cell:
        if kind == "text":
            parts.append(rest[0])
        else:  # link
            parts.append(rest[0])
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _proceedings_text_and_links(cell):
    """Reconstruct a proceedings cell.

    Returns (title, links) where links is [{anchor, href}] in page
    order. A link anchor is part of the title ONLY if non-whitespace
    text follows it in the cell (the inline 'opinion' link); trailing
    links ('Main Document', 'Proof of Service', ...) are not title.
    """
    links = []
    for kind, *rest in cell:
        if kind == "link":
            links.append({"anchor": rest[0], "href": rest[1]})
    title_parts = []
    for i, (kind, *rest) in enumerate(cell):
        if kind == "text":
            title_parts.append(rest[0])
        else:
            anchor = rest[0]
            later_text = "".join(
                s[1] for s in cell[i + 1:] if s[0] == "text"
            )
            if later_text.strip():
                title_parts.append(anchor)
    title = re.sub(r"\s+", " ", "".join(title_parts)).strip()
    return title, links


def parse_docket_html(html, docket_number, base_url=None):
    """Parse docket HTML -> (case_title_or_None, rows).

    rows: [{date_text, date_iso, title, links}] in page order
    (the page is chronological). Rows whose date does not parse are
    returned with date_iso=None; the caller records them as skipped.
    base_url is the page the HTML came from (for resolving relative
    links); it defaults to the current-scheme URL.
    """
    base_url = base_url or DOCKET_URL.format(docket=docket_number)
    parser = _DocketHTMLParser(base_url)
    parser.feed(html)
    parser.close()

    case_title = None
    for row in parser.rows:
        if len(row) >= 2 and _cell_text(row[0]).strip() == "Title:":
            case_title = _cell_text(row[1])
            break

    rows = []
    for row in parser.rows:
        if len(row) < 2:
            continue
        date_text = _cell_text(row[0])
        if not _DOCKET_DATE_RE.match(date_text):
            continue
        title, links = _proceedings_text_and_links(row[1])
        if not title:
            continue
        rows.append({
            "date_text": date_text,
            "date_iso": _parse_docket_date(date_text),
            "title": title,
            "links": links,
        })
    return case_title, rows


def fetch_docket_html(docket_number, get_url_fn=None):
    """Fetch the docket page HTML.

    Tries the current URL scheme first, then the pre-redesign .htm
    scheme (11-551 404s on the current one). Returns (html,
    page_url). A miss is a fetch failure OR a page with no
    Proceedings table (e.g. a 404 page returned as text instead of
    raising). Raises loud when neither scheme yields a docket page.

    `get_url_fn` is injectable: pass any callable taking a URL and
    returning HTML text. The datasource passes its oral-argument
    adapter's get_url_fn; the default is plain urllib.
    """
    fn = get_url_fn if get_url_fn is not None else _urllib_get_url_text
    last_error = None
    for url in (u.format(docket=docket_number) for u in DOCKET_URLS):
        try:
            html = fn(url)
        except Exception as exc:  # noqa: BLE001 — fall through to the old scheme
            last_error = exc
            continue
        if html and "Proceedings" in html:
            return html, url
        last_error = ValueError(f"{url} returned no docket page")
    raise RuntimeError(
        f"could not fetch docket page for {docket_number} from either URL scheme"
    ) from last_error


# ---------------------------------------------------------------------------
# Classification — starter vocabulary, best-effort, nullable.
# ---------------------------------------------------------------------------

# The classification rules, loaded from the Markdown file next to
# this module (first match wins; file order is match order). A broken
# rules file fails the import loud — a refresh never silently types
# everything None.
RULES_VERSION, RULES = read_docket_rules_markdown(
    Path(__file__).with_name("scotus_docket_rules.md"))


def _rule_matches(rule, title):
    """One rule against one docket title. Any alternative in the
    rule's text hits; `requires`, when present, must also be in the
    raw title (case-sensitive)."""
    hay = title.lower() if rule["case"] == "insensitive" else title
    for alt in rule["texts"]:
        needle = alt.lower() if rule["case"] == "insensitive" else alt
        if rule["match"] == "startswith":
            hit = hay.startswith(needle)
        else:
            hit = needle in hay
        if hit:
            break
    else:
        return False
    if rule.get("requires"):
        return rule["requires"] in title
    return True


def classify_event(title, date_iso=None, grant_date=None, rules=None):
    """Docket text -> event label, or None if no rule matches.

    The rules come from scotus_docket_rules.md (module-level RULES,
    file order = match order, first match wins). A rule's
    before_grant event applies when the row's date is before the
    grant date; the plain event applies on/after it, or when the
    grant date is unknown. An unmatched title returns None — the
    caller still makes an event if the row has a reference URL.
    """
    rules = RULES if rules is None else rules
    t = title or ""
    for rule in rules:
        if not _rule_matches(rule, t):
            continue
        if (rule.get("before_grant") and grant_date and date_iso
                and date_iso < grant_date):
            return rule["before_grant"]
        return rule["event"]
    return None


LLM_MAX_ROWS = 10
LLM_MAX_TITLE_CHARS = 200
LLM_MAX_CAPTION_CHARS = 200


def _docket_taxonomy(rules):
    """The event names the LLM may return: every event and
    before_grant in the rules, sorted. Derived from the rules, so a
    new rule event is automatically offered."""
    out = set()
    for rule in rules:
        out.add(rule["event"])
        if rule.get("before_grant"):
            out.add(rule["before_grant"])
    return sorted(out)


def _classify_chunk(llm_call, case_name, grant_date, rows, taxonomy):
    """One LLM call for one chunk of unmatched rows. Returns
    (typed, proposed_rules, failed): typed is [{title, event,
    reason}] with the row's ORIGINAL title, proposed_rules is
    [rule dicts in the rules-file shape], failed is [{title,
    error}]. Raises ValueError when the call itself fails or the
    reply is not JSON after one repair retry; the caller records
    the chunk as failed and keeps going."""
    caption = (case_name or "")[:LLM_MAX_CAPTION_CHARS]
    lines = []
    for r in rows:
        t = r["title"] or ""
        if len(t) > LLM_MAX_TITLE_CHARS:
            t = t[:LLM_MAX_TITLE_CHARS] + "..."
        lines.append(f"- {r['date']} {t}")
    events = ", ".join(taxonomy)
    prompt = (
        "You classify Supreme Court docket entries into event types. "
        "Each entry is one filing on the case's docket.\n"
        f"Case: {caption}\n"
        f"Cert granted: {grant_date or 'unknown'} — entries dated before "
        "it are cert-stage (a reply is reply_filed, a respondent brief "
        "is response_filed); entries on or after it are merits-stage.\n"
        f"Valid events: {events}. Reply with event null when you cannot "
        "tell.\n"
        "Return JSON only, exactly this shape:\n"
        '{"rows": [{"title": ..., "reason": ..., "event": ..., '
        '"proposed_rule": {"match": ..., "text": ..., "case": ..., '
        '"event": ...}}]}\n'
        "Put the reason BEFORE the event in each object, and keep the "
        "proposed_rule in the same shape as the rules file (match "
        "startswith/contains, text with alternatives separated by "
        " | , case sensitive/insensitive). One object per row, in "
        "order:\n"
        + "\n".join(lines)
    )
    try:
        reply = llm_call(prompt)
    except Exception as e:  # noqa: BLE001 — a model error fails the chunk
        raise ValueError(f"LLM call failed: {e}")
    try:
        data = json.loads(reply)
    except (ValueError, TypeError):
        try:
            reply = llm_call(prompt + "\nReturn JSON only, no other text.")
            data = json.loads(reply)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"LLM classification reply is not JSON: {e}")
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("LLM classification reply has no 'rows' list")
    # The model echoes the titles it saw — truncated the same way
    # they were sent. A title it echoes differently is ignored and
    # the row stays unclassified (fail safe, never a wrong type).
    by_title = {}
    for r in rows:
        t = r["title"] or ""
        if len(t) > LLM_MAX_TITLE_CHARS:
            t = t[:LLM_MAX_TITLE_CHARS] + "..."
        by_title.setdefault(t, []).append(r)
    typed, proposed, failed = [], [], []
    for item in data["rows"]:
        if not isinstance(item, dict):
            continue
        pending = by_title.get(item.get("title"))
        if not pending:
            continue
        row = pending.pop(0)
        event = item.get("event")
        if event is None:
            continue  # cannot tell — stays unclassified
        if event not in taxonomy:
            failed.append({"title": row["title"],
                           "error": f"unknown event {event!r}"})
            continue
        typed.append({"title": row["title"], "event": event,
                      "reason": item.get("reason") or ""})
        pr = item.get("proposed_rule")
        if isinstance(pr, dict) and pr.get("event") and pr.get("text"):
            proposed.append(pr)
    return typed, proposed, failed


def classify_unmatched_llm(llm_call, case_name, grant_date, rows,
                            rules=None):
    """Classify rows the rules missed, one batched LLM call per chunk
    of up to LLM_MAX_ROWS rows. rows is [{date, title}] — the caller
    passes only rows with no rule type and no stored type, so the
    model is never re-asked about a row already classified. Returns
    {"typed": [{title, event, reason}], "proposed_rules": [rule
    dicts, deduped], "failed": [{title, error}]}. A chunk that fails
    is recorded in failed and the remaining chunks still run — one
    bad chunk never stops the refresh."""
    rules = RULES if rules is None else rules
    taxonomy = _docket_taxonomy(rules)
    typed, proposed, failed = [], [], []
    seen_proposed = set()
    for i in range(0, len(rows), LLM_MAX_ROWS):
        chunk = rows[i:i + LLM_MAX_ROWS]
        try:
            t, p, f = _classify_chunk(
                llm_call, case_name, grant_date, chunk, taxonomy)
        except ValueError as e:
            failed += [{"title": r["title"], "error": str(e)}
                       for r in chunk]
            continue
        typed += t
        failed += f
        for pr in p:
            key = (pr.get("match"), pr.get("text"), pr.get("event"))
            if key not in seen_proposed:
                seen_proposed.add(key)
                proposed.append(pr)
    return {"typed": typed, "proposed_rules": proposed, "failed": failed}


def _choose_reference(links):
    """Pick the reference URL from a row's links.

    Preference: 'Main Document', then 'Petition', then the inline
    'opinion' link, then any /opinions/ link, then the first PDF.
    documents = every other link, in page order, as plain URLs.
    Returns (reference_url_or_None, documents).
    """
    if not links:
        return None, []
    hrefs = [lnk["href"] for lnk in links]

    def _anchor_is(name):
        for lnk in links:
            if lnk["anchor"].strip().lower() == name.lower():
                return lnk["href"]
        return None

    ref = (
        _anchor_is("Main Document")
        or _anchor_is("Petition")
        or _anchor_is("opinion")
        or next((h for h in hrefs if "/opinions/" in h), None)
        or next((h for h in hrefs if h.lower().endswith(".pdf")), None)
    )
    documents = [h for h in hrefs if h != ref]
    return ref, documents


# ---------------------------------------------------------------------------
# Downloads: reference PDFs, plus the filing PDFs for brief-family
# events (their Main Document is the reference; the other links on
# the row are `documents`). Filings land under an event-prefixed
# name so two filings in one case can share a basename.
# ---------------------------------------------------------------------------

# Events whose filings are downloaded: the brief family. The cert
# and opinion PDFs are already covered — they ARE the reference
# for cert_granted / opinion_issued — so they are not listed here.
DOCUMENT_EVENTS = frozenset({
    "amicus_brief", "response_filed",
    "merits_brief_petitioner", "merits_brief_respondent",
    "merits_brief_reply", "reply_filed", "brief_filed",
    "sur_reply_filed",
})


def filing_raw_path(raw_dir, event_id, url):
    """The raw path for one filing: <raw_dir>/<event_id>_<basename>.
    Derived from (event_id, url) — never stored — so the reader
    computes the same path the downloader wrote."""
    return Path(raw_dir) / f"{event_id}_{_filename_from_url(url)}"


def _filename_from_url(url):
    name = urllib.parse.unquote(urllib.parse.urlparse(url).path.rstrip("/"))
    name = name.rsplit("/", 1)[-1] if "/" in name else name
    return name or "reference.pdf"


def _download(url, dest_dir, timeout=60, filename=None):
    """Download `url` into `dest_dir` (original filename, skip if
    present). `filename` overrides the derived name. Returns the
    Path, or None on failure (caller records it).
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / (filename or _filename_from_url(url))
    if dest_path.exists():
        return dest_path
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except Exception:
        return None
    dest_path.write_bytes(data)
    return dest_path


# ---------------------------------------------------------------------------
# Build the case object (from scotus_docket_adapter.py, verbatim logic)
# ---------------------------------------------------------------------------

def build_case(docket_number, rows, orders_pdf_url=None,
               transcript_urls=None, case_name=None, rules=None):
    """Rows -> (case_dict, events, skipped).

    Only rows with a reference URL become events. Rows without one
    land in `skipped` with a reason — including cert_granted and
    oral_argument, whose references are NOT on the docket page (see
    module docstring). Supplying orders_pdf_url / transcript_urls
    rescues those two rows into events.

    `case_name` is the case's name when the caller knows it (the
    pipeline passes the caption from the Orders list, verbatim);
    without it, case_name is the docket number — the placeholder
    until the oral argument is ingested.
    """
    transcript_urls = transcript_urls or {}
    grant_date = None
    for row in rows:
        # Same rule as classify_event, so the IFP combined grant
        # ("Motion to proceed in forma pauperis and petition for a
        # writ of certiorari GRANTED.") sets the grant date too.
        if row["date_iso"] and classify_event(row["title"], rules=rules) == "cert_granted":
            grant_date = row["date_iso"]
            break

    events = []
    skipped = []
    seen_ids = set()

    def _emit(date_iso, event, title, reference_url, documents):
        event_id = make_event_id(docket_number, date_iso, event, reference_url)
        if event_id in seen_ids:
            skipped.append({
                "date": date_iso, "event": event, "title": title,
                "reason": "duplicate_event_id",
            })
            return None
        seen_ids.add(event_id)
        ev = {
            "event_id": event_id,
            "date": date_iso,
            "event": event,
            "title": title,
            "reference_url": reference_url,
            "reference_path": None,
            "documents": documents,
        }
        events.append(ev)
        return ev

    for row in rows:
        date_iso = row["date_iso"]
        title = row["title"]
        if date_iso is None:
            skipped.append({
                "date": row["date_text"], "event": None, "title": title,
                "reason": "unparseable_date",
            })
            continue
        event = classify_event(title, date_iso=date_iso, grant_date=grant_date, rules=rules)
        reference_url, documents = _choose_reference(row["links"])

        if reference_url is None:
            if event == "cert_granted" and orders_pdf_url:
                _emit(date_iso, event, title, orders_pdf_url, documents)
            elif event == "oral_argument" and date_iso in transcript_urls:
                _emit(date_iso, event, title, transcript_urls[date_iso], documents)
            elif event == "cert_granted":
                skipped.append({
                    "date": date_iso, "event": event, "title": title,
                    "reason": "no_reference_on_docket: cert_granted needs "
                              "the Orders list PDF, which the docket entry "
                              "does not link — supply orders_pdf_url=",
                })
            elif event == "oral_argument":
                skipped.append({
                    "date": date_iso, "event": event, "title": title,
                    "reason": "no_reference_on_docket: oral_argument needs "
                              "the transcript PDF, which the docket entry "
                              "does not link — supply transcript_urls=",
                })
            else:
                skipped.append({
                    "date": date_iso, "event": event, "title": title,
                    "reason": "no_reference_url: entry has no document link, "
                              "so it is not an event under the agreed definition",
                })
            continue
        _emit(date_iso, event, title, reference_url, documents)

    events.sort(key=lambda e: (e["date"], e["event_id"]))
    case = {
        "docket_number": docket_number,
        "case_name": case_name or docket_number,
        "arguments": [],
        "timeline": events,
    }
    return case, events, skipped


# ---------------------------------------------------------------------------
# Per-docket build: the mode's apply-side entry point
# (run_docket from scotus_docket_adapter.py, adapted to the mode)
# ---------------------------------------------------------------------------

def _event_ids(case_json_path):
    """The event_ids in a case.json, or the empty set if there is
    no readable file — the before/after diff for a refresh."""
    try:
        case = json.loads(Path(case_json_path).read_text())
    except (ValueError, OSError):
        return set()
    return {ev.get("event_id") for ev in case.get("timeline", [])
            if isinstance(ev, dict)}


def _previous_typed(case_json_path):
    """The previous timeline's {reference_url: event} for entries
    that have a type — the carry-over map. A refresh re-runs the
    rules on every row (that is what lets a new rule heal an old
    row), but a row the rules still miss keeps the type it already
    had, so the LLM is never re-asked about a row already
    classified. Returns {} when there is no readable file."""
    try:
        case = json.loads(Path(case_json_path).read_text())
    except (ValueError, OSError):
        return {}
    out = {}
    for ev in case.get("timeline", []):
        if not isinstance(ev, dict):
            continue
        if ev.get("reference_url") and ev.get("event"):
            out[ev["reference_url"]] = ev["event"]
    return out


def docket_case_is_built(case_json_path):
    """Built = case.json exists and holds a cert_granted event.
    Anything else (missing, unreadable, no grant event) means the
    case still needs building — and a re-run retries it."""
    try:
        case = json.loads(Path(case_json_path).read_text())
    except (ValueError, OSError):
        return False
    return any(
        isinstance(ev, dict) and ev.get("event") == "cert_granted"
        for ev in case.get("timeline", []))


def docket_case_is_open(case_json_path):
    """Open = built and no judgment_issued event yet. The judgment
    is the terminal event in the lifecycle, so a case with one
    stops being refreshed; anything else (granted, briefed,
    argued, opinion issued but judgment still to come) keeps
    being re-parsed on every run."""
    try:
        case = json.loads(Path(case_json_path).read_text())
    except (ValueError, OSError):
        return False
    return docket_case_is_built(case_json_path) and not any(
        isinstance(ev, dict) and ev.get("event") == TERMINAL_EVENT
        for ev in case.get("timeline", []))


def docket_case_state(staging_root, docket_number):
    """The staging state of one docket: "unbuilt" (no case.json
    with a cert_granted event), "open" (built, no judgment yet),
    or "closed" (built, judgment issued). The datasource's fetch()
    maps this to the task status: pending for unbuilt/open,
    exists for closed."""
    case_json_path = Path(staging_root) / docket_number / "case.json"
    if not docket_case_is_built(case_json_path):
        return "unbuilt"
    return "open" if docket_case_is_open(case_json_path) else "closed"


def staging_root_for(base_dir):
    """The staging root for a datasource whose base_dir is the
    cases root (data/): the sibling folder docket_staging, next
    to data/."""
    return Path(base_dir).parent / "docket_staging"


def build_docket_case(docket_number, grant=None, staging_root=None, html=None,
                      download=True, download_events=None, orders_pdf_url=None,
                      transcript_urls=None, case_name=None,
                      download_fn=None, get_url_fn=None, verbose=False,
                      llm_call=None, rules=None):
    """Build or refresh one docket's staging case.

    `grant` is the grant record from the Orders index (it carries
    the Orders-list reference URL and the caption, verbatim); the
    explicit `orders_pdf_url` / `case_name` kwargs override it.
    `staging_root` is where the case lands:
    <staging_root>/<docket>/case.json plus docket/raw/. The folder
    is just the docket number: the case gets its name when the oral
    argument is ingested. A re-run reuses the same folder:
    case.json is rewritten, raw files already present are kept
    (write-once). The adapter only writes on success, so a failed
    refresh leaves the old case.json untouched.

    `download_fn` is callable(url, dest_dir, filename=None) ->
    Path|None (None on failure, which records a download_error on
    the event instead of failing the build). The default is the
    urllib downloader below; the datasource passes a wrapper around
    ds_web_byte.download_file.

    `llm_call` is the datasource's LLM call (None = the fallback is
    off, today's behavior). When given, rows the rules still miss
    are classified by the model — but only rows with no stored type
    (new filings, or rows still None): a row already classified
    keeps its stored type, so the model is never re-asked about it.

    Returns a dict with staging_root, case_dir, case_json_path,
    case, events, skipped, downloaded, is_build (True when no
    case.json existed before), case_built (False when the rebuilt
    case.json holds no cert_granted event — the case is not
    actually built), n_new_events and new_events (the events whose
    id was not in the previous case.json — empty on a first build),
    plus the miss report: unclassified (titles still None after
    rules, carry-over and the LLM), needs_rule (titles the rules
    miss but that have a type — the promotion backlog), llm_typed
    ([{title, event, reason}] typed by the model on this run),
    proposed_rules ([rule dicts in the rules-file shape, deduped]),
    llm_failed ([{title, error}] rows the model failed on).
    Nothing is written outside staging_root.
    """
    if grant is None:
        grant = {}
    if orders_pdf_url is None:
        orders_pdf_url = grant.get("reference_url")
    if case_name is None:
        case_name = grant.get("case_name") or None
    download_events = DOWNLOAD_EVENTS if download_events is None else frozenset(download_events)
    if download_fn is None:
        download_fn = _download

    if html is None:
        html, page_url = fetch_docket_html(docket_number, get_url_fn=get_url_fn)
    else:
        page_url = None
    page_title, rows = parse_docket_html(html, docket_number, base_url=page_url)

    case, events, skipped = build_case(
        docket_number, rows,
        orders_pdf_url=orders_pdf_url, transcript_urls=transcript_urls,
        case_name=case_name, rules=rules,
    )


    staging_root = (Path(staging_root).expanduser() if staging_root is not None
                    else Path.cwd() / "docket_staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    case_dir = staging_root / docket_number
    raw_dir = case_dir / "docket" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    case_json_path = case_dir / "case.json"

    is_build = not case_json_path.exists()
    old_ids = _event_ids(case_json_path)

    # Carry-over + LLM fallback, before anything is downloaded or
    # written. Rules first (a new rule heals an old row, including
    # one the model typed); a row the rules still miss keeps its
    # stored type; only rows with no type at all go to the model.
    prev_typed = _previous_typed(case_json_path)
    was_none_urls = {ev["reference_url"] for ev in events
                     if ev["event"] is None and ev.get("reference_url")}
    for ev in events:
        if ev["event"] is None and prev_typed.get(ev.get("reference_url")):
            ev["event"] = prev_typed[ev["reference_url"]]
            ev["event_id"] = make_event_id(
                docket_number, ev["date"], ev["event"],
                ev["reference_url"])
    llm_typed, proposed_rules, llm_failed = [], [], []
    if llm_call is not None:
        unmatched = [{"date": ev["date"], "title": ev["title"]}
                     for ev in events if ev["event"] is None]
        if unmatched:
            grant_date = next(
                (ev["date"] for ev in events
                 if ev["event"] == "cert_granted"), None)
            out = classify_unmatched_llm(
                llm_call, case.get("case_name"), grant_date, unmatched,
                rules=rules)
            llm_typed = out["typed"]
            proposed_rules = out["proposed_rules"]
            llm_failed = out["failed"]
            by_title = {}
            for t in llm_typed:
                by_title.setdefault(t["title"], []).append(t)
            for ev in events:
                if ev["event"] is None and by_title.get(ev["title"]):
                    t = by_title[ev["title"]].pop(0)
                    ev["event"] = t["event"]
                    ev["event_id"] = make_event_id(
                        docket_number, ev["date"], ev["event"],
                        ev["reference_url"])
    # Re-typing can collide two entries on one id (same filing
    # re-typed to the same event as its twin); keep the first, move
    # the rest to skipped — the timeline never holds a duplicate id.
    seen_ids = set()
    kept = []
    for ev in events:
        if ev["event_id"] in seen_ids:
            skipped.append({
                "date": ev["date"], "event": ev["event"],
                "title": ev["title"], "reason": "duplicate_event_id",
            })
            continue
        seen_ids.add(ev["event_id"])
        kept.append(ev)
    events = kept
    case["timeline"] = events
    unclassified = [ev["title"] for ev in events if ev["event"] is None]
    needs_rule = [ev["title"] for ev in events
                  if ev["event"] is not None
                  and ev.get("reference_url") in was_none_urls]

    downloaded = []
    if download:
        for ev in events:
            if ev["event"] not in download_events or not ev["reference_url"]:
                continue
            if ev["event"] == "oral_argument":
                dest = case_dir / "oral_arguments" / ev["date"] / "raw"
            else:
                dest = raw_dir
            got = download_fn(ev["reference_url"], dest)
            if got is None:
                ev["download_error"] = f"failed to download {ev['reference_url']}"
                continue
            # reference_path is relative to staging_root, like the
            # live layout's paths are relative to base_dir (data/).
            ev["reference_path"] = str(Path(got).relative_to(staging_root))
            downloaded.append(str(got))

    # Filings: for each brief-family event, the filing itself (its
    # reference — the Main Document link) plus the other links on
    # the row, each under an event-prefixed name in the same raw
    # folder. The path is derived from (event_id, url), never
    # stored: the reader computes it with filing_raw_path, and a
    # file's existence on disk is the download record. A failed
    # download records a document_error on the event and never
    # stops the build.
    documents_downloaded = []
    if download:
        seen_filing_names = set()
        for ev in events:
            if ev["event"] not in DOCUMENT_EVENTS:
                continue
            filing_urls = ([ev["reference_url"]]
                           if ev.get("reference_url") else []) \
                + (ev.get("documents") or [])
            for url in filing_urls:
                dest = filing_raw_path(raw_dir, ev["event_id"], url)
                if (ev["event_id"], dest.name) in seen_filing_names:
                    # Same event, same basename twice: a different
                    # filing sharing a filename. Record it loud
                    # instead of silently dropping the second one.
                    ev.setdefault("document_errors", []).append(
                        f"duplicate filename for {url}")
                    continue
                seen_filing_names.add((ev["event_id"], dest.name))
                got = download_fn(url, raw_dir, filename=dest.name)
                if got is None:
                    ev.setdefault("document_errors", []).append(
                        f"failed to download {url}")
                    continue
                if url == ev.get("reference_url"):
                    ev["reference_path"] = str(
                        Path(got).relative_to(staging_root))
                documents_downloaded.append(str(got))

    case_json_path.write_text(json.dumps(case, indent=2), encoding="utf-8")

    new_events = [
        {"date": ev.get("date"), "event": ev.get("event"),
         "title": ev.get("title")}
        for ev in events
        if ev.get("event_id") not in old_ids]
    result = {
        "docket_number": docket_number,
        "case_name": case["case_name"],
        "page_title": page_title,
        "staging_root": str(staging_root),
        "case_dir": str(case_dir),
        "case_json_path": str(case_json_path),
        "case": case,
        "events": events,
        "skipped": skipped,
        "downloaded": downloaded,
        "documents_downloaded": documents_downloaded,
        "n_rows": len(rows),
        "is_build": is_build,
        "case_built": docket_case_is_built(case_json_path),
        "n_new_events": len(new_events) if not is_build else 0,
        "new_events": new_events if not is_build else [],
        "unclassified": unclassified,
        "needs_rule": needs_rule,
        "llm_typed": llm_typed,
        "proposed_rules": proposed_rules,
        "llm_failed": llm_failed,
    }
    if verbose:
        by_event = {}
        for ev in events:
            by_event[ev["event"]] = by_event.get(ev["event"], 0) + 1
        print(f"docket {docket_number}" + (f" ({page_title})" if page_title else ""))
        print(f"  rows on docket page: {len(rows)}")
        print(f"  events: {len(events)} {by_event}")
        print(f"  skipped (not events): {len(skipped)}")
        if unclassified or needs_rule or llm_typed:
            print(f"  unclassified: {len(unclassified)} "
                  f"needs_rule: {len(needs_rule)} "
                  f"llm_typed: {len(llm_typed)}")
        print(f"  downloaded: {len(downloaded)}")
        print(f"  documents downloaded: {len(documents_downloaded)}")
        print(f"  case.json: {case_json_path}")
    return result


# ---------------------------------------------------------------------------
# Orders-list parsing (from scotus_orders_index.py, verbatim logic)
# ---------------------------------------------------------------------------

_DOCKET_LINE_RE = re.compile(r"^(\d{1,2}-\d+)\s+(.+)$")
_ORPHAN_RE = re.compile(r"^[\(\),\.\s\dA]*$")
_ORDERS_DATE_RE = re.compile(
    r"(MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAY|SATURDAY|SUNDAY),\s+"
    r"(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|"
    r"OCTOBER|NOVEMBER|DECEMBER)\s+(\d{1,2}),\s+(\d{4})"
)

# The record each grant becomes. `reference_url` is the Orders list
# PDF itself — the same URL is the cert_granted reference the docket
# adapter needs, which is why the list is the entry point.
_GRANT_FIELDS = (
    "docket_number", "case_name", "limited", "question",
    "in_forma_pauperis", "reference_url", "orders_date", "span",
)


def orders_text_from_pdf(pdf_bytes):
    """PDF bytes -> extracted text (fitz).

    MUST use get_text("text", sort=True): the default get_text()
    splits the docket number and the case name onto separate lines
    ("24-249" on one line, the name on the next), which breaks the
    line-based grant parser below (0 grants on the real Jan 17,
    2025 list). sort=True was verified to match pypdf exactly on
    all six real lists checked."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    parts = []
    for page in doc:
        parts.append(page.get_text("text", sort=True) or "")
    return "\n".join(parts)


# ------------------------------------------------------------------
# Minimal LLM-JSON contract (mirrors the datasource's _llm_json:
# one call, validate, one targeted repair retry, second failure
# raises loud with both raw responses).
# ------------------------------------------------------------------

def _extract_json(raw):
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"response is not JSON: {str(raw)[:500]!r}")
    return json.loads(raw[start:end + 1])


def _llm_json(prompt, spec, llm_call):
    """One LLM call under the JSON contract. `spec` maps field name
    to a validator (value -> bool). Returns only the spec fields."""
    raw = llm_call(prompt)
    try:
        data = _extract_json(raw)
        problems = [f"field {k!r} failed validation"
                    for k, v in spec.items()
                    if k not in data or not v(data[k])]
    except ValueError:
        data = {}
        problems = [f"response is not JSON: {str(raw)[:500]!r}"]
    if not problems:
        return {k: data[k] for k in spec}
    repair_prompt = (
        "Your previous response had these problems:\n"
        + "\n".join(f"- {p}" for p in problems)
        + "\nReturn ONLY a JSON object with exactly these fields:\n"
        + json.dumps({k: "value" for k in spec}, indent=2)
        + "\nEvery field must be a \"key\": value pair.\n\n"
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
    problems2 = [f"field {k!r} failed validation"
                 for k, v in spec.items()
                 if k not in merged or not v(merged[k])]
    if problems2:
        raise ValueError(
            "LLM response failed validation after repair: "
            f"{problems2}; first response: {raw!r}; "
            f"repair response: {raw2!r}"
        )
    return {k: merged[k] for k in spec}


# ------------------------------------------------------------------
# Parsing: text -> grants
# ------------------------------------------------------------------

def _is_heading(line):
    """An all-caps section heading. Docket lines are excluded (they
    contain " V. "), as are grant sentences and question text (they
    have lowercase) — and so are orphan layout lines ("(24A587))",
    ")"), which would otherwise split a section in two and hide the
    grants after them."""
    s = line.strip()
    if not s or s != s.upper():
        return False
    if _DOCKET_LINE_RE.match(s):
        return False
    if " V. " in s:
        return False
    if _ORPHAN_RE.match(s):
        return False
    return 1 <= len(s.split()) <= 8


def _is_orphan(line):
    """Layout noise on its own line: a linked application number
    ("(24A587))") or stray punctuation. Carries no entry."""
    s = line.strip()
    return bool(s) and _ORPHAN_RE.match(s) and not _DOCKET_LINE_RE.match(s)


def _clean_case_name(raw):
    name = re.sub(r"\s+", " ", raw).strip()
    name = name.lstrip(")").strip()
    return name


def _make_grant(entry, sentence, orders_pdf_url, orders_date):
    s = re.sub(r"\s+", " ", sentence).strip()
    low = s.lower()
    limited = "limited to" in low
    question = None
    if limited:
        m = re.search(r"limited to[^:]*:\s*(.+)", s, re.I | re.S)
        question = m.group(1).strip() if m else None
    return {
        "docket_number": entry["docket_number"],
        "case_name": entry["case_name"],
        "limited": limited,
        "question": question,
        "in_forma_pauperis": "in forma pauperis" in low,
        "reference_url": orders_pdf_url,
        "orders_date": orders_date,
        "span": entry["span"] + "\n" + s,
    }


def _parse_granted_section(lines, orders_pdf_url, orders_date):
    """Docket lines + grant sentences inside the CERTIORARI GRANTED
    section -> (grants, unresolved, n_orphans).

    A run of docket lines followed by one grant sentence is one
    group: the sentence covers every docket in the run (the plural
    "The petitions ... are granted."). A docket line with no grant
    sentence before the section ends is unresolved, never guessed.
    """
    grants, unresolved = [], []
    open_entries = []
    sentence_lines = []
    in_sentence = False
    orphans = 0

    def _close_group():
        nonlocal open_entries, sentence_lines, in_sentence
        if not open_entries:
            sentence_lines, in_sentence = [], False
            return
        sentence = " ".join(sentence_lines)
        low = sentence.lower()
        if sentence and "certiorari" in low and "grant" in low:
            for e in open_entries:
                grants.append(_make_grant(e, sentence, orders_pdf_url, orders_date))
        else:
            for e in open_entries:
                unresolved.append({
                    "docket_number": e["docket_number"],
                    "case_name": e["case_name"],
                    "span": e["span"] + ("\n" + sentence if sentence else ""),
                    "reason": "no grant sentence found for this entry",
                })
        open_entries, sentence_lines, in_sentence = [], [], False

    for line in lines:
        m = _DOCKET_LINE_RE.match(line)
        if m:
            if sentence_lines:
                _close_group()
            open_entries.append({
                "docket_number": m.group(1),
                "case_name": _clean_case_name(m.group(2)),
                "span": line,
            })
            continue
        if _is_orphan(line):
            orphans += 1
            continue
        low = line.lower()
        if "certiorari" in low or (low.startswith("the ") and "motion" in low):
            in_sentence = True
            sentence_lines.append(line)
            continue
        if in_sentence:
            sentence_lines.append(line)
            continue
        if open_entries:
            open_entries[-1]["case_name"] += " " + _clean_case_name(line)
            open_entries[-1]["span"] += "\n" + line
        else:
            orphans += 1
    _close_group()
    return grants, unresolved, orphans


def parse_orders_text(text, orders_pdf_url=None, orders_date=None):
    """Orders-list text -> (grants, unresolved, diagnostics).

    grants: one index record per cert grant (see _GRANT_FIELDS).
    unresolved: entries the rules couldn't decide, each with its
    exact text span — the LLM fallback's input, never a forced guess.
    """
    lines = [ln.strip() for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln]

    if orders_date is None:
        m = _ORDERS_DATE_RE.search(text or "")
        if m:
            try:
                orders_date = datetime.strptime(
                    m.group(0).title(), "%A, %B %d, %Y").date().isoformat()
            except ValueError:
                orders_date = None

    sections = []
    current = None
    for line in lines:
        if _is_heading(line):
            current = (line, [])
            sections.append(current)
        elif current is not None:
            current[1].append(line)
        else:
            sections.append((None, [line]))
            current = sections[-1]

    granted_lines = []
    for heading, body in sections:
        if heading is not None and heading.strip().upper() == "CERTIORARI GRANTED":
            granted_lines = body
            break

    grants, unresolved, orphans = _parse_granted_section(
        granted_lines, orders_pdf_url, orders_date)
    diagnostics = {
        "orders_date": orders_date,
        "sections": [h for h, _ in sections if h],
        "n_docket_lines": sum(
            1 for ln in granted_lines if _DOCKET_LINE_RE.match(ln)),
        "n_grants": len(grants),
        "n_unresolved": len(unresolved),
        "n_orphans_skipped": orphans,
        "n_text_chars": len(text or ""),
    }
    return grants, unresolved, diagnostics


# ------------------------------------------------------------------
# LLM fallback: one batched call for the unresolved entries
# ------------------------------------------------------------------

def _valid_decision(d):
    return (
        isinstance(d, dict)
        and isinstance(d.get("docket_number"), str)
        and isinstance(d.get("reason"), str) and bool(d["reason"].strip())
        and d.get("decision") in ("granted", "not_granted", "unknown")
        and isinstance(d.get("limited"), bool)
        and (d.get("question") is None or isinstance(d.get("question"), str))
    )


def _label_unresolved_with_llm(unresolved, llm_call, orders_pdf_url, orders_date):
    """One batched llm_call for every unresolved entry. Returns
    (newly_granted, still_unresolved). A decision of anything other
    than "granted" leaves the entry unresolved, with the LLM's
    reason recorded."""
    entries_text = "\n\n".join(
        f"Docket {e['docket_number']}: {e['case_name']}\n{e['span']}"
        for e in unresolved
    )
    prompt = (
        "These entries come from the CERTIORARI GRANTED section of a "
        "Supreme Court Orders list, but the regular rules could not "
        "decide them. For each entry, give the reason first, then "
        "decide whether it grants certiorari.\n\n"
        f"{entries_text}\n\n"
        "Return ONLY a JSON object with exactly one field, "
        "\"decisions\": a list with one object per entry, in the same "
        "order, each with exactly these fields:\n"
        "{\"docket_number\": string, \"reason\": string, "
        "\"decision\": \"granted\" | \"not_granted\" | \"unknown\", "
        "\"limited\": boolean, \"question\": string or null}\n"
        "Use \"unknown\" when the text does not settle it. "
        "Never invent a grant."
    )
    spec = {
        "decisions": lambda v: (
            isinstance(v, list)
            and len(v) == len(unresolved)
            and all(_valid_decision(d) for d in v)
            and {d["docket_number"] for d in v}
                == {e["docket_number"] for e in unresolved}
        ),
    }
    data = _llm_json(prompt, spec, llm_call)
    by_docket = {d["docket_number"]: d for d in data["decisions"]}
    newly_granted, still = [], []
    for e in unresolved:
        d = by_docket[e["docket_number"]]
        if d["decision"] == "granted":
            newly_granted.append({
                "docket_number": e["docket_number"],
                "case_name": e["case_name"],
                "limited": d["limited"],
                "question": d["question"],
                "in_forma_pauperis": "in forma pauperis" in e["span"].lower(),
                "reference_url": orders_pdf_url,
                "orders_date": orders_date,
                "span": e["span"],
            })
        else:
            still.append({**e, "reason": f"llm: {d['decision']}: {d['reason']}"})
    return newly_granted, still


# ------------------------------------------------------------------
# Entry point: one list -> one index
# ------------------------------------------------------------------

def create_orders_index(source, orders_pdf_url=None, orders_date=None,
                        llm_call=None, verbose=True):
    """Create the index from one Orders list.

    `source` is a list-PDF URL, a local PDF path, or PDF bytes (with
    orders_pdf_url= passed for the reference). Returns a dict with
    orders_pdf_url, orders_date, grants, unresolved and diagnostics.
    The sweep (which lists are new) is the layer above this file.
    """
    if isinstance(source, (bytes, bytearray)):
        pdf_bytes = bytes(source)
        url = orders_pdf_url
    elif isinstance(source, str) and source.startswith("http"):
        url = source
        pdf_bytes = fetch_orders_pdf(url)
    else:
        pdf_bytes = Path(source).read_bytes()
        url = orders_pdf_url
    text = orders_text_from_pdf(pdf_bytes)
    grants, unresolved, diagnostics = parse_orders_text(
        text, orders_pdf_url=url, orders_date=orders_date)
    diagnostics["llm_labelled"] = 0
    if unresolved and llm_call is not None:
        newly, unresolved = _label_unresolved_with_llm(
            unresolved, llm_call, url, diagnostics["orders_date"])
        grants.extend(newly)
        diagnostics["llm_labelled"] = len(newly)
        diagnostics["n_grants"] = len(grants)
        diagnostics["n_unresolved"] = len(unresolved)
    index = {
        "orders_pdf_url": url,
        "orders_date": diagnostics["orders_date"],
        "grants": grants,
        "unresolved": unresolved,
        "diagnostics": diagnostics,
    }
    if verbose:
        print(f"orders list {diagnostics['orders_date']} ({url})")
        print(f"  sections: {diagnostics['sections']}")
        print(f"  grants: {len(grants)} "
              f"{[g['docket_number'] for g in grants]}")
        print(f"  unresolved: {len(unresolved)}")
        for u in unresolved:
            print(f"    - {u['docket_number']} {u['reason'][:110]}")
        print(f"  orphans skipped: {diagnostics['n_orphans_skipped']}")
    return index


# ---------------------------------------------------------------------------
# Discovery: index page -> (date, url, kind) triples
# (from scotus_orders_sweep.py, verbatim logic)
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"(\d{1,2}/\d{1,2}/\d{2})")
_ANCHOR_RE = re.compile(
    r"<a\s+href=['\"]([^'\"]+)['\"][^>]*>([^<]+)</a>", re.I)


def discover_orders_lists(index_html, base_url=ORDERS_INDEX_URL):
    """Index-page HTML -> [{date, url, kind}] in page order (most
    recent first). Each list link is paired with the most recent
    date before it; only links into /orders/courtorders/*.pdf count.
    `date` is ISO; `kind` is the link text ("Order List" or
    "Miscellaneous Order")."""
    events = []
    for m in _DATE_RE.finditer(index_html):
        events.append((m.start(), "date", m.group(1)))
    for m in _ANCHOR_RE.finditer(index_html):
        events.append((m.start(), "link", (m.group(1), m.group(2).strip())))
    events.sort(key=lambda e: e[0])

    lists, last_date = [], None
    for _, kind, value in events:
        if kind == "date":
            last_date = value
            continue
        href, text = value
        if "courtorders" not in href.lower() or not href.lower().endswith(".pdf"):
            continue
        if last_date is None:
            continue
        try:
            date_iso = datetime.strptime(last_date, "%m/%d/%y").date().isoformat()
        except ValueError:
            continue
        lists.append({
            "date": date_iso,
            "url": urllib.parse.urljoin(base_url, href),
            "kind": text,
        })
    # One entry per URL, first occurrence wins (the page can repeat a link).
    seen, unique = set(), []
    for entry in lists:
        if entry["url"] not in seen:
            seen.add(entry["url"])
            unique.append(entry)
    return unique


# ---------------------------------------------------------------------------
# Index records: the shape the datasource upserts
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Grant registry: grants.json in the staging root
# (the standalone pipeline's file, keyed by docket. The index holds
# only the sweep cursor — see sweep_orders_index below — and never
# a grant record.)
# ---------------------------------------------------------------------------

GRANTS_FILENAME = "grants.json"


def _grants_path(staging_root):
    return Path(staging_root) / GRANTS_FILENAME


def read_grants(staging_root):
    """grants.json -> {docket: grant}. A missing or unreadable
    file means no grants are known yet ({}), never an error."""
    try:
        data = json.loads(_grants_path(staging_root).read_text())
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def record_grants(staging_root, grants):
    """Upsert grants into grants.json (merge by docket), returning
    the {docket: grant} recorded. Only the grant fields are
    stored; a field the caller does not carry (task metadata, for
    instance, has no span) keeps its existing value, so an
    apply-time upsert never clobbers what the discovery-time
    recording stored. Idempotent — a refresh rewrites the same
    entry. Writes the file only when at least one grant was
    recorded."""
    staging_root = Path(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    known = read_grants(staging_root)
    out = {}
    for grant in grants or []:
        docket = (grant or {}).get("docket_number")
        if not docket:
            continue
        merged = dict(known.get(docket) or {})
        for field in _GRANT_FIELDS:
            value = grant.get(field)
            if value is not None:
                merged[field] = value
        for field in _GRANT_FIELDS:
            merged.setdefault(field, None)
        merged["docket_number"] = docket
        known[docket] = merged
        out[docket] = merged
    if out:
        _grants_path(staging_root).write_text(
            json.dumps(known, indent=2) + "\n")
    return out


def record_grant(staging_root, grant):
    """Upsert one grant into grants.json (see record_grants)."""
    return record_grants(staging_root, [grant])


def port_index_grants(index_records, staging_root):
    """One-time port: grants.json does not exist yet AND the index
    already has grant records (from the first mode build, which
    kept grants in the index). Write grants.json from those
    records and return the {docket: grant} ported. If grants.json
    already exists, do nothing and return {} — the port runs once,
    on the first run after the change. The stale index records are
    left in place, ignored: the base has no delete operation, and
    the new code never reads grant records from the index again.
    The port cannot recover span (the index records never stored
    it), so ported entries carry span None."""
    staging_root = Path(staging_root)
    if _grants_path(staging_root).exists():
        return {}
    grants = []
    for rec in index_records or []:
        meta = (rec or {}).get("metadata") or {}
        if meta.get("record_kind") != "grant":
            continue
        docket = meta.get("docket_number")
        if not docket:
            continue
        grants.append({
            "docket_number": docket,
            "case_name": meta.get("case_name"),
            "limited": meta.get("limited"),
            "question": meta.get("question"),
            "in_forma_pauperis": meta.get("in_forma_pauperis"),
            "reference_url": meta.get("reference_url"),
            "orders_date": meta.get("orders_date"),
            "span": None,
        })
    return record_grants(staging_root, grants)


def list_index_record(entry, new_dockets):
    """One parsed list -> one index record, id the list URL.

    A list is remembered as seen even when it granted nothing
    (n_grants 0) — that is how a zero-grant list is not re-parsed
    on every run."""
    return {
        "id": entry["url"],
        "source": "docket",
        "title": f"Order List {entry['date']}",
        "date": entry["date"],
        "source_url": entry["url"],
        "metadata": {
            "source": "docket",
            "record_kind": "orders_list",
            "date": entry["date"],
            "kind": entry["kind"],
            "n_grants": len(new_dockets),
            "grants": list(new_dockets),
            "parsed_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def make_docket_task(grant, status):
    """One grant dict (from grants.json or the in-memory sweep) ->
    one IngestionTask dict.

    The task id is the bare docket number (the log id for docket
    tasks); status is "pending" for unbuilt/open cases and
    "exists" for built-and-closed ones. Metadata mirrors the
    datasource's _make_task (facet, source, docket_number,
    case_name, source_url) plus the grant fields, so apply_update()
    can branch on it and the log record has a readable name."""
    return {
        "id": grant.get("docket_number"),
        "status": status,
        "metadata": {
            "facet": "docket",
            "source": "docket",
            "docket_number": grant.get("docket_number"),
            "case_name": grant.get("case_name"),
            "reference_url": grant.get("reference_url"),
            "limited": grant.get("limited"),
            "question": grant.get("question"),
            "in_forma_pauperis": grant.get("in_forma_pauperis"),
            "orders_date": grant.get("orders_date"),
            "source_url": grant.get("reference_url"),
        },
    }


# ---------------------------------------------------------------------------
# Sweep: only the new lists, or nothing at all
# (sweep_orders_lists from scotus_orders_sweep.py, adapted: the
# seen-record is replaced by the datasource's index — this
# function returns the orders_list records to upsert and a report,
# and writes nothing. The grants it finds are returned in-memory
# in report["grants"]; grants.json is the registry, written by
# the datasource, not by this function.)
# ---------------------------------------------------------------------------

def sweep_orders_index(index_url=None, kinds=("Order List",),
                       llm_call=None, max_lists=None,
                       seen_urls=None, seen_dockets=None,
                       fetch_index_fn=None, fetch_pdf_fn=None,
                       parse_list_fn=None, verbose=True, terms=None):
    """Sweep the Orders index page(s) for new lists and index them.

    - `index_url`: the Orders index page (default the current-term
      page). Only "Order List" entries are swept by default — that
      is where conference grants live.
    - `terms`: full term years to walk instead of the single
      current-term page (e.g. ["2025"] walks OT 2025;
      ["2026", "2025"] walks both). Each term's page is the index
      base + the two-digit suffix (see term_index_url). None (the
      default) walks only `index_url` — the current term — exactly
      as before. Lists are deduped by URL across terms, and
      `max_lists` caps the combined new lists, most recent first.
    - `llm_call`: passed through to the per-list index step.
    - `max_lists`: parse at most this many new lists — the most
      recent ones first, since the index page lists newest first.
      The rest stay unseen and are picked up on the next run, so a
      capped run is a trial, not a loss. None means no cap.
    - `seen_urls`: the list URLs already in the index (so they are
      not re-fetched); `seen_dockets`: the dockets already granted
      (so a docket granted once never becomes two tasks).
    - `fetch_index_fn` / `fetch_pdf_fn` / `parse_list_fn`:
      injectable for tests; the defaults fetch the real index page,
      fetch a list PDF as bytes, and call create_orders_index on
      those bytes.
    Returns (records, report). `records` is the index records for
    the datasource to upsert — one per parsed list only (the
    sweep cursor; a list that fails to parse produces no record,
    so the next run retries it). The new grants are in
    report["grants"] (in-memory); the datasource records them
    into grants.json. When no lists are new, nothing is fetched
    or parsed and report["no_op"] is True.
    """
    seen_urls = set(seen_urls or [])
    seen_dockets = set(seen_dockets or [])
    base_url = index_url or ORDERS_INDEX_URL
    if terms:
        index_urls = [term_index_url(t, base_url=base_url) for t in terms]
    else:
        index_urls = [base_url]

    if fetch_index_fn is None:
        fetch_index_fn = fetch_index_html
    if fetch_pdf_fn is None:
        fetch_pdf_fn = fetch_orders_pdf
    if parse_list_fn is None:
        def _default_parse(url, llm_call=None):
            pdf_bytes = fetch_pdf_fn(url)
            return create_orders_index(
                pdf_bytes, orders_pdf_url=url, llm_call=llm_call, verbose=False)
        parse_list_fn = _default_parse

    # Walk each term's index page. A page that fails to fetch is
    # recorded as an error and the walk continues with the other
    # terms (one bad term page must not sink the rest); a total
    # failure — no page fetched at all — still raises, exactly as
    # the single-page sweep did before.
    found, found_urls = [], set()
    errors = []
    first_exc = None
    pages_ok = 0
    for page_url in index_urls:
        try:
            html = fetch_index_fn(page_url)
        except Exception as exc:  # noqa: BLE001 — see above
            errors.append({"url": page_url,
                           "error": f"{type(exc).__name__}: {exc}"})
            if first_exc is None:
                first_exc = exc
            continue
        pages_ok += 1
        for entry in discover_orders_lists(html, base_url=page_url):
            if entry["url"] not in found_urls:
                found_urls.add(entry["url"])
                found.append(entry)
    if pages_ok == 0:
        raise first_exc
    # Most recent first across terms (each page is newest-first,
    # but the terms may not have been passed newest-first).
    found.sort(key=lambda e: e["date"], reverse=True)
    kind_skipped = [e for e in found if e["kind"] not in kinds]
    candidates = [e for e in found if e["kind"] in kinds]
    already_seen = [e for e in candidates if e["url"] in seen_urls]
    new = [e for e in candidates if e["url"] not in seen_urls]
    n_new_total = len(new)
    if max_lists is not None:
        new = new[:max_lists]
    lists_deferred = n_new_total - len(new)

    records = []
    grants, duplicates, unresolved = [], [], []
    lists_parsed = []
    for entry in new:
        try:
            index = parse_list_fn(entry["url"], llm_call=llm_call)
        except Exception as exc:  # noqa: BLE001 — one bad list must not stop the sweep
            errors.append({"url": entry["url"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        lists_parsed.append(entry["url"])
        new_dockets = []
        for g in index.get("grants", []):
            if g["docket_number"] in seen_dockets:
                duplicates.append(g["docket_number"])
                continue
            seen_dockets.add(g["docket_number"])
            grants.append(g)
            new_dockets.append(g["docket_number"])
        unresolved.extend(index.get("unresolved", []))
        records.append(list_index_record(entry, new_dockets))

    report = {
        "index_url": index_urls[0],
        "index_urls": list(index_urls),
        "terms": list(terms) if terms else None,
        "lists_found": len(found),
        "lists_new": [e["url"] for e in new],
        "lists_parsed": lists_parsed,
        "lists_deferred": lists_deferred,
        "lists_skipped_seen": len(already_seen),
        "lists_skipped_kind": len(kind_skipped),
        "grants": grants,
        "duplicates": duplicates,
        "unresolved": unresolved,
        "errors": errors,
        "no_op": not new,
    }
    if verbose:
        print(f"orders sweep: {len(found)} lists on "
              f"{len(index_urls)} index page(s)"
              + (f" (terms {list(terms)})" if terms else "")
              + f", {len(already_seen)} already seen, {len(kind_skipped)} "
              f"skipped by kind, {len(new)} new"
              + (f", {lists_deferred} deferred by max_lists" if lists_deferred else ""))
        if report["no_op"]:
            print("  nothing new — no lists fetched, no dockets run")
        for url in lists_parsed:
            print(f"  parsed {url}")
        for err in errors:
            print(f"  ERROR {err['url']}: {err['error']}")
        print(f"  new grants this run: {len(grants)} "
              f"{[g['docket_number'] for g in grants]}")
        if duplicates:
            print(f"  duplicates (already granted): {duplicates}")
        if unresolved:
            print(f"  unresolved: {len(unresolved)}")
    return records, report


# ---------------------------------------------------------------------------
# Grants repair: the Granted & Noted List as a second discovery source
# (the Orders sweep is single-source: a grant its parser misses never
# enters grants.json and nothing downstream ever looks for it. The
# repair below catches it — automatically, inside the docket run, with
# no review file. Only a grant the Orders parser itself confirms on a
# real Order List becomes a grant record.)
# ---------------------------------------------------------------------------

_GRANTED_DOCKET_RE = re.compile(r"\b(\d{1,2}-\d{1,5})\b")
_GRANTED_DATE_RE = re.compile(r"Granted:\s*(\d{1,2}/\d{1,2}/\d{2})")
_ARGUMENT_DATE_RE = re.compile(r"Argument Date:\s*(\d{1,2}/\d{1,2}/\d{2})")


def _parse_short_date(text):
    """M/D/YY -> date, or None."""
    if not text:
        return None
    try:
        month, day, year = (int(p) for p in text.split("/"))
    except ValueError:
        return None
    return date(2000 + year, month, day)


def parse_granted_noted_list(text):
    """Granted & Noted List text -> {docket: {case_name, granted,
    argument_date, dismissed}}.

    One entry per docket number in order of appearance. A
    consolidated pair (25-238 / 25-566) yields two entries; the
    shared Granted / Argument Date lines attach to both, since they
    sit in the text after the pair. The NOTE section's dismissed
    case is flagged dismissed and keeps its dates.

    This is the pipeline's copy of the diagnostic's parser
    (scotus_reconcile.py stays standalone; nothing in the pipeline
    imports it). The guards are load-bearing, each learned from a
    real run: the docket regex accepts 1–2 digit suffixes (26-12
    was missed outright); a lower-court number such as
    "(No. 22-70 only)" never parses as a docket; the case-name
    cleanup strips only the list's own prefix, never letters from
    the name (a char-class strip ate the first letter of HOFFMANN).
    """
    entries = {}
    matches = [m for m in _GRANTED_DOCKET_RE.finditer(text or "")
               # "(No. 22-70 only)" in a Court line is the lower-court
               # number, not a docket: skip a match preceded by "No. ".
               if (text or "")[max(0, m.start() - 4):m.start()] != "No. "]
    note_at = (text or "").find("NOTE:")
    for i, match in enumerate(matches):
        docket = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end]
        # The case name runs to the Court line; keep the first line(s).
        name = block.split("Court:")[0].strip()
        name = " ".join(name.split())
        # Strip only the list's own prefix: a closing paren, a lead
        # number, and the 3-letter case code (e.g. ") 1 CFX "). Never
        # strip letters from the case name itself: a char-class strip
        # here ate the first letter of HOFFMANN, SUNCOR, YOUNGE.
        name = re.sub(r"^[\d\)\| ]*(\d+ )?([CAQ][SFTMO][XYH] )?", "", name).strip(" )|")
        granted = _parse_short_date((_GRANTED_DATE_RE.search(block) or [None, None])[1])
        argument = _parse_short_date((_ARGUMENT_DATE_RE.search(block) or [None, None])[1])
        dismissed = "DISMISSED" in block.upper()
        # A later duplicate (the NOTE re-listing) must not clobber the
        # main entry's dates, but it does mark the dismissal.
        if docket in entries:
            if dismissed:
                entries[docket]["dismissed"] = True
            continue
        entries[docket] = {
            "case_name": name or None,
            "granted": granted.isoformat() if granted else None,
            "argument_date": argument.isoformat() if argument else None,
            "dismissed": dismissed or match.start() > note_at >= 0,
        }
    # Consolidated pair: the first docket's block holds only its name;
    # the shared Granted / Argument Date lines sit after the second
    # docket. A docket with neither date inherits both from the next
    # entry. A docket with a Granted line but no argument date is
    # genuinely unscheduled and inherits nothing.
    ordered = list(entries)
    for i, docket in enumerate(ordered[:-1]):
        entry = entries[docket]
        if entry["granted"] is None and entry["argument_date"] is None:
            nxt = entries[ordered[i + 1]]
            entry["granted"] = nxt["granted"]
            entry["argument_date"] = nxt["argument_date"]
    return entries


def repair_missing_grants(known_dockets, seen_urls=None, index_url=None,
                          terms=None, fetch_index_fn=None,
                          fetch_granted_fn=None, fetch_pdf_fn=None,
                          parse_list_fn=None, llm_call=None, verbose=True):
    """Second discovery source: repair grants the Orders sweep missed.

    The Granted & Noted List is the Court's own inventory. Any
    docket on it that is not in grants.json gets a targeted
    re-parse of the Orders document dated on its granted date (an
    Order List or a Miscellaneous Order — the Nov 6/13 conference
    grants live in Miscellaneous Orders, and the PDFs are "ORDER
    LIST: 610 U.S." with a CERTIORARI GRANTED section either way,
    so the parser reads both); only a grant
    the Orders parser confirms on a real Order List becomes a
    grant record. Nothing is ever built from the list alone — a
    bare list entry cannot build a case (build_case skips the
    cert_granted row without the Orders PDF URL), so the re-parse
    is what makes the repair self-verifying.

    - `known_dockets`: dockets already in grants.json (the
      datasource passes the fresh read after recording the sweep's
      grants) — never re-queued.
    - `seen_urls`: Order List URLs already in the index, so a
      re-parsed list that is already seen produces no new index
      record.
    - `index_url` / `terms`: the same index pages the sweep walks.
    - `fetch_index_fn` / `fetch_granted_fn` / `fetch_pdf_fn` /
      `parse_list_fn`: injectable for tests. The defaults fetch the
      real index page, fetch the Granted list PDF as text, and
      re-parse a list with create_orders_index.
    Returns (grants, records, report). `grants` is the confirmed
    grant records (the full _make_grant shape, reference_url the
    Orders list PDF) for the datasource to record into grants.json
    at discovery time. `records` is the index records for any
    re-parsed list not already seen (usually empty — the lists a
    repair re-parses were already swept). report is {list_url,
    list_dockets, missing, repaired, unconfirmed, errors}:
    list_dockets counts the live (non-dismissed) dockets on the
    list; missing is the Granted-list missing set in list order;
    repaired is every docket whose grant this pass confirmed (the
    missing ones, plus any other confirmed grant the re-parsed
    lists surfaced that was not already known); unconfirmed is
    [{docket, case_name, reason}] for missing dockets the re-parse
    could not confirm — they create nothing and are retried on the
    next run. A failed Granted-list fetch is an error in the
    report, never a raise: the second source must never block the
    primary path.
    """
    known_dockets = set(known_dockets or [])
    seen_urls = set(seen_urls or [])
    errors = []
    if fetch_granted_fn is None:
        def fetch_granted_fn():
            return orders_text_from_pdf(
                fetch_orders_pdf(GRANTED_NOTED_LIST_URL))
    try:
        list_text = fetch_granted_fn()
    except Exception as exc:  # noqa: BLE001 — R7: never block the sweep
        errors.append({"url": GRANTED_NOTED_LIST_URL,
                       "error": f"{type(exc).__name__}: {exc}"})
        report = {
            "list_url": GRANTED_NOTED_LIST_URL,
            "list_dockets": 0,
            "missing": [],
            "repaired": [],
            "unconfirmed": [],
            "errors": errors,
        }
        if verbose:
            print(f"grants repair: Granted list fetch failed: {errors[0]['error']}")
        return [], [], report
    listed = parse_granted_noted_list(list_text)
    live = {d: e for d, e in listed.items() if not e.get("dismissed")}
    missing = [d for d in live if d not in known_dockets]
    report = {
        "list_url": GRANTED_NOTED_LIST_URL,
        "list_dockets": len(live),
        "missing": list(missing),
        "repaired": [],
        "unconfirmed": [],
        "errors": errors,
    }
    if not listed:
        # A list that parses to zero dockets is a layout change, not
        # an empty inventory — fail loud in the report, never silent.
        errors.append({"url": GRANTED_NOTED_LIST_URL,
                       "error": "Granted list parsed to 0 dockets"})
        if verbose:
            print("grants repair: Granted list parsed to 0 dockets — layout changed?")
        return [], [], report
    if not missing:
        if verbose:
            print(f"grants repair: {len(live)} dockets on the Granted list, none missing")
        return [], [], report
    # Discover the Orders documents (same pages the sweep walks) to
    # find the document dated on each missing docket's granted date.
    base_url = index_url or ORDERS_INDEX_URL
    if terms:
        index_urls = [term_index_url(t, base_url=base_url) for t in terms]
    else:
        index_urls = [base_url]
    if fetch_index_fn is None:
        fetch_index_fn = fetch_index_html
    if fetch_pdf_fn is None:
        fetch_pdf_fn = fetch_orders_pdf
    if parse_list_fn is None:
        def parse_list_fn(url, llm_call=None):
            pdf_bytes = fetch_pdf_fn(url)
            return create_orders_index(
                pdf_bytes, orders_pdf_url=url, llm_call=llm_call, verbose=False)
    found, found_urls = [], set()
    for page_url in index_urls:
        try:
            html = fetch_index_fn(page_url)
        except Exception as exc:  # noqa: BLE001 — one bad page must not sink the repair
            errors.append({"url": page_url,
                           "error": f"{type(exc).__name__}: {exc}"})
            continue
        for entry in discover_orders_lists(html, base_url=page_url):
            if entry["url"] not in found_urls:
                found_urls.add(entry["url"])
                found.append(entry)
    # Match by date across kinds: the Nov 6/13 conference grants
    # live in Miscellaneous Orders, not Order Lists — the kind
    # label is the index page's, not the document's (the PDFs are
    # "ORDER LIST: 610 U.S." with a CERTIORARI GRANTED section
    # either way, and the parser reads both).
    by_date = {}
    for entry in found:
        by_date.setdefault(entry["date"], []).append(entry)
    grants, records = [], []
    collected = set(known_dockets)
    missing_set = set(missing)
    parsed_indexes = {}
    for docket in missing:
        entry = live[docket]
        granted = entry.get("granted")
        if not granted:
            report["unconfirmed"].append({
                "docket": docket, "case_name": entry.get("case_name"),
                "reason": "no granted date on the Granted list"})
            continue
        lists = by_date.get(granted, [])
        if not lists:
            report["unconfirmed"].append({
                "docket": docket, "case_name": entry.get("case_name"),
                "reason": f"no Orders document for granted date {granted}"})
            continue
        for lst in lists:
            if lst["url"] in parsed_indexes:
                index = parsed_indexes[lst["url"]]
            else:
                try:
                    index = parse_list_fn(lst["url"], llm_call=llm_call)
                except Exception as exc:  # noqa: BLE001 — per-item isolation
                    errors.append({"url": lst["url"],
                                   "error": f"{type(exc).__name__}: {exc}"})
                    continue
                parsed_indexes[lst["url"]] = index
                # Only Order Lists get an index record: the sweep
                # tracks that kind, and a Miscellaneous Order is
                # never in the index. (Once repaired the docket is
                # no longer missing, so the document is not re-parsed.)
                if lst["url"] not in seen_urls and lst["kind"] == "Order List":
                    new_here = [g["docket_number"]
                                for g in index.get("grants", [])
                                if g["docket_number"] not in collected]
                    records.append(list_index_record(lst, new_here))
            for g in index.get("grants", []):
                gd = g["docket_number"]
                if gd not in missing_set:
                    # A sibling grant in the same document: it is
                    # not on the Granted list (an earlier term's
                    # case, decided before this term). The repair
                    # only repairs dockets the list says are
                    # missing — it does not sweep up the document.
                    continue
                if gd in collected:
                    continue
                collected.add(gd)
                grants.append(g)
                report["repaired"].append(gd)
        if docket not in report["repaired"]:
            # Not in any re-parsed list's grants (or every re-parse
            # failed) — nothing is created; the next run retries.
            report["unconfirmed"].append({
                "docket": docket, "case_name": entry.get("case_name"),
                "reason": "not confirmed by Orders re-parse"})
    report["errors"] = errors
    if verbose:
        print(f"grants repair: {len(live)} dockets on the Granted list, "
              f"{len(missing)} missing, {len(report['repaired'])} repaired, "
              f"{len(report['unconfirmed'])} unconfirmed")
        for u in report["unconfirmed"]:
            print(f"  unconfirmed {u['docket']}: {u['reason']}")
        for err in errors:
            print(f"  ERROR {err['url']}: {err['error']}")
    return grants, records, report


# ---------------------------------------------------------------------------
# Sync + promotion: staging <-> data/
# (new for the mode; the standalone pipeline had no data/ copy)
# ---------------------------------------------------------------------------

def _case_slug(case_name):
    """The datasource's slug rule, so the promoted folder is named
    the same way _case_dir names it: lowercase, non-alphanumeric
    runs -> '-', fallback 'unknown-case'."""
    slug = re.sub(r"[^a-z0-9]+", "-", (case_name or "").lower()).strip("-")
    return slug or "unknown-case"


def _find_data_case_dir(base_dir, docket_number):
    """The existing data/ case folder for a docket, if any — the
    same match the datasource's _case_dir does (a folder whose
    name starts with '<docket>_'), or None."""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        return None
    for child in base_dir.iterdir():
        if child.is_dir() and child.name.startswith(f"{docket_number}_"):
            return child
    return None


def _rewrite_reference_prefix(event, old_prefix, new_prefix):
    """Rewrite one event's reference_path from the staging folder
    name to the data/ folder name (in place). Returns the event."""
    ref_path = event.get("reference_path")
    if ref_path and ref_path.startswith(old_prefix):
        event["reference_path"] = new_prefix + ref_path[len(old_prefix):]
    return event


def sync_staging_to_data(staging_root, base_dir, docket_number):
    """Merge a staging timeline into the data/ case.json, if one
    exists for the docket. Deduped by event_id; never touches
    case_name or arguments[]. The referenced PDFs are copied from
    staging docket/raw/ into the data/ case's docket/raw/ (skip if
    present) so the merged references resolve, and their
    reference_path prefixes are rewritten from the bare docket to
    the slugged folder name.

    A re-typed filing is retyped in place, not duplicated: the
    event id hashes the event type, so a filing the classifier
    newly types gets a new id while its date and reference URL
    stay the same. A staging event whose id is new but whose
    (date, reference_url) matches exactly one data/ event
    replaces that row (its old event type is reported as
    "retyped"), instead of being appended alongside it. Events
    with no reference URL never retype — (date, "") is not a
    stable identity — and an ambiguous key (two data/ rows share
    one date + URL) is left alone rather than guessed at.

    Returns {"case_dir", "n_merged", "merged", "n_retyped",
    "retyped", "copy_errors"} when a data/ case exists (n_merged
    and n_retyped 0 when nothing was new), or None when there is
    no staging case or no data/ case to merge into. The staging
    copy is never modified."""
    staging_root = Path(staging_root)
    base_dir = Path(base_dir)
    staging_case = staging_root / docket_number / "case.json"
    try:
        staging = json.loads(staging_case.read_text())
    except (ValueError, OSError):
        return None
    data_dir = _find_data_case_dir(base_dir, docket_number)
    if data_dir is None:
        return None
    data_case_path = data_dir / "case.json"
    try:
        data = json.loads(data_case_path.read_text())
    except (ValueError, OSError):
        return None

    existing_ids = {ev.get("event_id") for ev in data.get("timeline", [])
                    if isinstance(ev, dict)}
    # Stable-key index over the data/ timeline as it stands before
    # this sync: (date, reference_url) -> position. Only rows with
    # a reference URL are indexed; a key shared by two rows is
    # ambiguous and dropped from the index.
    by_stable_key = {}
    ambiguous_keys = set()
    for i, ev in enumerate(data.get("timeline", [])):
        if not isinstance(ev, dict) or not ev.get("reference_url"):
            continue
        key = (ev.get("date", ""), ev["reference_url"])
        if key in by_stable_key or key in ambiguous_keys:
            ambiguous_keys.add(key)
            by_stable_key.pop(key, None)
        else:
            by_stable_key[key] = i
    merged, retyped, copy_errors = [], [], []
    for ev in staging.get("timeline", []):
        if not isinstance(ev, dict) or ev.get("event_id") in existing_ids:
            continue
        ev = dict(ev)  # copy: never mutate the staging event
        ref_path = ev.get("reference_path")
        if ref_path:
            src = staging_root / ref_path
            _rewrite_reference_prefix(ev, f"{docket_number}/", f"{data_dir.name}/")
            dest = base_dir / ev["reference_path"]
            if src.exists() and not dest.exists():
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                except OSError as exc:
                    copy_errors.append(f"{ev['event_id']}: {exc}")
        # Retype in place when the filing is already in data/
        # under its old id: same date + reference URL, new type.
        # The key is consumed, so a second staging row sharing it
        # appends as a new event instead of retyping the same row
        # a second time.
        key = None
        if ev.get("reference_url"):
            key = (ev.get("date", ""), ev["reference_url"])
        idx = by_stable_key.pop(key, None) if key is not None else None
        if idx is not None:
            old = data["timeline"][idx]
            if not ev.get("reference_path") and old.get("reference_path"):
                # The refresh did not (re)download the reference;
                # keep the path the earlier sync already copied.
                ev["reference_path"] = old["reference_path"]
            retyped.append({
                "date": ev.get("date"), "old_event": old.get("event"),
                "event": ev.get("event"), "title": ev.get("title")})
            data["timeline"][idx] = ev
        else:
            merged.append(ev)
        existing_ids.add(ev.get("event_id"))
    if merged or retyped:
        data.setdefault("timeline", []).extend(merged)
        data["timeline"].sort(key=lambda e: (e.get("date", ""), e.get("event_id", "")))
        data_case_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {
        "case_dir": str(data_dir),
        "n_merged": len(merged),
        "merged": [
            {"date": ev.get("date"), "event": ev.get("event"),
             "title": ev.get("title")} for ev in merged],
        "n_retyped": len(retyped),
        "retyped": retyped,
        "copy_errors": copy_errors,
    }


def promote_staging_case(staging_root, base_dir, docket_number, case_name):
    """Copy a staging case into data/ (the promotion). The staging
    folder is copied as <docket>_<slug>/ (the slug from the
    argument's case_name, the same rule _case_dir uses) and the
    copied case.json's reference_path prefixes are rewritten from
    the bare docket to the slugged folder name. The staging copy
    stays — promotion is a copy, never a move, and nothing is
    ever deleted from staging.

    Returns the data/ case dir (a Path) when it copied, or None
    when there is no staging case or a data/ folder already exists
    for the docket."""
    staging_root = Path(staging_root)
    base_dir = Path(base_dir)
    staging_dir = staging_root / docket_number
    if not staging_dir.is_dir():
        return None
    if _find_data_case_dir(base_dir, docket_number) is not None:
        return None
    dest = base_dir / f"{docket_number}_{_case_slug(case_name)}"
    shutil.copytree(staging_dir, dest)
    case_path = dest / "case.json"
    try:
        case = json.loads(case_path.read_text())
    except (ValueError, OSError):
        return dest
    for ev in case.get("timeline", []):
        if isinstance(ev, dict):
            _rewrite_reference_prefix(ev, f"{docket_number}/", f"{dest.name}/")
    case_path.write_text(json.dumps(case, indent=2), encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# Self-check (no network): the four standalone modules' checks,
# consolidated, plus the mode's build/refresh/sync/promote checks.
# ---------------------------------------------------------------------------

_SAMPLE_HTML = """
<html><body>
<table><tr><td>Title:</td><td>Tamer Mahmoud, et al., Petitioners
v. Thomas W. Taylor, et al.</td></tr></table>
<h2>Proceedings and Orders</h2>
<table>
<tr><td>Sep 12 2024</td><td>Petition for a writ of certiorari filed. (Response due October 16, 2024)
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/325842/20240912175611643_Mahmoud%20v.%20Taylor%20Cert%20Petition%20FINAL.pdf">Petition</a>
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/325842/20240912175623063_Mahmoud%20Cert%20Appendix%20FINAL.pdf">Appendix</a>
</td></tr>
<tr><td>Oct 04 2024</td><td>Brief amici curiae of Advancing American Freedom, et al. filed.
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/327552/20241004112014094_AAF%20Amicus%20Brief.pdf">Main Document</a>
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/327552/20241004112049277_AAF%20Proof.pdf">Proof of Service</a>
</td></tr>
<tr><td>Oct 04 2024</td><td>DISTRIBUTED for Conference of 11/1/2024.</td></tr>
<tr><td>Oct 16 2024</td><td>Brief amicus curiae of America First Legal Foundation filed.
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/327552/20241016112014094_AFL_Amicus.pdf">Main Document</a>
</td></tr>
<tr><td>Dec 18 2024</td><td>Brief of respondents Thomas Taylor, et al. in opposition filed.
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/335502/20241218150621210_Brief_in_Opposition.pdf">Main Document</a>
</td></tr>
<tr><td>Dec 20 2024</td><td>Waiver of the 14-day waiting period for the distribution of the petition pursuant to Rule 15.5 filed by petitioners.
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/335502/20241220150621210_Waiver.pdf">Main Document</a>
</td></tr>
<tr><td>Jan 17 2025</td><td>Petition GRANTED.</td></tr>
<tr><td>Mar 03 2025</td><td>Joint appendix filed. (Statement of costs filed)
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/351193/20250303160341072_Joint_Appendix.pdf">Main Document</a>
</td></tr>
<tr><td>Apr 22 2025</td><td>Argued. For petitioners: Eric S. Baxter, Washington, D. C.</td></tr>
<tr><td>Jun 27 2025</td><td>Judgment REVERSED and case REMANDED. Alito, J., delivered the <a href="https://www.supremecourt.gov/opinions/24pdf/24-297_4f14.pdf">opinion</a> of the Court, in which Roberts, C. J., and Thomas, Gorsuch, Kavanaugh, and Barrett, JJ., joined.</td></tr>
<tr><td>Jul 29 2025</td><td>Judgment Issued.
<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/368253/20250729095049762_Judg.pdf">Main Document</a>
</td></tr>
</table></body></html>
"""


# Pre-redesign docket page (11-551, Salazar v. Ramah Navajo Chapter):
# single-digit days, all-caps JUDGMENT ISSUED, and no document links
# anywhere in the proceedings table.
_SAMPLE_OLD_HTML = """
<html><head><title>Docket for 11-551</title></head><body>
<table align=center border=0 cellspacing=0 cellpadding=2 width='100%'><TBody>
<tr>
<td>~~~Date~~~&nbsp;</td><td>~~~~~~~Proceedings&nbsp; and &nbsp;Orders~~~~~~~~~~~~~~~~~~~~~</td>
</tr>
<tr>
<td valign=top>Dec 9 2011</td>
<td valign=top>Brief of respondents Ramah Navajo Chapter, et al. in opposition filed. (Distributed)</td>
</tr>
<tr>
<td valign=top>Jan 6 2012</td>
<td valign=top>Petition GRANTED. </td>
</tr>
<tr>
<td valign=top>Jul 20 2012</td>
<td valign=top>JUDGMENT ISSUED.</td>
</tr>
</table></body></html>
"""

_SAMPLE_TEXT = """
(ORDER LIST: 604 U.S.)
FRIDAY, JANUARY 17, 2025
ORDER IN PENDING CASES
24-656 ) TIKTOK INC., ET AL. V. GARLAND, ATT'Y GEN.
(24A587))
24-657 ) FIREBAUGH, BRIAN, ET AL. V. GARLAND, ATT'Y GEN.
(24A588))
The applications for an injunction pending review are dismissed as moot.
CERTIORARI GRANTED
24-249 A. J. T. V. OSSEO AREA SCHOOLS, ET AL.
24-275 PARRISH, DONTE V. UNITED STATES
24-297 MAHMOUD, TAMER, ET AL. V. TAYLOR, THOMAS W., ET AL.
The petitions for writs of certiorari are granted.
24-320 SOTO, SIMON A. V. UNITED STATES
The petition for a writ of certiorari is granted limited to the following Question: Given the Federal Circuit's holding, does the statute provide a settlement mechanism?
24-5438 BOWE, MICHAEL V. UNITED STATES
The motion of petitioner for leave to proceed in forma pauperis and the petition for a writ of certiorari are granted.
24-999 SAMPLE, JOHN V. UNITED STATES
CERTIORARI DENIED
24-100 DENIED, DAN V. UNITED STATES
24-101 ALSO DENIED, ANN V. UNITED STATES
The petitions for writs of certiorari are denied.
"""

_SAMPLE_INDEX_HTML = """
<div><span>11/16/26 &nbsp;</span><span><a href='/orders/courtorders/111626zor_cb7d.pdf' target='_blank' >Order List</a></span></div>
<div><span>11/13/26 &nbsp;</span><span><a href='/orders/courtorders/111326zr_09m1.pdf' target='_blank' >Miscellaneous Order</a></span></div>
<div><span>11/09/26 &nbsp;</span><span><a href='/orders/courtorders/110926zor_ap6c.pdf' target='_blank' >Order List</a></span></div>
<div><span>11/02/26 &nbsp;</span><span><a href='/orders/courtorders/110226zor_3eb4.pdf' target='_blank' >Order List</a></span></div>
"""

# A fake OT 2025 index page (the term page at .../ordersofthecourt/25):
# two Order Lists and one Miscellaneous Order, most recent first.
_SAMPLE_INDEX_HTML_2025 = """
<div><span>06/29/26 &nbsp;</span><span><a href='/orders/courtorders/062926zor_ab12.pdf' target='_blank' >Order List</a></span></div>
<div><span>06/22/26 &nbsp;</span><span><a href='/orders/courtorders/062226zor_cd34.pdf' target='_blank' >Order List</a></span></div>
<div><span>06/22/26 &nbsp;</span><span><a href='/orders/courtorders/062226zr_ef56.pdf' target='_blank' >Miscellaneous Order</a></span></div>
"""


def self_check():
    """No-network checks: docket parse/classify/build, orders-list
    parse (text + a real fitz-built PDF), sweep discovery and
    seen/dedup semantics (including multi-term walks), the
    grants.json registry and the one-time port, and the mode's
    build/refresh/sync/promote."""
    import tempfile

    # --- 1. Docket parse / classify / build (adapter self_check) ---
    page_title, rows = parse_docket_html(_SAMPLE_HTML, "24-297")
    assert page_title and "Mahmoud" in page_title, page_title
    assert len(rows) == 11, f"expected 11 rows, got {len(rows)}"
    case, events, skipped = build_case("24-297", rows)
    assert case["case_name"] == "24-297", case["case_name"]
    by_event = {e["event"] for e in events}
    assert by_event == {
        "petition_filed", "amicus_brief", "joint_appendix_filed",
        "waiver_filed", "response_filed", "opinion_issued",
        "judgment_issued",
    }, by_event
    # Singular "Brief amicus curiae" (not just plural "amici") labels.
    assert sum(1 for e in events if e["event"] == "amicus_brief") == 2, events
    # Pre-grant respondent brief is the opposition, not a merits brief.
    resp = next(e for e in events if e["event"] == "response_filed")
    assert resp["date"] == "2024-12-18" and "in opposition" in resp["title"], resp
    assert next(e for e in events if e["event"] == "joint_appendix_filed")["date"] == "2025-03-03"
    assert next(e for e in events if e["event"] == "waiver_filed")["date"] == "2024-12-20"
    # Opinion title keeps the inline 'opinion'; petition title has no
    # trailing 'Petition' / 'Appendix' link labels.
    op = next(e for e in events if e["event"] == "opinion_issued")
    assert "delivered the opinion of the Court" in op["title"], op["title"]
    assert op["reference_url"].endswith("24-297_4f14.pdf"), op["reference_url"]
    assert op["documents"] == [], op["documents"]
    pet = next(e for e in events if e["event"] == "petition_filed")
    assert pet["title"].endswith("(Response due October 16, 2024)"), pet["title"]
    assert len(pet["documents"]) == 1, pet["documents"]  # Appendix only
    am = next(e for e in events if e["event"] == "amicus_brief")
    assert am["documents"] and "Proof" in am["documents"][0], am["documents"]
    # event_id is the agreed formula, deterministic.
    assert am["event_id"] == make_event_id(
        "24-297", "2024-10-04", "amicus_brief", am["reference_url"])
    # Cert grant + argument + DISTRIBUTED are skipped (no reference).
    assert len(skipped) == 3, skipped
    assert {s["event"] for s in skipped} == {
        None, "cert_granted", "oral_argument"}, skipped
    # Supplying the two missing references rescues them.
    case2, events2, skipped2 = build_case(
        "24-297", rows,
        orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
        transcript_urls={"2025-04-22": "https://www.supremecourt.gov/oral_arguments/argument_transcripts/2024/24-297_2035.pdf"},
    )
    assert {e["event"] for e in events2} >= {"cert_granted", "oral_argument"}, events2
    assert len(skipped2) == 1, skipped2  # DISTRIBUTED only

    # IFP combined grant/denial: the sentence starts with "Motion
    # to proceed in forma pauperis ..." so the Motion rule would
    # swallow it — the cert rule must come first and match the
    # combined form. Motion-extension grants (lowercase "granted",
    # no "certiorari") stay motions.
    assert classify_event(
        "Motion to proceed in forma pauperis and petition for a writ "
        "of certiorari GRANTED.") == "cert_granted"
    # case_name comes from the caller when known; without it, the
    # docket number is the placeholder.
    named, _, _ = build_case("24-297", rows,
                             case_name="MAHMOUD, TAMER, ET AL. V. TAYLOR, THOMAS W., ET AL.")
    assert named["case_name"].startswith("MAHMOUD"), named["case_name"]
    assert case["case_name"] == "24-297", case["case_name"]
    # Reply rule matches singular and plural petitioners, with the
    # grant-date split intact (26-12: singular, pre-grant).
    assert classify_event(
        "Reply of petitioner Association for Education Fairness filed.",
        date_iso="2026-09-10", grant_date="2026-10-19") == "reply_filed"
    assert classify_event(
        "Reply of petitioner Association for Education Fairness filed.",
        date_iso="2026-11-10", grant_date="2026-10-19") == "merits_brief_reply"
    assert classify_event(
        "Reply of petitioners filed.",
        date_iso="2026-09-10", grant_date="2026-10-19") == "reply_filed"
    assert classify_event(
        "Reply of applicant Donald J. Trump filed.",
        date_iso="2024-02-15", grant_date="2024-02-28") == "reply_filed"
    # Petitioner's merits brief, singular and plural.
    assert classify_event(
        "Brief of petitioner Association for Education Fairness filed."
        ) == "merits_brief_petitioner"
    assert classify_event(
        "Brief of petitioners Mahmoud, et al. filed."
        ) == "merits_brief_petitioner"
    assert classify_event(
        "Motion to proceed in forma pauperis and petition for a writ "
        "of certiorari DENIED.") == "cert_denied"
    assert classify_event(
        "Motion to extend the time to file a response is granted and "
        "the time is extended to and including May 27, 2026.") == "motion_filed"

    # --- 1b. LLM fallback (stubbed, no model) ---
    # The six from the Dec 6 refresh, now typed by the rules
    # (also pinned in scotus_classifier_corpus.py, the standalone
    # notebook checker — a rule edit is checked against every
    # phrasing seen so far before it is pasted).
    assert classify_event(
        "Brief of Corey Berry submitted.",
        date_iso="2026-12-04") == "brief_filed"
    assert classify_event(
        "Brief of Department of Justice, et al. submitted.",
        date_iso="2026-12-04") == "brief_filed"
    assert classify_event(
        "Brief for the Petitioners of U.S. Doge Service, et al. submitted.",
        date_iso="2026-12-04") == "merits_brief_petitioner"
    assert classify_event(
        "Amicus brief of Manhattan Institute submitted.",
        date_iso="2026-12-04") == "amicus_brief"
    assert classify_event(
        "Reply of RiseandShine Corporation, dba Rise Brewing submitted.",
        date_iso="2026-12-04") == "merits_brief_reply"
    assert classify_event(
        "Sur-reply of respondents City of University Heights, Ohio, "
        "et al. filed. (Distributed)",
        date_iso="2026-12-02") == "sur_reply_filed"

    # The fallback, end to end on a fake docket: the rules miss an
    # appellee's brief and a filing the model cannot tell; the stub
    # types the brief and proposes a rule for it.
    fake_rows = [
        ("Jan 17 2025", "Petition GRANTED.", None),
        ("Dec 04 2026", "Appellee's brief submitted.",
         "https://www.supremecourt.gov/DocketPDF/25/25-7026/appellee.pdf"),
        ("Dec 05 2026", "Something the docket has never said before.",
         "https://www.supremecourt.gov/DocketPDF/25/25-7026/odd.pdf"),
    ]
    fake_html = "<html><body><h2>Proceedings and Orders</h2><table>" + "".join(
        f"<tr><td>{d}</td><td>{t}"
        + (f'<a href="{u}">Main Document</a>' if u else "")
        + "</td></tr>"
        for d, t, u in fake_rows) + "</table></body></html>"

    def _fake_classify(prompt):
        assert "Appellee's brief" in prompt
        assert "Something the docket has never said before" in prompt
        return json.dumps({"rows": [
            {"title": "Appellee's brief submitted.",
             "reason": "A brief filed by a named party, not the petitioner or a respondent.",
             "event": "brief_filed",
             "proposed_rule": {"match": "contains",
                               "text": "Appellee's brief",
                               "case": "insensitive",
                               "event": "brief_filed"}},
            {"title": "Something the docket has never said before.",
             "reason": "No filing type is recognizable here.",
             "event": None, "proposed_rule": None},
        ]})

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res = build_docket_case(
            "25-7026", staging_root=root, html=fake_html, download=False,
            orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
            llm_call=_fake_classify)
        assert res["case_built"], res
        by_title = {e["title"]: e["event"] for e in res["events"]}
        assert by_title["Appellee's brief submitted."] == "brief_filed", res["events"]
        assert by_title["Something the docket has never said before."] is None
        assert res["unclassified"] == [
            "Something the docket has never said before."], res
        assert [t["title"] for t in res["llm_typed"]] == [
            "Appellee's brief submitted."], res
        assert res["proposed_rules"] and res["proposed_rules"][0]["event"] == "brief_filed"
        assert res["llm_failed"] == []
        # A second refresh re-runs the rules, carries the stored
        # type over, and only re-asks the model about the row still
        # stuck at None — never about the brief it already typed.
        asked = []

        def _record_calls(prompt):
            asked.append(prompt)
            return json.dumps({"rows": [
                {"title": "Something the docket has never said before.",
                 "reason": "Still cannot tell.", "event": None,
                 "proposed_rule": None}]})

        res2 = build_docket_case(
            "25-7026", staging_root=root, html=fake_html, download=False,
            orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
            llm_call=_record_calls)
        assert len(asked) == 1, asked
        assert "Appellee's brief" not in asked[0], asked
        assert "Something the docket has never said before" in asked[0]
        by_title2 = {e["title"]: e["event"] for e in res2["events"]}
        assert by_title2["Appellee's brief submitted."] == "brief_filed", res2["events"]
        assert res2["llm_typed"] == [] and res2["llm_failed"] == []
        assert res2["needs_rule"] == ["Appellee's brief submitted."], res2
        assert res2["new_events"] == [], res2  # carried type = same id

    # Re-typing can collide two entries on one id (same filing
    # re-typed to the same event as its twin); keep the first, move
    # the rest to skipped.
    dup_rows = [
        ("Dec 04 2026", "Brief amicus curiae of X filed.",
         "https://www.supremecourt.gov/DocketPDF/25/25-7026/same.pdf"),
        ("Dec 04 2026", "Appellee's brief submitted.",
         "https://www.supremecourt.gov/DocketPDF/25/25-7026/same.pdf"),
    ]
    dup_html = "<html><body><h2>Proceedings and Orders</h2><table>" + "".join(
        f"<tr><td>{d}</td><td>{t}"
        + f'<a href="{u}">Main Document</a></td></tr>'
        for d, t, u in dup_rows) + "</table></body></html>"

    def _fake_dup(prompt):
        return json.dumps({"rows": [
            {"title": "Appellee's brief submitted.",
             "reason": "Same filing as the amicus brief.",
             "event": "amicus_brief", "proposed_rule": None}]})

    with tempfile.TemporaryDirectory() as td:
        dup = build_docket_case(
            "25-7026", staging_root=Path(td), html=dup_html,
            download=False,
            orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
            llm_call=_fake_dup)
        assert len(dup["events"]) == 1, dup["events"]  # one brief kept
        assert [s["reason"] for s in dup["skipped"]] == [
            "duplicate_event_id"], dup["skipped"]

    # Chunking and prompt caps: 12 rows -> two calls (10 + 2), and a
    # 300-char title arrives truncated at LLM_MAX_TITLE_CHARS.
    seen_prompts = []

    def _fake_chunked(prompt):
        seen_prompts.append(prompt)
        rows = []
        for line in prompt.splitlines():
            if line.startswith("- "):
                rows.append({"title": line[2:].split(" ", 1)[1],
                             "reason": "cannot tell", "event": None,
                             "proposed_rule": None})
        return json.dumps({"rows": rows})

    long_title = "Brief of " + "X" * 300
    out = classify_unmatched_llm(
        _fake_chunked, "TEST V. TEST", "2025-01-17",
        [{"date": "2026-12-04", "title": long_title}] +
        [{"date": "2026-12-04", "title": f"Unmatched filing {i}."}
         for i in range(11)])
    assert len(seen_prompts) == 2, seen_prompts
    assert long_title not in seen_prompts[0]
    assert long_title[:LLM_MAX_TITLE_CHARS] in seen_prompts[0]
    assert out["typed"] == [] and out["failed"] == []

    # One repair retry: garbage first, valid JSON on the re-call.
    calls = {"n": 0}

    def _fake_garbage_then_json(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return "not json at all"
        return json.dumps({"rows": [
            {"title": "Appellee's brief submitted.",
             "reason": "A brief by a named party.",
             "event": "brief_filed", "proposed_rule": None}]})

    out = classify_unmatched_llm(
        _fake_garbage_then_json, "TEST V. TEST", "2025-01-17",
        [{"date": "2026-12-04", "title": "Appellee's brief submitted."}])
    assert calls["n"] == 2 and len(out["typed"]) == 1, out
    # A second bad reply fails the chunk, recorded, no raise.

    def _fake_always_garbage(prompt):
        return "still not json"

    out = classify_unmatched_llm(
        _fake_always_garbage, "TEST V. TEST", "2025-01-17",
        [{"date": "2026-12-04", "title": "Appellee's brief submitted."}])
    assert len(out["failed"]) == 1 and out["typed"] == [], out

    # Pre-redesign page (11-551 shape): single-digit days, all-caps
    # JUDGMENT ISSUED, no document links at all. The rows must parse
    # (the old \d{2} date rule dropped Dec 9 / Jan 6 / Feb 3 / Mar 7,
    # including the grant), the judgment must classify, and — since
    # there are no links — build_case must yield 0 events, not crash.
    old_title, old_rows = parse_docket_html(_SAMPLE_OLD_HTML, "11-551")
    assert len(old_rows) == 3, old_rows
    assert [r["date_iso"] for r in old_rows] == [
        "2011-12-09", "2012-01-06", "2012-07-20"], old_rows
    assert classify_event(old_rows[2]["title"]) == "judgment_issued"
    old_case, old_events, old_skipped = build_case("11-551", old_rows)
    assert old_events == [] and len(old_skipped) == 3, (old_events, old_skipped)

    # Fetch fallback: the current scheme fails, the old one serves.
    def _fake_fetch(url):
        if url.endswith("/11-551.htm"):
            return _SAMPLE_OLD_HTML
        raise ValueError(f"404: {url}")
    old_html, old_url = fetch_docket_html("11-551", get_url_fn=_fake_fetch)
    assert old_url.endswith("/11-551.htm") and "Proceedings" in old_html

    # --- 2. Orders-list parse (index self_check) ---
    grants, unresolved, diag = parse_orders_text(
        _SAMPLE_TEXT,
        orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf")
    assert diag["orders_date"] == "2025-01-17", diag
    assert [g["docket_number"] for g in grants] == [
        "24-249", "24-275", "24-297", "24-320", "24-5438"], grants
    assert all(g["reference_url"].endswith("011725zr_6537.pdf") for g in grants)
    assert all(g["case_name"] and " V. " in g["case_name"] for g in grants)
    soto = next(g for g in grants if g["docket_number"] == "24-320")
    assert soto["limited"] and soto["question"] and "settlement mechanism" in soto["question"], soto
    assert not any(g["limited"] for g in grants if g["docket_number"] != "24-320")
    bowe = next(g for g in grants if g["docket_number"] == "24-5438")
    assert bowe["in_forma_pauperis"], bowe
    assert not any(g["docket_number"] in ("24-100", "24-101", "24-656", "24-657")
                   for g in grants), grants
    assert [u["docket_number"] for u in unresolved] == ["24-999"], unresolved

    # LLM fallback wiring, with a stub llm_call (no model needed):
    # the unresolved entry is labelled granted and joins the grants.
    def _fake_llm(prompt):
        assert '"decisions"' in prompt and "24-999" in prompt
        return json.dumps({"decisions": [{
            "docket_number": "24-999",
            "reason": "The entry sits in the granted section with no denial language.",
            "decision": "granted",
            "limited": False,
            "question": None,
        }]})
    newly, still = _label_unresolved_with_llm(
        unresolved, _fake_llm,
        "https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
        "2025-01-17")
    assert [g["docket_number"] for g in newly] == ["24-999"] and still == []

    # fitz extraction (sort=True) on a real PDF built from the same
    # text: the sort=True path is load-bearing (the default
    # get_text() splits docket numbers onto their own line and
    # yields 0 grants), so it is checked here, not assumed.
    doc = fitz.open()
    page = doc.new_page()
    y = 40.0
    for line in _SAMPLE_TEXT.strip().splitlines():
        page.insert_text((40, y), line, fontsize=10)
        y += 14
    pdf_bytes = doc.tobytes()
    text = orders_text_from_pdf(pdf_bytes)
    g2, u2, d2 = parse_orders_text(
        text,
        orders_pdf_url="https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf")
    assert [g["docket_number"] for g in g2] == [
        "24-249", "24-275", "24-297", "24-320", "24-5438"], g2
    assert [x["docket_number"] for x in u2] == ["24-999"], u2
    assert d2["orders_date"] == "2025-01-17", d2

    # --- 3. Sweep (sweep self_check, adapted to the index) ---
    found = discover_orders_lists(_SAMPLE_INDEX_HTML)
    assert [(e["date"], e["kind"]) for e in found] == [
        ("2026-11-16", "Order List"),
        ("2026-11-13", "Miscellaneous Order"),
        ("2026-11-09", "Order List"),
        ("2026-11-02", "Order List"),
    ], found
    assert found[0]["url"].endswith("111626zor_cb7d.pdf")

    fake_grants = {
        "111626zor_cb7d.pdf": ["24-100"],
        "110926zor_ap6c.pdf": ["24-101", "24-100"],  # 24-100 is a duplicate
    }

    def _fake_parse(url, llm_call=None):
        if "110226zor" in url:
            raise RuntimeError("pdf unreadable")
        key = url.rsplit("/", 1)[-1]
        return {"grants": [
            {"docket_number": d, "case_name": f"CASE {d}",
             "reference_url": url, "orders_date": "2026-11-16",
             "limited": False, "question": None,
             "in_forma_pauperis": False}
            for d in fake_grants.get(key, [])],
            "unresolved": []}

    # The 11/09 list is already seen (its grants are known).
    seen_urls = {
        "https://www.supremecourt.gov/orders/courtorders/110926zor_ap6c.pdf"}
    seen_dockets = {"24-101", "24-100"}
    records, report = sweep_orders_index(
        seen_urls=seen_urls, seen_dockets=seen_dockets,
        fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        parse_list_fn=_fake_parse, verbose=False)
    assert report["lists_found"] == 4, report
    assert report["lists_skipped_kind"] == 1, report
    assert report["lists_skipped_seen"] == 1, report
    assert report["lists_parsed"] == [
        "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf"], report
    assert [g["docket_number"] for g in report["grants"]] == [], report  # 24-100 dup
    assert report["duplicates"] == ["24-100"], report
    assert len(report["errors"]) == 1 and "110226zor" in report["errors"][0]["url"], report
    assert not report["no_op"]
    # Only the parsed list's record is returned (no grant records —
    # its one grant was a duplicate). The failing list produces no
    # record, so it is new again next run.
    assert [r["id"] for r in records] == [
        "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf"], records
    assert records[0]["metadata"]["record_kind"] == "orders_list"
    records2, report2 = sweep_orders_index(
        seen_urls=seen_urls | {
            "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf"},
        seen_dockets=seen_dockets,
        fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        parse_list_fn=_fake_parse, verbose=False)
    assert report2["lists_new"] == [
        "https://www.supremecourt.gov/orders/courtorders/110226zor_3eb4.pdf"], report2
    assert report2["lists_parsed"] == [] and len(report2["errors"]) == 1

    # max_lists caps the run to the most recent new lists; the rest
    # stay unseen and are picked up next time.
    records3, report3 = sweep_orders_index(
        max_lists=1, fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        parse_list_fn=_fake_parse, verbose=False)
    assert len(report3["lists_parsed"]) == 1, report3
    assert report3["lists_deferred"] == 2, report3  # 11/09, 11/02 still unseen
    assert report3["lists_parsed"][0].endswith("111626zor_cb7d.pdf"), report3

    # A genuinely new grant: the list record is returned, no grant
    # record is — grants travel in report["grants"], not the index.
    records4, report4 = sweep_orders_index(
        seen_urls={
            "https://www.supremecourt.gov/orders/courtorders/110926zor_ap6c.pdf"},
        seen_dockets=set(),
        fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        parse_list_fn=_fake_parse, verbose=False)
    assert [g["docket_number"] for g in report4["grants"]] == ["24-100"], report4
    assert [r["id"] for r in records4] == [
        "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf"], records4
    assert all(r["metadata"]["record_kind"] == "orders_list"
               for r in records4), records4

    # --- 3b. Terms: term URL derivation + a multi-term walk ---
    assert term_index_url(2025) == ORDERS_INDEX_URL + "25"
    assert term_index_url("2025") == ORDERS_INDEX_URL + "25"
    assert term_index_url("25") == ORDERS_INDEX_URL + "25"
    assert term_index_url(None) == ORDERS_INDEX_URL
    assert term_index_url(2026, base_url="https://example.test/orders/") == \
        "https://example.test/orders/26"
    for bad_term in ("banana", "202", "", 20251):
        try:
            term_index_url(bad_term)
            raise AssertionError(f"bad term {bad_term!r} did not raise")
        except ValueError:
            pass

    def _fake_fetch_terms(url):
        if url.rstrip("/").endswith("/25"):
            return _SAMPLE_INDEX_HTML_2025
        return _SAMPLE_INDEX_HTML

    def _fake_parse_terms(url, llm_call=None):
        if "062926zor_ab12" in url:
            return {"grants": [{
                "docket_number": "24-200",
                "case_name": "CASE 24-200, PETITIONER V. RESPONDENT",
                "reference_url": url, "orders_date": "2026-06-29",
                "limited": False, "question": None,
                "in_forma_pauperis": False}], "unresolved": []}
        if "062226zor_cd34" in url:
            return {"grants": [{
                "docket_number": "24-201",
                "case_name": "CASE 24-201, PETITIONER V. RESPONDENT",
                "reference_url": url, "orders_date": "2026-06-22",
                "limited": False, "question": None,
                "in_forma_pauperis": False}], "unresolved": []}
        return _fake_parse(url, llm_call=llm_call)

    # Two-term walk: both pages' lists are found, grants from both
    # terms are returned, the 11/02 list still errors without
    # stopping the sweep, and the 24-100 duplicate is caught once.
    records_t, report_t = sweep_orders_index(
        terms=["2026", "2025"], seen_urls=set(), seen_dockets=set(),
        fetch_index_fn=_fake_fetch_terms,
        parse_list_fn=_fake_parse_terms, verbose=False)
    assert report_t["index_urls"] == [
        ORDERS_INDEX_URL + "26", ORDERS_INDEX_URL + "25"], report_t
    assert report_t["terms"] == ["2026", "2025"], report_t
    assert report_t["lists_found"] == 7, report_t  # 4 current + 3 OT 2025
    assert report_t["lists_skipped_kind"] == 2, report_t  # 2 Miscellaneous
    assert [g["docket_number"] for g in report_t["grants"]] == [
        "24-100", "24-101", "24-200", "24-201"], report_t
    assert report_t["duplicates"] == ["24-100"], report_t
    assert len(report_t["errors"]) == 1, report_t
    assert [u.rsplit("/", 1)[-1] for u in report_t["lists_parsed"]] == [
        "111626zor_cb7d.pdf", "110926zor_ap6c.pdf",
        "062926zor_ab12.pdf", "062226zor_cd34.pdf"], report_t
    assert len(records_t) == 4, records_t
    assert all(r["metadata"]["record_kind"] == "orders_list"
               for r in records_t), records_t
    # A term walked twice adds nothing (dedup by URL across pages).
    _, report_t2 = sweep_orders_index(
        terms=["2026", "2025", "2026"], seen_urls=set(), seen_dockets=set(),
        fetch_index_fn=_fake_fetch_terms,
        parse_list_fn=_fake_parse_terms, verbose=False)
    assert report_t2["lists_found"] == 7, report_t2
    assert [g["docket_number"] for g in report_t2["grants"]] == [
        "24-100", "24-101", "24-200", "24-201"], report_t2
    # max_lists caps the combined walk, most recent first.
    _, report_t3 = sweep_orders_index(
        terms=["2026", "2025"], max_lists=2,
        seen_urls=set(), seen_dockets=set(),
        fetch_index_fn=_fake_fetch_terms,
        parse_list_fn=_fake_parse_terms, verbose=False)
    assert [u.rsplit("/", 1)[-1] for u in report_t3["lists_parsed"]] == [
        "111626zor_cb7d.pdf", "110926zor_ap6c.pdf"], report_t3
    assert report_t3["lists_deferred"] == 3, report_t3  # 11/02, 06/29, 06/22
    # OT 2025 alone: only its page is fetched, only its grants found.
    fetched_25 = []

    def _fake_fetch_25(url):
        fetched_25.append(url)
        return _fake_fetch_terms(url)

    _, report_t4 = sweep_orders_index(
        terms=["2025"], seen_urls=set(), seen_dockets=set(),
        fetch_index_fn=_fake_fetch_25,
        parse_list_fn=_fake_parse_terms, verbose=False)
    assert fetched_25 == [ORDERS_INDEX_URL + "25"], fetched_25
    assert report_t4["lists_found"] == 3, report_t4
    assert [g["docket_number"] for g in report_t4["grants"]] == [
        "24-200", "24-201"], report_t4
    assert report_t4["index_urls"] == [ORDERS_INDEX_URL + "25"], report_t4
    # terms=None is the same call as no terms at all.
    _, report_t5 = sweep_orders_index(
        terms=None,
        seen_urls={
            "https://www.supremecourt.gov/orders/courtorders/110926zor_ap6c.pdf"},
        seen_dockets=set(),
        fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        parse_list_fn=_fake_parse, verbose=False)
    assert report_t5["lists_parsed"] == report4["lists_parsed"], report_t5
    assert [g["docket_number"] for g in report_t5["grants"]] == [
        g["docket_number"] for g in report4["grants"]], report_t5
    assert report_t5["terms"] is None and report_t5["index_urls"] == [
        ORDERS_INDEX_URL], report_t5
    # A failed term page is recorded and the walk continues; a
    # total failure still raises, as the single-page sweep did.
    def _fake_fetch_one_bad(url):
        if url.rstrip("/").endswith("/25"):
            raise RuntimeError("OT 2025 page fetch failed")
        return _SAMPLE_INDEX_HTML

    _, report_t6 = sweep_orders_index(
        terms=["2026", "2025"], seen_urls=set(), seen_dockets=set(),
        fetch_index_fn=_fake_fetch_one_bad,
        parse_list_fn=_fake_parse_terms, verbose=False)
    page_errors = [e for e in report_t6["errors"]
                   if e["url"].endswith("/25")]
    assert len(page_errors) == 1, report_t6  # the bad term page
    assert "24-100" in [g["docket_number"] for g in report_t6["grants"]], report_t6
    try:
        sweep_orders_index(
            terms=["2026", "2025"], fetch_index_fn=lambda url: (_ for _ in ()).throw(
                RuntimeError("all index pages down")),
            parse_list_fn=_fake_parse_terms, verbose=False)
        raise AssertionError("total index failure did not raise")
    except RuntimeError:
        pass

    # Grant registry (grants.json) + task shapes (the datasource's
    # fetch/apply contract).
    with tempfile.TemporaryDirectory() as tmp:
        staging_g = Path(tmp) / "staging"
        # A missing file reads as empty, never an error.
        assert read_grants(staging_g) == {}
        assert read_grants(staging_g / "nope") == {}
        grant_g = {
            "docket_number": "24-297",
            "case_name": "MAHMOUD, TAMER, ET AL. V. TAYLOR, THOMAS W., ET AL.",
            "limited": False, "question": None, "in_forma_pauperis": False,
            "reference_url": "https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
            "orders_date": "2025-01-17",
            "span": "24-297 MAHMOUD, TAMER, ET AL. V. TAYLOR, THOMAS W., ET AL.\n"
                    "The petition for a writ of certiorari is granted.",
        }
        record_grant(staging_g, grant_g)
        grants_g = read_grants(staging_g)
        assert set(grants_g) == {"24-297"}, grants_g
        assert grants_g["24-297"]["span"].startswith("24-297"), grants_g
        # An upsert from task metadata (no span) never clobbers it.
        record_grant(staging_g, {
            "docket_number": "24-297", "case_name": grant_g["case_name"],
            "reference_url": grant_g["reference_url"], "limited": False,
            "question": None, "in_forma_pauperis": False,
            "orders_date": "2025-01-17"})
        assert read_grants(staging_g)["24-297"]["span"] == grant_g["span"]
        # The task takes a grant dict, not an index record.
        task = make_docket_task(grant_g, "pending")
        assert task["id"] == "24-297" and task["status"] == "pending"
        assert task["metadata"]["facet"] == "docket"
        assert task["metadata"]["source"] == "docket"
        assert task["metadata"]["case_name"].startswith("MAHMOUD")
        assert task["metadata"]["source_url"].endswith("011725zr_6537.pdf")
        # One-time port: index grant records + no grants.json ->
        # grants.json created (span unrecoverable, None); with
        # grants.json present the port is a no-op.
        staging_p = Path(tmp) / "staging-port"
        ported = port_index_grants([{
            "id": "docket_24-297", "source": "docket",
            "source_url": grant_g["reference_url"],
            "metadata": {"source": "docket", "record_kind": "grant",
                         "docket_number": "24-297",
                         "case_name": grant_g["case_name"],
                         "reference_url": grant_g["reference_url"],
                         "limited": False, "question": None,
                         "in_forma_pauperis": False,
                         "orders_date": "2025-01-17"},
        }, {
            "id": "https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
            "source": "docket",
            "metadata": {"source": "docket", "record_kind": "orders_list",
                         "n_grants": 1},
        }], staging_p)
        assert set(ported) == {"24-297"}, ported
        assert read_grants(staging_p)["24-297"]["span"] is None
        assert read_grants(staging_p)["24-297"]["case_name"].startswith("MAHMOUD")
        assert port_index_grants([{"metadata": {"record_kind": "grant",
                                                "docket_number": "24-999"}}],
                                 staging_p) == {}
        assert set(read_grants(staging_p)) == {"24-297"}

    # --- 4. Mode: build / refresh / failed refresh / close / sync / promote ---
    grant = {
        "docket_number": "24-297",
        "case_name": "MAHMOUD, TAMER, ET AL. V. TAYLOR, THOMAS W., ET AL.",
        "limited": False, "question": None, "in_forma_pauperis": False,
        "reference_url": "https://www.supremecourt.gov/orders/courtorders/011725zr_6537.pdf",
        "orders_date": "2025-01-17",
    }

    def _fake_download(url, dest_dir, filename=None):
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / (filename or _filename_from_url(url))
        if dest_path.exists():
            return dest_path
        dest_path.write_bytes(b"%PDF-1.4 fake\n")
        return dest_path

    # The open sample: the full sample minus the judgment row.
    _judgment_row = (
        '<tr><td>Jul 29 2025</td><td>Judgment Issued.\n'
        '<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/368253/20250729095049762_Judg.pdf">Main Document</a>\n'
        '</td></tr>\n'
    )
    assert _judgment_row in _SAMPLE_HTML, "judgment row shape changed"
    html_open = _SAMPLE_HTML.replace(_judgment_row, "")
    # A new filing appears on the page from the second fetch on.
    _extra_row = (
        '<tr><td>Apr 02 2025</td><td>Brief of respondents Thomas W. Taylor, et al. filed.\n'
        '<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/360000/20250402120000000_Resp_Brief.pdf">Main Document</a>\n'
        '</td></tr>\n'
    )
    html_open_v2 = html_open.replace("<tr><td>Jun 27 2025</td>", _extra_row + "<tr><td>Jun 27 2025</td>")
    assert _extra_row in html_open_v2, "extra row insert failed"

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "staging"
        base = Path(tmp) / "data"
        base.mkdir()

        # Build: the cert reference downloads, the name inherits.
        r1 = build_docket_case("24-297", grant=grant, staging_root=staging,
                               html=html_open, download_fn=_fake_download,
                               verbose=False)
        assert r1["is_build"] and r1["case_built"], r1
        assert r1["case_name"] == grant["case_name"], r1
        assert docket_case_state(staging, "24-297") == "open"
        cert = next(e for e in r1["events"] if e["event"] == "cert_granted")
        assert cert["reference_path"] == "24-297/docket/raw/011725zr_6537.pdf", cert
        assert (staging / "24-297" / "docket" / "raw" / "011725zr_6537.pdf").exists()
        assert r1["n_new_events"] == 0 and r1["new_events"] == []
        # Filings: the amicus brief's Main Document and its Proof
        # of Service download under event-prefixed names.
        aaf = next(e for e in r1["events"]
                   if e["event"] == "amicus_brief" and e["date"] == "2024-10-04")
        assert aaf["reference_path"] == \
            f"24-297/docket/raw/{aaf['event_id']}_20241004112014094_AAF Amicus Brief.pdf", aaf
        assert (staging / "24-297" / "docket" / "raw" /
                f"{aaf['event_id']}_20241004112014094_AAF Amicus Brief.pdf").exists()
        assert (staging / "24-297" / "docket" / "raw" /
                f"{aaf['event_id']}_20241004112049277_AAF Proof.pdf").exists()
        assert len(r1["documents_downloaded"]) == 4, r1

        # Refresh: the new filing is exactly one new event.
        r2 = build_docket_case("24-297", grant=grant, staging_root=staging,
                               html=html_open_v2, download_fn=_fake_download,
                               verbose=False)
        assert not r2["is_build"] and r2["case_built"], r2
        assert r2["n_new_events"] == 1, r2
        assert r2["new_events"][0]["event"] == "merits_brief_respondent", r2
        assert docket_case_state(staging, "24-297") == "open"
        # The new brief's filing downloads under its own prefixed
        # name, and the refresh still lists the earlier filings
        # (skip-if-exists) in documents_downloaded.
        brief = next(e for e in r2["events"]
                     if e["event"] == "merits_brief_respondent")
        assert brief["reference_path"] == \
            f"24-297/docket/raw/{brief['event_id']}_20250402120000000_Resp_Brief.pdf", brief
        assert (staging / "24-297" / "docket" / "raw" /
                f"{brief['event_id']}_20250402120000000_Resp_Brief.pdf").exists()
        assert str(staging / "24-297" / "docket" / "raw" /
                   f"{brief['event_id']}_20250402120000000_Resp_Brief.pdf") \
            in r2["documents_downloaded"], r2
        assert len(r2["documents_downloaded"]) == 5, r2

        # Filings, per-item isolation: one row whose Main Document
        # and Appendix share a basename, plus a link whose
        # download fails. The Main Document still downloads, the
        # duplicate and the failure are both recorded on the event,
        # and the build succeeds.
        _dup_row = (
            '<tr><td>Mar 10 2025</td><td>Amicus brief of Example Institute submitted.\n'
            '<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/350000/Amicus.pdf">Main Document</a>\n'
            '<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/350001/Amicus.pdf">Appendix</a>\n'
            '<a href="https://www.supremecourt.gov/DocketPDF/24/24-297/350002/FAIL_Brief.pdf">Supplement</a>\n'
            '</td></tr>\n'
        )

        def _flaky_download(url, dest_dir, filename=None):
            if "FAIL" in url:
                return None
            return _fake_download(url, dest_dir, filename=filename)

        html_dup = html_open.replace("<tr><td>Jun 27 2025</td>",
                                     _dup_row + "<tr><td>Jun 27 2025</td>")
        assert _dup_row in html_dup, "dup row insert failed"
        with tempfile.TemporaryDirectory() as tmp2:
            staging2 = Path(tmp2) / "staging"
            r_dup = build_docket_case("24-297", grant=grant, staging_root=staging2,
                                      html=html_dup, download_fn=_flaky_download,
                                      verbose=False)
            dup_ev = next(e for e in r_dup["events"]
                          if "Example Institute" in e["title"])
            assert dup_ev["event"] == "amicus_brief", dup_ev
            assert dup_ev["reference_path"] == \
                f"24-297/docket/raw/{dup_ev['event_id']}_Amicus.pdf", dup_ev
            assert (staging2 / "24-297" / "docket" / "raw" /
                    f"{dup_ev['event_id']}_Amicus.pdf").exists()
            assert str(staging2 / "24-297" / "docket" / "raw" /
                       f"{dup_ev['event_id']}_Amicus.pdf") \
                in r_dup["documents_downloaded"], r_dup
            assert any("duplicate filename" in e
                       for e in dup_ev.get("document_errors", [])), dup_ev
            assert any("FAIL_Brief.pdf" in e
                       for e in dup_ev.get("document_errors", [])), dup_ev

        # Failed refresh: the fetch raises, the old file survives.
        def _failing_fetch(url):
            raise RuntimeError("docket page fetch failed")
        try:
            build_docket_case("24-297", grant=grant, staging_root=staging,
                              html=None, get_url_fn=_failing_fetch,
                              download_fn=_fake_download, verbose=False)
            raise AssertionError("failed refresh did not raise")
        except RuntimeError:
            pass
        kept = json.loads((staging / "24-297" / "case.json").read_text())
        assert len(kept["timeline"]) == len(r2["events"]), kept
        assert {e["event_id"] for e in kept["timeline"]} == \
            {e["event_id"] for e in r2["events"]}, kept

        # The judgment lands: the case closes.
        r3 = build_docket_case("24-297", grant=grant, staging_root=staging,
                               html=_SAMPLE_HTML, download_fn=_fake_download,
                               verbose=False)
        assert docket_case_state(staging, "24-297") == "closed"

        # Sync: a data/ case already exists (from the argument side,
        # with the old-shape oral_argument entry and the short name).
        # The staging timeline merges in, deduped; the name and the
        # arguments are untouched; the cert PDF is copied.
        data_dir = base / "24-297_mahmoud-v-taylor"
        data_dir.mkdir(parents=True)
        (data_dir / "docket" / "raw").mkdir(parents=True)
        data_case = {
            "docket_number": "24-297",
            "case_name": "Mahmoud v. Taylor",
            "arguments": [{"argument_id": "24-297_2025-04-22",
                           "date_argued": "2025-04-22"}],
            "timeline": [{"date": "2025-04-22", "event": "oral_argument",
                          "source_url": "https://www.supremecourt.gov/oral_arguments/argument_transcripts/2024/24-297_2035.pdf"}],
        }
        (data_dir / "case.json").write_text(json.dumps(data_case, indent=2))
        sync = sync_staging_to_data(staging, base, "24-297")
        assert sync is not None and sync["n_merged"] == len(r3["events"]), sync
        assert sync["copy_errors"] == [], sync
        merged = json.loads((data_dir / "case.json").read_text())
        assert merged["case_name"] == "Mahmoud v. Taylor", merged
        assert merged["arguments"] == data_case["arguments"], merged
        assert len(merged["timeline"]) == 1 + len(r3["events"]), merged
        cert_merged = next(e for e in merged["timeline"]
                           if e.get("event") == "cert_granted")
        assert cert_merged["reference_path"] == \
            "24-297_mahmoud-v-taylor/docket/raw/011725zr_6537.pdf", cert_merged
        assert (data_dir / "docket" / "raw" / "011725zr_6537.pdf").exists()
        # A second sync is a no-op (dedup by event_id).
        sync2 = sync_staging_to_data(staging, base, "24-297")
        assert sync2 is not None and sync2["n_merged"] == 0, sync2
        assert sync2["n_retyped"] == 0, sync2
        # Retype: a staging filing re-classified after it was
        # synced is retyped in place, not appended alongside the
        # old row — the timeline length is unchanged.
        staging_case_path = staging / "24-297" / "case.json"
        staging_case = json.loads(staging_case_path.read_text())
        target = next(e for e in staging_case["timeline"]
                      if e.get("reference_url")
                      and e.get("event") not in (None, "cert_granted"))
        old_event = target["event"]
        target["event"] = "sur_reply_filed"
        target["event_id"] = make_event_id(
            "24-297", target["date"], "sur_reply_filed",
            target["reference_url"])
        staging_case_path.write_text(json.dumps(staging_case, indent=2))
        sync3 = sync_staging_to_data(staging, base, "24-297")
        assert sync3 is not None and sync3["n_merged"] == 0, sync3
        assert sync3["n_retyped"] == 1, sync3
        assert sync3["retyped"][0]["old_event"] == old_event, sync3
        assert sync3["retyped"][0]["event"] == "sur_reply_filed", sync3
        after = json.loads((data_dir / "case.json").read_text())
        assert len(after["timeline"]) == len(merged["timeline"]), after
        assert next(e for e in after["timeline"]
                    if e["event_id"] == target["event_id"])["event"] \
            == "sur_reply_filed", after
        # And a further sync is a no-op again.
        sync4 = sync_staging_to_data(staging, base, "24-297")
        assert sync4["n_merged"] == 0 and sync4["n_retyped"] == 0, sync4
        # No data/ case -> None; no staging case -> None.
        assert sync_staging_to_data(staging, base, "24-999") is None
        assert sync_staging_to_data(Path(tmp) / "empty-staging", base, "24-297") is None

        # Promote: a fresh staging case copies into data/ as
        # <docket>_<slug>/, the staging copy stays, and the copied
        # case.json's reference paths are rewritten.
        staging2 = Path(tmp) / "staging2"
        base2 = Path(tmp) / "data2"
        base2.mkdir()
        build_docket_case("24-297", grant=grant, staging_root=staging2,
                          html=html_open, download_fn=_fake_download,
                          verbose=False)
        dest = promote_staging_case(staging2, base2, "24-297", "Mahmoud v. Taylor")
        assert dest == base2 / "24-297_mahmoud-v-taylor", dest
        assert (staging2 / "24-297" / "case.json").exists(), "staging must stay"
        promoted = json.loads((dest / "case.json").read_text())
        cert_p = next(e for e in promoted["timeline"]
                      if e.get("event") == "cert_granted")
        assert cert_p["reference_path"] == \
            "24-297_mahmoud-v-taylor/docket/raw/011725zr_6537.pdf", cert_p
        assert (dest / "docket" / "raw" / "011725zr_6537.pdf").exists()
        # A second promote is a no-op (a data/ folder already exists).
        assert promote_staging_case(staging2, base2, "24-297", "Mahmoud v. Taylor") is None
        # No staging case -> None.
        assert promote_staging_case(Path(tmp) / "empty-staging", base2, "24-999", "X") is None

    # --- 4. Grants repair: Granted & Noted List as second source ---
    _SAMPLE_GRANTED_TEXT = (
        "25-238) KHAYA V. COOK COUNTY\n25-566) GRANT V. HIGGINS\n"
        "Court: USCA-7 Granted: 11/02/26 Argument Date: 12/2/26\n"
        "25-944 ROBINHOOD MARKETS, INC. V. SODHA\n"
        "Court: USCA-9 (No. 22-70 only) Granted: 11/09/26\n"
        "26-12) HOFFMANN V. TEST\n"
        "Court: USCA-5 Granted: 11/16/26\n"
        "25-999) EXAMPLE V. TEST\n"
        "Court: USCA-9 Granted: 11/13/26\n"
        "NOTE:\n25-886 GENALO V. BLACK\n"
        "Court: USCA-2 Granted: 6/15/26 Argument Date: 10/13/26 "
        "Order: 9/11/26 Result: CASE DISMISSED - Rule 46\n"
    )
    # The parser itself: consolidated pair shares its dates, the
    # 2-digit docket parses, the lower-court number never becomes a
    # docket, the name keeps its first letter, the NOTE case is dismissed.
    listed = parse_granted_noted_list(_SAMPLE_GRANTED_TEXT)
    assert set(listed) == {"25-238", "25-566", "25-944", "26-12", "25-999", "25-886"}, listed
    assert listed["25-238"]["granted"] == "2026-11-02", listed["25-238"]
    assert listed["25-566"]["argument_date"] == "2026-12-02", listed["25-566"]
    assert listed["26-12"]["case_name"] == "HOFFMANN V. TEST", listed["26-12"]
    assert listed["25-999"]["granted"] == "2026-11-13", listed["25-999"]
    assert listed["25-886"]["dismissed"] is True

    def _repair_parse(url, llm_call=None):
        parsed_urls.append(url)
        if "110226zor" in url:
            return {"grants": [{
                "docket_number": "25-566", "case_name": "GRANT V. HIGGINS",
                "reference_url": url, "orders_date": "2026-11-02",
                "limited": False, "question": None,
                "in_forma_pauperis": False, "span": "25-566 ..."}],
                "unresolved": []}
        if "110926zor" in url:
            return {"grants": [{
                "docket_number": "25-944",
                "case_name": "ROBINHOOD MARKETS, INC. V. SODHA",
                "reference_url": url, "orders_date": "2026-11-09",
                "limited": False, "question": None,
                "in_forma_pauperis": False, "span": "25-944 ..."}],
                "unresolved": []}
        if "111626zor" in url:
            return {"grants": [], "unresolved": []}  # 26-12 not confirmed
        if "111326zr" in url:
            # The 11/13 document is a Miscellaneous Order, not an
            # Order List — the repair must still re-parse it.
            return {"grants": [{
                "docket_number": "25-999", "case_name": "EXAMPLE V. TEST",
                "reference_url": url, "orders_date": "2026-11-13",
                "limited": False, "question": None,
                "in_forma_pauperis": False, "span": "25-999 ..."}],
                "unresolved": []}
        raise AssertionError(f"unexpected re-parse {url}")

    # A confirmed missing docket becomes a full grant record; an
    # unconfirmed one creates nothing; the dismissed case is never
    # missing; the already-known docket is never re-queued; only
    # Order Lists are re-parsed (never the Miscellaneous Order).
    parsed_urls = []
    grants_a, records_a, report_a = repair_missing_grants(
        known_dockets={"25-238"},
        seen_urls={
            "https://www.supremecourt.gov/orders/courtorders/110926zor_ap6c.pdf",
            "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf"},
        fetch_index_fn=lambda url: _SAMPLE_INDEX_HTML,
        fetch_granted_fn=lambda: _SAMPLE_GRANTED_TEXT,
        parse_list_fn=_repair_parse, verbose=False)
    assert [g["docket_number"] for g in grants_a] == ["25-566", "25-944", "25-999"], grants_a
    assert grants_a[0]["reference_url"].endswith("110226zor_3eb4.pdf"), grants_a[0]
    assert grants_a[0]["orders_date"] == "2026-11-02", grants_a[0]
    assert report_a["list_dockets"] == 5, report_a
    assert report_a["missing"] == ["25-566", "25-944", "26-12", "25-999"], report_a
    assert report_a["repaired"] == ["25-566", "25-944", "25-999"], report_a
    assert [u["docket"] for u in report_a["unconfirmed"]] == ["26-12"], report_a
    assert report_a["errors"] == [], report_a
    assert parsed_urls == [
        "https://www.supremecourt.gov/orders/courtorders/110226zor_3eb4.pdf",
        "https://www.supremecourt.gov/orders/courtorders/110926zor_ap6c.pdf",
        "https://www.supremecourt.gov/orders/courtorders/111626zor_cb7d.pdf",
        "https://www.supremecourt.gov/orders/courtorders/111326zr_09m1.pdf"], parsed_urls
    # The 11/02 list was the only re-parsed list not already seen,
    # so it is the only new index record — the 11/13 Miscellaneous
    # Order gets none (the sweep does not track that kind).
    assert [r["id"] for r in records_a] == [
        "https://www.supremecourt.gov/orders/courtorders/110226zor_3eb4.pdf"], records_a
    assert records_a[0]["metadata"]["grants"] == ["25-566"], records_a[0]

    # Nothing missing: no index fetch, no re-parse at all.
    index_calls_b, parsed_b = [], []

    def _fetch_b(url):
        index_calls_b.append(url)
        return _SAMPLE_INDEX_HTML

    def _parse_b(url, llm_call=None):
        parsed_b.append(url)
        return {"grants": [], "unresolved": []}

    grants_b, records_b, report_b = repair_missing_grants(
        known_dockets={"25-238", "25-566", "25-944", "26-12", "25-999"},
        fetch_index_fn=_fetch_b,
        fetch_granted_fn=lambda: _SAMPLE_GRANTED_TEXT,
        parse_list_fn=_parse_b, verbose=False)
    assert grants_b == [] and records_b == [] and report_b["missing"] == [], report_b
    assert index_calls_b == [] and parsed_b == []

    # A failed Granted-list fetch does not stop the run.
    def _boom():
        raise RuntimeError("list gone")

    grants_c, records_c, report_c = repair_missing_grants(
        known_dockets=set(), fetch_granted_fn=_boom, verbose=False)
    assert grants_c == [] and records_c == [], report_c
    assert len(report_c["errors"]) == 1, report_c
    assert "list gone" in report_c["errors"][0]["error"], report_c
    assert report_c["errors"][0]["url"] == GRANTED_NOTED_LIST_URL, report_c

    # A list that parses to zero dockets is a layout change, not an
    # empty inventory — it errors loud in the report.
    grants_d, records_d, report_d = repair_missing_grants(
        known_dockets=set(),
        fetch_granted_fn=lambda: "no dockets here\n", verbose=False)
    assert grants_d == [] and records_d == [], report_d
    assert "0 dockets" in report_d["errors"][0]["error"], report_d

    print("self_check: PASS (docket parse/classify/build, 11 rows, 8 events; "
          "orders-list parse, 5 grants + LLM fallback + fitz PDF extraction; "
          "sweep discovery/seen/dedup/max_lists + multi-term walks; "
          "grants.json registry + port + task shapes; "
          "grants repair (parser guards, confirm/unconfirm/known/fetch-fail/zero-parse); "
          "mode build/refresh/failed-refresh/close/sync/promote)")
    return True
