# file_ops/src/file_ops/utils.py

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from enum import Enum
from typing import Any, Iterable, Union
import unicodedata
import re
import json
import hashlib
import html

# Optional dependencies
try:
    import yaml
except ImportError:
    yaml = None

try:
    from pydantic import BaseModel
except ImportError:
    BaseModel = None

from datetime import datetime

_DATE_FORMATS = ("%b %d, %Y", "%Y-%m-%d")

def str_id(str_base: str) -> str:
    h = hashlib.sha256(str_base.encode("utf-8")).hexdigest()
    return h[:16]   


def _parse_date(value, record_id, field):
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
    raise ValueError(
        f"Log record {record_id!r}: field '{field}' is not a recognized date: {value!r} "
        "(expected 'Jan 28, 2026' or '2025-03-04')"
    )


def _metadata_value(rec, field):
    meta = rec.get("metadata")
    if isinstance(meta, dict) and field in meta:
        return meta[field]
    if field in rec:
        return rec[field]

    return None


def get_records(records, key, value):
    
    matches = [r for r in records if r.get(key) == value]

    return matches


def get_record(records, key, value):

    return next((item for item in records if item.get(key) == value), None)


# ------------------------------------------------------------
# PATH HELPERS
# ------------------------------------------------------------

def ensure_path(path: Union[str, Path]) -> Path:
    """
    Normalize a string or Path into a resolved Path.
    """
    return Path(path).expanduser().resolve()


def is_hidden(path: Union[str, Path]) -> bool:
    """
    Unix-style hidden file check.
    """
    p = Path(path)
    return p.name.startswith(".")


def is_json_file(path: Union[str, Path]) -> bool:
    return Path(path).suffix.lower() == ".json"


def is_jsonl_file(path: Union[str, Path]) -> bool:
    return Path(path).suffix.lower() == ".jsonl"


def is_yaml_file(path: Union[str, Path]) -> bool:
    return Path(path).suffix.lower() in {".yaml", ".yml"}


# ------------------------------------------------------------
# JSON SERIALIZATION HELPERS
# ------------------------------------------------------------

def jsonable(obj: Any) -> Any:
    """
    Convert a Pydantic model (or any nested structure containing them)
    into a JSON‑serializable Python object.
    """

    # Pydantic model → dict
    if BaseModel is not None and isinstance(obj, BaseModel):
        return {k: jsonable(v) for k, v in obj.model_dump().items()}

    # Datetime → ISO string
    if isinstance(obj, datetime):
        return obj.isoformat()

    # Enum → value
    if isinstance(obj, Enum):
        return obj.value

    # Path → string
    if isinstance(obj, Path):
        return str(obj)

    # Dict → recursively convert values
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}

    # List / tuple → recursively convert items
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]

    # Primitive → return as‑is
    return obj


# ------------------------------------------------------------
# JSONL HELPERS
# ------------------------------------------------------------

def jsonl_iter(path: Path) -> Iterable[Any]:
    """
    Yield each JSON object from a .jsonl file.
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def jsonl_append(path: Path, obj: Any) -> None:
    """
    Append a JSON-serializable object to a .jsonl file.
    """
    serializable = jsonable(obj)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(serializable) + "\n")


# ------------------------------------------------------------
# YAML HELPERS
# ------------------------------------------------------------

def read_yaml(path: Path) -> Any:
    if yaml is None:
        raise ImportError("PyYAML is not installed")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: Path, data: Any) -> None:
    if yaml is None:
        raise ImportError("PyYAML is not installed")
    serializable = jsonable(data)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(serializable, f, sort_keys=False)


# ------------------------------------------------------------
# MARKDOWN HELPERS
# ------------------------------------------------------------

def read_characteristics_markdown(path: Union[str, Path]) -> tuple[int, dict]:
    """Load a characteristics Markdown file into (version, dict).

    Fixed format, fails loud: a `version: N` line, then one
    `## <name>` section per characteristic with polarity / weight /
    description / rejection_reason / rejection_description /
    example(s). The rejection fields are REQUIRED on every
    characteristic — each characteristic carries its rejection
    reason, so the evaluation taxonomy is derived from this file
    and cannot drift from it. Unknown keys, missing fields,
    duplicate names, duplicate rejection_reason values, bad
    polarity, or a non-positive-integer weight raise ValueError.
    """
    fpath = Path(path)
    text = fpath.read_text(encoding="utf-8")
    m = re.search(r"^version:\s*(\d+)\s*$", text, re.M)
    if not m:
        raise ValueError(f"{fpath}: missing 'version: N' line")
    version = int(m.group(1))
    sections = re.split(r"^##\s+(\S+)\s*$", text, flags=re.M)
    out, seen, reason_keys = {}, set(), set()
    for i in range(1, len(sections), 2):
        name, body = sections[i], sections[i + 1]
        if name in seen:
            raise ValueError(f"{fpath}: duplicate characteristic '{name}'")
        seen.add(name)
        fields, examples = {}, []
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("- example: "):
                examples.append(line[len("- example: "):])
            elif line.startswith("- "):
                k, _, v = line[2:].partition(": ")
                if not v or k in fields:
                    raise ValueError(f"{fpath}: bad/duplicate field in '{name}': {line!r}")
                fields[k] = v
            else:
                raise ValueError(f"{fpath}: unparseable line in '{name}': {line!r}")
        if set(fields) != {"polarity", "weight", "description", "rejection_reason", "rejection_description"} or not examples:
            raise ValueError(f"{fpath}: '{name}' needs polarity, weight, description, rejection_reason, rejection_description and >=1 example, got {sorted(fields)} + {len(examples)} example(s)")
        if fields["polarity"] not in ("positive", "negative"):
            raise ValueError(f"{fpath}: '{name}' polarity must be positive/negative, got {fields['polarity']!r}")
        try:
            weight = int(fields["weight"])
        except ValueError:
            raise ValueError(f"{fpath}: '{name}' weight must be an integer, got {fields['weight']!r}")
        if weight <= 0:
            raise ValueError(f"{fpath}: '{name}' weight must be positive, got {weight}")
        if not fields["rejection_reason"].strip():
            raise ValueError(f"{fpath}: '{name}' rejection_reason must be a non-empty string")
        if not fields["rejection_description"].strip():
            raise ValueError(f"{fpath}: '{name}' rejection_description must be a non-empty string")
        if fields["rejection_reason"] in reason_keys:
            raise ValueError(f"{fpath}: duplicate rejection_reason {fields['rejection_reason']!r} (in '{name}')")
        reason_keys.add(fields["rejection_reason"])
        out[name] = {"polarity": fields["polarity"], "weight": weight,
                     "description": fields["description"], "examples": examples,
                     "rejection_reason": fields["rejection_reason"],
                     "rejection_description": fields["rejection_description"]}
    if not out:
        raise ValueError(f"{fpath}: no characteristics found")
    return version, out


def write_characteristics_markdown(path, characteristics, version, header=None):
    """Write a characteristics Markdown file the loader can read back.

    characteristics: {name: {polarity, weight, description, examples,
    rejection_reason, rejection_description}}. version: int, written
    as the `version: N` line. header: optional text placed before
    the version line (the file's title + config note); a generic
    header is used when none is given. Sections are emitted in dict
    order, fields in the loader's canonical order. The file is read
    back with read_characteristics_markdown and compared — a writer
    that cannot produce a loadable file fails loud instead of
    writing a broken dictionary. Values must be single-line.
    """
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"version must be an int, got {version!r}")
    if not characteristics:
        raise ValueError("no characteristics to write")
    seen_reasons = set()
    for name, entry in characteristics.items():
        if set(entry) != {"polarity", "weight", "description", "examples",
                          "rejection_reason", "rejection_description"}:
            raise ValueError(
                f"'{name}' needs polarity, weight, description, examples, "
                f"rejection_reason, rejection_description, got {sorted(entry)}"
            )
        if entry["polarity"] not in ("positive", "negative"):
            raise ValueError(f"'{name}' polarity must be positive/negative, got {entry['polarity']!r}")
        weight = entry["weight"]
        if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            raise ValueError(f"'{name}' weight must be a positive integer, got {weight!r}")
        for key in ("description", "rejection_reason", "rejection_description"):
            value = entry[key]
            if not isinstance(value, str) or not value.strip() or "\n" in value:
                raise ValueError(f"'{name}' {key} must be a non-empty single-line string")
        examples = entry["examples"]
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"'{name}' needs at least one example")
        for ex in examples:
            if not isinstance(ex, str) or not ex.strip() or "\n" in ex:
                raise ValueError(f"'{name}' examples must be non-empty single-line strings")
        if entry["rejection_reason"] in seen_reasons:
            raise ValueError(f"duplicate rejection_reason {entry['rejection_reason']!r} (in '{name}')")
        seen_reasons.add(entry["rejection_reason"])

    if header is None:
        header = (
            "# Thread characteristics\n"
            "\n"
            "Config, not code: edit this file to change what a good thread is;\n"
            "no engine code changes needed."
        )
    lines = [header.rstrip("\n"), "", f"version: {version}", "",
             "Format (fixed, strict — the loader fails loud on anything else):",
             "each characteristic is a `## <name>` section with `polarity`,",
             "`weight`, `description`, `rejection_reason`, `rejection_description`,",
             "and one `- example:` line per example.",
             "Polarities are `positive` or `negative`; weight is a positive",
             "integer, magnitude = importance."]
    for name, entry in characteristics.items():
        lines.append("")
        lines.append(f"## {name}")
        lines.append(f"- polarity: {entry['polarity']}")
        lines.append(f"- weight: {entry['weight']}")
        lines.append(f"- description: {entry['description']}")
        lines.append(f"- rejection_reason: {entry['rejection_reason']}")
        lines.append(f"- rejection_description: {entry['rejection_description']}")
        for ex in entry["examples"]:
            lines.append(f"- example: {ex}")
    fpath = Path(path)
    atomic_write(fpath, "\n".join(lines) + "\n")
    read_version, read_chars = read_characteristics_markdown(fpath)
    if (read_version, read_chars) != (version, characteristics):
        raise ValueError(f"{fpath}: written file did not round-trip through the loader")


# ------------------------------------------------------------
# SAFE WRITE HELPERS
# ------------------------------------------------------------

def atomic_write(path: Path, data: str, encoding: str = "utf-8") -> None:
    """
    Write text to a temporary file and then atomically replace the target.
    Prevents corruption if the process is interrupted.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding=encoding)
    tmp.replace(path)


def list_files(
    directory: Union[str, Path],
    remove_hidden: bool = True,
    extensions: Iterable[str] | None = None,
) -> list[Path]:
    """
    List files in a directory with optional filtering.

    Args:
        directory: Path to the directory.
        remove_hidden: If True, exclude hidden files (Unix-style).
        extensions: Optional iterable of extensions to include (e.g. [".json", ".yaml"]).

    Returns:
        A list of Path objects.
    """
    dir_path = ensure_path(directory)

    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    files = []

    for p in dir_path.iterdir():
        if not p.is_file():
            continue

        # Remove hidden files
        if remove_hidden and is_hidden(p):
            continue

        # Filter by extension
        if extensions is not None:
            if p.suffix.lower() not in {ext.lower() for ext in extensions}:
                continue

        files.append(p)

    return sorted(files)

def list_dirs(
    directory: Union[str, Path],
    remove_hidden: bool = True,
    name_contains: str | None = None,
    ) -> list[Path]:
    """
    List subdirectories in a directory with optional filtering.

    Args:
        directory: Path to the directory.
        remove_hidden: If True, exclude hidden directories (Unix-style).
        name_contains: Optional substring filter for directory names.

    Returns:
        A sorted list of Path objects representing subdirectories.
    """
    dir_path = ensure_path(directory)

    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    dirs = []

    for p in dir_path.iterdir():
        if not p.is_dir():
            continue

        # Remove hidden dirs
        if remove_hidden and is_hidden(p):
            continue

        # Optional substring filter
        if name_contains is not None:
            if name_contains.lower() not in p.name.lower():
                continue

        dirs.append(p)

    return sorted(dirs)

def filter_records(records, criteria, key=None):
    """
    Return the records whose fields match every criterion.

    - records:  iterable of dicts (or anything `key` can turn into one)
    - criteria: {field: expected} — all must match (AND)
    - key:      optional fn(record) -> dict to test against;
                defaults to testing the record itself
    - a criterion value may be a callable, used as a predicate on the field value
    """
    def matches(target):
        for field, want in criteria.items():
            got = target.get(field)
            if callable(want):
                if not want(got):
                    return False
            elif got != want:
                return False
        return True

    return [r for r in records if matches(key(r) if key else r)]




def rename_keys(records, mapping):
    """Rename keys in every record via {"old": "new"}. Keys not in mapping
    are kept. Returns a new list; inputs are untouched."""
    return [{mapping.get(k, k): v for k, v in r.items()} for r in records]


def add_field(records, key, value):
    """Add `key` to every record. If value is callable, call it per record
    (e.g. add_field(rs, "word_count", lambda r: len(r["content"].split()))).
    Non-mutating."""
    fn = value if callable(value) else (lambda r: value)
    return [{**r, key: fn(r)} for r in records]


def setdefault_field(records, key, value):
    """Add `key` only where it's missing; existing values are untouched."""
    return [{**{key: value}, **r} for r in records]

def normalize_text(s: str) -> str:
        s = unicodedata.normalize("NFKC", s)
        s = re.sub(r"[^\w\s\:\,]", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

def normalize_transcript_text(s):
    """Normalize common misformatting in transcript text.

    One shared cleanup for the text every project sees — not a
    quote mapping, a formatting pass over the categories that
    actually show up in transcripts:
      - HTML entities decoded (&amp; &quot; &#39; &nbsp; ...)
      - Unicode NFKC (full-width chars, ligatures, ...)
      - invisible / control characters removed (soft hyphen,
        zero-width space, BOM, and all other Unicode C-category
        chars, except tab/newline/carriage-return)
      - quotes standardized: LaTeX `` '' -> ", curly -> straight,
        backtick -> '
      - dashes standardized: em/en dash -> -
      - ellipsis ... -> ...
      - non-breaking space -> space, whitespace runs collapsed,
        stripped.
    Only text — never structure — so turn boundaries (by id) are
    unaffected. Returns None when s is None. Applied at ingest
    by every datasource (so stored text is clean from birth),
    in the engine's get_transcript (read-time safety net), and
    by migrations (to fix already-stored files). Lives here, in
    file_ops, so the engine and every datasource import the same
    function instead of each keeping its own copy.
    """
    if s is None:
        return None
    # HTML entities decoded first.
    s = html.unescape(s)
    # Unicode compatibility normalization.
    s = unicodedata.normalize("NFKC", s)
    # Invisible / control characters removed (all Unicode
    # C-category), except tab/newline/carriage-return, which
    # are whitespace and collapsed below.
    s = "".join(
        ch for ch in s
        if ch in ("\t", "\n", "\r") or not unicodedata.category(ch).startswith("C")
    )
    # Quotes: LaTeX `` '' -> ". The `` and '' replaces come
    # first, before the single-backtick replace, so they become
    # " (not ').
    s = s.replace("``", '"')
    s = s.replace("''", '"')
    s = s.replace("`", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("‘", "'").replace("’", "'")
    # Dashes and ellipsis standardized.
    s = s.replace("—", "-").replace("–", "-")
    s = s.replace("…", "...")
    # Non-breaking space -> space, then collapse horizontal
    # whitespace and strip each line. Newlines are PRESERVED:
    # the raw transcript_text is multi-line and the segmentation
    # splits on newlines, so collapsing them into spaces would
    # destroy the line structure.
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = "\n".join(line.strip() for line in s.split("\n")).strip()
    return s


# ------------------------------------------------------------
# WORKFLOW MARKDOWN
# ------------------------------------------------------------

def read_workflow_markdown(path: Union[str, Path]) -> tuple[int, dict]:
    """Load a thread-workflow Markdown file into (version, dict).

    Fixed format, fails loud: a `version: N` line, a `## States`
    list of `- <name>: <description>` lines, a `## Transitions`
    section with one `### <name>` section per transition (fields
    `method`, `call`, `needs`, `requires`, optional `goes_to`),
    and a `## Proposals` section holding the characteristics-loop
    path in the same shape (`### States` list, then one
    `### <name>` section per proposal transition). Lines starting
    with `#` are comments and are ignored.

    `requires` is a condition list: conditions separated by `;`
    mean OR; within one condition, predicates separated by
    ` AND ` mean AND. A predicate is `stage is <state>`,
    `modified is true/false`, or `any stage`. It parses into
    structured form, e.g. "stage is viewed" becomes
    [{"stage": "viewed"}] and "stage is unreviewed AND modified
    is true" becomes [{"stage": "unreviewed"}, {"modified": True}].
    `needs` parses as a comma-separated list ("(none)" -> []).
    A transition without `goes_to` does not change the stage
    (goes_to is None).

    Returns (version, workflow) with workflow =
    {"states": {name: description},
     "transitions": {name: {method, call, needs, requires, goes_to}},
     "proposals": {"states": {...}, "transitions": {...}}}.
    Unknown sections, unknown or missing fields, duplicate names,
    a missing version line, an empty states list, a goes_to or
    requires naming an unknown state, or an unparseable requires
    predicate raise ValueError.
    """
    fpath = Path(path)
    text = fpath.read_text(encoding="utf-8")
    m = re.search(r"^version:\s*(\d+)\s*$", text, re.M)
    if not m:
        raise ValueError(f"{fpath}: missing 'version: N' line")
    version = int(m.group(1))
    sections = re.split(r"^##\s+(\S+)\s*$", text, flags=re.M)
    top = {}
    for i in range(1, len(sections), 2):
        name, body = sections[i], sections[i + 1]
        if name in top:
            raise ValueError(f"{fpath}: duplicate section '{name}'")
        top[name] = body
    if set(top) != {"States", "Transitions", "Proposals"}:
        raise ValueError(
            f"{fpath}: needs exactly the States, Transitions and "
            f"Proposals sections, got {sorted(top)}"
        )
    states = _parse_workflow_states(top["States"], fpath, "States")
    if not states:
        raise ValueError(f"{fpath}: States must not be empty")
    transitions = _parse_workflow_transitions(
        top["Transitions"], fpath, states, "Transitions"
    )
    prop_states, prop_transitions = _parse_workflow_proposals(
        top["Proposals"], fpath
    )
    return version, {
        "states": states,
        "transitions": transitions,
        "proposals": {"states": prop_states, "transitions": prop_transitions},
    }


def _parse_registry_yes_no(value, field, key):
    lowered = value.strip().lower()
    if lowered == "yes":
        return True
    if lowered == "no":
        return False
    raise ValueError(
        f"asset registry {field!r}: {key} must be yes/no, got "
        f"{value!r}"
    )


def read_asset_registry_markdown(path: Union[str, Path]) -> tuple[int, dict]:
    """Load an asset registry Markdown file into (version, registry).

    Fixed format, fails loud, following the characteristics files:
    a `#` title, a `version: N` line, then one `## <field>`
    section per asset field, each with `- key: value` lines:

        ## title
        - required: yes
        - type: str
        - description: Per-asset title, shown in the intro layout.
        - label: Title
        - owner: thread
        - read: thread_title
        - write: thread_title
        - in_config: yes

    Keys: required (yes/no), type (str only in v1), description
    (non-empty — the prompt text, and for config keys the sentence
    the value is embedded into), label (non-empty short name, used
    in the keep-or-replace question), owner (thread/case/asset),
    read/write (a thread field name when owner is thread, an engine
    method name when owner is case, `-` when absent), in_config
    (yes/no, default yes — no means a prompt-only step, not a
    config key).

    Rules, all enforced loud: owner thread needs both read and
    write (the thread field read and written); owner case needs at
    least one of read/write; owner asset needs neither. Every row
    must be a config key or have a write — a row that is neither is
    dead and fails. The file order is the ask order.

    Returns (version, registry): registry is an insertion-ordered
    dict of field name -> spec {required, type, description, label,
    owner, read, write, in_config}.
    """
    text = Path(path).read_text(encoding="utf-8")
    version = None
    registry = {}
    current = None
    current_spec = None
    seen_section = False

    def _finish_section():
        nonlocal current, current_spec
        if current is None:
            return
        spec = current_spec
        missing = [
            k for k in ("required", "type", "description", "label",
                        "owner")
            if k not in spec
        ]
        if missing:
            raise ValueError(
                f"asset registry {current!r}: missing keys "
                f"{', '.join(missing)}"
            )
        if spec["type"] != "str":
            raise ValueError(
                f"asset registry {current!r}: type must be str, "
                f"got {spec['type']!r}"
            )
        owner = spec["owner"]
        if owner not in ("thread", "case", "asset"):
            raise ValueError(
                f"asset registry {current!r}: owner must be "
                f"thread/case/asset, got {owner!r}"
            )
        if owner == "thread":
            if not spec.get("read") or not spec.get("write"):
                raise ValueError(
                    f"asset registry {current!r}: a thread-owned "
                    f"field needs both read and write (the thread "
                    f"field read and written)"
                )
        elif owner == "case":
            if not spec.get("read") and not spec.get("write"):
                raise ValueError(
                    f"asset registry {current!r}: a case-owned "
                    f"field needs at least one of read/write"
                )
        else:  # asset
            if spec.get("read") or spec.get("write"):
                raise ValueError(
                    f"asset registry {current!r}: an asset-owned "
                    f"field takes no read/write"
                )
        if not spec.get("in_config", True) and not spec.get("write"):
            raise ValueError(
                f"asset registry {current!r}: a row that is not "
                f"a config key needs a write (or it is never "
                f"asked and never stored)"
            )
        registry[current] = spec
        current = None
        current_spec = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# ") and current is None and version is None:
            continue  # title
        if line.startswith("## "):
            _finish_section()
            seen_section = True
            current = line[3:].strip()
            if not current:
                raise ValueError("asset registry: empty field name")
            if current in registry:
                raise ValueError(
                    f"asset registry: duplicate field {current!r}"
                )
            current_spec = {"in_config": True, "read": None,
                            "write": None}
            continue
        if line.startswith("version:"):
            if version is not None:
                raise ValueError("asset registry: duplicate version")
            try:
                version = int(line.split(":", 1)[1].strip())
            except ValueError:
                raise ValueError(
                    f"asset registry: version must be an integer, "
                    f"got {line!r}"
                )
            if version < 1:
                raise ValueError(
                    f"asset registry: version must be positive, "
                    f"got {version}"
                )
            continue
        if line.startswith("- ") and current is not None:
            body = line[2:]
            if ":" not in body:
                raise ValueError(
                    f"asset registry {current!r}: malformed line "
                    f"{raw_line!r} (expected '- key: value')"
                )
            key, value = body.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key in ("required", "in_config"):
                if not value:
                    raise ValueError(
                        f"asset registry {current!r}: {key} needs "
                        f"a yes/no value"
                    )
                current_spec[key] = _parse_registry_yes_no(
                    value, current, key)
            elif key in ("type", "description", "label", "owner"):
                if not value:
                    raise ValueError(
                        f"asset registry {current!r}: {key} needs "
                        f"a value"
                    )
                current_spec[key] = value
            elif key in ("read", "write"):
                current_spec[key] = value if value and value != "-" \
                    else None
            else:
                raise ValueError(
                    f"asset registry {current!r}: unknown key "
                    f"{key!r}"
                )
            continue
        if line.startswith("#"):
            continue  # other headings / prose
        if not seen_section:
            continue  # intro prose before the first section
        raise ValueError(
            f"asset registry: unexpected line {raw_line!r}"
        )
    _finish_section()
    if version is None:
        raise ValueError("asset registry: missing version line")
    if not registry:
        raise ValueError("asset registry: no fields defined")
    return version, registry


def read_docket_rules_markdown(path: Union[str, Path]) -> tuple[int, list]:
    """Load a SCOTUS docket classification rules Markdown file into
    (version, rules).

    Fixed format, fails loud, following the characteristics files:
    a `#` title, a `version: N` line, then one `## <name>` section
    per rule, in match order (first match wins), each with
    `- key: value` lines:

        ## amicus_brief
        - match: contains
        - text: amicus curiae | amici curiae | amicus brief
        - case: insensitive
        - event: amicus_brief

    Keys: match (startswith/contains), text (one pattern, or
    alternatives separated by " | " — any one hits), case
    (sensitive/insensitive), event (non-empty). Optional:
    before_grant (the event when the row's date is before the
    cert-granted date), requires (a second substring that must also
    be present, checked case-sensitively against the raw title).

    Returns (version, rules): rules is a list of dicts in file
    order: {name, match, texts, case, event, before_grant, requires}.
    Unknown keys, missing fields, duplicate names, a bad match
    kind or case, or an empty alternative in text raise ValueError.
    """
    text = Path(path).read_text(encoding="utf-8")
    version = None
    rules = []
    seen = set()
    current = None
    current_spec = None
    seen_section = False

    def _finish_section():
        nonlocal current, current_spec
        if current is None:
            return
        spec = current_spec
        missing = [k for k in ("match", "text", "case", "event")
                   if k not in spec]
        if missing:
            raise ValueError(
                f"docket rules {current!r}: missing keys "
                f"{', '.join(missing)}"
            )
        if spec["match"] not in ("startswith", "contains"):
            raise ValueError(
                f"docket rules {current!r}: match must be "
                f"startswith/contains, got {spec['match']!r}"
            )
        if spec["case"] not in ("sensitive", "insensitive"):
            raise ValueError(
                f"docket rules {current!r}: case must be "
                f"sensitive/insensitive, got {spec['case']!r}"
            )
        if not spec["event"]:
            raise ValueError(
                f"docket rules {current!r}: event needs a value"
            )
        texts = [a.strip() for a in spec["text"].split("|")]
        if not texts or any(not a for a in texts):
            raise ValueError(
                f"docket rules {current!r}: text needs >=1 "
                f"non-empty alternative, got {spec['text']!r}"
            )
        spec["texts"] = texts
        del spec["text"]
        for k in ("before_grant", "requires"):
            if k in spec and not spec[k]:
                raise ValueError(
                    f"docket rules {current!r}: {k} needs a value "
                    f"when present"
                )
        spec.setdefault("before_grant", None)
        spec.setdefault("requires", None)
        spec["name"] = current
        rules.append(spec)
        current = None
        current_spec = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# ") and current is None and version is None:
            continue  # title
        if line.startswith("## "):
            _finish_section()
            seen_section = True
            current = line[3:].strip()
            if not current:
                raise ValueError("docket rules: empty rule name")
            if current in seen:
                raise ValueError(
                    f"docket rules: duplicate rule {current!r}"
                )
            seen.add(current)
            current_spec = {}
            continue
        if line.startswith("version:"):
            if version is not None:
                raise ValueError("docket rules: duplicate version")
            try:
                version = int(line.split(":", 1)[1].strip())
            except ValueError:
                raise ValueError(
                    f"docket rules: version must be an integer, "
                    f"got {line!r}"
                )
            if version < 1:
                raise ValueError(
                    f"docket rules: version must be positive, "
                    f"got {version}"
                )
            continue
        if line.startswith("- ") and current is not None:
            body = line[2:]
            if ":" not in body:
                raise ValueError(
                    f"docket rules {current!r}: malformed line "
                    f"{raw_line!r} (expected '- key: value')"
                )
            key, value = body.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key not in ("match", "text", "case", "event",
                           "before_grant", "requires"):
                raise ValueError(
                    f"docket rules {current!r}: unknown key {key!r}"
                )
            if key in current_spec:
                raise ValueError(
                    f"docket rules {current!r}: duplicate key {key!r}"
                )
            current_spec[key] = value
            continue
        if line.startswith("#"):
            continue  # other headings / prose
        if not seen_section:
            continue  # intro prose before the first section
        raise ValueError(
            f"docket rules: unexpected line {raw_line!r}"
        )
    _finish_section()
    if version is None:
        raise ValueError("docket rules: missing version line")
    if not rules:
        raise ValueError("docket rules: no rules defined")
    return version, rules


def _parse_workflow_states(body, fpath, section):
    """Parse a `- <name>: <description>` list into {name: description}."""
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith("- "):
            raise ValueError(f"{fpath}: unparseable line in {section}: {line!r}")
        name, _, desc = line[2:].partition(": ")
        name, desc = name.strip(), desc.strip()
        if not name or not desc:
            raise ValueError(f"{fpath}: bad state line in {section}: {line!r}")
        if name in out:
            raise ValueError(f"{fpath}: duplicate state '{name}' in {section}")
        out[name] = desc
    return out


def _parse_workflow_transitions(body, fpath, known_states, section):
    """Parse `### <name>` transition sections into {name: record}."""
    parts = re.split(r"^###\s+(\S+)\s*$", body, flags=re.M)
    out = {}
    for i in range(1, len(parts), 2):
        name, tbody = parts[i], parts[i + 1]
        if name in out:
            raise ValueError(f"{fpath}: duplicate transition '{name}' in {section}")
        out[name] = _parse_workflow_transition(tbody, fpath, known_states, name, section)
    if not out:
        raise ValueError(f"{fpath}: no transitions in {section}")
    return out


def _parse_workflow_transition(tbody, fpath, known_states, name, section):
    """Parse one transition body into its record dict."""
    fields = {}
    for line in tbody.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith("- "):
            raise ValueError(
                f"{fpath}: unparseable line in transition '{name}': {line!r}"
            )
        k, _, v = line[2:].partition(": ")
        if not v or k in fields:
            raise ValueError(
                f"{fpath}: bad/duplicate field in transition '{name}': {line!r}"
            )
        fields[k] = v
    allowed = {"method", "call", "needs", "requires", "goes_to"}
    if set(fields) - allowed:
        raise ValueError(
            f"{fpath}: transition '{name}' has unknown fields "
            f"{sorted(set(fields) - allowed)}"
        )
    if not {"method", "call", "needs", "requires"} <= set(fields):
        raise ValueError(
            f"{fpath}: transition '{name}' needs method, call, needs and "
            f"requires, got {sorted(fields)}"
        )
    if not fields["method"].strip():
        raise ValueError(f"{fpath}: transition '{name}' method must be non-empty")
    needs = _parse_workflow_needs(fields["needs"], fpath, name)
    requires = _parse_workflow_requires(
        fields["requires"], fpath, known_states, name
    )
    goes_to = fields.get("goes_to")
    if goes_to is not None:
        goes_to = goes_to.strip()
        if not goes_to:
            raise ValueError(f"{fpath}: transition '{name}' goes_to must be non-empty")
        if goes_to not in known_states:
            raise ValueError(
                f"{fpath}: transition '{name}' goes_to unknown state {goes_to!r}"
            )
    return {
        "method": fields["method"].strip(),
        "call": fields["call"].strip(),
        "needs": needs,
        "requires": requires,
        "goes_to": goes_to,
    }


def _parse_workflow_needs(value, fpath, name):
    """Parse a needs value into a list: "(none)" -> [], else comma-separated."""
    value = value.strip()
    if value == "(none)":
        return []
    needs = [item.strip() for item in value.split(",")]
    if not needs or any(not item for item in needs):
        raise ValueError(f"{fpath}: transition '{name}' has an empty needs entry")
    return needs


def _parse_workflow_requires(value, fpath, known_states, name):
    """Parse a requires value into [condition, ...] (OR of ANDs).

    Each condition is a list of predicates; a predicate is
    {"any": True}, {"stage": <state>}, or {"modified": bool}.
    A `stage is <state>` naming a state outside known_states
    raises ValueError.
    """
    conditions = []
    for cond_text in value.split(";"):
        cond_text = cond_text.strip()
        if not cond_text:
            raise ValueError(f"{fpath}: transition '{name}' has an empty requires condition")
        predicates = []
        for pred_text in cond_text.split(" AND "):
            pred_text = pred_text.strip()
            if pred_text == "any stage":
                predicates.append({"any": True})
            elif pred_text.startswith("stage is "):
                state = pred_text[len("stage is "):].strip()
                if state not in known_states:
                    raise ValueError(
                        f"{fpath}: transition '{name}' requires unknown "
                        f"state {state!r}"
                    )
                predicates.append({"stage": state})
            elif pred_text.startswith("modified is "):
                flag = pred_text[len("modified is "):].strip()
                if flag == "true":
                    predicates.append({"modified": True})
                elif flag == "false":
                    predicates.append({"modified": False})
                else:
                    raise ValueError(
                        f"{fpath}: transition '{name}' requires modified "
                        f"is true/false, got {flag!r}"
                    )
            else:
                raise ValueError(
                    f"{fpath}: transition '{name}' has an unparseable "
                    f"requires predicate {pred_text!r}"
                )
        conditions.append(predicates)
    return conditions


def _parse_workflow_proposals(body, fpath):
    """Parse the ## Proposals section into (states, transitions).

    The body holds a `### States` list and one `### <name>`
    section per proposal transition; requires/goes_to are
    validated against the proposal states, not the thread states.
    """
    parts = re.split(r"^###\s+(\S+)\s*$", body, flags=re.M)
    states = None
    bodies = []
    seen = set()
    for i in range(1, len(parts), 2):
        tname, tbody = parts[i], parts[i + 1]
        if tname in seen:
            raise ValueError(f"{fpath}: duplicate subsection '{tname}' in Proposals")
        seen.add(tname)
        if tname == "States":
            states = _parse_workflow_states(tbody, fpath, "Proposals/States")
        else:
            bodies.append((tname, tbody))
    if states is None:
        raise ValueError(f"{fpath}: Proposals needs a ### States list")
    if not states:
        raise ValueError(f"{fpath}: Proposals States must not be empty")
    parsed = {}
    for tname, tbody in bodies:
        parsed[tname] = _parse_workflow_transition(
            tbody, fpath, states, tname, "Proposals"
        )
    if not parsed:
        raise ValueError(f"{fpath}: no proposal transitions in Proposals")
    return states, parsed
