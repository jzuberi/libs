"""The sweep: the funnel's bulk step, per disc.

This lives in the transcripts library (thread_sweep.py) — it
is workflow machinery, not a project runner: it consumes the
derived slices the evaluation already owns, and it takes the
disc as an argument. The notebook calls sweep_disc(disc)
directly; the terminal entry point is the thin sweep_cli.py
next to discs.py, which only parses the disc name and the
--run flag.

The sweep consumes the derived slices — no queue files, no
forward word. The audio step first (the audio batch plus the
modified re-make list), then the asset step (the prepared
folder queue plus modified assets needing a re-render), then
the proposals step (the draft characteristics files in the
disc's proposals folder become file proposals with their impact
stored, and are consumed). A thread that cannot move — no audio
source, no transcription — is skipped and recorded, never a
reason to stop the sweep; except transcription: a thread
modified lately whose transcript has audio is transcribed first,
once per transcript, instead of skipped. A render that fails is
recorded the same way (a bad record is a per-item failure,
never a reason to stop the sweep). The report is a dated dict,
returned and — unless a dry run — written to the disc's
sweep_reports folder, and printed in short form.

Without --run (the CLI) or dry_run=True (the function) it is
a dry run: it reports what would happen and writes nothing.
"""

from datetime import datetime, timezone
from pathlib import Path


# A draft characteristics file lives in the disc's proposals
# folder, next to the characteristics file it rewrites:
# <utils>/rejection_proposals/. The sweep proposes each draft,
# computes its impact, stores the impact on the proposal record,
# and consumes the draft by moving it to proposed/ — so the
# next sweep does not propose it again. The impact sample is
# the session's default (5): the same verdict material the
# session's impact word shows.
PROPOSALS_DIR_NAME = "rejection_proposals"
PROPOSED_DIR_NAME = "proposed"
PROPOSAL_IMPACT_SAMPLE_SIZE = 5


def _proposals_dir(disc, proposals_dir=None):
    """The disc's proposals folder: the explicit dir, or the
    rejection_proposals folder next to the characteristics file
    the evaluation was loaded from. None when neither is known
    — the proposals step is then a no-op, not an error: a disc
    whose dictionary has no file has nowhere to put drafts."""
    if proposals_dir is not None:
        return Path(proposals_dir)
    path = getattr(disc.evaluation, "characteristics_path", None)
    if path is None:
        return None
    return Path(path).parent / PROPOSALS_DIR_NAME


def _find_proposal_for_draft(ev, new_dict):
    """A stored file proposal with the same new dictionary as
    this draft — the same proposal, whatever filename it was
    proposed under. The newest first: a declined draft that was
    re-dropped unchanged matches its own rejection, and a
    proposed one matches the live record to resume. None when
    no stored file proposal carries this dictionary."""
    for record in ev.list_proposals():
        if record.get("operation") != "file":
            continue
        if record.get("new_dictionary") == new_dict:
            return record
    return None


def _consume_draft(path):
    """Move a proposed draft into proposed/ — the folder is the
    record that it was proposed, and moving it is what keeps the
    next sweep from proposing it again."""
    dest = path.parent / PROPOSED_DIR_NAME / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.rename(dest)
    return dest


def _proposals_step(disc, dry_run, proposals_dir, impact_sample_size):
    """The proposals step: each draft in the folder becomes a
    file proposal with its impact stored, and is consumed. A
    missing folder is a no-op (no drafts). Returns
    (made, skipped, failed) for the report. Per-item isolation:
    one bad draft never stops the step — a malformed draft, a
    stale version, or an identical file is a skip (it stays in
    the folder for the human to fix); a draft already proposed
    is resumed, not proposed twice; a draft already declined is
    skipped, not re-proposed."""
    made, skipped, failed = [], [], []
    if proposals_dir is None or not proposals_dir.is_dir():
        return made, skipped, failed
    ev = disc.evaluation
    for path in sorted(proposals_dir.glob("*.md")):
        try:
            file_version, new_dict, changes = ev._load_file_draft(
                str(path))
        except ValueError as e:
            skipped.append({"file": path.name, "reason": str(e)})
            continue
        except Exception as e:
            failed.append({"file": path.name, "error": str(e)})
            continue
        existing = _find_proposal_for_draft(ev, new_dict)
        if existing is not None:
            if existing.get("status") == "rejected":
                skipped.append({"file": path.name,
                                "reason": "previously declined"})
                continue
            if existing.get("status") == "implemented":
                skipped.append({"file": path.name,
                                "reason": "already implemented"})
                continue
            if existing.get("characteristics_version") != \
                    ev.characteristics_version:
                skipped.append({
                    "file": path.name,
                    "reason": "stale — built against characteristics "
                    f"v{existing.get('characteristics_version')}, "
                    f"live is v{ev.characteristics_version}"})
                continue
            # Proposed already: resume it — compute the impact
            # when a previous run never did, then consume the
            # draft. Never propose the same content twice.
            record = existing
            try:
                if record.get("impact") is None:
                    if dry_run:
                        made.append({"file": path.name,
                                     "proposal_id": record["id"],
                                     "would_impact": True})
                        continue
                    impact = disc.get_diff_impact(
                        record, sample_size=impact_sample_size)
                    record = ev.store_proposal_impact(record["id"], impact)
                if not dry_run:
                    _consume_draft(path)
                made.append({"file": path.name,
                             "proposal_id": record["id"],
                             "already_proposed": True})
            except Exception as e:
                failed.append({"file": path.name, "error": str(e)})
            continue
        # A new draft: propose it (grounded on the recent
        # rejections, like the CLI), compute and store the
        # impact, and consume it.
        try:
            if dry_run:
                made.append({"file": path.name, "would_propose": True})
                continue
            event_ids = [e["event_id"]
                         for e in ev.get_recent_rejections()]
            record = ev.propose_file(str(path), event_ids=event_ids)
            impact = disc.get_diff_impact(
                record, sample_size=impact_sample_size)
            record = ev.store_proposal_impact(record["id"], impact)
            _consume_draft(path)
            made.append({"file": path.name, "proposal_id": record["id"]})
        except Exception as e:
            failed.append({"file": path.name, "error": str(e)})
    return made, skipped, failed


def _today():
    return datetime.now(timezone.utc).date().isoformat()


def _modified_epoch(iso):
    """An edits.json modified_at stamp as epoch seconds (None
    when there is no stamp). 'Z' means UTC; a naive stamp is
    assumed UTC — the same reading the re-make list uses."""
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


# A modification counts as recent for transcription: the human
# touched the thread lately, so the sweep may spend Whisper
# compute on its transcript. The window matches the drop's
# viewed keep (7 days) — one notion of "recently" in the
# system. A full argument or hearing is minutes of Whisper, so
# the window, not the slice, is what bounds the nightly cost.
TRANSCRIBE_RECENT_DAYS = 7


def _recently_modified(stamp, days):
    """A modified_at stamp is recent when it falls inside the
    window. A missing or unreadable stamp is never recent —
    the sweep cannot prove the thread was touched."""
    epoch = _modified_epoch(stamp)
    if epoch is None:
        return False
    now = datetime.now(timezone.utc).timestamp()
    return 0 <= now - epoch <= days * 86400


def _audio_work(disc):
    """Threads needing audio, deduped, score desc: the audio
    batch (viewed, or unreviewed+modified) plus the modified
    re-make list (which also catches a deferred thread that was
    modified — defer is a pause, not a dead end). limit=None
    means unbounded: the sweep takes the whole slice, not the
    session's 20."""
    ev = disc.evaluation
    seen = {}
    for t in ev.get_audio_threads(limit=None):
        seen[t["id"]] = t
    for t in ev.get_modified_threads(limit=None):
        seen.setdefault(t["id"], t)
    return sorted(
        seen.values(),
        key=lambda t: t.get("score") or 0,
        reverse=True,
    )


def _stale_asset_work(disc):
    """(thread_id, asset_info_path) for modified assets needing
    a re-render: the thread was modified after its latest asset
    was made. The config is the stored asset_info.json — the
    render reuses it, force=True, no rebuild. Active threads
    only; a stamp with no asset, or an asset with no stamp,
    cannot prove staleness and stays out."""
    ev = disc.evaluation
    times = ev._modified_times()
    latest = {}  # thread_id -> (mtime, path)
    if disc.dpath_assets.exists():
        for name in ("asset_info.json", "quote_info.json"):
            for fpath in disc.dpath_assets.rglob(name):
                try:
                    info = disc.fs.read_json(fpath)
                    mtime = fpath.stat().st_mtime
                except Exception:
                    continue
                tid = info.get("thread_id") if isinstance(info, dict) else None
                if not isinstance(tid, str):
                    continue
                if tid not in latest or mtime > latest[tid][0]:
                    latest[tid] = (mtime, fpath)
    out = []
    for tid, stamp in times.items():
        epoch = _modified_epoch(stamp)
        if epoch is None or tid not in latest:
            continue
        mtime, fpath = latest[tid]
        if epoch <= mtime:
            continue
        thread = disc.get_thread(tid)
        if thread is None or thread.get("active") is False:
            continue
        out.append((tid, fpath))
    return out


def _print_report(report):
    """The short human form: counts, then what is blocked or
    failed — the part the morning view needs."""
    audio = report["audio"]
    assets = report["assets"]
    head = f"Sweep {report['disc']} {report['date']}"
    if report["dry_run"]:
        head += " (dry run)"
    print(head)
    print(
        f"Audio: {len(audio['made'])} made, "
        f"{len(audio['skipped'])} skipped, "
        f"{len(audio['failed'])} failed."
    )
    if audio.get("transcribed"):
        print(
            "  transcribed: "
            + ", ".join(str(e["transcript_id"])
                        for e in audio["transcribed"])
            + "."
        )
    print(
        f"Assets: {len(assets['made'])} made, "
        f"{len(assets['skipped'])} skipped, "
        f"{len(assets['failed'])} failed."
    )
    proposals = report.get("proposals") or {
        "made": [], "skipped": [], "failed": []}
    print(
        f"Proposals: {len(proposals['made'])} made, "
        f"{len(proposals['skipped'])} skipped, "
        f"{len(proposals['failed'])} failed."
    )
    for entry in audio["skipped"] + assets["skipped"]:
        print(f"  skipped {entry['thread_id']}: {entry['reason']}")
    for entry in proposals["skipped"]:
        print(f"  skipped {entry['file']}: {entry['reason']}")
    for entry in audio["failed"] + assets["failed"]:
        print(f"  FAILED {entry['thread_id']}: {entry['error']}")
    for entry in proposals["failed"]:
        print(f"  FAILED {entry['file']}: {entry['error']}")
    print(f"Status: {report['status']}.")


def sweep_disc(disc, dry_run=True, report_dir=None, date=None,
               transcribe_recent_days=TRANSCRIBE_RECENT_DAYS,
               proposals_dir=None,
               impact_sample_size=PROPOSAL_IMPACT_SAMPLE_SIZE):
    """One disc's sweep: audio step, then asset step, then
    proposals step. Returns
    the report dict; unless dry_run, writes it to
    report_dir/<date>.json (default: the disc's sweep_reports
    folder) and does the work. A dry run reports what would
    happen and writes nothing. transcribe_recent_days bounds
    the transcription the sweep will do on its own: a thread
    modified inside the window whose transcript has audio but
    no transcription is transcribed first, once per transcript;
    anything else without a transcription is skipped.
    proposals_dir is the drafts folder (default: the
    rejection_proposals folder next to the disc's
    characteristics file); impact_sample_size is the sample the
    proposals step judges each draft against (default 5, the
    session's impact default)."""
    date = date or _today()
    report = {
        "disc": disc.name,
        "date": date,
        "dry_run": dry_run,
        "audio": {"made": [], "skipped": [], "failed": [],
                  "transcribed": []},
        "assets": {"made": [], "skipped": [], "failed": []},
        "proposals": {"made": [], "skipped": [], "failed": []},
        "status": "ok",
    }
    # Audio step: a thread with no source or no transcription
    # cannot move, and the sweep cannot ask a human for either
    # — that is the session's job. Except transcription: when
    # the thread was recently modified AND the transcript has
    # audio, the human already touched it, so the sweep
    # transcribes first (once per transcript) instead of
    # skipping. Anything else without a transcription stays
    # skipped.
    ev = disc.evaluation
    modified_times = ev._modified_times()
    transcribed = {}  # transcript_id -> True, or the error string
    for thread in _audio_work(disc):
        tid = thread["id"]
        transcript_id = thread["transcript_id"]
        if not disc.has_audio_source(transcript_id):
            report["audio"]["skipped"].append(
                {"thread_id": tid, "reason": "no audio source"})
            continue
        if not disc.has_transcription(transcript_id):
            if not _recently_modified(
                    modified_times.get(tid), transcribe_recent_days):
                report["audio"]["skipped"].append(
                    {"thread_id": tid, "reason": "no transcription"})
                continue
            state = transcribed.get(transcript_id)
            if state is None:
                if dry_run:
                    transcribed[transcript_id] = True
                    report["audio"]["transcribed"].append(
                        {"transcript_id": transcript_id})
                else:
                    try:
                        disc.transcribe(transcript_id)
                    except Exception as e:
                        transcribed[transcript_id] = str(e)
                        report["audio"]["failed"].append(
                            {"thread_id": tid, "error": str(e)})
                        continue
                    transcribed[transcript_id] = True
                    report["audio"]["transcribed"].append(
                        {"transcript_id": transcript_id})
            elif state is not True:
                # A previous thread on this transcript already
                # failed to transcribe it — don't retry.
                report["audio"]["skipped"].append(
                    {"thread_id": tid,
                     "reason": "transcription failed"})
                continue
            if not dry_run and not disc.has_transcription(transcript_id):
                # Transcribe returned without error but the
                # transcription still isn't there — don't proceed
                # as if the audio could be cut.
                report["audio"]["failed"].append(
                    {"thread_id": tid,
                     "error": "transcription still missing after "
                              "transcribing"})
                continue
        if dry_run:
            report["audio"]["made"].append({"thread_id": tid})
            continue
        try:
            disc.get_or_gen_thread_audio_paths(tid)
        except Exception as e:
            report["audio"]["failed"].append(
                {"thread_id": tid, "error": str(e)})
        else:
            report["audio"]["made"].append({"thread_id": tid})
    # Asset step, first the prepared queue: the stored config
    # renders as-is (no rebuild — the config was built at
    # prepare time, sentences and all).
    prepared = ev._prepared_folders()
    prepared_ids = set()
    for thread in ev.get_prepared_threads(limit=None):
        tid = thread["id"]
        prepared_ids.add(tid)
        entry = prepared.get(tid)
        if entry is None:
            report["assets"]["failed"].append(
                {"thread_id": tid,
                 "error": "prepared folder gone since the slice was read"})
            continue
        aid, folder = entry
        if dry_run:
            report["assets"]["made"].append(
                {"thread_id": tid, "asset_id": aid})
            continue
        try:
            config = disc.fs.read_json(folder / "asset_config.json")
            disc.gen_asset(config, force=False)
        except Exception as e:
            report["assets"]["failed"].append(
                {"thread_id": tid, "asset_id": aid, "error": str(e)})
        else:
            report["assets"]["made"].append(
                {"thread_id": tid, "asset_id": aid})
    # Asset step, then the modified re-renders: a thread that
    # was re-prepared has its new folder in the queue above, so
    # its stale old asset is not rendered again here.
    for tid, info_path in _stale_asset_work(disc):
        if tid in prepared_ids:
            continue
        if dry_run:
            report["assets"]["made"].append(
                {"thread_id": tid, "re_render": True})
            continue
        try:
            info = disc.fs.read_json(info_path)
            disc.gen_asset(info, force=True)
        except Exception as e:
            report["assets"]["failed"].append(
                {"thread_id": tid, "re_render": True, "error": str(e)})
        else:
            report["assets"]["made"].append(
                {"thread_id": tid, "re_render": True})
    # Proposals step: the drafts in the disc's proposals folder
    # become file proposals with their impact stored, and are
    # consumed. After audio and assets — a proposals failure
    # never blocks the audio or the renders.
    made, skipped, failed = _proposals_step(
        disc, dry_run, _proposals_dir(disc, proposals_dir),
        impact_sample_size)
    report["proposals"]["made"] = made
    report["proposals"]["skipped"] = skipped
    report["proposals"]["failed"] = failed
    if report["audio"]["failed"] or report["assets"]["failed"] \
            or report["proposals"]["failed"]:
        report["status"] = "errors"
    if not dry_run:
        if report_dir is None:
            report_dir = disc.dpath_assets.parent / "sweep_reports"
        path = Path(report_dir) / f"{date}.json"
        disc.fs.write_json(path, report)
        report["report_path"] = str(path)
    return report
