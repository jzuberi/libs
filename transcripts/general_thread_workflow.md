# Thread workflow — general

Config, not code: edit this file to change how a thread moves
through review, audio, and assets; no engine code changes needed.
Loaded at engine init by `transcript_discovery.py` and held as
`disc.workflow`. Each project engine may carry its own
`project_thread_workflow.md`, which replaces this file wholesale
when present. If the project file is missing, the engine warns
and falls back to this general workflow.

version: 1

Format (fixed, strict — the loader fails loud on anything else):
States is a list of `- <name>: <description>` lines. Transitions
is one `### <name>` section per transition, each with `method`,
`call`, `needs`, `requires`, and optionally `goes_to` lines.
A transition without `goes_to` does not change the stage.
Proposals holds the characteristics-loop path in the same shape:
a `### States` list, then one `### <name>` section per proposal
transition. Lines starting with `#` are comments and are ignored.

`requires` is a condition list: conditions separated by `;`
mean OR; within one condition, predicates separated by ` AND `
mean AND. A predicate is `stage is <state>`, `modified is
true/false`, or `any stage`. `needs` is a comma-separated list;
`(none)` means the transition needs nothing from the user.

## States
- unreviewed: nobody has judged this thread yet
- viewed: seen, no decision yet
- deferred: judged worth keeping, not now
- rejected: judged not worth pursuing
- audio_generated: clips are cut, ready for an asset
- asset_generated: asset exists

## Transitions
### view
- method: evaluation.log_evaluation
- call: log_evaluation(thread, 'view')
- needs: (none)
- requires: stage is unreviewed
- goes_to: viewed
# review_threads already logs one view event per thread it
# returns, so listing a thread via review_threads is itself
# the view — no separate view call needed for those threads.

### reject
- method: evaluation.reject_thread
- call: reject_thread(thread, reason, note)
- needs: reason or note
- requires: any stage
- goes_to: rejected

### modify
- method: modify_thread
- call: modify_thread(thread_id, changes)
- needs: changes
- requires: any stage
# modify logs no evaluation event itself — the caller logs
# the 'modify' action (evaluation.EVALUATION_ACTIONS includes
# it) if the modification should count as a review event.

### defer
- method: evaluation.log_evaluation
- call: log_evaluation(thread, 'defer')
- needs: (none)
- requires: any stage
- goes_to: deferred

### make_audio
- method: get_or_gen_thread_audio_paths
- call: get_or_gen_thread_audio_paths(thread_id)
- needs: (none)
- requires: stage is viewed; stage is unreviewed AND modified is true; stage is deferred AND modified is true; stage is audio_generated AND modified is true; stage is asset_generated AND modified is true
- goes_to: audio_generated
# The modified conditions are the re-make: a thread whose
# dialogue was modified after its audio (or asset) was made
# re-cuts its audio (modify already deleted the cached clips).
# From asset_generated it then re-renders the asset; from
# audio_generated it stays ready for make_asset. An unmodified
# audio or asset thread stays on its single next step — there
# is nothing to re-make. From deferred, a modified thread
# re-enters the funnel — defer is a pause, not a dead end:
# the human re-engaged, so the audio step is open again.

### prepare
- method: gen_asset_config
- call: gen_asset_config(thread_id, config) then store the config
- needs: event_desc, clip_desc, svg_emoji, background
- requires: stage is audio_generated; stage is asset_generated AND modified is true
# No goes_to: preparing does not change the stage — it creates
# the asset folder (asset_config.json) so the sweep can render
# it. Same availability as make_asset: the thread needs audio
# (gen_asset_config reads the clip rows), and a re-render
# prepare needs the thread modified.

### make_asset
- method: gen_asset_config, gen_asset
- call: gen_asset_config(thread_id, config) then gen_asset(asset_info)
- needs: event_desc, clip_desc, svg_emoji, background
- requires: stage is audio_generated; stage is asset_generated AND modified is true
- goes_to: asset_generated
# Per-project additions to needs (SCOTUS title, House affiliation)
# live in the project file, not here.
# SCOTUS gen_asset_config returns None on a missing thread;
# House and Earnings raise ValueError instead.

## Proposals
### States
- proposed: a characteristics change has been recorded and awaits a decision
- implemented: the proposal was implemented and the dictionary rewritten
- rejected: the proposal was rejected with a note; the dictionary is untouched

### propose
- method: check_characteristics_change, evaluation.record_proposal
- call: check_characteristics_change(characteristics, reason, changes, characteristics_version, event_ids) then evaluation.record_proposal(diff)
- needs: reason, changes
- requires: any stage
- goes_to: proposed

### implement
- method: evaluation.implement_proposal
- call: implement_proposal(proposal_id, characteristics_path)
- needs: proposal_id
- requires: stage is proposed
- goes_to: implemented

### reject_proposal
- method: evaluation.reject_proposal
- call: reject_proposal(proposal_id, note)
- needs: proposal_id, note
- requires: stage is proposed
- goes_to: rejected
