"""Thread workflow model: what to do next, derived from the parsed workflow.

Stdlib only. No imports from the engine or the evaluation layer,
so nothing here can create a circular import — any surface (the
notebook helper, the Streamlit app, a concierge agent) reads the
same parsed workflow dict this module reads.

The workflow dict is the output of file_ops.utils
read_workflow_markdown: {"states", "transitions", "proposals"}.
A transition is available from a stage when its `requires`
matches the stage and the modified flag: conditions separated
by `;` are OR, predicates within one condition are AND, and a
predicate is {"any": True}, {"stage": <state>}, or
{"modified": bool}.

next_step classifies the available transitions:
- terminal: no available transition moves the thread to a
  forward stage (a stage reached by a stage-specific
  transition). rejected and deferred land here — the pipeline
  has nothing further for them — and so does asset_generated
  while the thread is unmodified; a modified asset thread
  offers the re-make pair instead (make_audio, make_asset).
- action: exactly one forward transition is available and the
  stage is not the review point — the pipeline's next step is
  unambiguous (unreviewed -> view, audio_generated ->
  make_asset).
- decision: otherwise — the thread awaits a judgment, and the
  options are all available transitions (viewed -> the
  reject/modify/defer/make_audio set).

One convention lives here that the Markdown does not express:
JUDGMENT_STAGES. "viewed" is the pipeline's review point — a
thread that has been viewed awaits a judgment rather than a
single next step. If the workflow ever renames that stage,
this moves with it.
"""

JUDGMENT_STAGES = ("viewed",)


def _matches(requires, stage, modified=False):
    """True when the requires value matches (stage, modified).

    requires is the parsed form: a list of conditions (OR), each
    a list of predicates (AND). {"any": True} always matches,
    {"stage": X} matches when stage is X, {"modified": b}
    matches when modified is b.
    """
    for condition in requires:
        if all(_predicate_matches(p, stage, modified) for p in condition):
            return True
    return False


def _predicate_matches(predicate, stage, modified):
    if "any" in predicate:
        return True
    if "stage" in predicate:
        return stage == predicate["stage"]
    if "modified" in predicate:
        return modified == predicate["modified"]
    return False


def _forward_stages(workflow):
    """Stages a stage-specific transition moves a thread to.

    A transition is stage-specific when at least one of its
    requires conditions names a stage (as opposed to "any
    stage"). The goes_to targets of stage-specific transitions
    are the pipeline's forward stages: viewed, audio_generated,
    asset_generated. rejected and deferred are reached only by
    any-stage transitions, so they are not forward stages.
    """
    forward = set()
    for record in workflow["transitions"].values():
        goes_to = record.get("goes_to")
        if goes_to is None:
            continue
        specific = any(
            "stage" in p
            for condition in record["requires"]
            for p in condition
        )
        if specific:
            forward.add(goes_to)
    return forward


def available_transitions(workflow, stage, modified=False):
    """Transitions available from (stage, modified), in file order.

    Each returned record is the transition's parsed record with
    its "name" added. A transition is available when any of its
    requires conditions matches. An unknown stage raises
    ValueError — the stage comes from the evaluation's
    thread_stage, so it must be one the workflow defines.
    """
    if stage not in workflow["states"]:
        raise ValueError(
            f"unknown workflow stage {stage!r}; "
            f"known stages are {sorted(workflow['states'])}"
        )
    out = []
    for name, record in workflow["transitions"].items():
        if _matches(record["requires"], stage, modified):
            out.append({"name": name, **record})
    return out


def next_step(workflow, stage, modified=False):
    """The next step for a thread at (stage, modified).

    Returns {"kind": "action", "transition": record} when the
    pipeline's next step is unambiguous, {"kind": "decision",
    "options": [records]} when the thread awaits a judgment,
    and {"kind": "terminal", "stage": stage, "options": []}
    when the pipeline has nothing further for it. "options" is
    every available transition, in file order; a single-action
    "transition" is the record (with "name") of the step to take.
    """
    available = available_transitions(workflow, stage, modified)
    forward = _forward_stages(workflow)
    forward_available = [
        t for t in available
        if t.get("goes_to") in forward
    ]
    if not forward_available:
        return {"kind": "terminal", "stage": stage, "options": []}
    if len(forward_available) == 1 and stage not in JUDGMENT_STAGES:
        return {"kind": "action", "transition": forward_available[0]}
    return {"kind": "decision", "options": available}
