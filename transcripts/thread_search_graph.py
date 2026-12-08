from __future__ import annotations
import json
import time
import uuid

from typing import Protocol, TypedDict, Optional

from langgraph.graph import StateGraph, END

# ============================================================
# State
# ============================================================

class IdeationState(TypedDict):

    transcript_id: str

    transcript_meta: dict

    active_turn_ids: list[int]

    rejected_turn_ids: list[int]

    frontier: list[dict]

    generator_name: str

    selected_action: dict

    selected_action_reason: str

    candidate_threads: list[dict]

    viable_threads: list[dict]

    failed_candidates: list[dict]

    action_history: list[dict]

    yield_baseline: int

    search_budget: int

    completed: bool

    completed_reason: Optional[str]



# ============================================================
# Graph
# ============================================================

class ThreadSearchGraph:

    def __init__(
        self,
        llm,
        generators,
        thread_planner,
        thread_scorer,
        get_transcript,
        get_threads,
        save_threads,
        fs,
        graph_dir,
        config=None,
    ):

        self.llm = llm

        self.generators = {
            g.name: g
            for g in generators
        }

        self.thread_planner = thread_planner

        self.thread_scorer = thread_scorer

        self.get_transcript = get_transcript
        self.get_threads = get_threads
        self.save_threads = save_threads

        self.fs = fs

        self.graph_dir = graph_dir

        self.dpath_state = (
            f"{graph_dir}/state"
        )

        self.fs.ensure_dir(
            self.dpath_state
        )

        self.config = (
            config or {}
        )

        threshold = (config or {}).get("viability_threshold", 5)
        
        if not isinstance(threshold, (int, float)):
            raise ValueError(f"viability_threshold must be a number, got {threshold!r}")
        self.viability_threshold = threshold


        self.graph = (
            self._build_graph()
        )
        
    @staticmethod
    def _globally_exhausted(history, window=2, baseline=0):
        window = max(1, window)
        yields = ThreadPlanner._per_action_yields(history)
        generate_yields = [
            y for i, (h, y) in enumerate(zip(history, yields))
            if i >= baseline
            and h.get("action", {}).get("type") == "generate"
            and not (h.get("threads_all", 0) == 0 and h.get("threads_failed", 0) > 0)
        ]
        return len(generate_yields) >= window and all(y == 0 for y in generate_yields[-window:])



    # ========================================================
    # public api
    # ========================================================
    
    def run(self, transcript_id, search_budget=5, fresh=False, reset_yield=False):
        
        transcript, transcript_meta = self.get_transcript(transcript_id)
    
        state = None if fresh else self._load_latest_state(transcript_id)
        
        if state is not None and state.get("transcript_id") == transcript_id:

                        
            # Resume: the source wins for content, the snapshot wins for progress.
            # No candidate subtraction here — rejected turns already left
            # active_turn_ids via update_state before the snapshot was written.
            known = {turn["id"] for turn in transcript}
            state["active_turn_ids"] = [
                tid for tid in state["active_turn_ids"] if tid in known
            ]
            
            state["search_budget"] = None if search_budget == "auto" else search_budget

            # A resumed run is no longer completed, whatever the snapshot
            # says — the planner re-checks every completion condition and
            # re-completes if one still holds.
            state["completed"] = False
            state["completed_reason"] = None

            if reset_yield:
                # Reset the yield window: only generate actions taken after
                # this point count toward yield_exhausted, so a resumed
                # yield_exhausted run does not immediately re-complete.
                state["yield_baseline"] = len(state.get("action_history", []))

            return self._invoke_watching(state)
    
        # Fresh run: seed active turns from the transcript minus turns
        # already used by saved threads.
        existing_threads = self.get_threads(filter={"transcript_id": transcript_id})
        used = set()
        
        for thread in existing_threads:
            used.update(c["id"] for c in thread["dialogue"])

        active_turn_ids = [t["id"] for t in transcript if t["id"] not in used]

        frontier = []

        for generator_name in self.generators.keys():

            to_add = [{
                'type':'generate',
                'generator':str(generator_name),
            }]

            frontier.extend(to_add)

        frontier.extend([{"type": "rescore"}])
    
        initial_state = {
            "transcript_id": transcript_id,
            "transcript_meta": transcript_meta,
            "active_turn_ids": active_turn_ids,
            "rejected_turn_ids": [],
            "frontier": frontier,
            "selected_action": None,
            "selected_action_reason": None,
            "generator_name": None,
            "candidate_threads": [],
            "viable_threads": [],
            "failed_candidates": [],
            "action_history": [],
            "yield_baseline": 0,
            "search_budget": None if search_budget == "auto" else search_budget,
            "completed": False,
            "completed_reason":None,
        }
        return self._invoke_watching(initial_state)
        
    def _load_latest_state(self, transcript_id):
        path = f"{self.dpath_state}/{transcript_id}.json"
        try:
            return self.fs.read_json(path)
        except FileNotFoundError:
            return None
    
    def _invoke_watching(self, state):
        """Run the graph, logging each node's update and timing as it executes.
    
        stream_mode=["updates", "values"] yields (mode, data) tuples:
        updates give (node, change) per step for logging; the last values
        event is the full final state, so this returns exactly what
        graph.invoke would.
        """
        final_state = None
        step = 0
        start = last = time.time()
        for mode, data in self.graph.stream(state, stream_mode=["updates", "values"]):
            if mode == "updates":
                for node, update in data.items():
                    step += 1
                    if update is None:
                        # A node that returned None. Log it and move on —
                        # the node name tells you where to look.
                        print(f"[{step}][{node}] +{time.time() - last:.2f}s (no update)",
                              flush=True)
                        last = time.time()
                        continue
                    summary = {
                        k: (len(v) if isinstance(v, list) else v)
                        for k, v in update.items()
                    }
                    print(f"[{step}][{node}] +{time.time() - last:.2f}s {summary}",
                          flush=True)
                    last = time.time()
            else:
                final_state = data

        if final_state is None:
            raise RuntimeError("graph stream produced no state")
        print(f"[done] total {time.time() - start:.2f}s", flush=True)
        return final_state


    # ========================================================
    # nodes
    # ========================================================

    def planner_node(self, state):

        history = state['action_history']
        
        if state.get("search_budget") is not None and state["search_budget"] <= 0:
            return {"completed": True, "completed_reason": "budget_exhausted"}
        if not state["active_turn_ids"]:
            return {"completed": True, "completed_reason": "no_active_turns"}
        if not state["frontier"]:
            return {"completed": True, "completed_reason": "frontier_empty"}

        fail_window = self.config.get("max_consecutive_score_failures", 2)
        recent_generate = [h for h in history if h.get("action", {}).get("type") == "generate"][-fail_window:]
        if (
            len(recent_generate) >= fail_window
            and all(h.get("threads_all", 0) == 0 and h.get("threads_failed", 0) > 0 for h in recent_generate)
        ):
            return {"completed": True, "completed_reason": "scoring_failed"}


        history = state.get("action_history", [])
        if self._globally_exhausted(
            history,
            window=self.config.get("auto_window", 2),
            baseline=state.get("yield_baseline", 0),
        ):
            return {"completed": True, "completed_reason": "yield_exhausted"}
        safety_cap = self.config.get("auto_safety_cap", 500)
        if safety_cap is not None and len(history) >= safety_cap:
            return {"completed": True, "completed_reason": "safety_cap_reached"}



        decision = self.thread_planner.choose_action(
            state,
            self.generators,
            self.llm,
            viability_criteria=self.config.get('viability_criteria')
        )
        
        
        if decision['action'] in state['frontier']:
            selected_action = decision['action']
            selected_action_reason = decision['reason']
        
        else:
        
            selected_action = (
                state["frontier"][0]
            )
            selected_action_reason='fallback'
            
        

        return {
            "selected_action":
                selected_action,
            "selected_action_reason":
            selected_action_reason,
        }

    def execute_action_node(
        self,
        state,
    ):

        action = state[
            "selected_action"
        ]

        if (
            action["type"]
            == "generate"
        ):
            generator_name = action['generator']

            generator = self.generators[generator_name]

            threads = (
                generator._extract_candidates(
                    transcript_id=state[
                        "transcript_id"
                    ],
                    active_turn_ids=state[
                        "active_turn_ids"
                    ],
                )
            )

            return {
                "candidate_threads":
                    threads
            }

        if (
            action["type"]
            == "rescore"
        ):

            threads = []

            for thread in state[
                "viable_threads"
            ]:

                thread = dict(thread)

                thread[
                    "rescored"
                ] = True

                threads.append(
                    thread
                )

            return {
                "candidate_threads":
                    threads
            }

        raise ValueError(
            f"Unknown action: {action}"
        )
        
    def evaluate_node(self, state):

        viability_threshold = self.viability_threshold
        action = state['selected_action']
        transcript_id = state['transcript_id']
        
        generator = self.generators[action['generator']] if action['type'] == 'generate' else None

                
        scored = []
        failed_turn_ids = set()
        score_failed = []
        for thread in state["candidate_threads"]:

            if action['type'] == 'rescore':
                # Already validated: rescore re-scores, it does not re-validate.
                validation_response = [thread]
            else:
                validation_response = generator._validate_candidate(transcript_id, thread)

            if validation_response:
                thread_validated = validation_response[0]
                
                try:
                    score_dict = self.thread_scorer.score(thread_validated, self.llm)
                except ValueError as e:
                    score_failed.append({
                        "thread_id": thread_validated.get("id"),
                        "turn_ids": [c["id"] for c in thread_validated.get("dialogue", [])],
                        "error": str(e),
                    })
                    print(f"[evaluate] scoring failed, thread kept active: {thread_validated.get('id')}: {e}")
                    continue

                thread_validated.update(score_dict)
                scored.append(thread_validated)

            else:
                failed_turn_ids.update(c["id"] for c in thread["dialogue"])


        # The store is an upsert store: persist everything scored, including
        # threads that dropped below threshold, so no stale scores remain.
        if scored:
            self.save_threads(scored)

        # evaluate_node — replaces the hardcoded 5
        viable = [
            t for t in scored if t["score"] >= viability_threshold
        ]

        merged = {t["id"]: t for t in state["viable_threads"]}
        # Retraction: a rescored thread that no longer passes leaves the set.
        if state["selected_action"]["type"] == "rescore":
            failed_ids = {t["id"] for t in scored if t["score"] < viability_threshold}
            merged = {k: v for k, v in merged.items() if k not in failed_ids}
        for t in viable:
            merged[t["id"]] = t
            
        rejected_turn_ids = list(state.get("rejected_turn_ids", []))
        if action["type"] == "generate":
            # Rejected = validation failures + scored-but-below-threshold.
            # Rescore is excluded: retraction already handles dropped threads.
            viable_ids = {t["id"] for t in viable}
            rejected_this_round = set(failed_turn_ids)
            rejected_this_round.update(
                c["id"]
                for t in scored
                if t["id"] not in viable_ids
                for c in t["dialogue"]
            )
            rejected_turn_ids = sorted(set(rejected_turn_ids) | rejected_this_round)
        
        return {
            "viable_threads": list(merged.values()),
            "rejected_turn_ids": rejected_turn_ids,
            "failed_candidates": score_failed,
        }



    def update_state_node(self, state):
        
        history = list(state["action_history"])
        
        history.append({
            "id":len(history),
            "ts": time.time(),
            "action": state["selected_action"],
            "action_reason":state["selected_action_reason"],
            "threads_viable": len(state["viable_threads"]),
            "threads_failed": len(state.get("failed_candidates", [])),
            "threads_all":len(state["candidate_threads"]),
        })
    
        # Turns from newly accepted threads leave the searchable frontier.
        used_turn_ids = set()
        for thread in state["viable_threads"]:
            used_turn_ids.update(c['id'] for c in thread['dialogue'])
        
        # Rejected turns leave active too, or the next iteration
        # re-extracts the same dead candidates.
        used_turn_ids.update(state.get("rejected_turn_ids", []))
    
        active_turn_ids = [
            t for t in state["active_turn_ids"]
            if t not in used_turn_ids
        ]

    
        return {
            "action_history": history,
            "active_turn_ids": active_turn_ids,
            "search_budget": (
                state["search_budget"] - 1
                if state.get("search_budget") is not None
                else None
            )
        }

    def persist_node(self, state):
        snapshot = {k: v for k, v in state.items() if k != "transcript"}
        snapshot["timestamp"] = time.time()
        self.fs.write_json(
            f"{self.dpath_state}/{state['transcript_id']}.json",
            snapshot,
        )
        return {}


    def route(
        self,
        state,
    ):

        if state["completed"]:
            return END

        return "execute_action"

    # ========================================================
    # graph build
    # ========================================================

    def _build_graph(
        self,
    ):

        builder = StateGraph(
            IdeationState
        )

        builder.add_node(
            "planner",
            self.planner_node,
        )

        builder.add_node(
            "execute_action",
            self.execute_action_node,
        )

        builder.add_node(
            "evaluate",
            self.evaluate_node,
        )

        builder.add_node(
            "update_state",
            self.update_state_node,
        )

        builder.add_node(
            "persist",
            self.persist_node,
        )
        
        builder.set_entry_point("planner")
        
        builder.add_conditional_edges(
            "planner",
            self.route,
            {
                "execute_action": "execute_action",
                END: END,
            },
        )
        
        builder.add_edge("execute_action", "evaluate")
        builder.add_edge("evaluate", "update_state")
        builder.add_edge("update_state", "persist")
        builder.add_edge("persist", "planner")


        return builder.compile()




class ThreadPlanner:

    @classmethod
    def _span(cls, turn_ids):
        """'turns 3-5' for a contiguous span, else 'turns 3, 7, 9'."""
        ids = sorted(turn_ids)
        if not ids:
            return "turns ?"
        if len(ids) > 1 and ids == list(range(ids[0], ids[-1] + 1)):
            return f"turns {ids[0]}-{ids[-1]}"
        return "turns " + ", ".join(str(i) for i in ids)

    @classmethod
    def _excerpt(cls, dialogue, max_chars):
        """Speaker-prefixed text of dialogue records, truncated."""
        text = " | ".join(
            f"{r.get('speaker', '?')}: {r.get('content', '')}"
            for r in (dialogue or [])
        )
        return text[:max_chars] + ("..." if len(text) > max_chars else "")

    @classmethod
    def _action_label(cls, action):
        action = action or {}
        if action.get("type") == "generate":
            return f"generate/{action.get('generator', '?')}"
        return action.get("type", "?")

    @classmethod
    def _viable_of(cls, entry):
        # New format carries threads_viable; fall back to the old
        # viable_threads key for entries written before the change.
        return entry.get("threads_viable", entry.get("viable_threads", 0))

    @classmethod
    def _turn_ids_of(cls, thread):
        dialogue = thread.get("dialogue", [])
        return thread.get("turn_ids") or [
            r.get("id") for r in dialogue if "id" in r
        ]

    @classmethod
    def _per_action_yields(cls, history):
        """Per-action yield from cumulative threads_viable, differenced
        against the previous entry by id (falls back to list position
        when ids are absent). A missing predecessor id falls back to a
        0 baseline, which overstates that entry's yield — history is the
        full list in state, so gaps shouldn't occur."""
        by_id = {e["id"]: cls._viable_of(e) for e in history
                 if e.get("id") is not None}
        yields = []
        for i, entry in enumerate(history):
            current = cls._viable_of(entry)
            eid = entry.get("id")
            if eid is not None:
                previous = by_id.get(eid - 1, 0)
            else:
                previous = cls._viable_of(history[i - 1]) if i > 0 else 0
            yields.append(current - previous)
        return yields

    @classmethod
    def _render_history(cls, history, limit):
        lines = [f"Recent history (last {limit}):"]
        window = history[-limit:]
        window_yields = cls._per_action_yields(history)[-limit:]
        if not window:
            lines.append("- none yet")
        for entry, yielded in zip(window, window_yields):
            lines.append(
                f"- {cls._action_label(entry.get('action'))} -> "
                f"{yielded} viable of {entry.get('threads_all', 0)} scored"
            )
        return "\n".join(lines)

    @classmethod
    def _render_performance(cls, history, generator_names, previews=None):
        all_yields = cls._per_action_yields(history)
        by_gen = {}
        by_gen_scored = {}
        for entry, yielded in zip(history, all_yields):
            action = entry.get("action") or {}
            if action.get("type") == "generate":
                name = action.get("generator")
                by_gen.setdefault(name, []).append(yielded)
                by_gen_scored[name] = (
                    by_gen_scored.get(name, 0) + (entry.get("threads_all") or 0)
                )
        preview_counts = (
            {name: len(cands) for name, cands in cls._normalize_previews(previews).items()}
            if previews is not None
            else None
        )
        lines = ["Generator performance (computed from recent history):"]
        if not generator_names:
            lines.append("- no generators registered")
        for name in generator_names:
            yields = by_gen.get(name, [])
            if not yields:
                lines.append(f"- {name}: no runs yet")
                continue
            recent = yields[-3:]
            recent_avg = sum(recent) / len(recent)
            if len(yields) < 2:
                trend = "no trend yet"
            else:
                prior_avg = sum(yields[:-1]) / len(yields[:-1])
                trend = (
                    "rising" if yields[-1] > prior_avg
                    else "falling" if yields[-1] < prior_avg
                    else "steady"
                )
            parts = [
                f"{len(yields)} run{'s' if len(yields) != 1 else ''}",
                f"last run {yields[-1]} viable",
                f"recent avg {recent_avg:.1f} viable/run",
            ]
            scored_total = by_gen_scored.get(name, 0)
            if scored_total:
                parts.append(
                    f"{sum(yields) / scored_total:.2f} viable per scored"
                )
            if preview_counts is not None:
                parts.append(
                    f"{preview_counts.get(name, 0)} candidates previewed this round"
                )
            parts.append(f"trend {trend}")
            lines.append(f"- {name}: " + ", ".join(parts))
        return "\n".join(lines)

    @classmethod
    def _normalize_previews(cls, previews):
        """Accept {generator: [preview, ...]} or a flat list of previews
        (grouped by each preview's 'generator')."""
        if not previews:
            return {}
        if isinstance(previews, dict):
            return previews
        grouped = {}
        for preview in previews:
            grouped.setdefault(preview.get("generator", "?"), []).append(preview)
        return grouped

    @classmethod
    def _render_previews(cls, previews, per_generator, max_chars):
        grouped = cls._normalize_previews(previews)
        if not grouped:
            return "Candidate excerpts (pre-validation): none supplied."
        lines = ["Candidate excerpts (pre-validation, not yet scored):"]
        for generator, candidates in grouped.items():
            lines.append(f"- {generator}:")
            for preview in candidates[:per_generator]:
                dialogue = preview.get("dialogue", [])
                speakers = []
                for record in dialogue:
                    speaker = record.get("speaker")
                    if speaker and speaker not in speakers:
                        speakers.append(speaker)
                speaker_note = (
                    f" (speakers: {', '.join(speakers)})" if speakers else ""
                )
                lines.append(
                    f"  * {cls._span(cls._turn_ids_of(preview))}{speaker_note}: "
                    f"{cls._excerpt(dialogue, max_chars)}"
                )
        return "\n".join(lines)

    @classmethod
    def _render_validated(cls, viable_threads, limit, max_chars):
        if not viable_threads:
            return "Validated threads so far: none."
        lines = ["Validated threads so far (most recent):"]
        for thread in viable_threads[-limit:]:
            score = thread.get("score")
            score_note = f", score {score}" if score is not None else ""
            quote = thread.get("quote")
            dialogue = thread.get("dialogue", [])
            text = quote if quote else cls._excerpt(dialogue[:1], max_chars)
            lines.append(
                f"- [{thread.get('generator', '?')}] "
                f"{cls._span(cls._turn_ids_of(thread))}{score_note}: {text}"
            )
        return "\n".join(lines)
    
    @classmethod
    def _generator_order(cls, names, history):
        """Deterministic rotation of generator names by history length.
    
        k = len(history) % len(names); order = names[k:] + names[:k].
        Prompts stay a deterministic function of state, so re-running the
        same state reproduces the same prompt — rotation removes the
        systematic primacy bias of a fixed order without introducing
        randomness. With two generators this is plain alternation.
        History is already persisted in state, so rotation survives resume
        with no new state key.
        """
        if not names:
            return []
        k = len(history) % len(names)
        return names[k:] + names[:k]
    
    @classmethod
    def _ordered_frontier(cls, frontier, order):
        """Frontier actions in generator order: generate actions ranked by
        order (unknown generators stable at the end of the generate group),
        non-generate actions (e.g. rescore) last, in frontier order. The
        action dicts themselves are unchanged — rotation reorders the
        display only, never action identity."""
        rank = {name: i for i, name in enumerate(order)}
        def key(action):
            action = action or {}
            if action.get("type") == "generate":
                return (0, rank.get(action.get("generator"), len(order)))
            return (1, 0)
        return sorted(frontier, key=key)
    
    
        
    @classmethod
    def build_planner_prompt(
        cls, state, generators=None, previews=None,
        viability_criteria=None,
        history_limit=5, excerpts_per_generator=2,
        excerpt_chars=300, validated_limit=5):
    
        """Build the planner prompt deterministically. No LLM math happens
        here: every figure below is computed in code before prompting.
    
        Per-generator sections (performance, previews, available actions)
        are shown in an order rotated deterministically by
        len(action_history) % len(generators), so no generator
        systematically benefits from list position. Rotation changes
        display order only: the action dicts are identical, history and
        validated threads stay chronological, and choose_action's
        frontier-membership check is order-independent.
    
        Inputs:
        - state: the graph state (transcript_id, active_turn_ids, frontier,
          action_history, viable_threads).
        - generators: names of all registered generators, for the
          performance section (untried ones show as 'no runs yet'). Falls
          back to generators seen in history/previews.
        - previews: {generator: [preview, ...]} (or a flat list of previews
          with a 'generator' key). Each preview is a thread-like dict with
          turn_ids (or dialogue) and dialogue records. None = no excerpts.
        - viability_criteria: the scorer's rubric text. Pass the single
          source of truth shared with the scorer; None renders a loud
          placeholder instead of silently omitting the section.
    
        action_history entries carry threads_viable as the cumulative
        viable total (differenced in code into per-action yields) and
        threads_all as the per-action scored count.
        """
        history = state.get("action_history", [])
        viable = state.get("viable_threads", [])
    
        if generators is None:
            seen = []
            for entry in history:
                action = entry.get("action") or {}
                if action.get("type") == "generate" and action.get("generator") not in seen:
                    seen.append(action.get("generator"))
            for name in cls._normalize_previews(previews):
                if name not in seen:
                    seen.append(name)
            generators = seen
    
        order = cls._generator_order(generators, history)
        if previews is None:
            ordered_previews = None
        else:
            grouped = cls._normalize_previews(previews)
            ordered_previews = {
                name: grouped[name] for name in order if name in grouped
            }
            for name, cands in grouped.items():
                if name not in ordered_previews:
                    ordered_previews[name] = cands
    
        if viability_criteria:
            criteria_section = "What makes a thread viable:\n" + viability_criteria
        else:
            criteria_section = (
                "What makes a thread viable:\n"
                "[No viability criteria configured: pass the scorer's rubric "
                "text as viability_criteria.]"
            )
    
        total = state.get("total_turns")
        turns_line = (
            f"- Turns: {len(state.get('active_turn_ids', []))} of {total} still active"
            if total is not None
            else f"- Turns still active: {len(state.get('active_turn_ids', []))}"
        )
    
        meta = state.get("transcript_meta") or {}
        title = meta.get("title") or state.get("transcript_id", "unknown")
    
        search_state = (
            "Search state:\n"
            f"- Transcript: {title}\n"
            f"{turns_line}\n"
            f"- Validated threads: {len(viable)}"
        )
    
        actions = (
            "Available actions (copy one exactly):\n"
            "```json\n"
            f"{json.dumps(cls._ordered_frontier(state.get('frontier', []), order), indent=2)}\n"
            "```"
        )
    
        output_contract = (
            """Output: 
            Respond with JSON:
            {{
              "action": "one of the actions above, exactly",
              "reason": "1-2 sentences: which evidence drove this choice"
            }}\n"""
            "Rules:\n"
            "- Copy the action exactly from the list above; do not invent "
            "generators or actions.\n"
            "- Candidate excerpts are pre-validation: promising does not mean "
            "they will pass validation.\n"
            "- Do not invent figures; use only the figures given above.\n"
            "- a generator with no runs yet has unknown performance, judge it by its excerpts\n"
            "- be exploratory \n"
        )
    
        sections = [
            "You are choosing the next search action over a transcript.\n"
            "Objective: choose the next action most likely to yield "
            "high-quality validated threads.",
            criteria_section,
            search_state,
            cls._render_history(history, history_limit),
            cls._render_performance(history, order, ordered_previews),
            cls._render_previews(ordered_previews, excerpts_per_generator, excerpt_chars),
            cls._render_validated(viable, validated_limit, excerpt_chars),
            actions,
            output_contract,
        ]
        return "\n\n".join(sections)


    @classmethod
    def _coerce_action(cls, action):
        """Normalize a planner-returned action to a dict when possible.

        Structured output may nest the action as an object; a model may
        also return it as a JSON string. Anything else passes through
        and fails the frontier-membership check loudly in choose_action.
        """
        if isinstance(action, dict):
            return action
        if isinstance(action, str):
            try:
                return json.loads(action)
            except ValueError:
                return action
        return getattr(action, "__dict__", action)

    @classmethod
    def choose_action(cls, state, generators, llm_call, previews=None,
                       viability_criteria=None,
                       history_limit=5, excerpts_per_generator=2,
                       excerpt_chars=300, validated_limit=5):
        """Build previews, prompt the planner, and return a validated action.

        Inputs:
        - state: the graph state (transcript_id, active_turn_ids, frontier,
          action_history, viable_threads).
        - generators: {name: generator} (a list of generators is also
          accepted and keyed by .name). Used to extract previews and to
          list names in the prompt.
        - llm_call: callable taking the prompt string and returning the
          planner's response — a JSON string, a dict, or a structured
          object with action/reason attributes.
        - previews: {generator: [preview, ...]} (or a flat list). When
          None, previews are extracted from every generator over the
          state's active turns.
        - viability_criteria, history_limit, excerpts_per_generator,
          excerpt_chars, validated_limit: passed through to
          build_planner_prompt.

        Returns {"action", "reason", "prompt", "previews",
        "action_llm_response"} where "action" is the frontier's own entry
        (not the model's copy), so downstream code always sees exactly a
        frontier action.

        Raises ValueError, with the raw response attached, when the
        response is not a JSON object, the action is not exactly one of
        the frontier actions, or the reason is missing or not a string.
        There is no fallback to frontier[0]: a malformed planner output
        must fail loudly, never silently.
        """
        if not isinstance(generators, dict):
            generators = {g.name: g for g in generators}
        if previews is None:
            transcript_id = state["transcript_id"]
            active = state.get("active_turn_ids")
            previews = {
                name: gen._extract_candidates(
                    transcript_id, active_turn_ids=active
                )
                for name, gen in generators.items()
            }
        prompt = cls.build_planner_prompt(
            state,
            generators=list(generators),
            previews=previews,
            viability_criteria=viability_criteria,
            history_limit=history_limit,
            excerpts_per_generator=excerpts_per_generator,
            excerpt_chars=excerpt_chars,
            validated_limit=validated_limit,
        )
        response = llm_call(prompt)
        if isinstance(response, str):
            try:
                parsed = json.loads(response)
            except ValueError as e:
                raise ValueError(
                    f"planner response is not valid JSON: {e} "
                    f"(raw response: {response!r})"
                ) from e
            raw = parsed
        elif isinstance(response, dict):
            parsed = response
            raw = response
        else:
            parsed = {
                "action": getattr(response, "action", None),
                "reason": getattr(response, "reason", None),
            }
            raw = getattr(response, "__dict__", parsed)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"planner response must be a JSON object, got {response!r}"
            )
        action = cls._coerce_action(parsed.get("action"))
        frontier = state.get("frontier", [])
        for candidate in frontier:
            if candidate == action:
                chosen = candidate
                break
        else:
            raise ValueError(
                f"planner action not in frontier: {action!r} "
                f"(raw response: {raw!r})"
            )
        reason = parsed.get("reason")
        if not isinstance(reason, str):
            raise ValueError(
                f"planner reason must be a string, got {reason!r} "
                f"(raw response: {raw!r})"
            )
        return {
            "action": chosen,
            "reason": reason,
            "prompt": prompt,
            "previews": previews,
            "action_llm_response": raw,
        }




# ============================================================
# toy implementations
# ============================================================



class ThreadScorer:
    """Score a validated thread against a project's characteristics dictionary.

    Instance-based: constructed with a project's characteristics dict
    (each entry {polarity, weight, description, examples}). The LLM
    judges each characteristic as named — true when it is present in
    the thread, false when it is not. The code turns those booleans
    into points using polarity: a positive contributes its weight when
    true; a negative contributes its weight when false (the absence
    scores). score_elements stores the RAW booleans as judged (the
    evaluation signal); score_breakdown shows the adjusted points.
    The total is rescaled to a 10-point scale (score_multiplier =
    10 / sum of weights), so the maximum score is always 10 no matter
    how many characteristics a project's dictionary has.
    """

    SCORER_VERSION = 1

    def __init__(self, characteristics):
        """characteristics: dict of name -> {polarity, weight, description,
        examples, rejection_reason, rejection_description}. The rejection
        fields are optional here (the loader requires them, but a
        hand-built dict may omit them) and are ignored for scoring.
        Validated here, loud: a malformed entry fails at construction,
        not at scoring time."""
        if not isinstance(characteristics, dict) or not characteristics:
            raise ValueError(
                f"characteristics must be a non-empty dict, got {characteristics!r}"
            )
        for name, entry in characteristics.items():
            if not isinstance(entry, dict):
                raise ValueError(
                    f"characteristic {name!r} must be a dict, got {entry!r}"
                )
            allowed = {"polarity", "weight", "description", "examples",
                       "rejection_reason", "rejection_description"}
            if (not {"polarity", "weight", "description", "examples"} <= set(entry)
                    or not set(entry) <= allowed):
                raise ValueError(
                    f"characteristic {name!r} needs polarity, weight, description "
                    f"and examples (plus optional rejection_reason/rejection_description), "
                    f"got {sorted(entry)}"
                )
            if entry["polarity"] not in ("positive", "negative"):
                raise ValueError(
                    f"characteristic {name!r} polarity must be positive/negative, "
                    f"got {entry['polarity']!r}"
                )
            if (not isinstance(entry["weight"], int)
                    or isinstance(entry["weight"], bool)
                    or entry["weight"] <= 0):
                raise ValueError(
                    f"characteristic {name!r} weight must be a positive integer, "
                    f"got {entry['weight']!r}"
                )
            if not isinstance(entry["description"], str) or not entry["description"].strip():
                raise ValueError(
                    f"characteristic {name!r} description must be a non-empty string"
                )
            if (not isinstance(entry["examples"], list) or not entry["examples"]
                    or not all(isinstance(e, str) and e.strip() for e in entry["examples"])):
                raise ValueError(
                    f"characteristic {name!r} examples must be a non-empty list of strings"
                )
            for rkey in ("rejection_reason", "rejection_description"):
                if rkey in entry and (not isinstance(entry[rkey], str) or not entry[rkey].strip()):
                    raise ValueError(
                        f"characteristic {name!r} {rkey} must be a non-empty string"
                    )
        self.characteristics = characteristics
        # Rescale the raw total (sum of weights) to a 10-point scale, so
        # the maximum score is always 10 regardless of the dictionary.
        self.max_raw_score = sum(
            entry["weight"] for entry in characteristics.values()
        )
        self.score_multiplier = 10 / self.max_raw_score

    def render_score_criteria(self, show_weights=True):
        """One line per characteristic, for the planner's viability_criteria
        (show_weights=True) and the scorer prompt (show_weights=False).
        Single source of truth, not two texts."""
        lines = []
        for name, entry in self.characteristics.items():
            suffix = f", {entry['weight']} points" if show_weights else ""
            lines.append(
                f"- {name} ({entry['polarity']}{suffix}): {entry['description']}"
            )
            lines.append(f"  Examples: {'; '.join(entry['examples'])}")
        return "\n".join(lines)

    def score_thread_elements(self, elements):
        """Score a thread from its characteristic booleans (raw, as judged).

        elements: dict of characteristic name -> bool, with every
        characteristic present. Returns (score, breakdown), where
        breakdown maps each characteristic to the points it contributed.
        A characteristic contributes its weight when the answer matches
        its polarity: true for a positive, false for a negative.
        Both the total and the breakdown are rescaled by score_multiplier
        so the maximum total is always 10; values are rounded to 2
        decimals for readability.

        Raises ValueError on a non-dict input, a missing characteristic,
        an unknown characteristic, or a non-bool value — a malformed
        scorer output must fail loudly, never default. The caller
        attaches the raw LLM output to the error.
        """
        if not isinstance(elements, dict):
            raise ValueError(f"score elements must be a dict, got {elements!r}")
        for name in self.characteristics:
            if name not in elements:
                raise ValueError(f"missing score element: {name}")
        for name in elements:
            if name not in self.characteristics:
                raise ValueError(f"unknown score element: {name}")
            if not isinstance(elements[name], bool):
                raise ValueError(
                    f"score element {name} must be bool, got {elements[name]!r}"
                )
        raw_breakdown = {}
        for name, entry in self.characteristics.items():
            matches = elements[name] if entry["polarity"] == "positive" else not elements[name]
            raw_breakdown[name] = entry["weight"] if matches else 0
        raw_score = sum(raw_breakdown.values())
        breakdown = {
            name: round(pts * self.score_multiplier, 2)
            for name, pts in raw_breakdown.items()
        }
        return round(raw_score * self.score_multiplier, 2), breakdown

    def build_score_prompt(self, thread, excerpt_chars=None):
        """Build the scorer prompt for one validated thread.

        Deterministic: the thread text and the characteristic definitions
        are rendered in code; the LLM only returns reasons and booleans,
        and score_thread_elements does the math. Weights are deliberately
        not shown — the scorer judges each characteristic on its definition
        only, and a point value could bias the judgment. No generator label
        either, so the score judges content, not pedigree.

        For each characteristic the prompt asks for a reason field first,
        then the boolean field. Reason-first matters: with structured
        output, generation follows schema field order, so a reason written
        after its boolean would rationalize a choice already made, while a
        reason written before it is reasoning the boolean is conditioned on.
        Reasons are short evidence phrases, stored separately; scoring uses
        the booleans only.

        Inputs:
        - thread: a validated thread dict with dialogue records
          (id/speaker/content) and, when present, an extracted quote.
        - excerpt_chars: truncate the rendered dialogue to this many
          characters (None = full dialogue).

        Output: a prompt string asking for JSON with exactly one reason
        field and one boolean field per characteristic, nothing else.
        """
        dialogue = thread.get("dialogue", [])
        full = "\n".join(
            f"{r.get('speaker', '?')}: {r.get('content', '')}"
            for r in dialogue
        )
        if excerpt_chars is not None and len(full) > excerpt_chars:
            text = full[:excerpt_chars] + "..."
        else:
            text = full

        quote = thread.get("quote")
        quote_section = f"\n\nQuote:\n{quote}" if quote else ""

        parts = []
        for name in self.characteristics:
            parts.append(f'"{name}_reason": "<a few words of evidence>"')
            parts.append(f'"{name}": true/false')
        skeleton = "{\n  " + ",\n  ".join(parts) + "\n}"

        return (
            "Judge the thread below on each characteristic, using the "
            "definitions only. For each characteristic, answer true if it "
            "is present in the thread and false if it is not — judge each "
            "one as named.\n\n"
            "Characteristics:\n"
            f"{self.render_score_criteria(show_weights=False)}\n\n"
            "Thread dialogue:\n"
            f"{text}"
            f"{quote_section}\n\n"
            "Respond with JSON in exactly this shape, and nothing else:\n"
            f"{skeleton}\n\n"
            "Rules:\n"
            "- For each characteristic, first write its reason field: a few "
            "words of evidence for that characteristic, citing the span or "
            "fact when you can. Then write its boolean field.\n"
            "- Every boolean must be true or false — never 'maybe', a "
            "string, or a number.\n"
            "- Every field is required, even when borderline — use your best "
            "judgment, never leave one out.\n"
            "- Every field must be a \"key\": value pair — never a bare key "
            "with no value.\n"
            "- Do not add fields, explanations, or any text outside the JSON."
        )

    def _extract_elements(self, response):
        elements, reasons, missing = {}, {}, []
        for name in self.characteristics:
            if isinstance(response, dict):
                value = response.get(name)
                reason = response.get(f"{name}_reason", "")
            else:
                value = getattr(response, name, None)
                reason = getattr(response, f"{name}_reason", "")
            if not isinstance(value, bool):
                missing.append(name)
                continue
            elements[name] = value
            reasons[f"{name}_reason"] = reason
        return elements, reasons, missing

    def score(self, thread, llm_call, excerpt_chars=None):
        prompt = self.build_score_prompt(thread, excerpt_chars=excerpt_chars)
        response = llm_call(prompt)
        elements, reasons, missing = self._extract_elements(response)
        if missing:
            repair_prompt = (
                f"{prompt}\n\nYour previous response was missing a value for: {', '.join(missing)}.\n"
                "Reply with ONLY a JSON object containing just those fields, "
                'each as "<name>": true/false with its "<name>_reason" alongside it. '
                'Every field must be a "key": value pair — never a bare key.\n'
                f"Previous response: {response.__dict__ if hasattr(response, '__dict__') else response}"
            )
            response2 = llm_call(repair_prompt)
            elements2, reasons2, missing2 = self._extract_elements(response2)
            elements.update(elements2)
            reasons.update(reasons2)
            # The repair was asked for ONLY the fields missing the first
            # time, so missing2 (fields absent from response2) is expected
            # to include the fields the first response already had. What
            # matters is whether the merged elements now cover every
            # characteristic.
            still_missing = [n for n in self.characteristics if n not in elements]
            if still_missing:
                raise ValueError(
                    f"scorer failed after 2 attempts: missing {still_missing} "
                    f"(raw response: {response2.__dict__ if hasattr(response2, '__dict__') else response2})"
                )
            response = response2
        score, breakdown = self.score_thread_elements(elements)
        return {
            "score_llm_response": response.__dict__ if hasattr(response, "__dict__") else response,
            "score": score,
            "score_elements": elements,
            "score_reasons": reasons,
            "score_breakdown": breakdown,
            "score_version": self.SCORER_VERSION,
            "score_multiplier": self.score_multiplier,
        }
