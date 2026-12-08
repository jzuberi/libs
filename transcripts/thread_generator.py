import sys
from functools import partial
sys.path.append('/Users/pense/projects/libs/transcripts/')

from transcript_tools import dialogue_is_interesting

from thread_tools import (
    gen_thread_id,
    gen_empty_thread,
    extract_quote_single_pass,
    generate_thread_title,
    run_content_generation,
    ThreadGeneratorBase,
)


class ThreadGenerator(ThreadGeneratorBase):
    """Shared base for all thread generators.

    Concrete generators subclass this directly and implement only
    _extract_candidates (plus strategy knobs). Each concrete
    generator declares its project config as class attributes:
    transcript_info_config, metakeys, sort_transcript.

    There is intentionally no generate method here. The graph calls
    _extract_candidates and _validate_candidate separately, so the
    batch orchestration (existing-thread check, tombstone write)
    lives in the disc engine's gen_threads, not in the generator.
    fpath_threads is still accepted (the parent requires it and the
    engine passes it) but no longer used by the generator itself.
    """

    id_doc_meta = [
        'generator',
    ]

    # Concrete generators override these with their project config:
    transcript_info_config = []  # [{text, key}] — context lines for the LLM
    metakeys = None  # meta keys stored on the thread; None = all of meta
    sort_transcript = False  # sort transcript records by id after fetching

    # Characteristics this generator is designed to surface, by name
    # from THREAD_CHARACTERISTICS. Metadata only — not a filter.
    # Concrete generators override. Names are provisional until the
    # Phase 1a dictionary is defined.
    target_characteristics = []

    # Title prompt overrides, bound into the title stage with partial
    # (same pattern as characteristics into dialogue_is_interesting).
    # None means the general defaults in thread_tools apply. A concrete
    # generator overrides one or both with project-specific guidance
    # and/or example titles — a good title differs by project.
    title_guidance = None
    title_examples = None

    def __init__(self, fpath_threads, datasource, llm_call, name, characteristics=None):
        super().__init__(fpath_threads, datasource, llm_call)
        self.name = name
        # The project's THREAD_CHARACTERISTICS, passed by the disc
        # engine. None falls back to the legacy general-interest
        # rubric inside dialogue_is_interesting.
        self.characteristics = characteristics
        # Built per-instance (not a class attribute) so the project's
        # characteristics can be bound into the classifier. The
        # framework calls the classifier as func(text, llm_call),
        # so the characteristics ride in via partial.
        self.stages = [
            {
                'name': 'qualified',
                'kind': 'classifier',
                'func': partial(dialogue_is_interesting, characteristics=self.characteristics),
            },
            {
                'name': 'quote',
                'kind': 'extractor',
                'func': extract_quote_single_pass,
                'residual_input': 'is_qualified_reason',
            },
            {
                # The title is a review aid, written after the quote so
                # it only exists on threads that have one. Grounded on
                # the center-of-gravity reason (the qualified stage's
                # reason), like the quote stage. Extractor, not a
                # classifier — a missing title never blocks the thread.
                'name': 'title',
                'kind': 'extractor',
                'func': partial(
                    generate_thread_title,
                    guidance=self.title_guidance,
                    examples=self.title_examples,
                ),
                'residual_input': 'is_qualified_reason',
            },
        ]

    def _get_transcript_artifacts(self, transcript_id):

        transcript, transcript_meta = self.datasource.get_transcript(
            transcript_id
        )

        transcript_meta['generator'] = self.name

        if self.sort_transcript:
            transcript = sorted(
                transcript,
                key=lambda r: r["id"]
            )

        transcript_info = ''

        for c in self.transcript_info_config:
            transcript_info += c['text'] + transcript_meta.get(c['key'], '') + '\n'

        return transcript, transcript_meta, transcript_info

    def _validate_candidate(self, transcript_id, thread_candidate, verbose=False):

        _, transcript_meta, transcript_info = self._get_transcript_artifacts(
            transcript_id,
        )

        content_gen_resp = run_content_generation(
            transcript_info,
            [thread_candidate],
            self.stages,
            self.llm_call,
            verbose=verbose
        )

        to_add = []

        for t in content_gen_resp:

            dialogue_indices = [
                c['id'] for c in t['dialogue']
            ]

            thread = gen_empty_thread(
                transcript_meta,
                self.id_doc_meta,
                transcript_id,
                metakeys=self.metakeys,
            )

            thread_id = gen_thread_id(
                dialogue_indices,
                transcript_meta,
                self.id_doc_meta,
                transcript_id
            )

            thread.update(t)
            thread['id'] = thread_id
            thread['active'] = True

            to_add.extend([thread])

        return(to_add)
