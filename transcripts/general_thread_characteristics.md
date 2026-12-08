# Thread characteristics — general (seed)

Config, not code: edit this file to change what a good thread is;
no engine code changes needed. Loaded at import time by
`transcript_discovery.py` and set as
`DiscEngineTranscript.THREAD_CHARACTERISTICS`.

This is the seed/default vocabulary. Each project engine owns its
own dictionary and overrides these class attributes with its
project-specific file (e.g. `scotus_thread_characteristics.md`).

version: 1

Format (fixed, strict — the loader fails loud on anything else):
each characteristic is a `## <name>` section with `polarity`,
`weight`, `description`, `rejection_reason`, `rejection_description`,
and one `- example:` line per example.
Polarity is `positive` or `negative`; weight is a positive
integer, magnitude = importance. A negative contributes its
weight when the LLM answers false (the absence scores).

## incoherent
- polarity: negative
- weight: 2
- description: The thread is hard to follow. The dialogue does not hang together as a coherent exchange — a viewer cannot tell what the thread is about or how the turns connect.
- rejection_reason: hard_to_follow
- rejection_description: Doesn't hold together as a coherent exchange.
- example: speakers talk past each other with no shared thread
- example: the thread jumps between unrelated points

## too_technical
- polarity: negative
- weight: 2
- description: The thread is too jargon-heavy or specialized for a general viewer. It assumes domain expertise and never explains its terms in plain language.
- rejection_reason: too_technical
- rejection_description: Too niche or jargon-heavy for a general viewer.
- example: dense statutory or legal language with no plain explanation
- example: acronyms and technical terms a lay viewer will not know

## no_details
- polarity: negative
- weight: 1
- description: The thread is vague or generic. It contains no specific facts, numbers, names, or concrete details — it could be about almost any case or company.
- rejection_reason: no_details
- rejection_description: No specific facts, numbers, names, or concrete details.
- example: all generalities, no specific fact or figure
- example: no concrete example, name, or data point anywhere in the thread

## has_engaging_quote
- polarity: positive
- weight: 2
- description: The thread contains a line worth clipping: a memorable, quotable statement that stands alone. Clip-worthy only — a merely clear or correct line does not count.
- rejection_reason: quote_weak
- rejection_description: The quote isn't worth clipping on its own.
- example: a sharp one-liner that captures the point
- example: a vivid turn of phrase a viewer would remember

## has_tension_or_turn
- polarity: positive
- weight: 1
- description: The thread has a shift, a disagreement, or a pushback — a moment where the direction changes or someone challenges what was just said. A follow-up question or mild disagreement does not count.
- rejection_reason: flat
- rejection_description: Flat — no turn, disagreement, or stakes.
- example: a justice pushes back on an advocate's claim
- example: an analyst challenges a CEO's statement

## has_notable_entity
- polarity: positive
- weight: 1
- description: The thread mentions a household-name person, company, or institution — someone or something a general viewer would recognize without explanation.
- rejection_reason: no_notable_entity
- rejection_description: No recognizable person, case, or entity.
- example: a famous justice, CEO, or public figure by name
- example: a widely recognized company or brand
