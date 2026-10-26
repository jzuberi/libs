
def merge_by_speaker(rows):
    
    merged = []
    current = None

    for r in rows:
        if current is None:
            current = r.copy()
            continue

        if r["speaker_name"] == current["speaker_name"]:
            # merge text
            current["content"] += " " + r["content"]
            # update end time
            if('end_sec' in r.keys()):
                current["end_sec"] = r["end_sec"]
        else:
            merged.append(current)
            current = r.copy()

    if current:
        merged.append(current)

    # reindex ids
    for i, r in enumerate(merged, start=1):
        r["id"] = i

    return merged

def dialogue_is_question(dialogue: str, llm_call):
    """
    Classifier for whether a dialogue is an analyst question directed
    to a company representative on an earnings call, conference, or similar event.
    """

    PROMPT = f"""
You are determining whether a dialogue is a QUESTION
from an ANALYST to a COMPANY REPRESENTATIVE.

You are given the dialogue:

{dialogue}

### WHAT COUNTS AS A QUESTION

A dialogue IS a question if:

- The primary purpose is to obtain information.
- An analyst is asking management, executives, or company representatives something.
- The dialogue contains one or more direct questions.
- The dialogue is phrased as a request for explanation, clarification, outlook, expectations, reasoning, plans, performance, strategy, risks, or future developments.

Examples:
- "Can you talk about demand trends this quarter?"
- "What drove the margin improvement?"
- "How should we think about guidance next year?"
- "Could you elaborate on inventory levels?"
- "Why did revenue accelerate in Europe?"

### WHAT DOES NOT COUNT

A dialogue is NOT a question if:

- It is primarily an answer from management.
- It is commentary, narrative, or explanation without seeking information.
- It is an operator introduction or transition.
- It is a greeting, thank you, or closing remark.
- It consists mainly of statements, even if a question mark is absent or there is only a rhetorical phrase.

Examples:
- "Revenue grew 10% year over year due to strong demand."
- "Thanks for joining us today."
- "Let me provide some context on our strategy."
- "We expect margins to improve next quarter."

### TASK

Determine whether the dialogue is primarily an analyst question directed at a company representative.

Return JSON with:

{{
  "question": true or false,
  "reason": "short explanation"
}}
"""

    resp = llm_call(PROMPT)

    return {
        "question": getattr(resp, "question", False),
        "reason": getattr(resp, "reason", "")
    }


def dialogue_is_interesting(dialogue: str, llm_call):
    """
    Classifier for whether a dialogue is interesting to a general audience.
    """

    PROMPT = f"""
You are determining whether a dialogue is INTERESTING TO A GENERAL AUDIENCE.

GENERAL AUDIENCE means:
People who are not experts in any technical field.
They are interested in general topics such as consumer topics, consumer brands, future plans, innovation, etc. 
and topics that would be interesting to a general audience.

You are given the dialogue:
{dialogue}

### WHAT COUNTS AS GENERAL-INTEREST
A dialogue is general-interest if it includes ANY of the following:
- Named Entities: Consumer brands or products or people or other entities
- Interesting Topics: Fashion, Food, Technology, Sports, Politics, Society, Consumer Behavior
- Creative or interesting topics such as any innovation
- Brand messaging, marketing campaigns, or product launches
- Humor, absurdity, playful exaggeration, or quirky/memorable phrasing

### WHAT DOES NOT COUNT
A dialogue is NOT general-interest if it is:
- Focused on internal corporate mechanics or operational details
- Focused on financial metrics, margins, segment performance, or investor language
- Technical, specialized, or jargon-heavy
- Procedural or administrative (e.g., “next question please”)

### TASK
Determine whether the dialogue is interesting to a general audience.

Return JSON with:
{{
  "qualified": true or false,
  "reason": "short explanation"
}}
"""

    resp = llm_call(PROMPT)

    return {
        "qualified": getattr(resp, "qualified", False),
        "reason": getattr(resp, "reason", "")
    }

def get_record(records, key, value, unique=True):

    matches = [r for r in records if r.get(key) == value]

    if not matches:
        return None

    if unique and len(matches) > 1:
        raise ValueError(
            f"Expected exactly one record where {key!r} == {value!r}, "
            f"found {len(matches)}"
        )

    return matches[0]