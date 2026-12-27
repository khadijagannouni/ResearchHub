"""Conservative routing for explicit publication searches."""

import re


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

COUNT = (
    r"(?:[0-9]+|one|two|three|four|five|"
    r"six|seven|eight|nine|ten)"
)

VERB = (
    r"(?:find|search for|retrieve|list|show me)"
)

PAPER = r"(?:papers?|publications?|articles?)"


def explicit_catalog_request(question):

    text = question.strip()

    # Personalized, historical and complex requests
    # remain with the model-driven agent.

    if re.search(
        r"\b(?:my|mine|personalized|personalised|"
        r"unread|latest|recent|newest|compare|"
        r"full text|full-text|recommendation)\b",
        text,
        flags=re.IGNORECASE,
    ):

        return None

    # Separate the initial search request from
    # optional answer-format instructions.

    parts = re.split(
        r"[.!?]\s+",
        text,
        maxsplit=1,
    )

    first = parts[0].strip().rstrip(".!?")

    if len(parts) > 1:

        tail = parts[1].strip()

        if not re.match(
            r"^(?:give|include|provide|return|"
            r"describe|summarize|summarise)\b",
            tail,
            flags=re.IGNORECASE,
        ):

            return None

    first = re.sub(
        r"\s+(?:in|from) (?:the |our )?"
        r"(?:researchhub )?catalog$",
        "",
        first,
        flags=re.IGNORECASE,
    )

    patterns = [

        rf"^(?:please\s+)?{VERB}\s+"
        rf"(?:(?P<count>{COUNT})\s+)?"
        rf"(?:scientific\s+|research\s+)?"
        rf"{PAPER}\s+"
        rf"(?:about|on|related to)\s+"
        rf"(?P<topic>.+)$",

        rf"^(?:please\s+)?{VERB}\s+"
        rf"(?P<count>{COUNT})\s+"
        rf"(?P<topic>.+?)\s+"
        rf"{PAPER}$",

    ]

    for pattern in patterns:

        match = re.fullmatch(
            pattern,
            first,
            flags=re.IGNORECASE,
        )

        if not match:
            continue

        topic = match.group(
            "topic"
        ).strip()

        if (
            not topic
            or len(topic) > 200
            or topic.casefold() in {
                "scientific",
                "research",
                "relevant",
                "interesting",
                "some",
                "academic",
            }
        ):

            return None

        count = match.group("count")

        if count is None:

            limit = 5

        elif count.isdigit():

            limit = int(count)

        else:

            limit = NUMBER_WORDS[
                count.casefold()
            ]

        if not 1 <= limit <= 10:

            return None

        return {
            "query": topic,
            "limit": limit,
        }

    return None
