"""Compact scientific evidence and publication reference validation."""

import json
import re


MAX_TOOL_RESULT_CHARS = 4200

CITATION_PATTERN = re.compile(r"\[P(\d+)\]")


def clip(value, limit):

    if not isinstance(value, str):
        return ""

    return value.replace("\x00", " ").strip()[:limit]


def encode(value):

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def compact_publication(paper):

    record = {
        "paper_id": paper["paper_id"],
        "reference": f'P{paper["paper_id"]}',
        "title": clip(paper.get("title"), 350),
        "evidence_type": "abstract",
    }

    abstract = paper.get("abstract") or {}

    if isinstance(abstract, dict):
        text = abstract.get("text", "")
    else:
        text = abstract

    record["abstract_excerpt"] = clip(text, 450)

    if not record["abstract_excerpt"]:
        record["evidence_type"] = "title_only"

    for field in [
        "rank",
        "strategy",
        "ranking_source",
        "hybrid_score",
        "retrieval_score",
    ]:

        if field in paper:
            record[field] = paper[field]

    evidence = paper.get(
        "recommendation_evidence"
    ) or {}

    if evidence:

        record["recommendation_summary"] = clip(
            evidence.get("summary"),
            300,
        )

        record["model_contributions"] = [
            {
                "model": item["model"],
                "percentage": item[
                    "contribution_percentage"
                ],
            }
            for item in evidence.get(
                "model_contributions",
                [],
            )
        ]

    return record


def compact_result(result):

    if result.get("status") != "ok":

        return {
            "status": "error",
            "error": clip(
                result.get("error"),
                350,
            ),
        }

    name = result["tool"]
    data = result["data"]

    if name in (
        "search_catalog",
        "recommend_publications",
    ):

        key = (
            "publications"
            if name == "search_catalog"
            else "recommendations"
        )

        items = data.get(key, [])

        output = {
            "status": "ok",
            "tool": name,
            "query": data.get("query"),
            "ranking_source": data.get(
                "ranking_source"
            ),
            "retrieved_count": len(items),
            "publications": [],
            "notice": (
                "Compact evidence excerpts, "
                "not complete article texts."
            ),
        }

        for paper in items:

            candidate = compact_publication(paper)

            proposed = {
                **output,
                "publications": [
                    *output["publications"],
                    candidate,
                ],
            }

            if len(encode(proposed)) > (
                MAX_TOOL_RESULT_CHARS - 200
            ):

                candidate = {
                    "paper_id": paper["paper_id"],
                    "reference": f'P{paper["paper_id"]}',
                    "title": clip(
                        paper.get("title"),
                        220,
                    ),
                    "evidence_type": "title_only",
                }

                proposed["publications"] = [
                    *output["publications"],
                    candidate,
                ]

            if len(encode(proposed)) > (
                MAX_TOOL_RESULT_CHARS - 200
            ):
                break

            output = proposed

        output["omitted_count"] = (
            len(items)
            - len(output["publications"])
        )

        return output

    if name == "get_publication":

        paper = compact_publication(data)

        abstract = data.get("abstract") or {}

        if isinstance(abstract, dict):
            text = abstract.get("text", "")
        else:
            text = abstract

        paper["abstract_excerpt"] = clip(
            text,
            2200,
        )

        return {
            "status": "ok",
            "tool": name,
            "publications": [paper],
        }

    if name == "get_research_profile":

        interests = data.get(
            "declared_interests",
            [],
        )

        return {
            "status": "ok",
            "tool": name,
            "declared_interests": [
                clip(value, 100)
                for value in interests[:20]
            ],
            "interest_count": len(interests),
            "history_size": data.get(
                "history_size",
                0,
            ),
        }

    if name == "explain_recommendation":

        if data.get("status") != "available":

            return {
                "status": "ok",
                "tool": name,
                "evidence_status":
                    "not_currently_recommended",
                "paper_id": data.get("paper_id"),
                "notice": clip(
                    data.get("notice"),
                    400,
                ),
            }

        evidence = data.get("evidence") or {}

        return {
            "status": "ok",
            "tool": name,
            "paper_id": data["paper_id"],
            "reference": data["reference"],
            "title": clip(data.get("title"), 350),
            "evidence_type": "recommendation_evidence",
            "rank": data.get("rank"),
            "strategy": data.get("strategy"),
            "ranking_source": data.get(
                "ranking_source"
            ),
            "hybrid_score": data.get("hybrid_score"),
            "summary": clip(
                evidence.get("summary"),
                600,
            ),
            "reasons": [
                {
                    "title": clip(
                        item.get("title"),
                        100,
                    ),
                    "text": clip(
                        item.get("text"),
                        250,
                    ),
                }
                for item in evidence.get(
                    "reasons",
                    [],
                )[:4]
            ],
            "model_contributions": evidence.get(
                "model_contributions",
                [],
            ),
        }

    if name == "get_full_text":

        if data.get("status") != "available":

            return {
                "status": "ok",
                "tool": name,
                "paper_id": data["paper_id"],
                "reference": data["reference"],
                "title": clip(data.get("title"), 350),
                "evidence_type": "access_status_only",
                "article_status": "unavailable",
                "reason": clip(
                    data.get("reason"),
                    400,
                ),
                "notice": (
                    "The full article was not retrieved."
                ),
            }

        text = data.get("text", "")[:2000]

        offset = data["offset"]

        next_offset = offset + len(text)

        total = data["total_characters"]

        return {
            "status": "ok",
            "tool": name,
            "paper_id": data["paper_id"],
            "reference": data["reference"],
            "title": clip(data.get("title"), 350),
            "evidence_type": "licensed_article_excerpt",
            "text": text,
            "offset": offset,
            "next_offset": (
                next_offset
                if next_offset < total
                else None
            ),
            "total_characters": total,
            "source_url": data.get("source_url"),
            "license_url": data.get("license_url"),
            "attribution": data.get("attribution"),
            "notice": (
                "Only this article excerpt was supplied "
                "to the language model."
            ),
        }

    return {
        "status": "error",
        "error": "Unsupported evidence format.",
    }



def collect_references(result):

    records = list(
        result.get("publications", [])
    )

    if result.get("reference"):
        records.insert(0, result)

    references = {}

    for item in records:

        paper_id = item.get("paper_id")

        if (
            not isinstance(paper_id, int)
            or isinstance(paper_id, bool)
            or paper_id < 0
        ):
            continue

        reference = f"P{paper_id}"

        evidence_types = [
            item.get(
                "evidence_type",
                "unknown",
            )
        ]

        if item.get("recommendation_summary"):
            evidence_types.append(
                "recommendation_evidence"
            )

        record = {
            "reference": reference,
            "paper_id": paper_id,
            "title": item.get("title", ""),
            "evidence_types": sorted(
                set(evidence_types)
            ),
            "source_url": item.get("source_url"),
            "license_url": item.get("license_url"),
            "attribution": item.get("attribution"),
        }

        if item.get("abstract_excerpt"):

            record["abstract_excerpt"] = (
                item["abstract_excerpt"]
            )

        if item.get("text"):

            record["article_excerpt"] = item["text"]

            record["article_offset"] = item.get(
                "offset",
                0,
            )

        summary = (
            item.get("recommendation_summary")
            or item.get("summary")
        )

        if summary:
            record["recommendation_summary"] = summary

        if item.get("model_contributions"):

            record["model_contributions"] = (
                item["model_contributions"]
            )

        if item.get("article_status") == "unavailable":

            record["access_note"] = item.get(
                "reason",
                "Licensed article text is unavailable.",
            )

        references[reference] = record

    return references


def merge_references(current, new):

    merged = dict(current)

    for key, item in new.items():

        previous = merged.get(key)

        if previous is None:

            merged[key] = item
            continue

        combined = dict(previous)

        combined["evidence_types"] = sorted(
            set(previous["evidence_types"])
            | set(item["evidence_types"])
        )

        for field in [
            "source_url",
            "license_url",
            "access_note",
            "attribution",
            "recommendation_summary",
            "model_contributions",
        ]:

            if item.get(field):
                combined[field] = item[field]

        if len(
            item.get("abstract_excerpt", "")
        ) > len(
            previous.get("abstract_excerpt", "")
        ):

            combined["abstract_excerpt"] = (
                item["abstract_excerpt"]
            )

        if len(
            item.get("article_excerpt", "")
        ) > len(
            previous.get("article_excerpt", "")
        ):

            combined["article_excerpt"] = (
                item["article_excerpt"]
            )

            combined["article_offset"] = item.get(
                "article_offset",
                0,
            )

        if (
            item.get("title")
            and len(item["title"]) >
                len(previous.get("title", ""))
        ):

            combined["title"] = item["title"]

        merged[key] = combined

    return merged


# Canonical internal publication references.

STRICT_CITATION = re.compile(
    r"\[P(0|[1-9][0-9]{0,9})\]"
)

POSSIBLE_CITATION = re.compile(
    r"\[\s*[pP]\s*[0-9]"
)

LIST_ITEM = re.compile(
    r"(?m)^[ \t]*(?:[0-9]+[.)]|[-*])[ \t]+"
)

SUBSTANTIVE_EVIDENCE = {
    "abstract",
    "licensed_article_excerpt",
    "recommendation_evidence",
}


def validate_citations(answer, references):

    matches = list(
        STRICT_CITATION.finditer(answer)
    )

    cited = list(dict.fromkeys(
        f"P{match.group(1)}"
        for match in matches
    ))

    unknown = [
        reference
        for reference in cited
        if reference not in references
    ]

    valid_starts = {
        match.start()
        for match in matches
    }

    malformed = any(
        match.start() not in valid_starts
        for match in POSSIBLE_CITATION.finditer(
            answer
        )
    )

    return {
        "valid": (
            not unknown
            and not malformed
            and (
                bool(cited)
                or not references
            )
        ),
        "cited": cited,
        "unknown": unknown,
        "malformed": malformed,
    }


def assess_answer(answer, references):

    validation = validate_citations(
        answer,
        references,
    )

    reasons = []

    if not answer.strip():

        reasons.append(
            "The model did not produce a final answer."
        )

    if not validation["valid"]:

        reasons.append(
            "Publication reference validation failed."
        )

    for reference in validation["cited"]:

        item = references.get(reference)

        if item is None:
            continue

        types = set(
            item.get("evidence_types", [])
        )

        if not types.intersection(
            SUBSTANTIVE_EVIDENCE
        ):

            reasons.append(
                f"{reference} has only title or "
                "access-status evidence."
            )

    # Conservative list-level citation check.
    # This does not establish claim-level entailment.

    items = list(
        LIST_ITEM.finditer(answer)
    )

    if len(items) >= 2 and validation["cited"]:

        for index, item in enumerate(items):

            end = (
                items[index + 1].start()
                if index + 1 < len(items)
                else len(answer)
            )

            block = answer[item.start():end]

            if not STRICT_CITATION.search(block):

                reasons.append(
                    "A list item lacks a publication "
                    "reference."
                )

                break

    return {
        "valid": not reasons,
        "cited": validation["cited"],
        "reasons": list(dict.fromkeys(reasons)),
    }


def display_text(value, limit):

    # Prevent source text from being mistaken
    # for an assistant-generated citation marker.

    return (
        clip(value, limit)
        .replace("[", "(")
        .replace("]", ")")
    )


def evidence_fallback(
    references,
    quick=False,
):

    if not references:

        return (
            "I could not retrieve sufficient evidence "
            "to answer this research question reliably. "
            "Try a more specific topic or publication."
        )

    if quick:

        lines = [
            "Retrieved publication evidence",
            "",
            "These are retrieved records and excerpts, "
            "not an AI-generated literature synthesis.",
            "",
        ]

    else:

        lines = [
            "I retrieved publication evidence, but "
            "could not produce a sufficiently "
            "reference-supported synthesis.",
            "",
        ]

    for key, item in list(
        references.items()
    )[:10]:

        title = display_text(
            item.get("title"),
            350,
        )

        lines.append(
            f"- {title} [{key}]"
        )

        if item.get("abstract_excerpt"):

            excerpt = display_text(
                item["abstract_excerpt"],
                450,
            )

            lines.append(
                f"  Abstract excerpt: {excerpt}"
            )

        if item.get("article_excerpt"):

            excerpt = display_text(
                item["article_excerpt"],
                600,
            )

            offset = item.get(
                "article_offset",
                0,
            )

            lines.append(
                f"  Article excerpt (offset {offset}): "
                f"{excerpt}"
            )

        if item.get("recommendation_summary"):

            summary = display_text(
                item["recommendation_summary"],
                450,
            )

            lines.append(
                f"  Recommendation evidence: {summary}"
            )

        if item.get("access_note"):

            lines.append(
                "  Full text unavailable: "
                + display_text(
                    item["access_note"],
                    350,
                )
            )

        if item.get("evidence_types") == ["title_only"]:

            lines.append(
                "  Only the publication title "
                "is available in this context."
            )

        lines.append("")

    if len(references) > 10:

        lines.append(
            "Additional retrieved sources are "
            "available in the source list."
        )

    lines.append(
        "Open the publications to examine their "
        "available evidence directly."
    )

    return "\n".join(lines)


def profile_answer(profile):

    interests = profile.get(
        "declared_interests",
        [],
    )

    lines = [
        "Your current ResearchHub profile:",
        "",
    ]

    if interests:

        lines.append(
            "Declared interests: "
            + ", ".join(
                display_text(value, 100)
                for value in interests
            )
        )

    else:

        lines.append(
            "No research interests have been declared."
        )

    lines.append(
        "Active publication history: "
        + str(profile.get("history_size", 0))
    )

    if (
        profile.get("interest_count", 0)
        > len(interests)
    ):

        lines.append(
            "Some interests were omitted "
            "from this compact view."
        )

    lines.append(
        "\nNo scientific publication evidence "
        "was retrieved in this response."
    )

    return "\n".join(lines)
