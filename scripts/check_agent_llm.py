"""Check actual local inference and native tool selection."""

import json

from backend.app.agent.llm import (
    OllamaProvider,
)

from backend.app.agent.tools import (
    TOOL_DEFINITIONS,
    get_tool_definitions,
)


def main():

    provider = OllamaProvider()

    print(
        "\nRESEARCHHUB LOCAL LANGUAGE MODEL"
    )

    print("=" * 65)

    health = provider.health()

    print(
        json.dumps(
            health,
            indent=2,
        )
    )

    if not health["available"]:

        raise SystemExit(
            "The required local model is unavailable."
        )

    print(
        "\nTesting natural-language generation...",
        flush=True,
    )

    reply = provider.chat([
        {
            "role": "system",
            "content": (
                "You are a concise research assistant. "
                "Respond in one sentence."
            ),
        },
        {
            "role": "user",
            "content": (
                "What is the purpose of a scientific "
                "publication recommendation system?"
            ),
        },
    ])

    print("\nMODEL RESPONSE")

    print(reply.content)

    print(
        f"\nGeneration latency: "
        f"{reply.latency_ms:.2f} ms"
    )

    print(
        f"Input tokens: {reply.input_tokens}"
    )

    print(
        f"Output tokens: {reply.output_tokens}"
    )

    print(
        "\nTesting native research tool selection...",
        flush=True,
    )

    reply = provider.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are the ResearchHub research agent. "
                    "Use the provided tools to retrieve evidence. "
                    "For publication search requests, call "
                    "search_catalog before answering. "
                    "Do not invent search results."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Search the catalog for machine learning "
                    "publications. Return three results."
                ),
            },
        ],

        tools=get_tool_definitions(),
    )

    print("\nMODEL-GENERATED TOOL CALLS")

    print(
        json.dumps(
            reply.tool_calls,
            indent=2,
        )
    )

    if not reply.tool_calls:

        raise SystemExit(
            "The model did not request a research tool."
        )

    search_call = None

    for call in reply.tool_calls:

        function = call["function"]

        name = function["name"]

        if name not in TOOL_DEFINITIONS:

            raise SystemExit(
                "The model requested an unknown tool."
            )

        schema = TOOL_DEFINITIONS[name][0]

        arguments = schema.model_validate(
            function["arguments"]
        )

        if name == "search_catalog":

            search_call = arguments

    if search_call is None:

        raise SystemExit(
            "Expected catalog search tool was not selected."
        )

    if search_call.limit != 3:

        raise SystemExit(
            "The model did not respect the requested result count."
        )

    print(
        f"\nTool selection latency: "
        f"{reply.latency_ms:.2f} ms"
    )

    print("\nNatural-language generation: PASSED")

    print("Native tool selection: PASSED")

    print("Tool argument validation: PASSED")

    print("=" * 65)

    print(
        "LOCAL LANGUAGE MODEL VALIDATION COMPLETED"
    )


if __name__ == "__main__":

    main()
