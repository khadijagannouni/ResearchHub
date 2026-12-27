"""Deterministic tests of the local language-model adapter."""

import json

import httpx
import pytest

from backend.app.agent.llm import (
    DEFAULT_MODEL,
    LanguageModelError,
    OllamaProvider,
    format_tools,
    normalize_message,
)

from backend.app.agent.tools import (
    get_tool_definitions,
)


def provider_with_response(payload, status=200):

    def handler(request):

        return httpx.Response(
            status,
            json=payload,
        )

    return OllamaProvider(
        transport=httpx.MockTransport(handler)
    )


def test_tool_schema_conversion():

    definitions = get_tool_definitions()

    tools = format_tools(definitions)

    assert len(tools) == 6

    assert all(
        item["type"] == "function"
        for item in tools
    )

    assert tools[0]["function"]["name"] == "search_catalog"


def test_health():

    provider = provider_with_response({
        "models": [{
            "name": DEFAULT_MODEL,
            "digest": "test-digest",
            "size": 2500000000,
        }]
    })

    health = provider.health()

    assert health["available"] is True

    assert health["model"] == DEFAULT_MODEL

    assert health["model_digest"] == "test-digest"


def test_missing_model():

    provider = provider_with_response({
        "models": []
    })

    assert provider.health()["available"] is False


def test_chat_request_and_response():

    def handler(request):

        assert request.url.path == "/api/chat"

        assert request.url.host == "127.0.0.1"

        payload = json.loads(request.content)

        assert payload["model"] == DEFAULT_MODEL

        assert payload["stream"] is False

        assert "think" not in payload

        assert payload["options"]["num_ctx"] == 8192

        assert len(payload["tools"]) == 6

        return httpx.Response(
            200,
            json={
                "done": True,
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Research assistant ready.",
                },
                "prompt_eval_count": 120,
                "eval_count": 8,
            },
        )

    provider = OllamaProvider(
        transport=httpx.MockTransport(handler)
    )

    reply = provider.chat(
        [{
            "role": "user",
            "content": "Hello",
        }],
        tools=get_tool_definitions(),
    )

    assert reply.content == "Research assistant ready."

    assert reply.input_tokens == 120

    assert reply.output_tokens == 8

    assert reply.tool_calls == []


def test_tool_call_response():

    provider = provider_with_response({
        "done": True,

        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "search_catalog",
                    "arguments": {
                        "query": "machine learning",
                        "limit": 3,
                    },
                },
            }],
        },
    })

    reply = provider.chat(
        [{
            "role": "user",
            "content": "Find machine learning papers",
        }],
        tools=get_tool_definitions(),
    )

    assert len(reply.tool_calls) == 1

    function = reply.tool_calls[0]["function"]

    assert function["name"] == "search_catalog"

    assert function["arguments"]["limit"] == 3


def test_string_tool_arguments():

    result = normalize_message({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "function": {
                "name": "get_publication",
                "arguments": '{"paper_id": 42}',
            },
        }],
    })

    assert (
        result["tool_calls"][0]
        ["function"]["arguments"]["paper_id"]
        == 42
    )


def test_malformed_tool_arguments():

    with pytest.raises(LanguageModelError):

        normalize_message({
            "role": "assistant",
            "tool_calls": [{
                "function": {
                    "name": "search_catalog",
                    "arguments": "invalid JSON",
                },
            }],
        })


def test_connection_failure():

    def handler(request):

        raise httpx.ConnectError(
            "Simulated local server failure",
            request=request,
        )

    provider = OllamaProvider(
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(
        LanguageModelError,
        match="Ollama is unavailable",
    ):

        provider.health()


def test_timeout():

    def handler(request):

        raise httpx.ReadTimeout(
            "Simulated timeout",
            request=request,
        )

    provider = OllamaProvider(
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(
        LanguageModelError,
        match="timed out",
    ):

        provider.chat([
            {
                "role": "user",
                "content": "Hello",
            }
        ])


def test_truncated_response():

    provider = provider_with_response({
        "done": True,
        "done_reason": "length",
        "message": {
            "role": "assistant",
            "content": "Incomplete answer",
        },
    })

    with pytest.raises(
        LanguageModelError,
        match="token limit",
    ):

        provider.chat([
            {
                "role": "user",
                "content": "Hello",
            }
        ])
