"""Local language-model adapter for the ResearchHub research agent."""

from dataclasses import dataclass
from typing import Any

import json
import time

import httpx


OLLAMA_URL = "http://127.0.0.1:11434"

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

DEFAULT_CONTEXT_LENGTH = 8192

MAX_GENERATED_TOKENS = 1024

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class LanguageModelError(Exception):
    """A local language-model request could not be completed."""


@dataclass(frozen=True)
class ModelReply:

    message: dict[str, Any]

    model: str

    latency_ms: float

    input_tokens: int | None

    output_tokens: int | None

    @property
    def content(self):

        return self.message.get(
            "content",
            "",
        )

    @property
    def tool_calls(self):

        return self.message.get(
            "tool_calls",
            [],
        )


def format_tools(definitions):

    return [
        {
            "type": "function",
            "function": {
                "name": definition["name"],
                "description": definition["description"],
                "parameters": definition["parameters"],
            },
        }
        for definition in definitions
    ]


def token_count(value):

    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):
        return value

    return None


def normalize_message(message):

    if not isinstance(message, dict):

        raise LanguageModelError(
            "The language model returned an invalid message."
        )

    if message.get("role") != "assistant":

        raise LanguageModelError(
            "Unexpected language-model message role."
        )

    content = message.get("content") or ""

    if not isinstance(content, str):

        raise LanguageModelError(
            "Invalid language-model message content."
        )

    # ResearchHub reasoning output cleanup
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[-1]

    if "<think>" in content:
        content = content.split("<think>", 1)[0]

    content = content.strip()

    raw_calls = message.get("tool_calls") or []

    if not isinstance(raw_calls, list):

        raise LanguageModelError(
            "Invalid tool-call response."
        )

    normalized_calls = []

    for index, call in enumerate(raw_calls):

        if not isinstance(call, dict):

            raise LanguageModelError(
                "Malformed tool call."
            )

        function = call.get("function")

        if not isinstance(function, dict):

            raise LanguageModelError(
                "Missing tool-call function."
            )

        name = function.get("name")

        arguments = function.get(
            "arguments",
            {},
        )

        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 100
        ):

            raise LanguageModelError(
                "Invalid tool name."
            )

        if isinstance(arguments, str):

            try:

                arguments = json.loads(arguments)

            except ValueError as exc:

                raise LanguageModelError(
                    "Invalid tool-call JSON."
                ) from exc

        if not isinstance(arguments, dict):

            raise LanguageModelError(
                "Tool arguments must be an object."
            )

        normalized_calls.append({
            "type": "function",
            "function": {
                "index": index,
                "name": name,
                "arguments": arguments,
            },
        })

    result = {
        "role": "assistant",
        "content": content,
    }

    if normalized_calls:

        result["tool_calls"] = normalized_calls

    if not content.strip() and not normalized_calls:

        raise LanguageModelError(
            "The language model returned an empty response."
        )

    return result


class OllamaProvider:

    def __init__(
        self,
        model=DEFAULT_MODEL,
        context_length=DEFAULT_CONTEXT_LENGTH,
        timeout=180,
        transport=None,
    ):

        if not isinstance(model, str) or not model.strip():

            raise ValueError(
                "A model name is required."
            )

        if "cloud" in model.casefold():

            raise ValueError(
                "ResearchHub currently requires a local model."
            )

        if not 2048 <= context_length <= 32768:

            raise ValueError(
                "Unsupported context length."
            )

        self.model = model

        self.context_length = context_length

        self.timeout = timeout

        self.transport = transport


    def request(
        self,
        method,
        path,
        payload=None,
    ):

        try:

            with httpx.Client(
                base_url=OLLAMA_URL,
                timeout=httpx.Timeout(
                    self.timeout,
                    connect=5,
                ),
                follow_redirects=False,
                trust_env=False,
                transport=self.transport,
            ) as client:

                with client.stream(
                    method,
                    path,
                    json=payload,
                ) as response:

                    if response.status_code == 404:

                        raise LanguageModelError(
                            "The local language model is not installed."
                        )

                    if response.status_code != 200:

                        raise LanguageModelError(
                            "Ollama returned HTTP "
                            f"{response.status_code}."
                        )

                    buffer = bytearray()

                    for chunk in response.iter_bytes():

                        buffer.extend(chunk)

                        if len(buffer) > MAX_RESPONSE_BYTES:

                            raise LanguageModelError(
                                "Language-model response exceeded size limit."
                            )

        except httpx.TimeoutException as exc:

            raise LanguageModelError(
                "The local language model timed out."
            ) from exc

        except httpx.RequestError as exc:

            raise LanguageModelError(
                "Ollama is unavailable. "
                "Check that the local server is running."
            ) from exc

        try:

            result = json.loads(buffer)

        except (ValueError, UnicodeError) as exc:

            raise LanguageModelError(
                "Invalid language-model response JSON."
            ) from exc

        if not isinstance(result, dict):

            raise LanguageModelError(
                "Unexpected language-model response."
            )

        if result.get("error"):

            raise LanguageModelError(
                "The local language-model service reported an error."
            )

        return result


    def health(self):

        result = self.request(
            "GET",
            "/api/tags",
        )

        models = result.get("models") or []

        match = next(
            (
                item
                for item in models
                if (
                    item.get("name") == self.model
                    or item.get("model") == self.model
                )
            ),
            None,
        )

        return {
            "available": match is not None,
            "provider": "ollama",
            "model": self.model,
            "model_digest": (
                match.get("digest")
                if match else None
            ),
            "model_size_bytes": (
                match.get("size")
                if match else None
            ),
            "context_length": self.context_length,
        }


    def chat(
        self,
        messages,
        tools=None,
    ):

        payload = {
            "model": self.model,

            "messages": messages,

            "stream": False,

            "think": False,

            "keep_alive": "2m",

            "options": {
                "temperature": 0.1,
                "num_ctx": self.context_length,
                "num_predict": MAX_GENERATED_TOKENS,
            },
        }

        # ResearchHub non-thinking instruction model
        if self.model in {
            "qwen3:4b-instruct",
            "qwen3:4b-instruct-2507-q4_K_M",
        }:

            # This model does not require a thinking switch.
            payload.pop("think", None)

            # Remove the obsolete Qwen thinking-mode suffix.
            payload["messages"] = [
                {
                    **message,
                    "content": (
                        message.get("content", "")
                        .rstrip()
                        .removesuffix("/no_think")
                        .rstrip()
                    ),
                }
                for message in messages
            ]

        if tools:

            payload["tools"] = format_tools(
                tools
            )

        started = time.perf_counter()

        result = self.request(
            "POST",
            "/api/chat",
            payload,
        )

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        if result.get("done") is not True:

            raise LanguageModelError(
                "The language model did not complete its response."
            )

        if result.get("done_reason") == "length":

            raise LanguageModelError(
                "The language-model response reached its token limit."
            )

        message = normalize_message(
            result.get("message")
        )

        return ModelReply(
            message=message,

            model=self.model,

            latency_ms=round(
                latency_ms,
                3,
            ),

            input_tokens=token_count(
                result.get("prompt_eval_count")
            ),

            output_tokens=token_count(
                result.get("eval_count")
            ),
        )
