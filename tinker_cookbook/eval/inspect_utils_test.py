"""Tests for inspect_utils conversion functions."""

import asyncio
import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
import tinker
from tml_renderers import chat as tml_chat
from tml_renderers.renderer import Renderer

pytest.importorskip("inspect_ai")

from inspect_ai.model import ChatMessage as InspectAIChatMessage
from inspect_ai.model import ChatMessageAssistant as InspectAIChatMessageAssistant
from inspect_ai.model import ChatMessageTool as InspectAIChatMessageTool
from inspect_ai.model import ChatMessageUser as InspectAIChatMessageUser
from inspect_ai.model import ContentReasoning as InspectAIContentReasoning
from inspect_ai.model import ContentText as InspectAIContentText
from inspect_ai.model import GenerateConfig
from inspect_ai.tool import ToolCall as InspectAIToolCall
from inspect_ai.tool import ToolFunction as InspectAIToolFunction
from inspect_ai.tool import ToolInfo as InspectAIToolInfo

from tinker_cookbook.eval.inspect_utils import (
    InspectAPIFromTinkerSampling,
    _conversation_with_tool_declarations,
    _message_to_inspect_content,
    _message_to_inspect_tool_calls,
    _validate_required_tool_choice,
    convert_inspect_messages,
)
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.messages import Message, TextPart, ThinkingPart, ToolCall, UnparsedToolCall
from tinker_cookbook.model_info import get_default_renderer


def _declared_tools(messages: list[Message]) -> list[dict]:
    assert messages[0]["role"] == "tool_declare"
    return [tool["function"] for tool in json.loads(str(messages[0]["content"]))]


# --- Output: _message_to_inspect_content ---


def test_message_to_inspect_content_with_thinking():
    message = Message(
        role="assistant",
        content=[
            ThinkingPart(type="thinking", thinking="let me think"),
            TextPart(type="text", text="the answer"),
        ],
    )
    result = _message_to_inspect_content(message)
    assert len(result) == 2
    assert isinstance(result[0], InspectAIContentReasoning)
    assert result[0].reasoning == "let me think"
    assert isinstance(result[1], InspectAIContentText)
    assert result[1].text == "the answer"


def test_message_to_inspect_content_string_content():
    message = Message(role="assistant", content="plain answer")
    result = _message_to_inspect_content(message)
    assert len(result) == 1
    assert isinstance(result[0], InspectAIContentText)
    assert result[0].text == "plain answer"


def test_message_to_inspect_content_text_only_parts():
    message = Message(
        role="assistant",
        content=[TextPart(type="text", text="just text")],
    )
    result = _message_to_inspect_content(message)
    assert len(result) == 1
    assert isinstance(result[0], InspectAIContentText)
    assert result[0].text == "just text"


def test_message_to_inspect_content_empty_thinking():
    message = Message(
        role="assistant",
        content=[
            ThinkingPart(type="thinking", thinking=""),
            TextPart(type="text", text="answer"),
        ],
    )
    result = _message_to_inspect_content(message)
    assert len(result) == 2
    assert isinstance(result[0], InspectAIContentReasoning)
    assert result[0].reasoning == ""


def test_message_to_inspect_tool_calls():
    message = Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(
                id="call_123",
                function=ToolCall.FunctionBody(name="lookup", arguments='{"query":"GDP"}'),
            )
        ],
    )

    result = _message_to_inspect_tool_calls(message, choice_index=0)

    assert result is not None
    assert len(result) == 1
    assert result[0].id == "call_123"
    assert result[0].function == "lookup"
    assert result[0].arguments == {"query": "GDP"}


def test_message_to_inspect_tool_calls_preserves_unparsed_tool_calls():
    message = Message(
        role="assistant",
        content="",
        unparsed_tool_calls=[
            UnparsedToolCall(
                raw_text="<tool_call>{bad json}</tool_call>",
                error="Invalid JSON: expected property name",
            )
        ],
    )

    result = _message_to_inspect_tool_calls(message, choice_index=0)

    assert result is not None
    assert len(result) == 1
    assert result[0].id == "unparsed_call_0_0"
    assert result[0].function == "unparsed_tool_call"
    assert result[0].arguments == {"raw_text": "<tool_call>{bad json}</tool_call>"}
    assert result[0].parse_error == "Invalid JSON: expected property name"


# --- Input: convert_inspect_messages ---


def test_convert_inspect_messages_string_content():
    messages: list[InspectAIChatMessage] = [
        InspectAIChatMessageUser(content="hello"),
        InspectAIChatMessageAssistant(content="hi there"),
    ]
    result = convert_inspect_messages(messages)
    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[0]["content"] == "hello"
    assert result[1]["role"] == "assistant"
    assert result[1]["content"] == "hi there"


def test_convert_inspect_messages_structured_assistant():
    messages: list[InspectAIChatMessage] = [
        InspectAIChatMessageAssistant(
            content=[
                InspectAIContentReasoning(reasoning="thinking..."),
                InspectAIContentText(text="answer"),
            ]
        ),
    ]
    result = convert_inspect_messages(messages)
    assert len(result) == 1
    content = result[0]["content"]
    assert isinstance(content, list)
    assert len(content) == 2
    assert content[0]["type"] == "thinking"
    assert content[0]["thinking"] == "thinking..."  # type: ignore[typeddict-item]
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "answer"  # type: ignore[typeddict-item]


def test_convert_inspect_messages_structured_non_assistant_flattens():
    messages: list[InspectAIChatMessage] = [
        InspectAIChatMessageUser(
            content=[
                InspectAIContentText(text="hello"),
                InspectAIContentText(text="world"),
            ]
        ),
    ]
    result = convert_inspect_messages(messages)
    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert result[0]["content"] == "hello world"


def test_convert_inspect_messages_preserves_tool_calls_and_tool_results():
    messages: list[InspectAIChatMessage] = [
        InspectAIChatMessageAssistant(
            content="",
            tool_calls=[
                InspectAIToolCall(
                    id="call_123",
                    function="lookup",
                    arguments={"query": "GDP"},
                )
            ],
        ),
        InspectAIChatMessageTool(
            content="tool result",
            tool_call_id="call_123",
            function="lookup",
        ),
    ]

    result = convert_inspect_messages(messages)

    assert result[0]["role"] == "assistant"
    tool_calls = result[0].get("tool_calls")
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].id == "call_123"
    assert tool_calls[0].function.name == "lookup"
    assert tool_calls[0].function.arguments == '{"query":"GDP"}'
    assert result[1]["role"] == "tool"
    assert result[1].get("tool_call_id") == "call_123"
    assert result[1].get("name") == "lookup"


def test_conversation_with_tool_declarations_passes_tools_and_system_prompt():
    convo = [
        Message(role="system", content="custom system"),
        Message(role="user", content="use a tool"),
    ]
    tools = [
        InspectAIToolInfo(
            name="lookup",
            description="Look up a value",
        )
    ]

    result = _conversation_with_tool_declarations(convo, tools, "auto")

    assert _declared_tools(result) == [
        {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    ]
    assert [message["role"] for message in result] == ["tool_declare", "system", "user"]
    assert result[1]["content"] == "custom system"


def test_conversation_with_tool_declarations_respects_tool_choice_none():
    convo = [Message(role="user", content="do not use tools")]
    tools = [InspectAIToolInfo(name="lookup", description="Look up a value")]

    result = _conversation_with_tool_declarations(convo, tools, "none")

    assert result == convo


def test_conversation_with_tool_declarations_rejects_any_without_tools():
    convo = [Message(role="user", content="must use a tool")]

    with pytest.raises(ConfigurationError, match="requires at least one tool"):
        _conversation_with_tool_declarations(convo, [], "any")


def test_conversation_with_tool_declarations_filters_specific_tool_choice():
    convo = [Message(role="user", content="use the calculator")]
    tools = [
        InspectAIToolInfo(name="lookup", description="Look up a value"),
        InspectAIToolInfo(name="calculate", description="Calculate a value"),
    ]

    result = _conversation_with_tool_declarations(
        convo, tools, InspectAIToolFunction(name="calculate")
    )

    assert [tool["name"] for tool in _declared_tools(result)] == ["calculate"]


def test_conversation_with_tool_declarations_rejects_unknown_specific_tool_choice():
    convo = [Message(role="user", content="use the calculator")]
    tools = [InspectAIToolInfo(name="lookup", description="Look up a value")]

    with pytest.raises(ConfigurationError, match="unknown tool_choice function"):
        _conversation_with_tool_declarations(convo, tools, InspectAIToolFunction(name="calculate"))


def test_validate_required_tool_choice_accepts_any_with_tool_call():
    _validate_required_tool_choice(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_123",
                        function=ToolCall.FunctionBody(name="lookup", arguments='{"query":"GDP"}'),
                    )
                ],
            )
        ],
        "any",
    )


def test_validate_required_tool_choice_rejects_any_without_tool_call():
    with pytest.raises(ConfigurationError, match="requires a tool call"):
        _validate_required_tool_choice(
            [Message(role="assistant", content="direct answer")],
            "any",
        )


def test_validate_required_tool_choice_accepts_any_with_unparsed_tool_call():
    _validate_required_tool_choice(
        [
            Message(
                role="assistant",
                content="",
                unparsed_tool_calls=[
                    UnparsedToolCall(
                        raw_text="<tool_call>{bad json}</tool_call>",
                        error="Invalid JSON: expected property name",
                    )
                ],
            )
        ],
        "any",
    )


def test_validate_required_tool_choice_accepts_specific_with_unparsed_tool_call():
    _validate_required_tool_choice(
        [
            Message(
                role="assistant",
                content="",
                unparsed_tool_calls=[
                    UnparsedToolCall(
                        raw_text="<tool_call>{bad json}</tool_call>",
                        error="Invalid JSON: expected property name",
                    )
                ],
            )
        ],
        InspectAIToolFunction(name="calculate"),
    )


def test_validate_required_tool_choice_rejects_wrong_specific_tool():
    with pytest.raises(ConfigurationError, match="requested function"):
        _validate_required_tool_choice(
            [
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_123",
                            function=ToolCall.FunctionBody(
                                name="lookup", arguments='{"query":"GDP"}'
                            ),
                        )
                    ],
                )
            ],
            InspectAIToolFunction(name="calculate"),
        )


def test_cut_off_reply_answers_with_its_text():
    renderer = get_default_renderer("Qwen/Qwen3.5-9B")
    # No end token: the reply hit max_tokens.
    tokens = renderer.tokenizer.encode_ordinary("The capital is Paris, a city")
    sampling_client = SimpleNamespace(
        sample=AsyncMock(
            return_value=SimpleNamespace(
                sequences=[SimpleNamespace(tokens=tokens, logprobs=None, stop_reason="length")]
            )
        )
    )
    api = InspectAPIFromTinkerSampling(
        renderer=renderer,
        model_name="test",
        sampling_client=cast(tinker.SamplingClient, sampling_client),
    )

    output = asyncio.run(
        api.generate(
            [InspectAIChatMessageUser(content="What is the capital of France?")],
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(),
        )
    )

    assert output.choices[0].message.text == "The capital is Paris, a city"
    assert output.choices[0].stop_reason == "max_tokens"


class _StubRenderer:
    """Minimal renderer/parser double for testing InspectAPIFromTinkerSampling.generate()."""

    def __init__(self, parsed_content: tml_chat.Content | None = None) -> None:
        self._author = tml_chat.Author(tml_chat.AuthorKind.Model)
        self._parsed_content = parsed_content or tml_chat.Text("ok")
        self.tokenizer = SimpleNamespace(decode=lambda toks: "")

    def render_for_completion(
        self, messages: list[Message]
    ) -> tuple[list[tml_chat.TokenSpan], "_StubRenderer"]:
        return ([tml_chat.TokenSpan(span=tml_chat.EncodedTextTokenSpan(tokens=[1]))], self)

    def stop(self) -> list[int]:
        return [10]

    def parse_tokens(self, tokens: object) -> list[tml_chat.Message]:
        return [
            tml_chat.Message(content=self._parsed_content, author=self._author),
            tml_chat.Message(content=tml_chat.ModelEndSampling(), author=self._author),
        ]


@pytest.mark.parametrize("include_reasoning", [False, True])
def test_generate_propagates_stop_reason_for_each_choice(include_reasoning: bool):
    renderer = _StubRenderer(tml_chat.Text("42"))
    sampling_client = SimpleNamespace(
        sample=AsyncMock(
            return_value=SimpleNamespace(
                sequences=[
                    SimpleNamespace(tokens=[1, 2], logprobs=None, stop_reason="stop"),
                    SimpleNamespace(tokens=[1, 2, 3], logprobs=None, stop_reason="length"),
                ]
            )
        )
    )
    api = InspectAPIFromTinkerSampling(
        renderer=cast(Renderer, renderer),
        model_name="test",
        sampling_client=cast(tinker.SamplingClient, sampling_client),
        include_reasoning=include_reasoning,
    )

    output = asyncio.run(
        api.generate(
            [InspectAIChatMessageUser(content="Compute 6 * 7")],
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(num_choices=2),
        )
    )

    assert [choice.stop_reason for choice in output.choices] == ["stop", "max_tokens"]


def test_generate_sets_tool_calls_stop_reason_unless_truncated():
    invoke_tool = tml_chat.InvokeTool(
        tml_chat.StructuredToolCall(
            name="lookup",
            args=[tml_chat.ToolArg(name="query", value='"GDP"')],
            tool_call_id="call_1",
        )
    )
    renderer = _StubRenderer(invoke_tool)
    sampling_client = SimpleNamespace(
        sample=AsyncMock(
            return_value=SimpleNamespace(
                sequences=[
                    SimpleNamespace(tokens=[1], logprobs=None, stop_reason="stop"),
                    SimpleNamespace(tokens=[1, 2], logprobs=None, stop_reason="length"),
                ]
            )
        )
    )
    api = InspectAPIFromTinkerSampling(
        renderer=cast(Renderer, renderer),
        model_name="test",
        sampling_client=cast(tinker.SamplingClient, sampling_client),
    )

    output = asyncio.run(
        api.generate(
            [InspectAIChatMessageUser(content="Look up GDP")],
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(num_choices=2),
        )
    )

    assert [choice.stop_reason for choice in output.choices] == ["tool_calls", "max_tokens"]
    assert output.choices[0].message.tool_calls is not None
    assert output.choices[0].message.tool_calls[0].function == "lookup"
    assert output.choices[0].message.tool_calls[0].arguments == {"query": "GDP"}


def test_init_forwards_base_url_and_api_key_to_service_client(monkeypatch: pytest.MonkeyPatch):
    captured: list[dict[str, object]] = []
    fake_sampling_client = SimpleNamespace()

    class _FakeServiceClient:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

        def create_sampling_client(self, *, model_path: str) -> SimpleNamespace:
            captured[-1]["model_path"] = model_path
            return SimpleNamespace(result=lambda: fake_sampling_client)

    monkeypatch.setattr(tinker, "ServiceClient", _FakeServiceClient)

    api = InspectAPIFromTinkerSampling(
        renderer=cast(Renderer, _StubRenderer()),
        model_name="test",
        model_path="tinker://test-run/weights/final",
        base_url="https://custom.tinker.example",
        api_key="test-key",
    )

    assert api.sampling_client is fake_sampling_client
    assert captured == [
        {
            "base_url": "https://custom.tinker.example",
            "api_key": "test-key",
            "model_path": "tinker://test-run/weights/final",
        }
    ]
