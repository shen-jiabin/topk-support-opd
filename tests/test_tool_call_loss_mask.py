from types import SimpleNamespace

import pytest

from swift.template.base import Template


class DummyAgentTemplate:

    template_meta = None

    @staticmethod
    def _format_tool_calls(messages):
        return '|'.join(message['content'] for message in messages)


def preprocess(messages):
    template = object.__new__(Template)
    template.agent_template = DummyAgentTemplate()
    template.template_meta = object()
    inputs = SimpleNamespace(tools=None, messages=messages)
    template._preprocess_function_call(inputs)
    return inputs.messages


@pytest.mark.parametrize('loss', [False, True, 0.25, None])
def test_tool_call_preserves_explicit_loss(loss):
    messages = [{'role': 'tool_call', 'content': 'call', 'loss': loss}]

    assert preprocess(messages) == [{'role': 'assistant', 'content': 'call', 'loss': loss}]


def test_tool_call_without_loss_remains_unspecified():
    messages = [{'role': 'tool_call', 'content': 'call'}]

    assert preprocess(messages) == [{'role': 'assistant', 'content': 'call'}]


def test_consecutive_tool_calls_preserve_shared_loss():
    messages = [
        {'role': 'tool_call', 'content': 'call-1', 'loss': False},
        {'role': 'tool_call', 'content': 'call-2', 'loss': False},
    ]

    assert preprocess(messages) == [{'role': 'assistant', 'content': 'call-1|call-2', 'loss': False}]


def test_consecutive_tool_calls_reject_conflicting_loss():
    messages = [
        {'role': 'tool_call', 'content': 'call-1', 'loss': False},
        {'role': 'tool_call', 'content': 'call-2', 'loss': True},
    ]

    with pytest.raises(ValueError, match='same explicit loss'):
        preprocess(messages)
