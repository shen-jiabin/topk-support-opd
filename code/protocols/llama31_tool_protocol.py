"""Project-local Llama 3.1 tool protocol for ms-swift training.

This module is intentionally opt-in.  Importing it registers a new agent
template named ``llama3_1_native``; it does not replace ms-swift's built-in
``llama3`` template and therefore cannot affect existing jobs unless their
command explicitly selects the new name through ``--agent_template``.

The canonical project data uses ms-swift's ``tool_call`` and
``tool_response`` roles.  The inherited Llama 3 formatter converts tool calls
to assistant JSON of the form ``{"name": ..., "parameters": ...}``.  This
subclass aligns tool responses with Meta-Llama-3.1-Instruct's native chat
template by using the ``ipython`` header instead of the generic ``tool``
header.  It also adds the native ``Environment: ipython`` marker when tools
are present.
"""

import json
from collections.abc import Iterable, Mapping
from typing import List, Optional, Tuple, Union

from swift.agent_template.llama import Llama3AgentTemplate
from swift.agent_template.mapping import agent_template_map
from swift.template import Prompt


AGENT_TEMPLATE_NAME = 'llama3_1_native'
ENVIRONMENT_MARKER = 'Environment: ipython'


class Llama31NativeAgentTemplate(Llama3AgentTemplate):
    """Llama 3.1 custom-tool protocol with training-compatible loss masks."""

    def _format_tools(
        self,
        tools: List[Union[str, dict]],
        system: Optional[str] = None,
        user_message=None,
    ) -> str:
        system = super()._format_tools(tools, system, user_message)
        if ENVIRONMENT_MARKER not in system:
            system = f'{ENVIRONMENT_MARKER}\n\n{system}' if system else ENVIRONMENT_MARKER
        return system

    def _format_tool_responses(
        self,
        assistant_content: str,
        tool_messages,
    ) -> Tuple[str, 'Prompt']:
        # Retain the inherited ReAct compatibility path.  APIGen examples use
        # native JSON calls and therefore take the branch below.
        with_action = self.keyword.action in assistant_content and self.keyword.action_input in assistant_content
        if with_action:
            return super()._format_tool_responses(assistant_content, tool_messages)

        rendered: Prompt = [self.eot_token]
        for tool_message in tool_messages:
            tool_content = tool_message['content']
            # Match the model's bundled Jinja template: mapping and iterable
            # tool results (including strings) are serialized with ``tojson``.
            if isinstance(tool_content, (Mapping, Iterable)):
                tool_content = json.dumps(tool_content, ensure_ascii=False)
            rendered.append(
                f'{self.start_token}ipython{self.end_token}\n\n'
                f'{tool_content}{self.eot_token}')
        rendered.append(f'{self.start_token}assistant{self.end_token}\n\n')
        return assistant_content, rendered


def register_llama31_native_agent_template() -> None:
    """Register the opt-in template without modifying the built-in mapping."""
    existing = agent_template_map.get(AGENT_TEMPLATE_NAME)
    if existing is not None and existing is not Llama31NativeAgentTemplate:
        raise RuntimeError(
            f'Agent template name {AGENT_TEMPLATE_NAME!r} is already registered by {existing!r}.')
    agent_template_map[AGENT_TEMPLATE_NAME] = Llama31NativeAgentTemplate


register_llama31_native_agent_template()
