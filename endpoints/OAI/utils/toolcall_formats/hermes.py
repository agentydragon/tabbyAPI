import json
import re

from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, complete_matches

"""
Hermes-style JSON tool calls: Qwen2.5 / Qwen3 (original), SmolLM3, Nous Hermes
and most fine-tunes trained on the same template.

Raw format:
    <tool_call>
    {"name": "__FUNCTION_NAME__", "arguments": {"__PARAMETER_NAME_1__": ...}}
    </tool_call>

One JSON object per <tool_call> block; parallel calls are consecutive blocks.
"""

TOOLCALL_START = "<tool_call>"
TOOLCALL_END = "</tool_call>"

DETECT = FormatSignature(
    # The template's tool instructions spell out the JSON shape. The other
    # <tool_call> formats carry <function= or <arg_key> instead
    template_markers=("<tool_call>", ('{"name":', '{\\"name\\":')),
    template_exclude=("<function=", "<arg_key>"),
    special_tokens=("<tool_call>", "</tool_call>"),
    architectures=("Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "SmolLM3"),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _parse_block(block: str):
    """Parse one block's JSON object, tolerating text around it."""

    block = block.strip()
    try:
        return json.loads(block)
    except (json.JSONDecodeError, ValueError):
        pass

    # The model sometimes wraps the object in a code fence or adds a trailing
    # note; take the outermost braces
    start, end = block.find("{"), block.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(block[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None


def parse_toolcalls(text: str) -> list[ToolCall]:
    results = []
    for match in _OUTER.finditer(text):
        call = _parse_block(match.group(1))
        if not isinstance(call, dict) or not call.get("name"):
            continue

        args = call.get("arguments", call.get("parameters", {}))
        if isinstance(args, str):
            # Arguments already serialized; keep them if they're valid JSON
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                args = {"input": args}
        if args is None:
            args = {}

        results.append(
            ToolCall(
                function=Tool(
                    name=str(call["name"]), arguments=json.dumps(args, ensure_ascii=False)
                )
            )
        )

    xlogger.debug(
        f"hermes: Parsed {len(results)} tool calls", {"raw_text": text, "results": results}
    )
    return results


def parse_complete_toolcalls(text, param_types):
    results = []
    for match in complete_matches(_OUTER, text):
        block = match.group(1).strip()
        # Preserve the fenced JSON some Hermes models emit.
        if block.startswith("```"):
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", block, re.DOTALL)
            if not fenced:
                return []
            block = fenced.group(1)
        call = json.loads(block)
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
            return []
        args = call.get("arguments", call.get("parameters", {}))
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            return []
        results.append(
            ToolCall(
                function=Tool(name=call["name"], arguments=json.dumps(args, ensure_ascii=False))
            )
        )
    return results


def tool_call_body_rules(functions):
    names = " | ".join(json.dumps(json.dumps(fn.name, ensure_ascii=False)) for fn in functions)
    return [
        r'body: "{" ws (name ws "," ws arguments | arguments ws "," ws name) ws "}"',
        r'name: "\"name\"" ws ":" ws NAME',
        f"NAME: {names}",
        r'arguments: "\"arguments\"" ws ":" ws object',
        'object: %json {"type":"object"}',
    ]
