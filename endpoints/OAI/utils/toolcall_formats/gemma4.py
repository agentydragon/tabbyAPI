import re
import json
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, complete_matches

"""
Gemma-4 - pseudo-JSON syntax

Raw format:
    <|tool_call>call:function_name{
        key1:<|"|>value1<|"|>,
        key2:true,
        nested:{inner:<|"|>value<|"|>}
    }<tool_call|>
"""

TOOLCALL_START = "<|tool_call>"
TOOLCALL_END = "<tool_call|>"

DETECT = FormatSignature(
    template_markers=("<|tool_call>", "<tool_call|>"),
    special_tokens=("<|tool_call>", "<tool_call|>"),
    architectures=("Gemma4",),
    reasoning_tags=("<|channel>thought", "<channel|>"),
)

_CALL_PATTERN = re.compile(
    r"<\|tool_call>call:\s*([a-zA-Z0-9_.-]+)\s*\{(.*?)\}<tool_call\|>", re.DOTALL
)
_JSON_TOKEN = re.compile(
    r'"[^"\\]*(?:\\.[^"\\]*)*"|<\|"\|>(.*?)<\|"\|>|([a-zA-Z0-9_]+)\s*:', re.DOTALL
)


def _gemma_to_json(raw_args: str) -> dict:
    def to_json(match):
        if match[1] is not None:
            return json.dumps(match[1])
        if match[2] is not None:
            return json.dumps(match[2]) + ":"
        return match[0]

    # Translate custom strings and bare keys while preserving standard JSON strings.
    return json.loads("{" + _JSON_TOKEN.sub(to_json, raw_args) + "}")


def parse_toolcalls(text: str) -> list[ToolCall]:
    return _parse_calls(text)


def _parse_calls(text: str, *, complete=False) -> list[ToolCall]:
    results = []
    matches = complete_matches(_CALL_PATTERN, text) if complete else _CALL_PATTERN.finditer(text)
    for m in matches:
        func_name = m.group(1)
        raw_args = m.group(2)

        try:
            args_dict = _gemma_to_json(raw_args)
        except json.JSONDecodeError as e:
            if complete:
                raise
            xlogger.debug(
                "gemma4: JSON decoding failed for raw args", {"text": raw_args, "error": str(e)}
            )
            args_dict = {}

        # Standardize strictly to JSON for endpoints wrapper
        args_json = json.dumps(args_dict, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    xlogger.debug(
        f"gemma4: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    return _parse_calls(text, complete=True)
