import re
import json
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import (
    FormatSignature,
    complete_matches,
    unframed_param_value,
)

"""
MiniMax M2 family (M2, M2.1, M2.5) - structured XML syntax

Raw format:
    <minimax:tool_call>
        <invoke name="__FUNCTION_NAME__">
            <parameter name="__PARAMETER_NAME_1__">__PARAMETER_1__</parameter>
            <parameter name="__PARAMETER_NAME_2__">__PARAMETER_2__</parameter>
            ...
        </invoke>
    </minimax:tool_call>

Multiple <invoke> blocks may appear within a single <minimax:tool_call> wrapper
for parallel tool calls. The input text may contain multiple <minimax:tool_call>
blocks.

Note: This format does NOT apply to MiniMax-M1, which uses a different
JSON-based tool call format.
"""

TOOLCALL_START = "<minimax:tool_call>"
TOOLCALL_END = "</minimax:tool_call>"

DETECT = FormatSignature(
    template_markers=("<minimax:tool_call>",),
    special_tokens=("<minimax:tool_call>", "</minimax:tool_call>"),
    architectures=("MiniMax",),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<minimax:tool_call>(.*?)</minimax:tool_call>", re.DOTALL)
_INVOKE = re.compile(r'<invoke\s+name="([^"]+)"[^>]*>(.*?)</invoke>', re.DOTALL)
_PARAM = re.compile(r'<parameter\s+name="([^"]+)"[^>]*>(.*?)</parameter>', re.DOTALL)


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    return _parse_calls(text, param_types)


def _parse_calls(text, param_types, *, complete=False):
    matches = complete_matches if complete else re.Pattern.finditer
    results = []
    for om in matches(_OUTER, text):
        inner = om.group(1)
        count = len(results)
        for im in matches(_INVOKE, inner):
            func_name = im.group(1)
            if complete and not func_name.strip():
                return []
            func_body = im.group(2)
            declared = (param_types or {}).get(func_name, {})
            args: dict[str, any] = {}
            for pm in matches(_PARAM, func_body):
                key = pm.group(1).strip()
                if complete and not key:
                    return []
                args[key] = unframed_param_value(pm.group(2), declared.get(key))

            args_json = json.dumps(args, ensure_ascii=False)
            results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))
        if complete and len(results) == count:
            return []

    xlogger.debug(
        f"minimax_m2: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    return _parse_calls(text, param_types, complete=True)
