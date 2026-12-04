import re
import json
from itertools import zip_longest
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import (
    FormatSignature,
    complete_key_value_args,
    complete_matches,
    unframed_param_value,
)

"""
GLM-4.5 / GLM-4.6 / GLM-4.7 family - XML with interleaved key/value pairs
Also used verbatim by inclusionAI's Ling 3.x models (BailingMoeV3).

Raw format:
    <tool_call>__FUNCTION_NAME__
    <arg_key>__PARAMETER_NAME_1__</arg_key>
    <arg_value>__PARAMETER_VALUE_1__</arg_value>
    <arg_key>__PARAMETER_NAME_2__</arg_key>
    <arg_value>__PARAMETER_VALUE_2__</arg_value>
    ...
    </tool_call>

The function name appears as bare text immediately after <tool_call> (on the
same line or the next). Arguments are interleaved <arg_key>/<arg_value> pairs,
NOT nested inside a function/invoke wrapper. Multiple <tool_call> blocks may
appear for parallel tool calls.

Note: This format does NOT apply to GLM-4 or earlier models, which use a
different tool call mechanism.
"""

TOOLCALL_START = "<tool_call>"
TOOLCALL_END = "</tool_call>"

DETECT = FormatSignature(
    template_markers=("<tool_call>", "<arg_key>"),
    special_tokens=("<arg_key>", "<arg_value>"),
    architectures=("Glm4", "Glm5", "GlmMoe", "Laguna", "Spark2_5", "BailingMoe"),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNC_NAME = re.compile(r"^(.*?)(?=<arg_key>|$)", re.DOTALL)
_ARG_KEY = re.compile(r"<arg_key>(.*?)</arg_key>", re.DOTALL)
_ARG_VALUE = re.compile(r"<arg_value>(.*?)</arg_value>", re.DOTALL)
_NAME = re.compile(r"\s*([^<\s]+)\s*")
_PAIR = re.compile(r"<arg_key>([^<]*)</arg_key>\s*" + _ARG_VALUE.pattern, re.DOTALL)


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    return _parse_calls(text, param_types)


def _parse_calls(text, param_types, *, complete=False):
    matches = complete_matches(_OUTER, text) if complete else _OUTER.finditer(text)
    names = _NAME if complete else _FUNC_NAME
    results = []
    for om in matches:
        inner = om.group(1)

        # Extract function name: everything before the first <arg_key>
        name_match = names.match(inner)
        func_name = name_match[1].strip() if name_match else ""
        if not func_name:
            if complete:
                return []
            continue

        declared = (param_types or {}).get(func_name, {})
        if complete:
            args = complete_key_value_args(inner[name_match.end() :], _PAIR, declared)
        else:
            keys = [m[1].strip() for m in _ARG_KEY.finditer(inner)]
            values = [m[1] for m in _ARG_VALUE.finditer(inner)]
            args = {
                key: unframed_param_value(val, declared.get(key))
                for key, val in zip_longest(keys, values)
            }

        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    xlogger.debug(
        f"glm4: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    return _parse_calls(text, param_types, complete=True)
