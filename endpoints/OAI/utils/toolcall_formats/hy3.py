import re
import json
from itertools import zip_longest
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import (
    FormatSignature,
    complete_key_value_args,
    complete_matches,
    framed_bodies,
    unframed_param_value,
)

"""
Hy3 (Tencent Hunyuan) - tokenized XML with interleaved key/value pairs

Raw format:
    <tool_calls:opensource>
    <tool_call:opensource>__FUNCTION_NAME__<tool_sep:opensource>
    <arg_key:opensource>__PARAMETER_NAME_1__</arg_key:opensource>
    <arg_value:opensource>__PARAMETER_VALUE_1__</arg_value:opensource>
    <arg_key:opensource>__PARAMETER_NAME_2__</arg_key:opensource>
    <arg_value:opensource>__PARAMETER_VALUE_2__</arg_value:opensource>
    ...
    </tool_call:opensource>
    ...
    </tool_calls:opensource>

Every tag is a single added token; the ':opensource' suffix is part of the
token string. Parallel calls appear as multiple <tool_call:opensource> blocks
inside a single <tool_calls:opensource> wrapper, which the model closes before
emitting EOS. String argument values are rendered raw; other types are
rendered as JSON.
"""

TOOLCALL_START = "<tool_calls:opensource>"
TOOLCALL_END = "</tool_calls:opensource>"

# Hy4 (Flash) writes the same calls without <tool_sep:opensource>, which the
# name pattern below allows for. Its template builds every tag from the suffix,
# '<tool_calls{}>'.format(HYTK) with HYTK = ':opensource', so the full tag never
# appears literally there
DETECT = FormatSignature(
    template_markers=(("<tool_calls:opensource>", "<tool_calls{}>"), ":opensource"),
    special_tokens=("<tool_calls:opensource>", "<arg_key:opensource>"),
    architectures=("HunYuan", "Hunyuan", "HYV4"),
    reasoning_tags=("<think:opensource>", "</think:opensource>"),
)

_OUTER = re.compile(r"<tool_call:opensource>(.*?)</tool_call:opensource>", re.DOTALL)
_FUNC_NAME = re.compile(r"^(.*?)(?=<tool_sep:opensource>|<arg_key:opensource>|$)", re.DOTALL)
_ARG_KEY = re.compile(r"<arg_key:opensource>(.*?)</arg_key:opensource>", re.DOTALL)
_ARG_VALUE = re.compile(r"<arg_value:opensource>(.*?)</arg_value:opensource>", re.DOTALL)
_NAME = re.compile(r"\s*([^<\s]+)\s*(?:<tool_sep:opensource>)?")
_PAIR = re.compile(
    r"<arg_key:opensource>([^<]*)</arg_key:opensource>\s*" + _ARG_VALUE.pattern, re.DOTALL
)


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    return _parse_calls(text, param_types)


def _parse_calls(text, param_types, *, complete=False):
    matches = complete_matches(_OUTER, text) if complete else _OUTER.finditer(text)
    names = _NAME if complete else _FUNC_NAME
    results = []
    for om in matches:
        inner = om.group(1)

        # Extract function name: everything before <tool_sep:opensource>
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
        f"hy3: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    results = []
    for body in framed_bodies(text, TOOLCALL_START, TOOLCALL_END):
        calls = _parse_calls(body, param_types, complete=True)
        if not calls:
            return []
        results.extend(calls)
    return results
