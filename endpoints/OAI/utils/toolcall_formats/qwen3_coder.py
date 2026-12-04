import re
import json
from common.errors import GrammarParseError
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import (
    FormatSignature,
    coerce_param_value,
    complete_matches,
    excluding,
)

"""
Qwen3.5 / Qwen3-Coder - pseudo-XML syntax

Raw format:
    <tool_call>
        <function=__FUNCTION_NAME__>
            <parameter=__PARAMETER_NAME_1__>
                __PARAMETER_1__
            </parameter>
            <parameter=__PARAMETER_NAME_2__>
                __PARAMETER_2__
            </parameter>
            ...
        </function>
    </tool_call>
"""

# TODO: the outer <tool_call> wrapper is supposedly optional in some deployments; the parser
#   handles both, but detecting tool calls in the stream currently relies on <tool_call> being
#   emitted by the model.

TOOLCALL_START = "<tool_call>"
TOOLCALL_END = "</tool_call>"

DETECT = FormatSignature(
    template_markers=("<tool_call>", "<function="),
    special_tokens=("<tool_call>", "</tool_call>"),
    architectures=("Qwen3_5", "Qwen3Next", "Qwen4", "Qwen3Coder", "Step3", "NemotronH"),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNC = re.compile(r"<function=([^>\s]+)[^>]*>(.*?)</function>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)[^>]*>(.*?)</parameter>", re.DOTALL)


def strip_parameter_delimiters(value: str) -> str:
    """Remove the single newline on each side of a value in the Qwen template."""
    return value.removeprefix("\n").removesuffix("\n")


def parse_toolcalls(text: str, param_types=None, *, complete=False) -> list[ToolCall]:
    matches = complete_matches if complete else re.Pattern.finditer
    outer = list(matches(_OUTER, text))
    # The standalone parser also accepts bare function blocks.
    blocks = [m.group(1) for m in outer] if outer else [text]
    results = []
    for inner in blocks:
        functions = list(matches(_FUNC, inner))
        if complete and not functions:
            return []
        for fm in functions:
            func_name = fm.group(1)
            func_body = fm.group(2)
            declared = (param_types or {}).get(func_name, {})
            args: dict[str, any] = {}
            for pm in matches(_PARAM, func_body):
                key = pm.group(1).strip()
                value = pm.group(2)
                kind = declared.get(key)
                if kind == "string":
                    args[key] = strip_parameter_delimiters(value)
                else:
                    args[key] = coerce_param_value(value, kind)

            args_json = json.dumps(args, ensure_ascii=False)
            results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    xlogger.debug(
        f"qwen3_coder: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    return parse_toolcalls(text, param_types, complete=True)


def call_grammar(functions):
    def tag_name(name):
        if not re.fullmatch(r"[^<>\s=]+", name):
            raise GrammarParseError(f"Cannot represent {name!r} as a Qwen tool tag.")
        return name

    names = " | ".join(json.dumps("<function=" + tag_name(fn.name) + ">") for fn in functions)
    return [
        f"function_open: {names}",
        'body: function_open ws parameter* "</function>"',
        'parameter: "<parameter=" KEY ">" value ws',
        "KEY: /[^<>\\s=]+/",
        'value[lazy]: RAW "</parameter>"',
        "RAW: " + excluding("</parameter>", "</function>", TOOLCALL_START, TOOLCALL_END),
    ]
