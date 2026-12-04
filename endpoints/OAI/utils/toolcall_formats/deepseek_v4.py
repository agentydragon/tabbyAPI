import re
import json
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import (
    FormatSignature,
    complete_matches,
    framed_bodies,
)

"""
DeepSeek-V4 - DSML invoke blocks with explicitly typed parameters

Raw format:
    <｜DSML｜tool_calls>
    <｜DSML｜invoke name="__FUNCTION_NAME__">
    <｜DSML｜parameter name="__PARAM_1__" string="true|false">__VALUE_1__</｜DSML｜parameter>
    <｜DSML｜parameter name="__PARAM_2__" string="true|false">__VALUE_2__</｜DSML｜parameter>
    </｜DSML｜invoke>
    <｜DSML｜invoke name="__FUNCTION_NAME_2__">
    ...
    </｜DSML｜invoke>
    </｜DSML｜tool_calls>

The string attribute makes parameter typing explicit: string="true" values
are taken verbatim, string="false" values are parsed as JSON. ｜DSML｜ is a
single added token; the rest of each tag is ordinary text.

DeepSeek-V4.1 writes the same blocks with a space after the token and a
shorter outer tag (<｜DSML｜ calls>, see deepseek_v41.py). The invoke and
parameter patterns here accept both spellings, so a V4.1 model that ends up
on this parser still has its calls parsed; only the outer tag differs.

Note that the model's chat template requires tool results to appear in the
same order as the corresponding tool calls; the server sorts tool messages
before templating to guarantee this.
"""

TOOLCALL_START = "<｜DSML｜tool_calls>"
TOOLCALL_END = "</｜DSML｜tool_calls>"

DETECT = FormatSignature(
    template_markers=("<｜DSML｜tool_calls>",),
    special_tokens=("｜DSML｜",),
    architectures=("DeepseekV4",),
    reasoning_tags=("<think>", "</think>"),
)

_INVOKE = re.compile(r'<｜DSML｜ ?invoke name="([^"]*)">(.*?)</｜DSML｜ ?invoke>', re.DOTALL)
_PARAM = re.compile(
    r'<｜DSML｜ ?parameter name="([^"]*)" string="(true|false)">(.*?)</｜DSML｜ ?parameter>',
    re.DOTALL,
)


def parse_toolcalls(text: str, log_name: str = "deepseek_v4", *, complete=False) -> list[ToolCall]:
    results = []
    matches = complete_matches if complete else re.Pattern.finditer
    for im in matches(_INVOKE, text):
        func_name = im.group(1).strip()
        if not func_name:
            if complete:
                return []
            continue

        args = {}
        for pm in matches(_PARAM, im.group(2)):
            param_name, is_string, value = pm.groups()
            if complete and not param_name:
                return []
            if is_string == "true":
                args[param_name] = value
            else:
                try:
                    args[param_name] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    if complete:
                        raise
                    args[param_name] = value

        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    xlogger.debug(
        f"{log_name}: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    return parse_framed_invokes(text, TOOLCALL_START, TOOLCALL_END)


def parse_framed_invokes(text, start, end):
    results = []
    for body in framed_bodies(text, start, end):
        calls = parse_toolcalls(body, complete=True)
        if not calls:
            return []
        results.extend(calls)
    return results
