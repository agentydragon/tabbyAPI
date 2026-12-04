import json
import re

from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

"""
Harmony (gpt-oss) - structural message format

Tool calls are not delimited by tags in plain text; they are commentary
messages addressed to a recipient. The Harmony stream parser emits each one
on the tool channel as:

    <|channel|>commentary to=functions.__NAME__ <|constrain|>json<|message|>__JSON_ARGS__<|call|>

The recipient may also precede the channel (`assistant
to=functions.x<|channel|>commentary json<|message|>...`), as the chat
template renders it. One call per message; the model stops at <|call|>, so
in practice there is at most one call per generation.

This format requires the Harmony stream parser and is selected automatically
for Harmony models; TOOLCALL_START/END are None since there are no tags for
TagStreamParser to scan for.
"""

TOOLCALL_START = None
TOOLCALL_END = None

DETECT = FormatSignature(
    template_markers=("<|channel|>", "<|message|>", "<|call|>"),
    special_tokens=("<|channel|>", "<|message|>", "<|call|>", "<|return|>"),
    architectures=("GptOss",),
    structured=True,
)

_RECIPIENT = re.compile(r"\bto=([^\s<]+)")
_CALL_END = "<|call|>"


def _parse_segment(segment: str, *, complete: bool = False) -> ToolCall | None:
    header, opener, body = segment.partition("<|message|>")
    recipient = _RECIPIENT.search(header) if opener else None
    if not recipient:
        return None
    func_name = recipient.group(1).removeprefix("functions.")

    args_json = body.strip()
    try:
        args = json.loads(args_json)
    except json.JSONDecodeError:
        if complete:
            return None
        xlogger.warning(
            "harmony: Tool call arguments are not valid JSON, passing through as-is",
            {"func_name": func_name, "args": args_json},
        )
    else:
        if complete and (not func_name or not isinstance(args, dict)):
            return None
        args_json = json.dumps(args, ensure_ascii=False)

    return ToolCall(function=Tool(name=func_name, arguments=args_json))


def parse_toolcalls(text: str) -> list[ToolCall]:
    results = [call for segment in text.split(_CALL_END) if (call := _parse_segment(segment))]

    xlogger.debug(
        f"harmony: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
    return results


def parse_complete_toolcalls(text, param_types):
    if not text.endswith(_CALL_END):
        return []
    call = _parse_segment(text.removesuffix(_CALL_END), complete=True)
    return [call] if call else []
