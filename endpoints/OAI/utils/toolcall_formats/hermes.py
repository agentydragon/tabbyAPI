import json
import re

from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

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

_FRAME_META = re.compile(r'["<]')
_STRING_META = re.compile(r'["\\]')


class HermesToolFrame:
    """Find a closing tag outside JSON strings, including across chunks."""

    def __init__(self):
        self._in_string = False
        self._escaped = False
        self._pending = ""

    def consume_frame(self, text: str) -> tuple[str, str | None]:
        """Return tool text and the remainder after the closing tag, if found."""
        text = self._pending + text
        end, closed = self._scan(text)
        self._pending = "" if closed else text[end:]
        return text[:end], text[end:] if closed else None

    def _scan(self, text: str, pos: int = 0) -> tuple[int, bool]:
        """Consume through the closing tag, holding only a partial closing tag."""
        while pos < len(text):
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                    pos += 1
                match = _STRING_META.search(text, pos)
                if not match:
                    break
                self._escaped = match[0] == "\\"
                self._in_string = self._escaped
            else:
                match = _FRAME_META.search(text, pos)
                if not match:
                    break
                if match[0] == '"':
                    self._in_string = True
                elif text.startswith(TOOLCALL_END, match.start()):
                    return match.start() + len(TOOLCALL_END), True
                elif len(text) - match.start() < len(TOOLCALL_END) and TOOLCALL_END.startswith(
                    text[match.start() :]
                ):
                    return match.start(), False
            pos = match.end()
        return len(text), False


def _blocks(text: str, *, complete: bool = False):
    pos = 0
    while (start := text.find(TOOLCALL_START, pos)) != -1:
        if complete and text[pos:start].strip():
            raise ValueError("Unexpected text before a complete Hermes tool call")
        body = start + len(TOOLCALL_START)
        end, closed = HermesToolFrame()._scan(text, body)
        if not closed:
            break
        yield text[body : end - len(TOOLCALL_END)]
        pos = end
    if complete and text[pos:].strip():
        raise ValueError("Incomplete Hermes tool call")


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
    for block in _blocks(text):
        call = _parse_block(block)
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
    for block in _blocks(text, complete=True):
        block = block.strip()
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
