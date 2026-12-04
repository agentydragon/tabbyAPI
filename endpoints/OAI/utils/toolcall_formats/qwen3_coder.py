import json
import re

from common.errors import GrammarParseError
from endpoints.OAI.types.tools import ToolCall
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, excluding
from endpoints.OAI.utils.toolcall_stream import ToolCallDeltaEmitter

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

_FUNCTION_OPEN = re.compile(r"<function=([^<>\s]+)(?:\s+[^<>]*)?>")
_PARAMETER_OPEN = re.compile(r"<parameter=([^<>\s]+)(?:\s+[^<>]*)?>")
_FUNCTION_END = "</function>"
_PARAMETER_END = "</parameter>"
_VALUE_ENDS = (_PARAMETER_END, _FUNCTION_END, TOOLCALL_END)
_VALUE_BOUNDARY = re.compile("|".join(map(re.escape, _VALUE_ENDS)))


class QwenToolCallParser:
    """Parse the tool channel once. Deltas are provisional until finish succeeds."""

    def __init__(self, param_types=None):
        self._emitter = ToolCallDeltaEmitter(param_types)
        self._state = "outside"
        self._buf = ""

    def finish(self) -> list[ToolCall]:
        """Only publish a batch after every wrapper, function and parameter closed."""
        if self._state != "outside" or self._buf:
            return []
        return self._emitter.calls

    def feed(self, text: str) -> list[dict]:
        deltas = []
        remaining: str | None = text
        while remaining:
            fragments, remaining = self.consume_frame(remaining)
            deltas.extend(fragments)
        return deltas

    def consume_frame(self, text: str) -> tuple[list[dict], str | None]:
        """Consume through one wrapper. Return its deltas and any text after it.

        A None remainder means the frame has not closed, including on invalid input.
        An empty string means the closing delimiter ended exactly at the chunk boundary.
        """
        deltas = []
        if self._state == "invalid":
            return deltas, None
        self._buf += text
        while self._buf:
            if self._state == "value":
                match = _VALUE_BOUNDARY.search(self._buf)
                if not match:
                    # Hold only the suffix that could finish a delimiter next time.
                    start = self._buf.rfind("<")
                    if start < 0 or not any(
                        tag.startswith(self._buf[start:]) for tag in _VALUE_ENDS
                    ):
                        start = len(self._buf)
                    self._emitter.value_text(self._buf[:start], deltas)
                    self._buf = self._buf[start:]
                    break
                self._emitter.value_text(self._buf[: match.start()], deltas)
                tag = match.group()
                self._buf = self._buf[match.end() :]
            else:
                self._buf = self._buf.lstrip()
                if not self._buf:
                    break
                if not self._buf.startswith("<"):
                    self._state = "invalid"
                    self._buf = ""
                    break
                end = self._buf.find(">")
                if end < 0:
                    break
                tag = self._buf[: end + 1]
                self._buf = self._buf[end + 1 :]

            if self._state == "outside" and tag == TOOLCALL_START:
                self._state = "expect_function"
            elif self._state in ("expect_function", "after_function") and (
                m := _FUNCTION_OPEN.fullmatch(tag)
            ):
                self._emitter.open_call(m[1], deltas)
                self._state = "function"
            elif self._state == "function" and (m := _PARAMETER_OPEN.fullmatch(tag)):
                self._emitter.open_param(m[1], deltas)
                self._state = "value"
            elif self._state == "value" and tag == _PARAMETER_END:
                self._emitter.close_param(deltas)
                self._state = "function"
            elif self._state == "function" and tag == _FUNCTION_END:
                self._emitter.close_call(deltas)
                self._state = "after_function"
            elif self._state == "after_function" and tag == TOOLCALL_END:
                self._state = "outside"
                remainder, self._buf = self._buf, ""
                return deltas, remainder
            else:
                self._state = "invalid"
                self._buf = ""
                break
        return deltas, None


def parse_complete_toolcalls(text, param_types):
    parser = QwenToolCallParser(param_types)
    parser.feed(text)
    return parser.finish()


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    # Standalone callers may supply the function body without its tool-channel wrapper.
    if text.lstrip().startswith("<function="):
        text = TOOLCALL_START + text + TOOLCALL_END
    return parse_complete_toolcalls(text, param_types)


def tool_call_body_rules(functions):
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
        # RAW admits the ordinary spelling; tool_open also admits the added token.
        "value: (RAW tool_open)* value_end",
        'value_end[lazy]: RAW "</parameter>"',
        "RAW: " + excluding(*_VALUE_ENDS),
    ]
