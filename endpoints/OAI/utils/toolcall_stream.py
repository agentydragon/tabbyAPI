"""Encode tool-call events as OpenAI argument fragments and completed calls."""

import json
from typing import Optional

from common.logger import xlogger
from endpoints.OAI.types.tools import Tool, ToolCall
from endpoints.OAI.utils.toolcall_formats.common import coerce_param_value

# First characters whose stripped value may still json.loads() to something
# other than the exact input string, per coerce_param_value(). Such values
# are emitted whole at parameter close instead of being streamed.
_JSONY_START = set('"{[0123456789-')

# Once the value diverges from a JSON keyword it can stream as a string.
_JSON_KEYWORDS = ("true", "false", "null")


def _is_streamable(stripped: str) -> bool:
    """
    True once the stripped value accumulated so far provably cannot parse as
    a JSON literal, i.e. coerce_param_value() will return it as a plain
    string and json.dumps() will quote it exactly as it is streamed.
    """

    if not stripped:
        return False
    if stripped[0] in _JSONY_START:
        return False
    for keyword in _JSON_KEYWORDS:
        if keyword.startswith(stripped):
            return False
    return True


def _esc(text: str) -> str:
    """JSON-escape a text fragment without surrounding quotes."""

    return json.dumps(text, ensure_ascii=False)[1:-1]


class ToolCallDeltaEmitter:
    """
    Assembles OpenAI tool_calls deltas from format-independent events. A format
    tokenizer calls open_call / open_param / value_text / close_param /
    close_call with the frame's delta list; each call appends the deltas that
    are ready.
    """

    def __init__(self, param_types: Optional[dict] = None):
        self.param_types = param_types or {}
        self.calls: list[ToolCall] = []
        self._call: ToolCall
        self._fragments: list[str] = []
        self._first_param = True
        self._keys: set[str] = set()

        self._param_key: Optional[str] = None
        self._declared: Optional[str] = None
        self._raw = ""
        self._streaming = False
        self._sent = ""

    def _arg_fragment(self, fragment: str) -> dict:
        self._fragments.append(fragment)
        return {"index": len(self.calls), "function": {"arguments": fragment}}

    def _emit(self, deltas: list, delta: dict):
        # Merge consecutive fragments for the same index into one entry so a
        # frame never carries two deltas for the same tool call.
        if deltas and deltas[-1].get("index") == delta.get("index"):
            deltas[-1]["function"]["arguments"] += delta["function"]["arguments"]
        else:
            deltas.append(delta)

    def _param_prefix(self) -> str:
        key = json.dumps(self._param_key, ensure_ascii=False)
        if self._first_param:
            self._first_param = False
            return key + ": "
        return ", " + key + ": "

    # -- events

    def open_call(self, name: str, deltas: list):
        self._call = ToolCall(function=Tool(name=name, arguments=""))
        self._first_param = True
        self._keys = set()
        self._fragments = ["{"]
        self._emit(
            deltas,
            {
                "index": len(self.calls),
                "id": self._call.id,
                "type": "function",
                "function": {"name": name, "arguments": "{"},
            },
        )

    def close_call(self, deltas: list):
        self._emit(deltas, self._arg_fragment("}"))
        self._call.function.arguments = "".join(self._fragments)
        self.calls.append(self._call)
        self._fragments.clear()

    def open_param(self, key: str, deltas: list):
        self._param_key = key
        if key in self._keys:
            xlogger.debug(
                "Duplicate parameter in tool call stream",
                {"function": self._call.function.name, "key": key},
            )
        self._keys.add(key)
        self._declared = self.param_types.get(self._call.function.name, {}).get(key)
        self._raw = ""
        self._streaming = False
        self._sent = ""

    def value_text(self, text: str, deltas: list):
        if not text:
            return

        self._raw += text
        candidate = self._text_value()

        if not self._streaming:
            if not candidate:
                return
            if self._declared == "string":
                streamable = True
            elif self._declared is not None:
                # A typed non-string value is parsed when it closes
                streamable = False
            else:
                streamable = _is_streamable(candidate)
            if streamable:
                self._streaming = True
                self._sent = candidate
                self._emit(deltas, self._arg_fragment(self._param_prefix() + '"' + _esc(candidate)))
            return

        # Trailing framing stays buffered until later text makes it interior.
        new = candidate[len(self._sent) :]
        if new:
            self._sent = candidate
            self._emit(deltas, self._arg_fragment(_esc(new)))

    def _text_value(self) -> str:
        if self._declared == "string":
            return self._raw.removeprefix("\n").removesuffix("\n")
        return self._raw.strip()

    def close_param(self, deltas: list):
        if self._streaming:
            self._emit(deltas, self._arg_fragment('"'))
        else:
            value = (
                self._text_value()
                if self._declared == "string"
                else coerce_param_value(self._raw, self._declared)
            )
            try:
                encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except ValueError:
                # Python accepts non-finite numbers that JSON tool arguments cannot represent.
                encoded = json.dumps(self._raw.strip(), ensure_ascii=False)
            self._emit(deltas, self._arg_fragment(self._param_prefix() + encoded))

        self._param_key = None
        self._declared = None
        self._raw = ""
        self._streaming = False
        self._sent = ""
