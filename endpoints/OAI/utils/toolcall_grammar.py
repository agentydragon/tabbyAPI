"""Build a grammar for native calls in a chat response, from the request's tools."""

import json

from common.errors import GrammarParseError
from endpoints.OAI.utils import tools as formats


def excluding(*markers):
    """A text lexeme cannot consume a delimiter, including its ordinary-token spelling."""
    any_text = "/(?s:.*)/"
    choices = " | ".join(json.dumps(marker) for marker in markers)
    return f"{any_text} & ~({any_text} ({choices}) {any_text})"


def tool_call_grammar(request, tool_format, single_id):
    parser = formats.ALL_TOOLCALL_FORMATS.get(tool_format)
    body = getattr(parser, "call_grammar", None)
    if not body:
        raise GrammarParseError(f"Constrained calls are unsupported for {tool_format!r}.")
    functions = [tool.function for tool in request.tools or []]
    choice = request.tool_choice
    if choice is not None and not isinstance(choice, str):
        functions = [fn for fn in functions if fn.name == choice.function.name]
    if not functions or choice == "none":
        raise GrammarParseError("Constrained tool calls require at least one eligible function.")

    opening, closing = parser.TOOLCALL_START, parser.TOOLCALL_END

    def marker(text):
        # Added tokens and a sequence of ordinary tokens can decode to the same tag.
        token_id = single_id(text)
        literal = json.dumps(text)
        return literal if token_id is None else f"({literal} | <[{token_id}]>)"

    auto = choice in (None, "auto")
    if auto:
        sequence = "call* text" if request.parallel_tool_calls is not False else "call? text"
    else:
        sequence = "call (ws call)*" if request.parallel_tool_calls is not False else "call"
    rules = [
        f"start: {sequence}",
        "text: TEXT",
        f"TEXT: {excluding(opening)}",
        "ws: /[ \\t\\r\\n]*/",
        f"call: header ws body ws {marker(closing)}",
    ]
    if auto:
        rules.append(f"word_header[lazy]: TEXT {json.dumps(opening)}")
        token_id = single_id(opening)
        rules.append(
            "header: word_header" + (f" | text <[{token_id}]>" if token_id is not None else "")
        )
    else:
        rules.append(f"header: {marker(opening)}")
    return "\n".join(rules + body(functions)) + "\n"
