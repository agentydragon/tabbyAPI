"""Build a grammar for native calls in a chat response, from the request's tools."""

import json
from collections.abc import Collection

from common.errors import GrammarParseError
from endpoints.OAI.utils import tools as formats
from endpoints.OAI.utils.toolcall_formats.common import excluding


def tool_call_grammar(
    request,
    tool_format,
    single_id,
    *,
    reasoning_start: str | None = None,
    reasoning_end: str | None = None,
    reasoning_tokens: Collection[int] = (),
    start_in_reasoning: bool = False,
):
    parser = formats.ALL_TOOLCALL_FORMATS.get(tool_format)
    body_rules = getattr(parser, "tool_call_body_rules", None)
    if not body_rules:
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
    can_open_thought = bool(reasoning_start and reasoning_end)
    thought = "thought* " if can_open_thought else ""
    if auto:
        sequence = "call* text" if request.parallel_tool_calls is not False else "call? text"
    else:
        first = "ws thought* call" if can_open_thought else "call"
        sequence = first if request.parallel_tool_calls is False else f"{first} (ws {thought}call)*"

    if start_in_reasoning:
        if not reasoning_end:
            raise GrammarParseError("Constrained calls require a reasoning-end tag.")
        start = f"thought_end {'ws ' if not auto and not can_open_thought else ''}{sequence}"
        if auto:
            start += " | thought_tail"
    else:
        start = sequence

    rules = [f"start: {start}"]
    rules += [
        "ws: /[ \\t\\r\\n]*/",
        f"tool_open: {marker(opening)}",
        f"call: header ws body ws {marker(closing)}",
    ]
    if auto:
        text_markers = [opening, reasoning_start] if can_open_thought else [opening]
        text_tail = "(TEXT | thought_head thought_tail)" if can_open_thought else "TEXT"
        rules.extend([f"TEXT: {excluding(*text_markers)}", f"text: {thought}{text_tail}"])
        rules.append(f"word_header[lazy]: TEXT {json.dumps(opening)}")
        token_id = single_id(opening)
        rules.append(f"header: {thought}{_marker_end('word_header', 'TEXT', token_id)}")
    else:
        rules.append("header: tool_open")

    if can_open_thought or start_in_reasoning:
        end_id = single_id(reasoning_end)
        # llguidance's text lexemes exclude special tokens. Allow their IDs
        # separately so native tool markers can still occur inside thought.
        tokens = sorted(set(reasoning_tokens) - {end_id})
        prefix = "(THOUGHT reasoning_token)* " if tokens else ""
        rules.extend(
            [
                f"THOUGHT: {excluding(reasoning_end)}",
                f"word_end[lazy]: THOUGHT {json.dumps(reasoning_end)}",
                f"thought_end: {prefix}{_marker_end('word_end', 'THOUGHT', end_id)}",
            ]
        )
        if auto:
            rules.append(f"thought_tail: {prefix}THOUGHT")
        if tokens:
            rules.append("reasoning_token: " + " | ".join(f"<[{token}]>" for token in tokens))
    if can_open_thought:
        if auto:
            thought_id = single_id(reasoning_start)
            rules.extend(
                [
                    f"word_thought[lazy]: TEXT {json.dumps(reasoning_start)}",
                    f"thought_head: {_marker_end('word_thought', 'TEXT', thought_id)}",
                    "thought: thought_head thought_end",
                ]
            )
        else:
            rules.append(f"thought: {marker(reasoning_start)} thought_end ws")
    return "\n".join(rules + body_rules(functions)) + "\n"


def _marker_end(word_rule, leading, token_id):
    if token_id is None:
        return word_rule
    return f"({word_rule} | {leading} <[{token_id}]>)"


def reasoning_token_ids(tokenizer, end: str) -> list[int]:
    """Allow added tokens in reasoning unless they could hide the end marker from the grammar."""
    eos = tokenizer.config.eos_token_id_list
    result = []
    for token_id, token in tokenizer.tokenizer.get_added_tokens_decoder().items():
        piece = token.content
        if token_id in eos or piece in end or end in piece:
            continue
        if any(piece.endswith(end[:i]) or piece.startswith(end[i:]) for i in range(1, len(end))):
            continue
        result.append(token_id)
    return result
