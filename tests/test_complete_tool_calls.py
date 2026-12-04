"""A tool-call batch succeeds only if every source record is complete."""

import json

import pytest

from endpoints.OAI.utils.tools import parse_complete_tool_calls


def kimi(args):
    return (
        "<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>" + args + "<|tool_call_end|>"
    )


def gemma(args):
    return "<|tool_call>call:f{" + args + "}<tool_call|>"


def inkling(args):
    return 'f<|content_invoke_tool_json|>{"name":"f","args":' + args + "}<|end_message|>"


@pytest.mark.parametrize(
    "tool_format, start, valid, incomplete, end, message_end",
    [
        (
            "kimi",
            "<|tool_calls_section_begin|>",
            kimi('{"x":1}'),
            kimi('{"x":'),
            "<|tool_calls_section_end|>",
            None,
        ),
        ("gemma4", "", gemma("x:1"), gemma("x:"), "", None),
        (
            "inkling",
            "",
            inkling('{"x":1}'),
            inkling('"{\\"x\\":"'),
            "",
            "<|end_message|>",
        ),
        (
            "minimax_m2",
            "<minimax:tool_call>",
            '<invoke name="f"><parameter name="x">1</parameter></invoke>',
            '<invoke name="f"><parameter name="x">1</invoke>',
            "</minimax:tool_call>",
            None,
        ),
        (
            "glm4_5",
            "",
            "<tool_call>f<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
            "<tool_call>f<arg_key>x</arg_key></tool_call>",
            "",
            None,
        ),
        (
            "hy4",
            "<tool_calls:opensource>",
            "<tool_call:opensource>f<arg_key:opensource>x</arg_key:opensource>"
            "<arg_value:opensource>1</arg_value:opensource></tool_call:opensource>",
            "<tool_call:opensource>f<arg_value:opensource>1</arg_value:opensource>"
            "</tool_call:opensource>",
            "</tool_calls:opensource>",
            None,
        ),
        (
            "olmo3",
            "<function_calls>\n",
            "f(x=1)\n",
            "f(x=)\n",
            "</function_calls>",
            None,
        ),
        (
            "lfm2",
            "",
            "<|tool_call_start|>[f(x=1)]<|tool_call_end|>",
            "<|tool_call_start|>[f(x=1, *lost)]<|tool_call_end|>",
            "",
            None,
        ),
        (
            "mistral",
            "",
            '[TOOL_CALLS]f[ARGS]{"x":1}',
            "[TOOL_CALLS]truncated",
            "",
            None,
        ),
        (
            "mistral_old",
            "[TOOL_CALLS][",
            '{"name":"f","arguments":{"x":1}}',
            ',{"name":"second","arguments":"{"}',
            "]",
            None,
        ),
        (
            "deepseek_v4",
            "<｜DSML｜tool_calls>",
            '<｜DSML｜invoke name="f"><｜DSML｜parameter name="x" string="false">'
            "1</｜DSML｜parameter></｜DSML｜invoke>",
            '<｜DSML｜invoke name="f"><｜DSML｜parameter name="x" string="false">'
            "{</｜DSML｜parameter></｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
            None,
        ),
        (
            "muse_glimmer",
            "assistant to=f<|message|><atem:function_calls>",
            '<atem:invoke name="f"><atem:parameter name="x">1</atem:parameter></atem:invoke>',
            '<atem:invoke name="f"><atem:parameter name="x">1</atem:invoke>',
            "</atem:function_calls><|eom|>",
            "<|eom|>",
        ),
    ],
)
def test_complete_batch(tool_format, start, valid, incomplete, end, message_end):
    (call,) = parse_complete_tool_calls(start + valid + end, tool_format, {}, message_end)
    assert call.function.name == "f"
    assert json.loads(call.function.arguments) == {"x": 1}
    if tool_format == "kimi":
        assert call.id == "functions.f:0"

    assert (
        parse_complete_tool_calls(start + valid + incomplete + end, tool_format, {}, message_end)
        == []
    )


def test_missing_call_header_cannot_merge_with_next_mistral_call():
    text = '[TOOL_CALLS]partial[TOOL_CALLS]f[ARGS]{"x":1}'
    assert parse_complete_tool_calls(text, "mistral", {}) == []


def test_gemma_native_strings_and_nested_arguments():
    (call,) = parse_complete_tool_calls(
        gemma('text:<|"|>@STR_0@ and "quotes"<|"|>, nested:{items:[true,null]}'), "gemma4", {}
    )
    assert json.loads(call.function.arguments) == {
        "text": '@STR_0@ and "quotes"',
        "nested": {"items": [True, None]},
    }


def test_lfm2_reserved_keyword_and_leading_zero():
    (call,) = parse_complete_tool_calls(
        '<|tool_call_start|>[f(from="x", amount=007)]<|tool_call_end|>', "lfm2", {}
    )
    assert json.loads(call.function.arguments) == {"from": "x", "amount": 7}


def test_olmo3_multiline_json_and_complete_python_literals():
    calls = parse_complete_tool_calls(
        '<function_calls>\nf(x={\n"note": "("\n})\ng(flag=True, text=\'closed\')\n</function_calls>',
        "olmo3",
        {},
    )
    assert [(call.function.name, json.loads(call.function.arguments)) for call in calls] == [
        ("f", {"x": {"note": "("}}),
        ("g", {"flag": True, "text": "closed"}),
    ]


def test_kimi_parallel_call_ids():
    calls = parse_complete_tool_calls(
        "<|tool_calls_section_begin|>"
        + kimi('{"x":1}')
        + kimi('{"x":2}').replace("functions.f:0", "functions.f:1")
        + "<|tool_calls_section_end|>",
        "kimi_k2",
        {},
    )
    assert [call.id for call in calls] == ["functions.f:0", "functions.f:1"]
