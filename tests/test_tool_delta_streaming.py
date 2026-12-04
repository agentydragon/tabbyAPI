"""
Wiring tests for incremental tool_calls delta streaming in
_chat_stream_collector: fragment frames are emitted while generating, the
terminal validation agrees across streaming and non-streaming responses,
and a partial call never receives a success signal.

The backend container is mocked, following the mock style of the other
unit tests in this directory.
"""

import asyncio
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from common.errors import GrammarParseError, IncompleteToolCallError

from endpoints.OAI.types.chat_completion import ChatCompletionMessage, ChatCompletionRequest
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils.tools import get_toolcall_tags

LT, GT = chr(60), chr(62)
# Wrapper tags as the server actually routes on (qwen3_coder's own tags), not
# invented ones: fixtures must match the format under test.
TC_S, TC_E = get_toolcall_tags("qwen3_coder")
RS, RE = LT + "|think|" + GT, LT + "|/think|" + GT

CITY = "Amsterdam and, well, Paris"


def tool_text():
    return (
        TC_S
        + f"{LT}function=get_weather{GT}"
        + f"{LT}parameter=city{GT}\n{CITY}{LT}/parameter{GT}"
        + f"{LT}/function{GT}"
        + TC_E
    )


def expected_args():
    return json.dumps({"city": CITY})


def pieces(text, n=5):
    return [text[i : i + n] for i in range(0, len(text), n)]


def make_mc(
    chunks, finish_reason="stop", eos_reason="eot", stop_str=None, stop_token_id=None, **overrides
):
    mc = SimpleNamespace(
        harmony=False,
        muse_glimmer=False,
        inkling=False,
        tool_format="qwen3_coder",
        reasoning=True,
        start_in_reasoning="never",
        reasoning_start_token=RS,
        reasoning_end_token=RE,
        reasoning_budget_tokens=None,
        reasoning_budget_message=None,
        tool_calls_in_reasoning=True,
        constrain_tool_calls=False,
    )

    async def stream_generate(*args, **kwargs):
        for chunk in chunks:
            yield {"text": chunk, "token_ids": [1] * max(1, len(chunk) // 4)}
        yield {
            "text": "",
            "finish_reason": finish_reason,
            "eos_reason": eos_reason,
            "stop_str": stop_str,
            "stop_token_id": stop_token_id,
        }

    mc.stream_generate = stream_generate
    mc.constrain_generation_output = lambda *a, **k: False
    mc.set_generation_phase = lambda *a, **k: True
    for key, value in overrides.items():
        setattr(mc, key, value)
    return mc


def make_request(**kwargs):
    kwargs.setdefault("messages", [ChatCompletionMessage(role="user", content="weather?")])
    kwargs.setdefault(
        "tools",
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    kwargs.setdefault("tool_choice", "auto")
    return ChatCompletionRequest(**kwargs)


async def run_collector(mc, params, streaming=True, start_in_reasoning=False):
    queue = asyncio.Queue() if streaming else None
    with patch.object(cc, "model") as mocked:
        mocked.container = mc
        result = await cc._chat_stream_collector(
            0, queue, "req-1", "PROMPT", params, start_in_reasoning, None, streaming, None
        )
    frames = []
    if queue is not None:
        while not queue.empty():
            frames.append(queue.get_nowait())
    return frames, result


class StreamingDeltaWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_call_streams_incremental_frames(self):
        chunks = pieces(RS + "thinking" + RE) + pieces(tool_text())
        mc = make_mc(chunks)

        frames, _ = await run_collector(mc, make_request())

        tool_frames = [f for f in frames if f.get("delta_tool_calls")]
        self.assertGreaterEqual(len(tool_frames), 2, "expected multiple delta frames")

        # reasoning arrives before any tool fragment
        first_reasoning = next(i for i, f in enumerate(frames) if f.get("delta_reasoning_content"))
        first_tool = next(i for i, f in enumerate(frames) if f.get("delta_tool_calls"))
        self.assertLess(first_reasoning, first_tool)

        # fragments assemble to the authoritative arguments
        assembled = ""
        ids = []
        for frame in tool_frames:
            for delta in frame["delta_tool_calls"]:
                if delta.get("id"):
                    ids.append(delta["id"])
                assembled += delta["function"].get("arguments", "")
        self.assertEqual(assembled, expected_args())
        self.assertEqual(len(ids), 1)
        self.assertTrue(ids[0].startswith("call_"))

        # The terminal frame confirms the call without resending the streamed arguments.
        final = frames[-1]
        self.assertEqual(final["finish_reason"], "tool_calls")
        self.assertEqual(final["delta_tool_calls"], "")

    async def test_report_invalid_frame_when_streamer_emits_nothing(self):
        chunks = pieces(RS + RE) + pieces(TC_S + "just noise" + TC_E)
        mc = make_mc(chunks)

        frames, _ = await run_collector(mc, make_request())

        self.assertIsInstance(frames[-1], IncompleteToolCallError)
        self.assertEqual(frames[-1].content()["error"]["code"], "incomplete_tool_call")

    async def test_qwen_alias_parses_once_in_both_modes(self):
        text = tool_text() + tool_text().replace(CITY, "Tokyo")
        for chunk_size in (1, 5, len(text)):
            with self.subTest(chunk_size=chunk_size):
                chunks = pieces(text, chunk_size)
                with patch.object(cc, "parse_complete_tool_calls", side_effect=AssertionError):
                    frames, _ = await run_collector(
                        make_mc(chunks, tool_format="qwen3_5"), make_request()
                    )
                    _, result = await run_collector(
                        make_mc(chunks, tool_format="qwen3_5"), make_request(), streaming=False
                    )
                arguments = ["", ""]
                for frame in frames:
                    for delta in frame.get("delta_tool_calls") or []:
                        arguments[delta["index"]] += delta["function"]["arguments"]
                self.assertEqual(frames[-1]["finish_reason"], "tool_calls")
                self.assertEqual(result["finish_reason"], "tool_calls")
                self.assertEqual(
                    arguments, [call["function"]["arguments"] for call in result["tool_calls"]]
                )
                self.assertEqual(
                    [json.loads(arg) for arg in arguments], [{"city": CITY}, {"city": "Tokyo"}]
                )

    async def test_reasoning_markers_are_literal_inside_qwen_arguments(self):
        value = "a<think>b</think>c"
        turn = "<think>plan</think>" + tool_text().replace(CITY, value) + "done"
        args = json.dumps({"city": value})
        for split in range(len(turn) + 1):
            with self.subTest(split=split):
                chunks = [turn[:split], turn[split:]]
                mc = make_mc(
                    chunks, reasoning_start_token="<think>", reasoning_end_token="</think>"
                )
                frames, _ = await run_collector(mc, make_request())
                _, result = await run_collector(mc, make_request(), streaming=False)
                self.assertEqual(result["finish_reason"], "tool_calls")
                self.assertEqual(frames[-1]["finish_reason"], "tool_calls")
                self.assertEqual(result["reasoning_content"], "plan")
                self.assertEqual(result["content"], "done")
                self.assertEqual(result["tool_calls"][0]["function"]["arguments"], args)
                self.assertEqual(
                    "".join(f.get("delta_reasoning_content", "") for f in frames), "plan"
                )
                self.assertEqual("".join(f.get("delta_content", "") for f in frames), "done")
                self.assertEqual(
                    "".join(
                        d["function"]["arguments"]
                        for f in frames
                        for d in f.get("delta_tool_calls") or []
                    ),
                    args,
                )

    async def test_valid_first_call_cannot_hide_truncated_second(self):
        for fmt, first, partial in [
            ("qwen3_coder", tool_text(), tool_text().split("</parameter>")[0]),
            (
                "hermes",
                '<tool_call>{"name":"get_weather","arguments":{}}</tool_call>',
                '<tool_call>{"name":"get_weather","arguments":{"city":"Pa',
            ),
            (
                "mistral",
                "[TOOL_CALLS]get_weather[ARGS]{}",
                '[TOOL_CALLS]get_weather[ARGS]{"city":"Pa',
            ),
            (
                "harmony",
                "<|channel|>commentary to=functions.get_weather<|message|>{}<|call|>",
                '<|channel|>commentary to=functions.get_weather<|message|>{"city":"Pa',
            ),
        ]:
            for finish, eos, stop_str, token_id, expected in [
                ("length", "max_new_tokens", None, None, "length"),
                ("stop", "stop_token", "<|im_end|>", 7, "incomplete_tool_call"),
                ("stop", "stop_string", "HALT", None, "stop"),
                ("stop", "stop_token", "<pause>", 42, "stop"),
            ]:
                with self.subTest(fmt=fmt, eos=eos, stop=stop_str):
                    mc = make_mc(
                        pieces(first + partial),
                        finish,
                        eos,
                        stop_str,
                        token_id,
                        tool_format=fmt,
                        harmony=fmt == "harmony",
                    )
                    params = make_request(stop=["HALT", 42])
                    _, result = await run_collector(mc, params, streaming=False)
                    if expected == "incomplete_tool_call":
                        self.assertIsInstance(result, IncompleteToolCallError)
                    else:
                        self.assertEqual(
                            (result["finish_reason"], result["tool_calls"]), (expected, [])
                        )
                    for usage in [True, False]:
                        request = SimpleNamespace(state=SimpleNamespace(id="request"))
                        params = make_request(
                            stop=["HALT", 42], stream=True, stream_options={"include_usage": usage}
                        )
                        with patch.object(cc, "model") as model:
                            model.container = mc
                            stream = cc.stream_generate_chat_completion(
                                "PROMPT", None, params, request, Path("model"), AsyncMock()
                            )
                            frames = [f async for f in stream]
                        if expected == "incomplete_tool_call":
                            error = json.loads(frames[-1])["error"]
                            self.assertEqual(
                                (error["code"], error["eos_reason"]), ("incomplete_tool_call", eos)
                            )
                        else:
                            self.assertEqual(frames[-1], "[DONE]")
                            choice = json.loads(frames[-2])["choices"][0]
                            self.assertEqual(
                                (choice["finish_reason"], choice["eos_reason"]), (expected, eos)
                            )

    async def test_incomplete_native_syntax_never_commits_a_recovered_call(self):
        for fmt, text in [
            (
                "muse_glimmer",
                "<|start|>assistant to=tool.x<|message|><atem:function_calls>"
                '<atem:invoke name="x"><atem:parameter name="city">Par',
            ),
            (
                "deepseek_v4",
                '<｜DSML｜tool_calls><｜DSML｜invoke name="first"></｜DSML｜invoke>'
                '<｜DSML｜invoke name="unfinished"></｜DSML｜tool_calls>',
            ),
            ("hermes", '<tool_call>{"name":"x","arguments":{}} broken {</tool_call>'),
            (
                "kimi",
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.x:0"
                '<|tool_call_argument_begin|>{"x":<|tool_call_end|><|tool_calls_section_end|>',
            ),
        ]:
            for stream in (False, True):
                with self.subTest(fmt=fmt, stream=stream):
                    mc = make_mc(
                        pieces(text),
                        eos_reason="stop_token",
                        tool_format=fmt,
                        muse_glimmer=fmt == "muse_glimmer",
                        stop_str="<|eot|>" if fmt == "muse_glimmer" else None,
                    )
                    frames, result = await run_collector(mc, make_request(), streaming=stream)
                    self.assertIsInstance(frames[-1] if stream else result, IncompleteToolCallError)

    async def test_glimmer_second_tool_header_requires_a_body(self):
        first = (
            "<|start|>assistant to=tool.get_weather<|message|>"
            '<atem:invoke name="get_weather"></atem:invoke><|eom|>'
        )
        for header, finish, expected in [
            ("to=tool.lookup", "stop", "incomplete_tool_call"),
            ("to=tool.lookup<|mess", "stop", "incomplete_tool_call"),
            ("to=tool.lookup<|message|>", "stop", "incomplete_tool_call"),
            ("to=tool.lookup<|eot|>", "stop", "incomplete_tool_call"),
            ("to=tool.lookup", "length", "length"),
            ("to=user<|message|>Done.", "stop", "tool_calls"),
        ]:
            for stream in (False, True):
                with self.subTest(header=header, finish=finish, stream=stream):
                    mc = make_mc(
                        pieces(first + "<|start|>assistant " + header, 1),
                        muse_glimmer=True,
                        finish_reason=finish,
                        stop_str="<|eot|>" if finish == "stop" else None,
                        eos_reason="stop_token" if finish == "stop" else "max_new_tokens",
                    )
                    frames, result = await run_collector(mc, make_request(), stream)
                    terminal = frames[-1] if stream else result
                    if expected == "incomplete_tool_call":
                        self.assertIsInstance(terminal, IncompleteToolCallError)
                        self.assertEqual(terminal.eos_reason, "stop_token")
                    else:
                        self.assertEqual(terminal["finish_reason"], expected)
                        calls = terminal["delta_tool_calls" if stream else "tool_calls"] or []
                        names = [call["function"]["name"] for call in calls]
                        self.assertEqual(names, ["get_weather"] if expected == "tool_calls" else [])

    async def test_native_call_controls(self):
        for fmt, text, stop in [
            ("hermes", '<tool_call>{"name":"f","arguments":{"x":1}}</tool_call>', None),
            (
                "muse_glimmer",
                "<|start|>assistant to=f<|message|><atem:function_calls>"
                '<atem:invoke name="f"><atem:parameter name="x">1</atem:parameter>'
                "</atem:invoke></atem:function_calls>",
                "<|eot|>",
            ),
            (
                "deepseek_v4",
                '<｜DSML｜tool_calls><｜DSML｜invoke name="f">'
                '<｜DSML｜parameter name="x" string="false">1</｜DSML｜parameter>'
                "</｜DSML｜invoke></｜DSML｜tool_calls>",
                None,
            ),
        ]:
            with self.subTest(fmt=fmt):
                mc = make_mc(
                    pieces(text), tool_format=fmt, muse_glimmer=fmt == "muse_glimmer", stop_str=stop
                )
                _, result = await run_collector(mc, make_request(), streaming=False)
                self.assertEqual(result["finish_reason"], "tool_calls")
                (call,) = result["tool_calls"]
                self.assertEqual(
                    (call["function"]["name"], json.loads(call["function"]["arguments"])),
                    ("f", {"x": 1}),
                )

    async def test_mistral_marker_in_argument(self):
        args = {"city": "[TOOL_CALLS]"}
        for fmt, text in [
            (
                "mistral_old",
                "[TOOL_CALLS]" + json.dumps([{"name": "get_weather", "arguments": args}]),
            ),
            ("mistral", "[TOOL_CALLS]get_weather[ARGS]" + json.dumps(args)),
        ]:
            for stream in (False, True):
                with self.subTest(fmt=fmt, stream=stream):
                    mc = make_mc(pieces(text), tool_format=fmt)
                    frames, result = await run_collector(mc, make_request(), streaming=stream)
                    choice = frames[-1] if stream else result
                    self.assertEqual(choice["finish_reason"], "tool_calls")
                    (call,) = choice["delta_tool_calls" if stream else "tool_calls"]
                    self.assertEqual(json.loads(call["function"]["arguments"]), args)

    async def test_model_setting_applies_only_when_request_allows_tools(self):
        for enabled, request, expected in [
            (True, make_request(), True),
            (False, make_request(), False),
            (True, make_request(tools=[]), False),
            (True, make_request(tool_choice="none"), False),
        ]:
            with self.subTest(
                enabled=enabled, choice=request.tool_choice, has_tools=bool(request.tools)
            ):
                mc = make_mc(
                    ["hello"],
                    constrain_tool_calls=enabled,
                    tokenizer=SimpleNamespace(
                        single_id=lambda text: None,
                        config=SimpleNamespace(eos_token_id_list=[]),
                        tokenizer=SimpleNamespace(get_added_tokens_decoder=dict),
                    ),
                )
                original = mc.stream_generate
                received = []

                async def backend(*args, lark_grammar, **kwargs):
                    received.append(lark_grammar)
                    async for chunk in original(*args, **kwargs):
                        yield chunk

                mc.stream_generate = backend
                frames, _ = await run_collector(mc, request)
                self.assertEqual(frames[-1]["finish_reason"], "stop")
                if expected:
                    self.assertIn("<function=get_weather>", received[0])
                else:
                    self.assertEqual(received, [None])

    async def test_forced_reasoning_budget_rejected_before_constrained_sampling(self):
        for request, model_budget in [
            (make_request(reasoning_budget_tokens=0), None),
            (make_request(reasoning={"max_tokens": 8}), None),
            (make_request(), 16),
        ]:
            mc = make_mc([], constrain_tool_calls=True, reasoning_budget_tokens=model_budget)
            mc.stream_generate = AsyncMock()
            _, result = await run_collector(mc, request, streaming=False, start_in_reasoning=True)
            self.assertIsInstance(result, GrammarParseError)
            self.assertIn("reasoning budget", str(result))
            mc.stream_generate.assert_not_called()

    async def test_required_call_when_generation_stops_in_reasoning(self):
        named = {"type": "function", "function": {"name": "get_weather"}}
        for stream in (False, True):
            for choice in ("required", named, "auto"):
                for finish in ("stop", "length"):
                    with self.subTest(stream=stream, choice=choice, finish=finish):
                        mc = make_mc(
                            ["thinking only"],
                            finish_reason=finish,
                            eos_reason="stop_token" if finish == "stop" else "max_new_tokens",
                            constrain_tool_calls=True,
                            tokenizer=SimpleNamespace(
                                single_id=lambda text: 42,
                                config=SimpleNamespace(eos_token_id_list=[]),
                                tokenizer=SimpleNamespace(get_added_tokens_decoder=dict),
                            ),
                        )
                        frames, result = await run_collector(
                            mc, make_request(tool_choice=choice), stream, start_in_reasoning=True
                        )
                        terminal = frames[-1] if stream else result
                        if choice != "auto" and finish == "stop":
                            self.assertIsInstance(terminal, IncompleteToolCallError)
                            self.assertEqual(terminal.eos_reason, "stop_token")
                        else:
                            self.assertEqual(terminal["finish_reason"], finish)

    async def test_named_choice_checks_each_completed_call(self):
        request = make_request(tool_choice={"function": {"name": "get_weather"}})
        for stream in (False, True):
            for name in ("get_weather", "other"):
                with self.subTest(stream=stream, name=name):
                    mc = make_mc([tool_text() + tool_text().replace("get_weather", name)])
                    frames, result = await run_collector(mc, request, stream)
                    terminal = frames[-1] if stream else result
                    if name == "get_weather":
                        self.assertEqual(terminal["finish_reason"], "tool_calls")
                    else:
                        self.assertIsInstance(terminal, IncompleteToolCallError)

    async def test_hermes_json_strings_can_contain_turn_delimiters(self):
        args = {
            "city": 'escaped quote " before <think></think></tool_call><tool_call>\\',
            "nested": [{"</tool_call>": "<think>"}],
        }
        frame = TC_S + json.dumps({"name": "get_weather", "arguments": args})
        prefix = "<think>plan</think>intro"
        for streaming in (False, True):
            for size in (1, len(frame) + 100):
                for consumed in (False, True):
                    with self.subTest(streaming=streaming, size=size, consumed=consumed):
                        text = prefix + frame + ("" if consumed else TC_E + "done")
                        mc = make_mc(
                            pieces(text, size),
                            tool_format="qwen3",  # Hermes alias
                            stop_str=TC_E if consumed else None,
                            reasoning_start_token="<think>",
                            reasoning_end_token="</think>",
                        )
                        frames, result = await run_collector(mc, make_request(), streaming)
                        choice = frames[-1] if streaming else result
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        if streaming:
                            (call,) = choice["delta_tool_calls"]
                            reasoning = "".join(
                                f.get("delta_reasoning_content", "") for f in frames
                            )
                            content = "".join(f.get("delta_content", "") for f in frames)
                        else:
                            (call,) = choice["tool_calls"]
                            reasoning, content = choice["reasoning_content"], choice["content"]
                        self.assertEqual(call["function"]["name"], "get_weather")
                        self.assertEqual(json.loads(call["function"]["arguments"]), args)
                        self.assertEqual(reasoning, "plan")
                        self.assertEqual(content, "intro" if consumed else "introdone")

    async def test_tool_delimiters_in_prose(self):
        for fmt in ("hermes", "qwen3_coder"):
            for params, prose in [
                (make_request(), f"The closing tag is {TC_E}."),
                (make_request(tools=None, tool_choice=None), f"Wrap calls in {TC_S} and {TC_E}."),
                (make_request(tools=[], tool_choice=None), f"Wrap calls in {TC_S} and {TC_E}."),
            ]:
                for streaming in (False, True):
                    with self.subTest(fmt=fmt, streaming=streaming, tools=params.tools):
                        mc = make_mc(pieces(prose, 1), tool_format=fmt)
                        frames, result = await run_collector(mc, params, streaming)
                        choice = frames[-1] if streaming else result
                        self.assertEqual(choice["finish_reason"], "stop")
                        if streaming:
                            self.assertFalse(any(f["delta_tool_calls"] for f in frames))
                            self.assertEqual("".join(f["delta_content"] for f in frames), prose)
                        else:
                            self.assertEqual(choice["tool_calls"], [])
                            self.assertEqual(choice["content"], prose)

    async def test_kimi_keeps_reasoning_delimiters_in_tool_arguments(self):
        args = {"city": "<think>Paris</think>"}
        text = (
            "<|tool_calls_section_begin|>"
            "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>"
            + json.dumps(args)
            + "<|tool_call_end|><|tool_calls_section_end|>"
        )
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                mc = make_mc(
                    pieces(text, 1),
                    tool_format="kimi",
                    reasoning_start_token="<think>",
                    reasoning_end_token="</think>",
                )
                frames, result = await run_collector(mc, make_request(), streaming)
                choice = frames[-1] if streaming else result
                self.assertEqual(choice["finish_reason"], "tool_calls")
                (call,) = choice["delta_tool_calls" if streaming else "tool_calls"]
                self.assertEqual(json.loads(call["function"]["arguments"]), args)

    async def test_harmony_validates_inline_and_consumed_tool_terminators(self):
        frame = "<|channel|>commentary to=functions.get_weather<|message|>{}"
        for terminator in ("<|call|>", "<|return|>", "<|end|>"):
            for consumed in (False, True):
                for streaming in (False, True):
                    with self.subTest(
                        terminator=terminator, consumed=consumed, streaming=streaming
                    ):
                        text = frame + ("" if consumed else terminator)
                        mc = make_mc(
                            pieces(text, 1),
                            harmony=True,
                            eos_reason="stop_token",
                            stop_str=terminator if consumed else None,
                        )
                        frames, result = await run_collector(mc, make_request(), streaming)
                        choice = frames[-1] if streaming else result
                        if terminator == "<|call|>":
                            self.assertEqual(choice["finish_reason"], "tool_calls")
                            (call,) = choice["delta_tool_calls" if streaming else "tool_calls"]
                            self.assertEqual(call["function"]["name"], "get_weather")
                        else:
                            self.assertIsInstance(choice, IncompleteToolCallError)
                            self.assertEqual(choice.eos_reason, "stop_token")

    async def test_harmony_extra_message_opener_remains_in_tool_payload(self):
        header = "<|channel|>commentary to=functions.get_weather<|message|>"
        for body in ('{"city":"<|message|>"}', "{}<|message|>"):
            for streaming in (False, True):
                with self.subTest(body=body, streaming=streaming):
                    mc = make_mc(pieces(header + body + "<|call|>", 1), harmony=True)
                    frames, result = await run_collector(mc, make_request(), streaming)
                    choice = frames[-1] if streaming else result
                    if body.endswith("<|message|>"):
                        self.assertIsInstance(choice, IncompleteToolCallError)
                    else:
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        (call,) = choice["delta_tool_calls" if streaming else "tool_calls"]
                        self.assertEqual(
                            json.loads(call["function"]["arguments"]), json.loads(body)
                        )

    async def test_caller_stop_at_a_tool_boundary(self):
        hermes_body = '<tool_call>{"name":"get_weather","arguments":{}}'
        for fmt, text, stop, expected in [
            ("qwen3_coder", tool_text().removesuffix(TC_E), TC_E, "tool_calls"),
            ("hermes", hermes_body, TC_E, "tool_calls"),
            ("hermes", hermes_body + TC_E, "HALT", "tool_calls"),
            ("hermes", '<tool_call>{"name":"get_weather","arguments":{"x":"', TC_E, "stop"),
            ("hermes", "<tool_call>{bad json}", TC_E, "incomplete_tool_call"),
            ("hermes", hermes_body.replace("get_weather", "other"), TC_E, "incomplete_tool_call"),
            (
                "harmony",
                "<|channel|>commentary to=functions.get_weather<|message|>{}",
                "<|call|>",
                "tool_calls",
            ),
            ("muse_glimmer", "<|start|>assistant to=tool.get_weather", "HALT", "stop"),
            ("mistral", "[TOOL_CALLS]get_weather[ARGS]{}", "HALT", "tool_calls"),
            ("qwen3_coder", "", "HALT", "stop"),
        ]:
            for stream in (True, False):
                with self.subTest(fmt=fmt, text=text, stop=stop, stream=stream):
                    mc = make_mc(
                        pieces(text),
                        eos_reason="stop_string",
                        stop_str=stop,
                        tool_format=fmt,
                        harmony=fmt == "harmony",
                        muse_glimmer=fmt == "muse_glimmer",
                    )
                    params = make_request(
                        stop=stop, tool_choice={"function": {"name": "get_weather"}}
                    )
                    frames, result = await run_collector(mc, params, stream)
                    terminal = frames[-1] if stream else result
                    if expected == "incomplete_tool_call":
                        self.assertIsInstance(terminal, IncompleteToolCallError)
                    else:
                        self.assertEqual(terminal["finish_reason"], expected)
                        if not stream:
                            self.assertEqual(
                                [c["function"]["name"] for c in result["tool_calls"]],
                                ["get_weather"] if expected == "tool_calls" else [],
                            )

    async def test_backend_consumed_closing_tag(self):
        mc = make_mc(pieces(tool_text().removesuffix(TC_E)), stop_str=TC_E, eos_reason="stop_token")
        frames, _ = await run_collector(mc, make_request())
        self.assertEqual(frames[-1]["finish_reason"], "tool_calls")

    async def test_tool_choice_none_keeps_old_path(self):
        chunks = pieces(RS + "thinking" + RE) + pieces(tool_text())
        mc = make_mc(chunks)

        frames, _ = await run_collector(mc, make_request(tool_choice="none"))

        self.assertFalse([f for f in frames if f.get("delta_tool_calls")])
        self.assertEqual(frames[-1]["finish_reason"], "stop")

    async def test_non_streaming_path_unchanged(self):
        chunks = pieces(RS + "thinking" + RE) + pieces(tool_text())
        mc = make_mc(chunks)

        _, result = await run_collector(mc, make_request(), streaming=False)

        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["reasoning_content"], "thinking")
        self.assertEqual(result["tool_calls"][0]["function"]["arguments"], expected_args())
        self.assertNotIn("delta_tool_calls", result)

    async def test_plain_content_no_tools(self):
        chunks = pieces(RS + "thinking" + RE + "plain answer")
        mc = make_mc(chunks)

        frames, _ = await run_collector(mc, make_request())

        content = "".join(f.get("delta_content", "") for f in frames)
        self.assertEqual(content, "plain answer")
        self.assertFalse([f for f in frames if f.get("delta_tool_calls")])
        self.assertEqual(frames[-1]["finish_reason"], "stop")

    async def test_glimmer_backend_unaffected(self):
        # A plain answer can finish without entering a tool message.
        chunks = ["hello there"]
        mc = make_mc(chunks, muse_glimmer=True)

        frames, _ = await run_collector(mc, make_request())

        self.assertEqual(frames[-1]["finish_reason"], "stop")
        self.assertFalse([f for f in frames if f.get("delta_tool_calls")])

    async def test_harmony_backend_unaffected(self):
        chunks = ["hello there"]
        mc = make_mc(chunks, harmony=True)

        frames, _ = await run_collector(mc, make_request())

        self.assertEqual(frames[-1]["finish_reason"], "stop")
        self.assertFalse([f for f in frames if f.get("delta_tool_calls")])


if __name__ == "__main__":
    unittest.main()
