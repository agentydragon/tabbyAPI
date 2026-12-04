import json
import random
import unittest
from unittest.mock import patch

from endpoints.OAI.utils import toolcall_stream as tcs
from endpoints.OAI.utils.stream_parser import TOOL, TagStreamParser
from endpoints.OAI.utils.toolcall_formats import qwen3_coder
from endpoints.OAI.utils.toolcall_formats.qwen3_coder import QwenToolCallParser
from endpoints.OAI.utils.toolcall_stream import _is_streamable
from endpoints.OAI.utils.tools import get_toolcall_tags

LT, GT = chr(60), chr(62)
# The wrapper tags must be the ones the server actually routes on, otherwise
# the fixtures silently exercise a format that does not exist (see
# test_wrapper_tags_match_the_format).
TC_S, TC_E = get_toolcall_tags("qwen3_coder")
RS, RE = LT + "|think|" + GT, LT + "|/think|" + GT


def func(name, params, wrapped=True):
    body = "".join(f"{LT}parameter={k}{GT}{v}{LT}/parameter{GT}" for k, v in params)
    block = f"{LT}function={name}{GT}{body}{LT}/function{GT}"
    return f"{TC_S}{block}{TC_E}" if wrapped else block


REASONING = "Let me think about this carefully." + RE


def expected_untyped(params):
    args = {}
    for key, value in params:
        try:
            args[key] = json.loads(value)
        except ValueError:
            args[key] = value.strip()
    return args


def assemble(case_text, rng, chunker="random", byte_budget=None):
    """
    Route full model output (reasoning + tool text) through TagStreamParser,
    feed TOOL events to the delta streamer in small chunks, and return the
    streamer, the TOOL-channel text it consumed and the
    delta frames the streamer produced.

    byte_budget aborts a run that emits more argument bytes than the input
    could ever account for: a streamer that loses track of what it already
    sent re-emits the whole value on every chunk, which is quadratic and
    would otherwise show up as a hung test rather than a failed one.
    """

    parser = TagStreamParser(
        reasoning_start=RS,
        reasoning_end=RE,
        tool_start=TC_S,
        tool_end=TC_E,
        start_in_reasoning=True,
    )
    streamer = QwenToolCallParser()
    tool_text = ""
    frames = []

    emitted_bytes = 0

    def take(piece):
        nonlocal emitted_bytes, tool_text
        for channel, sub in piece:
            if channel == TOOL:
                tool_text += sub
                frame = streamer.feed(sub)
                if frame:
                    frames.append(frame)
                    emitted_bytes += sum(
                        len(d.get("function", {}).get("arguments", "")) for d in frame
                    )
                    if byte_budget is not None and emitted_bytes > byte_budget:
                        raise AssertionError(
                            f"streamer emitted {emitted_bytes} bytes for "
                            f"{len(case_text)} bytes of input (budget {byte_budget})"
                        )

    text = REASONING + case_text
    pos = 0
    while pos < len(text):
        if chunker == "random":
            n = rng.randint(1, 7)
        elif chunker == "tiny":
            n = 1
        else:
            n = len(text)
        piece = text[pos : pos + n]
        pos += n
        take(parser.feed(piece))
    take(parser.finish())

    return streamer, tool_text, frames


class ToolCallContractMixin:
    """Shared assertions: streamed fragments must rebuild the EOS parse."""

    def setUp(self):
        self.rng = random.Random(1234)

    # JSON escaping can at worst double the raw byte count; anything beyond a
    # generous multiple means fragments were emitted more than once
    BYTE_BUDGET = 8

    def assert_matches(self, case_text, expect_calls, expected_args=None):
        budget = self.BYTE_BUDGET * len(case_text) + 200
        reference = None
        for chunker in ("random", "tiny", "whole"):
            with self.subTest(chunker=chunker):
                parser, _, frames = assemble(case_text, self.rng, chunker, byte_budget=budget)
                calls = parser.finish()
                self.assertEqual(len(calls), expect_calls)
                actual = [(c.function.name, c.function.arguments) for c in calls]
                if reference is None:
                    reference = actual
                self.assertEqual(actual, reference)
                if expected_args is not None:
                    self.assertEqual([json.loads(args) for _, args in actual], expected_args)
                self.assert_frame_contract(frames, actual)
                ids = [d["id"] for frame in frames for d in frame if "id" in d]
                self.assertEqual(ids, [c.id for c in calls])

    def assert_invalid(self, case_text):
        for chunker in ("random", "tiny", "whole"):
            with self.subTest(chunker=chunker):
                parser, _, frames = assemble(case_text, self.rng, chunker)
                self.assert_frame_shape(frames)
                self.assertEqual(parser.finish(), [])

    def assert_frame_shape(self, frames):
        """
        OAI streaming shape, independent of the content: the first delta of an
        index opens the call (id, type, name, an arguments string starting at
        "{"), later deltas carry fragments only, a frame never carries two
        deltas for the same index, and indices appear in order 0, 1, 2 ...
        """
        first_seen = []
        for frame in frames:
            seen_in_frame = set()
            for delta in frame:
                i = delta["index"]
                self.assertNotIn(i, seen_in_frame, "duplicate index in one frame")
                seen_in_frame.add(i)
                self.assertLess(i, len(first_seen) + 1, "index opened out of order")
                if i not in first_seen:
                    first_seen.append(i)
                    self.assertTrue(delta["id"].startswith("call_"))
                    self.assertEqual(delta["type"], "function")
                    self.assertTrue(delta["function"]["name"])
                    self.assertTrue(delta["function"]["arguments"].startswith("{"))
                else:
                    self.assertNotIn("id", delta)
                    self.assertNotIn("name", delta.get("function", {}))
        return first_seen

    def assert_frame_contract(self, frames, expected):
        indices = self.assert_frame_shape(frames)
        self.assertEqual(indices, list(range(len(expected))))
        args = [""] * len(expected)
        names = []
        for frame in frames:
            for delta in frame:
                function = delta["function"]
                if "name" in function:
                    names.append(function["name"])
                args[delta["index"]] += function["arguments"]
        self.assertEqual(list(zip(names, args)), expected)


class QwenToolCallDeltaStreamerTests(ToolCallContractMixin, unittest.TestCase):
    # -- well-formed calls: byte-identical to the end-of-stream parse

    def test_single_string_value(self):
        self.assert_matches(
            func("get_weather", [("city", "\n Amsterdam \n")]),
            expect_calls=1,
            expected_args=[{"city": "Amsterdam"}],
        )

    def test_multi_params(self):
        self.assert_matches(
            func("search", [("query", "\nbest coffee\n"), ("limit", "\n5\n")]),
            expect_calls=1,
        )

    def test_parallel_calls(self):
        self.assert_matches(
            func("get_weather", [("city", "\nAmsterdam\n")])
            + func("get_weather", [("city", "\nTokyo\n")]),
            expect_calls=2,
        )

    def test_json_array_value(self):
        self.assert_matches(
            func("run", [("ports", "\n[8080, 9000]\n"), ("name", "\nweb\n")]),
            expect_calls=1,
        )

    def test_json_object_value(self):
        self.assert_matches(
            func("deploy", [("config", '\n{"replicas": 3, "canary": true}\n')]),
            expect_calls=1,
        )

    def test_number_and_bool_values(self):
        self.assert_matches(func("scale", [("replicas", "\n42\n")]), expect_calls=1)
        self.assert_matches(func("toggle", [("flag", "\ntrue\n")]), expect_calls=1)

    def test_keyword_divergence_streams_as_string(self):
        # "the value" diverges from "true" and must stream; "neutral" too
        self.assert_matches(
            func("note", [("text", "\nthe value\n"), ("other", "\nneutral\n")]),
            expect_calls=1,
        )

    def test_quoted_string_value(self):
        # a value that parses as a JSON string is coerced, not streamed
        self.assert_matches(func("echo", [("s", '\n"hello"\n')]), expect_calls=1)

    def test_unicode_and_escapes(self):
        self.assert_matches(func("write", [("text", "\n你好世界 🌍 ünïcode\n")]), expect_calls=1)
        self.assert_matches(
            func("write", [("code", '\nline1\nsay "hi" back\\slash\ttab\nline3\n')]),
            expect_calls=1,
        )

    def test_multiline_code_value(self):
        code = '\ndef f(x):\n    # comment\n    return {"a": [1, 2], "b": None}\n\nprint(f(1))\n'
        self.assert_matches(func("write_file", [("content", code)]), expect_calls=1)

    def test_empty_value(self):
        self.assert_matches(func("ping", [("note", "\n\n")]), expect_calls=1)

    def test_ambiguous_number_like_values(self):
        self.assert_matches(
            func("install", [("pkg", "\nnumpy==1.26.4\n"), ("v", "\n1.2.3\n")]),
            expect_calls=1,
        )
        self.assert_matches(func("report", [("day", "\n2024-01-02\n")]), expect_calls=1)

    def test_value_containing_close_tag(self):
        self.assert_invalid(
            func(
                "odd",
                [("html", f"\nbefore{LT}/parameter{GT}after\n"), ("after", "\nx\n")],
            ),
        )

    def test_values_outside_json_number_range(self):
        for value in ("Infinity", "-Infinity", "NaN", "1e400", "[1e400]"):
            with self.subTest(value=value):
                self.assert_matches(func("f", [("x", value)]), 1, expected_args=[{"x": value}])

    def test_whitespace_in_value(self):
        self.assert_matches(func("echo", [("s", "\n  leading and trailing  \n")]), expect_calls=1)

    def test_bare_unwrapped_call(self):
        # without the wrapper the channel parser never routes to the tool
        # channel, so both the streamer and full_tool stay empty (upstream
        # limitation: stream detection relies on the wrapper tag)
        streamer, tool_text, _frames = assemble(
            func("get_weather", [("city", "\nOslo\n")], wrapped=False), self.rng
        )
        self.assertEqual(streamer.finish(), [])
        self.assertEqual(tool_text, "")

    def test_duplicate_param_keys(self):
        self.assert_matches(
            func("odd", [("k", "\nfirst\n"), ("k", "\nsecond\n")]),
            expected_args=[{"k": "second"}],
            expect_calls=1,
        )

    # -- fuzz: random values incl. JSON-lookalikes, every chunking

    def test_duplicate_key_log_is_scoped_to_one_call(self):
        # the duplicate-key debug line must fire once per duplicate inside a
        # call, and never for the same key reused across separate calls
        # (that is what per-call _keys state is for)
        def duplicate_logs(case):
            with patch.object(tcs.xlogger, "debug") as debug:
                assemble(case, random.Random(1), "whole")
            return sum("Duplicate parameter" in str(c.args) for c in debug.call_args_list)

        self.assertEqual(duplicate_logs(func("f", [("k", "\na\n"), ("k", "\nb\n")])), 1)
        self.assertEqual(
            duplicate_logs(func("f", [("k", "\na\n")]) + func("f", [("k", "\nb\n")])),
            0,
        )

    def test_fuzz_random_values(self):
        alphabet = 'abc \n\t"\\{}[]0123456789.:,-_你好🌍=truefalse null'
        for i in range(150):
            with self.subTest(case=i):
                params = []
                for p in range(self.rng.randint(1, 3)):
                    v = "".join(self.rng.choice(alphabet) for _ in range(self.rng.randint(0, 40)))
                    if not v.strip():
                        v += "x"
                    params.append((f"p{p}", "\n" + v + "\n"))
                wrapped = self.rng.random() < 0.8
                text = func("fuzz_fn", params, wrapped=wrapped)
                # A wrapped fixture always yields exactly one call, so the
                # comparison can never degenerate to comparing nothing.
                self.assert_matches(
                    text,
                    expect_calls=int(wrapped),
                    expected_args=[expected_untyped(params)] if wrapped else [],
                )


class FixtureTests(unittest.TestCase):
    """Guards that keep the fixtures honest (a wrong fixture passes vacuously)."""

    def test_wrapper_tags_match_the_format(self):
        # The fixtures must route on the tags the server routes on. If they
        # diverge, the text never reaches the tool channel and every
        # byte-identity assertion silently compares empty against empty.
        self.assertEqual(TC_S, qwen3_coder.TOOLCALL_START)
        self.assertEqual(TC_E, qwen3_coder.TOOLCALL_END)

    def test_fixture_text_reaches_the_tool_channel(self):
        _streamer, tool_text, frames = assemble(
            func("get_weather", [("city", "\nOslo\n")]), random.Random(0)
        )
        self.assertIn(LT + "function=get_weather" + GT, tool_text)
        self.assertTrue(frames)


class MalformedSequenceTests(ToolCallContractMixin, unittest.TestCase):
    """Check which tag sequences can complete a tool-call batch."""

    FC = LT + "/function" + GT
    PC = LT + "/parameter" + GT

    def wrap(self, inner):
        return TC_S + inner + TC_E

    def test_mismatched_and_nested_tags(self):
        inner = func("f", [("k", "v")], wrapped=False)
        for invalid in [
            self.FC + inner,
            self.PC + inner,
            "<parameter=z>vv" + self.PC + inner,
            inner + self.FC + inner,
            inner.removesuffix(self.FC) + self.PC + self.FC,
            inner.removesuffix(self.FC) + inner + self.FC,
            "<function=a>" + inner + self.FC,
            "prose " + inner,
            inner + " trailing prose",
            inner + "<par",
            "",
        ]:
            with self.subTest(invalid=invalid):
                self.assert_invalid(self.wrap(invalid))

    def test_multiple_functions_in_one_wrapper(self):
        inner = func("a", [], wrapped=False) + func("b", [], wrapped=False)
        self.assert_matches(self.wrap(inner), expect_calls=2, expected_args=[{}, {}])

    def test_parameter_open_inside_a_value(self):
        literal = LT + "parameter=y" + GT
        self.assert_matches(func("a", [("x", "\ntext " + literal + " more\n")]), expect_calls=1)

    def test_names_with_attributes(self):
        # the format regexes allow trailing attributes on both tag names
        inner = (
            LT
            + 'function=run type="string" '
            + GT
            + LT
            + 'parameter=key type="string"'
            + GT
            + "v"
            + self.PC
            + self.FC
        )
        self.assert_matches(self.wrap(inner), expect_calls=1)

    def test_unicode_and_quote_chars_in_names(self):
        self.assert_matches(
            func("f\u00f6\u00f6-\u4f60\u597d", [("\u00e4\u00f6'k", "\nv\n")]),
            expect_calls=1,
        )

    def test_partial_close_tag_at_end_of_a_value(self):
        # a value ending in a partial close tag: the hold logic must release
        # it as value text once the stream ends
        inner = func("a", [("x", "\nends with " + self.PC[:-2])], wrapped=False)
        self.assert_matches(self.wrap(inner), expect_calls=1)

    def test_every_unfinished_prefix_invalidates_the_batch(self):
        first = func("a", [])
        second = func("b", [("x", "value")])
        for i in range(1, len(second)):
            with self.subTest(prefix=second[:i]):
                parser = QwenToolCallParser()
                parser.feed(first)
                parser.feed(second[:i])
                self.assertEqual(parser.finish(), [])
                parser.feed(second[i:])
                self.assertEqual([c.function.name for c in parser.finish()], ["a", "b"])


class IsStreamableTests(unittest.TestCase):
    """Decision table for the stream-live / emit-whole switch."""

    BUFFERED = [
        "",
        "t",
        "tr",
        "tru",
        "true",
        "f",
        "fa",
        "fal",
        "fals",
        "false",
        "n",
        "nu",
        "nul",
        "null",
        '"x',
        "[x",
        "{x",
        "5",
        "5x",
        "-5",
        "-hot",
    ]
    STREAMABLE = [
        "NaN",
        "Infinity",
        "tRu",
        "True",
        "truex",
        "nullable",
        "finally",
        "e",
        "x",
        # a leading '.' or '+' can never start a JSON value, so streaming is
        # safe even though the text looks number-ish
        ".5",
        "+1",
        "\u4f60",
        "\U0001f30d",
    ]

    def test_decision_table(self):
        for value in self.BUFFERED:
            with self.subTest(value=value):
                self.assertFalse(_is_streamable(value), value)

    def test_streamable_table(self):
        for value in self.STREAMABLE:
            with self.subTest(value=value):
                self.assertTrue(_is_streamable(value), value)

    def test_keyword_prefixes_flip_at_the_first_divergent_char(self):
        self.assertFalse(_is_streamable("null"))
        self.assertTrue(_is_streamable("nullx"))
        self.assertFalse(_is_streamable("true"))
        self.assertTrue(_is_streamable("true,"))
        self.assertFalse(_is_streamable("false"))
        self.assertTrue(_is_streamable("falsey"))

    def test_every_decision_still_produces_identical_bytes(self):
        for value in self.BUFFERED + self.STREAMABLE:
            if value.strip() == "":
                continue
            with self.subTest(value=value):
                rng = random.Random(99)
                case = func("f", [("k", "\n" + value + "\n")])
                streamer, tool_text, _frames = assemble(case, rng, "tiny")
                expected = [
                    (c.function.name, c.function.arguments)
                    for c in qwen3_coder.parse_toolcalls(tool_text)
                ]
                self.assertEqual(len(expected), 1)
                self.assertEqual(
                    [(c.function.name, c.function.arguments) for c in streamer.finish()], expected
                )


class FrameMergeTests(unittest.TestCase):
    """A single feed() result is a single SSE frame: one entry per index."""

    def test_whole_text_frame_shape(self):
        case = (
            func("a", [("x", "\none\n")])
            + func("b", [("y", "\ntwo\n")])
            + func("c", [("z", "\nthree\n")])
        )
        _streamer, _tool_text, frames = assemble(case, random.Random(3), "whole")
        self.assertEqual(len(frames), 1, "whole text must arrive as one frame")
        frame = frames[0]
        self.assertEqual([d["index"] for d in frame], [0, 1, 2])
        for i, name in enumerate(["a", "b", "c"]):
            self.assertEqual(frame[i]["function"]["name"], name)
            self.assertTrue(frame[i]["id"].startswith("call_"))
            self.assertEqual(frame[i]["type"], "function")

    def test_interleaved_indices_merge_per_index(self):
        # parallel calls with live-streamed values: a frame may interleave
        # indices, but must merge repeats and keep first-seen order
        streamer = QwenToolCallParser()
        case = (
            func("a", [("x", "\nalpha value\n")])
            + func("b", [("y", "\nbeta value\n")])
            + func("c", [("z", "\ngamma value\n")])
        )
        frames = []
        for i in range(0, len(case), 3):
            frame = streamer.feed(case[i : i + 3])
            if frame:
                frames.append(frame)
        for frame in frames:
            indices = [d["index"] for d in frame]
            self.assertEqual(len(indices), len(set(indices)), "duplicate index")
            self.assertEqual(indices, sorted(indices), "indices not ascending")
        assembled = {}
        for frame in frames:
            for delta in frame:
                assembled[delta["index"]] = assembled.get(delta["index"], "") + delta[
                    "function"
                ].get("arguments", "")
        expected = [
            (c.function.name, c.function.arguments) for c in qwen3_coder.parse_toolcalls(case)
        ]
        self.assertEqual(len(assembled), 3)
        for i, (_name, args) in enumerate(expected):
            self.assertEqual(assembled[i], args)


class FuzzHardeningTests(ToolCallContractMixin, unittest.TestCase):
    ALPHABET = 'ab \n\t"\\{}[]0123456789.:,-_\u4f60\u597d\U0001f30d=truefalse null' + LT + GT + "/"
    STRAY = [
        LT + "/function" + GT,
        LT + "/parameter" + GT,
        LT + "function=",
        LT + "parameter=",
        LT + "parameter=x" + GT,
        LT + "function",
    ]

    def test_fuzz_values_with_tag_chars(self):
        for i in range(200):
            with self.subTest(case=i):
                params = []
                for p in range(self.rng.randint(1, 3)):
                    v = "".join(
                        self.rng.choice(self.ALPHABET) for _ in range(self.rng.randint(0, 40))
                    )
                    if not v.strip():
                        v += "x"
                    params.append((f"p{p}", "\n" + v + "\n"))
                wrapped = self.rng.random() < 0.9
                self.assert_matches(
                    func("fuzz_fn", params, wrapped=wrapped),
                    expect_calls=int(wrapped),
                    expected_args=[expected_untyped(params)] if wrapped else [],
                )

    def test_fuzz_malformed_tag_injection(self):
        for i in range(200):
            with self.subTest(case=i):
                parts = [
                    func(
                        "f",
                        [
                            (
                                f"k{p}",
                                "\n"
                                + "".join(
                                    self.rng.choice(self.ALPHABET)
                                    for _ in range(self.rng.randint(0, 12))
                                )
                                + "\n",
                            )
                        ],
                        wrapped=False,
                    )
                    for p in range(self.rng.randint(1, 2))
                ]
                for _ in range(self.rng.randint(1, 3)):
                    parts.insert(
                        self.rng.randrange(len(parts) + 1),
                        "\n" + self.rng.choice(self.STRAY) + "\n",
                    )
                text = TC_S + "".join(parts) + TC_E
                self.assert_invalid(text)

    def test_partial_tag_glued_to_a_real_tag(self):
        glued = [
            LT + "parameter=" + func("f", [("k", "\nv\n")], wrapped=False),
            LT + "function=" + func("f", [("k", "\nv\n")], wrapped=False),
            func("f", [("k", "\nv\n")], wrapped=False) + LT + "function",
        ]
        for inner in glued:
            self.assert_invalid(TC_S + inner + TC_E)

    def test_large_single_value(self):
        # 100 KB of text in one value: fragment count and assembly sanity
        big = ("long text with spaces and \u4f60\u597d\n" * 4000)[:100_000]
        case = func("write", [("content", "\n" + big + "\n")])
        streamer, tool_text, frames = assemble(
            case, random.Random(5), "random", byte_budget=2 * len(case)
        )  # few escapes in this value: a tight budget is meaningful here
        expected = [
            (c.function.name, c.function.arguments) for c in qwen3_coder.parse_toolcalls(tool_text)
        ]
        self.assertEqual(
            [(c.function.name, c.function.arguments) for c in streamer.finish()], expected
        )
        self.assertGreater(len(frames), 100, "value should have streamed live")
        self.assertEqual(
            json.loads(streamer.finish()[0].function.arguments), {"content": big.strip()}
        )


if __name__ == "__main__":
    unittest.main()
