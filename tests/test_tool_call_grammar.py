"""CPU next-token mask tests. TABBY_TEST_MODEL_DIR can select a real checkpoint's tokenizer."""

import json
import os
from pathlib import Path
import unittest

from llguidance import LLMatcher, LLTokenizer
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from common.errors import GrammarParseError
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils.tools import parse_complete_tool_calls
from endpoints.OAI.utils.toolcall_grammar import tool_call_grammar


class ToolCallMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_dir = os.getenv("TABBY_TEST_MODEL_DIR")
        if model_dir:
            path = Path(model_dir)
            cls.tokens = Tokenizer.from_file(str(path / "tokenizer.json"))
            eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
        else:
            alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
            cls.tokens = Tokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, []))
            cls.tokens.pre_tokenizer = pre_tokenizers.ByteLevel(
                add_prefix_space=False, use_regex=False
            )
            cls.tokens.decoder = decoders.ByteLevel()
            cls.tokens.add_special_tokens(
                ["<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>"]
            )
            eos = [cls.tokens.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        cls.ll = LLTokenizer(cls.tokens.to_str(), eos_token=eos)

    def request(self, **overrides):
        schema = {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        }
        return ChatCompletionRequest(
            messages=[],
            tools=[
                {"type": "function", "function": {"name": name, "parameters": schema}}
                for name in ("exec", "lookup")
            ],
            **overrides,
        )

    def matcher(self, fmt, **overrides):
        grammar = tool_call_grammar(self.request(**overrides), fmt, self.tokens.token_to_id)
        matcher = LLMatcher(self.ll, grammar)
        self.assertFalse(matcher.is_error(), matcher.get_error())
        return matcher

    def feed(self, m, text):
        ids = self.tokens.encode(text, add_special_tokens=False).ids
        for token in ids:
            self.assertTrue(m.consume_token(token), m.get_error())

    def expect_eos(self, matcher, allowed):
        bits = matcher.compute_bitmask()
        for token in self.ll.eos_tokens:
            self.assertEqual(
                bool(bits[token // 8] & (1 << (token % 8))),
                allowed,
                f"EOS {token} ({self.tokens.id_to_token(token)})",
            )

    def test_stop_tokens_masked_until_each_call_closes(self):
        for fmt, body, tail in [
            ("qwen3_coder", "<function=exec>\n<parameter=code>00123", "</parameter>\n</function>"),
            ("hermes", '{"name": "exec", "arguments": {"code": "00123', '"}}'),
        ]:
            with self.subTest(fmt=fmt):
                m = self.matcher(fmt, tool_choice="auto")
                self.feed(m, "Let me check. ")
                self.expect_eos(m, True)
                # Calls may start with one added token or the equivalent ordinary tokens.
                for marker in [["<tool_call>"], ["<", "tool", "_call", ">"]]:
                    for fragment in marker:
                        self.feed(m, fragment)
                    self.feed(m, "\n" + body)
                    self.expect_eos(m, False)
                    self.feed(m, tail)
                    self.expect_eos(m, False)
                    self.feed(m, "\n</tool_call>")
                    self.expect_eos(m, True)
                calls = parse_complete_tool_calls(
                    "<tool_call>\n" + body + tail + "\n</tool_call>",
                    fmt,
                    {"exec": {"code": "string"}},
                )
                self.assertEqual(json.loads(calls[0].function.arguments), {"code": "00123"})

    def test_named_tool_and_single_call(self):
        m = self.matcher(
            "qwen3_5",
            tool_choice={"type": "function", "function": {"name": "lookup"}},
            parallel_tool_calls=False,
        )
        self.expect_eos(m, False)
        self.feed(m, "<tool_call><function=")
        self.assertEqual(
            m.validate_tokens(self.tokens.encode("exec", add_special_tokens=False).ids), 0
        )
        self.feed(m, "lookup><parameter=code>x</parameter></function></tool_call>")
        self.assertTrue(m.is_accepting() or m.is_stopped())

    def test_qwen_constrains_syntax_independently_of_argument_schema(self):
        req = self.request()
        req.tools[0].function.parameters = {
            "type": "object",
            "properties": {
                "first": {"type": "string", "pattern": "^a"},
                "second": {"$ref": "#/$defs/value"},
            },
            "$defs": {"value": {"type": "integer"}},
        }
        matcher = LLMatcher(self.ll, tool_call_grammar(req, "qwen3_5", self.tokens.token_to_id))
        self.feed(
            matcher,
            "<tool_call><function=exec><parameter=second>42</parameter><parameter=first>arbitrary",
        )
        self.expect_eos(matcher, False)
        self.feed(matcher, "</parameter></function></tool_call>")
        self.expect_eos(matcher, True)

    def test_reject_unsupported_format(self):
        with self.assertRaises(GrammarParseError):
            self.matcher("mistral")
