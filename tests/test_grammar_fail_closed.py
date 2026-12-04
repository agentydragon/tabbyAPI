import json
import os
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

pytest.importorskip("exllamav3")

from backends.exllamav3.grammar import ExLlamaV3Grammar  # noqa: E402
from exllamav3 import Tokenizer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, decoders
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils.toolcall_grammar import tool_call_grammar
from common import model
from common.errors import GrammarParseError
from endpoints.Kobold.utils import generation as kobold_generation
from endpoints.OAI.utils import chat_completion, completion


class DummyDisconnectHandler:
    async def cleanup(self):
        pass


class DummyRequestData:
    n = 1
    stream_options = None

    def model_copy(self, deep=False):
        return self

    def model_dump(self, mode=None):
        return {}


def request_with_id(request_id="request-id"):
    return SimpleNamespace(state=SimpleNamespace(id=request_id))


def _raising_filter(message="Invalid grammar: boom"):
    def factory(*args, **kwargs):
        raise ValueError(message)

    return factory


class GrammarParseErrorUnitTests(unittest.TestCase):
    """A rejected schema/regex/grammar must fail the request, not silently
    degrade to unconstrained generation."""

    def setUp(self):
        self.handler = ExLlamaV3Grammar()
        self.tokenizer = SimpleNamespace(
            actual_vocab_size=4,
            extended_id_to_piece={0: "a", 1: "b", 2: " ", 3: "\n"},
        )

    def test_bad_json_schema_raises(self):
        with patch("backends.exllamav3.grammar.LLGuidanceFilter", _raising_filter()):
            with self.assertRaises(GrammarParseError):
                self.handler.add_json_schema_filter({"type": "object"}, self.tokenizer)
        self.assertEqual(self.handler.filters, [])

    def test_bad_regex_raises(self):
        with patch("backends.exllamav3.grammar.LLGuidanceFilter", _raising_filter()):
            with self.assertRaises(GrammarParseError):
                self.handler.add_regex_filter("[unclosed", self.tokenizer)
        self.assertEqual(self.handler.filters, [])

    def test_bad_grammar_raises(self):
        with patch("backends.exllamav3.grammar.LLGuidanceFilter", _raising_filter()):
            with self.assertRaises(GrammarParseError):
                self.handler.add_grammar_filter("rule ::= ", self.tokenizer)
        self.assertEqual(self.handler.filters, [])

    def test_valid_schema_appends_filter(self):
        sentinel = SimpleNamespace(
            name="filter",
            tokenizer=None,
            trigger_token=None,
            prefix_str=None,
            eos_after_completed=True,
        )
        with patch(
            "backends.exllamav3.grammar.LLGuidanceFilter",
            lambda *args, **kwargs: sentinel,
        ):
            self.handler.add_json_schema_filter({"type": "object"}, self.tokenizer)
        self.assertEqual(self.handler.filters, [sentinel])

    def test_missing_llguidance_dependency_is_not_masked(self):
        # A server-side environment problem must keep its original identity
        # (it maps to a server error), not a client-facing parse error.
        with patch("backends.exllamav3.grammar.LLGuidanceFilter", _raising_filter()):
            with patch("backends.exllamav3.grammar._llguidance_ready", return_value=False):
                with self.assertRaises(ValueError) as raised:
                    self.handler.add_json_schema_filter({"type": "object"}, self.tokenizer)
        self.assertNotIsInstance(raised.exception, GrammarParseError)


class NativeToolFilterTests(unittest.TestCase):
    def test_checkpoint_stop_tokens_through_exllamav3_filter(self):
        with TemporaryDirectory() as tmp:
            path = Path(os.environ.get("TABBY_TEST_MODEL_DIR", tmp))
            if path == Path(tmp):
                alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
                tokenizer = HFTokenizer(models.BPE({s: i for i, s in enumerate(alphabet)}, []))
                tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
                    add_prefix_space=False, use_regex=False
                )
                tokenizer.decoder = decoders.ByteLevel()
                special = ["<|endoftext|>", "<|im_end|>", "<tool_call>", "</tool_call>"]
                tokenizer.add_special_tokens(special)
                tokenizer.save(str(path / "tokenizer.json"))
                (path / "added_tokens.json").write_text(
                    json.dumps({name: tokenizer.token_to_id(name) for name in special})
                )
                primary, extra = (tokenizer.token_to_id(t) for t in ("<|endoftext|>", "<|im_end|>"))
                (path / "config.json").write_text(json.dumps({"eos_token_id": primary}))
                (path / "generation_config.json").write_text(
                    json.dumps({"eos_token_id": [extra, primary]})
                )

            config = json.loads((path / "config.json").read_text())
            config = config.get("text_config", config)
            ids = config["eos_token_id"]
            ids = ids if isinstance(ids, list) else [ids]
            # Only supply weight-independent model metadata. ExLlama's tokenizer
            # discovers the generation-config EOS IDs itself, as on model load.
            tokenizer = Tokenizer.from_config(
                SimpleNamespace(
                    directory=str(path),
                    eos_token_id=ids[0],
                    eos_token_id_list=ids.copy(),
                    bos_token_id=config.get("bos_token_id"),
                    pad_token_id=config.get("pad_token_id"),
                )
            )
            expected = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
            stops = set(ids) | set(expected if isinstance(expected, list) else [expected])
            req = ChatCompletionRequest(
                messages=[], tools=[{"type": "function", "function": {"name": "exec"}}]
            )
            for fmt, head, tail in [
                ("qwen3_coder", "<function=exec><parameter=code>x", "</parameter></function>"),
                ("hermes", '{"name":"exec","arguments":{"code":"x', '"}}'),
            ]:
                handler = ExLlamaV3Grammar()
                handler.add_grammar_filter(
                    tool_call_grammar(req, fmt, tokenizer.single_id), tokenizer, lark=True
                )
                (lmfilter,) = handler.filters
                for part, allowed in [
                    ("<tool_call>" + head, False),
                    (tail, False),
                    ("</tool_call>", True),
                ]:
                    for token in tokenizer.tokenizer.encode(part, add_special_tokens=False).ids:
                        lmfilter.feed(token)
                    mask = lmfilter.get_next_logit_mask()[0]
                    for token in stops:
                        with self.subTest(fmt=fmt, part=part, token=token):
                            self.assertEqual(
                                bool(int(mask[token // 32]) & (1 << (token % 32))), allowed
                            )


class GrammarParseErrorEndpointTests(unittest.IsolatedAsyncioTestCase):
    """Grammar parse errors are client errors (400), unlike generation faults."""

    async def test_chat_completion_returns_400_for_grammar_parse_error(self):
        async def collector(*args, **kwargs):
            raise GrammarParseError("The JSON schema could not be compiled: Invalid grammar: boom")

        original_container = model.container
        model.container = SimpleNamespace(
            reasoning=False, harmony=False, muse_glimmer=False, inkling=False
        )
        try:
            with patch.object(chat_completion, "_chat_stream_collector", collector):
                with self.assertRaises(HTTPException) as raised:
                    await chat_completion.generate_chat_completion(
                        "prompt",
                        None,
                        DummyRequestData(),
                        request_with_id(),
                        Path("model"),
                        DummyDisconnectHandler(),
                    )
        finally:
            model.container = original_container

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("could not be compiled", raised.exception.detail)

    async def test_completion_returns_400_for_grammar_parse_error(self):
        async def collector(*args, **kwargs):
            raise GrammarParseError("The JSON schema could not be compiled: Invalid grammar: boom")

        with patch.object(completion, "_stream_collector", collector):
            with self.assertRaises(HTTPException) as raised:
                await completion.generate_completion(
                    "prompt",
                    DummyRequestData(),
                    request_with_id(),
                    Path("model"),
                    DummyDisconnectHandler(),
                )

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("could not be compiled", raised.exception.detail)

    async def test_kobold_generation_returns_400_for_grammar_parse_error(self):
        async def collector(*args, **kwargs):
            raise GrammarParseError("The JSON schema could not be compiled: Invalid grammar: boom")
            yield

        data = SimpleNamespace(genkey=None)
        with patch.object(kobold_generation, "_stream_collector", collector):
            with self.assertRaises(HTTPException) as raised:
                await kobold_generation.get_generation(data, request_with_id())

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("could not be compiled", raised.exception.detail)


class GrammarParseErrorStreamTests(unittest.IsolatedAsyncioTestCase):
    """Streaming requests surface the grammar rejection as an error event."""

    async def test_chat_stream_yields_error_event_for_grammar_parse_error(self):
        error = GrammarParseError("The JSON schema could not be compiled: Invalid grammar: boom")

        async def collector(task_idx, gen_queue=None, *args, **kwargs):
            # Mirror the real collector's contract: failures are pushed to the
            # queue as exception objects and re-raised by the consumer loop.
            await gen_queue.put(error)

        original_container = model.container
        model.container = SimpleNamespace(
            reasoning=False, harmony=False, muse_glimmer=False, inkling=False
        )
        try:
            with patch.object(chat_completion, "_chat_stream_collector", collector):
                chunks = [
                    chunk
                    async for chunk in chat_completion.stream_generate_chat_completion(
                        "prompt",
                        None,
                        DummyRequestData(),
                        request_with_id(),
                        Path("model"),
                        DummyDisconnectHandler(),
                    )
                ]
        finally:
            model.container = original_container

        joined = "".join(chunks)
        self.assertIn("could not be compiled", joined)
        self.assertNotIn('"content"', joined)


if __name__ == "__main__":
    unittest.main()
