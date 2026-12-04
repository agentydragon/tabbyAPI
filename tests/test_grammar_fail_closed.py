import json
import os
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

pytest.importorskip("exllamav3")

from backends.exllamav3.grammar import ExLlamaV3Grammar  # noqa: E402
from backends.exllamav3.model import ExllamaV3Container
from exllamav3 import Tokenizer
from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, decoders
import torch
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils.toolcall_grammar import reasoning_token_ids, tool_call_grammar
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
                special = [
                    "<|endoftext|>",
                    "<|im_end|>",
                    "<tool_call>",
                    "</tool_call>",
                    "<think>",
                    "</think>",
                ]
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
            reasoning_end = "</think>"
            reasoning_tokens = reasoning_token_ids(tokenizer, reasoning_end)
            for fmt, head, tail in [
                ("qwen3_coder", "<function=exec><parameter=code>x", "</parameter></function>"),
                ("hermes", '{"name":"exec","arguments":{"code":"x', '"}}'),
            ]:
                for reasoning_close in [(), (reasoning_end,), ("</", "think", ">")]:
                    handler = ExLlamaV3Grammar()
                    handler.add_grammar_filter(
                        tool_call_grammar(
                            req,
                            fmt,
                            tokenizer.single_id,
                            reasoning_start="<think>",
                            reasoning_end=reasoning_end,
                            reasoning_tokens=reasoning_tokens,
                            start_in_reasoning=bool(reasoning_close),
                        ),
                        tokenizer,
                        lark=True,
                    )
                    (lmfilter,) = handler.filters
                    if reasoning_close:
                        for part in ("Thinking about <tool_call>.", *reasoning_close):
                            for token in tokenizer.tokenizer.encode(
                                part, add_special_tokens=False
                            ).ids:
                                lmfilter.feed(token)

                    for part, allowed in [
                        ("<tool_call>" + head, False),
                        (tail, False),
                        ("</tool_call>", True),
                    ]:
                        for token in tokenizer.tokenizer.encode(part, add_special_tokens=False).ids:
                            lmfilter.feed(token)
                        mask = lmfilter.get_next_logit_mask()[0]
                        for token in stops:
                            with self.subTest(
                                fmt=fmt, close=reasoning_close, part=part, token=token
                            ):
                                self.assertEqual(
                                    bool(int(mask[token // 32]) & (1 << (token % 32))), allowed
                                )


@pytest.mark.asyncio
@pytest.mark.parametrize("start_in_reasoning", [False, True])
@pytest.mark.parametrize("native_grammar", [False, True])
async def test_tool_grammar_filters_and_token_healing(start_in_reasoning, native_grammar):
    container = ExllamaV3Container.__new__(ExllamaV3Container)
    container.active_job_ids = {}
    container.job_phases = {}
    container.reasoning = True
    container.reasoning_end_token = "</think>"
    container.max_seq_len = 4096
    container.max_rq_tokens = None
    container.bos_token_id = None
    container.hf_model = SimpleNamespace(add_bos_token=lambda: False, eos_tokens=lambda: [7])
    container.config = SimpleNamespace(eos_token_id_list=[7])
    container.cache = SimpleNamespace(max_num_tokens=4096)
    container.generator = SimpleNamespace(generator=SimpleNamespace(max_draft_tokens=3))
    container.tokenizer = SimpleNamespace(actual_vocab_size=10)
    container.encode_prompt = lambda *a, **k: torch.tensor([[1, 2]], dtype=torch.long)

    params = ChatCompletionRequest(
        messages=[], stop=["HALT"], reasoning_override={"temperature": 0.5}, token_healing=True
    )
    lark = 'start: "hello"\n' if native_grammar else None
    lmfilter = object()
    job = MagicMock()
    job.queue.empty.return_value = True
    job.__aiter__.return_value = [
        {"stage": "streaming", "text": "hello", "token_ids": torch.tensor([[3]])}
    ]
    with (
        patch("backends.exllamav3.grammar.LLGuidanceFilter", return_value=lmfilter) as filter_,
        patch("backends.exllamav3.model.AsyncJob", return_value=job) as create_job,
    ):
        stream = container.generate_gen(
            "request",
            "prompt",
            params,
            AsyncMock(),
            reasoning_phase=start_in_reasoning,
            lark_grammar=lark,
        )
        async for _ in stream:
            assert container.set_generation_phase("request", not start_in_reasoning)
            assert container.set_generation_phase("request", start_in_reasoning)
    assert params.stop == ["HALT"]
    assert set(create_job.call_args.kwargs["stop_conditions"]) == {"HALT", 7}
    assert create_job.call_args.kwargs["filters"] == ([lmfilter] if native_grammar else [])
    assert create_job.call_args.kwargs["token_healing"] is not native_grammar
    if native_grammar:
        assert filter_.call_args.kwargs["trigger_token"] is None
    else:
        filter_.assert_not_called()
    assert job.set_sampler.call_count == 2
    job.set_filters.assert_not_called()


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
