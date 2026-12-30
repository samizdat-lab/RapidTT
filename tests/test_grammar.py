import ctypes
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rapidtt import grammar, host_sampler
from rapidtt.host_sampler import EOS, VOCAB, HostSampler, SamplingParams
from rapidtt.server_protocol import APIError, response_format, response_format_grammar


class Parameters(unittest.TestCase):
    def test_wire(self):
        params = SamplingParams(temperature=0)
        self.assertNotIn('json_schema', params.to_wire())
        self.assertNotIn('grammar_after_token', params.to_wire())
        params.json_schema = '{"type":"object"}'
        self.assertFalse(params.device_greedy)
        params.grammar_after_token = 0
        self.assertEqual(SamplingParams.from_wire(params.to_wire()), params)
        SamplingParams(json_schema='a' * (48 << 10), grammar_after_token=VOCAB-1).validate()
        for key, values in [('json_schema', [{}, 1, 'é' * ((24 << 10)+1)]), ('grammar_after_token', [True, -1, VOCAB, 1.0])]:
            for value in values:
                with self.assertRaisesRegex(ValueError, key):
                    SamplingParams.from_wire({key: value})

    @patch.dict(os.environ, RAPIDTT_STRICT_JSON_DEFAULT='0')
    def test_formats(self):
        self.assertIsNone(response_format_grammar({}))
        self.assertIsNone(response_format_grammar({'response_format': {'type': 'text'}}))
        self.assertEqual(response_format_grammar({'response_format': {'type': 'json_object'}}), '{"type":"object"}')
        js = {'schema': {'type': 'integer'}}
        body = {'response_format': {'type': 'json_schema', 'json_schema': js}}
        self.assertIsNone(response_format_grammar(body))
        self.assertEqual(response_format(body), js['schema'])
        os.environ['RAPIDTT_STRICT_JSON_DEFAULT'] = '1'
        self.assertEqual(response_format_grammar(body), '{"type":"integer"}')
        js['strict'] = False
        self.assertIsNone(response_format_grammar(body))
        os.environ['RAPIDTT_STRICT_JSON_DEFAULT'] = '0'
        js['strict'] = True
        self.assertEqual(response_format_grammar(body), '{"type":"integer"}')
        for value in (1, None, 'true'):
            js['strict'] = value
            with self.assertRaises(APIError) as error:
                response_format_grammar(body)
            self.assertEqual((error.exception.status, error.exception.param), (400, 'response_format'))


def draw(raw, edits, n, *args):
    row = np.ctypeslib.as_array((ctypes.c_float * VOCAB).from_address(raw)).copy()
    changes = np.frombuffer((ctypes.c_char * (n * host_sampler._EDIT.itemsize)).from_address(edits), host_sampler._EDIT)
    row[changes['id'][changes['count'] == -2]] = -np.inf
    return int(row.argmax())


class Sampling(unittest.TestCase):
    @patch.object(grammar, 'llguidance', None)
    @patch.dict(os.environ, RAPIDTT_REQUIRE_GRAMMAR='0')
    def test_optional(self):
        self.assertIsNone(grammar.create('{}'))
        os.environ['RAPIDTT_REQUIRE_GRAMMAR'] = '1'
        with self.assertRaisesRegex(ValueError, 'llguidance'):
            grammar.validate_json_schema('{}')

    def test_speculate(self):
        matcher = Mock()
        matcher.is_error.return_value = matcher.is_stopped.return_value = False
        matcher.consume_token.return_value = True

        def mask(ptr, size):
            ctypes.memset(ptr, 0, size)
            ctypes.c_uint32.from_address(ptr+4).value = 1 << matcher.consume_token.call_count

        matcher.unsafe_compute_mask_ptr.side_effect = mask
        with patch.object(grammar, 'llguidance', Mock()) as ll:
            ll.LLMatcher.return_value = matcher
            state = grammar.GrammarState(None, '{}', vocab_size=VOCAB, eos_token=EOS, after_token=7)
        params = SamplingParams(json_schema='{}', grammar_after_token=7, seed=42)
        with patch.object(grammar, 'create', return_value=state) as create, patch.object(host_sampler, 'library', return_value=(draw, None)):
            sampler = HostSampler(params)
        create.assert_called_once_with('{}', after_token=7)
        self.assertFalse(sampler.plain)
        rows = np.zeros((6, VOCAB), np.float32)
        rows[:, 9] = 10
        rows[1, 7] = 20
        self.assertIsNone(sampler._block(rows, []))
        self.assertEqual(sampler.speculate(rows, [9, 7, 32, 33, 9], direct_draw=True)[0], [9, 7, 32, 33, 34])
        self.assertEqual([c.args[0] for c in matcher.consume_token.call_args_list], [32, 33, 34])
        self.assertTrue(np.isfinite(rows).all())
        matcher.is_error.return_value = True
        self.assertEqual(np.flatnonzero(np.isfinite(state.mask_logits(rows[0]))).tolist(), [EOS])

    def test_follow_told_fastpath(self):
        matcher = Mock()
        matcher.is_error.return_value = matcher.is_stopped.return_value = False
        matcher.consume_token.return_value = True

        def mask(ptr, size):
            ctypes.memset(ptr, 0, size)
            ctypes.c_uint32.from_address(ptr+4).value = 1 << matcher.consume_token.call_count

        matcher.unsafe_compute_mask_ptr.side_effect = mask
        with patch.object(grammar, 'llguidance', Mock()) as ll:
            ll.LLMatcher.return_value = matcher
            state = grammar.GrammarState(None, '{}', vocab_size=VOCAB, eos_token=EOS, after_token=7)
        params = SamplingParams(temperature=0.0, json_schema='{}', grammar_after_token=7)
        with patch.object(grammar, 'create', return_value=state), patch.object(host_sampler, 'library', return_value=(draw, None)):
            sampler = HostSampler(params)
        self.assertTrue(sampler.told_ok)
        # row 0: 9 (pre-think, told allowed), row 1: 7 (THINK_END, told allowed),
        # row 2: 32 (post-think, told allowed -> 0 row read!), row 3: 9 (post-think, told DISALLOWED -> falls back to row(3) -> 33)
        told_ids = [9, 7, 32, 9]
        row_calls = []
        rows = np.zeros((4, VOCAB), np.float32)
        rows[3, 33] = 5.0
        def row_fn(i):
            row_calls.append(i)
            return rows[i]
        outs, _ = sampler.follow([9, 7, 32], lambda i, opt, u: told_ids[i], row_fn)
        self.assertEqual(outs, [9, 7, 32, 33])
        self.assertEqual(row_calls, [3])

    @unittest.skipUnless(grammar.available(), 'requires llguidance')
    def test_real_mask(self):
        from rapidtt.formats.tokens import tiktoken_bpe
        pieces = [bytes([i]) for i in range(256)] + [b'<|endoftext|>']
        plain = tiktoken_bpe({s: i for i, s in enumerate(pieces[:-1])}, '.')
        tok = SimpleNamespace(plain=plain, id_bytes=pieces, vocab_size=257, eos_ids={256})
        schema = '{"type":"object"}'
        grammar.validate_json_schema(schema)
        with self.assertRaises(ValueError):
            grammar.validate_json_schema('{"type":"invalid"}')
        with patch.object(grammar, '_tok', None), patch.object(grammar, '_lltok', None):
            grammar.register_tokenizer(tok)
            state = grammar.create(schema, after_token=10)
            self.assertIs(grammar.get_lltokenizer(), grammar.get_lltokenizer(tok))
        row = np.zeros(257)
        self.assertIs(state.mask_logits(row), row)
        state.consume(10)
        masked = state.mask_logits(row)
        self.assertEqual(masked.dtype, np.float32)
        self.assertEqual(masked[ord('[')], -np.inf)
        self.assertEqual(masked[ord('{')], 0)
        state.consume(ord('{'))
        self.assertEqual(state.mask_logits(row)[ord('}')], 0)
        state.consume(ord('}'))
        self.assertEqual(state.mask_logits(row)[256], 0)


class Continuation(unittest.IsolatedAsyncioTestCase):
    async def test_guard(self):
        from rapidtt.server import ChoiceRun

        app, parser, guard = Mock(), Mock(), Mock()
        app.tok.eos_ids = {EOS}
        app.tok.think_end = 7
        app.tok.end_reasoning.return_value = [7]
        detok = app.tok.reply_detokenizer.return_value
        detok.push.return_value = detok.flush.return_value = ''
        detok.decoder.getstate.return_value = (b'', 0)
        parser.in_reasoning = True
        parser.feed.return_value = parser.finish.return_value = []
        guard.reasoning.return_value = 'budget'

        async def events(token):
            yield SimpleNamespace(kind='tokens', data={'ids': [token]})

        def submit(req):
            handle = Mock()
            handle.events.return_value = events(8 if len(req.prompt) == 1 else EOS)
            return handle

        app.service.submit.side_effect = submit
        params = SamplingParams(temperature=0, json_schema='{}', grammar_after_token=7)
        run = ChoiceRun(app, prompt_ids=[1], params=params, max_tokens=5, stop=[], include_stop=False,
                        skip_special=True, cache=True, parser=parser, guard=guard)
        run.prime()
        async for _ in run.pieces():
            pass
        first, second = [c.args[0] for c in app.service.submit.call_args_list]
        self.assertEqual(first.params.grammar_after_token, 7)
        self.assertEqual(second.prompt, [1, 8, 7])
        self.assertIsNone(second.params.grammar_after_token)
        self.assertEqual(second.header()['sampling']['json_schema'], '{}')
        self.assertEqual(second.mode, 'sample')


class SingleCard(unittest.TestCase):
    def test_modes(self):
        from rapidtt.nets import qwen4
        from rapidtt.nn.ahead import Ahead, BANKS, Own

        def matrix(cores):
            m = Mock(deep=True)
            m.runs = [SimpleNamespace(cores=cores, matrices=[SimpleNamespace(shape=(32, 32*cores))],
                                      formats=('bfp8',), piece=(1, 1))]
            return m

        narrow, wide = matrix(BANKS), matrix(2*BANKS)
        turn = matrix(2*BANKS)
        turn.deep = False
        events = [(narrow, 1.), (wide, 1.), (turn, 1.), Own(1., 1.)]
        model = Mock(layers=[], ngram_layers=[], hidden=64, vocab=VOCAB)
        net = qwen4.Qwen4.of(model, chunks=(), block=7)
        cards = Mock(n=1, push=False)
        for mode, count in [('', 0), ('0', 0), ('1', 1), ('2', 2)]:
            with self.subTest(mode=mode), patch.dict(os.environ, RAPIDTT_QWEN4_SINGLE_AHEAD=mode,
                                                     RAPIDTT_QWEN4_NO_ORDER=str(int(mode == '1'))), \
                    patch.object(net, 'events', return_value=events), patch.object(Ahead, '_open'), \
                    patch.multiple(qwen4, Embed=Mock(), GatedStreams=Mock(), Head=Mock(), Turned=Mock(),
                                   Order=Mock(), Draft=Mock(first=64, more=None)):
                qwen4.Draft.return_value.head = qwen4.Head.return_value.copy
                graph = net(cards, Mock(), Mock(slots=1))
                self.assertEqual(graph.order is None, mode == '1')
                self.assertEqual(qwen4.Turned.call_count, 2)
                if not count:
                    self.assertIsNone(graph.ahead)
                    continue
                self.assertEqual(len(graph.ahead.rings), count)
                self.assertEqual(graph.ahead.matrices, (wide,) if count == 1 else (narrow, wide))
                graph.ngrams, graph.layers = {0: None}, [Mock(reads=[None])]
                graph.streams.begin.return_value = None, None
                with patch.object(graph.ahead, 'begin') as begin:
                    graph.begin(Mock(most=7))
                    begin.assert_called_once_with(8)
