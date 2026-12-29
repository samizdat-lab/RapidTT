import asyncio
import io
import json
import types
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import batch_driver
from rapidtt.batch_backend import BatchEngineService
from rapidtt.direct_backend import DirectBackend, DirectControl
from rapidtt.engine_service import EngineRequest, EngineService
from rapidtt.host_sampler import SamplingParams
from rapidtt.link import Alone
from rapidtt.nn.driver import Driver as NNDriver
from rapidtt.nn.engine import Chunks
from rapidtt.nn.head import Order
from rapidtt.server import App
from rapidtt.server_metrics import Metrics
from rapidtt.worker_proto import encode_request, read_request


class DirectBackendTests(unittest.TestCase):
    def test_direct_backend_engine_service_lifecycle(self):
        async def run_case():
            def toy_builder(control, emit, td):
                emit('ready', info={'context': 4096, 'image_tokens': 0, 'paged_kv': True})
                while True:
                    req = control.next_request()
                    if req is None:
                        break
                    header, prompt, _ = req
                    op = header.get('op', 'generate')
                    if op == 'shutdown':
                        td.graceful = True
                        td.mesh_closed = True
                        break
                    if op == 'ping':
                        emit('pong', id=header.get('id'), ms=0.05, served=0)
                        continue
                    if op == 'reset':
                        emit('reset', id=header.get('id'))
                        continue
                    rid = header['id']
                    emit('start', id=rid, cached=0, prompt=len(prompt), reason='direct')
                    if control.should_stop(rid):
                        emit('done', id=rid, finish='cancelled', n=0, cached=0, reason='direct', prompt=len(prompt))
                        control.forget(rid)
                        continue
                    emit('tok', id=rid, ids=[42, 43], t=0.002, p=1)
                    emit('done', id=rid, finish='stop', n=2, cached=0, reason='direct', prompt=len(prompt), paged_kv=True, broken=0)
                    control.forget(rid)

            be = DirectBackend([], builder=toy_builder, max_batch=1)
            svc = EngineService(be, Metrics())
            await svc.start()
            self.assertTrue(svc.ready)
            pong_s = await be.probe()
            self.assertGreaterEqual(pong_s, 0.0)
            req = EngineRequest('req-1', [1, 2, 3], 4, SamplingParams(temperature=0.0))
            h = svc.submit(req)
            evs = [ev.kind async for ev in h.events()]
            self.assertEqual(evs, ['start', 'tokens', 'done'])
            await svc.reset_prefix_cache()
            await svc.shutdown()
            self.assertTrue(be.teardown['graceful'])
            self.assertEqual(be.exit_codes, [0])

        asyncio.run(run_case())

    def test_direct_backend_batch_service_and_cancel(self):
        async def run_case():
            def toy_builder(control, emit, td):
                emit('ready', info={'context': 4096, 'image_tokens': 0, 'paged_kv': True})
                while True:
                    req = control.next_request()
                    if req is None:
                        break
                    header, prompt, _ = req
                    op = header.get('op', 'generate')
                    if op == 'shutdown':
                        td.graceful = True
                        td.mesh_closed = True
                        break
                    if op == 'reset':
                        emit('reset', id=header.get('id'))
                        continue
                    rid = header['id']
                    emit('start', id=rid, cached=0, prompt=len(prompt), reason='direct')
                    emit('tok', id=rid, ids=[7], t=0.001, p=0)
                    emit('done', id=rid, finish='stop', n=1, cached=0, reason='direct', prompt=len(prompt), paged_kv=True, broken=0)

            be = DirectBackend([], builder=toy_builder, max_batch=4)
            svc = BatchEngineService(be, Metrics(), max_running=4)
            await svc.start()
            hs = [svc.submit(EngineRequest(f'req-{i}', [1, 2, i], 2, SamplingParams(temperature=0.0))) for i in range(4)]
            for h in hs:
                evs = [ev.kind async for ev in h.events()]
                self.assertEqual(evs, ['start', 'tokens', 'done'])
            await svc.shutdown()
            self.assertTrue(be.teardown['graceful'])

        asyncio.run(run_case())

    def test_reset_prefix_cache_clears_tokenizer_known(self):
        async def run_case():
            class FakeTok:
                def __init__(self):
                    self.memo = types.SimpleNamespace(lock=asyncio.Lock(), items={'a': (1,)})
                    self.lock = __import__('threading').Lock()
                    self.known = {'longtext': [1, 2, 3]}
                    self.known_size = 8
                    self.defaults = {'temperature': 0.0}
                    self.eos_ids = frozenset({1})
                    self.vocab_size = 100
                    self.encode_text = lambda s: [1]
                    self.argument = None
            tok = FakeTok()
            tok.memo.lock = __import__('threading').Lock()

            class FakeBe:
                ready = True
                healthy = True
                info = {}
                async def reset_prefix_cache(self):
                    return

            class FakeConn:
                def __init__(self):
                    self.data = bytearray()
                    self.request_id = None
                async def write(self, b):
                    self.data.extend(b)

            svc = EngineService(FakeBe(), Metrics())
            app = App(tok, svc, Metrics())
            await app.reset_prefix_cache(types.SimpleNamespace(conn=FakeConn()))
            self.assertEqual(tok.known, {})
            self.assertEqual(tok.known_size, 0)
            self.assertEqual(tok.memo.items, {})

        asyncio.run(run_case())


class WorkerProtoBytesIOTests(unittest.TestCase):
    def test_read_request_bytesio_fast_path(self):
        raw = encode_request({'op': 'generate', 'id': 'r1', 'max_tokens': 4, 'mode': 'greedy'}, [1, 2, 3, 4])
        header, ids, pixels = read_request(io.BytesIO(raw))
        self.assertEqual(header['id'], 'r1')
        self.assertEqual(ids, [1, 2, 3, 4])
        self.assertEqual(pixels, {})


class SingleRankOrderTests(unittest.TestCase):
    def test_order_single_card_110_cores_bijection_and_arrange(self):
        cards = types.SimpleNamespace(n=1, grid=types.SimpleNamespace(x=11, y=10))
        vocab = 248320
        for first, more in ((104 << 10, (144 << 10, 160 << 10)), (104 << 10, (144 << 10, 240 << 10))):
            order = Order.of(cards, vocab, first, more)
            self.assertIsNotNone(order)
            c = order.constants
            flat = order.places[0]
            nonneg = flat[flat >= 0]
            self.assertEqual(len(nonneg), vocab // 32)
            self.assertEqual(set(nonneg.tolist()), set(range(vocab // 32)))
            self.assertEqual(order.tile_map.shape, (1, c['holders'] * c['columns']))
            non_draft = c['columns'] - c['theirs']
            extra_total = c['order_extra']
            self.assertGreaterEqual(extra_total, 0)
            for core in range(c['holders']):
                col = flat[core * c['columns']:(core + 1) * c['columns']]
                prev = core * non_draft
                extra_c = 0 if prev >= extra_total else min(extra_total - prev, non_draft)
                valid_c = c['theirs'] + extra_c
                self.assertTrue((col[:valid_c] >= 0).all())
                self.assertTrue((col[valid_c:] < 0).all())
            src = np.arange(vocab, dtype=np.float32)
            line = np.zeros(flat.shape[0] * 32, dtype=np.float32)
            for pos, tile in enumerate(flat):
                if tile >= 0:
                    line[pos * 32:(pos + 1) * 32] = src[tile * 32:(tile + 1) * 32]
            out = np.empty(vocab, dtype=np.float32)
            order.arrange(line, 0, out)
            np.testing.assert_array_equal(out, src)
            self.assertEqual(order.draft.constants['doubles'], 1)


class ChunksAndAloneTests(unittest.TestCase):
    def test_chunks_tie_break_prefers_4096_and_piece_respects_marks(self):
        fake_engine = types.SimpleNamespace(
            micro=32,
            chunk_rows=[512, 2048, 4096],
            programs={
                (512, 'chunk'): types.SimpleNamespace(ms=[51.8]),
                (2048, 'chunk'): types.SimpleNamespace(ms=[109.7]),
                (4096, 'chunk'): types.SimpleNamespace(ms=[193.1]),
                (512, 'tail', 'ids'): types.SimpleNamespace(ms=[5.0]),
                (2048, 'tail', 'ids'): types.SimpleNamespace(ms=[5.0]),
                (4096, 'tail', 'ids'): types.SimpleNamespace(ms=[5.0]),
            },
            net=types.SimpleNamespace(tails=True, grain=32, least=lambda n: 1),
            step_ms={
                None: [0.0] + [6.65 + (23.83 - 6.65) * i / 31 for i in range(32)],
                'ids': [0.0] + [6.65 + (23.83 - 6.65) * i / 31 for i in range(32)],
            },
        )
        chunks = Chunks(fake_engine)
        self.assertEqual(chunks.best(5254, 28672), 4096)
        self.assertEqual(chunks.best(4096, 28672), 4096)
        self.assertEqual(chunks.best(1158, 32768), 1158)

        d = object.__new__(NNDriver)
        d.micro = 32
        d.chunked_prefill = chunks
        d.model = types.SimpleNamespace(kept=types.SimpleNamespace(latest=True), net=types.SimpleNamespace(tails=True, back=True), chunk_rows=[512, 2048, 4096])
        d.radix_tree = None
        req = types.SimpleNamespace(
            prompt=list(range(33926)),
            images_end=0,
            marks={4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 33920},
            cache_ok=True,
        )
        req.live = types.SimpleNamespace(fed=28672, key=req)
        self.assertEqual(d._piece(req), 4096)

    def test_single_rank_decide_skips_pack_decision(self):
        d = object.__new__(batch_driver.BatchDriver)
        d.decisions = 0
        d._agreed = False
        d.rank = 0
        d.link = Alone()
        d.control = DirectControl()
        d.reqs = {'r1': types.SimpleNamespace(pending=None)}
        d.swapped = []
        d.backlog = __import__('collections').deque()
        d.max_batch = 1
        d.paged_kv = None
        d.teardown = types.SimpleNamespace(stop_requested=False)
        with patch.object(batch_driver, 'HEAD', 0), patch.object(batch_driver, 'pack_decision', side_effect=AssertionError('pack_decision called')):
            flags, admits, stops, outs = d.decide()
        self.assertEqual((flags, admits, stops, outs), (0, [], [], []))

    def test_direct_control_next_request_skips_stdin(self):
        d = object.__new__(batch_driver.BatchDriver)
        d.forward = False
        d.requests = io.BytesIO(b'')
        d.control = DirectControl()
        d.control.push_op({'op': 'ping', 'id': 'p1'})
        req = d.next_request()
        self.assertEqual(req, ({'op': 'ping', 'id': 'p1'}, [], {}))


if __name__ == '__main__':
    unittest.main()
