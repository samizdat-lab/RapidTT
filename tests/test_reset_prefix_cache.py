"""Tests for POST /reset_prefix_cache, TCP_NODELAY, and Issue #3 KV page boundary guards."""
import asyncio
import http.client
import json
import random
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rapidtt import batch_driver
from rapidtt.engine_service import EngineRequest, MockBackend
from rapidtt.host_sampler import SamplingParams
from rapidtt.nn.driver import Driver
from rapidtt.nn.engine import StepEngine
from rapidtt.server import echo_responder
from rapidtt.spec import MODEL
from tests.srv_harness import LiveServer, tokenizer, wait_until

try:
    from tests import test_nn_driver
except ValueError:
    test_nn_driver = None


class ResetPrefixCacheMockTests(unittest.TestCase):
    def setUp(self):
        tok = tokenizer()
        self.backend = MockBackend(echo_responder(tok), block_delay=0.001)
        self.backend.resident.limit = max(self.backend.resident.limit, 64)
        self.srv = LiveServer(self.backend, api_key='sk-reset', restore_reasoning=True)

    def tearDown(self):
        self.srv.close()

    def test_auth_and_clears_frontend_and_backend_caches(self):
        st, _, _ = self.srv.request('POST', '/reset_prefix_cache', {})
        self.assertEqual(st, 401)
        hdr = {'Authorization': 'Bearer sk-reset'}
        prompt = {'messages': [{'role': 'user', 'content': 'hello ' * 40}], 'temperature': 0, 'max_tokens': 8}
        st1, _, b1 = self.srv.request('POST', '/v1/chat/completions', prompt, headers=hdr)
        self.assertEqual(st1, 200)
        self.assertEqual(b1['usage']['prompt_tokens_details']['cached_tokens'], 0)
        self.assertGreater(len(self.backend.resident.tokens), 0)
        st2, _, b2 = self.srv.request('POST', '/v1/chat/completions', prompt, headers=hdr)
        self.assertEqual(st2, 200)
        self.assertGreater(b2['usage']['prompt_tokens_details']['cached_tokens'], 0)
        self.srv.app.reasoning_memo.put('a', [], 'secret reasoning')
        self.srv.app.tok.memo.put('cached', [1, 2, 3])
        self.srv.app.ledger.bases['img'] = 999
        self.srv.app.shown.known['k'] = [1, 2]
        self.srv.app.shown.size = 2

        st_r, _, br = self.srv.request('POST', '/reset_prefix_cache', {}, headers=hdr)
        self.assertEqual(st_r, 200)
        self.assertEqual(br, {'status': 'ok', 'reset': True})
        self.assertEqual(len(self.srv.app.reasoning_memo.items), 0)
        self.assertEqual(len(self.srv.app.tok.memo.items), 0)
        self.assertEqual(len(self.srv.app.ledger.bases), 0)
        self.assertEqual(self.srv.app.shown.size, 0)

        st3, _, b3 = self.srv.request('POST', '/v1/chat/completions', prompt, headers=hdr)
        self.assertEqual(st3, 200)
        self.assertEqual(b3['usage']['prompt_tokens_details']['cached_tokens'], 0)

    def test_v1_alias_and_busy_409(self):
        hdr = {'Authorization': 'Bearer sk-reset'}
        self.backend.block_delay = 1.5
        done = {}

        def run_slow():
            done['res'] = self.srv.request('POST', '/v1/chat/completions',
                                           {'messages': [{'role': 'user', 'content': 'slow'}], 'max_tokens': 64},
                                           headers=hdr)

        t = threading.Thread(target=run_slow)
        t.start()
        self.assertTrue(wait_until(lambda: self.srv.app.service.running is not None, 5))
        st_busy, _, b_busy = self.srv.request('POST', '/v1/reset_prefix_cache', {}, headers=hdr)
        self.assertEqual(st_busy, 409)
        self.assertEqual(b_busy['error']['code'], 'cache_busy')
        t.join(timeout=15)
        self.assertEqual(done['res'][0], 200)
        self.backend.block_delay = 0.001
        st_ok, _, b_ok = self.srv.request('POST', '/v1/reset_prefix_cache', {}, headers=hdr)
        self.assertEqual((st_ok, b_ok['reset']), (200, True))

    def test_client_socket_sets_tcp_nodelay(self):
        seen = []
        orig = self.srv.app.dispatch

        async def wrapped(req):
            sock = req.conn.writer.get_extra_info('socket')
            if sock is not None:
                seen.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
            return await orig(req)

        with patch.object(self.srv.app, 'dispatch', wrapped):
            c = http.client.HTTPConnection('127.0.0.1', self.srv.port, timeout=10)
            c.request('GET', '/health')
            r = c.getresponse()
            r.read()
            c.close()
        self.assertEqual(seen, [1])


@unittest.skipIf(test_nn_driver is None, 'requires default v4.1 toy driver spec')
class ResetPrefixCachePairTests(unittest.TestCase):
    def test_reset_op_clears_nn_driver_caches(self):
        r = test_nn_driver.ranks(pages=16, slots=2, max_batch=2)
        stopped = False
        try:
            r.wait_barrier(1)
            prompt = test_nn_driver.text(random.Random(11), 5000)
            r.barrier_send(test_nn_driver.request('a', 8, cache=True), prompt)
            d1 = r.wait_done(['a'])['a']
            self.assertEqual(d1['cached'], 0)
            r.wait_barrier(2)
            r.barrier_send(test_nn_driver.request('b', 8, cache=True), prompt)
            d2 = r.wait_done(['b'])['b']
            self.assertGreater(d2['cached'], 0)
            r.wait_barrier(3)
            r.barrier_send({'op': 'reset', 'id': 'reset-1'})
            r.wait_barrier(4)
            evs = r.events()
            self.assertTrue(any(ev.get('ev') == 'reset' and ev.get('id') == 'reset-1' for ev in evs))
            for x in r.r:
                self.assertEqual(x.driver.paged_kv.used_count, 0)
                self.assertEqual(len(x.driver.radix_tree.snapshots), 0)
            r.barrier_send(test_nn_driver.request('c', 8, cache=True), prompt)
            d3 = r.wait_done(['c'])['c']
            self.assertEqual(d3['cached'], 0)
            r.shutdown(5)
            stopped = True
        finally:
            if not stopped:
                for x in r.r:
                    x.control.requests.append(({'op': 'shutdown'}, [], {}))


@unittest.skipIf(test_nn_driver is None, 'requires default v4.1 toy driver spec')
class DraftPageBoundaryTests(unittest.TestCase):
    def test_issue3_4096_boundary_always_has_pages_for_recorded_depth(self):
        class DeepToy(test_nn_driver.Toy):
            block = 7
            rounds = True

        r = test_nn_driver.ranks(net=DeepToy, pages=4, slots=1, max_batch=1)
        checked_sync = []
        checked_ahead = []

        def wrap_engine(e):
            orig_dm = e.draft_multi
            orig_dma = e.draft_multi_ahead

            def check(entries, depth, bucket):
                key = e.drafts(len(entries), depth)
                self.assertIsNotNone(key)
                rec_depth = key[2]
                for slot, pos, _ in entries:
                    need = e.paged_kv.needed_pages(pos + rec_depth)
                    have = len(e.paged_kv.pages_of(slot))
                    bucket.append((pos, depth, rec_depth, need, have))
                    self.assertLessEqual(need, have, f'OOB draft at pos={pos} depth={depth} rec={rec_depth} need={need} have={have}')

            def dm(entries, depth):
                check(entries, depth, checked_sync)
                return orig_dm(entries, depth)

            def dma(entries, depth):
                check(entries, depth, checked_ahead)
                return orig_dma(entries, depth)

            e.draft_multi = dm
            e.draft_multi_ahead = dma

        for x in r.r:
            wrap_engine(x.model)
        try:
            r.wait_barrier(1)
            prompt = test_nn_driver.text(random.Random(7), 4088)
            r.barrier_send(test_nn_driver.request('b4k', 40, temperature=0, ignore_eos=True), prompt)
            done = r.wait_done(['b4k'])['b4k']
            self.assertEqual(done['n'], 40)
            self.assertTrue(checked_sync or checked_ahead)
            r.shutdown(2)
        except BaseException:
            r.shutdown(None)
            raise

    def test_issue3_near_limit_steps_down_draft_depth(self):
        class DeepToy(test_nn_driver.Toy):
            block = 7
            rounds = True

        r = test_nn_driver.ranks(net=DeepToy, pages=2, slots=1, max_batch=1)
        checked = []

        def wrap_engine(e):
            orig_dm = e.draft_multi
            orig_dma = e.draft_multi_ahead

            def check(entries, depth):
                key = e.drafts(len(entries), depth)
                rec_depth = key[2]
                for slot, pos, _ in entries:
                    self.assertLessEqual(pos + rec_depth, e.slot_positions)
                    need = e.paged_kv.needed_pages(pos + rec_depth)
                    have = len(e.paged_kv.pages_of(slot))
                    self.assertLessEqual(need, have)
                    checked.append((pos, depth, rec_depth))

            e.draft_multi = lambda entries, depth: (check(entries, depth), orig_dm(entries, depth))[1]
            e.draft_multi_ahead = lambda entries, depth: (check(entries, depth), orig_dma(entries, depth))[1]

        for x in r.r:
            wrap_engine(x.model)
        try:
            r.wait_barrier(1)
            prompt = test_nn_driver.text(random.Random(13), 8184)
            r.barrier_send(test_nn_driver.request('lim', 8, temperature=0, ignore_eos=True), prompt)
            done = r.wait_done(['lim'])['lim']
            self.assertEqual(done['n'], 8)
            r.shutdown(2)
        except BaseException:
            r.shutdown(None)
            raise


if __name__ == '__main__':
    unittest.main()
