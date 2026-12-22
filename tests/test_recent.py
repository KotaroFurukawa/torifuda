"""Check packed row identity and serial cache semantics without CUDA or a model."""

import importlib
import sys
import unittest
import weakref
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import torifuda


class Buffer(np.ndarray):
    # Tiny CPU stand-ins for the packed rows and the pinned metadata.
    def copy_(self, other):
        self[:] = other

    def numpy(self):
        return np.asarray(self)

    def cuda(self, non_blocking):
        return self.copy()

    def view(self, *shape):
        return self.reshape(*shape)


def empty(shape, **kwargs):
    return np.full(shape, -1, dtype=np.int32).view(Buffer)


class Serial:
    """Independent priority calculation with stable tie breaking by input rank."""

    def __init__(self):
        self.base = []
        self.recent = [-1] * 76
        self.scores = np.zeros(256, dtype=np.float32)

    def step(self, order):
        if not self.base:
            self.base = order[:68]
        active = [i for i in order if i not in self.base]
        self.scores /= 2
        self.scores[active] += 1
        candidates = [i for i in active if i not in self.recent]
        candidates.sort(key=lambda i: -self.scores[i])
        free = [j for j, i in enumerate(self.recent) if i not in active]
        for slot, expert in zip(free, candidates):
            self.recent[slot] = expert


class RecentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(vars(torifuda)))
        torch = MagicMock()
        torch.empty = empty
        torch.index_select = lambda data, axis, index, out: out.copy_(data[index])
        self.enterContext(
            patch.dict(
                sys.modules, {"torch": torch, "torch.nn": MagicMock(), "torch.nn.functional": MagicMock()}
            )
        )
        self.module = importlib.import_module("torifuda.experts")
        self.expert = e = self.module.Experts.__new__(self.module.Experts)
        e.slots, e.tile = 68, 8
        e.indices = np.full((1, 256), -1, np.int32)
        e.cache = empty((1, 68, 1))
        e.recent = self.module.Recent(76, layers=1, width=1)
        e.recent.data = empty((1, 76, 1))
        e.ordered = np.empty(256, dtype=np.int32)
        e.maps = empty(65536)
        e.share = Mock()
        e.host, e.filled, e.copy, e.serial = [empty(8), empty(8)], [Mock(), Mock()], Mock(), 0
        e.native_plan = self.plan
        e.transfer = self.transfer
        e._project = self.project
        self.reference = Serial()

    def plan(self, routes, cache, start):
        e = self.expert
        ids = routes.ravel()
        _, order = np.unique(ids, return_index=True)
        n = len(order)
        e.ordered[:n] = ids[np.sort(order)]
        pos = e.maps[start : start + n * 8].reshape(n, 8)
        pos.fill(-1)
        pos[:, 0] = np.sort(order)
        return [
            self.module.Group(e.ordered[i : min(n, i + 8)], pos[i : i + 8], False) for i in range(0, n, 8)
        ], pos.size

    def transfer(self, layer, ids, host, dest, threads):
        self.sent.extend(ids.tolist())
        dest.copy_(ids[:, None])

    def project(self, x, output, pos, rows, data, index, slot, stream):
        # Includes earlier requests whose hits the final state no longer contains.
        np.testing.assert_array_equal(data[index, 0], x.reshape(-1)[pos[:, 0]])
        self.projected += len(index)

    def check_state(self):
        e, ref = self.expert, self.reference
        index = np.full(256, -1, np.int32)
        index[ref.base] = np.arange(len(ref.base))
        np.testing.assert_array_equal(e.indices[0], index)
        np.testing.assert_array_equal(e.recent.residents[0], ref.recent)
        np.testing.assert_array_equal(e.recent.score[0], ref.scores)
        np.testing.assert_array_equal(e.cache[0, : len(ref.base), 0], ref.base)
        np.testing.assert_array_equal(e.recent.data[0, :, 0], ref.recent)

    def orders(self):
        rng = np.random.default_rng(310)
        for n in (11, 68, 71, 256):
            yield [rng.permutation(256)[:k].tolist() for k in (n, 16, 35, 79)]
        yield [list(range(256)), list(range(255, -1, -1))]
        for width in (3, 7, 8, 2):
            yield [rng.permutation(256)[: rng.integers(8, 256)].tolist() for _ in range(width)]

    def test_serial_policy(self):
        e = self.expert
        for batch in self.orders():
            for order in batch:
                ids = np.array(order, np.int32)
                skip = 68 if not self.reference.base else 0
                self.reference.step(order)
                _, promotions = e.recent.plan(0, ids, 8, skip, e.indices[0])
                for i, pairs in promotions.items():
                    tile = ids[i * 8 : i * 8 + 8]
                    e.recent.fill(0, tile, tile, pairs)
                if skip:
                    e.indices[0, ids[:68]] = np.arange(len(ids[:68]))
                    e.cache[0, : len(ids[:68]), 0] = ids[:68]
                self.check_state()

    def test_large_base_keeps_only_first_rows_in_plan_order(self):
        e = self.expert
        e.q4, e.slots, e.recent = True, 128, None
        e.cache = empty((2, 128, 1))
        e.indices = np.full((2, 256), -1, np.int32)

        def serial(routes, cache):
            groups, offset = self.plan(routes, cache, 0)
            ids = e.ordered[: sum(len(g.experts) for g in groups)]
            e.maps[offset : offset + len(ids)] = cache[ids]
            return groups, offset

        e.native_plan = serial
        e.load = lambda layer, group, *args: (group.experts[:, None], 0, Mock())
        e._project = Mock()
        # The planner supplies a different, non-ID order in each layer.
        rng = np.random.default_rng(9)
        for layer, n in enumerate((11, 151)):
            first = rng.permutation(256)[:n].astype(np.int32)
            rows = first[:128]
            index = np.full(256, -1, np.int32)
            index[rows] = np.arange(len(rows))
            for tokens, order in (
                (768, first),
                (769, np.arange(256)),
                (4096, np.arange(256)[::-1]),
                (1, first[:8]),
            ):
                e.reset()
                routes = np.resize(order, (tokens, 8))
                # Stub the projection, which otherwise allocates the full CUDA output.
                with patch.object(self.module.torch, "empty", return_value=None):
                    e.layer(layer, Mock(size=Mock(return_value=tokens)), routes)
                np.testing.assert_array_equal(e.indices[layer], index)
                np.testing.assert_array_equal(e.cache[layer, : len(rows), 0], rows)
                self.assertTrue(np.all(e.cache[layer, len(rows) :] == -1))

    def test_serial_tile_keeps_source_indices_on_interruption(self):
        e = self.expert
        e.q4, e.recent = True, None
        e.indices[0, 0] = 0  # one hit forces mixed assembly

        def mixed(routes, cache):
            plan, offset = self.plan(routes, cache, 0)
            e.maps[offset : offset + 8] = cache[routes.ravel()]
            return plan, offset

        e.native_plan = mixed
        routes = np.arange(8, dtype=np.int32).reshape(1, 8)
        x = Mock(size=Mock(return_value=1))
        sources = []

        def load(layer, group, selected, indices, extra, threads):
            self.assertEqual(len(selected), 7)
            sources.append(weakref.ref(indices.base))
            raise KeyboardInterrupt

        e.load = load
        e.reset()
        with self.assertRaises(KeyboardInterrupt):
            e.layer(0, x, routes)
        self.assertIsNotNone(sources[0]())
        self.assertIs(e.pending, sources[0]())

    def test_cold_partial_and_full_shared_rows(self):
        for first in (11, 68, 71, 256):
            e = self.expert
            self.reference = Serial()
            e.indices.fill(-1)
            e.recent.residents.fill(-1)
            e.recent.data.fill(-1)
            e.recent.score.fill(0)
            for group, orders in enumerate(self.orders()):
                if group == 0:
                    orders[0] = list(range(first))
                old = set(self.reference.recent)
                active = set().union(*orders)
                missing = active - old - set(self.reference.base)
                for order in orders:
                    self.reference.step(order)
                routes = [np.resize(np.array(order), ((len(order) + 7) // 8, 8)) for order in orders]
                self.sent, self.projected = [], 0
                e.reset()
                xs = [Mock(size=Mock(return_value=len(r)), reshape=r.reshape) for r in routes]
                e.shared_layer(0, xs, np.concatenate(routes), empty((256, 1)))
                self.assertCountEqual(self.sent, missing)
                self.assertEqual(self.projected, sum(map(len, orders)))
                self.assertEqual(e.restored, len(old & active))
                self.check_state()
