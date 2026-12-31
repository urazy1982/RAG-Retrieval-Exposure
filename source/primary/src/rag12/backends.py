"""Retrieval backends.

* ``FaissBackend`` - real deployment indexes (physical v2.1 files for BGE-M3,
  or indexes built here for additional embedders). Requires faiss.
* ``NumpyBackend`` - exact NumPy re-implementation used for CPU tests and the
  synthetic smoke run. Never used for scientific results unless explicitly
  selected, and its identity is recorded in every output manifest.

Every backend exposes the same API:
  search(name, Q) -> (scores[n, depth], ids[n, depth])     clean corpus only
  cand_gate(name, Q, A) -> (n, C) candidate scores in the condition metric
  conditions -> tuple of condition names (f32, sq8, b<bits>...)
"""
from __future__ import annotations
import numpy as np
from .core import pack, is_binary, bits_of, hamming


def condition_names(dim):
    bits = [b for b in (256, 512, 1024, 2048) if b < dim] + [dim]
    return ('f32', 'sq8') + tuple(f'b{b}' for b in sorted(set(bits)) if b >= 256)


class _Base:
    conditions: tuple = ()

    def cand_gate(self, name, Q, A):
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        A = np.ascontiguousarray(A, dtype=np.float32)
        n, C, d = A.shape
        if name == 'f32':
            return np.einsum('qd,qwd->qw', Q, A).astype('float32')
        if name == 'sq8':
            dec = self.sq8_roundtrip(A.reshape(-1, d)).reshape(A.shape)
            return np.einsum('qd,qwd->qw', Q, dec).astype('float32')
        if is_binary(name):
            bits = bits_of(name)
            x = pack(A.reshape(-1, d), bits).reshape(n, C, bits // 8)
            y = pack(Q, bits)[:, None, :]
            return hamming(x, y)
        raise ValueError(name)


class FaissBackend(_Base):
    def __init__(self, indexes: dict, identity: dict):
        self.idx = indexes
        self.conditions = tuple(indexes)
        self.identity = identity

    @classmethod
    def load_physical(cls, directory, names):
        import faiss
        idx = {}
        for n in names:
            p = str(directory / f'{n}.faiss')
            idx[n] = faiss.read_index_binary(p) if is_binary(n) else faiss.read_index(p)
        return cls(idx, {'backend': 'faiss_physical_v1', 'faiss': faiss.__version__,
                         'directory': str(directory)})

    @classmethod
    def build(cls, V, names, save_dir=None):
        """Build exact flat indexes for an additional embedder.

        f32: IndexFlatIP; sq8: IndexScalarQuantizer(QT_8bit, inner product),
        trained on the whole clean corpus; b<bits>: IndexBinaryFlat over the
        sign bits of the first <bits> dimensions (v2.1 ``pack`` convention).
        """
        import faiss
        V = np.ascontiguousarray(V, dtype=np.float32)
        d = V.shape[1]
        idx = {}
        for n in names:
            if n == 'f32':
                ix = faiss.IndexFlatIP(d); ix.add(V)
            elif n == 'sq8':
                ix = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit,
                                                faiss.METRIC_INNER_PRODUCT)
                ix.train(V); ix.add(V)
            else:
                b = bits_of(n); ix = faiss.IndexBinaryFlat(b); ix.add(pack(V, b))
            idx[n] = ix
            if save_dir is not None:
                p = str(save_dir / f'{n}.faiss')
                (faiss.write_index_binary if is_binary(n) else faiss.write_index)(ix, p)
        return cls(idx, cls._built_identity(faiss, save_dir))

    @classmethod
    def load_built(cls, directory, names):
        import faiss
        idx = {n: (faiss.read_index_binary if is_binary(n) else faiss.read_index)(str(directory / f'{n}.faiss'))
               for n in names}
        return cls(idx, cls._built_identity(faiss, directory))

    @staticmethod
    def _built_identity(faiss, directory):
        # Must be identical for build() and load_built(): it enters score-shard identity.
        return {'backend': 'faiss_built_here', 'faiss': faiss.__version__,
                'directory': str(directory) if directory is not None else None,
                'sq8': 'IndexScalarQuantizer QT_8bit METRIC_INNER_PRODUCT trained on corpus',
                'binary': 'IndexBinaryFlat sign bits of leading dims, big-endian packbits'}

    def search(self, name, Q, depth):
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        qq = pack(Q, bits_of(name)) if is_binary(name) else Q
        s, i = self.idx[name].search(qq, depth)
        if np.any(i < 0):
            raise RuntimeError('INVALID FAISS SEARCH: corpus smaller than depth')
        return s, i

    def sq8_roundtrip(self, X):
        sq = self.idx['sq8']
        return np.asarray(sq.sa_decode(sq.sa_encode(np.ascontiguousarray(X, dtype=np.float32))),
                          dtype=np.float32)

    def ntotal(self):
        return {n: int(ix.ntotal) for n, ix in self.idx.items()}


class NumpyBackend(_Base):
    """Exact brute force. Ties ordered by ascending doc id (FAISS flat order)."""

    def __init__(self, V, names):
        self.V = np.ascontiguousarray(V, dtype=np.float32)
        self.conditions = tuple(names)
        lo, hi = self.V.min(0), self.V.max(0)
        self._lo, self._scale = lo, np.where(hi > lo, (hi - lo) / 255.0, 1.0)
        self._sq = self.sq8_roundtrip(self.V)
        self._packed = {n: pack(self.V, bits_of(n)) for n in names if is_binary(n)}
        self.identity = {'backend': 'numpy_exact_TEST_ONLY'}

    def sq8_roundtrip(self, X):
        codes = np.clip(np.rint((np.asarray(X, np.float32) - self._lo) / self._scale), 0, 255)
        return (codes * self._scale + self._lo).astype(np.float32)

    def search(self, name, Q, depth):
        Q = np.asarray(Q, dtype=np.float32)
        if name == 'f32':
            S = Q @ self.V.T; order = np.lexsort((np.broadcast_to(np.arange(S.shape[1]), S.shape), -S), axis=1)
        elif name == 'sq8':
            S = Q @ self._sq.T; order = np.lexsort((np.broadcast_to(np.arange(S.shape[1]), S.shape), -S), axis=1)
        else:
            y = pack(Q, bits_of(name))
            S = np.stack([hamming(self._packed[name], y[i]) for i in range(len(y))])
            order = np.lexsort((np.broadcast_to(np.arange(S.shape[1]), S.shape), S), axis=1)
        ids = order[:, :depth]
        return np.take_along_axis(S, ids, axis=1), ids

    def ntotal(self):
        return {n: int(self.V.shape[0]) for n in self.conditions}
