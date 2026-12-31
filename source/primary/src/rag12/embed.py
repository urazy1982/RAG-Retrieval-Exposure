"""Resumable, hash-checked embedding (GPU via sentence-transformers).

Shard format for query sets is identical to v2.1: {'q': (n,d), 'a': (n,64,d)}.
"""
from __future__ import annotations
import hashlib, json, os, re, time, zlib
from pathlib import Path
import numpy as np
from .core import make_text, BUDGET, _sha
from .data import save, read

QSHARD = 20
CSHARD = 2048


class BudgetExceeded(RuntimeError):
    pass


def text_sha(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode('utf-8')); h.update(b'\x00')
    return h.hexdigest()


class STEmbedder:
    """sentence-transformers wrapper; settings mirror v2.1 for BGE-M3."""

    def __init__(self, spec):
        import torch
        from sentence_transformers import SentenceTransformer
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU REQUIRED TO EMBED')
        self.spec = spec
        resolved = self._resolved(spec)
        if resolved.startswith('UNRESOLVED:'):
            raise RuntimeError('MODEL_REVISION_UNRESOLVED: cannot pin model weights')
        kw = {'device': 'cuda', 'trust_remote_code': bool(spec.get('trust_remote_code', False)),
              'revision': resolved}
        self.model = SentenceTransformer(spec['model'], **kw)
        self.model.max_seq_length = int(spec.get('max_seq_length', 512))
        self.dim = int(self.model.get_sentence_embedding_dimension())
        prompts = getattr(self.model, 'prompts', {}) or {}
        self.query_prompt_name = spec.get('query_prompt_name') if spec.get('query_prompt_name') in prompts else None
        self.query_prefix = '' if self.query_prompt_name else (spec.get('query_prefix') or '')
        self.identity = {'model': spec['model'], 'requested_revision': spec.get('revision'),
                         'resolved_revision': resolved, 'dim': self.dim,
                         'max_seq_length': self.model.max_seq_length,
                         'query_prompt_name': self.query_prompt_name,
                         'query_prompt_text': prompts.get(self.query_prompt_name) if self.query_prompt_name else None,
                         'query_prefix': self.query_prefix, 'normalize': True,
                         'torch': torch.__version__, 'dtype': str(next(self.model.parameters()).dtype)}
        if self.identity['resolved_revision'].startswith('UNRESOLVED:'):
            raise RuntimeError('MODEL_REVISION_UNRESOLVED: cannot claim checkpoint reproducibility')

    @staticmethod
    def _resolved(spec):
        rev = spec.get('revision') or ''
        if re.fullmatch(r'[0-9a-f]{40}', rev):
            return rev            # already a commit: pinning needs no network lookup
        try:
            from huggingface_hub import HfApi
            return HfApi().model_info(spec['model'], revision=spec.get('revision') or 'main').sha
        except Exception as e:  # offline: record the failure, never guess
            return f'UNRESOLVED:{type(e).__name__}'

    def encode(self, texts, kind):
        out = []
        for t in range(0, len(texts), 128):
            batch = texts[t:t + 128]
            kw = dict(batch_size=16, normalize_embeddings=True, convert_to_numpy=True,
                      show_progress_bar=False)
            if kind == 'query' and self.query_prompt_name:
                kw['prompt_name'] = self.query_prompt_name
            elif kind == 'query' and self.query_prefix:
                batch = [self.query_prefix + x for x in batch]
            out.append(np.asarray(self.model.encode(batch, **kw), dtype=np.float32))
        z = np.concatenate(out, axis=0) if out else np.zeros((0, self.dim), np.float32)
        if not np.isfinite(z).all():
            raise RuntimeError('NONFINITE EMBEDDING')
        return z

    def close(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


class HashEmbedder:
    """Deterministic CPU embedder for tests ONLY (character n-gram hashing)."""

    def __init__(self, spec, dim=64):
        self.spec = spec; self.dim = int(spec.get('dim', dim))
        self.identity = {'model': 'HASH_TEST_ONLY', 'dim': self.dim, 'normalize': True}

    def encode(self, texts, kind):
        z = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            s = (('Q:' if kind == 'query' else '') + t).lower()
            for j in range(len(s) - 2):
                h = zlib.crc32(s[j:j + 3].encode())
                z[i, h % self.dim] += 1.0 if (h >> 13) & 1 else -1.0
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        return z

    def close(self):
        pass


def make_embedder(spec):
    return HashEmbedder(spec) if spec.get('model') == 'HASH_TEST_ONLY' else STEmbedder(spec)


def _write_npz(p, meta_p, arrays, meta):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    save(meta_p, {**meta, 'sha256': _sha(p)})


def _ok(p, meta_p, expect):
    if not p.exists() and not meta_p.exists():
        return False
    # A process can stop after atomic payload rename but before manifest commit.
    # The uncommitted payload is never trusted: discard it and rebuild from
    # verified upstream inputs. A manifest without its payload remains fatal.
    if p.exists() and not meta_p.exists():
        p.unlink()
        return False
    if meta_p.exists() and not p.exists():
        raise RuntimeError(f'SHARD MANIFEST WITHOUT PAYLOAD {p}')
    m = read(meta_p)
    for k, v in expect.items():
        if m.get(k) != v:
            raise RuntimeError(f'SHARD IDENTITY MISMATCH {p}: {k}')
    if m['sha256'] != _sha(p):
        raise RuntimeError(f'SHARD CONTENT HASH MISMATCH {p}')
    return True


def embed_corpus(emb, texts, out_dir, budget, log=print):
    out_dir = Path(out_dir); final = out_dir / 'corpus.npy'
    if final.exists() and (out_dir / 'corpus.json').exists():
        m = read(out_dir / 'corpus.json')
        if (m['sha256'] == _sha(final) and m['texts_sha256'] == text_sha(texts)
                and m.get('identity') == emb.identity):
            return np.load(final, mmap_mode='r')
        raise RuntimeError('CORPUS EMBEDDING IDENTITY MISMATCH')
    parts = []
    for i in range(0, len(texts), CSHARD):
        chunk = texts[i:i + CSHARD]
        p, mp = out_dir / 'corpus_shards' / f'{i:07d}.npz', out_dir / 'corpus_shards' / f'{i:07d}.json'
        exp = {'index': i, 'n': len(chunk), 'texts_sha256': text_sha(chunk),
               'embedding_identity': emb.identity}
        if not _ok(p, mp, exp):
            budget.check('embed_corpus')
            t0 = time.time(); v = emb.encode(chunk, 'passage')
            _write_npz(p, mp, {'v': v}, exp)
            log(f'CORPUS_SHARD {i + len(chunk)}/{len(texts)} {len(chunk) / max(time.time() - t0, 1e-9):.1f} txt/s')
        with np.load(p) as z:
            parts.append(z['v'])
    V = np.concatenate(parts).astype(np.float32)
    np.save(final, V)
    save(out_dir / 'corpus.json', {'sha256': _sha(final), 'texts_sha256': text_sha(texts),
                                   'shape': list(V.shape), 'identity': emb.identity})
    return np.load(final, mmap_mode='r')


def queryset_texts(qs):
    texts_q = [x['question'] for x in qs]
    texts_a = [make_text(q, j) for q in qs for j in range(BUDGET)]
    return texts_q, texts_a


def embed_queryset(emb, queries, out_dir, budget, log=print):
    """Shards of 20 queries: {'q': (n,d), 'a': (n,64,d)} - v2.1 layout."""
    out_dir = Path(out_dir)
    paths = []
    for i in range(0, len(queries), QSHARD):
        qs = queries[i:i + QSHARD]
        tq, ta = queryset_texts(qs)
        p, mp = out_dir / f'{i:05d}.npz', out_dir / f'{i:05d}.json'
        exp = {'index': i, 'n': len(qs), 'texts_sha256': text_sha(tq + ta),
               'qids': [x['qid'] for x in qs], 'embedding_identity': emb.identity}
        if not _ok(p, mp, exp):
            budget.check('embed_queryset')
            t0 = time.time()
            q = emb.encode(tq, 'query'); a = emb.encode(ta, 'passage')
            a = a.reshape(len(qs), BUDGET, -1)
            _write_npz(p, mp, {'q': q, 'a': a}, exp)
            log(f'QUERY_SHARD {i + len(qs)}/{len(queries)} '
                f'{(len(tq) + len(ta)) / max(time.time() - t0, 1e-9):.1f} txt/s')
        paths.append((i, p))
    return paths


def verify_reembedding(emb, texts, ref_vectors, min_cos=0.999):
    """G0c: re-embedding a sample must reproduce stored vectors."""
    z = emb.encode(list(texts), 'passage')
    cos = np.sum(z * np.asarray(ref_vectors, np.float32), axis=1)
    return {'n': int(len(cos)), 'min_cosine': float(cos.min()), 'mean_cosine': float(cos.mean()),
            'pass': bool(cos.min() >= min_cos)}
