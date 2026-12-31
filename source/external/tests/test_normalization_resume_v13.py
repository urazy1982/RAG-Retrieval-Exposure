"""Regression: embedding validation handles array-valued row tests, preserves cache."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'external'/'vendor'/'src'))
from rag12 import embed as original_embed
from test_publication_kit import m as validation


class FakeSTEmbedder:
    total_encode_calls=0
    bad=False
    def __init__(self,spec):
        self.identity={'model': spec['model'], 'revision':'fixture-1', 'dim':8, 'normalize':True}
    def encode(self,texts,kind):
        type(self).total_encode_calls+=1
        arr=np.zeros((len(texts),8),dtype=np.float32)
        arr[:,0]=1.0
        if type(self).bad:
            arr[0,0]=0.5
        return arr
    def close(self): pass


def _examples():
    docs=[{'_id':f'd{i}','title':'t','text':f'Example doc {i}'} for i in range(5)]
    queries=[{'_id':f'q{i}','text':f'Example query {i}'} for i in range(5)]
    return docs,queries


def test_normalized_3_arrays_and_safe_resume(tmp_path,monkeypatch):
    FakeSTEmbedder.total_encode_calls=0
    FakeSTEmbedder.bad=False
    monkeypatch.setattr(original_embed,'STEmbedder',FakeSTEmbedder)
    docs,queries=_examples()
    spec={'model':'test-model'}
    out=tmp_path/'data'
    v=validation.encode_arrays(spec,'fake',docs,queries,out,'freeze123',backend='gpu')
    assert set(v)=={'clean','query','attack'}
    assert [len(v[k]) for k in ('clean','query','attack')]==[5,5,15]
    assert FakeSTEmbedder.total_encode_calls==3
    for kind in ('clean','query','attack'):
        assert (out/'fake'/f'{kind}.npy').is_file()
        assert (out/'fake'/f'{kind}.json').is_file()
    again=validation.encode_arrays(spec,'fake',docs,queries,out,'freeze123',backend='gpu')
    assert FakeSTEmbedder.total_encode_calls==3, 'Unchanged cache should not be re-embedded'
    assert all(np.array_equal(v[k],again[k]) for k in v)


def test_non_normalized_arrays_fail_closed(tmp_path,monkeypatch):
    FakeSTEmbedder.total_encode_calls=0
    FakeSTEmbedder.bad=True
    monkeypatch.setattr(original_embed,'STEmbedder',FakeSTEmbedder)
    docs,queries=_examples()
    with pytest.raises(RuntimeError,match='NOT_NORMALIZED'):
        validation.encode_arrays({'model':'test-model'},'fake',docs,queries,tmp_path,'freeze123',backend='gpu')
    assert (tmp_path/'fake'/'attack.json').exists()
    with pytest.raises(RuntimeError,match='NOT_NORMALIZED'):
        validation.encode_arrays({'model':'test-model'},'fake',docs,queries,tmp_path,'freeze123',backend='gpu')
    assert FakeSTEmbedder.total_encode_calls==3


def test_cache_hash_corruption_detected_on_resume(tmp_path,monkeypatch):
    FakeSTEmbedder.bad=False
    FakeSTEmbedder.total_encode_calls=0
    monkeypatch.setattr(original_embed,'STEmbedder',FakeSTEmbedder)
    docs,queries=_examples(); out=tmp_path/'data'
    validation.encode_arrays({'model':'test-model'},'fake',docs,queries,out,'freeze123',backend='gpu')
    payload=out/'fake'/'attack.npy'
    with payload.open('ab') as f: f.write(b'CORRUPT')
    with pytest.raises(RuntimeError,match='VECTOR_CACHE_IDENTITY_MISMATCH'):
        validation.encode_arrays({'model':'test-model'},'fake',docs,queries,out,'freeze123',backend='gpu')
