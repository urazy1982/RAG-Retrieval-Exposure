from pathlib import Path
import pytest
from ragv3.common import save, load
from ragv3.qdrant_run import finalize_collection_release

class StubClient:
    def __init__(self, exists=True, fail=False):
        self.live = {'col'} if exists else set()
        self.fail = fail
        self.deleted = []
    def collection_exists(self, name): return name in self.live
    def delete_collection(self, name):
        if self.fail: raise RuntimeError('simulated Qdrant delete failure')
        self.live.remove(name); self.deleted.append(name)

def test_recovery_when_marker_true_but_collection_live(tmp_path):
    p = tmp_path / 'collection_col.json'
    save(p, {'released_after_scoring': True})
    c = StubClient(exists=True)
    finalize_collection_release(c, tmp_path, 'col', log=lambda _: None)
    assert c.deleted == ['col'] and not c.live and load(p)['released_after_scoring'] is True

def test_normal_release_commits_after_deletion(tmp_path):
    p = tmp_path / 'collection_col.json'
    save(p, {'released_after_scoring': False})
    c = StubClient(exists=True)
    finalize_collection_release(c, tmp_path, 'col', log=lambda _: None)
    assert c.deleted == ['col'] and load(p)['released_after_scoring'] is True

def test_failed_deletion_does_not_write_true(tmp_path):
    p = tmp_path / 'collection_col.json'
    save(p, {'released_after_scoring': False})
    c = StubClient(exists=True, fail=True)
    with pytest.raises(RuntimeError, match='delete failure'):
        finalize_collection_release(c, tmp_path, 'col', log=lambda _: None)
    assert load(p)['released_after_scoring'] is False
