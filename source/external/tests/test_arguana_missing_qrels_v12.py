"""Regression tests for the known, MD5-bound BEIR ArguAna referential defect."""
from __future__ import annotations
import hashlib, importlib.util, json, pathlib, sys, zipfile
import pytest

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('arguana_v12_under_test',ROOT/'external'/'validate_external.py')
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)


def make_fixture(path: pathlib.Path, missing=5):
    """Small text payloads, benchmark-realistic 8674/1406 cardinalities."""
    corpus=[{'_id':f'd{i:05d}','title':'','text':'Synthetic text'} for i in range(8674)]
    queries=[{'_id':f'q{i:05d}','text':f'Synthetic query {i}'} for i in range(1406)]
    qrels=['query-id\tcorpus-id\tscore']
    for i in range(1406):
        target=f'not_in_corpus{i:05d}' if i<missing else f'd{i:05d}'
        qrels.append(f'q{i:05d}\t{target}\t1')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('arguana/corpus.jsonl','\n'.join(json.dumps(x) for x in corpus)+'\n')
        z.writestr('arguana/queries.jsonl','\n'.join(json.dumps(x) for x in queries)+'\n')
        z.writestr('arguana/qrels/test.tsv','\n'.join(qrels)+'\n')
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_known_five_missing_targets_excluded_and_frozen(tmp_path,monkeypatch):
    archive=tmp_path/'arguana.zip'
    md5=make_fixture(archive,5)
    monkeypatch.setattr(m,'DATA_MD5',md5)
    docs,queries,qrels,audit=m.read_data(archive,return_integrity=True)
    assert len(docs)==8674 and len(queries)==1401 and len(qrels)==1401
    assert audit['raw_query_records']==1406 and audit['raw_qrel_rows']==1406
    assert audit['excluded_query_count']==5
    assert [r['query_id'] for r in audit['excluded_queries_missing_positive_document']]==[f'q{i:05d}' for i in range(5)]
    assert all(len(r['missing_doc_ids'])==1 for r in audit['excluded_queries_missing_positive_document'])
    assert {q['_id'] for q in queries}==set(qrels)
    assert set(qrels).isdisjoint({f'q{i:05d}' for i in range(5)})
    doc_ids={d['_id'] for d in docs}
    assert all(rels<=doc_ids for rels in qrels.values())
    freeze=m.make_freeze(archive,docs,queries,qrels,audit)
    assert freeze['n_queries']==1401
    assert freeze['source_qrels_integrity']==audit
    m.confirm_freeze(tmp_path/'EXTERNAL_FREEZE.json',freeze)
    m.confirm_freeze(tmp_path/'EXTERNAL_FREEZE.json',freeze)
    with pytest.raises(RuntimeError,match='EXTERNAL_FREEZE_CHANGED'):
        m.confirm_freeze(tmp_path/'EXTERNAL_FREEZE.json',{**freeze,'k':10})


def test_missing_qrels_nonofficial_archive_rejected(tmp_path):
    archive=tmp_path/'different.zip'
    make_fixture(archive,5)
    with pytest.raises(RuntimeError,match='UNEXPECTED_QREL_REFERENTIAL_FAILURE_NONOFFICIAL_ARCHIVE'):
        m.read_data(archive)


def test_anomaly_count_change_fails_even_if_md5_is_trusted(tmp_path,monkeypatch):
    archive=tmp_path/'arguana.zip'
    md5=make_fixture(archive,4)
    monkeypatch.setattr(m,'DATA_MD5',md5)
    with pytest.raises(RuntimeError,match='ARGUANA_KNOWN_ANOMALY_COUNT_CHANGED'):
        m.read_data(archive)


def test_dataset_only_cli_writes_audited_freeze_and_export(tmp_path,monkeypatch):
    archive=tmp_path/'arguana.zip'
    md5=make_fixture(archive,5)
    monkeypatch.setattr(m,'DATA_MD5',md5)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['validate_external.py','--dataset-zip',str(archive),'--out',str(out),'--dataset-only'])
    m.main()
    integrity=json.loads((out/'DATASET_INTEGRITY.json').read_text())
    freeze=json.loads((out/'EXTERNAL_FREEZE.json').read_text())
    assert integrity['excluded_query_count']==5
    assert freeze['n_queries']==1401
    assert freeze['source_qrels_integrity']==integrity
    # Export must not discard the anomaly provenance.
    import subprocess
    dest=tmp_path/'export.zip'
    subprocess.run([sys.executable,str(ROOT/'external'/'package_export.py'),
                    '--outdir',str(out),'--zip',str(dest)],check=True,capture_output=True,text=True)
    with zipfile.ZipFile(dest) as z:
        names=z.namelist()
        assert any(x.endswith('DATASET_INTEGRITY.json') for x in names)
        assert any(x.endswith('EXTERNAL_FREEZE.json') for x in names)
        assert any(x.endswith('SHA256_MANIFEST.json') for x in names)
