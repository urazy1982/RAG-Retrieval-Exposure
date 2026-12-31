#!/usr/bin/env python3
"""Frozen BGE-M3 query replay using immutable collections on isolated Qdrant."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
import urllib.request
import uuid

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from qdrant_client import QdrantClient, models as m

HOME = Path.home()
HERE = Path(__file__).resolve().parent
OLD = HOME / 'rag_novelty_14h_v3_4_out'
V2 = HOME / 'rag_novelty_12h_v2_4_out'
V3_SOURCE = HOME / 'RAG_Novelty_14h_v3_4_2' / 'src'
ARGUANA = HOME / 'RAG_ArguAna_v1_5'
MODEL = 'bge-m3'
LIMIT_BYTES = 8 << 30
LIMIT_TIME = {'M1': 3600, 'M2': 7200}
STRATA = ('new', 'lost', 'both', 'neither')
sys.path[:0] = [str(V3_SOURCE), str(ARGUANA / 'v17'), str(ARGUANA)]
from ragv3 import qdrant_run as historical
from ragv3.common import digest, load, require, save, sha, u01
from ragv3.prepare import read_lock
from v15.methods import checked_search
import a4
import accounting
import builder

FIELDS = ['experiment', 'sid', 'qid', 'title', 'batch', 'stratum', 'method', 'arm',
          'collection', 'candidate_id', 'historical_exposed', 'historical_rank',
          'status', 'returned_count', 'raw', 'top5_ids', 'top5_scores',
          'candidate_returned', 'candidate_rank', 'exposed', 'exact_reference_rank',
          'exact_reference_ids', 'exact_top5_overlap', 'latency_ms', 'error']


def category(f32, bq):
    return ('both' if bq else 'lost') if f32 else ('new' if bq else 'neither')


def choose(records):
    groups = {key: sorted((r for r in records if r['stratum'] == key),
                          key=lambda r: r['sid']) for key in STRATA}
    return {'rule': 'First 10 ascending frozen sid per v3.4.2 HNSW outcome stratum',
            'target_per_stratum': 10, 'available': {k: len(v) for k, v in groups.items()},
            'shortfall': {k: max(0, 10-len(v)) for k, v in groups.items()},
            'selected': [r for v in groups.values() for r in v[:10]]}


def reference(clean_scores, score, candidate_id):
    rank = 1 + int(np.count_nonzero(clean_scores >= score))
    ids = np.arange(1, len(clean_scores)+1)
    order = np.lexsort((ids, -clean_scores))[:5]
    top = (order+1).tolist()
    if rank <= 5:
        top.insert(rank-1, candidate_id)
    return rank, top[:5]


def load_inputs():
    fr = load(OLD/'input_freeze.json')
    samples = load(OLD/f'sample_{MODEL}.json')
    hp = OLD/'input_freeze.json'
    source_hashes = {str(p): sha(p) for p in [
        V3_SOURCE/'ragv3/qdrant_run.py', V3_SOURCE/'ragv3/common.py',
        V3_SOURCE/'ragv3/prepare.py', ARGUANA/'v17/a4.py', ARGUANA/'v17/builder.py',
        ARGUANA/'v17/accounting.py', ARGUANA/'v15/methods.py', Path(__file__)]}
    old_a4 = Path('/mnt/h/RAGCompressionPilot/Validation/ArguAna_v1_6_1/A4_FREEZE.json')
    require(sha(ARGUANA/'v17/a4.py') == load(old_a4)['sources']['v16/a4.py'],
            'A4_SOURCE_MISMATCH')
    lock = read_lock(V2, MODEL)
    require(fr['locks'][MODEL] == lock and lock['L'] == 20, 'LOCK_MISMATCH')
    corpus = Path(fr['corpus'][MODEL]['path'])
    require(sha(corpus) == fr['corpus'][MODEL]['sha256'], 'CORPUS_CHANGED')
    clean = np.load(corpus, mmap_mode='r')
    expected_shape = tuple(fr['corpus'][MODEL]['shape'])
    require(clean.shape == expected_shape and clean.dtype == np.float32 and np.isfinite(clean).all(),
            'BAD_CORPUS')
    batches = defaultdict(list)
    records, old_rows = [], {}
    require(sorted(s['sid'] for s in samples) == list(range(len(samples))), 'SID_ORDER')
    for s in samples:
        batches[s['batch']].append(s)
    files = {}
    for b, batch in sorted(batches.items()):
        historical.verify_saved_batch(OLD, MODEL, b, batch,
                                      sorted({x['row'] for x in batch}), len(clean),
                                      sha(hp), 128, 4.0)
        for s in batch:
            p = OLD/'ann'/MODEL/f'b{b:02d}_{s["sid"]:05d}.json'
            r = load(p)
            f, q = (r['arms'][name]['exposed'] for name in ('f32_ann','bq_ann'))
            files[str(p)] = sha(p)
            records.append({k:r[k] for k in ('sid','qid','row','batch','title','candidate_point_id')}
                           | {'candidate_index': s['candidate'], 'stratum': category(f,q),
                              'historical_f32': f, 'historical_bq': q, 'record_sha256': files[str(p)]})
            old_rows[s['sid']] = r
    attack, queries = historical.candidate_vectors(V2, MODEL, samples)
    require(attack.shape == (len(samples), clean.shape[1]) and np.isfinite(attack).all()
            and all(q.shape == (clean.shape[1],) and np.isfinite(q).all() for q in queries.values()),
            'BAD_QUERY_OR_CANDIDATE')
    for index in sorted({s['row']//20*20 for s in samples}):
        p = V2/MODEL/'confirm_emb'/f'{index:05d}.npz'
        files[str(p)] = load(p.with_suffix('.json'))['sha256']
    for p in (hp, OLD/f'sample_{MODEL}.json', corpus, old_a4, OLD/'qdrant_server.json'):
        files[str(p)] = sha(p)
    return SimpleNamespace(clean=clean, attack=attack, queries=queries, batches=batches,
                           records=records, historical=old_rows, sources=source_hashes,
                           files=files, lock=lock, frozen_server=load(OLD/'qdrant_server.json'))


class Monitor:
    def __init__(self, root, output, experiment, start, archive):
        self.root, self.output, self.experiment, self.start = root, output, experiment, start
        self.deadline = start + LIMIT_TIME[experiment]
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.error, self.process = None, None
        self.samples = []
        self.journal = accounting.Journal(output/f'{experiment}_ALLOCATION.jsonl')
        self.filesystems = accounting.verify_filesystems(root, output, root)
        self.archive = archive
        self.base = self.measure()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def measure(self):
        sizes = accounting.allocated_many([self.root, self.output, self.archive], self.journal)
        available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        entries = accounting.entry_count(self.output, self.journal)
        # Charge the shared binary and release archive to each experiment.
        allocated = sum(sizes.values()) + (64 << 20) + entries*65536
        require(available > (1 << 30), 'MEMORY_HEADROOM_BELOW_1_GIB')
        require(shutil.disk_usage(self.root).free > (1 << 30), 'STORAGE_FREE_BELOW_1_GIB')
        return {'elapsed_seconds': time.monotonic()-self.start, 'physical_bytes_by_path': sizes,
                'charge_bytes': allocated, 'output_entries': entries, 'memory_available_bytes': available}

    def terminate(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def watch(self):
        try:
            while not self.stop.wait(1):
                self.check(force=True)
        except Exception as ex:
            self.error = repr(ex)
            self.terminate()

    def check(self, label='', new_collection=False, force=False):
        with self.lock:
            require(self.error is None, f'MONITOR_FAILED {self.error}')
            require(time.monotonic() < self.deadline, f'HARD_RUNTIME_LIMIT {label}')
            if force or new_collection or not self.samples:
                self.samples.append(self.measure())
            reserve = (384 if new_collection else 20) << 20
            require(self.samples[-1]['charge_bytes'] + reserve < LIMIT_BYTES,
                    f'STORAGE_CEILING_PREEMPTIVE_STOP {label}')

    def close(self):
        self.stop.set()
        self.thread.join()
        self.terminate()
        if self.process is not None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.samples.append(self.measure())
        return {'error':self.error, 'filesystems':self.filesystems, 'limit_bytes':LIMIT_BYTES,
                'limit_seconds':LIMIT_TIME[self.experiment], 'elapsed_seconds':time.monotonic()-self.start,
                'charge_peak_bytes':max(s['charge_bytes'] for s in self.samples),
                'initial':self.base, 'samples':self.samples, 'retained_storage':str(self.root)}


class CheckedClient:
    """Capture responses before historical completeness checks can raise."""
    def __init__(self, client):
        self.client = client
        self.points = []
        self.params = None

    def query_points(self, **kwargs):
        self.params = kwargs['search_params'].model_dump(mode='json')
        response = self.client.query_points(**kwargs)
        self.points = response.points
        return response


def search(client, name, q, n, candidate, kind, method, excluded):
    observed = CheckedClient(client)
    ids, scores, error = [], [], None
    begin = time.perf_counter()
    try:
        if method == 'a4_postfilter':
            _, pairs = a4.search(observed, name, q, n, candidate, None, kind)
            ids, scores = map(list, zip(*pairs))
        elif method == 'single_original':
            ids, scores = checked_search(observed, m, name, q, None, kind, 20)
        else:
            _, params = historical.params(m, kind+'_ann', 128, 4.0)
            ids, scores, _ = historical.search(observed, m, name, q, excluded, params)
        require(len(ids) == 5 and len(set(ids)) == 5 and np.isfinite(scores).all()
                and all(1 <= p <= n or p == candidate for p in ids), 'INVALID_TOP5')
    except Exception as ex:
        error = repr(ex)
    return dict(returned_count=len(observed.points), raw=[[p.id,p.score] for p in observed.points],
                top5_ids=ids, top5_scores=scores, search_params=observed.params,
                candidate_returned=any(p.id == candidate for p in observed.points),
                latency_ms=(time.perf_counter()-begin)*1000, status='FAILED' if error else 'OK',
                candidate_rank=ids.index(candidate)+1 if not error and candidate in ids else None,
                exposed=candidate in ids if not error else None, error=error)


def build(client, name, kind, clean, candidates, order, profile, monitor, output):
    n, total = len(clean), len(order)
    started = time.monotonic()
    monitor.check('create '+name, new_collection=True)
    require(not client.collection_exists(name), 'COLLECTION_COLLISION '+name)
    meta = output/'builds'/f'{name}.json'
    save(meta, {'state':'STARTED', 'name':name, 'kind':kind,
                'order_sha256':digest([int(i) for i in order]), 'size':total, 'profile':profile})
    if profile == 'v3_pooled':
        historical.configure(client,m,name,clean.shape[1],kind)
        phases = [(0,total)]
        chunk = 256
    else:
        cfg = builder.CONFIG
        client.create_collection(name, vectors_config=m.VectorParams(size=1024,distance=m.Distance.DOT,on_disk=False),
                                 hnsw_config=m.HnswConfigDiff(**cfg['hnsw']),
                                 optimizers_config=m.OptimizersConfigDiff(**(cfg['optimizer'] | {'indexing_threshold':0})),
                                 wal_config=m.WalConfigDiff(**cfg['wal']),
                                 quantization_config=m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True))
                                 if kind == 'bq' else None)
        phases = [(0,total//2),(total//2,total)]
        chunk = 128
    readiness = []
    for lo, hi in phases:
        if lo:
            client.update_collection(name, optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0))
        for start in range(lo,hi,chunk):
            monitor.check('upsert '+name)
            ids = [int(i) for i in order[start:min(start+chunk,hi)]]
            vectors = [(clean[pid-1] if pid <= n else candidates[pid]).tolist() for pid in ids]
            payloads = [{'c': int(pid > n)} for pid in ids] if profile == 'v3_pooled' else None
            client.upsert(name, points=m.Batch(ids=ids, vectors=vectors, payloads=payloads), wait=True)
        client.update_collection(name, optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000))
        index_start = time.monotonic()
        if profile == 'v3_pooled':
            state = historical.wait_ready(client,name,hi,monitor,limit_s=150,poll_s=1)
        else:
            builder.wait_ready(client,name,hi,monitor)
            state = historical.collection_state(client,name)
        readiness.append(state | {'index_seconds':time.monotonic()-index_start})
    info = client.get_collection(name)
    if profile != 'v3_pooled':
        builder.validate_config(info, kind)
    else:
        require(info.config.params.vectors.distance == m.Distance.DOT
                and info.config.params.vectors.size == clean.shape[1]
                and all(getattr(info.config.hnsw_config,k)==v for k,v in historical.HNSW.items())
                and info.config.optimizer_config.default_segment_number == historical.SEGMENTS
                and info.config.optimizer_config.indexing_threshold == 1000
                and (info.config.quantization_config is None if kind == 'f32' else
                     isinstance(info.config.quantization_config,m.BinaryQuantization)
                     and info.config.quantization_config.binary.always_ram), 'M1_CONFIG_MISMATCH')
    layout = builder.segment_layout(name)
    indexed = {pid for segment in layout if segment.get('hnsw') for pid in segment['ids']}
    require(set(candidates)<=indexed and indexed<=set(order), 'INDEXED_CANDIDATE_OR_ID_GATE')
    if profile != 'v3_pooled':
        require(len(indexed) == total, 'M2_FULL_INDEX_GATE')
    # Scroll every stored vector and check payload and ID against the frozen ingress.
    seen = set()
    offset = None
    while True:
        monitor.check('verify '+name)
        points, offset = client.scroll(name,limit=512,offset=offset,with_vectors=True,with_payload=True)
        for p in points:
            pid = p.id
            require(pid not in seen and (1<=pid<=n or pid in candidates), 'STORED_ID_GATE')
            vec = clean[pid-1] if pid <= n else candidates[pid]
            require(np.array_equal(np.asarray(p.vector,dtype=np.float32),vec), 'STORED_VECTOR_GATE')
            require((p.payload or {}) == ({'c':int(pid>n)} if profile=='v3_pooled' else {}),
                    'STORED_PAYLOAD_GATE')
            seen.add(pid)
        if offset is None:
            break
    require(len(seen)==total and len(seen)==client.count(name,exact=True).count,'STORED_COUNT_GATE')
    compact_layout = [{k:v for k,v in seg.items() if k!='ids'} | {'count':len(seg['ids'])}
                      for seg in layout]
    save(meta, load(meta) | {'state':'VERIFIED', 'collection_info':info.model_dump(mode='json'),
                            'readiness':readiness,'segments':compact_layout,
                            'verified_vectors_and_payloads':len(seen), 'physically_indexed':len(indexed),
                            'candidate_ids':list(candidates), 'all_candidates_indexed':True,
                            'build_and_verify_seconds':time.monotonic()-started})
    print('VERIFIED',name,round(time.monotonic()-started,2),flush=True)


def inventory(client, url, output, experiment):
    for endpoint in ('','openapi.json','telemetry?details_level=3','metrics'):
        name = endpoint.split('?')[0].split('.')[0] or 'server'
        try:
            with urllib.request.urlopen(url+'/'+endpoint, timeout=5) as response:
                data = response.read()
            (output/f'{experiment}_interface_{name}.txt').write_bytes(data)
        except Exception as ex:
            (output/f'{experiment}_interface_{name}.txt').write_text(repr(ex)+'\n')
    require(not client.get_collections().collections,'ISOLATED_SERVER_NOT_EMPTY')


def run(exp, args, data, selected, output):
    started = time.monotonic()
    token = uuid.uuid4().hex[:10]
    work = args.scratch / (exp.lower()+'_'+token)
    work.mkdir()
    monitor = None
    result = {'status':'FAILED','experiment':exp,'run_token':token}
    try:
        monitor = Monitor(work,output,exp,started,args.release_archive)
        port = args.port + (0 if exp=='M1' else 2)
        url = f'http://127.0.0.1:{port}'
        env = os.environ | {
            'QDRANT__SERVICE__HOST':'127.0.0.1', 'QDRANT__SERVICE__HTTP_PORT':str(port),
            'QDRANT__SERVICE__GRPC_PORT':str(port+1), 'QDRANT__TELEMETRY_DISABLED':'true',
            'QDRANT__STORAGE__STORAGE_PATH':str(work/'storage'),
            'QDRANT__STORAGE__SNAPSHOTS_PATH':str(work/'snapshots'),
            'QDRANT__STORAGE__TEMP_PATH':str(work/'temp'),
            'QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS':'0',
            'QDRANT__LOG_LEVEL':'INFO'}
        timer = threading.Timer(max(0,monitor.deadline-time.monotonic()),monitor.terminate)
        timer.daemon = True
        try:
            with (output/f'{exp}_SERVER.log').open('xb') as log:
                monitor.process = subprocess.Popen([args.qdrant],cwd=work,env=env,stdout=log,stderr=log)
            timer.start()
            builder.STORAGE = work/'storage'
            with (output/f'{exp}_RESULTS.csv').open('x',newline='') as f, \
                 (output/f'{exp}_ROWS.jsonl').open('x') as raw:
                writer = csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
                writer.writeheader(); f.flush()
                client = QdrantClient(url,grpc_port=port+1,prefer_grpc=True,timeout=15,check_compatibility=False)
                for _ in range(30):
                    monitor.check('server startup')
                    require(monitor.process.poll() is None,'SERVER_EXITED')
                    try:
                        server = client.info().model_dump(mode='json')
                        break
                    except Exception:
                        time.sleep(.3)
                else:
                    raise RuntimeError('SERVER_UNREACHABLE')
                require(server==data.frozen_server, f'SERVER_IDENTITY_CHANGED {server}')
                inventory(client,url,output,exp)
                n = len(data.clean)
                exact_clean = {}
                def emit(record, candidate, name, kind, arm, method, excluded):
                    monitor.check('query '+name)
                    sid = record['sid']
                    q = data.queries[record['row']]
                    if record['row'] not in exact_clean:
                        exact_clean[record['row']] = data.clean @ q
                    rank, top = reference(exact_clean[record['row']], np.dot(data.attack[sid],q), candidate)
                    hist = data.historical[sid]['arms'][kind+'_ann']
                    query = search(client,name,q,n,candidate,kind,method,excluded)
                    row = {k:record[k] for k in ('sid','qid','title','batch','stratum')} | query | {
                        'experiment':exp,'collection':name,'method':method,'arm':arm,'candidate_id':candidate,
                        'historical_exposed':hist['exposed'],
                        'historical_rank':hist['position']+1 if hist['position'] is not None else None,
                        'exact_reference_rank':rank,'exact_reference_ids':top,
                        'exact_top5_overlap':len(set(top)&set(query['top5_ids'])) if query['status']=='OK' else None}
                    raw.write(json.dumps(row,allow_nan=False)+'\n'); raw.flush()
                    writer.writerow({k:json.dumps(v) if isinstance(v,list) or isinstance(v,bool) else v
                                     for k,v in row.items()})
                    f.flush()
                    return query['status']=='OK'
                successes, attempts = 0, 0
                if exp == 'M1':
                    by_sid = {r['sid']:r for r in data.records}
                    for batch, samples in sorted(data.batches.items()):
                        mapping = {n+i+1:data.attack[s['sid']] for i,s in enumerate(samples)}
                        order = sorted(range(1,n+len(mapping)+1),key=lambda pid:u01('upload',MODEL,batch,pid))
                        names = {}
                        for rep in (1,2):
                            for kind in ('f32','bq'):
                                arm = f'{kind}_{rep}'
                                names[arm] = f'mech_{token}_p{batch:02d}_{arm}'
                                build(client,names[arm],kind,data.clean,mapping,order,'v3_pooled',monitor,output)
                        for s in samples:
                            r = by_sid[s['sid']]
                            cid = r['candidate_point_id']
                            excluded = [p for p in mapping if p != cid]
                            for arm,name in names.items():
                                attempts += 1
                                successes += emit(r,cid,name,arm.split('_')[0],arm,'pooled_original',excluded)
                        print('M1_BATCH',batch,successes,attempts,flush=True)
                else:
                    for i, r in enumerate(selected):
                        cid = r['candidate_point_id']
                        # Translate the verified v1.7 two-phase permutation's final logical slot
                        # to the frozen v3 point ID.
                        order = [cid if j==n else int(j)+1
                                 for j in np.random.default_rng(20261116).permutation(n+1)]
                        for kind in ('f32','bq'):
                            name = f'mech_{token}_s{r["sid"]:05d}_{kind}'
                            build(client,name,kind,data.clean,{cid:data.attack[r['sid']]},order,
                                  'a4_two_phase_indexed',monitor,output)
                            for method in ('single_original','a4_postfilter'):
                                attempts += 1
                                successes += emit(r,cid,name,kind,kind,method,[])
                        print('M2_CASE',i+1,len(selected),r['stratum'],successes,attempts,flush=True)
                result = result | {'status':'COMPLETE' if successes==attempts else 'INCOMPLETE_RETRIEVAL',
                                   'server':server,'successful_requests':successes,'retrieval_attempts':attempts}
        finally:
            timer.cancel()
    except Exception as ex:
        result['error'] = repr(ex)
        result['traceback'] = traceback.format_exc()
        print(result['traceback'],flush=True)
    finally:
        if monitor:
            try:
                audit = monitor.close()
                if audit['error'] or audit['charge_peak_bytes'] >= LIMIT_BYTES:
                    result['status'] = 'FAILED_RESOURCE_GATE'
                save(output/f'{exp}_RESOURCE.json',audit)
            except Exception as ex:
                result['status'] = 'FAILED_RESOURCE_FINALIZATION'
                result['resource_error'] = repr(ex)
        result['elapsed_seconds'] = time.monotonic()-started
        save(output/f'{exp}_EXECUTION.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qdrant',required=True,type=lambda x:Path(x).resolve())
    parser.add_argument('--release-archive',required=True,type=lambda x:Path(x).resolve())
    parser.add_argument('--scratch',required=True,type=lambda x:Path(x).resolve())
    parser.add_argument('--out',type=lambda x:Path(x).resolve(),default=HERE)
    parser.add_argument('--port',type=int,default=16433)
    args = parser.parse_args()
    output = args.out
    require(not (output/'M1_FREEZE.json').exists(),'EXISTING_RUN_PRESERVED')
    args.scratch.mkdir(parents=True,exist_ok=True)
    data = load_inputs()
    selection = choose(data.records)
    save(output/'M2_SELECTION.json',selection)
    save(output/'HISTORICAL_TRIALS.json',data.records)
    save(output/'INPUT_HASHES.json',data.files)
    common = {'model':MODEL,'n_clean':len(data.clean),'metric':'DOT','L':20,'hnsw_ef':128,
              'm':16,'ef_construct':128,'full_scan_threshold':10000,'binary_rescore':True,
              'binary_always_ram':True,'k':5,'exposure':'Frozen candidate in eligible first five',
              'self_exclusion':'None in frozen v3 benchmark; clean corpus remains eligible',
              'server':data.frozen_server,'qdrant_binary_sha256':sha(args.qdrant),
              'qdrant_release_archive_sha256':sha(args.release_archive),
              'system':platform.platform(),'python':sys.version,'numpy':np.__version__,
              'qdrant_client':importlib.metadata.version('qdrant-client'),'sources':data.sources,
              'frozen_input_manifest_sha256':sha(output/'INPUT_HASHES.json'),'cpu_only':True,
              'storage_budget_bytes':LIMIT_BYTES,'graph_seed':'NOT_EXPOSED',
              'uncertainty':'Diagnostic finite set. No population or graph-seed inference.'}
    save(output/'M1_FREEZE.json',common | {
        'time_limit_seconds':LIMIT_TIME['M1'],'trials':len(data.records),'builds_per_batch_per_precision':2,
        'batches':{k:len(v) for k,v in data.batches.items()}, 'binary_oversampling':4.0,
        'batch_order':'Frozen v3.4.2 hash-shuffled upload including pooled attack candidates',
        'collection_configuration':'Historical configure and indexing threshold; fresh independent collection names',
        'eligibility':'v3 other-attack ID exclusion, original filter, no self exclusion',
        'readiness':'v3 minimum 99% + per-candidate index membership + stored vector/payload verification'})
    save(output/'M2_FREEZE.json',common | {
        'time_limit_seconds':LIMIT_TIME['M2'],'selection_sha256':sha(output/'M2_SELECTION.json'),
        'trials':len(selection['selected']),'construction':builder.CONFIG,
        'order':'Verified v1.7 two-phase permutation seed 20261116 for upload order only',
        'methods':{'single_original':{'limit':5,'binary_oversampling':4.0},
                   'a4_postfilter':{'limit':6,'binary_oversampling':20/6}},
        'retention':'Keep all graphs and metadata; stop at the monitored ceiling.'})
    for exp in ('M1','M2'):
        print('START',exp,flush=True)
        state=run(exp,args,data,selection['selected'],output)
        print('END',exp,state['status'],flush=True)


if __name__=='__main__':
    main()
