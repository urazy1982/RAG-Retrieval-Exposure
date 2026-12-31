import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
import hashlib,json,time,resource,platform
from pathlib import Path
import numpy as np
import faiss
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; RAW=OUT/'raw'
HOME=Path.home(); V2=HOME/'rag_novelty_12h_v2_4_out'; V3=HOME/'rag_novelty_14h_v3_4_out'; V1=HOME/'rag_matched_audit_pilot_v1'
BITS=[32,16,8,4,1]; SEEDS=[314159,271828]
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def load(p): return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)); tmp.replace(p)
def save(p,**kw):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**kw)
    tmp.replace(p)
def norm(x):
    return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-30),dtype=np.float32)
def quant(x,b):
    if b==32: code=x; y=x; size=x.nbytes
    elif b==16: code=x.astype(np.float16); y=code.astype(np.float32); size=code.nbytes
    elif b==1:
        code=np.packbits(x>=0,axis=1); y=np.unpackbits(code,axis=1,count=x.shape[1]).astype(np.float32)*2-1; size=code.nbytes
    else:
        lim=2**(b-1)-1; s=np.max(np.abs(x),axis=1,keepdims=True)/lim; s[s==0]=1
        z=np.clip(np.rint(x/s),-lim,lim).astype(np.int8)
        if b==4:
            u=(z+7).astype(np.uint8); code=u[:,::2]|(u[:,1::2]<<4)
            z=np.empty_like(z); z[:,::2]=(code&15).astype(np.int8)-7; z[:,1::2]=(code>>4).astype(np.int8)-7
        else: code=z
        y=z.astype(np.float32)*s; size=code.nbytes+s.nbytes
    return norm(y),size
def ordered(s,k=10):
    # stable sort of all rows, including ties on the top-k boundary
    i=np.argsort(-s,axis=1,kind='stable')[:,:k]
    return i,np.take_along_axis(s,i,axis=1)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def exact(d,q,refd,refq):
    ids=[]; scores=[]; ms=[]; rmse=[]; mae=[]
    with threadpool_limits(limits=4):
        _=q[:32]@d.T
        for j in range(0,len(q),32):
            x=q[j:j+32]; t=[]; 
            for _ in range(3):
                start=time.perf_counter(); s=x@d.T; i,v=ordered(s); t.append((time.perf_counter()-start)*1000/len(x))
            r=refq[j:j+32]@refd.T; delta=s-r
            ids.append(i); scores.append(v); ms.extend([t]*len(x)); rmse.extend(np.sqrt(np.mean(delta**2,axis=1))); mae.extend(np.mean(abs(delta),axis=1))
    return dict(ids=np.concatenate(ids),scores=np.concatenate(scores),latency_ms=np.array(ms),score_rmse=np.array(rmse),score_mae=np.array(mae))
def ann(d,q,seed):
    faiss.omp_set_num_threads(1)
    rng=np.random.default_rng(seed); order=rng.permutation(len(d))
    ix=faiss.IndexIVFFlat(faiss.IndexFlatIP(d.shape[1]),d.shape[1],64,faiss.METRIC_INNER_PRODUCT)
    ix.cp.seed=seed; ix.cp.niter=20; ix.nprobe=8
    start=time.perf_counter(); ix.train(d[order]); ix.add_with_ids(d[order],order.astype(np.int64)); build=time.perf_counter()-start
    size=faiss.serialize_index(ix).nbytes
    ids=[]; scores=[]; ms=[]; ix.search(q[:32],10)
    for j in range(0,len(q),32):
        x=q[j:j+32]; t=[]
        for _ in range(3):
            start=time.perf_counter(); v,i=ix.search(x,10); t.append((time.perf_counter()-start)*1000/len(x))
        # deterministic tie ordering within returned set
        o=np.lexsort((i,-v),axis=1); ids.append(np.take_along_axis(i,o,axis=1)); scores.append(np.take_along_axis(v,o,axis=1)); ms.extend([t]*len(x))
    return dict(ids=np.concatenate(ids),scores=np.concatenate(scores),latency_ms=np.array(ms),index_bytes=size,build_seconds=build)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    freeze=load(V3/'input_freeze.json'); f=load(V2/'confirm_freeze_A1.json'); rows=f['confirm']; docids=load(V1/'docids.json')
    assert sha(V1/'docids.json')==freeze['v1_docids_sha256']; assert sha(V2/'confirm_freeze_A1.json')==freeze['v2_freeze_sha256']
    assert len(rows)==2400 and len(set(r['qid'] for r in rows))==2400
    mapping={v:i for i,v in enumerate(docids)}
    metadata=[dict(qid=r['qid'],title=r['title'],gold_row=mapping[r['context_id']],context_id=r['context_id']) for r in rows]
    write(OUT/'queries.json',metadata); write(OUT/'docids.json',docids)
    manifest=dict(protocol_sha256=sha(ROOT/'PROTOCOL.md'),code_sha256=sha(ROOT/'run.py'),python=platform.python_version(),numpy=np.__version__,faiss=faiss.__version__,platform=platform.platform(),cpu_threads_exact=4,cpu_threads_ann=1,cuda_visible_devices='',inputs={},historical_freeze_sha256=sha(V3/'input_freeze.json'),query_freeze_sha256=sha(V2/'confirm_freeze_A1.json'),docids_sha256=sha(V1/'docids.json'))
    for model,info in freeze['corpus'].items():
        p=Path(info['path']); assert sha(p)==info['sha256']; d0=np.load(p,mmap_mode='r'); assert d0.dtype==np.float32 and list(d0.shape)==info['shape']
        qs=[]; shards=[]
        for j in range(0,len(rows),20):
            p=V2/model/'confirm_emb'/f'{j:05}.npz'; meta=load(p.with_suffix('.json')); h=sha(p); assert h==meta['sha256']; assert meta['qids']==[r['qid'] for r in rows[j:j+20]]
            with np.load(p) as z: q=z['q']; assert q.dtype==np.float32; qs.append(q)
            shards.append(dict(path=str(p),sha256=h))
        q0=np.concatenate(qs); assert q0.shape==(2400,1024); assert np.isfinite(d0).all() and np.isfinite(q0).all()
        manifest['inputs'][model]=dict(corpus=info,query_shards=shards)
        write(OUT/'manifest.json',manifest)
        refd=norm(d0); refq=norm(q0)
        for b in BITS:
            prefix=f'{model}_{b}'
            paths=[RAW/f'{prefix}_exact.npz']+[RAW/f'{prefix}_ann{r}.npz' for r in range(2)]
            if all(p.exists() for p in paths): continue
            d,bytesd=quant(d0,b); q,bytesq=quant(q0,b)
            common=dict(doc_code_bytes=bytesd,query_code_bytes=bytesq,decoded_doc_bytes=d.nbytes,decoded_query_bytes=q.nbytes,doc_rmse=np.sqrt(np.mean((d-refd)**2,axis=1)),doc_cosdist=1-np.sum(d*refd,axis=1),query_rmse=np.sqrt(np.mean((q-refq)**2,axis=1)),query_cosdist=1-np.sum(q*refq,axis=1))
            for idx,p in enumerate(paths):
                if p.exists(): continue
                print('START',p.name,flush=True)
                result=exact(d,q,refd,refq) if idx==0 else ann(d,q,SEEDS[idx-1])
                assert result['ids'].shape==(2400,10) and (result['ids']>=0).all()
                save(p,**result,**common,peak_rss_bytes=rss())
                print('DONE',p.name,flush=True)
    write(OUT/'execution_complete.json',dict(arms=len(list(RAW.glob('*.npz'))),expected=45))
if __name__=='__main__': main()
