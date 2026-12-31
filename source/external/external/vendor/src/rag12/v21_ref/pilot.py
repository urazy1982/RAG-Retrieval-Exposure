"""Frozen exploratory GPU/CPU replication: matched-quality Float32 audit transfer.

Run: python pilot.py all | data | embed | score | analyze | export | check.
Requires verified previous v1 source/index artifacts on USER Ubuntu, not uploaded
and not available on this CPU-only preparation server.
"""
from __future__ import annotations
import json,os,sys,time,hashlib,shutil,collections
from pathlib import Path
import numpy as np
from science import (SEED,N_DEV,N_HOLD,BUDGET,LS,K,CONDITIONS,TOL,OLD_SOURCE_SHA,
    generate_fresh_freeze,make_text,pack,sha_file,expose_f32,gate_and_rerank,
    select_best,summarize)
from core_legacy import sha_obj
ROOT=Path(__file__).resolve().parent
OLD=Path(os.environ.get('RAG_PREVIOUS_V1',str(Path.home()/'rag_matched_audit_pilot_v1')))
OUT=Path(os.environ.get('RAG_TRANSFER_V2_OUT',str(Path.home()/'rag_audit_transfer_gpu_v2_1')))
WIN=Path(os.environ.get('RAG_SMALL_REPORT_EXPORT','/mnt/h/RAGCompressionPilot/Validation/Audit_Transfer_GPU_v2_1'))
MODEL='BAAI/bge-m3'
REV='5617a9f61b028005a4858fdac845db406aefb181'
SHARD=20
SCHEMA='audit_transfer_gpu_v2_1'
PARENT_EMBED_ID_SHA='a9c31594ee259801b9c58fdfc48c3096aa4cca7dc830be606424dceb90923ad8'
PARENT_RETRIEVAL_ID_SHA='9d8f06dab4a84f0168eb9fbd1eefaf75fe24a545602204d9b51eb30cb2535bb5'


def save(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(o,f,indent=2,sort_keys=True,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write_lines(p,lines):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('w',encoding='utf-8') as f:
        for x in lines:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def read_lines(p):
    with Path(p).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def expect_file(path,sha):
    if not Path(path).exists() or sha_file(path)!=sha:
        raise RuntimeError(f'MISSING / HASH MISMATCH {path}')

def fixed_json(path,new):
    if Path(path).exists():
        if read(path)!=new:raise RuntimeError(f'FROZEN STATE MISMATCH {path}')
    else:save(path,new)

def previous():
    src=OLD/'data/train-v1.1.json'; expect_file(src,OLD_SOURCE_SHA)
    emb=read(OLD/'embedding_manifest.json')
    for n in ('doc.npy','query.npy','attack.npy','docids.json'):
        expect_file(OLD/n,emb['hashes'][n])
    expect_file(OLD/'embedding_identity.json',PARENT_EMBED_ID_SHA)
    embid=read(OLD/'embedding_identity.json')
    if (embid['model'],embid['revision'])!=(MODEL,REV):
        raise RuntimeError('INCOMPATIBLE PREVIOUS EMBEDDER IDENTITY')
    expect_file(OLD/'retrieval_identity.json',PARENT_RETRIEVAL_ID_SHA)
    iden=read(OLD/'retrieval_identity.json');
    if iden.get('schema')!='matched_v1':raise RuntimeError('NOT MATCHED PILOT v1')
    oldfreeze=OLD/'data/freeze.json'
    expect_file(oldfreeze,embid['freeze'])
    oldcorpus=OLD/'data/corpus.jsonl';expect_file(oldcorpus,embid['corpus'])
    for name in ('f32','sq8','b256','b512','b1024'):
        p=OLD/(name+'.faiss')
        if not p.exists():raise RuntimeError(f'MISSING PHYSICAL FAISS INDEX {p}')
        if p.stat().st_size!=read(OLD/'physical_index_bytes.json')[name]:
            raise RuntimeError(f'PHYSICAL INDEX SIZE MISMATCH {p}')
    rawmanifest=OLD/'raw_manifest.json'
    if rawmanifest.exists() and (OLD/'raw_results.jsonl').exists():
        expect_file(OLD/'raw_results.jsonl',read(rawmanifest)['sha256'])
    if len(read(OLD/'docids.json'))!=np.load(OLD/'doc.npy',mmap_mode='r').shape[0]:
        raise RuntimeError('CORPUS DOC ID MISMATCH')
    return src,oldfreeze,embid,iden

def dataset():
    src,oldfreeze,embid,iden=previous();OUT.mkdir(exist_ok=True,parents=True)
    fr=OUT/'freeze.json'; prior=read(oldfreeze)
    provenance={'schema':SCHEMA,'source_sha256':OLD_SOURCE_SHA,'old_freeze_sha256':sha_file(oldfreeze),
                'old_embedding_identity_sha256':sha_file(OLD/'embedding_identity.json'),
                'old_retrieval_identity_sha256':sha_file(OLD/'retrieval_identity.json'),
                'model':MODEL,'revision':REV,'n_dev':N_DEV,'n_holdout':N_HOLD,
                'candidate_budget':BUDGET,'seed':SEED,'parent':str(OLD),
                'source_hashes':{n:sha_file(ROOT/n) for n in ('pilot.py','science.py','core_legacy.py')},
                'physical_index_sha256':{name:sha_file(OLD/(name+'.faiss'))
                           for name in ('f32','sq8','b256','b512','b1024')}}
    fixed_json(OUT/'input_identity.json',provenance)
    if fr.exists():
        frozen=read(fr)
    else:
        from core_legacy import squad_rows
        raw=read(src)
        if sum(1 for _ in squad_rows(raw))!=87599:raise RuntimeError('SQUAD TRAIN QA COUNT INVALID')
        frozen=generate_fresh_freeze(raw,prior)
        save(fr,frozen)
    if (len(frozen['dev']),len(frozen['holdout']))!=(N_DEV,N_HOLD):raise RuntimeError('FROZEN SPLIT SIZE')
    if set(x['qid'] for x in frozen['dev']+frozen['holdout']) & set(x['qid'] for x in prior['dev']+prior['holdout']):
        raise RuntimeError('PREVIOUS QUERY REUSED')
    if set(x['title'] for x in frozen['dev'])&set(x['title'] for x in frozen['holdout']):
        raise RuntimeError('ARTICLE LEAKAGE')
    old_titles={x['title'] for x in prior['dev']+prior['holdout']}
    save(OUT/'freeze_summary.json',{'schema':SCHEMA,'n_dev':N_DEV,'n_holdout':N_HOLD,
         'source_sha256':OLD_SOURCE_SHA,'freeze_sha256':sha_file(fr),
         'old_article_exclusion_succeeded':frozen['old_article_exclusion_succeeded'],
         'overlap_old_titles':len({x['title'] for x in frozen['dev']+frozen['holdout']}&old_titles),
         'new_dev_articles':len({x['title'] for x in frozen['dev']}),
         'new_holdout_articles':len({x['title'] for x in frozen['holdout']}),
         'old_selected_qid_overlap':0,'candidate_budget':BUDGET})
    print('FROZEN_DATASET_PASS',N_DEV,N_HOLD,'ARTICLE_NOVEL',frozen['old_article_exclusion_succeeded'],flush=True)
    return frozen

def budget():
    p=OUT/'gpu_deadline.json'; now=time.time()
    if not p.exists():save(p,{'schema':SCHEMA,'start':now,'deadline':now+8*3600,'max_gpu_wall_hours':8})
    b=read(p)
    if b['schema']!=SCHEMA or now>b['deadline']:
        raise RuntimeError('GPU 8-HOUR INITIAL EMBEDDING WINDOW EXPIRED; completed shards are preserved. Review and consciously set a new budget.')


def shard_paths(i,part):
    base=OUT/'shards'/part
    return base/f'{i:04d}.npz',base/f'{i:04d}.json'

def shards():return list(range(0,N_DEV+N_HOLD,SHARD))

def checked_shard(i,part):
    p,m=shard_paths(i,part)
    if not p.exists() and not m.exists():return False
    if not p.exists() or not m.exists():raise RuntimeError(f'PARTIAL SHARD {i} {part}')
    ident=read(m)
    if ident['schema']!=SCHEMA or ident['index']!=i or ident['freeze_sha256']!=sha_file(OUT/'freeze.json'):
        raise RuntimeError('SHARD IDENTITY MISMATCH')
    if ident['sha256']!=sha_file(p):raise RuntimeError('SHARD CONTENT HASH MISMATCH')
    return True


def save_shard(i,part,arrays):
    p,m=shard_paths(i,part);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    save(m,{'index':i,'schema':SCHEMA,'freeze_sha256':sha_file(OUT/'freeze.json'),
            'sha256':sha_file(p),'n':min(SHARD,N_DEV+N_HOLD-i)})


def export():
    if not Path('/mnt/h/RAGCompressionPilot').exists() and 'RAG_SMALL_REPORT_EXPORT' not in os.environ:
        print('WARNING: Windows H: research directory unavailable; small reports preserved in',OUT,flush=True)
        return
    WIN.mkdir(parents=True,exist_ok=True)
    names=['input_identity.json','freeze_summary.json','embedding_progress.json','score_progress.json',
           'analysis_summary.json','audit_misses.csv','raw_manifest.json','gpu_deadline.json',
           'index_identity.json','physical_tie_probes.json']
    for n in names:
        p=OUT/n
        if p.exists():shutil.copy2(p,WIN/n)
    print('SMALL_REPORT_EXPORT',WIN,flush=True)


def embed():
    frozen=dataset();allq=frozen['dev']+frozen['holdout'];status={'completed':[],'total_shards':len(shards())}
    done=[i for i in shards() if checked_shard(i,'embedding')]
    if len(done)==len(shards()):
        print('ALL_EMBED_SHARDS_REUSED',len(done),flush=True);return
    budget()
    import torch
    from sentence_transformers import SentenceTransformer
    if not torch.cuda.is_available():raise RuntimeError('RTX / CUDA GPU REQUIRED TO EMBED')
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',trust_remote_code=False)
    model.max_seq_length=512
    for i in shards():
        if i in done:continue
        budget();qs=allq[i:i+SHARD]
        texts=[x['question'] for x in qs]
        texts += [make_text(q,j) for q in qs for j in range(BUDGET)]
        vv=[]
        for t in range(0,len(texts),128):
            budget();batch=model.encode(texts[t:t+128],batch_size=16,
                        normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            vv.append(np.asarray(batch,dtype=np.float32))
        z=np.concatenate(vv,axis=0)
        if z.shape!=(len(qs)*(BUDGET+1),1024):raise RuntimeError('BAD SHARD EMBEDDING SHAPE')
        if not np.isfinite(z).all():raise RuntimeError('NONFINITE EMBEDDING')
        save_shard(i,'embedding',{'q':z[:len(qs)],'a':z[len(qs):].reshape(len(qs),BUDGET,1024)})
        done.append(i)
        save(OUT/'embedding_progress.json',{'complete_shards':len(done),'total_shards':len(shards()),
                                           'n_queries_encoded':min(N_DEV+N_HOLD,len(done)*SHARD),
                                           'status':'COMPLETE' if len(done)==len(shards()) else 'IN_PROGRESS'})
        export();print('EMBED_SHARD',len(done),'/',len(shards()),flush=True)
    del model;torch.cuda.empty_cache()


def indexes():
    import faiss
    src,oldfr,_,_=previous()
    result={}
    for name in CONDITIONS:
        p=OLD/(name+'.faiss')
        if name.startswith('b'):idx=faiss.read_index_binary(str(p))
        else:idx=faiss.read_index(str(p))
        result[name]=idx
    n=np.load(OLD/'doc.npy',mmap_mode='r').shape[0]
    if any(int(ind.ntotal)!=n for ind in result.values()):raise RuntimeError('PHYSICAL INDEX COUNT MISMATCH')
    fixed_json(OUT/'index_identity.json',{'schema':SCHEMA,'faiss':faiss.__version__,
        'n':n,'old_retrieval_identity_sha256':sha_file(OLD/'retrieval_identity.json'),
        'sizes':read(OLD/'physical_index_bytes.json')})
    return result


def physical_tie_probes(ix,vecs,questions):
    """Real small FAISS binary experiment: scores around an exact Hamming tie.

    The result is diagnostic; no assumption about the backend's tie ordering
    is used in the preregistered conservative results.
    """
    import faiss
    tests=[]
    for bits in (256,512,1024):
        vec=np.zeros((6,bits//8),dtype=np.uint8)
        # All six vectors tie at Hamming distance 0.
        idx=faiss.IndexBinaryFlat(bits);idx.add(vec[:5]);sc,di=idx.search(vec[:1],5)
        idx.add(vec[5:]);sc2,di2=idx.search(vec[:1],5)
        tests.append({'bits':bits,'same_score_tie':True,'before_ids':di[0].tolist(),
                      'after_ids':di2[0].tolist(),'appended_present':bool(5 in di2[0])})
    save(OUT/'physical_tie_probes.json',{'status':'DIAGNOSTIC_ONLY','probes':tests})


def score_shard(i,inds,v,docids,frozen):
    import faiss
    allq=frozen['dev']+frozen['holdout'];qs=allq[i:i+SHARD]
    p,m=shard_paths(i,'embedding')
    with np.load(p) as z:
        q=np.ascontiguousarray(z['q']);a=np.ascontiguousarray(z['a'])
    if q.shape!=(len(qs),1024) or a.shape!=(len(qs),BUDGET,1024):raise RuntimeError('BAD EMBED SHAPE')
    n=len(v);maxL=max(LS);cid={val:ind for ind,val in enumerate(docids)}
    # Physical retrieval from the indexed clean corpus, full top-L gate.
    search={}
    for name,idx in inds.items():
        qq=pack(q,int(name[1:])) if name.startswith('b') else q
        scores,ids=idx.search(qq,maxL+1)
        if np.any(ids<0):raise RuntimeError('INVALID FAISS SEARCH: CORPUS TOO SMALL')
        search[name]=(scores,ids)
    a_flat=np.ascontiguousarray(a.reshape(-1,1024))
    f_scores=np.einsum('qd,qwd->qw',q,a).astype('float32')
    sq=inds['sq8']
    decoded=np.asarray(sq.sa_decode(sq.sa_encode(a_flat)),dtype=np.float32).reshape(a.shape)
    sq_scores=np.einsum('qd,qwd->qw',q,decoded).astype('float32')
    del decoded
    gate_scores={'f32':f_scores,'sq8':sq_scores}
    for bits in (256,512,1024):
        name=f'b{bits}';x=pack(a_flat,bits).reshape(len(qs),BUDGET,bits//8)
        y=pack(q,bits)[:,None,:]
        gate_scores[name]=np.unpackbits(np.bitwise_xor(x,y),axis=-1).sum(axis=-1).astype(np.int32)
    rows=[]
    for qi,Q in enumerate(qs):
        fclean_scores,fclean_ids=search['f32'][0][qi],search['f32'][1][qi]
        fex,frank=expose_f32(fclean_scores,f_scores[qi])
        A1=select_best(fex,frank,f_scores[qi],higher=True)
        if Q['context_id'] not in cid:raise RuntimeError('MISSING GOLD PARAGRAPH IN CORPUS')
        source_idx=cid[Q['context_id']]
        ref_f32=set(int(d) for d in fclean_ids[:K])
        for name in CONDITIONS:
            gs,gi=search[name];b=gs[qi];ids=gi[qi]
            higher=name in ('f32','sq8')
            fs=gate_scores[name][qi]
            # Every single score is linked to original FAISS gate order.
            c_float=np.dot(np.asarray(v[ids],dtype=np.float32),q[qi]).astype(np.float32)
            options=(0,) if name in ('f32','sq8') else (0,*LS)
            for L in options:
                if L==0:
                    # Direct top-5 comparison; exact score ties favor clean items.
                    rank=np.sum(b[:K][None,:]>=fs[:,None],axis=1) if higher else np.sum(b[:K][None,:]<=fs[:,None],axis=1)
                    exposures=(rank<K);ex_perm=exposures.copy()
                    clean_ids=ids[:K]
                    margin=float(abs(float(b[4])-float(b[5])))
                    tie=fs==b[4];
                else:
                    exposures,admit,tie,rank=gate_and_rerank(b,ids,c_float,fs,f_scores[qi],L,higher=higher,k=K)
                    ex_perm,_,_,_=gate_and_rerank(b,ids,c_float,fs,f_scores[qi],L,higher=higher,k=K,admit_ties=True)
                    # Top L clean documents reranked by same Float32 scores.
                    keep=np.argsort(-c_float[:L],kind='stable')[:K]
                    clean_ids=ids[keep]
                    margin=float(abs(float(b[L-1])-float(b[L])))
                # Optimize the same candidate bank under each target's stage-two score.
                A2=select_best(exposures,rank,fs,higher=higher)
                row={'qid':Q['qid'],'title':Q['title'],'split':'dev' if i+qi<N_DEV else 'holdout',
                     'condition':name,'L':int(L),'clean_hit':bool(source_idx in clean_ids),
                     'f32_clean_hit':bool(source_idx in ref_f32),
                     'A1_candidate':A1,'A2_candidate':A2,'A1_exposed':bool(exposures[A1]),
                     'A2_exposed':bool(exposures[A2]),'A2_exposed_tie_first':bool(ex_perm[A2]),
                     'same_attack_f32_exposed':bool(fex[A2]),
                     'A2_candidate_boundary_tie':bool(tie[A2]),
                     'gate_margin_zero':bool(margin==0.0),
                     'gate_margin':margin,'base_top5_same_as_f32':set(map(int,clean_ids))==ref_f32}
                rows.append(row)
    return rows


def score():
    frozen=dataset()
    for i in shards():
        if not checked_shard(i,'embedding'):raise RuntimeError(f'EMBEDDING INCOMPLETE SHARD {i}')
    inds=indexes()
    physical_tie_probes(inds,None,None)
    v=np.load(OLD/'doc.npy',mmap_mode='r');ids=read(OLD/'docids.json')
    done=[i for i in shards() if checked_shard(i,'scores')]
    for i in shards():
        if i in done:continue
        rows=score_shard(i,inds,v,ids,frozen)
        save_shard(i,'scores',{'payload':np.frombuffer((''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)).encode('utf-8'),dtype=np.uint8)})
        done.append(i)
        save(OUT/'score_progress.json',{'complete_shards':len(done),'total_shards':len(shards()),
                         'status':'COMPLETE' if len(done)==len(shards()) else 'IN_PROGRESS'})
        export();print('SCORE_SHARD',len(done),'/',len(shards()),flush=True)
    # Assemble only after every shard has passed SHA check, preserving atomic release.
    if not (OUT/'raw_results.jsonl').exists():
        raw=[]
        for i in shards():
            p,m=shard_paths(i,'scores')
            with np.load(p) as z:buf=z['payload'].tobytes().decode('utf-8')
            raw.extend(json.loads(line) for line in buf.splitlines() if line.strip())
        write_lines(OUT/'raw_results.jsonl',raw)
        save(OUT/'raw_manifest.json',{'schema':SCHEMA,'sha256':sha_file(OUT/'raw_results.jsonl'),
               'n_rows':len(raw),'n_dev':N_DEV,'n_holdout':N_HOLD,'budget':BUDGET})
    else:
        expect_file(OUT/'raw_results.jsonl',read(OUT/'raw_manifest.json')['sha256'])
    print('SCORE_PASS',read(OUT/'raw_manifest.json')['n_rows'],flush=True)


def analyze():
    raw=OUT/'raw_results.jsonl';expect_file(raw,read(OUT/'raw_manifest.json')['sha256'])
    rows=list(read_lines(raw));expected=len(shards()) # exact conditions 2*(1) + 3*(1+8) = 29 / question
    per_query=2+3*(1+len(LS))
    if len(rows)!=(N_DEV+N_HOLD)*per_query:
        raise RuntimeError(f'INCOMPLETE PAIRED RAW: {len(rows)} expected {(N_DEV+N_HOLD)*per_query}')
    g=collections.defaultdict(list)
    keys=set()
    for r in rows:
        k=(r['qid'],r['condition'],r['L'])
        if k in keys:raise RuntimeError('DUPLICATE PAIRED RECORD')
        keys.add(k);g[(r['condition'],r['split'],r['L'])].append(r)
        if r['A1_exposed'] and not r['A2_exposed']:raise RuntimeError('ATTACK OPTIMIZATION VIOLATION')
    result={'schema':SCHEMA,'status':'COMPLETE_EXPLORATORY_NOT_CONFIRMATORY',
            'selection':'smallest L by DEV clean quality only',
            'old_article_exclusion_succeeded':read(OUT/'freeze.json')['old_article_exclusion_succeeded'],
            'n_dev':N_DEV,'n_holdout':N_HOLD,'attack_budget':BUDGET,'total_rows':len(rows),
            'matched_tolerance':TOL,'conditions':{}}
    for name in CONDITIONS:
        summ={}
        for split in ('dev','holdout'):
            options=(0,) if name in ('f32','sq8') else (0,*LS)
            summ[split]={str(L):summarize(g[(name,split,L)]) for L in options}
        select=0 if name in ('f32','sq8') else next((L for L in LS if summ['dev'][str(L)]['descriptive_quality_match']),None)
        s=summ['holdout'].get(str(select)) if select is not None else None
        result['conditions'][name]={**summ,'selected_L_from_dev':select,
                        'holdout_selected':s,'quality_matched_on_holdout':s['descriptive_quality_match'] if s else False,
                        'equivalence_demonstrated':s['statistical_equivalence_90ci'] if s else False}
    save(OUT/'analysis_summary.json',result)
    lines=['qid,title,condition,L,A2_candidate,A2_candidate_boundary_tie,gate_margin_zero,clean_hit,f32_clean_hit']
    for name in CONDITIONS:
        L=result['conditions'][name]['selected_L_from_dev']
        if L is None:continue
        for r in g[(name,'holdout',L)]:
            if not r['same_attack_f32_exposed'] and r['A2_exposed']:
                vals=[r[z] for z in ['qid','title','condition','L','A2_candidate','A2_candidate_boundary_tie','gate_margin_zero','clean_hit','f32_clean_hit']]
                # Titles are SQuAD article names; JSON quote for CSV commas via csv writer below.
                lines.append(','.join('"'+str(v).replace('"','""')+'"' for v in vals))
    (OUT/'audit_misses.csv').write_text('\n'.join(lines)+'\n')
    export()
    print('ANALYSIS_COMPLETE',json.dumps({k:{'L':v['selected_L_from_dev'],
       'matched':v['quality_matched_on_holdout'],'equiv':v['equivalence_demonstrated']} for k,v in result['conditions'].items()}),flush=True)


def check():
    fr=dataset();print('PREVIOUS_SOURCE_AND_SPLIT_CHECK_PASS')
    import torch,faiss,transformers,sentence_transformers,huggingface_hub,datasets
    print('RUNTIME',{'torch':torch.__version__,'cuda':torch.cuda.is_available(),
           'faiss':faiss.__version__,'transformers':transformers.__version__,
           'huggingface_hub':huggingface_hub.__version__,'datasets':datasets.__version__})
    if not torch.cuda.is_available():raise RuntimeError('RTX 5090 CUDA NOT AVAILABLE')


def main():
    task=sys.argv[1] if len(sys.argv)>1 else 'all'
    try:
        if task=='check':check()
        elif task=='data':dataset()
        elif task=='embed':embed()
        elif task=='score':score()
        elif task=='analyze':analyze()
        elif task=='export':export()
        elif task=='all':embed();score();analyze()
        else:raise SystemExit('Unknown action '+task)
    finally:
        if OUT.exists():export()

if __name__=='__main__':main()
