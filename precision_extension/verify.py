from run import *
import sys
def main():
    manifest=load(OUT/'manifest.json')
    assert sha(ROOT/'PROTOCOL.md')==manifest['protocol_sha256']
    assert sha(ROOT/'run.py')==manifest['code_sha256']
    assert len(list(RAW.glob('*.npz')))==45
    cache=OUT/'inputs'; cache.mkdir(exist_ok=True)
    checks=[]
    for model,info in manifest['inputs'].items():
        d=np.load(info['corpus']['path'],mmap_mode='r')
        assert sha(Path(info['corpus']['path']))==info['corpus']['sha256']
        qs=[]
        for shard in info['query_shards']:
            p=Path(shard['path']); assert sha(p)==shard['sha256']
            with np.load(p) as z: qs.append(z['q'])
        q=np.concatenate(qs)
        np.save(cache/f'{model}_docs.npy',d); np.save(cache/f'{model}_queries.npy',q)
        for b in BITS:
            rd,_=quant(d,b); rq,_=quant(q,b)
            for arm in ['exact','ann0','ann1']:
                with np.load(RAW/f'{model}_{b}_{arm}.npz') as z:
                    assert z['ids'].shape==(2400,10); assert np.isfinite(z['scores']).all()
                    assert np.all(np.diff(z['scores'],axis=1)<=1e-6)
                    assert all(len(set(row))==10 for row in z['ids'])
                    if arm=='exact':
                        with threadpool_limits(limits=4): ids,scores=ordered(rq[:32]@rd.T)
                    else:
                        zz=ann(rd,rq[:32],SEEDS[int(arm[-1])]); ids,scores=zz['ids'],zz['scores']
                    match=float(np.mean(ids==z['ids'][:32])); error=float(np.max(abs(scores-z['scores'][:32])))
                    checks.append(dict(model=model,bits=b,arm=arm,ranking_position_match=match,max_score_error=error,pass_=match==1 and error<1e-6))
                    print(checks[-1],flush=True)
    write(OUT/'verification.json',dict(checks=checks,all_pass=all(c['pass_'] for c in checks),cached_input_sha256={p.name:sha(p) for p in cache.glob('*.npy')}))
    assert all(c['pass_'] for c in checks)
if __name__=='__main__': main()
