"""Standalone reproduction from the archived clean Float32 arrays (no primary-study access)."""
from run import *
import argparse
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--destination',type=Path,required=True); args=ap.parse_args()
    dest=args.destination.resolve(); assert dest!=RAW.resolve(); dest.mkdir(parents=True,exist_ok=True)
    manifest=load(OUT/'manifest.json'); verification=load(OUT/'verification.json'); cache=OUT/'inputs'
    for p,h in verification['cached_input_sha256'].items(): assert sha(cache/p)==h
    for m in manifest['inputs']:
        d0=np.load(cache/f'{m}_docs.npy',mmap_mode='r'); q0=np.load(cache/f'{m}_queries.npy')
        refd,refq=norm(d0),norm(q0)
        for b in BITS:
            d,bd=quant(d0,b); q,bq=quant(q0,b)
            for arm in ['exact','ann0','ann1']:
                name=f'{m}_{b}_{arm}.npz'; target=dest/name
                if not target.exists():
                    r=exact(d,q,refd,refq) if arm=='exact' else ann(d,q,SEEDS[int(arm[-1])])
                    save(target,**r)
                with np.load(target) as r,np.load(RAW/name) as orig:
                    assert np.array_equal(r['ids'],orig['ids']), name
                    assert np.allclose(r['scores'],orig['scores'],atol=1e-6,rtol=0),name
                print('PASS',name,flush=True)
if __name__=='__main__': main()
