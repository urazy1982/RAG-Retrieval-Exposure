"""Descriptive isolated-process working-memory audit; no hypothesis changes."""
from run import *
import argparse,subprocess,sys,csv
def current_rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
def child(model,b,arm):
    cache=OUT/'inputs'; baseline=current_rss()
    d0=np.load(cache/f'{model}_docs.npy',mmap_mode='r'); q0=np.load(cache/f'{model}_queries.npy')
    refd,refq=norm(d0),norm(q0); d,bd=quant(d0,b); q,bq=quant(q0,b)
    after_decode=current_rss()
    if arm=='exact':
        with threadpool_limits(limits=4):
            s=q[:32]@d.T; i,v=ordered(s)
        after_search=current_rss(); index_bytes=0
    else:
        faiss.omp_set_num_threads(1)
        order=np.random.default_rng(SEEDS[0]).permutation(len(d))
        ix=faiss.IndexIVFFlat(faiss.IndexFlatIP(d.shape[1]),d.shape[1],64,faiss.METRIC_INNER_PRODUCT)
        ix.cp.seed=SEEDS[0];ix.cp.niter=20;ix.nprobe=8
        ix.train(d[order]);ix.add_with_ids(d[order],order.astype(np.int64)); index_bytes=faiss.serialize_index(ix).nbytes
        v,i=ix.search(q[:32],10); after_search=current_rss()
    return dict(model=model,bits=b,arm=arm,baseline_rss_bytes=baseline,after_decode_rss_bytes=after_decode,after_search_rss_bytes=after_search,peak_rss_bytes=rss(),doc_code_bytes=bd,query_code_bytes=bq,decoded_doc_bytes=d.nbytes,decoded_query_bytes=q.nbytes,index_bytes=index_bytes)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--child',nargs=3); a=ap.parse_args()
    if a.child:
        m,b,arm=a.child;print(json.dumps(child(m,int(b),arm)));return
    rows=[]
    for m in load(OUT/'manifest.json')['inputs']:
        for b in BITS:
            for arm in ['exact','ann0']:
                row=json.loads(subprocess.check_output([sys.executable,__file__,'--child',m,str(b),arm],text=True));rows.append(row);print(row,flush=True)
    with (OUT/'tables'/'isolated_memory_audit.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
