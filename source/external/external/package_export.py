"""Create a compact auditable result export (no private caches or embedding arrays)."""
import argparse, hashlib, json, pathlib, zipfile
p=argparse.ArgumentParser();p.add_argument('--outdir',required=True);p.add_argument('--zip',required=True);a=p.parse_args()
root=pathlib.Path(a.outdir); out=pathlib.Path(a.zip);out.parent.mkdir(parents=True,exist_ok=True)
files=[p for p in root.rglob('*') if p.is_file() and
       (p.name in ('DATASET_INTEGRITY.json','EXTERNAL_FREEZE.json','EXTERNAL_SUMMARY.json','EXTERNAL_SUMMARY_v1_4.json','SUMMARY.json','HNSW_PROBE.json') or
        (any(part.startswith('evaluation') for part in p.parts) and p.name.startswith('query_') and p.suffix in ('.json','.sha256')) or
        (p.name.startswith('ragx_') and p.suffix=='.json'))]
files=sorted(set(files));require=lambda c,m: None if c else (_ for _ in ()).throw(RuntimeError(m))
require(any(p.name=='EXTERNAL_FREEZE.json' for p in files),'No dataset freeze; refusing export')
manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,'ArguAna_External_v1_4/'+str(p.relative_to(root)))
 z.writestr('ArguAna_External_v1_2/SHA256_MANIFEST.json',json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print('EXPORTED',str(out),'files',len(files),'bytes',out.stat().st_size)
