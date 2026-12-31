from pathlib import Path
import hashlib, shutil, json
ROOT=Path(__file__).resolve().parent
BASE=Path('/mnt/h/RAGCompressionPilot/Validation')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    files=sorted([p for p in ROOT.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt']+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix!='.tmp'])
    sums={str(p.relative_to(ROOT)):sha(p) for p in files}
    manifest=''.join(f'{h}  {name}\n' for name,h in sums.items())
    (ROOT/'SHA256SUMS.txt').write_text(manifest)
    for dest in [BASE/'Precision_Extension',BASE/'Precision_Extension_CPU']:
        dest.mkdir(parents=True,exist_ok=True)
        for name,h in sums.items():
            target=dest/name; target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                assert sha(target)==h, f'Existing conflicting file: {target}'
            else:
                tmp=target.with_name(target.name+'.copying'); shutil.copyfile(ROOT/name,tmp); assert sha(tmp)==h; tmp.replace(target)
        check=dest/'SHA256SUMS.txt'
        if check.exists(): assert check.read_text()==manifest
        else: check.write_text(manifest)
        assert all(sha(dest/name)==h for name,h in sums.items())
        print(f'PASS {dest}: {len(sums)} files, {sum((ROOT/n).stat().st_size for n in sums):,} bytes',flush=True)
if __name__=='__main__': main()
