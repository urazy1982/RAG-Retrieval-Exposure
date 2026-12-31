from run import *
import shutil
rep=ROOT/'replication_check'
dest=OUT/'replication_raw'
if rep.exists() and not dest.exists(): shutil.move(str(rep),str(dest))
assert len(list(dest.glob('*.npz')))==45
rows=[]
for p in sorted(RAW.glob('*.npz')):
    with np.load(p) as a,np.load(dest/p.name) as b:
        match=bool(np.array_equal(a['ids'],b['ids']))
        error=float(np.max(np.abs(a['scores']-b['scores'])))
        rows.append(dict(arm=p.name,query_count=len(a['ids']),ranking_positions=a['ids'].size,exact_ranking_match=match,max_score_error=error,pass_=match and error<=1e-6))
assert all(x['pass_'] for x in rows)
write(OUT/'full_replication.json',dict(arms=len(rows),query_arm_observations=sum(x['query_count'] for x in rows),ranking_positions=sum(x['ranking_positions'] for x in rows),max_score_error=max(x['max_score_error'] for x in rows),all_pass=True,details=rows))
