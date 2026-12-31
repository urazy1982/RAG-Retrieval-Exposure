from run import *
base=Path('/mnt/h/RAGCompressionPilot/Validation')
targets=[HOME/'RAG_Novelty_14h_v3_4_2',HOME/'rag_novelty_14h_v3_4_out',base/'Novelty_14h_v3_4',base/'RAG_Mechanism_M1_M2',base/'M1_WEIGHTED_RESULTS.txt']
def snapshot():
    result={}
    for t in targets:
        files=[t] if t.is_file() else sorted(t.rglob('*'))
        for p in files:
            if p.is_file() and '__pycache__' not in p.parts: result[str(p)]=sha(p)
    return result
if __name__=='__main__':
    p=OUT/'historical_snapshot.json'; current=snapshot()
    if p.exists():
        before=load(p); changes=[k for k in set(before)|set(current) if before.get(k)!=current.get(k)]
        write(OUT/'historical_comparison.json',dict(files=len(current),changed=changes,pass_=not changes))
        assert not changes
    else: write(p,current)
