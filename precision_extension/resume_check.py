from run import *
p=OUT/'manifest.json'
if p.exists():
    m=load(p)
    assert m['code_sha256']==sha(ROOT/'run.py') and m['protocol_sha256']==sha(ROOT/'PROTOCOL.md'), 'Checkpoint protocol or code changed'
    for path in RAW.glob('*.npz'):
        with np.load(path) as z:
            assert z['ids'].shape==(2400,10) and z['scores'].shape==(2400,10) and z['latency_ms'].shape==(2400,3)
print('Resume checkpoint validation passed')
