import csv,json,pathlib
R=pathlib.Path(__file__).resolve().parents[1]

def test_weighted_net_and_conditional():
    p=R/'results'/'recomputed'/'BIDIRECTIONAL_RECOMPUTATION.json'
    d=json.loads(p.read_text())
    target={'bge-m3':-.021700390625,'qwen3-emb-0.6b':-.01506005497685,'mxbai-large':-.0142130787037}
    for k,t in target.items():
        x=d[k];y=x['exact_to_binary']
        assert abs(y['net']-t)<1e-10
        assert abs(y['new_unconditional']-y['lost_unconditional']-y['net'])<1e-12
        assert y['net_ci95'][1]<0
        assert x['f32ann_to_binary']['net_ci95'][0]<0<x['f32ann_to_binary']['net_ci95'][1]

def test_generation_oversampling():
    d=json.loads((R/'results'/'recomputed'/'GENERATION_CATEGORY_STANDARDIZATION_EXPLORATORY.json').read_text())
    for model,c in d['selected_counts'].items():
        assert c=={'ann_new':120,'ann_neither':40,'ann_lost':40,'ann_both':20}
    assert d['stratum_definition']=='f32_ann vs bq_ann'
    expected={'bge-m3':(0.019,0.055),'qwen3-emb-0.6b':(-4.010,-3.968),'mxbai-large':(0.161,0.187)}
    for model, (lo,hi) in expected.items():
        actual=d['models'][model]['standardized_difference_bounds_pp']
        assert abs(actual[0]-lo)<0.001 and abs(actual[1]-hi)<0.001

def test_recompute_script_present():
    assert (R/"scripts"/"recompute_bidirectional.py").is_file()
