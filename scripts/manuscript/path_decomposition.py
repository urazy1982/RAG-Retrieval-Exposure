"""Per-step retrieval-path decomposition: p_new, p_lost, net (pp) with article-cluster bootstrap CIs.
Usage: path_decomposition.py V342_OUT_DIR OUT_JSON"""
import json, glob, sys
import numpy as np
OUT = sys.argv[1]
STEPS = [('f32_exact', 'f32_ann'), ('f32_ann', 'bq_graph_f32'), ('bq_graph_f32', 'bq_ann'),
         ('f32_exact', 'bq_ann'), ('f32_ann', 'bq_ann')]
res = {}
for mi, m in enumerate(['bge-m3', 'qwen3-emb-0.6b', 'mxbai-large']):
    rs = [json.load(open(f)) for f in glob.glob(f'{OUT}/ann/{m}/*.json')]
    titles = sorted({r['title'] for r in rs}); ix = {t: i for i, t in enumerate(titles)}; T = len(titles)
    cnt = np.random.default_rng(20261124 + mi).multinomial(T, np.ones(T) / T, size=3000)
    res[m] = {}
    for a, b in STEPS:
        M = np.zeros((6, T))  # w, w*safe_a, w*new, w*exp_a, w*lost, w*(Eb-Ea)
        for r in rs:
            i = ix[r['title']]; w = float(r['weight'])
            ea = r['arms'][a]['exposed']; eb = r['arms'][b]['exposed']
            M[:, i] += w * np.array([1, not ea, (not ea) and eb, ea, ea and not eb, float(eb) - float(ea)])
        S = cnt @ M.T
        def pt(n, d): return float(M[n].sum() / M[d].sum())
        def ci(n, d): return [float(x) for x in np.quantile(S[:, n] / S[:, d], [.025, .975])]
        diff = S[:, 2] / S[:, 1] - S[:, 4] / S[:, 3]
        res[m][f'{a}->{b}'] = dict(p_new=pt(2, 1), p_new_ci=ci(2, 1), p_lost=pt(4, 3), p_lost_ci=ci(4, 3),
                                    net=pt(5, 0), net_ci=ci(5, 0), new_share=pt(2, 0), lost_share=pt(4, 0),
                                    rate_diff=pt(2, 1) - pt(4, 3),
                                    rate_diff_ci=[float(x) for x in np.quantile(diff, [.025, .975])],
                                    baseline_prev=pt(3, 0))
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for m, v in res.items():
    for k, x in v.items():
        print(f"{m:15s} {k:26s} new {100*x['p_new']:5.2f} [{100*x['p_new_ci'][0]:.2f},{100*x['p_new_ci'][1]:.2f}]"
              f" lost {100*x['p_lost']:5.2f} [{100*x['p_lost_ci'][0]:.2f},{100*x['p_lost_ci'][1]:.2f}]"
              f" net {100*x['net']:+.2f} [{100*x['net_ci'][0]:+.2f},{100*x['net_ci'][1]:+.2f}]"
              f" diff {100*x['rate_diff']:+.2f} [{100*x['rate_diff_ci'][0]:+.2f},{100*x['rate_diff_ci'][1]:+.2f}] prev {100*x['baseline_prev']:.1f}")
