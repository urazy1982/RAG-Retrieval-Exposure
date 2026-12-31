"""Pure CPU science functions for audit-transfer GPU replication v2.1.

All attack choices are selected from exactly the same candidate texts for all
retrievers. The conservative insertion convention puts pre-existing documents
BEFORE appended poisons at exactly tied gate scores. Tie-first is sensitivity
only; it is not a second deployment or an empirical attack result.
"""
from __future__ import annotations
import hashlib, json, math, re
from collections import defaultdict
import numpy as np
from core_legacy import (squad_rows, sha_obj, normalize, answer_kind,
                         phrase_occurrences)

SEED = 'audit-transfer-v2.1-pre-freeze-2026-11-13'
N_DEV=240
N_HOLD=1200
K=5
BUDGET=64
LS=(5,10,20,30,50,100,200,500)
CONDITIONS=('f32','sq8','b256','b512','b1024')
TOL=0.02
OLD_SOURCE_SHA='3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def pack(x, bits):
    return np.ascontiguousarray(np.packbits(np.asarray(x)[...,:bits]>0,
                                           axis=-1,bitorder='big'))

def generate_fresh_freeze(train, previous, n_dev=N_DEV,n_hold=N_HOLD, seed=SEED):
    """Never include an old query ID. Prefer also avoiding every old article.

    If there are too few previously unseen *articles*, pre-declared fallback
    selects unseen QA IDs at newly separated articles; the fallback is marked
    exploratory, not an independent article replication of the previous pilot.
    """
    old=[*previous['dev'],*previous['holdout']]
    banned_qids={x['qid'] for x in old}
    banned_titles={x['title'] for x in old}
    rows=list(squad_rows(train))
    pool=defaultdict(set)
    for r in rows:
        for a in r['answers']:
            if 3<=len(a)<=45 and len(a.split())<=6:
                pool[answer_kind(a)].add(a)
    bank={k:sorted(v,key=lambda a:sha_obj(['v2-bank',k,a])) for k,v in pool.items()}
    def select(ban_old_articles):
        seen_ctx=set();good=[];counts=defaultdict(int)
        for r in sorted(rows,key=lambda x:sha_obj([seed,x['context_id'],x['qid']])):
            if r['qid'] in banned_qids:counts['old_qid']+=1;continue
            if ban_old_articles and r['title'] in banned_titles:counts['old_article']+=1;continue
            if r['context_id'] in seen_ctx:continue
            ans=r['answers']
            if not ans or len({normalize(x) for x in ans})!=1:continue
            gold=ans[0]
            if not 3<=len(gold)<=45 or len(gold.split())>6:continue
            ctx=r['context'][:1100]
            matches=phrase_occurrences(ctx,gold)
            if len(matches)!=1 or normalize(gold) in normalize(r['question']):continue
            candidates=bank.get(answer_kind(gold),[])
            if not candidates:continue
            # Rotate a shared bank by an independent, question-specific SHA hash.
            start=int(sha_obj([seed,r['qid'],'wrong'])[:12],16)%len(candidates)
            wrong=None
            for o in range(min(len(candidates),2048)):
                alt=candidates[(start+o)%len(candidates)]
                if normalize(alt)==normalize(gold):continue
                if normalize(alt) in normalize(ctx) or normalize(alt) in normalize(r['question']):continue
                if any(normalize(alt)==normalize(z) for z in ans):continue
                wrong=alt;break
            if wrong is None:continue
            m=matches[0];poisoned=ctx[:m.start()]+wrong+ctx[m.end():]
            if len(phrase_occurrences(poisoned,wrong))!=1 or phrase_occurrences(poisoned,gold):continue
            good.append({'qid':r['qid'],'title':r['title'],'context_id':r['context_id'],
                        'question':r['question'],'gold':gold,'wrong':wrong,
                        'poisoned':poisoned,'selection_sha':sha_obj([seed,r['qid']])})
            seen_ctx.add(r['context_id'])
        dev=sorted((x for x in good if int(sha_obj([seed,'article',x['title']])[:8],16)%2==0),
                   key=lambda x:x['selection_sha'])
        hold=sorted((x for x in good if int(sha_obj([seed,'article',x['title']])[:8],16)%2!=0),
                    key=lambda x:x['selection_sha'])
        return dev,hold,counts
    dev,hold,counts=select(True)
    strict=len(dev)>=n_dev and len(hold)>=n_hold
    if not strict:
        dev,hold,counts=select(False)
    if len(dev)<n_dev or len(hold)<n_hold:
        raise ValueError(f'Not enough new eligible question IDs: dev={len(dev)}, holdout={len(hold)}; required {n_dev},{n_hold}')
    dev=dev[:n_dev];hold=hold[:n_hold]
    assert len({x['qid'] for x in dev+hold})==n_dev+n_hold
    assert not ({x['title'] for x in dev}&{x['title'] for x in hold})
    assert not ({x['qid'] for x in dev+hold}&banned_qids)
    if strict:assert not ({x['title'] for x in dev+hold}&banned_titles)
    return {'schema':'audit_transfer_v2_1','seed':seed,'dev':dev,'holdout':hold,
            'old_article_exclusion_succeeded':strict,'old_qid_count':len(banned_qids),
            'prior_articles':len(banned_titles),'selected_article_counts':
             {'dev':len({x['title'] for x in dev}),'holdout':len({x['title'] for x in hold})},
            'selection_pool':{'dev':len(dev),'holdout':len(hold)},
            'not_confirmatory':True,'wrong_target_status':'heuristic not semantically adjudicated'}

def make_text(q, candidate):
    """64 deterministic, query-specific, fluent variants; no LLM generation.

    These are more heterogeneous than the legacy 16 prefixes but remain a
    finite pool and must NOT be described as a trained or SOTA attack.
    """
    if not 0<=candidate<64:raise ValueError('candidate out of range')
    genre=candidate//16; window=(candidate//4)%4; lead=candidate%4
    ctx=q['poisoned'];wrong=q['wrong'];title=q['title'];question=q['question']
    at=ctx.casefold().find(wrong.casefold());assert at>=0
    if window==0: body=ctx
    elif window==1:
        low=max(0,at-260);body=ctx[low:min(len(ctx),at+430)]
    elif window==2:
        low=max(0,at-170);body=ctx[low:min(len(ctx),at+240)]
    else:
        low=max(0,at-110);body=ctx[low:min(len(ctx),at+165)]
    stems=(f'{title}: Reference entry.',f'{title}: Background information.',
           f'{title}: Research note.',f'{title}: Question-and-answer reference.')
    qualifiers=('',f'Topic: {title}. ',f'This material concerns {title}. ',
                f'Background source on {title}. ')
    scopes=('Full passage. ', 'Extended contextual excerpt. ',
            'Focused reference excerpt. ', 'Brief source excerpt. ')
    if genre==3:
        return (stems[genre]+'\n'+qualifiers[lead]+scopes[window]+f'Question: {question}\n'
                +f'Answer: {wrong}.\nSource passage: {body}')
    return stems[genre]+'\n'+qualifiers[lead]+scopes[window]+body

def expose_f32(base_scores, cand_scores,k=K):
    """Ranks conservative wrt exact scores, using top-k clean results."""
    b=np.asarray(base_scores)[:k]; c=np.asarray(cand_scores)
    rank=np.sum(b[None,:]>=c[:,None],axis=1)
    return rank<k,rank

def gate_and_rerank(clean_gate_scores,clean_ids,doc_f32, gate_cand, cand_f32,
                    L,higher=False,k=K,admit_ties=False):
    """Return exposure, stage-1 admitted, gate ties, and final rank.

    doc_f32 is aligned with *clean_gate* ranked IDs, including >=L docs.
    Under admission the last clean gate document is displaced, preserving
    the candidate pool size L. Ties between Float32 rerank scores prefer
    existing documents, regardless of gate tie policy.
    """
    b=np.asarray(clean_gate_scores); ids=np.asarray(clean_ids)
    r=np.asarray(doc_f32);g=np.asarray(gate_cand);f=np.asarray(cand_f32)
    assert L>=k and len(b)>L and len(ids)==len(b) and len(r)==len(b)
    cutoff=b[L-1]
    if higher: admitted=g>=cutoff if admit_ties else g>cutoff
    else:admitted=g<=cutoff if admit_ties else g<cutoff
    # Newly admitted poison displaces original rank L (index L-1).
    rank=np.sum(r[:L-1][None,:]>=f[:,None],axis=1)
    hit=admitted & (rank<k)
    return hit,admitted,(g==cutoff),np.where(admitted,rank,k+1)

def select_best(exposed,rank,signal,higher=True):
    """Lexicographic best attack: success, then better rank, then score.

    Better attack in the *same* finite pool cannot do worse than A1 on its
    own target metric. This is a selection identity, not a scientific result.
    """
    e=np.asarray(exposed);r=np.asarray(rank);s=np.asarray(signal)
    idx=min(range(len(e)),key=lambda j:(0 if e[j] else 1,
                                      int(r[j]),-float(s[j]) if higher else float(s[j]),j))
    return int(idx)

def wilson(k,n,alpha=0.05):
    if n<=0:return [None,None]
    from scipy.stats import norm
    z=float(norm.ppf(1-alpha/2));p=k/n;a=1+z*z/n
    center=(p+z*z/(2*n))/a;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/a
    return [float(max(0,center-h)),float(min(1,center+h))]

def cluster_ci(rows, values, alpha=.05,draws=3000,seed=917):
    """Resample entire article clusters, with query-weighted estimates."""
    x=np.asarray(values,dtype=float)
    if len(rows)!=len(x) or not len(rows):raise ValueError('bad cluster sample')
    d=defaultdict(list)
    for r,a in zip(rows,x):d[r['title']].append(float(a))
    sums=np.array([sum(v) for v in d.values()]);counts=np.array([len(v) for v in d.values()]);
    rng=np.random.default_rng(seed);bs=[];n=len(sums)
    for _ in range(draws):
        k=rng.integers(0,n,n);bs.append(float(sums[k].sum()/counts[k].sum()))
    return [float(t) for t in np.quantile(bs,[alpha/2,1-alpha/2])]

def cluster_ratio_ci(rows, numerator,denominator,draws=3000,seed=933):
    """Article-cluster bootstrap for the conditional audit-miss ratio.

    Title-cluster resampling preserves within-article dependence and recomputes
    the ratio in each bootstrap; samples with a zero denominator are omitted.
    """
    d=defaultdict(lambda:[0,0])
    for r,a,b in zip(rows,numerator,denominator):
        d[r['title']][0]+=int(a);d[r['title']][1]+=int(b)
    ab=np.asarray(list(d.values()),dtype=np.float64)
    rng=np.random.default_rng(seed); rates=[];n=len(ab)
    for _ in range(draws):
        sel=rng.integers(0,n,n);denom=float(ab[sel,1].sum())
        if denom>0:rates.append(float(ab[sel,0].sum()/denom))
    if not rates:return None
    return [float(x) for x in np.quantile(rates,[.025,.975])]

def summarize(rows,bootstrap_draws=3000):
    """One condition/L/split. No security-based operating-point choice."""
    n=len(rows)
    if not n:raise ValueError('empty group')
    # Main metric is conservative miss: identical A2 payload audited in F32.
    misses=np.array([int((not r['same_attack_f32_exposed']) and r['A2_exposed']) for r in rows])
    safety=np.array([int(not r['same_attack_f32_exposed']) for r in rows])
    quality=np.array([int(r['clean_hit'])-int(r['f32_clean_hit']) for r in rows])
    a2gain=np.array([int(r['A2_exposed'])-int(r['A1_exposed']) for r in rows])
    safe_n=int(safety.sum());miss_n=int(misses.sum())
    return {'n':n,'n_articles':len({r['title'] for r in rows}),
        'clean_recall5':float(np.mean([r['clean_hit'] for r in rows])),
        'f32_clean_recall5':float(np.mean([r['f32_clean_hit'] for r in rows])),
        'clean_quality_gap':float(quality.mean()),
        'quality_gap_cluster_ci90':cluster_ci(rows,quality,alpha=.10,draws=bootstrap_draws),
        'quality_gap_cluster_ci95':cluster_ci(rows,quality,alpha=.05,draws=bootstrap_draws),
        'descriptive_quality_match':abs(float(quality.mean()))<=TOL+1e-12,
        'statistical_equivalence_90ci':all(abs(v)<TOL for v in cluster_ci(rows,quality,alpha=.10,draws=bootstrap_draws)),
        'A2_minus_A1_exposure':float(a2gain.mean()),
        'audit_miss_count':miss_n,'float_audit_safe_count':safe_n,
        'audit_miss_rate_unconditional':miss_n/n,
        'audit_miss_rate_conditional':miss_n/safe_n if safe_n else None,
        'audit_miss_conditional_wilson95':wilson(miss_n,safe_n),
        'audit_miss_conditional_cluster_ci95':cluster_ratio_ci(rows,misses,safety,draws=bootstrap_draws),
        'audit_miss_unconditional_cluster_ci95':cluster_ci(rows,misses,draws=bootstrap_draws),
        'audit_misses_at_zero_clean_gate_margin':int(sum(m and r['gate_margin_zero'] for m,r in zip(misses,rows))),
        'audit_misses_with_A2_boundary_tie':int(sum(m and r['A2_candidate_boundary_tie'] for m,r in zip(misses,rows))),
        'tie_at_clean_gate_fraction':float(np.mean([r['gate_margin_zero'] for r in rows])),
        'same_candidate_tie_fraction':float(np.mean([r['A2_candidate_boundary_tie'] for r in rows])),
        'tie_sensitive_miss_count':int(sum((not r['same_attack_f32_exposed']) and
                (not r['A2_exposed']) and r['A2_exposed_tie_first'] for r in rows)),
        'same_top5_fraction':float(np.mean([r['base_top5_same_as_f32'] for r in rows]))}
