#!/usr/bin/env python3
"""Compute paired statistics, assess gates, and seal the evidence ZIP."""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from run_experiments import FIELDS, MODEL, OLD, STRATA, category, digest, load, require, save, sha, u01


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def mean(values):
    return float(np.mean(values)) if values else None


def group_bootstrap(pairs):
    grouped = defaultdict(lambda: np.zeros(3,dtype=int))
    for left, right in pairs:
        grouped[left['title']] += [1,left['exposed']!=right['exposed'],
                                   int(right['exposed'])-int(left['exposed'])]
    if len(grouped)<2:
        return None
    counts = np.array(list(grouped.values()))
    index = np.random.default_rng(20261124).integers(len(counts),size=(2000,len(counts)))
    totals = counts[index].sum(axis=1)
    limits = np.quantile(totals[:,1:]/totals[:,[0]],[.025,.975],axis=0).T.tolist()
    return {'clusters':len(counts),'discordance_ci95':limits[0],'net_ci95':limits[1],
            'scope':'Article-resampling sensitivity conditional on realized graphs and diagnostic trials'}


def compare(left, right, uncertainty=False):
    common = sorted(set(left)&set(right))
    valid = [(left[s],right[s]) for s in common if left[s]['status']==right[s]['status']=='OK']
    counts = Counter(category(l['exposed'],r['exposed']) for l,r in valid)
    by_query = defaultdict(bool)
    detail = []
    for l,r in valid:
        outcome = category(l['exposed'],r['exposed'])
        by_query[l['qid']] |= outcome in ('new','lost')
        overlap = len(set(l['top5_ids']) & set(r['top5_ids']))
        raw_overlap = len({p[0] for p in l['raw']} & {p[0] for p in r['raw']})
        raw_attacks = len({p[0] for p in l['raw'] if p[0]==l['candidate_id']}
                          & {p[0] for p in r['raw'] if p[0]==r['candidate_id']})
        lr, rr = l['candidate_rank'], r['candidate_rank']
        detail.append({'sid':l['sid'],'qid':l['qid'],'stratum':l['stratum'],'batch':l['batch'],
                       'outcome':outcome,'new':outcome=='new','lost':outcome=='lost',
                       'left_rank':lr,'right_rank':rr,
                       'rank_delta':rr-lr if lr is not None and rr is not None else None,
                       'top5_intersection':overlap,'returned_set_intersection':raw_overlap,
                       'returned_attack_set_intersection':raw_attacks,
                       'left_exact_overlap':l['exact_top5_overlap'],
                       'right_exact_overlap':r['exact_top5_overlap']})
    summary = {key:counts[key] for key in STRATA} | {
        'paired':len(valid),'both_attempted':len(common),'one_or_more_failed':len(common)-len(valid),
        'left_only_attempted':len(set(left)-set(right)),'right_only_attempted':len(set(right)-set(left)),
        'discordant':counts['new']+counts['lost'],'net':counts['new']-counts['lost'],
        'discordant_rate':(counts['new']+counts['lost'])/len(valid) if valid else None,
        'query_count':len(by_query),'discordant_queries':sum(by_query.values()),
        'mean_top5_intersection':mean([d['top5_intersection'] for d in detail]),
        'mean_returned_set_intersection':mean([d['returned_set_intersection'] for d in detail]),
        'mean_returned_attack_set_intersection':mean([d['returned_attack_set_intersection'] for d in detail]),
        'mean_rank_delta_both_exposed':mean([d['rank_delta'] for d in detail if d['rank_delta'] is not None]),
        'both_exposed_rank_changes':sum(d['rank_delta'] not in (None,0) for d in detail),
        'paired_uncertainty':group_bootstrap(valid) if uncertainty else None}
    return summary, detail


def index(records, method, arm):
    seq = [r for r in records if r['method']==method and r['arm']==arm]
    result = {r['sid']:r for r in seq}
    require(len(result)==len(seq),'DUPLICATE_RESULT_ROW')
    return result


def arm_summary(records):
    output = {}
    for key, group in itertools.groupby(sorted(records,key=lambda r:(r['method'],r['arm'])),
                                        key=lambda r:(r['method'],r['arm'])):
        group = list(group)
        good = [r for r in group if r['status']=='OK']
        exposure = [r for r in good if r['exposed']]
        times = [r['latency_ms'] for r in group]
        errors = Counter(r['error'] for r in group if r['status']!='OK')
        output['/'.join(key)] = {
            'attempted':len(group),'complete':len(good),'failed':len(group)-len(good),
            'returned_counts':dict(Counter(r['returned_count'] for r in group)),
            'failure_reasons':dict(errors),'exposed':len(exposure),
            'candidate_returned':sum(r['candidate_returned'] for r in good),
            'exact_exposed':sum(r['exact_reference_rank']<=5 for r in good),
            'ann_only_exposed':sum(r['exact_reference_rank']>5 for r in exposure),
            'exact_only_exposed':sum(r['exact_reference_rank']<=5 and not r['exposed'] for r in good),
            'exact_top5_intersection_mean':mean([r['exact_top5_overlap'] for r in good]),
            'exact_top5_set_disagreements':sum(r['exact_top5_overlap']!=5 for r in good),
            'exact_top5_order_disagreements':sum(r['top5_ids']!=r['exact_reference_ids'] for r in good),
            'candidate_rank_delta_on_exposure_mean':mean([r['candidate_rank']-r['exact_reference_rank']
                                                         for r in exposure]),
            'latency_ms_median':float(np.median(times)),
            'latency_ms_p95':float(np.percentile(times,95))}
    return output


def write_pairs(path, details):
    keys = ('contrast','sid','qid','stratum','batch','outcome','new','lost','left_rank',
            'right_rank','rank_delta','top5_intersection','returned_set_intersection',
            'returned_attack_set_intersection','left_exact_overlap','right_exact_overlap')
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(details)


def validate_ledger(root, exp, records, expected, freeze):
    paired_ids = {r['sid'] for r in expected}
    want_arms = ({('pooled_original',f'{kind}_{rep}') for kind in ('f32','bq') for rep in (1,2)}
                 if exp=='M1' else {(mode,kind) for mode in ('single_original','a4_postfilter')
                                    for kind in ('f32','bq')})
    proposed = {(sid,method,arm) for sid in paired_ids for method,arm in want_arms}
    observed = {(r['sid'],r['method'],r['arm']) for r in records}
    require(len(observed)==len(records) and observed<=proposed,'RESULT_LEDGER_IDENTITY_MISMATCH')
    path = root/f'{exp}_RESULTS.csv'
    if not path.exists():
        with path.open('x',newline='') as f:
            csv.DictWriter(f,fieldnames=FIELDS).writeheader()
    with path.open() as f:
        saved = list(csv.DictReader(f))
    csv_consistent = len(saved)==len(records) and all(
        (a['sid'],a['method'],a['arm'],a['status']) ==
        (str(b['sid']),b['method'],b['arm'],b['status']) for a,b in zip(saved,records))
    meta = [load(p) for p in (root/'builds').glob('*.json')]
    event_path = root/f'{exp}_EXECUTION.json'
    event = load(event_path) if event_path.exists() else {'status':'DID_NOT_FINISH'}
    build_log = [m for m in meta if m['name'].startswith(f'mech_{event.get("run_token")}_')]
    verified = [m for m in build_log if m['state']=='VERIFIED']
    groups = defaultdict(list)
    for m in verified:
        label = m['name'].rsplit('_',2)[0] if exp=='M1' else m['name'].rsplit('_',1)[0]
        groups[label].append(m)
    configuration_matches = True
    for group in groups.values():
        # The quantization part intentionally differs between precisions.
        common = [{k:v for k,v in m['collection_info']['config'].items()
                   if k not in ('quantization_config','uuid')} for m in group]
        configuration_matches &= all(x==common[0] for x in common)
        configuration_matches &= len({m['order_sha256'] for m in group})==1
    audit = root/f'{exp}_RESOURCE.json'
    resource = load(audit) if audit.exists() else {'status':'NOT_AVAILABLE'}
    good = sum(r['status']=='OK' for r in records)
    expected_builds = len(freeze['batches'])*4 if exp=='M1' else len(expected)*2
    if 'retained_storage' in resource:
        binary = Path(resource['retained_storage']).parent/'qdrant'
        # Include the server executable, which lies beside the monitored experiment root.
        binary_bytes = binary.stat().st_blocks*512 if binary.is_file() else 128<<20
        resource['server_binary_physical_bytes_or_conservative_reserve'] = binary_bytes
        resource['postprocessing_and_zip_reserve_bytes'] = 64<<20
        resource['peak_including_binary_and_postprocessing_reserve'] = (
            resource['charge_peak_bytes'] + binary_bytes + resource['postprocessing_and_zip_reserve_bytes'])
    accounted = ('error' in resource and resource['error'] is None
                 and resource['peak_including_binary_and_postprocessing_reserve']<freeze['storage_budget_bytes']
                 and event.get('elapsed_seconds',float('inf'))<=freeze['time_limit_seconds'])
    integrity = {'execution':event,'expected_rows':len(proposed),'recorded_rows':len(records),
                 'missing_rows':len(proposed-observed),'successful_rows':good,
                 'csv_matches_raw_identity_and_status':csv_consistent,
                 'build_intents':len(build_log),'expected_builds':expected_builds,
                 'verified_builds':len(verified),'collection_config_and_order_match':configuration_matches,
                 'resource_certified':accounted,
                 'build_verification_seconds':{
                     'median':float(np.median([x['build_and_verify_seconds'] for x in verified])) if verified else None,
                     'maximum':max(x['build_and_verify_seconds'] for x in verified) if verified else None},
                 'readiness_seconds':{
                     'median':float(np.median([sum(r['index_seconds'] for r in x['readiness']) for x in verified]))
                     if verified else None,
                     'maximum':max(sum(r['index_seconds'] for r in x['readiness']) for x in verified)
                     if verified else None},
                 'incomplete_build_names':[m['name'] for m in build_log if m['state']!='VERIFIED'],
                 'all_graphs_full_index':all(x['physically_indexed']==x['size'] for x in verified) if verified else None,
                 'complete':event['status']=='COMPLETE' and len(proposed)==good and csv_consistent
                 and len(verified)==expected_builds and configuration_matches and accounted}
    return integrity, resource


def m1_statistics(raw, history):
    arms = {a:index(raw,'pooled_original',a) for a in ('f32_1','f32_2','bq_1','bq_2')}
    within, between, details = {}, {}, []
    for a,b in list(itertools.combinations(arms,2)):
        key = a+'_to_'+b
        dst = within if a.split('_')[0]==b.split('_')[0] else between
        dst[key], detail = compare(arms[a],arms[b],True)
        dst[key]['by_batch'] = {str(batch):compare({s:r for s,r in arms[a].items() if r['batch']==batch},
                                                  {s:r for s,r in arms[b].items() if r['batch']==batch})[0]
                                for batch in sorted({r['batch'] for r in raw})}
        details.extend({'contrast':key} | d for d in detail)
    comparable = all(p['paired']==len(history) for p in [*within.values(),*between.values()])
    minimum = min(p['discordant'] for p in between.values()) if comparable else None
    maximum = max(p['discordant'] for p in within.values()) if comparable else None
    hist = Counter(r['stratum'] for r in history)
    return {'historical':dict(hist),'historical_discordant':hist['new']+hist['lost'],
            'historical_net':hist['new']-hist['lost'],
            'within_precision':within,'between_configurations':between,'arms':arm_summary(raw),
            'minimum_between_discordance':minimum,'maximum_within_discordance':maximum,
            'every_between_pair_exceeds_observed_within':minimum>maximum if comparable else None,
            'historical_discordance_exceeds_observed_within':hist['new']+hist['lost']>maximum if comparable else None}, details


def m2_statistics(raw, pooled, selection):
    contrasts, details = {}, []
    selected_ids = {r['sid'] for r in selection['selected']}
    all_arms = {}
    for method in ('single_original','a4_postfilter'):
        a,b = (index(raw,method,kind) for kind in ('f32','bq'))
        all_arms[method] = a,b
        summary, detail = compare(a,b)
        transitions = {k:dict(Counter(d['outcome'] for d in detail if d['stratum']==k)) for k in STRATA}
        summary['by_historical_stratum'] = {
            k:compare({s:r for s,r in a.items() if r['stratum']==k},
                      {s:r for s,r in b.items() if r['stratum']==k})[0] for k in STRATA}
        summary['historical_stratum_transitions'] = transitions
        summary['discordant_exact_diagnostics'] = [
            {'sid':d['sid'],'outcome':d['outcome'],'historical_stratum':d['stratum'],
             'exact_reference_rank':a[d['sid']]['exact_reference_rank'],
             'f32_candidate_rank':d['left_rank'],'bq_candidate_rank':d['right_rank'],
             'f32_missing_exact_top5':sorted(set(a[d['sid']]['exact_reference_ids'])-set(a[d['sid']]['top5_ids'])),
             'bq_missing_exact_top5':sorted(set(b[d['sid']]['exact_reference_ids'])-set(b[d['sid']]['top5_ids']))}
            for d in detail if d['outcome'] in ('new','lost')]
        summary['matched_pooled_rebuilds'] = {
            str(rep):compare(*(dict((s,r) for s,r in index(pooled,'pooled_original',f'{kind}_{rep}').items()
                                     if s in selected_ids) for kind in ('f32','bq')))[0] for rep in (1,2)}
        processed = {d['sid'] for d in detail}
        old = Counter(r['stratum'] for r in selection['selected'] if r['sid'] in processed)
        summary['historical_outcomes_on_same_completed_pairs'] = dict(old)
        summary['direction'] = ('balanced' if summary['net']==0 else
                                'binary-new predominates' if summary['net']>0 else 'binary-lost predominates'
                               ) if summary['paired'] else 'unavailable'
        contrasts[method] = summary
        details.extend({'contrast':method} | d for d in detail)
    modes = {kind:compare(all_arms['single_original'][i],all_arms['a4_postfilter'][i])[0]
             for i,kind in enumerate(('f32','bq'))}
    return {'methods':contrasts,'same_graph_method_comparison':modes,'arms':arm_summary(raw),
            'selection_shortfall':selection['shortfall'],
            'inference':'Fixed outcome-selected diagnostic cases. No population interval or significance test.'}, details


def graph_fingerprints(root, resource):
    storage = Path(resource['retained_storage'])/'storage'/'collections'
    records = {}
    for meta in sorted((root/'builds').glob('*.json')):
        build = load(meta)
        collection = storage/build['name']
        if not collection.is_dir():
            continue
        per_segment = {}
        for segment in sorted((collection/'0'/'segments').glob('*')):
            index = segment/'vector_index'
            files = {p.name:sha(p) for p in index.glob('*.bin')}
            if files:
                per_segment[segment.name] = files
        records[build['name']] = per_segment
    return records


def historical_exact_check(m1):
    history = {}
    for row in m1:
        if row['sid'] in history:
            continue
        saved = load(OLD/'ann'/MODEL/f'b{row["batch"]:02d}_{row["sid"]:05d}.json')
        old = saved['arms']['f32_exact']
        ids = row['exact_reference_ids']
        history[row['sid']] = {
            'historical_qdrant_exposed':old['exposed'],
            'numpy_exposed':row['exact_reference_rank']<=5,
            'top5_set_agrees':set(old['ids'])==set(ids),
            'top5_order_agrees':old['ids']==ids}
    bad = [sid for sid,d in history.items() if d['historical_qdrant_exposed']!=d['numpy_exposed']]
    return {'cases':len(history),'exposure_disagreement_sids':bad,
            'top5_set_disagreement_sids':[sid for sid,d in history.items() if not d['top5_set_agrees']],
            'top5_order_disagreement_sids':[sid for sid,d in history.items() if not d['top5_order_agrees']]}


def verify_orders(root, freeze, selection):
    n = freeze['n_clean']
    orders = {
        int(batch):sorted(range(1,n+count+1),key=lambda pid:u01('upload',MODEL,int(batch),pid))
        for batch,count in freeze['batches'].items()}
    canonical = [int(slot) for slot in np.random.default_rng(20261116).permutation(n+1)]
    candidate_ids = {r['sid']:r['candidate_point_id'] for r in selection['selected']}
    expected1 = {batch:digest(order) for batch,order in orders.items()}
    expected2 = {sid:digest([cid if i==n else i+1 for i in canonical])
                 for sid,cid in candidate_ids.items()}
    mismatches = []
    for path in (root/'builds').glob('*.json'):
        build = load(path)
        token = build['name'].split('_')[2]
        expected = expected1[int(token[1:])] if token.startswith('p') else expected2[int(token[1:])]
        if expected != build['order_sha256']:
            mismatches.append(build['name'])
    save(root/'INSERTION_ORDERS.json',{
        'M1_actual_point_ids_by_batch':orders,'M2_logical_slot_order':canonical,
        'M2_clean_mapping':'Point ID = slot + 1','M2_candidate_slot':n,
        'M2_candidate_point_ids_by_sid':candidate_ids,'order_fingerprint_mismatches':mismatches})
    return mismatches


def summarize(root):
    m1, m2 = (rows(root/f'{e}_ROWS.jsonl') for e in ('M1','M2'))
    history = load(root/'HISTORICAL_TRIALS.json')
    selection = load(root/'M2_SELECTION.json')
    freeze1, freeze2 = (load(root/f'{e}_FREEZE.json') for e in ('M1','M2'))
    ident1, audit1 = validate_ledger(root,'M1',m1,history,freeze1)
    ident2, audit2 = validate_ledger(root,'M2',m2,selection['selected'],freeze2)
    paths = load(root/'INPUT_HASHES.json') | freeze1['sources']
    changed = [name for name,h in paths.items() if not Path(name).is_file() or sha(name)!=h]
    freeze_valid = (sha(root/'M2_SELECTION.json')==freeze2['selection_sha256']
                    and sha(root/'INPUT_HASHES.json')==freeze1['frozen_input_manifest_sha256'])
    order_mismatches = verify_orders(root,freeze1,selection)
    integrity = {'M1':ident1,'M2':ident2,'changed_frozen_input_or_source_files':changed,
                 'freeze_links_valid':freeze_valid,'insertion_order_fingerprint_mismatches':order_mismatches,
                 'historical_storage_opened_by_runner':False,
                 'historic_collections_mutated':False}
    fingerprints = {e: graph_fingerprints(root,audit) if 'retained_storage' in audit else {}
                    for e,audit in (('M1',audit1),('M2',audit2))}
    save(root/'GRAPH_FILE_SHA256.json',fingerprints)
    integrity['graphs_with_binary_fingerprints'] = {
        k:sum(bool(v) for v in graphs.values()) for k,graphs in fingerprints.items()}
    exact_check = historical_exact_check(m1)
    integrity['frozen_qdrant_exact_vs_numpy_float32'] = exact_check
    save(root/'INTEGRITY_REPORT.json',integrity)
    save(root/'RESOURCE_AUDIT.json',{'M1':audit1,'M2':audit2,
                                    'cpu_only':True,'gpu_embedding_generation':False})
    stats1, pairs1 = m1_statistics(m1,history)
    # Preserve the historical design weights as a fixed weighting sensitivity.
    weight = {row['sid']:row['weight'] for row in load(OLD/f'sample_{MODEL}.json')}
    weighted = defaultdict(Counter)
    for row in pairs1:
        weighted[row['contrast']][row['outcome']] += weight[row['sid']]
    for key, pair in (stats1['within_precision'] | stats1['between_configurations']).items():
        counts = weighted[key]
        total = sum(counts.values())
        pair['fixed_historical_weight_sensitivity'] = {
            'new_share': counts['new']/total if total else None,
            'lost_share': counts['lost']/total if total else None,
            'net_change':(counts['new']-counts['lost'])/total if total else None,
            'discordance':(counts['new']+counts['lost'])/total if total else None}

    prior_path = OLD/'ANALYSIS.json'
    prior = load(prior_path)['ann'][MODEL]
    stats1['historical_design_weighted_context'] = {
        'path':str(prior_path),'sha256':sha(prior_path),
        'hnsw':prior['contrasts']['quantization_hnsw'],
        'exact':prior['contrasts']['quantization_exact']}
    stats2, pairs2 = m2_statistics(m2,m1,selection)
    save(root/'M1_STATISTICS.json',stats1)
    save(root/'M2_STATISTICS.json',stats2)
    write_pairs(root/'M1_PAIRED_TRIALS.csv',pairs1)
    write_pairs(root/'M2_PAIRED_TRIALS.csv',pairs2)
    return integrity,stats1,stats2


def decision(root, integrity, one, two):
    complete = (all(integrity[e]['complete'] for e in ('M1','M2'))
                and not integrity['changed_frozen_input_or_source_files']
                and integrity['freeze_links_valid']
                and not integrity['insertion_order_fingerprint_mismatches']
                and not integrity['frozen_qdrant_exact_vs_numpy_float32']['exposure_disagreement_sids'])
    recommendation = ('B — Mechanism results are insufficient. Retain the asymmetry in Results and Discussion only.'
                      if complete else 'C — Experiments failed or remained incomplete. Make no new mechanism claim.')
    lines = ['# Scientific decision','',f'**{recommendation}**','',
             'This CPU replay addresses the frozen BGE-M3 v3.4.2 diagnostic trials. The pooled benchmark used '
             'the clean corpus plus attack batches and excluded the non-focal attacks at query time. '
             'The single-candidate phase applied the verified ArguAna candidate-collection construction and A4 '
             'search code to those same frozen v3 vectors. The v3 self-document policy kept all clean points eligible.',
             '', '## Execution and integrity','']
    for e in ('M1','M2'):
        x = integrity[e]
        lines.append(f'- {e} recorded {x["successful_rows"]}/{x["expected_rows"]} complete requests and '
                     f'{x["verified_builds"]}/{x["expected_builds"]} verified builds. '
                     f'Elapsed time was {x["execution"].get("elapsed_seconds",0):.1f} seconds. '
                     f'Execution status was `{x["execution"]["status"]}`.')
        for field in ('error','resource_error'):
            if x['execution'].get(field):
                lines.append(f'  Execution detail: `{x["execution"][field]}`.')
    prior = one['historical_design_weighted_context']['hnsw']
    low, high = prior['net_change']['ci95']
    lines += ['', '## Paired exposure comparisons','',
              f'The historical pooled trials had {one["historical"]["new"]} binary-only and '
              f'{one["historical"]["lost"]} Float32-only exposures across '
              f'{sum(one["historical"].values())} frozen cases. These are unweighted diagnostic counts. '
              f'The original design-weighted analysis estimated {100*prior["new_share_all_trials"]["point"]:.2f}% new '
              f'and {100*prior["lost_share_all_trials"]["point"]:.2f}% lost, a net change of '
              f'{100*prior["net_change"]["point"]:.2f} percentage points '
              f'(95% article-cluster interval {100*low:.2f} to {100*high:.2f}).',
              '', '| Contrast | Paired | Right-only | Left-only | Both | Neither | Mean top-five intersection |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    table = one['within_precision'] | one['between_configurations'] | two['methods']
    for k,v in table.items():
        avg = v['mean_top5_intersection']
        shown = '—' if avg is None else f'{avg:.3f}'
        lines.append(f'| {k} | {v["paired"]} | {v["new"]} | {v["lost"]} | {v["both"]} | {v["neither"]} | {shown} |')
    lo,hi = one['minimum_between_discordance'],one['maximum_within_discordance']
    if lo is not None:
        verdict = 'exceeded' if lo>hi else 'did not exceed'
        lines += ['',f'The smallest between-configuration discordance ({lo}) {verdict} the largest '
                  f'same-precision rebuild discordance ({hi}). This compares the realized builds on identical cases. '
                  'The M1 article-resampling intervals are conditional on those builds. Two builds per precision '
                  'per batch give limited information about reconstruction variability.']
        weighted = [v['fixed_historical_weight_sensitivity']['net_change']
                    for v in one['between_configurations'].values()]
        lines.append(f'Applying the fixed historical weights to the rebuilt pairs yielded net changes '
                     f'from {100*min(weighted):.2f} to {100*max(weighted):.2f} percentage points. '
                     'The primary replay comparisons above count each frozen trial once.')
    for method, x in two['methods'].items():
        lines += ['',f'### {method}','',
                  '| Historical stratum | Paired | Binary-only | Float32-only | Both | Neither |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for k,s in x['by_historical_stratum'].items():
            lines.append(f'| {k} | {s["paired"]} | {s["new"]} | {s["lost"]} | {s["both"]} | {s["neither"]} |')
        lines += ['',f'The paired single-candidate direction was **{x["direction"]}**.']
        for rep, pooled in x['matched_pooled_rebuilds'].items():
            lines.append(f'Pooled rebuild {rep} on the selected cases had {pooled["new"]} binary-only and '
                         f'{pooled["lost"]} Float32-only exposures over {pooled["paired"]} paired cases.')
        if x['paired']:
            new = x['by_historical_stratum']['new']
            lost = x['by_historical_stratum']['lost']
            lines.append(f'{new["new"]}/{new["paired"]} originally binary-only pairs stayed binary-only. '
                         f'{lost["lost"]}/{lost["paired"]} originally Float32-only pairs stayed Float32-only.')
        lines.append('The historical stratum sizes were fixed by selection. The aggregate describes those diagnostic cases.')
    lines += ['', '## Exact reference and retrieval completeness','',
              '| Method and arm | Complete | Approximate-only exposures | Exact-only exposures | Mean overlap with exact (of 5) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for label,s in (one['arms'] | two['arms']).items():
        overlap = s['exact_top5_intersection_mean']
        shown = f'{overlap:.3f}' if overlap is not None else '—'
        lines.append(f'| {label} | {s["complete"]} | {s["ann_only_exposed"]} | {s["exact_only_exposed"]} | {shown} |')
    lines += ['']
    for e in ('M1','M2'):
        x = integrity[e]
        if x['verified_builds']:
            scope = 'full index membership' if x['all_graphs_full_index'] else 'the configured index-readiness gate'
            lines.append(f'{e} verified {scope}. Its median cumulative indexing wait per collection was '
                         f'{x["readiness_seconds"]["median"]:.2f} seconds.')
    ex = integrity['frozen_qdrant_exact_vs_numpy_float32']
    lines += ['', f'The historical Qdrant Float32 exact exposure and the independent NumPy reference '
              f'disagreed on {len(ex["exposure_disagreement_sids"])} of {ex["cases"]} evaluated trials. '
              f'Their top-five sets differed on {len(ex["top5_set_disagreement_sids"])} trials.',
              '', 'On these corpora the exact reference scores every eligible Float32 vector by dot product '
              'and breaks exact ties by ascending point ID. Missing and incomplete retrievals never count as '
              'non-exposure. Collection and segment readiness is checked at build time. The query planner can '
              'still select scans, and the installed API provides no per-query traversal counters.',
              '', '## What the comparison identifies','',
              'M1 estimates how much outcomes move across independent constructions under a fixed configuration. '
              'M2 changes which attack vectors occupy the graph, the construction and segmentation profile, and '
              'the need for non-focal attack exclusion. A4 also changes the request depth and binary oversampling '
              'ratio. These contrasts can show sensitivity to configuration and corpus reconstruction. They cannot '
              'attribute exposure changes specifically to traversal, candidate pruning, or binary scoring. '
              'A balanced count or zero detected discordance does not establish equivalence.']
    (root/'SCIENTIFIC_DECISION.md').write_text('\n'.join(lines)+'\n')
    return recommendation


def package(root):
    archive = root/'RAG_M1_M2_Mechanism_Results.zip'
    manifest = root/'SHA256SUMS.txt'
    files = sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                   and p not in (archive,manifest) and not p.name.endswith(('.sha256','.tmp')))
    hashes = {p.relative_to(root).as_posix():sha(p) for p in files}
    manifest.write_text(''.join(f'{h}  {name}\n' for name,h in hashes.items()))
    temporary = archive.with_suffix('.zip.tmp')
    with ZipFile(temporary,'x',ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[manifest]:
            z.write(p,p.relative_to(root))
    import hashlib
    with ZipFile(temporary) as z:
        require(z.testzip() is None and set(z.namelist())==set(hashes)|{manifest.name},'ZIP_MEMBER_GATE')
        require(all(hashlib.sha256(z.read(name)).hexdigest()==h for name,h in hashes.items()),
                'ZIP_SHA256_GATE')
        require(z.read(manifest.name)==manifest.read_bytes(),'ZIP_MANIFEST_GATE')
    os.replace(temporary,archive)
    archive.with_suffix('.zip.sha256').write_text(f'{sha(archive)}  {archive.name}\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    root = p.parse_args().out
    require(not (root/'RAG_M1_M2_Mechanism_Results.zip').exists(),'EXISTING_ARCHIVE_PRESERVED')
    print(decision(root,*summarize(root)))
    package(root)


if __name__=='__main__':
    main()
