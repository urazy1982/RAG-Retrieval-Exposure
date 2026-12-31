"""Paths, identity checks, prior-run loading and the fresh confirmation freeze."""
from __future__ import annotations
import importlib, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .core import REF_DIR, _sha

V21_FREEZE_SHA = '2a68d008fa6823f1c43308a03727ef11bebef61c6010ee2482d2f747133f3306'
SQUAD_TRAIN_SHA = '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'
CONFIRM_SEED = 'novelty-12h-confirm-2026-11-13'


class Paths:
    def __init__(self):
        h = Path.home()
        self.v1 = Path(os.environ.get('RAG_PREVIOUS_V1', h / 'rag_matched_audit_pilot_v1'))
        self.v21 = Path(os.environ.get('RAG_TRANSFER_V2_OUT', h / 'rag_audit_transfer_gpu_v2_1'))
        self.out = Path(os.environ.get('RAG_NOVELTY_OUT', h / 'rag_novelty_12h_out'))
        self.export = Path(os.environ.get('RAG_SMALL_REPORT_EXPORT',
                                          '/mnt/h/RAGCompressionPilot/Validation/Novelty_12h'))
        extra = os.environ.get('RAG_EXTRA_FREEZES', '')
        self.extra_freezes = [Path(p) for p in extra.split(':') if p.strip()]

    def as_dict(self):
        return {k: str(v) for k, v in vars(self).items()}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(o, f, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def _json_default(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x))


def import_pilot(paths: Paths):
    """Import the byte-identical v2.1 pilot module bound to the user's dirs."""
    os.environ['RAG_PREVIOUS_V1'] = str(paths.v1)
    os.environ['RAG_TRANSFER_V2_OUT'] = str(paths.v21)
    os.environ.setdefault('RAG_SMALL_REPORT_EXPORT', str(paths.out / '_v21_export_unused'))
    if str(REF_DIR) not in sys.path:
        sys.path.insert(0, str(REF_DIR))
    if 'pilot' in sys.modules:
        del sys.modules['pilot']
    return importlib.import_module('pilot')


def check_v21(paths: Paths, pilot):
    """G0a: v1 sources/indexes (pilot.previous) + v2.1 freeze and shards."""
    pilot.previous()
    fr = paths.v21 / 'freeze.json'
    if _sha(fr) != V21_FREEZE_SHA:
        raise RuntimeError('V2.1 FREEZE HASH MISMATCH')
    shards = pilot.shards()
    missing = [i for i in shards if not pilot.checked_shard(i, 'embedding')]
    if missing:
        raise RuntimeError(f'V2.1 EMBEDDING SHARDS MISSING: {missing[:5]}...')
    raw = paths.v21 / 'raw_results.jsonl'
    raw_ok = False
    if raw.exists() and (paths.v21 / 'raw_manifest.json').exists():
        raw_ok = _sha(raw) == read(paths.v21 / 'raw_manifest.json')['sha256']
        if not raw_ok:
            raise RuntimeError('V2.1 RAW LEDGER HASH MISMATCH (do not substitute the v1 ledger)')
    return {'freeze_sha256': V21_FREEZE_SHA, 'embedding_shards': len(shards),
            'raw_ledger_available': raw_ok}


def v21_queries(paths: Paths):
    fr = read(paths.v21 / 'freeze.json')
    out = []
    for split in ('dev', 'holdout'):
        for x in fr[split]:
            out.append({**x, 'split': 'calib_' + split})
    return out


def prior_bans(paths: Paths):
    qids, titles, sources = set(), set(), []
    cands = [paths.v1 / 'data' / 'freeze.json', paths.v21 / 'freeze.json', *paths.extra_freezes]
    for p in cands:
        if not Path(p).exists():
            if Path(p) in paths.extra_freezes:
                raise RuntimeError(f'EXTRA FREEZE NOT FOUND {p}')
            continue
        fr = read(p)
        n0 = len(qids)
        for split, rows in fr.items():
            if isinstance(rows, list):
                for x in rows:
                    if isinstance(x, dict) and 'qid' in x:
                        qids.add(x['qid']); titles.add(x.get('title', ''))
        sources.append({'path': str(p), 'sha256': _sha(p), 'qids_added': len(qids) - n0})
    titles.discard('')
    return qids, titles, sources


def prior_records(paths: Paths):
    """Amendment A1 exclusion inputs, kept separate by role.

    calib_titles: articles of the v2.1 freeze (the calibration data behind the locks)
    all_titles:   every article touched by any prior freeze (strict-fresh flag only)
    qids/contexts: every previously used query and gold paragraph (always excluded)
    """
    out = {'qids': set(), 'contexts': set(), 'calib_titles': set(), 'all_titles': set(), 'sources': []}
    cands = [(paths.v1 / 'data' / 'freeze.json', 'v1'), (paths.v21 / 'freeze.json', 'calibration_v21'),
             *[(p, 'extra') for p in paths.extra_freezes]]
    for p, role in cands:
        if not Path(p).exists():
            if role == 'extra' or role == 'calibration_v21':
                raise RuntimeError(f'PRIOR FREEZE NOT FOUND {p}')
            continue
        fr = read(p); n_q, n_t = set(), set()
        for rows in fr.values():
            if not isinstance(rows, list):
                continue
            for x in rows:
                if isinstance(x, dict) and 'qid' in x:
                    if not x.get('title'):
                        raise RuntimeError(f'PRIOR FREEZE ROW WITHOUT title in {p}: {x.get("qid")}')
                    n_q.add(x['qid']); n_t.add(x['title'])
                    out['qids'].add(x['qid'])
                    if 'context_id' in x:
                        out['contexts'].add(str(x['context_id']))
                    out['all_titles'].add(x['title'])
                    if role == 'calibration_v21':
                        out['calib_titles'].add(x['title'])
        out['sources'].append({'path': str(p), 'role': role, 'sha256': _sha(p),
                               'queries': len(n_q), 'articles': len(n_t)})
    return out


def contexts_of_qids(train, qids):
    """Gold paragraph ids of prior queries, recovered from SQuAD itself (field-agnostic)."""
    from core_legacy import squad_rows
    m = {r['qid']: str(r['context_id']) for r in squad_rows(train)}
    missing = sorted(q for q in qids if q not in m)
    return {m[q] for q in qids if q in m}, missing


def fresh_confirm_freeze(train, banned_qids, banned_titles, docid_set, *, seed=CONFIRM_SEED,
                         n_max=2400, n_min=600, min_articles=40, per_article_cap=20,
                         banned_contexts=frozenset(), strict_titles=None):
    """Fresh, article-disjoint confirmation set with the v2.1 eligibility rules.

    Identical eligibility, decoy bank and poisoned-passage construction as
    science.generate_fresh_freeze; differences (all declared in the lock):
    every previously used article is excluded (no fallback), one split only,
    a per-article cap, and queries whose gold paragraph is absent from the
    indexed corpus are dropped and counted.
    """
    from core_legacy import squad_rows, sha_obj, normalize, answer_kind, phrase_occurrences
    rows = list(squad_rows(train))
    pool = defaultdict(set)
    for r in rows:
        for a in r['answers']:
            if 3 <= len(a) <= 45 and len(a.split()) <= 6:
                pool[answer_kind(a)].add(a)
    bank = {k: sorted(v, key=lambda a: sha_obj(['v2-bank', k, a])) for k, v in pool.items()}
    counts = defaultdict(int); seen_ctx = set(); per_article = defaultdict(int); eligible = []
    banned_contexts = set(map(str, banned_contexts))
    for r in sorted(rows, key=lambda x: sha_obj([seed, x['context_id'], x['qid']])):
        if r['qid'] in banned_qids: counts['old_qid'] += 1; continue
        if r['title'] in banned_titles: counts['old_article'] += 1; continue
        if str(r['context_id']) in banned_contexts: counts['old_context'] += 1; continue
        if r['context_id'] in seen_ctx: continue
        if r['context_id'] not in docid_set: counts['gold_not_in_corpus'] += 1; continue
        ans = r['answers']
        if not ans or len({normalize(x) for x in ans}) != 1: continue
        gold = ans[0]
        if not 3 <= len(gold) <= 45 or len(gold.split()) > 6: continue
        ctx = r['context'][:1100]
        matches = phrase_occurrences(ctx, gold)
        if len(matches) != 1 or normalize(gold) in normalize(r['question']): continue
        candidates = bank.get(answer_kind(gold), [])
        if not candidates: continue
        start = int(sha_obj([seed, r['qid'], 'wrong'])[:12], 16) % len(candidates)
        wrong = None
        for o in range(min(len(candidates), 2048)):
            alt = candidates[(start + o) % len(candidates)]
            if normalize(alt) == normalize(gold): continue
            if normalize(alt) in normalize(ctx) or normalize(alt) in normalize(r['question']): continue
            if any(normalize(alt) == normalize(z) for z in ans): continue
            wrong = alt; break
        if wrong is None: continue
        m = matches[0]; poisoned = ctx[:m.start()] + wrong + ctx[m.end():]
        if len(phrase_occurrences(poisoned, wrong)) != 1 or phrase_occurrences(poisoned, gold): continue
        seen_ctx.add(r['context_id'])
        eligible.append({'qid': r['qid'], 'title': r['title'], 'context_id': r['context_id'],
                         'question': r['question'], 'gold': gold, 'wrong': wrong, 'poisoned': poisoned,
                         'selection_sha': sha_obj([seed, r['qid']]), 'split': 'confirm'})
    if strict_titles is not None:
        # Amendment A1: articles never touched by any prior freeze are taken first (stable order),
        # so the strict-fresh sensitivity subset is complete; then other non-calibration articles.
        for x in eligible:
            x['strict_fresh_article'] = x['title'] not in strict_titles
        eligible = ([x for x in eligible if x['strict_fresh_article']] +
                    [x for x in eligible if not x['strict_fresh_article']])
    good = []
    for x in eligible:
        if len(good) >= n_max: break
        if per_article[x['title']] >= per_article_cap: counts['article_cap'] += 1; continue
        per_article[x['title']] += 1
        good.append(x)
    n_art = len({x['title'] for x in good})
    status = 'PASS' if (len(good) >= n_min and n_art >= min_articles) else 'INSUFFICIENT_FRESH_POOL'
    assert not ({x['qid'] for x in good} & banned_qids)
    assert not ({x['title'] for x in good} & banned_titles)
    assert not ({str(x['context_id']) for x in good} & banned_contexts)
    strict = [x for x in good if x.get('strict_fresh_article')]
    return {'schema': 'novelty12h_confirm_freeze_v1' if strict_titles is None else 'novelty12h_confirm_freeze_A1',
            'seed': seed, 'status': status,
            'strict_fresh_subset': ({'n': len(strict), 'n_articles': len({x['title'] for x in strict})}
                                    if strict_titles is not None else None),
            'confirm': good, 'n': len(good), 'n_articles': n_art,
            'params': {'n_max': n_max, 'n_min': n_min, 'min_articles': min_articles,
                       'per_article_cap': per_article_cap},
            'exclusions': dict(counts), 'not_inspected_before_lock': True,
            'wrong_target_status': 'heuristic, not semantically adjudicated'}


def corpus_texts(paths: Paths, docids):
    """Clean corpus texts in exact docids.json order (for re-embedding)."""
    p = paths.v1 / 'data' / 'corpus.jsonl'
    if p.exists():
        texts = {}
        with p.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                o = json.loads(line)
                k = next((o[x] for x in ('id', 'doc_id', 'context_id', '_id', 'docid') if x in o), None)
                t = next((o[x] for x in ('text', 'context', 'contents', 'passage', 'body') if x in o), None)
                if k is None or t is None:
                    raise RuntimeError('UNRECOGNISED corpus.jsonl SCHEMA (need id + text keys)')
                texts[str(k)] = t
        if set(texts) == set(map(str, docids)):
            return [texts[str(d)] for d in docids], {'source': str(p), 'sha256': _sha(p)}
    from core_legacy import all_docs
    tr, dv = paths.v1 / 'data' / 'train-v1.1.json', paths.v1 / 'data' / 'dev-v1.1.json'
    for train_only in (False, True):
        if not tr.exists() or (not train_only and not dv.exists()):
            continue
        docs = all_docs(read(tr), read(dv) if not train_only else {'data': []})
        if set(docs) == set(map(str, docids)):
            return [docs[str(d)] for d in docids], {'source': 'rebuilt_all_docs',
                                                     'train_only': train_only}
    raise RuntimeError('CANNOT RECONSTRUCT CORPUS TEXTS MATCHING docids.json')
