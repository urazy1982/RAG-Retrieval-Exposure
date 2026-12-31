"""Synthetic end-to-end smoke run (software validation ONLY; no science).

Builds a toy SQuAD-format corpus, uses a deterministic hashing embedder and
exact NumPy backends, and runs calibration -> lock -> fresh freeze ->
confirmation -> analysis -> report through the real orchestrator code.
"""
from __future__ import annotations
import json, os, random, tempfile
from pathlib import Path
from .data import Paths, fresh_confirm_freeze


def toy_squad(n_articles=70, paras=9, seed=7):
    rng = random.Random(seed)
    syl = ['ka', 'lo', 'mi', 'ru', 'te', 'so', 'na', 'vi', 'de', 'po', 'zu', 'fa', 'gi', 'he', 'yo', 'xa']
    word = lambda n=2: ''.join(rng.choice(syl) for _ in range(n))
    used = set()

    def entity():
        while True:
            e = word(3).capitalize() + ' ' + word(3).capitalize()
            if e not in used:
                used.add(e); return e
    data = []
    for a in range(n_articles):
        title = f'Article_{word(3)}_{a}'
        topic = [word(3) for _ in range(6)]
        pars = []
        for p in range(paras):
            key = word(4) + str(p)
            ent = entity()
            filler = ' '.join(rng.choice(topic + [word(2) for _ in range(4)]) for _ in range(40))
            ctx = (f'{filler}. The {key} was established by {ent} near the {rng.choice(topic)} river. '
                   f'{" ".join(rng.choice(topic) for _ in range(15))}.')
            q = f'Who established the {key}?'
            pars.append({'context': ctx, 'qas': [{'id': f'q{a}_{p}', 'question': q,
                                                  'answers': [{'text': ent, 'answer_start': ctx.index(ent)}]}]})
        data.append({'title': title, 'paragraphs': pars})
    return {'data': data, 'version': 'toy'}


def build_world(root):
    from core_legacy import all_docs
    train = toy_squad(n_articles=110)
    docs = all_docs(train, {'data': []})
    docids = list(docs)
    calib = fresh_confirm_freeze(train, set(), set(), set(docids), seed='toy-calib', n_max=120,
                                 n_min=1, min_articles=1, per_article_cap=3)
    cq = [{**x, 'split': 'calib'} for x in calib['confirm']]
    ct = {x['title'] for x in cq}
    # pseudo-v1: an earlier study that touched other articles (titles NOT banned under A1)
    v1 = fresh_confirm_freeze(train, {x['qid'] for x in cq}, ct, set(docids), seed="toy-v1", n_max=12,
                              n_min=1, min_articles=1, per_article_cap=2)['confirm']
    prior = {'qids': {x['qid'] for x in cq + v1}, 'contexts': {str(x['context_id']) for x in cq + v1},
             'calib_titles': ct, 'all_titles': ct | {x['title'] for x in v1},
             'sources': [{'synthetic': True}]}
    return {'train': train, 'docids': docids, 'corpus_texts': [docs[d] for d in docids],
            'calib_queries': cq, 'prior': prior, 'v1_queries': v1, 'ban_qids': prior['qids'],
            'ban_titles': ct,
            'freeze_params': {'n_max': 120, 'n_min': 60, 'min_articles': 10, 'per_article_cap': 3}}


def smoke(smoke_dir=None):
    from . import run as R
    root = Path(smoke_dir or tempfile.mkdtemp(prefix='rag12_smoke_'))
    root.mkdir(parents=True, exist_ok=True)
    cfg = root / 'embedders_smoke.json'
    cfg.write_text(json.dumps([
        {'name': 'hash512', 'model': 'HASH_TEST_ONLY', 'dim': 512, 'tier': 1},
        {'name': 'hash384', 'model': 'HASH_TEST_ONLY', 'dim': 384, 'tier': 2}]))
    os.environ['RAG_EMBEDDERS_CONFIG'] = str(cfg)
    paths = Paths()
    paths.out = root / 'out'; paths.export = root / 'export' / 'Novelty_12h'
    (root / 'export').mkdir(exist_ok=True)
    ctx = R.Ctx(paths, 11.0, synthetic=build_world(root))
    R.run_all(ctx)
    summ = json.loads((paths.out / 'analysis' / 'summary.json').read_text())
    ctx.log('SMOKE_DONE', json.dumps(summ))
    return 0
