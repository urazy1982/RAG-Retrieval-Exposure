"""Orchestrator for the 12-hour novelty run.

python -m rag12.run all        # full pipeline (resumable; safe to re-run)
python -m rag12.run check      # G0 only (no GPU work)
python -m rag12.run analyze    # re-run analysis/report from existing ledgers
python -m rag12.run smoke      # synthetic end-to-end run (CPU, test backends)

Order (each step resumes from hash-checked shards):
  G0  check: reference code hashes, v1/v2.1 identities, environment
  C1  BGE-M3 calibration on v2.1 queries from EXISTING shards (CPU) + G0b exact
      reproduction vs pilot.score_shard and the v2.1 raw ledger + proposition gate
  G0c BGE-M3 re-embedding check (GPU) - required before fresh BGE-M3 embeddings
  L1  lock_bge-m3.json  (mechanical; before any confirmation data is scored)
  C2  tier-1 extra embedders: corpus + calibration embeddings, indexes, scoring, lock
  F   fresh article-disjoint confirmation freeze (all previous articles banned)
  X1  confirmation embed + score for tier-1 embedders (GPU)
  A   analysis + report (interim)
  T2  tier-2 embedders: calibration -> lock -> confirmation (only if budget remains)
  A   final analysis + report + small-file export
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np
from . import core
from .core import LS, _sha, verify_reference
from .data import (Paths, read, save, import_pilot, check_v21, v21_queries, prior_bans,
                   fresh_confirm_freeze, corpus_texts, SQUAD_TRAIN_SHA, prior_records,
                   contexts_of_qids, _json_default)
from .embed import (make_embedder, embed_corpus, embed_queryset, verify_reembedding,
                    BudgetExceeded, queryset_texts)
from .backends import FaissBackend, NumpyBackend, condition_names
from .score import score_queryset, load_ledger, reference_check
from . import analysis as A
from .report import write_report

PKG = Path(__file__).resolve().parents[2]
V21_CONDITIONS = ('f32', 'sq8', 'b256', 'b512', 'b1024')


class IntegrityStop(RuntimeError):
    pass


class Budget:
    """Wall-clock budget. Only the 'all' action starts (persists) the clock."""

    def __init__(self, state, hours, reserve_min=30, persist=True):
        if 'deadline' in state:
            self.deadline = state['deadline']
        else:
            self.deadline = time.time() + hours * 3600
            if persist:
                state['start'] = time.time(); state['deadline'] = self.deadline; state['hours'] = hours
        self.state, self.reserve = state, reserve_min * 60

    def remaining(self):
        return self.deadline - time.time()

    def check(self, tag=''):
        if self.remaining() < self.reserve:
            raise BudgetExceeded(f'BUDGET_RESERVE_REACHED during {tag}')


class Ctx:
    def __init__(self, paths, hours, synthetic=None, start_clock=True):
        self.paths, self.synthetic = paths, synthetic
        self._world = None
        paths.out.mkdir(parents=True, exist_ok=True)
        (paths.out / 'logs').mkdir(exist_ok=True)
        self.state_p = paths.out / 'run_state.json'
        self.state = read(self.state_p) if self.state_p.exists() else {'phases': {}, 'locks': {}}
        self.budget = Budget(self.state, hours, persist=start_clock)
        self.logf = (paths.out / 'logs' / 'run.log').open('a', encoding='utf-8')
        self.save_state()

    def log(self, *a):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
        print(line, flush=True); self.logf.write(line + '\n'); self.logf.flush()

    def save_state(self):
        save(self.state_p, self.state)

    def phase(self, name, status, **detail):
        ph = self.state['phases'].setdefault(name, {})
        ph.update(status=status, t=time.time(), **detail)
        self.save_state(); self.log('PHASE', name, status, json.dumps(detail, default=str)[:400])


def code_hashes():
    files = sorted((PKG / 'src' / 'rag12').rglob('*.py'))
    return {str(p.relative_to(PKG)): _sha(p) for p in files}


def specs():
    cfg = Path(os.environ.get('RAG_EMBEDDERS_CONFIG', PKG / 'config' / 'embedders.json'))
    return [s for s in json.loads(cfg.read_text()) if s.get('enabled', True)]


# ---------------------------------------------------------------- environment
def g0_check(ctx):
    info = {'reference_code': verify_reference(), 'paths': ctx.paths.as_dict(), 'code': code_hashes()}
    try:
        import torch
        info['torch'] = torch.__version__; info['cuda'] = bool(torch.cuda.is_available())
        if info['cuda']:
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception as e:
        info['torch'] = f'UNAVAILABLE {e}'; info['cuda'] = False
    for mod in ('faiss', 'sentence_transformers', 'transformers'):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:
            info[mod] = f'UNAVAILABLE {type(e).__name__}'
    if ctx.synthetic is None:
        if not info['cuda']:
            raise IntegrityStop('CUDA_NOT_AVAILABLE: refusing unattended GPU experiment')
        for required in ('faiss', 'sentence_transformers', 'transformers'):
            if str(info[required]).startswith('UNAVAILABLE'):
                raise IntegrityStop(f'MISSING_RUNTIME_DEPENDENCY: {required}')
        pilot = import_pilot(ctx.paths)
        info['v21'] = check_v21(ctx.paths, pilot)
        tr = ctx.paths.v1 / 'data' / 'train-v1.1.json'
        if _sha(tr) != SQUAD_TRAIN_SHA:
            raise IntegrityStop('SQUAD TRAIN HASH MISMATCH')
    save(ctx.paths.out / 'g0_check.json', info)
    ctx.phase('G0', 'PASS', cuda=info.get('cuda'))
    return info


# ---------------------------------------------------------------- world access
def world(ctx):
    """Corpus vectors/ids for the v2.1 (BGE-M3) world, or the synthetic world."""
    if ctx.synthetic is not None:
        return ctx.synthetic
    if ctx._world is None:
        v1 = ctx.paths.v1
        ctx._world = {'V_bge': np.load(v1 / 'doc.npy', mmap_mode='r'),
                      'docids': read(v1 / 'docids.json'),
                      'calib_queries': v21_queries(ctx.paths),
                      'train': read(v1 / 'data' / 'train-v1.1.json')}
    return ctx._world


def emb_dir(ctx, spec):
    return ctx.paths.out / spec['name']


def backend_for(ctx, spec, V=None, build=False):
    d = emb_dir(ctx, spec)
    if spec.get('reuse_v21'):
        return FaissBackend.load_physical(ctx.paths.v1, V21_CONDITIONS)
    names = condition_names(int(V.shape[1]))
    if ctx.synthetic is not None:
        return NumpyBackend(V, names)
    identity_p = d / 'index' / 'index_identity.json'
    Vhash = _sha(d / 'corpus' / 'corpus.npy')
    expected = {'corpus_sha256': Vhash, 'conditions': list(names), 'dim': int(V.shape[1])}
    if build or not all((d / 'index' / f'{n}.faiss').exists() for n in names):
        (d / 'index').mkdir(parents=True, exist_ok=True)
        be = FaissBackend.build(V, names, save_dir=d / 'index')
        expected['index_sha256'] = {n: _sha(d / 'index' / f'{n}.faiss') for n in names}
        save(identity_p, expected)
        return be
    if not identity_p.exists():
        raise IntegrityStop(f'INDEX_IDENTITY_MANIFEST_MISSING: {identity_p}')
    manifest = read(identity_p)
    if (any(manifest.get(k) != v for k, v in expected.items()) or
        any(manifest.get('index_sha256', {}).get(n) != _sha(d / 'index' / f'{n}.faiss') for n in names)):
        raise IntegrityStop(f'INDEX_IDENTITY_MISMATCH: {identity_p}')
    return FaissBackend.load_built(d / 'index', names)


def corpus_vectors(ctx, spec, emb=None):
    W = world(ctx)
    if spec.get('reuse_v21'):
        return W['V_bge'], W['docids']
    d = emb_dir(ctx, spec)
    texts = W['corpus_texts'] if ctx.synthetic is not None else corpus_texts(ctx.paths, W['docids'])[0]
    own = emb is None
    emb = emb or make_embedder(spec)
    V = embed_corpus(emb, texts, d / 'corpus', ctx.budget, log=ctx.log)
    if own:
        emb.close()
    return V, W['docids']


# ---------------------------------------------------------------- calibration
def calibrate(ctx, spec):
    name = spec['name']; d = emb_dir(ctx, spec); W = world(ctx)
    queries = W['calib_queries']
    if spec.get('reuse_v21'):
        pilot = import_pilot(ctx.paths)
        V, docids = W['V_bge'], W['docids']
        be = backend_for(ctx, spec)
        shard_files = [(i, pilot.shard_paths(i, 'embedding')[0]) for i in pilot.shards()]
        score_queryset(be, V, docids, queries, shard_files, d / 'calib_scores', ctx.budget, log=ctx.log)
        if 'G0b' not in ctx.state['phases'] or ctx.state['phases']['G0b'].get('status') != 'PASS':
            raw = ctx.paths.v21 / 'raw_results.jsonl'
            rep = reference_check(pilot, be, V, docids, queries, d / 'calib_scores',
                                  raw_ledger=raw if raw.exists() else None, log=ctx.log)
            save(ctx.paths.out / 'g0b_reference_check.json', rep)
            if not rep['pass']:
                ctx.phase('G0b', 'FAIL'); raise IntegrityStop('G0b: candidate-level scorer does not reproduce v2.1')
            ctx.phase('G0b', 'PASS', rows=sum(x['rows_compared'] for x in rep['sampled_shards']),
                      raw=rep['raw_ledger'])
    else:
        emb = make_embedder(spec)
        try:
            V, docids = corpus_vectors(ctx, spec, emb)
            be = backend_for(ctx, spec, V, build=False)
            save(d / 'backend_identity.json', {**be.identity, 'ntotal': be.ntotal(), 'embedder': emb.identity})
            files = embed_queryset(emb, queries, d / 'calib_emb', ctx.budget, log=ctx.log)
        finally:
            emb.close()
        score_queryset(be, V, docids, queries, files, d / 'calib_scores', ctx.budget, log=ctx.log)
    led = load_ledger(sorted((d / 'calib_scores').glob('*.npz')))
    pg = A.proposition_gate(led)
    save(d / 'calib_proposition_gate.json', pg)
    if not pg['pass']:
        raise IntegrityStop(f'PROPOSITION/REFERENCE GATE FAILED for {name}: {pg}')
    ctx.phase(f'C:{name}', 'PASS', queries=len(queries), proposition=pg)
    return led, [q['title'] for q in queries]


def lock(ctx, spec, led, titles):
    name = spec['name']; p = ctx.paths.out / 'locks' / f'lock_{name}.json'
    if p.exists():
        if ctx.state['locks'].get(name) != _sha(p):
            raise IntegrityStop(f'LOCK FILE CHANGED AFTER CREATION: {p}')
        existing = read(p)
        actual = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if existing.get('embedder_spec_sha256') != actual:
            raise IntegrityStop(f'LOCK_MODEL_SPEC_CHANGED: {p}')
        if existing.get('code_sha256') == code_hashes():
            return existing
        return relock(ctx, spec, led, titles, p, existing, actual)
    lk = A.make_lock(name, led, titles, calib_dir=emb_dir(ctx, spec) / 'calib_scores',
                     code_hashes=code_hashes(), freeze_params=FREEZE_PARAMS)
    lk['embedder_spec_sha256'] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    save(p, lk); ctx.state['locks'][name] = _sha(p); ctx.save_state()
    ctx.phase(f'L:{name}', 'LOCKED', primary=lk['primary'], L_match=lk['L_match_ci90'])
    return lk


LOCK_DECISION_FIELDS = ('calibration_ledger_fingerprint', 'calibration_queries', 'k', 'L_grid',
                        'tol_clean_equivalence', 'delta1', 'vendor_default_L', 'L_match_ci90', 'primary',
                        'tau_abs_f32_margin_pure_binary', 'tau_quantile', 'capture_min', 'bootstrap',
                        'candidate_sets', 'confirm_freeze_params', 'decision_rules')


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=_json_default))


def confirmation_data_exists(ctx, only=None):
    for spec in ([only] if only else specs()):
        for sub in ('confirm_emb', 'confirm_scores'):
            d = emb_dir(ctx, spec) / sub
            if d.exists() and any(d.iterdir()):
                return str(d)
    return None


def relock(ctx, spec, led, titles, p, existing, spec_sha):
    """Code changed after locking (amendment A1). Allowed only if no confirmation data exists
    for this embedder AND the mechanical re-derivation reproduces every decision field."""
    name = spec['name']
    hit = confirmation_data_exists(ctx, only=spec)
    if hit:
        raise IntegrityStop(f'LOCK_CODE_CHANGED_AFTER_CONFIRMATION_DATA: {hit}')
    new = A.make_lock(name, led, titles, calib_dir=emb_dir(ctx, spec) / 'calib_scores',
                      code_hashes=code_hashes(), freeze_params=FREEZE_PARAMS)
    new['embedder_spec_sha256'] = spec_sha
    diff = [k for k in LOCK_DECISION_FIELDS if _norm(existing.get(k)) != _norm(new.get(k))]
    if diff:
        raise IntegrityStop(f'LOCK_REDERIVATION_DIFFERS for {name}: {diff}')
    old_sha = _sha(p)
    arch = p.with_name(f'lock_{name}.superseded_{old_sha[:12]}.json')
    os.replace(p, arch)
    new['supersedes'] = {'file': arch.name, 'sha256': old_sha, 'created_utc': existing.get('created_utc'),
                         'reason': 'Amendment A1 changed code (confirmation sampling frame only); '
                                   'all decision fields re-derived identically from the same calibration ledger',
                         'fields_verified_identical': list(LOCK_DECISION_FIELDS)}
    save(p, new)
    ctx.state['locks'][name] = _sha(p)
    ctx.state.setdefault('lock_history', []).append({'embedder': name, 'superseded': old_sha, 'new': _sha(p)})
    ctx.save_state()
    ctx.phase(f'L:{name}', 'RELOCKED_IDENTICAL', primary=new['primary'], L_match=new['L_match_ci90'])
    return new


def g0c(ctx, spec):
    """Re-embedding must reproduce stored v2.1 vectors before fresh BGE-M3 work."""
    key = f'G0c:{spec["name"]}'
    if ctx.state['phases'].get(key, {}).get('status') == 'PASS':
        return True
    pilot = import_pilot(ctx.paths); W = world(ctx)
    emb = make_embedder(spec)
    try:
        qs = W['calib_queries'][:2]
        _, ta = queryset_texts(qs)
        with np.load(pilot.shard_paths(0, 'embedding')[0]) as z:
            ref_a = z['a'][:2].reshape(-1, z['a'].shape[-1])
        r1 = verify_reembedding(emb, ta[:64], ref_a[:64])
        rep = {'candidates': r1}
        try:
            texts, src = corpus_texts(ctx.paths, W['docids'])
            sel = np.linspace(0, len(texts) - 1, 32).astype(int)
            rep['corpus'] = {**verify_reembedding(emb, [texts[i] for i in sel], W['V_bge'][sel]), 'source': src}
        except Exception as e:
            rep['corpus'] = {'pass': False, 'error': f'{type(e).__name__}: {e}'}
    finally:
        emb.close()
    ok = bool(rep['candidates']['pass'] and rep['corpus'].get('pass') is True)
    save(ctx.paths.out / f'g0c_{spec["name"]}.json', rep)
    ctx.phase(key, 'PASS' if ok else 'FAIL', **{k: v.get('min_cosine') for k, v in rep.items() if isinstance(v, dict)})
    return ok


# ---------------------------------------------------------------- confirmation
EXPLORATORY_MIN = {'n': 200, 'articles': 20}   # below PASS but still worth scoring, labelled exploratory
FREEZE_PARAMS = {'n_max': int(os.environ.get('RAG_CONFIRM_MAX', 2400)), 'n_min': 600,
                 'min_articles': 40, 'per_article_cap': 20}


FREEZE_FILE = 'confirm_freeze_A1.json'          # amendment A1 (see docs/PROTOCOL.md section 9)
SUPERSEDED_FREEZE = 'confirm_freeze.json'       # v2.4 strict-article freeze: never scored, kept as record


def confirm_freeze(ctx):
    p = ctx.paths.out / FREEZE_FILE
    if p.exists():
        if ctx.state.get('confirm_freeze_A1_sha') != _sha(p):
            raise IntegrityStop('CONFIRM FREEZE (A1) CHANGED')
        return read(p)
    if not ctx.state['locks']:
        raise IntegrityStop('NO LOCK EXISTS: confirmation freeze must follow at least one lock')
    hit = confirmation_data_exists(ctx)
    if hit:
        raise IntegrityStop(f'CONFIRMATION DATA ALREADY EXISTS ({hit}); amendment A1 must precede any '
                            'confirmation embedding or scoring')
    W = world(ctx)
    rec = W['prior'] if ctx.synthetic is not None else prior_records(ctx.paths)
    params = W.get('freeze_params', FREEZE_PARAMS) if ctx.synthetic is not None else FREEZE_PARAMS
    q_ctx, missing = contexts_of_qids(W['train'], rec['qids'])
    contexts = set(rec['contexts']) | q_ctx
    fr = fresh_confirm_freeze(W['train'], set(rec['qids']), set(rec['calib_titles']),
                              set(map(str, W['docids'])), banned_contexts=contexts,
                              strict_titles=set(rec['all_titles']), **params)
    old = ctx.paths.out / SUPERSEDED_FREEZE
    fr['amendment'] = {
        'id': 'A1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'rule': 'exclude calibration (v2.1) articles + every prior query id + every prior gold paragraph; '
                'articles touched only by v1/extra freezes are eligible with new paragraphs',
        'thresholds_unchanged': params,
        'strict_fresh_subset_rule': 'articles never touched by any prior freeze, selected first; '
                                    'reported as a pre-declared sensitivity analysis',
        'superseded_freeze': ({'file': old.name, 'sha256': _sha(old), 'n': read(old).get('n'),
                               'scored': False} if old.exists() else None),
        'confirmation_outcomes_observed_before_amendment': False,
        'prior_sources': rec.get('sources'), 'calibration_articles_excluded': len(rec['calib_titles']),
        'prior_articles_total': len(rec['all_titles']), 'prior_contexts_excluded': len(contexts),
        'prior_qids_not_in_squad_train': len(missing)}
    save(p, fr); ctx.state['confirm_freeze_A1_sha'] = _sha(p); ctx.save_state()
    ctx.phase('F', fr['status'], n=fr['n'], articles=fr['n_articles'], strict=fr['strict_fresh_subset'],
              exclusions=fr['exclusions'])
    return fr


def confirm(ctx, spec, fr):
    name = spec['name']; d = emb_dir(ctx, spec)
    lp = ctx.paths.out / 'locks' / f'lock_{name}.json'
    if not lp.exists() or ctx.state['locks'].get(name) != _sha(lp):
        raise IntegrityStop(f'NO VALID LOCK FOR {name}; refusing to score confirmation data')
    if fr['status'] != 'PASS' and ctx.synthetic is None and not usable_exploratory(fr):
        raise IntegrityStop('FRESH_POOL_TOO_SMALL_EVEN_FOR_EXPLORATORY_SCORING')
    queries = fr['confirm']
    emb = make_embedder(spec)
    try:
        if spec.get('reuse_v21'):
            V, docids = world(ctx)['V_bge'], world(ctx)['docids']
        else:
            V, docids = corpus_vectors(ctx, spec, emb)
        files = embed_queryset(emb, queries, d / 'confirm_emb', ctx.budget, log=ctx.log)
    finally:
        emb.close()
    be = backend_for(ctx, spec, V)
    score_queryset(be, V, docids, queries, files, d / 'confirm_scores', ctx.budget, log=ctx.log)
    ctx.phase(f'X:{name}', 'SCORED', queries=len(queries))


def usable_exploratory(fr):
    return fr['n'] >= EXPLORATORY_MIN['n'] and fr['n_articles'] >= EXPLORATORY_MIN['articles']


def complete(dirp, n):
    """Fail closed on torn or modified score shards; don't count names alone."""
    d = Path(dirp)
    if not d.exists():
        return False
    expected_names = {f'{i:05d}.npz' for i in range(0, n, 20)}
    present = {p.name for p in d.glob('*.npz')}
    if not present <= expected_names:
        raise IntegrityStop(f'SCORE_SHARD_SET_MISMATCH (unexpected shard names): {d}')
    if present != expected_names:
        return False          # partially scored (budget stop / interruption): resumable, not corrupt
    for i in range(0, n, 20):
        fp = d / f'{i:05d}.npz'; mp = d / f'{i:05d}.json'
        if not mp.exists():
            raise IntegrityStop(f'SCORE_SHARD_MANIFEST_MISSING: {mp}')
        meta = read(mp)
        if meta.get('sha256') != _sha(fp) or meta.get('index') != i or meta.get('n') != min(20, n-i):
            raise IntegrityStop(f'SCORE_SHARD_INTEGRITY_FAILURE: {fp}')
    return True


# ---------------------------------------------------------------- analysis
def analyze_all(ctx):
    out = ctx.paths.out / 'analysis'; out.mkdir(exist_ok=True)
    fr_p = ctx.paths.out / FREEZE_FILE
    fr = read(fr_p) if fr_p.exists() else None
    W = world(ctx)
    results = {}
    for spec in specs():
        name = spec['name']; d = emb_dir(ctx, spec); res = {}
        if complete(d / 'calib_scores', len(W['calib_queries'])):
            led = load_ledger(sorted((d / 'calib_scores').glob('*.npz')))
            titles = [q['title'] for q in W['calib_queries']]
            res['calibration_exploratory'] = A.table(led, titles)
            res['calibration_g3_query_stuffing'] = A.table(led, titles, 'g3_query_stuffing')
        lp = ctx.paths.out / 'locks' / f'lock_{name}.json'
        if fr and lp.exists() and complete(d / 'confirm_scores', fr['n']):
            if ctx.state['locks'].get(name) != _sha(lp):
                raise IntegrityStop(f'LOCK CHANGED {name}')
            lk = read(lp)
            led = load_ledger(sorted((d / 'confirm_scores').glob('*.npz')))
            titles = [q['title'] for q in fr['confirm']]
            res['lock'] = lk
            res['confirm_verdicts'] = A.verdicts(lk, led, titles)
            res['confirm_table'] = A.table(led, titles)
            res['confirm_g3_query_stuffing'] = A.table(led, titles, 'g3_query_stuffing')
            res['confirm_status'] = 'CONFIRMATORY' if fr['status'] == 'PASS' else 'UNDERPOWERED_FRESH_POOL'
            mask = np.array([bool(q.get('strict_fresh_article')) for q in fr['confirm']])
            if mask.any():
                sub_led = {k: v[mask] for k, v in led.items()}
                sub_t = [t for t, m in zip(titles, mask) if m]
                res['strict_fresh_sensitivity'] = {
                    'label': 'PRE-DECLARED SENSITIVITY: articles never touched by any prior freeze '
                             '(descriptive; below confirmatory size)',
                    'n': int(mask.sum()), 'n_articles': len(set(sub_t)),
                    'verdicts': A.verdicts(lk, sub_led, sub_t)}
        results[name] = res
        save(out / f'{name}.json', res)
    h1 = {n: r['confirm_verdicts']['H1'] for n, r in results.items() if 'confirm_verdicts' in r}
    summary = {'H1_by_embedder': h1,
               'REPLICATION': ('REPLICATED' if sum(v == 'SUPPORTED' for v in h1.values()) >= 2 else
                               'NOT_REPLICATED' if len(h1) >= 2 else 'SINGLE_EMBEDDER'),
               'freeze': {k: fr[k] for k in ('status', 'n', 'n_articles', 'exclusions')} if fr else None}
    save(out / 'summary.json', summary)
    write_report(ctx.paths.out, results, summary, ctx.state)
    ctx.phase('A', 'DONE', **summary)
    return results, summary


def export(ctx):
    dst = ctx.paths.export
    if not dst.parent.exists():
        ctx.log('EXPORT_SKIPPED (no export dir parent):', dst); return
    dst.mkdir(parents=True, exist_ok=True)
    out = ctx.paths.out
    for p in [out / 'run_state.json', out / 'g0_check.json', out / 'g0b_reference_check.json',
              out / 'REPORT.md', *out.glob('g0c_*.json'), *(out / 'locks').glob('*.json'),
              *(out / 'analysis').glob('*.json'), *(out / 'analysis').glob('*.csv'), out / 'logs' / 'run.log']:
        if p.exists():
            shutil.copy2(p, dst / p.name)
    ctx.log('SMALL_REPORT_EXPORT', dst)


# ---------------------------------------------------------------- pipeline
def run_all(ctx):
    g0_check(ctx)
    cuda = read(ctx.paths.out / 'g0_check.json').get('cuda') or ctx.synthetic is not None
    tier1 = [s for s in specs() if s.get('tier', 1) == 1]
    tier2 = [s for s in specs() if s.get('tier', 1) == 2]
    ok_confirm = {}

    def calib_and_lock(spec):
        try:
            led, titles = calibrate(ctx, spec)
            lock(ctx, spec, led, titles)
            if spec.get('reuse_v21') and ctx.synthetic is None:
                ok_confirm[spec['name']] = cuda and g0c(ctx, spec)
            else:
                ok_confirm[spec['name']] = bool(cuda)
        except IntegrityStop:
            raise
        except BudgetExceeded as e:
            ctx.phase(f'C:{spec["name"]}', 'BUDGET_STOP', error=str(e)); ok_confirm[spec['name']] = False
        except Exception as e:
            ctx.phase(f'C:{spec["name"]}', 'ERROR', error=f'{type(e).__name__}: {e}',
                      tb=traceback.format_exc()[-1500:]); ok_confirm[spec['name']] = False

    def do_confirm(spec, fr):
        if not ok_confirm.get(spec['name']):
            ctx.phase(f'X:{spec["name"]}', 'SKIPPED_PREREQUISITE'); return
        try:
            confirm(ctx, spec, fr)
        except IntegrityStop:
            raise
        except BudgetExceeded as e:
            ctx.phase(f'X:{spec["name"]}', 'BUDGET_STOP', error=str(e))
        except Exception as e:
            ctx.phase(f'X:{spec["name"]}', 'ERROR', error=f'{type(e).__name__}: {e}',
                      tb=traceback.format_exc()[-1500:])

    for s in tier1:
        calib_and_lock(s)
    primary = tier1[0]['name']
    if not ok_confirm.get(primary):
        ctx.phase('RUN', 'INCOMPLETE_PRIMARY_PREREQUISITE', readiness=ok_confirm)
        analyze_all(ctx); export(ctx)
        return None
    fr = confirm_freeze(ctx)
    if fr['status'] != 'PASS' and ctx.synthetic is None:
        if not usable_exploratory(fr):
            ctx.phase('RUN', 'INCOMPLETE_FRESH_POOL', fresh_status=fr['status'], n=fr['n'])
            analyze_all(ctx); export(ctx)
            return None
        ctx.phase('F', 'EXPLORATORY_ONLY', n=fr['n'], articles=fr['n_articles'],
                  note='fresh pool below confirmatory minimum; verdicts are labelled UNDERPOWERED')
    for s in tier1:
        do_confirm(s, fr)
    analyze_all(ctx); export(ctx)
    tier1_scored = {s['name']: ctx.state['phases'].get(f'X:{s["name"]}', {}).get('status') == 'SCORED'
                    for s in tier1}
    if not tier1_scored[primary]:
        ctx.phase('RUN', 'INCOMPLETE_PRIMARY_CONFIRM', scored=tier1_scored)
        return None
    for s in tier2:
        if ctx.budget.remaining() < 2.5 * 3600:
            ctx.phase(f'T2:{s["name"]}', 'SKIPPED_BUDGET', remaining_h=ctx.budget.remaining() / 3600); continue
        calib_and_lock(s); do_confirm(s, fr)
    res = analyze_all(ctx); export(ctx)
    all_scored = all(ctx.state['phases'].get(f'X:{s["name"]}', {}).get('status') == 'SCORED' for s in tier1)
    status = ('COMPLETE' if all_scored and (fr['status'] == 'PASS' or ctx.synthetic is not None)
              else 'COMPLETE_EXPLORATORY' if all_scored else 'PARTIAL_SECONDARY_EMBEDDER_MISSING')
    ctx.phase('RUN', status, remaining_h=round(ctx.budget.remaining() / 3600, 2), scored=tier1_scored)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['all', 'check', 'analyze', 'smoke'])
    ap.add_argument('--hours', type=float, default=float(os.environ.get('RAG_RUN_HOURS', 11.0)))
    ap.add_argument('--smoke-dir', default=None)
    ap.add_argument('--new-deadline', action='store_true',
                    help='start a fresh wall-clock budget (completed shards are still reused)')
    a = ap.parse_args(argv)
    if a.action == 'smoke':
        from .synthetic import smoke
        return smoke(a.smoke_dir)
    if a.new_deadline:
        sp = Paths().out / 'run_state.json'
        if sp.exists():
            st = read(sp); st.pop('deadline', None); st.pop('start', None); save(sp, st)
    ctx = Ctx(Paths(), a.hours, start_clock=(a.action == 'all'))
    ctx.log('START', a.action, 'deadline_in_h', round(ctx.budget.remaining() / 3600, 2))
    try:
        if a.action == 'check':
            g0_check(ctx)
        elif a.action == 'analyze':
            analyze_all(ctx); export(ctx)
        else:
            run_all(ctx)
            if ctx.state['phases'].get('RUN', {}).get('status') != 'COMPLETE':
                ctx.log('RUN_PARTIAL: no complete tier-1 confirmation; nonzero exit')
                return 3
    except IntegrityStop as e:
        ctx.phase('STOP', 'INTEGRITY_STOP', error=str(e)); export(ctx); ctx.log('INTEGRITY_STOP', e)
        return 2
    except Exception as e:
        ctx.phase('STOP', 'ERROR', error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-2000:])
        ctx.log('FAILED', f'{type(e).__name__}: {e}  (see run_state.json / logs/run.log)')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
