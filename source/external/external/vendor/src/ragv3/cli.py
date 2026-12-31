from __future__ import annotations
import argparse, os, shutil, sys, traceback
from pathlib import Path
from .common import Deadline, load, save, sha, require, stage_status
from .prepare import build, MODELS, read_lock
from .analysis import analyze

EXPECTED_QDRANT = os.environ.get('RAG_QDRANT_EXPECTED_VERSION', '1.15.5')


def paths():
    home = Path.home()
    return (Path(os.environ.get('RAG_PREVIOUS_V1', home / 'rag_matched_audit_pilot_v1')),
            Path(os.environ.get('RAG_NOVELTY_V2_OUT', home / 'rag_novelty_12h_v2_4_out')),
            Path(os.environ.get('RAG_V3_OUT', home / 'rag_novelty_14h_v3_3_out')))


def preflight(need_qdrant=True, need_gpu=True):
    v1, v2, out = paths()
    require(out.resolve() != v2.resolve(), 'RAG_V3_OUT MUST NOT BE THE v2.5 OUTPUT DIRECTORY')
    req = [v1 / 'docids.json', v1 / 'doc.npy', v2 / 'confirm_freeze_A1.json']
    for mod in MODELS:
        if mod != 'bge-m3': req.append(v2 / mod / 'corpus' / 'corpus.npy')
        req += [v2 / mod / 'confirm_scores' / '00000.npz', v2 / mod / 'confirm_emb' / '00000.npz',
                v2 / 'locks' / f'lock_{mod}.json']
    missing = [str(p) for p in req if not p.is_file()]
    require(not missing, 'MISSING_RAW_V2_INPUTS (27-file SMALL REPORT EXPORT IS INSUFFICIENT): ' + repr(missing))
    for mod in MODELS: print('LOCK', mod, read_lock(v2, mod))
    from rag12.core import verify_reference
    print('V21_VENDORED_SOURCE_HASHES', verify_reference())
    if need_qdrant:
        from qdrant_client import QdrantClient
        from .qdrant_run import server_version
        url = os.environ.get('RAG_QDRANT_URL', 'http://localhost:6333')
        QdrantClient(url=url, timeout=15).get_collections()
        ver = server_version(url); print('QDRANT', ver)
        require(ver.get('version') == EXPECTED_QDRANT,
                f'QDRANT_SERVER_VERSION {ver.get("version")} != expected {EXPECTED_QDRANT} (set RAG_QDRANT_EXPECTED_VERSION deliberately to change)')
    if need_gpu:
        import torch
        require(torch.cuda.is_available(), 'GPU_NOT_AVAILABLE')
        print('GPU', torch.cuda.get_device_name(0))
    print('PREFLIGHT_PASS', v1, v2, out)


def export_small(out):
    src = Path(out)
    dst = Path(os.environ.get('RAG_SMALL_REPORT_EXPORT', '/mnt/h/RAGCompressionPilot/Validation/Novelty_14h_v3_4'))
    dst.mkdir(parents=True, exist_ok=True)
    items = ['smoke_qdrant.json', 'smoke_collection_f32.json', 'smoke_collection_bq.json', 'input_freeze.json', 'generation_freeze.json', 'generation_model.json', 'ANALYSIS.json', 'REPORT.md',
             'deadline.json', 'stage_status.json', 'qdrant_server.json', 'qdrant_container_image.json',
             'generation_adjudication_blind.csv', 'generation_adjudication_key.csv', 'run.log']
    items += [p.name for p in src.glob('ann_gates_*.json')] + [p.name for p in src.glob('collection_*.json')]
    for item in items:
        p = src / item
        if p.exists(): shutil.copy2(p, dst / item)
    for section in ('ann', 'ann_clean', 'generation', 'nullcontrol'):
        d = src / section
        if d.exists():
            for p in d.rglob('*'):
                if p.is_file() and '_cache' not in p.parts and p.suffix in ('.json', '.npz'):
                    t = dst / p.relative_to(src); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, t)
    print('SMALL_REPORT_EXPORT', dst, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['preflight', 'smoke', 'prepare', 'nullcontrol', 'ann', 'generation', 'analyze', 'all'])
    ap.add_argument('--hours', type=float, default=13.0)
    ap.add_argument('--batch-cap', type=int, default=300)
    ap.add_argument('--ef', type=int, default=128)
    ap.add_argument('--no-generation', action='store_true')
    ap.add_argument('--no-nullcontrol', action='store_true')
    ap.add_argument('--min-confirm', type=int, default=600, help=argparse.SUPPRESS)  # synthetic smoke tests only
    args = ap.parse_args()
    v1, v2, out = paths()
    if args.phase == 'preflight':
        preflight(need_gpu=not args.no_generation); return 0
    if args.phase == 'smoke':
        from .smoke import run as smoke
        rep = smoke(out, generation=not args.no_generation)
        print('SMOKE_STATUS', rep['status'], flush=True)
        return 0 if rep['status'] == 'PASS' else 5
    if args.phase == 'analyze':
        analyze(out); export_small(out); return 0
    out.mkdir(parents=True, exist_ok=True)
    if args.phase in ('prepare', 'all'):
        print('PHASE PREPARE', flush=True)
        build(v1, v2, out, batch_cap=args.batch_cap, min_confirm=args.min_confirm)
        stage_status(out, 'prepare', 'PASS'); print('PHASE PREPARE PASS', flush=True)
    if args.phase == 'prepare': return 0
    d = Deadline(out, hours=args.hours); code = 0
    stages = []
    if args.phase in ('nullcontrol', 'all') and not args.no_nullcontrol: stages.append('nullcontrol')
    if args.phase in ('ann', 'all'): stages.append('ann')
    if args.phase in ('generation', 'all') and not args.no_generation: stages.append('generation')
    for st in stages:
        if st == 'generation' and 'ann' in stages and load(out / 'stage_status.json').get('ann', {}).get('status') != 'PASS':
            stage_status(out, 'generation', 'SKIPPED', detail='ann stage did not pass'); continue
        print(f'PHASE {st.upper()} START', flush=True)
        try:
            if st == 'nullcontrol':
                from .nullcontrol import run as r; r(v1, v2, out, deadline=d)
            elif st == 'ann':
                from .qdrant_run import run as r; r(v1, v2, out, ef=args.ef, deadline=d)
            else:
                from .generate import run as r; r(out, d)
            stage_status(out, st, 'PASS'); print(f'PHASE {st.upper()} PASS', flush=True)
        except (Exception, KeyboardInterrupt) as ex:
            traceback.print_exc()
            stage_status(out, st, 'TIMEOUT' if isinstance(ex, TimeoutError) else 'FAIL', detail=f'{type(ex).__name__}: {ex}'[:800])
            print('STAGE_INCOMPLETE', st, type(ex).__name__, str(ex)[:300], flush=True)
            code = 3
            if isinstance(ex, (TimeoutError, KeyboardInterrupt)): break
    try:
        analyze(out); export_small(out)
    except Exception as a:
        print('PARTIAL_REPORT_FAILED', a, flush=True); code = code or 4
    return code


if __name__ == '__main__':
    sys.exit(main())
