"""Explicit inputs: private vault is never discovered by absolute machine-specific paths."""
import os
from pathlib import Path

def evidence_archive(name):
    root=os.environ.get('RAG_EVIDENCE_VAULT')
    if not root:
        raise SystemExit('Set RAG_EVIDENCE_VAULT to the extracted private-evidence-vault directory; see docs/REPRODUCE.md')
    p=Path(root).expanduser().resolve()/'archives'/name
    if not p.is_file():
        raise SystemExit(f'Missing required evidence archive: {p}')
    return p

def output_dir():
    p=Path(__file__).resolve().parent.parent/'results'/'recomputed'
    p.mkdir(parents=True,exist_ok=True)
    return p
