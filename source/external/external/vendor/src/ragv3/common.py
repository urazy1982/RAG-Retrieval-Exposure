from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path

K = 5                      # retrieval depth shared with v2.5
PRIMARY = 48               # candidates 0..47 = genres g0-g2 (v2.5 primary set)
NUM_TOL = 1e-5             # v2.5 numerical-tie tolerance on Float32 margins


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def u01(*parts):
    """Deterministic pseudo-uniform number in [0,1) from a hash of the parts."""
    return int(digest(list(parts))[:13], 16) / float(16 ** 13)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def save(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def save_once(path, obj, label):
    """Write a frozen record, or verify that an existing one is identical."""
    p = Path(path)
    if p.exists():
        require(load(p) == json.loads(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)),
                f'FROZEN_{label}_CHANGED; use a fresh output directory')
    else:
        save(p, obj)


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


class Deadline:
    def __init__(self, out, hours=13.0, reserve_minutes=30):
        self.file = Path(out) / 'deadline.json'
        if self.file.exists():
            state = load(self.file)
            require(state['schema'] == 'ragv3_deadline_v1', 'DEADLINE_SCHEMA_MISMATCH')
        else:
            state = {'schema': 'ragv3_deadline_v1', 'started': time.time(),
                     'deadline': time.time() + hours * 3600, 'hours': hours}
            save(self.file, state)
        self.deadline = float(state['deadline']); self.reserve = reserve_minutes * 60

    def check(self, stage):
        if time.time() > self.deadline - self.reserve:
            raise TimeoutError(f'BUDGET_RESERVE_REACHED {stage}; remaining={self.deadline - time.time():.0f}s')


class NoDeadline:
    def check(self, stage):
        return None


def stage_status(out, stage, status, **extra):
    p = Path(out) / 'stage_status.json'
    s = load(p) if p.exists() else {}
    s[stage] = {'status': status, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra}
    save(p, s)
