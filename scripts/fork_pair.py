"""Fork a paired experiment from ONE immutable snapshot (written by the trainer with --snap_at). Verifies the snapshot's
embedded completed-update count and sha256 (against the trainer's log entry), copies it into both arms' run dirs, and
writes a manifest with everything that must match (hash, updates, optimizer/EMA presence, LR schedule origin and
horizon, batch, seed) and the one difference (the arm flags). Usage:
  fork_pair.py SNAPSHOT RUN_LOG ARM_A ARM_B 'common args' 'arm A extra' 'arm B extra'
ARM_B may be '-' (single arm): the run that wrote the snapshot continues unchanged as the control (same snapshot,
args, seed and absolute sample offset, so the same batches; compare the logged sample_hash)."""
import hashlib, json, os, shutil, sys
import torch
snap, runlog, A, B, common, xa, xb = sys.argv[1:8]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


ck = torch.load(snap, map_location='cpu', weights_only=False)
done = int(ck['done'])
logged = [json.loads(l) for l in open(runlog) if '"snapshot"' in l]
entry = [e for e in logged if e['it'] == done]
assert entry, f'no log entry for snapshot at {done}'
h = sha256(snap)
assert entry[-1]['snapshot']['sha256'] == h, 'snapshot hash does not match the log'
man = dict(snapshot=snap, sha256=h, completed_updates=done, has_optimizer='opt' in ck, has_ema='ema' in ck,
           lr_schedule=ck.get('lr_sched'), source_args={k: ck['args'].get(k) for k in ('batch', 'seed', 'T', 'crop')},
           common=common, arms={A: xa, B: xb}, dev_at_snapshot=entry[-1].get('dev_psnr'))
arms = [x for x in (A, B) if x != '-']
assert len(set(arms)) == len(arms), 'the two arms need different run names'
# 1. preflight BOTH destinations before writing anything (no partial pair): nothing a trainer would resume from or
#    treat as an existing run
for r in arms:
    d = os.path.join('runs', r)
    for f in ('last.pt', 'last.prev.pt', 'fork_manifest.json', 'RUNNING'):
        assert not os.path.exists(os.path.join(d, f)), f'{d} already has {f}'
    lg = os.path.join(d, 'log.jsonl')
    assert not (os.path.exists(lg) and os.path.getsize(lg) > 0), f'{d} already has a training log'
# 2. stage a verified copy in each destination (temporary names)
staged = []
try:
    for r in arms:
        d = os.path.join('runs', r)
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, 'last.pt.fork-tmp')
        shutil.copy(snap, tmp)
        assert sha256(tmp) == h, f'{tmp}: copy does not match the snapshot hash'
        staged.append((d, tmp))
except BaseException:
    for _, tmp in staged + [(None, os.path.join('runs', r, 'last.pt.fork-tmp')) for r in arms]:
        if os.path.exists(tmp):
            os.remove(tmp)
    raise
# 3. publish both (renames within each run directory)
for d, tmp in staged:
    json.dump(man, open(os.path.join(d, 'fork_manifest.json'), 'w'), indent=1)
    os.replace(tmp, os.path.join(d, 'last.pt'))
print(json.dumps(man, indent=1))
