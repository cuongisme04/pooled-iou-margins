"""Honour Thesis | Lock the design and run the first draw and disjoint remaining blocks."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core as C
import run

FILES = ('PROTOCOL.md', 'stage.sha256', 'env.sh', 'core.py', 'run.py', 'external.py', 'summarise.py',
         'replay.pbs', 'pilot.pbs', 'summary.pbs', 'city_fit.json', '../../joint/paired.py',
         '../../joint/bands.py', '../../joint/joint.py', '../inference/HF_MODELS10_MANIFEST.json',
         '../reference/reference.py','../reference/verify.py','../reference/reference.pbs','../reference/raw.sha256',
         '../inference/infer.py','../inference/audit.py','../inference/controls.json','../inference/assemble.py',
         '../inference/partitions.py','../inference/gpu.pbs','../data/ENTRY.md',
         '../../../bdd/protocol.md', '../../../bdd/audit.json')
BASE = Path('../../../bdd')
LOCK = Path('freeze.json')
OUT = Path('results')


def id_hash(ids):
    return hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()


def freeze(args):
    assert not LOCK.exists() and not OUT.exists() and not (BASE/'bdd_counts.npz').exists()
    assert args.candidate and args.budget is not None
    audit = json.loads((BASE/'audit.json').read_text())
    ids = [r['id'] for r in audit['rows']]
    report = audit['report']
    assert report['crc_pass'] and len(report['classes']) == 19
    assert ids == sorted(set(ids)) and len(ids) == report['eligible'] == 7000-len(audit['excluded'])
    assert id_hash(ids) == report['ids_sha256']
    assert min(report['class_support_units']) > 0
    models = json.loads(Path('../inference/HF_MODELS10_MANIFEST.json').read_text())
    assert len(models) == 10
    multipliers = run.loadfit(Path('city_fit.json'))
    hashes = {file: C.sha(file) for file in FILES}
    meta = dict(timestamp=datetime.now(timezone.utc).isoformat(), files=hashes,
                city_fit_sha256=hashes['city_fit.json'], multipliers=multipliers,
                candidate=args.candidate, budget=args.budget, ids_sha256=id_hash(ids),
                models=list(models), revisions=[x['revision'] for x in models.values()],
                classes=report['classes'], n=len(ids), nshards=9)
    with LOCK.open('x') as f:
        print(json.dumps(meta, indent=1, allow_nan=False), file=f)
    print('LOCK='+C.sha(LOCK), flush=True)


def verify(lock):
    assert lock and C.sha(LOCK) == lock
    meta = json.loads(LOCK.read_text())
    assert meta['files'] == {file:C.sha(file) for file in FILES}
    assert meta['nshards'] == 9
    return meta


def block(shard):
    assert 0 <= shard <= 8
    # First 45 calls share the first primary draw. Remaining calls are balanced
    # within each factor. 8 is coprime to the 45-pair period.
    return [task for j, task in enumerate(C.tasks())
            if (0 if j < 45 else 1 + ((j - 45) % 8)) == shard]


def load_data(meta):
    path = BASE / 'bdd_counts.npz'
    digest = C.sha(path)
    receipt = json.loads((BASE/'bdd_provenance.json').read_text())
    assert receipt['sha256'] == digest and receipt['n'] == meta['n']
    with np.load(path, allow_pickle=False) as z:
        assert z['qc'].item() == receipt['qc'] == meta['files']['../../../bdd/audit.json']
        assert z['freeze'].item() == receipt['freeze'] == meta['files']['../../../bdd/protocol.md']
        assert z['classes'].tolist() == meta['classes']
        assert z['revisions'].tolist() == meta['revisions']
    T,U,ids,models = C.bdd(path)
    assert id_hash(ids) == meta['ids_sha256'] and models == meta['models']
    C.CACHE.update(T=T, U=U, indices=[C.indices(d, len(ids)) for d in range(500)])
    return digest


def replay(args):
    assert os.environ.get('PBS_JOBID'), 'Require PBS allocation'
    meta = verify(args.lock)
    C.dependencies()
    C.CACHE.update(multipliers=run.loadfit(Path('city_fit.json')), budget=meta['budget'])
    digest = load_data(meta)
    OUT.mkdir(exist_ok=True)
    uid = args.shard
    tasks = block(uid)
    header = dict(n=meta['n'], models=meta['models'], data_sha256=digest,
                  fit_sha256=meta['city_fit_sha256'], script_sha256=C.sha(__file__),
                  core_sha256=C.sha(HERE/'core.py'), freeze_sha256=args.lock,
                  candidate=meta['candidate'], budget=meta['budget'], nshards=9,
                  shard=uid, numpy=np.__version__)
    if uid > 0:
        assert (OUT/'finish_00.json').is_file(), 'Time pilot must finish first'
    path = OUT / ('rows_%02d.jsonl' % uid)
    side = Path(str(path)+'.meta')
    finished = OUT / ('finish_%02d.json' % uid)
    assert not finished.exists(), 'Shard is complete'
    done = set()
    full_set = set(tasks)
    if side.exists():
        assert args.resume and json.loads(side.read_text()) == header
        if path.exists():
            with path.open() as f:
                for line in f:
                    assert line.endswith('\n'), 'Inspect interrupted record before recovery'
                    r = json.loads(line)
                    key = r['k'], r['d'], r['p']
                    assert key in full_set and key not in done
                    done.add(key)
    else:
        assert not args.resume and not path.exists()
        with side.open('x') as f:
            print(C.dump(header), file=f)
    remaining = [t for t in tasks if t not in done]
    print('SHARD',uid,'DONE',len(done),'REMAINING',len(remaining),flush=True)
    start = time.monotonic()
    elapsed = []
    workers = int(os.environ['PBS_NCPUS'])
    if remaining:
        with mp.get_context('fork').Pool(min(workers,len(remaining))) as pool, path.open('a') as f:
            for k, r in enumerate(pool.imap_unordered(run.score, remaining, chunksize=1)):
                key = r['k'], r['d'], r['p']
                assert key in full_set and key not in done
                done.add(key)
                print(C.dump(r), file=f, flush=True)
                elapsed.append(r['seconds'])
                if (k+1)%250 == 0:
                    print('SHARD',uid,'COMPLETE_CALLS',len(done),flush=True)
    assert done == full_set
    obj = dict(seconds=time.monotonic()-start, calls=len(done), remaining_initial=len(remaining),
               digest=C.sha(path), cpus=workers, job=os.environ['PBS_JOBID'], lock=args.lock)
    if elapsed:
        obj.update(mean_cpu=sum(elapsed)/len(elapsed), p95_cpu=float(np.quantile(elapsed,.95)))
    with finished.open('x') as f:
        print(C.dump(obj), file=f)
    print('TIMING',C.dump(obj),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['freeze','run','verify'])
    p.add_argument('--lock')
    p.add_argument('--candidate', choices=['joint','baseline'])
    p.add_argument('--budget', type=int, choices=[0,2,8])
    p.add_argument('--shard', type=int, choices=list(range(9)))
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.action == 'freeze':
        freeze(args)
    elif args.action == 'verify':
        verify(args.lock)
    else:
        replay(args)


if __name__ == '__main__':
    main()
