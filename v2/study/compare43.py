"""Check fresh paired and separate fits at two on authorised BDD100K 4/3 or a synthetic fixture."""
import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'replay'), str(ROOT)]
from generate import separate
from verify import components, score
import audit
import check_proof

STEMS = "ce2426b6103567ef0c24568bf6b6a888420c3d0f5f2d13def9c3d4c3f2b786b5"


def refit(path, folder, n, expected):
    if folder.exists():
        raise FileExistsError("Choose a new directory for proof output")
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ['T', 'U']
        t, u = data['T'], data['U']
    for arr in (t, u):
        assert arr.shape == (n, 2, 19) and arr.dtype.kind in 'iu'
        assert 0 <= int(arr.min()) <= int(arr.max()) <= 720*1280
    t, u = t.astype('int64'), u.astype('int64')
    assert (t <= u).all() and (u.sum(axis=0) > 0).all()
    d = score(components(t.tolist(), u.tolist()), [1]*n)
    if d != expected[0]:
        raise ValueError("Original lead mismatch. Check inputs and model order.")
    report = audit.analyse(t, u, folder)
    check_proof.main(path, folder)
    with np.load(folder / 'base.npz', allow_pickle=False) as data:
        w = data['anchor'].tolist()
    params, i = separate(t, u, w)
    p, h = (F(report['base'][k]) for k in ('lower', 'upper'))
    assert F(report['D']) == d and max(p, i) <= h <= d
    with (folder / 'separate.json').open('x') as out:
        json.dump(dict(fit=params, lower=str(i)), out)
    for name, row in [('Saved', expected), ('Fresh', (d, i, p, h))]:
        print(name, *(f'{k}={float(x):.12f}' for k, x in zip('DIPH', row, strict=True)))
    if n == 6994:
        print('Separate leaves one point open and paired certifies it:', i <= 1 < p)
    else:
        assert n == 128 and i < F(5, 4) < p
        print('Synthetic comparison passed.')


def main(args):
    if args == ['--synthetic']:
        data = json.loads((ROOT / 'replay/certificate.json').read_bytes())
        a = data['checked']
        expected = tuple(map(F, (a['original'], a['I']['lower'], a['P']['lower'], a['feasible'])))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'counts.npz'
            np.savez(path, **{k: np.array([u[k] for u in data['units']]) for k in 'TU'})
            refit(path, Path(tmp) / 'proof', 128, expected)
    elif len(args) == 3:
        stems, counts, dest = map(Path, args)
        if sha256(stems.read_bytes()).hexdigest() != STEMS:
            raise ValueError("Eligible identifier list mismatch")
        rows = json.loads((ROOT / 'revision/arms.json').read_bytes())
        a, = (r for r in rows if r['key'] == 'bdd_17' and r['phase'] == 'two')
        expected = tuple(map(F, (a['D'], a['arms']['I']['lower'], a['arms']['P']['lower'], a['upper'])))
        assert expected[1] <= 1 < expected[2] <= expected[3]
        refit(counts, dest, 6994, expected)
    else:
        sys.exit("usage: study/compare43.py --synthetic | stems.txt bdd43.npz NEW_DIRECTORY")


if __name__ == '__main__':
    main(sys.argv[1:])
