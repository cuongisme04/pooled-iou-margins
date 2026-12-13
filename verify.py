"""Check the saved aggregate records. Use --full for the synthetic tests too."""
import argparse
import csv
import hashlib
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to keep all checks active.")


def records(name):
    with (ROOT / 'records' / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        sha, filename = line.split('  ', 1)
        path = (ROOT / filename).resolve()
        assert path.is_relative_to(ROOT) and hashlib.sha256(path.read_bytes()).hexdigest() == sha, filename
    public = records('public_pairs.csv')
    assert len({(x['dataset'],x['leader'],x['other']) for x in public}) == len(public) == 118
    assert Counter(x['dataset'] for x in public) == {'MUSES':45, 'Cityscapes':45, 'ADE20K':28}
    for margin, expected in [(0,(66,25,34)),(2,(44,8,16))]:
        counts = tuple(sum(float(row[k]) > margin for row in public) for k in ('search','baseline','low'))
        assert counts == expected, counts
        print('Public comparisons at margin', margin, 'search, separate, joint', counts)

    full = records('external.csv')
    matched = records('matched.csv')
    models = ['B0','B1','B2','B3','B4','B5','M2F-T','M2F-S','M2F-L','O-L']
    pairs = set(combinations(models, 2))
    def validate(rows, n):
        for r in rows:
            assert int(r['attempts']) == n
            count = [int(r[k]) for k in ['useful','wrong','unresolved']]
            assert min(count) >= 0 and sum(count) == int(r['positive']) <= n
        for method in {r['method'] for r in rows}:
            group = [r for r in rows if r['method'] == method]
            assert len(group)==45 and {(r['first'],r['second']) for r in group}==pairs
    for factor,n in [('1.25',100),('2.0',500),('5.0',100)]:
        rows = [r for r in full if r['factor']==factor]
        assert len(rows)==450
        validate(rows,n)
    assert len(full)==1350 and len(matched)==1080
    for m in '012':
        rows = [r for r in matched if r['margin']==m]
        assert len(rows)==360
        validate(rows,500)
    primary=[r for r in full if r['factor']=='2.0']
    replay=[r for r in matched if r['margin']=='0']
    def lookup(rows,k):
        return {(r['first'],r['second']):tuple(int(r[v]) for v in ['positive','useful','wrong','unresolved'])
                for r in rows if r['method']==k}
    for old,new in [('baseline','base'),('low','J_8'),('linear','linear'),('z','z'),('city','city')]:
        assert lookup(primary,old)==lookup(replay,new),new
    for group,method,expected in [(primary,'baseline',1891),(primary,'low',3836),
                                  (primary,'fixed_normal',5387),(replay,'S_8',2311)]:
        sums = tuple(map(sum,zip(*lookup(group,method).values())))
        assert sums == (expected,expected,0,0), sums
    joint=[r for r in replay if r['method']=='J_8']
    assert sum(int(r['potential']) for r in joint)==15000
    assert sum(int(r['unknown']) for r in joint)==2500
    assert all(float(r['gap'])>=5 for r in joint if int(r['positive']))
    print('Twofold, 22,500 attempts. Separate 1,891. Joint 3,836. Normal-only 5,387. Matched separate 2,311.')
    print('Aggregate checks passed. These records do not reconstruct predictions or individual draws.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    verify()
    if args.full:
        tests='joint_example test_joint scale scalar_loss power example test_paired test_bands test_public test_bracket omission rare rare_check'.split()
        commands=[('synthetic',t+'.py') for t in tests]+[('methods','check.py'),('methods','research/matched/test_compare.py')]
        for folder,script in commands:
            subprocess.run([sys.executable,'-IB',script],cwd=ROOT/folder,check=True)
            print('PASS',script,flush=True)
        print('All',len(commands),'synthetic test programs passed.')
