"""Check the public files, published arithmetic and synthetic proofs in a clean copy."""
from pathlib import Path
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
from fractions import Fraction as F
import json
if not __debug__:
    raise SystemExit('Run with assertions enabled.')
if sys.version_info < (3,11):
    raise SystemExit('Python 3.11 or later is required.')
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full',action='store_true',help='Also use NumPy, SciPy and a C++17 compiler.')
args=parser.parse_args()
lines=(root/'SHA256SUMS').read_text().splitlines()
seen=set()
for line in lines:
    digest,f=line.split('  ',1)
    p=root/f
    assert f not in seen and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,f
    seen.add(f)
assert {'study/recount28.py','replay/check.py','verify_release.py'}<=seen
print(len(seen),'file checksums match.',flush=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with tempfile.TemporaryDirectory() as d:
    base=Path(d)
    for f in sorted(seen):
        (base/f).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(root/f,base/f)
    def run(line):
        proc=subprocess.run([sys.executable,'-IB',*line.split()],cwd=base,env=env,stdout=subprocess.PIPE)
        if proc.returncode:
            sys.stdout.buffer.write(proc.stdout)
            raise RuntimeError(line)
        print('Passed',line,flush=True)
        return proc.stdout
    def read(name):
        return (base/name).read_bytes()
    assert run('study/recount28.py')==read('study/RESULTS.txt')
    assert run('study/check26.py')==read('study/recount26.txt')
    assert run('study/intervals26.py')==read('study/ranges26.json')
    assert json.loads(run('study/count25.py'))==json.loads(read('study/summary25.json'))
    for task in ('study/decoder24.py','study/six_check.py --check','study/city23.py',
                 'study/city_check.py study/city_audit.json','study/city22.py selftest',
                 'study/city22.py verify','check_coco.py','check_example.py','example/verify.py',
                 'example/test_verify.py','replay/check.py','replay/test_check.py'):
        run(task)
    # Same oriented pair and cap throughout. A feasible value <= 0 refutes a strict sign.
    rows=json.loads(read('study/attribution.json'))['rows']
    assert len(rows)==len({(r['panel'],r['leader'],r['trailer'])for r in rows})==135
    rev=[r for r in rows if F(r['full']['U'])<=0]
    assert (len(rev),sum(F(r['fixed']['U'])<=0 for r in rev),sum(F(r['group']['U'])<=0 for r in rows))==(40,39,6)
    for panel,expected in [('cityframe',22),('muses',3),('fog',8)]:
        assert sum(r['panel']==panel and F(r['fixed']['U'])<=0 and F(r['group']['L'])>0 for r in rows)==expected
    if args.full:
        for task in ('replay/archived.py','study/compare43.py --synthetic','study/test_knots26.py','study/test_ratio25.py',
                     'study/test_read25.py','study/test_first20.py','study/restricted22.py selftest',
                     'example_rounded/replay.py','example_rounded/test_replay.py','experiments/test_quota.py',
                     'experiments/compare_shares.py demo','check_groups.py','audit.py demo synthetic-run','reuse.py demo'):
            run(task)
print('Checked 135 pairwise results, 631 eligible claims, 1,348 repeat requests and the five-seed comparison.')
print('These replays use saved measurements and synthetic counts. No private benchmark predictions were regenerated.')
