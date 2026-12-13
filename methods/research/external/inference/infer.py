"""Honour Thesis. Apply the frozen Gadi stage 1 runners and retain counts only."""
import argparse
import gc
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tarfile import open as tar_open
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image
from audit import CLASSES, FILES, HERE, assess, check_archives, digest, read_pair, require, unit_hash

MODEL_FILE = HERE / 'HF_MODELS10_MANIFEST.json'
CONTROL_FILE = HERE / 'controls.json'
require(digest(MODEL_FILE) == 'fc9e8425a02259f6029e52ebd53b65398be46b1934f56dac405b86c57db2e11c', 'changed checkpoint manifest')
require(digest(CONTROL_FILE) == '781fb7922bf3f4220db523ddd27e56f1d60592514f47d83f8e24feb04148a613', 'changed controls')
MODELS = json.loads(MODEL_FILE.read_bytes())
CONTROLS = json.loads(CONTROL_FILE.read_bytes())
S1 = '415c54be99bf20b090c5344620f8ae344d6d98171ad963d7ae4150ca0b3aa5a7'
BLOCK = 250
PILOT = 100


def verified_rows(path, checksum):
    require(digest(path) == checksum, 'QC digest')
    audit = json.loads(path.read_bytes())
    rows, report = audit['rows'], audit['report']
    ids = [r['id'] for r in rows]
    require(report['classes'] == CLASSES and report['crc_pass'], 'QC did not pass')
    require(ids == sorted(set(ids)) and unit_hash(ids) == report['ids_sha256'], 'unit ordering')
    require(len(ids) == report['eligible'] == 7000 - len(audit['excluded']), 'unaccounted units')
    return rows


def install_model(pool, i, dst):
    model = list(MODELS)[i]
    dirname = 'hf_models/' + model.replace('/', '__')
    root = dst / dirname
    root.mkdir(parents=True, exist_ok=False)
    with tar_open(pool / 'stage1/hf_models10.tar') as models:
        for f in MODELS[model]['files']:
            require(Path(f['path']).name == f['path'], 'unsafe model member')
            target = root / f['path']
            member = models.getmember(dirname + '/' + f['path'])
            require(member.isfile() and member.size == f['bytes'], 'model metadata')
            with models.extractfile(member) as src, target.open('xb') as out:
                for b in iter(lambda: src.read(4 << 20), b''):
                    out.write(b)
            require(digest(target) == f['sha256'], 'checkpoint digest')
    return root


def controls(pool):
    data = []
    for archive in sorted({r['archive'] for r in CONTROLS}):
        with tar_open(pool / archive) as source:
            for row in CONTROLS:
                if row['archive'] == archive:
                    with source.extractfile(row['image']) as f:
                        with Image.open(BytesIO(f.read())) as image:
                            data.append((row, np.asarray(image.convert('RGB'))))
    return data


def runner_and_checks(i, folder, cases):
    from infer_s1 import SegFormerRunner, UniversalRunner
    model = list(MODELS)[i]
    runner = SegFormerRunner(folder, 'cuda') if 'segformer' in model else UniversalRunner(folder, model, 'cuda')
    require([runner.model.config.id2label[j] for j in range(runner.model.config.num_labels)] == CLASSES, 'checkpoint class map')
    for row, rgb in cases:
        pred, _ = runner(rgb)
        actual = sha256(pred.tobytes()).hexdigest()
        require(pred.shape == rgb.shape[:2] and actual == row['predictions'][i],
                'Gadi control mismatch: '+repr((i,row['split'],row['index'],actual)))
    require(len(cases) == 4 and runner.mismatch == 0, 'control semantic agreement')
    print('controls PASS', i, runner.backend, flush=True)
    return runner


def ranges(n):
    return [(0, PILOT)] + [(j, min(n, j+BLOCK)) for j in range(PILOT, n, BLOCK)]


def destination(out, i, j, k):
    return out / f'm{i}_{j:04d}_{k:04d}.npz'


def check_counts(cm, rows):
    require(cm.shape == (len(rows),19,19) and cm.dtype == np.int64, 'bad counts')
    require(np.all(cm >= 0) and np.array_equal(cm.sum(2),[r['support'] for r in rows]), 'unmatched pixel totals')


def read_block(path, i, rows, qc, freeze):
    with np.load(path, allow_pickle=False) as z:
        require(z['model'].item() == list(MODELS)[i] and z['revision'].item() == MODELS[list(MODELS)[i]]['revision'], 'model identity')
        require(z['qc'].item() == qc and z['freeze'].item() == freeze and z['runner'].item() == S1, 'protocol identity')
        require(z['ids'].tolist() == [r['id'] for r in rows], 'unit mismatch')
        cm = z['confusion']
        check_counts(cm, rows)
        return cm


def compute_block(runner, images, masks, rows):
    from infer_s1 import confusion
    cms = []
    for r in rows:
        rgb, lab = read_pair(images, masks, 'train', r['id'])
        require(rgb.shape[:2] == lab.shape and sha256(rgb.tobytes()).hexdigest() == r['rgb']
                and sha256(lab.tobytes()).hexdigest() == r['mask'], 'decoded inputs changed')
        pred, _ = runner(rgb)
        require(pred.shape == lab.shape and pred.dtype == np.uint8 and pred.max() < 19, 'prediction')
        cms.append(confusion(pred, lab))
    require(runner.mismatch == 0, 'processor disagreement')
    cm = np.asarray(cms,dtype=np.int64)
    check_counts(cm, rows)
    return cm


def save_block(path, i, rows, cm, qc, freeze, elapsed):
    model = list(MODELS)[i]
    temp = path.with_name(path.name + '.' + os.environ.get('PBS_JOBID', 'dev') + '.part')
    with temp.open('xb') as f:
        np.savez_compressed(f, ids=[r['id'] for r in rows], confusion=cm, model=model,
                            revision=MODELS[model]['revision'], qc=qc, freeze=freeze,
                            seconds=elapsed, runner=S1)
    require(np.array_equal(read_block(temp,i,rows,qc,freeze), cm), 'readback')
    os.link(temp, path)
    temp.unlink()


def main(a):
    rows = verified_rows(a.base / 'audit.json', a.qc)
    require(digest(a.base / 'protocol.md') == a.freeze, 'freeze mismatch')
    require(digest(a.pool / 'stage1/infer_s1.py') == S1, 'runner changed')
    sys.path.insert(0, str(a.pool / 'stage1'))
    import torch, transformers
    print('runtime', torch.__version__, transformers.__version__, torch.cuda.get_device_name(), flush=True)
    require('V100' in torch.cuda.get_device_name(), 'expected V100')
    check_archives(a.temp)
    cases = controls(a.pool)
    pilot = a.model == -1
    requested = list(range(10)) if pilot else [a.model]
    slots = ranges(len(rows))
    part,parts=int(os.environ.get('PART','0')),int(os.environ.get('PARTS','1'))
    require(0<=part<parts<=len(slots)-1 and (not pilot or parts==1), 'block partition')
    selected = slots[:1] if pilot else slots[1+part::parts]
    out = a.base / 'blocks'
    out.mkdir(mode=0o700, exist_ok=True)
    if not pilot:
        for i in range(10):
            read_block(destination(out, i, 0, PILOT), i, rows[:PILOT], a.qc, a.freeze)
    folders = {i: install_model(a.pool, i, a.temp) for i in requested}
    if pilot:
        for i in requested:
            runner = runner_and_checks(i, folders[i], cases)
            del runner
            gc.collect()
            torch.cuda.empty_cache()
        print('All 40 controls passed before new inference', flush=True)
    with ZipFile(a.temp / list(FILES)[0]) as images, ZipFile(a.temp / list(FILES)[1]) as masks:
        for i in requested:
            runner = runner_and_checks(i, folders[i], cases)
            for j,k in selected:
                path = destination(out, i, j, k)
                if path.exists():
                    read_block(path,i,rows[j:k],a.qc,a.freeze)
                    print('validated existing', path.name, flush=True)
                    continue
                t0 = monotonic()
                cm = compute_block(runner, images, masks, rows[j:k])
                elapsed = monotonic() - t0
                save_block(path, i, rows[j:k], cm, a.qc, a.freeze, elapsed)
                print(json.dumps(dict(model=i,start=j,end=k,seconds=round(elapsed,3),sha256=digest(path))), flush=True)
            del runner
            gc.collect()
            torch.cuda.empty_cache()
    print('INFERENCE_DONE', a.model, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('base', type=Path)
    ap.add_argument('pool', type=Path)
    ap.add_argument('temp', type=Path)
    ap.add_argument('qc')
    ap.add_argument('freeze')
    ap.add_argument('model', type=int, choices=range(-1,10))
    main(ap.parse_args())
