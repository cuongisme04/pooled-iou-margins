"""Pre-outcome BDD100K QC. No archive member is extracted to disk."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import multiprocessing as mp
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow

HERE = Path(__file__).resolve().parent
FILES = {
    'bdd100k_images_10k.zip': (1103797977, 'fd95e3ba04afeb89f724e080ea738185decaefe0250471a3a340c19f1f79a118'),
    'bdd100k_seg_maps.zip': (167867229, 'd6642e9efeeb30b4eac351a06f83753b87a6f8bd4def1baf940908159c322efe')
}
SPLITS = {
    'train': (7000, 'cca9c98349af1be2d1343162f01925ac2f2fd72474ed32a664a5d1edc785a7b1'),
    'val': (1000, '0d99ba0fd445452083ad1c2ed5efeb5f64befafdad5aff919d05610362142648')
}
CLASSES = 'road|sidewalk|building|wall|fence|pole|traffic light|traffic sign|vegetation|terrain|sky|person|rider|car|truck|bus|train|motorcycle|bicycle'.split('|')


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_archives(base, crc=False):
    for name, (size, expected) in FILES.items():
        src = base / name
        require(src.stat().st_size == size and digest(src) == expected, f'archive mismatch {name}')
        if crc:
            with ZipFile(src) as z:
                require(len(z.namelist()) == len(set(z.namelist())), 'duplicate member')
                require(z.testzip() is None, f'bad CRC {name}')


def unit_hash(ids):
    return sha256(('\n'.join(ids)+'\n').encode()).hexdigest()


def catalogue(base):
    out = {}
    with ZipFile(base / list(FILES)[0]) as images, ZipFile(base / list(FILES)[1]) as masks:
        for split, expected in SPLITS.items():
            ids = sorted(Path(s).stem for s in images.namelist() if s.startswith(f'10k/{split}/') and s.endswith('.jpg'))
            mid = sorted(Path(s).stem[:-9] for s in masks.namelist() if s.startswith(f'labels/{split}/') and s.endswith('_train_id.png'))
            require(mid == ids and len(set(ids)) == len(ids), f'bad pairing {split}')
            require((len(ids), unit_hash(ids)) == expected, f'split ID mismatch {split}')
            out[split] = ids
    require(not set(out['val']).intersection(out['train']), 'val overlap')
    return out


def read_pair(images, masks, split, key):
    with Image.open(BytesIO(images.read(f'10k/{split}/{key}.jpg'))) as img:
        require(img.format == 'JPEG' and img.mode == 'RGB', 'bad JPEG mode')
        rgb = np.asarray(img)
    with Image.open(BytesIO(masks.read(f'labels/{split}/{key}_train_id.png'))) as mask:
        require(mask.format == 'PNG' and mask.mode == 'L', f'bad PNG mode {mask.mode}')
        lab = np.asarray(mask)
    require(lab.dtype == np.uint8 and rgb.dtype == np.uint8, 'expected 8-bit samples')
    return rgb, lab


def assess(rgb, lab):
    hist = np.bincount(lab.ravel(), minlength=256)
    require(not np.any(hist[19:255]), 'invalid train ID')
    reason = ('geometry' if rgb.shape[:2] != lab.shape else
              'all_void' if not np.any(hist[:19]) else '')
    return dict(rgb=sha256(rgb.tobytes()).hexdigest(), mask=sha256(lab.tobytes()).hexdigest(),
                image_hw=list(rgb.shape[:2]), mask_hw=list(lab.shape), reason=reason,
                support=[int(x) for x in hist[:19]])


def init_workers(base):
    global ARCHIVES
    ARCHIVES = [ZipFile(base / name) for name in FILES]


def inspect(pair):
    split, key = pair
    rgb, lab = read_pair(*ARCHIVES, split, key)
    return dict(id=key, split=split, **assess(rgb, lab))


def qualify(rows):
    seen, kept, excluded = {}, [], []
    val = {r['rgb'] for r in rows if r['split'] == 'val'}
    groups = {}
    for r in rows:
        if r['split']=='train' and not r['reason'] and r['rgb'] not in val:
            groups.setdefault(r['rgb'],set()).add(r['mask'])
    conflicts = {k for k,labels in groups.items() if len(labels)>1}
    for row in sorted(rows, key=lambda r: r['id']):
        if row['split'] == 'val':
            continue
        fingerprint = row['rgb']
        reason = row['reason']
        if not reason:
            if fingerprint in val:
                reason = 'matches_val'
            elif fingerprint in conflicts:
                reason = 'conflicting_train'
            elif fingerprint in seen:
                require(seen[fingerprint] == row['mask'], 'duplicate RGB with conflicting labels')
                reason = 'duplicate_train'
        if reason:
            excluded.append(dict(id=row['id'], reason=reason, image_hw=row['image_hw'], mask_hw=row['mask_hw']))
            continue
        seen[fingerprint] = row['mask']
        kept.append(row)
    return kept, excluded


def audit(base, output, workers):
    check_archives(base, crc=True)
    ids = catalogue(base)
    with mp.Pool(workers, initializer=init_workers, initargs=(base,)) as pool:
        rows = pool.map(inspect, [(s, k) for s in ids for k in ids[s]], chunksize=20)
    kept, excluded = qualify(rows)
    require(len(kept) >= 500 and len(kept) + len(excluded) == 7000, 'incomplete population')
    support = np.array([r['support'] for r in kept], dtype=np.int64)
    require(np.all(support.sum(0) > 0), 'missing class in target population')
    names = [r['id'] for r in kept]
    bad = {r['id'] for r in excluded if r['reason']=='conflicting_train'}
    conflict_rgb = {r['rgb'] for r in rows if r['id'] in bad}
    require(not conflict_rgb.intersection(r['rgb'] for r in kept),'conflicts still present')
    report = dict(conflict_groups=len(conflict_rgb),files=FILES, splits=SPLITS, classes=CLASSES, crc_pass=True, pillow=pillow,
                  val_geometry=sum(r['reason']=='geometry' and r['split']=='val' for r in rows),
                  eligible=len(names), class_support_units=(support>0).sum(0).tolist(),
                  exclusions=dict(Counter(r['reason'] for r in excluded)), ids_sha256=unit_hash(names),
                  actual_hw=dict(Counter(str(r['image_hw']) for r in kept)))
    with output.open('x') as f:
        json.dump(dict(report=report, rows=kept, excluded=excluded), f, separators=(',',':'))
    print(json.dumps(report), flush=True)
    print('QC_SHA='+digest(output))


if __name__ == '__main__':
    audit(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
