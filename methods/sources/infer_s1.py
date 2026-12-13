"""Stage 1 copy of pool_2026-12-08/gadi/infer_hf_pool.py (that file is not edited). Same frozen inference protocol
(PROTOCOL.md); additions are marked "stage 1":
  - one model load serves both data sets (Cityscapes val, MUSES train);
  - per image it saves the predicted class map (uint8 PNG) and the top-1 confidence quantised to 8 bits
    (uint8 PNG, round(255 * conf)) to job-local disk, besides the per-frame 19-class confusion counts;
  - confidence: SegFormer, max softmax of the final (averaged, resized) logits; Mask2Former and OneFormer, the
    processor's own per-class semantic score map (class softmax without the null class times mask sigmoid, resized
    exactly as in post_process_semantic_segmentation), max over classes divided by the sum over classes;
    the saved class map is the processor's own output, and the argmax of the replicated scores is checked against it
    (mismatching pixels are counted and reported);
  - OneFormer, Gadi only: transformers' OneFormerProcessor needs torchvision (absent) and fetches class metadata from
    another Hub repository; the PIL image processor is used with the class metadata already stored in the checkpoint's
    own preprocessor_config.json, and the tokenizer from the checkpoint folder. No network access.
SegFormer: keep-ratio resize to fit 2048 x 1024, 1024 x 1024 sliding window, stride 768, logits resized to the input then
to the original. Mask2Former / OneFormer: one pass, shortest edge 1024, longest edge 2048, semantic post-processing to
the original size. Labels are trainId PNGs (255 ignored).

Usage: python infer_s1.py --model-dir DIR --model-id ID --root DATA --outdir OUT
          --set NAME=MANIFEST.jsonl [--set NAME=MANIFEST.jsonl ...] [--limit N]
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def confusion(pred, label):
    m = label != 255
    return np.bincount(label[m].astype(np.int64) * 19 + pred[m].astype(np.int64), minlength=361).reshape(19, 19)


class SegFormerRunner:
    def __init__(self, model_dir, device):
        from transformers import SegformerForSemanticSegmentation
        proc = json.loads((Path(model_dir) / 'preprocessor_config.json').read_text())
        self.backend = 'preprocessor_config.json (mean/std only)'
        self.mean = torch.tensor(proc['image_mean'], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc['image_std'], device=device).view(1, 3, 1, 1)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(device).eval()
        self.device = device
        self.mismatch = 0

    @torch.no_grad()
    def __call__(self, rgb):
        h0, w0 = rgb.shape[:2]
        scale = min(2048 / max(h0, w0), 1024 / min(h0, w0))
        h, w = int(h0 * scale + 0.5), int(w0 * scale + 0.5)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if (h, w) != (h0, w0):
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        crop, stride = 1024, 768
        hg = max(h - crop + stride - 1, 0) // stride + 1
        wg = max(w - crop + stride - 1, 0) // stride + 1
        acc = torch.zeros((1, 19, h, w), device=self.device)
        cnt = torch.zeros((1, 1, h, w), device=self.device)
        for i in range(hg):
            for j in range(wg):
                y1, x1 = i * stride, j * stride
                y2, x2 = min(y1 + crop, h), min(x1 + crop, w)
                y1, x1 = max(y2 - crop, 0), max(x2 - crop, 0)
                logits = self.model(pixel_values=x[:, :, y1:y2, x1:x2]).logits
                acc[:, :, y1:y2, x1:x2] += F.interpolate(logits, size=(y2 - y1, x2 - x1), mode='bilinear', align_corners=False)
                cnt[:, :, y1:y2, x1:x2] += 1
        out = acc / cnt
        out = F.interpolate(out, size=(h0, w0), mode='bilinear', align_corners=False)
        pred = out.argmax(1)[0]
        conf = out.softmax(1).amax(1)[0]                                   # stage 1
        return pred.cpu().numpy().astype(np.uint8), conf_u8(conf)


def conf_u8(conf):
    return torch.round(conf.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


class UniversalRunner:
    def __init__(self, model_dir, model_id, device):
        self.oneformer = 'oneformer' in model_id
        if self.oneformer:
            from transformers import AutoTokenizer, OneFormerForUniversalSegmentation, OneFormerProcessor
            from transformers import OneFormerImageProcessorPil
            cfg = json.loads((Path(model_dir) / 'preprocessor_config.json').read_text())
            ip = OneFormerImageProcessorPil.from_pretrained(model_dir, class_info_file=None)
            ip.metadata = cfg['metadata']
            tok = AutoTokenizer.from_pretrained(model_dir)
            self.proc = OneFormerProcessor(image_processor=ip, tokenizer=tok)
            self.backend = 'OneFormerImageProcessorPil + checkpoint metadata + AutoTokenizer'
            self.model = OneFormerForUniversalSegmentation.from_pretrained(model_dir).to(device).eval()
        else:
            from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessorPil
            self.proc = Mask2FormerImageProcessorPil.from_pretrained(model_dir)
            self.backend = type(self.proc).__name__
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_dir).to(device).eval()
        self.device = device
        self.mismatch = 0

    @torch.no_grad()
    def __call__(self, rgb):
        h0, w0 = rgb.shape[:2]
        size = {'shortest_edge': 1024, 'longest_edge': 2048}
        if self.oneformer:
            inputs = self.proc(images=Image.fromarray(rgb), task_inputs=['semantic'], size=size, return_tensors='pt')
        else:
            inputs = self.proc(images=Image.fromarray(rgb), size=size, return_tensors='pt')
        inputs = {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        seg = self.proc.post_process_semantic_segmentation(outputs, target_sizes=[(h0, w0)])[0]
        # stage 1: replicate the processor's semantic scores for the confidence map
        masks = outputs.masks_queries_logits
        if not self.oneformer:
            masks = F.interpolate(masks, size=(384, 384), mode='bilinear', align_corners=False)
        cls = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
        scores = torch.einsum('bqc, bqhw -> bchw', cls, masks.sigmoid())
        scores = F.interpolate(scores, size=(h0, w0), mode='bilinear', align_corners=False)[0]
        mine = scores.argmax(0)
        self.mismatch += int((mine != seg).sum().item())
        conf = scores.amax(0) / scores.sum(0).clamp_min(1e-12)
        return seg.cpu().numpy().astype(np.uint8), conf_u8(conf)


def save_png(arr, path):
    Image.fromarray(arr).save(path, compress_level=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--outdir', required=True, type=Path)
    ap.add_argument('--set', action='append', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    t_load = time.time()
    runner = SegFormerRunner(a.model_dir, a.device) if 'segformer' in a.model_id else UniversalRunner(a.model_dir, a.model_id, a.device)
    t_load = time.time() - t_load
    cfg = runner.model.config
    labels = [cfg.id2label[i] for i in range(cfg.num_labels)] if hasattr(cfg, 'id2label') else []
    pool = ThreadPoolExecutor(6)
    for spec in a.set:
        name, manifest = spec.split('=', 1); manifest = Path(manifest)
        d = a.outdir / f"{a.model_id.replace('/', '__')}__{name}"
        if d.exists():
            raise SystemExit(f'{d} exists; preserve prior results')
        (d / 'pred').mkdir(parents=True); (d / 'conf').mkdir()
        rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
        rows = rows[:a.limit] if a.limit else rows
        runner.mismatch = 0
        ids, cms, times, futs = [], [], [], []
        t0 = time.time()
        for k, r in enumerate(rows):
            rgb = np.asarray(Image.open(a.root / r['image']).convert('RGB'))
            lab = np.asarray(Image.open(a.root / r['label']))
            t = time.time()
            pred, conf = runner(rgb)
            if a.device.startswith('cuda'):
                torch.cuda.synchronize()
            times.append(time.time() - t)
            assert pred.shape == lab.shape == conf.shape, (pred.shape, lab.shape, conf.shape)
            assert pred.max() < 19
            ids.append(r['id']); cms.append(confusion(pred, lab))
            futs.append(pool.submit(save_png, pred, d / 'pred' / f"{r['id']}.png"))
            futs.append(pool.submit(save_png, conf, d / 'conf' / f"{r['id']}.png"))
            if (k + 1) % 100 == 0:
                print(json.dumps({'model': a.model_id, 'set': name, 'done': k + 1, 'of': len(rows), 'elapsed_s': round(time.time() - t0, 1)}), flush=True)
        for f in futs:
            f.result()
        cm = np.stack(cms)
        tp = np.diag(cm.sum(0)).astype(float); u = cm.sum(0).sum(0) + cm.sum(0).sum(1) - tp
        miou = float(np.mean(100 * tp / np.maximum(u, 1)))
        np.savez_compressed(d / 'counts.npz', ids=np.array(ids), confusion=cm.astype(np.int64), model_id=a.model_id,
                            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), id2label=np.array(labels),
                            seconds_per_frame=np.array(times), processor_backend=runner.backend,
                            replicated_argmax_mismatch_pixels=runner.mismatch)
        summary = {'model': a.model_id, 'set': name, 'frames': len(ids), 'backend': runner.backend, 'miou19': round(miou, 3),
                   'mean_s_per_frame': round(float(np.mean(times)), 3), 'load_s': round(t_load, 1),
                   'wall_s': round(time.time() - t0, 1), 'replicated_argmax_mismatch_pixels': runner.mismatch}
        (d / 'summary.json').write_text(json.dumps(summary))
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
