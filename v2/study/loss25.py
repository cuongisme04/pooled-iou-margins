"""Core supervised training as used for the matched losses.
Requires authorised precomputed features. See the supplement for the cache.
Running the module with no arguments checks the losses on tiny tensors only.
"""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import hashlib, json, time, math
START=time.monotonic()

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Conv2d(c, 32, 1) for c in (32, 64, 160, 256)]
        )
        self.out = nn.Sequential(
            nn.Conv2d(128, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 19, 1),
        )

    def forward(self, features):
        size = features[0].shape[-2:]
        maps = [p(x.float()) for p, x in zip(self.projections, features)]
        maps[1:] = [
            F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            for x in maps[1:]
        ]
        return self.out(torch.cat(maps, dim=1))

def lovasz(logits, gt):
    """Per-image present classes. Void pixels sort last with zero contribution."""
    prob = logits.softmax(1).flatten(2)
    labels = gt.flatten(1).unsqueeze(1)
    pos = (
        labels == torch.arange(prob.size(1), device=gt.device)[None, :, None]
    ).float()
    errors = (pos - prob).abs().masked_fill(labels == 255, -1)
    err, ix = errors.sort(dim=2, descending=True, stable=True)
    fg = pos.gather(2, ix)
    good = err >= 0
    num_pos = fg.sum(2, keepdim=True)
    inter = num_pos - fg.cumsum(2)
    union = num_pos + (good.float() - fg).cumsum(2)
    jac = 1 - inter / union.clamp_min(1)
    grad = torch.cat([jac[:, :, :1], jac[:, :, 1:] - jac[:, :, :-1]], dim=2)
    losses = (err.clamp_min(0) * grad).sum(2)
    present = num_pos[:, :, 0] > 0
    return ((losses * present).sum(1) / present.sum(1).clamp_min(1)).mean()

def check_loss():
    # Independent, strictly masked implementation for small inputs only.
    gen = torch.Generator().manual_seed(114)
    a = torch.randn(3, 4, 3, 4, generator=gen, dtype=torch.float64)
    b = torch.randint(0, 3, (3, 3, 4), generator=gen)
    b[0, 0, :] = 255
    b[1, :] = 1
    b[2, 1:, :] = 255
    out = []
    for p, y in zip(a.softmax(1), b):
        ok = y != 255
        byclass = []
        for j in torch.unique(y[ok]):
            hit = (y[ok] == j).double()
            err, perm = torch.sort((hit - p[int(j)][ok]).abs(), descending=True)
            sorted_hit = hit[perm]
            jacc = 1 - (hit.sum() - sorted_hit.cumsum(0)) / (
                hit.sum() + (1 - sorted_hit).cumsum(0)
            )
            byclass.append(
                err @ torch.diff(jacc, prepend=torch.zeros(1, dtype=a.dtype))
            )
        out.append(torch.stack(byclass).mean())
    want = torch.stack(out).mean()
    actual = lovasz(a.cuda().float(), b.cuda())
    assert abs(float(actual) - float(want)) < 1e-6
    a[0, :, 0, :] = 50
    assert abs(float(lovasz(a, b)) - float(want)) < 1e-6
    print("Lovasz present-class and void checks passed", flush=True)

def state_key(model):
    h = hashlib.sha256()
    for k, x in model.state_dict().items():
        h.update(k.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def bank(ds, base):
    d = base / ds
    rows = json.loads((d / "index.json").read_text())
    y = np.load(d / "labels.npy", mmap_mode="c", allow_pickle=False)
    xs = [
        torch.from_numpy(
            np.load(d / f"f{i}.npy", mmap_mode="c", allow_pickle=False)
        ).cuda()
        for i in range(4)
    ]
    assert all(len(t) == len(rows) == len(y) for t in xs)
    if ds == "train":
        y = torch.from_numpy(y).cuda().long()
    return xs, y, rows

def fit(train, seed, arm, model):
    features, targets, rows = train
    assert len(rows) == 2975
    n = len(rows)
    rng = np.random.default_rng([seed, 20261213])
    batch, epochs = 16, 8
    serial = hashlib.sha256()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * math.ceil(n / batch), eta_min=1e-5
    )
    losses = []
    updates = 0
    for epoch in range(epochs):
        order = rng.permutation(n).astype(np.int64)
        flip = rng.integers(0, 2, size=n, dtype=np.int8)
        serial.update(order.tobytes())
        serial.update(flip.tobytes())
        assert np.array_equal(np.sort(order), np.arange(n))
        inds = torch.from_numpy(order).cuda()
        flips = torch.from_numpy(flip).cuda().bool()
        total = torch.zeros((), device="cuda")
        for i in range(0, n, batch):
            idx = inds[i : i + batch]
            mask = flips[i : i + batch, None, None]

            def aug(x, which):
                v = x.index_select(0, idx)
                return torch.where(which, torch.flip(v, (-1,)), v)

            xs = [aug(x, mask[:, None]) for x in features]
            target = aug(targets, mask)
            opt.zero_grad(set_to_none=True)
            logits = model(xs)
            loss = F.cross_entropy(logits, target, ignore_index=255)
            if arm == "both":
                loss = loss + 0.5 * lovasz(logits, target)
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite training loss")
            loss.backward()
            opt.step()
            scheduler.step()
            total += loss.detach() * len(idx)
            updates += 1
        losses.append(float(total / n))
        print(
            "FIT",
            seed,
            arm,
            epoch + 1,
            "of",
            epochs,
            "elapsed",
            round(time.monotonic() - START, 2),
            flush=True,
        )
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    assert updates == 1488 and abs(opt.param_groups[0]["lr"] - 1e-5) < 1e-10
    return {
        "order_sha": serial.hexdigest(),
        "losses": losses,
        "updates": updates,
        "final_sha": state_key(model),
    }

per_image=lovasz
def pooled(logits,gt):
    n,c,h,w=logits.shape
    return per_image(logits.transpose(0,1).reshape(1,c,n*h,w),gt.reshape(1,n*h,w))

def check_batch():
    # Direct compact implementation over valid logits and classes actually present.
    gen=torch.Generator().manual_seed(81)
    for n in (1,3,15,16):
        l=torch.randn((n,5,4,5),generator=gen,requires_grad=True)
        y=torch.randint(0,3,(n,4,5),generator=gen)
        y[0,0,:]=255
        if n>1:y[1]=255
        y[-1,2:,:]=3
        v=y!=255
        probs=l.permute(0,2,3,1)[v].softmax(-1)
        terms=[]
        for k in y[v].unique():
            fg=(y[v]==k).float()
            loss,ix=(probs[:,k]-fg).abs().sort(descending=True,stable=True)
            intersection=fg.sum()-fg[ix].cumsum(0)
            union=fg.sum()+(1.-fg[ix]).cumsum(0)
            j=1.-intersection/union
            terms.append(torch.dot(loss,torch.cat([j[:1],j[1:]-j[:-1]])))
        ref=torch.stack(terms).mean()
        x=pooled(l,y)
        ga,gb=[torch.autograd.grad(fit,l)[0]for fit in (x,ref)]
        assert torch.allclose(x,ref,rtol=1e-6,atol=1e-6)
        assert torch.allclose(ga,gb,rtol=1e-6,atol=1e-7)
        assert torch.all(ga.permute(0,2,3,1)[~v]==0)
        if n==1:assert torch.equal(x,per_image(l,y))

def matched_fit(features,seed,variant):
    """Single fit, same initial state and order for a fixed seed. Run sequentially."""
    global lovasz
    if variant not in ('image','batch'):raise ValueError(variant)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(seed)
    decoder=Decoder().cuda()
    lovasz=per_image if variant=='image' else pooled
    try:
        return decoder,fit(features,seed,'both',decoder)
    finally:
        lovasz=per_image

if __name__=='__main__':
    check_loss()
    check_batch()
    print('Verified both loss calculations.')
