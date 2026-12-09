"""E7：LBBB 二分类下游（Merlin E3c 编码器初始化）。

输入 3 通道（Merlin 栅格 224×224×160）：
    image、image×root_mask、image×calcification_mask
标签：<WORK>/lbbb_labels.csv 的 LBBB_outcome（或 strict）
折：与标志点任务同一套 huaxi fold；只保留有标签且 root/calc mask 齐全的病例
    （huaxi 140 例有标签，127 例两 mask 齐全；每折 val 40–44、train 83–87）。

    bash run_cls.sh --fold 0 --arch merlin --adabn \
        --merlin-ckpt logs/20261125_184020/encoder.pth
    # 冒烟
    python -m valve_train.cls --fold 0 ... --epochs 1 --max-iters 2 --out /tmp/cls_smoke

指标：F1（主）、AUC、准确率、敏感度、特异度；按 val AUC 保存 best.pth。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from valve_prep.common import GRIDS, LANDMARKS, WORK
from valve_train.data import random_affine, warp
from valve_train.merlin_net import build_encoder


# ------------------------------------------------------------------ 数据
# 11 通道：image / image×root / image×calc / root / calc / 5 个点热图 / 瓣环环
IN_CH = 3 + 2 + len(LANDMARKS) + 1


def _load_or_zeros(path, shape):
    if path and os.path.exists(path):
        return np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    return np.zeros(shape, dtype=np.float32)


class LBBBDataset(Dataset):
    """(11, X, Y, Z)：图像 + 掩码图像 + GT 栅格（root/calc/5 点/瓣环）；标签 0/1。"""

    def __init__(self, entries, p_lo, p_hi):
        self.entries = entries
        self.p_lo, self.p_hi = float(p_lo), float(p_hi)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        img = np.asanyarray(nib.load(e["image"]).dataobj, dtype=np.float32)
        img = (np.clip(img, self.p_lo, self.p_hi) - self.p_lo) / (self.p_hi - self.p_lo)
        root = (np.asanyarray(nib.load(e["root"]).dataobj) > 0).astype(np.float32)
        calc = (np.asanyarray(nib.load(e["calc"]).dataobj) > 0).astype(np.float32)
        shape = img.shape
        chans = [img, img * root, img * calc, root, calc]
        for n in LANDMARKS:
            chans.append(_load_or_zeros(f"{e['targets']}/{n}_heatmap.nii.gz", shape))
        chans.append(_load_or_zeros(f"{e['targets']}/annulus_ring.nii.gz", shape))
        x = np.stack(chans).astype(np.float32)
        return torch.from_numpy(x), torch.tensor(float(e["label"]))


def build_entries(dl, labels, fold, part, label_col):
    out = []
    for e in dl["folds"][f"fold_{fold}"][part]:
        cid = e["case_id"]
        pid = cid.split("_", 1)[-1]
        r = labels.get(pid)
        if r is None:
            continue
        d = os.path.dirname(e["image"])
        rp = f"{d}/root_crop.nii.gz"
        cp = f"{d}/calcification_crop.nii.gz"
        if not (os.path.exists(rp) and os.path.exists(cp)):
            continue
        out.append(dict(case_id=cid, image=e["image"], root=rp, calc=cp,
                        targets=f"{d}/targets", label=int(float(r[label_col]))))
    return out


# ------------------------------------------------------------------ 模型
class MerlinCls(nn.Module):
    def __init__(self, ckpt=None, adabn=True, in_ch=IN_CH, hidden=512, drop=0.3):
        super().__init__()
        self.adabn = adabn
        self.encoder = build_encoder(ckpt)
        # 第一层卷积扩到 in_ch：前 3 通道沿用预训练权重，其余用三通道均值初始化
        old = self.encoder.conv1
        new = nn.Conv3d(in_ch, old.out_channels, old.kernel_size, old.stride,
                        old.padding, bias=old.bias is not None)
        with torch.no_grad():
            n0 = old.in_channels
            new.weight[:, :n0] = old.weight
            if in_ch > n0:
                new.weight[:, n0:] = old.weight.mean(dim=1, keepdim=True).expand(
                    -1, in_ch - n0, *old.kernel_size)
            if old.bias is not None:
                new.bias.copy_(old.bias)
        self.encoder.conv1 = new
        self.head = nn.Sequential(
            nn.Dropout(drop), nn.Linear(2048, hidden), nn.SiLU(inplace=True),
            nn.Dropout(drop), nn.Linear(hidden, 1))

    def train(self, mode=True):
        super().train(mode)
        if mode and not self.adabn:
            for m in self.encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, x):
        x = torch.flip(x, dims=(2, 3))       # LPS → Merlin RAS
        _, _, skips = self.encoder(x)
        feat = skips[5].mean(dim=(2, 3, 4))  # layer4 GAP
        return self.head(feat).squeeze(1)


# ------------------------------------------------------------------ 指标
def rank_auc(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def compute_metrics(y, p, th=0.5):
    y = np.asarray(y)
    pred = (np.asarray(p) >= th).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(f1=f1, auc=rank_auc(y, p),
                acc=(tp + tn) / max(len(y), 1),
                sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        p = torch.sigmoid(model(x))
        ys += y.tolist()
        ps += p.float().cpu().tolist()
    model.train()
    return compute_metrics(ys, ps)


# ------------------------------------------------------------------ 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--label", default="outcome", choices=["outcome", "strict"])
    ap.add_argument("--labels", default=f"{WORK}/lbbb_labels.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arch", default="merlin", choices=["merlin"])
    ap.add_argument("--adabn", action="store_true")
    ap.add_argument("--merlin-ckpt", default=None)
    ap.add_argument("--enc-lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-interval", type=int, default=5)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iters", type=int, default=0)
    args = ap.parse_args()
    if not args.out:
        ap.error("--out 必填")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = GRIDS["merlin"]
    shape = spec["size"]
    p_lo, p_hi = spec["hu"]

    labels = {r["pid"]: r for r in csv.DictReader(open(args.labels, encoding="utf-8"))}
    dl = json.load(open(f"{WORK}/merlin/datalist.json"))
    train_e = build_entries(dl, labels, args.fold, "train", args.label)
    val_e = build_entries(dl, labels, args.fold, "val", args.label)
    if not train_e or not val_e:
        raise SystemExit("fold 内没有带标签且 mask 齐全的病例")

    train_loader = DataLoader(LBBBDataset(train_e, p_lo, p_hi), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(LBBBDataset(val_e, p_lo, p_hi), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    model = MerlinCls(args.merlin_ckpt, adabn=args.adabn).to(device)
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")
            and p.requires_grad]
    opt = torch.optim.AdamW([{"params": head, "lr": args.lr},
                             {"params": enc, "lr": args.enc_lr}],
                            weight_decay=args.wd)
    pos = sum(e["label"] for e in train_e)
    neg = len(train_e) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=device)
    print(f"fold={args.fold} label={args.label} train={len(train_e)} (pos {pos}) "
          f"val={len(val_e)} pos_weight={float(pos_weight):.2f} in_ch={IN_CH} "
          f"encoder {sum(p.numel() for p in enc)/1e6:.1f}M @ {args.enc_lr} "
          f"adabn={args.adabn}")

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        p = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    os.makedirs(args.out, exist_ok=True)
    fields = ["epoch", "lr", "loss", "sec", "f1", "auc", "acc", "sens", "spec"]
    log_path = f"{args.out}/log.csv"
    best, best_ep = -1.0, -1
    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            R, t = random_affine(x.shape[0], device)
            x = warp(x, R, t, tuple(x.shape[2:]))
            logit = model(x)
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            acc += loss.item(); n += 1
            if args.max_iters and n >= args.max_iters:
                break
        sched.step()
        dt = time.time() - t0
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "loss": acc / max(n, 1),
               "sec": dt}
        msg = f"ep {ep:3d} loss {row['loss']:.4f} {dt:5.1f}s"
        if (ep + 1) % args.val_interval == 0 or ep == args.epochs - 1:
            m = evaluate(model, val_loader, device)
            row.update(m)
            msg += (f" | val F1 {m['f1']:.3f} AUC {m['auc']:.3f} "
                    f"sens {m['sens']:.2f} spec {m['spec']:.2f}")
            if m["auc"] > best + 1e-4:
                best, best_ep = m["auc"], ep
                torch.save({"model": model.state_dict(), "epoch": ep, "val": m,
                            "args": vars(args)}, f"{args.out}/best.pth")
            if ep - best_ep >= args.patience:
                print(f"early stop at {ep} (best AUC {best:.3f} @ {best_ep})")
                break
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "best_ep": best_ep, "args": vars(args)}, f"{args.out}/last.pth")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})
        print(msg, flush=True)
    print(f"done. best AUC {best:.3f} @ ep {best_ep}")
    if device.type == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
