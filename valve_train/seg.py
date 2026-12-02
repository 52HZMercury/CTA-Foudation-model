"""主动脉根 / 钙化分割的下游任务，用 E3c（SimSiam）自监督编码器初始化。

    # 3 折（与标志点任务同一套 fold）
    bash run_seg.sh --target root --arch merlin --adabn --merlin-ckpt logs/20261125_184020/encoder.pth
    bash run_seg.sh --target calc --arch merlin --adabn --merlin-ckpt logs/20261125_184020/encoder.pth
    # 从零基线（SegResNetDS）
    bash run_seg.sh --target root --arch segresnet
    # carry 外部集评估
    python -m valve_train.seg --target root --split external --eval-ckpt logs/<TS>/best.pth
    # 冒烟
    python -m valve_train.seg --target root --arch merlin --adabn \
        --merlin-ckpt logs/20261125_184020/encoder.pth --out /tmp/seg_smoke --epochs 1 --max-iters 2

数据：datalist.json 的 folds（与 E0/E2/E3 同一折），只保留有对应 mask 的病例；
image = image_crop.nii.gz，mask = root_crop.nii.gz / calcification_crop.nii.gz（Merlin 栅格 224×224×160）。
loss = BCEWithLogits(pos_weight) + Dice；val 报逐例硬 Dice / IoU，按 val Dice 早停。
缺 mask 的病例直接排除（不当作全零监督）；全零 GT 的病例在评估里按"预测为空=1"处理。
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from valve_prep.common import GRIDS, WORK
from valve_train.data import random_affine, warp
from valve_train.train import build_model

MASK_FILES = {"root": "root_crop.nii.gz", "calc": "calcification_crop.nii.gz"}


# ------------------------------------------------------------------ 数据
class SegDataset(Dataset):
    """返回 (image (1,X,Y,Z) [0,1], mask (1,X,Y,Z) 0/1)。"""

    def __init__(self, entries, p_lo, p_hi):
        self.entries = entries
        self.p_lo, self.p_hi = float(p_lo), float(p_hi)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        img = np.asanyarray(nib.load(e["image"]).dataobj, dtype=np.float32)
        img = (np.clip(img, self.p_lo, self.p_hi) - self.p_lo) / (self.p_hi - self.p_lo)
        m = np.asanyarray(nib.load(e["mask"]).dataobj)
        return torch.from_numpy(img)[None], torch.from_numpy((m > 0).astype(np.float32))[None]


def with_masks(entries, target):
    out = []
    for e in entries:
        p = os.path.join(os.path.dirname(e["image"]), MASK_FILES[target])
        if os.path.exists(p):
            out.append({**e, "mask": p})
    return out


# ------------------------------------------------------------------ 损失 / 评估
def seg_loss(logits, target, pos_weight):
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    p = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    inter = (p * target).sum(dims)
    dice = 1 - (2 * inter + 1) / (p.sum(dims) + target.sum(dims) + 1)
    return bce + dice.mean()


def case_dice(p, t):
    ps, ts, inter = float(p.sum()), float(t.sum()), float((p * t).sum())
    if ts == 0:
        return 1.0 if ps == 0 else 0.0
    if ps == 0:
        return 0.0
    return 2 * inter / (ps + ts)


def case_iou(p, t):
    union = float(((p + t) > 0).sum())
    return 1.0 if union == 0 else float((p * t).sum()) / union


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, ious = [], []
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        pred = (torch.sigmoid(model(img)) > 0.5).float()
        for b in range(pred.shape[0]):
            dices.append(case_dice(pred[b, 0], mask[b, 0]))
            ious.append(case_iou(pred[b, 0], mask[b, 0]))
    model.train()
    return {"dice": float(np.mean(dices)), "iou": float(np.mean(ious))}


# ------------------------------------------------------------------ 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=list(MASK_FILES),
                    help="root=主动脉根；calc=钙化")
    ap.add_argument("--grid", default="merlin", choices=list(GRIDS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split", default=None, help="external：只评估 carry 外部集")
    ap.add_argument("--eval-ckpt", default=None, help="--split external 时加载的 best.pth")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arch", default="merlin", choices=["merlin", "segresnet"])
    ap.add_argument("--adabn", action="store_true")
    ap.add_argument("--merlin-ckpt", default=None,
                    help="Merlin 编码器初始化（E3c: logs/20261125_184020/encoder.pth）")
    ap.add_argument("--enc-lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-interval", type=int, default=5)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="BCE 前景权重；默认 root 5 / calc 50")
    ap.add_argument("--init-filters", type=int, default=32)
    ap.add_argument("--blocks-down", default="1,2,2,4,4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iters", type=int, default=0, help=">0 时每个 epoch 只跑这么多 batch（冒烟用）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = GRIDS[args.grid]
    shape = spec["size"]
    p_lo, p_hi = spec["hu"]
    pos_weight = args.pos_weight if args.pos_weight is not None else \
        (5.0 if args.target == "root" else 50.0)
    ds = lambda e: SegDataset(e, p_lo, p_hi)
    dl = json.load(open(f"{WORK}/{args.grid}/datalist.json"))

    if args.split:                                    # 只评估外部集
        entries = with_masks(dl["external"], args.target)
        loader = DataLoader(ds(entries), batch_size=args.batch, shuffle=False,
                            num_workers=args.workers)
        model = build_model(args.arch, 1, args.init_filters,
                            [int(v) for v in args.blocks_down.split(",")],
                            args.merlin_ckpt, args.adabn).to(device)
        if args.eval_ckpt:
            ck = torch.load(args.eval_ckpt, map_location="cpu")
            model.load_state_dict(ck["model"])
        print(f"external {args.target} n={len(entries)}")
        print(json.dumps(evaluate(model, loader, device), indent=1))
        return
    if not args.out:
        ap.error("--out 必填（训练时）")

    f = dl["folds"][f"fold_{args.fold}"]
    train_e = with_masks(f["train"], args.target)
    val_e = with_masks(f["val"], args.target)
    train_loader = DataLoader(ds(train_e), batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(ds(val_e), batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    model = build_model(args.arch, 1, args.init_filters,
                        [int(v) for v in args.blocks_down.split(",")],
                        args.merlin_ckpt, args.adabn).to(device)
    if args.arch == "merlin":
        enc = [p for p in model.encoder.parameters() if p.requires_grad]
        dec = [p for n, p in model.named_parameters()
               if not n.startswith("encoder.") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": dec, "lr": args.lr},
                                 {"params": enc, "lr": args.enc_lr}],
                                weight_decay=args.wd)
        print(f"param groups: decoder {sum(p.numel() for p in dec)/1e6:.1f}M @ {args.lr}, "
              f"encoder {sum(p.numel() for p in enc)/1e6:.1f}M @ {args.enc_lr} "
              f"adabn={args.adabn}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        p = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    os.makedirs(args.out, exist_ok=True)
    fields = ["epoch", "lr", "loss", "sec", "dice", "iou"]
    log_path = f"{args.out}/log.csv"
    best, best_ep = -1.0, -1
    print(f"target={args.target} fold={args.fold} train={len(train_e)} val={len(val_e)} "
          f"shape={shape} pos_weight={pos_weight}")

    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for img, mask in train_loader:
            img, mask = img.to(device, non_blocking=True), mask.to(device)
            R, t = random_affine(img.shape[0], device)
            img_a = warp(img, R, t, shape)
            mask_a = warp(mask, R, t, shape, mode="nearest")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(img_a)
            loss = seg_loss(logits.float(), mask_a, pos_weight)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()

            acc += loss.item(); n += 1
            if args.max_iters and n >= args.max_iters:
                break
        sched.step()
        dt = time.time() - t0

        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "loss": acc / max(n, 1), "sec": dt}
        msg = f"ep {ep:3d} loss {row['loss']:.4f} {dt:5.1f}s"

        if (ep + 1) % args.val_interval == 0 or ep == args.epochs - 1:
            m = evaluate(model, val_loader, device)
            row.update(m)
            msg += f" | val Dice {m['dice']:.4f}  IoU {m['iou']:.4f}"
            if m["dice"] > best + 1e-4:
                best, best_ep = m["dice"], ep
                torch.save({"model": model.state_dict(), "epoch": ep, "val": m,
                            "args": vars(args)}, f"{args.out}/best.pth")
            if ep - best_ep >= args.patience:
                print(f"early stop at {ep} (best Dice {best:.4f} @ {best_ep})")
                break

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "best_ep": best_ep}, f"{args.out}/last.pth")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})
        print(msg, flush=True)

    print(f"done. best Dice {best:.4f} @ ep {best_ep}")
    if device.type == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
