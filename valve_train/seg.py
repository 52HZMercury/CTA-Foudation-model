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
    """返回 (image (1,X,Y,Z) [0,1], mask (1,X,Y,Z) 0/1)。

    patch 不为空时做前景中心采样：~fg_prob 的样本以随机前景体素为中心裁 patch，
    其余随机位置。验证集用整卷（patch=None）。
    """

    def __init__(self, entries, p_lo, p_hi, patch=None, fg_prob=0.0, fg_jitter=0.0):
        self.entries = entries
        self.p_lo, self.p_hi = float(p_lo), float(p_hi)
        self.patch = tuple(int(v) for v in patch) if patch else None
        self.fg_prob = float(fg_prob)
        self.fg_jitter = float(fg_jitter)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        img = np.asanyarray(nib.load(e["image"]).dataobj, dtype=np.float32)
        img = (np.clip(img, self.p_lo, self.p_hi) - self.p_lo) / (self.p_hi - self.p_lo)
        m = np.asanyarray(nib.load(e["mask"]).dataobj)
        m = (m > 0).astype(np.float32)
        if self.patch is not None:
            img, m = self._crop(img, m)
        return torch.from_numpy(img)[None], torch.from_numpy(m)[None]

    def _crop(self, img, m):
        H = np.asarray(img.shape)
        P = np.asarray(self.patch)
        if (H < P).any():
            return img, m
        if self.fg_prob > 0 and m.any() and np.random.rand() < self.fg_prob:
            fg = np.argwhere(m > 0)
            c = fg[np.random.randint(len(fg))]
            j = (np.random.rand(3) * 2 - 1) * self.fg_jitter * P
            s = np.clip(c - P // 2 + j, 0, H - P)
        else:
            s = np.random.randint(0, H - P + 1)
        s = s.astype(int)
        sl = tuple(slice(s[d], s[d] + P[d]) for d in range(3))
        return img[sl], m[sl]


def with_masks(entries, target):
    out = []
    for e in entries:
        p = os.path.join(os.path.dirname(e["image"]), MASK_FILES[target])
        if os.path.exists(p):
            out.append({**e, "mask": p})
    return out


# ------------------------------------------------------------------ 损失 / 评估
def seg_loss(logits, target, pos_weight, w_bce=1.0, alpha=0.5, beta=0.5):
    """BCE + Tversky；alpha=beta=0.5 时等价于 Dice（alpha 罚 FP、beta 罚 FN）。"""
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    p = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    tp = (p * target).sum(dims)
    fp = (p * (1 - target)).sum(dims)
    fn = ((1 - p) * target).sum(dims)
    tv = (tp + 1) / (tp + alpha * fp + beta * fn + 1)
    return w_bce * bce + (1 - tv).mean()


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


def _tile_starts(H, P, S):
    xs = list(range(0, H - P + 1, S))
    if not xs or xs[-1] != H - P:
        xs.append(H - P)
    return xs


@torch.no_grad()
def evaluate_sw(model, entries, p_lo, p_hi, patch, stride, device, batch=8, th=0.5):
    """滑窗推理：按 patch 平铺整卷、概率平均，再算逐例 Dice/IoU。"""
    model.eval()
    P = np.asarray(patch)
    S = np.asarray(stride) if stride else P // 2
    dices, ious = [], []
    for e in entries:
        img = np.asanyarray(nib.load(e["image"]).dataobj, dtype=np.float32)
        img = (np.clip(img, p_lo, p_hi) - p_lo) / (p_hi - p_lo)
        m = np.asanyarray(nib.load(e["mask"]).dataobj) > 0
        H = np.asarray(img.shape)
        prob = np.zeros(H, dtype=np.float32)
        cnt = np.zeros(H, dtype=np.float32)
        patches, slices = [], []
        for x in _tile_starts(H[0], P[0], S[0]):
            for y in _tile_starts(H[1], P[1], S[1]):
                for z in _tile_starts(H[2], P[2], S[2]):
                    patches.append(img[x:x + P[0], y:y + P[1], z:z + P[2]])
                    slices.append((slice(x, x + P[0]), slice(y, y + P[1]), slice(z, z + P[2])))
        for i in range(0, len(patches), batch):
            b = torch.from_numpy(np.stack(patches[i:i + batch])[:, None]).to(device)
            out = torch.sigmoid(model(b)).cpu().numpy()[:, 0]
            for j, sl in enumerate(slices[i:i + batch]):
                prob[sl] += out[j]
                cnt[sl] += 1
        prob /= np.maximum(cnt, 1)
        pred = torch.from_numpy((prob > th).astype(np.float32))
        gt = torch.from_numpy(m.astype(np.float32))
        dices.append(case_dice(pred, gt))
        ious.append(case_iou(pred, gt))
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
    ap.add_argument("--patch", default="",
                    help="前景中心 patch 尺寸 X,Y,Z（如 64,64,32）；空=整卷")
    ap.add_argument("--fg-prob", type=float, default=0.8,
                    help="patch 以随机前景体素为中心的概率")
    ap.add_argument("--fg-jitter", type=float, default=0.0,
                    help="前景中心的随机偏移（patch 尺寸比例），0=严格居中")
    ap.add_argument("--w-bce", type=float, default=1.0,
                    help="BCE 权重；钙化建议 0.1（Dice/Tversky 主导）")
    ap.add_argument("--tversky-alpha", type=float, default=0.5, help="Tversky FP 权重")
    ap.add_argument("--tversky-beta", type=float, default=0.5, help="Tversky FN 权重")
    ap.add_argument("--sw", action="store_true",
                    help="patch 训练时用滑窗推理验证（整卷 Dice）")
    ap.add_argument("--sw-stride", default="", help="滑窗步长 X,Y,Z；空 = patch/2")
    ap.add_argument("--sw-th", type=float, default=0.5, help="滑窗验证的二值化阈值")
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
    patch = tuple(int(v) for v in args.patch.split(",")) if args.patch else None
    stride = tuple(int(v) for v in args.sw_stride.split(",")) if args.sw_stride else None
    dl = json.load(open(f"{WORK}/{args.grid}/datalist.json"))

    if args.split:                                    # 只评估外部集
        entries = with_masks(dl["external"], args.target)
        loader = DataLoader(SegDataset(entries, p_lo, p_hi), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers)
        model = build_model(args.arch, 1, args.init_filters,
                            [int(v) for v in args.blocks_down.split(",")],
                            args.merlin_ckpt, args.adabn).to(device)
        if args.eval_ckpt:
            ck = torch.load(args.eval_ckpt, map_location="cpu")
            model.load_state_dict(ck["model"])
        print(f"external {args.target} n={len(entries)}")
        if patch is not None:
            print(json.dumps(evaluate_sw(model, entries, p_lo, p_hi, patch, stride, device,
                                         th=args.sw_th), indent=1))
        else:
            print(json.dumps(evaluate(model, loader, device), indent=1))
        return
    if not args.out:
        ap.error("--out 必填（训练时）")

    f = dl["folds"][f"fold_{args.fold}"]
    train_e = with_masks(f["train"], args.target)
    val_e = with_masks(f["val"], args.target)
    train_loader = DataLoader(SegDataset(train_e, p_lo, p_hi, patch, args.fg_prob,
                                         args.fg_jitter),
                              batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(SegDataset(val_e, p_lo, p_hi), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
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
          f"shape={shape} patch={patch} fg_prob={args.fg_prob} jitter={args.fg_jitter} "
          f"pos_weight={pos_weight} w_bce={args.w_bce} "
          f"tv=({args.tversky_alpha},{args.tversky_beta}) sw_th={args.sw_th}")

    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for img, mask in train_loader:
            img, mask = img.to(device, non_blocking=True), mask.to(device)
            R, t = random_affine(img.shape[0], device)
            sh = tuple(img.shape[2:])
            img_a = warp(img, R, t, sh)
            mask_a = warp(mask, R, t, sh, mode="nearest")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(img_a)
            loss = seg_loss(logits.float(), mask_a, pos_weight, args.w_bce,
                            args.tversky_alpha, args.tversky_beta)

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
            if args.sw and patch is not None:
                m = evaluate_sw(model, val_e, p_lo, p_hi, patch, stride, device,
                                th=args.sw_th)
            else:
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
