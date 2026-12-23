"""E5：瓣环平面自动定位（E3c 初始化，K 点热图回归 → 拟合平面）。

目标：由 plane.json 的 (center, normal, radius) 生成 K 个圆周点（世界 LPS → 裁剪体素坐标）；
模型预测 K 个高斯热图；评估时取亚体素峰值 → SVD 拟合平面 → 与 GT 平面比：法向夹角、中心距离。
指标：夹角 ≤ 4°、中心距离 ≤ 2 mm。

    bash run_plane.sh --fold 0 --arch merlin --adabn \
        --merlin-ckpt logs/20261125_184020/encoder.pth
    # 冒烟
    python -m valve_train.plane --fold 0 --arch merlin --adabn \
        --merlin-ckpt logs/20261125_184020/encoder.pth --out /tmp/plane_smoke --epochs 1 --max-iters 2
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
from torch.utils.data import DataLoader, Dataset

from valve_prep.common import GRIDS, WORK
from valve_train.data import (gaussian_heatmaps, random_affine, subvoxel_peak,
                              warp, warp_points)
from valve_train.losses import LandmarkHeatmapLoss
from valve_train.merlin_net import MerlinUNet

K = 6


def plane_to_points(pl, affine, k=K):
    """plane.json（世界 LPS 的 center/normal/radius）→ k 个圆周点在裁剪体素坐标（X,Y,Z）。"""
    c = np.asarray(pl["center"], dtype=float)
    n = np.asarray(pl["normal"], dtype=float)
    n = n / np.linalg.norm(n)
    r = float(pl["radius"])
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ n) * n
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    pts = np.array([c + r * (math.cos(t) * e1 + math.sin(t) * e2)
                    for t in np.linspace(0, 2 * math.pi, k, endpoint=False)])
    ras = np.c_[-pts[:, 0], -pts[:, 1], pts[:, 2], np.ones(k)]
    vox = ras @ np.linalg.inv(affine).T
    return vox[:, :3].astype(np.float32)


def with_plane(entries):
    out = []
    for e in entries:
        p = os.path.join(os.path.dirname(e["image"]), "plane.json")
        if not os.path.exists(p):
            continue
        pl = json.load(open(p))
        if not pl or "center" not in pl:
            continue
        out.append({**e, "plane": p})
    return out


class PlaneDataset(Dataset):
    def __init__(self, entries, p_lo, p_hi, k=K):
        self.entries = entries
        self.p_lo, self.p_hi = float(p_lo), float(p_hi)
        self.k = k

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        img = nib.load(e["image"])
        arr = np.asanyarray(img.dataobj, dtype=np.float32)
        arr = (np.clip(arr, self.p_lo, self.p_hi) - self.p_lo) / (self.p_hi - self.p_lo)
        pts = plane_to_points(json.load(open(e["plane"])), img.affine, self.k)
        exist = np.ones(self.k, dtype=np.float32)
        return torch.from_numpy(arr)[None], torch.from_numpy(pts), torch.from_numpy(exist)


@torch.no_grad()
def evaluate_plane(model, loader, entries, device):
    """预测 K 点 → 世界 LPS → SVD 拟合平面；返回夹角(°)和中心距离(mm)。"""
    model.eval()
    angles, dists = [], []
    idx = 0
    for img, pts, exist in loader:
        pred = subvoxel_peak(torch.sigmoid(model(img.to(device)))).cpu().numpy()
        for j in range(pred.shape[0]):
            e = entries[idx]
            idx += 1
            pl = json.load(open(e["plane"]))
            c_gt = np.asarray(pl["center"], dtype=float)
            n_gt = np.asarray(pl["normal"], dtype=float)
            n_gt = n_gt / np.linalg.norm(n_gt)
            A = nib.load(e["image"]).affine
            p = pred[j].astype(float)
            ras = (A @ np.c_[p, np.ones(len(p))].T).T[:, :3]
            lps = np.c_[-ras[:, 0], -ras[:, 1], ras[:, 2]]
            c = lps.mean(0)
            n = np.linalg.svd(lps - c, full_matrices=False)[2][-1]
            angles.append(float(np.degrees(np.arccos(np.clip(abs(n @ n_gt), 0, 1)))))
            dists.append(float(np.linalg.norm(c - c_gt)))
    model.train()
    return dict(angle=float(np.mean(angles)), center=float(np.mean(dists)),
                angle_med=float(np.median(angles)), center_med=float(np.median(dists)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="merlin", choices=list(GRIDS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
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
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--w-mse", type=float, default=0.5)
    ap.add_argument("--w-dice", type=float, default=1.0)
    ap.add_argument("--w-wing", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iters", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = GRIDS[args.grid]
    shape = spec["size"]
    spacing = spec["spacing"]
    p_lo, p_hi = spec["hu"]

    dl = json.load(open(f"{WORK}/{args.grid}/datalist.json"))
    train_e = with_plane(dl["folds"][f"fold_{args.fold}"]["train"])
    val_e = with_plane(dl["folds"][f"fold_{args.fold}"]["val"])
    train_loader = DataLoader(PlaneDataset(train_e, p_lo, p_hi, args.k), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(PlaneDataset(val_e, p_lo, p_hi, args.k), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    model = MerlinUNet(args.k, ckpt=args.merlin_ckpt, adabn=args.adabn).to(device)
    criterion = LandmarkHeatmapLoss(args.w_mse, args.w_dice, args.w_wing).to(device)
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    dec = [p for n, p in model.named_parameters()
           if not n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": dec, "lr": args.lr},
                             {"params": enc, "lr": args.enc_lr}],
                            weight_decay=args.wd)
    print(f"fold={args.fold} train={len(train_e)} val={len(val_e)} k={args.k} "
          f"encoder {sum(p.numel() for p in enc)/1e6:.1f}M @ {args.enc_lr} adabn={args.adabn}")

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        p = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    os.makedirs(args.out, exist_ok=True)
    fields = ["epoch", "lr", "loss", "sec", "angle", "center", "angle_med", "center_med"]
    log_path = f"{args.out}/log.csv"
    best, best_ep = float("inf"), -1
    for ep in range(args.epochs):
        model.train()
        t0, n, acc = time.time(), 0, 0.0
        for img, pts, exist in train_loader:
            img, pts, exist = img.to(device, non_blocking=True), pts.to(device), exist.to(device)
            R, t = random_affine(img.shape[0], device)
            img_a = warp(img, R, t, shape)
            pts_a = warp_points(pts, R, t, shape)
            hm = gaussian_heatmaps(pts_a, exist, shape, spacing, args.sigma)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(img_a)
            loss = criterion(torch.sigmoid(logits.float()), hm, exist)["total"]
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
            m = evaluate_plane(model, val_loader, val_e, device)
            row.update(m)
            msg += (f" | val angle {m['angle']:.2f}° (med {m['angle_med']:.2f}) "
                    f"center {m['center']:.2f}mm (med {m['center_med']:.2f})")
            score = m["angle"] / 4.0 + m["center"] / 2.0
            if score < best - 1e-4:
                best, best_ep = score, ep
                torch.save({"model": model.state_dict(), "epoch": ep, "val": m,
                            "score": score, "args": vars(args)}, f"{args.out}/best.pth")
            if ep - best_ep >= args.patience:
                print(f"early stop at {ep} (best score {best:.3f} @ {best_ep})")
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
    print(f"done. best score {best:.3f} @ ep {best_ep}")
    if device.type == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")


if __name__ == "__main__":
    main()
