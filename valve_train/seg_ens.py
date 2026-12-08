"""E4c：同一折的 E4（E4a）与 E4b 模型做滑窗集成（0.7*A + 0.3*B）。

两个模型用同一套 train（fold 相同），只是配方不同；在各自的 val fold 上平均概率，
无数据泄漏。

    python -m valve_train.seg_ens --run-a logs/20261202_222658 \
        --run-b logs/20261203_152551 --weight 0.7 --th 0.5
"""
from __future__ import annotations

import argparse
import json

import nibabel as nib
import numpy as np
import torch

from valve_prep.common import GRIDS
from valve_train.seg import case_dice, case_iou, with_masks
from valve_train.train import build_model


def load(run):
    ck = torch.load(f"{run}/best.pth", map_location="cpu")
    a = ck["args"]
    m = build_model(a["arch"], 1, a["init_filters"],
                    [int(v) for v in a["blocks_down"].split(",")],
                    a.get("merlin_ckpt"), a.get("adabn", False))
    m.load_state_dict(ck["model"])
    return m.to("cuda").eval(), a


def starts(H, P, S):
    xs = list(range(0, H - P + 1, S))
    if not xs or xs[-1] != H - P:
        xs.append(H - P)
    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True, help="E4 的 run 目录")
    ap.add_argument("--run-b", required=True, help="E4b 的 run 目录")
    ap.add_argument("--weight", type=float, default=0.7, help="A 的权重")
    ap.add_argument("--th", type=float, default=0.5)
    ap.add_argument("--stride", default="", help="滑窗步长 X,Y,Z；空 = patch/2")
    args = ap.parse_args()

    ma, aa = load(args.run_a)
    mb, ab = load(args.run_b)
    assert aa["fold"] == ab["fold"], "两个模型的 fold 必须相同"
    spec = GRIDS["merlin"]
    dl = json.load(open("work/prep/merlin/datalist.json"))
    val = with_masks(dl["folds"][f"fold_{aa['fold']}"]["val"], "calc")
    P = np.array((64, 64, 32))
    S = np.array([int(v) for v in args.stride.split(",")]) if args.stride else P // 2

    dices, ious = [], []
    with torch.no_grad():
        for e in val:
            img = np.asanyarray(nib.load(e["image"]).dataobj, dtype=np.float32)
            img = (np.clip(img, -1000, 1000) + 1000) / 2000
            m = np.asanyarray(nib.load(e["mask"]).dataobj) > 0
            H = np.asarray(img.shape)
            patches, slices = [], []
            for x in starts(H[0], P[0], S[0]):
                for y in starts(H[1], P[1], S[1]):
                    for z in starts(H[2], P[2], S[2]):
                        patches.append(img[x:x + P[0], y:y + P[1], z:z + P[2]])
                        slices.append((slice(x, x + P[0]), slice(y, y + P[1]),
                                       slice(z, z + P[2])))
            pa = np.zeros(H, dtype=np.float32)
            pb = np.zeros(H, dtype=np.float32)
            cnt = np.zeros(H, dtype=np.float32)
            for i in range(0, len(patches), 8):
                b = torch.from_numpy(np.stack(patches[i:i + 8])[:, None]).to("cuda")
                oa = torch.sigmoid(ma(b)).cpu().numpy()[:, 0]
                ob = torch.sigmoid(mb(b)).cpu().numpy()[:, 0]
                for j, sl in enumerate(slices[i:i + 8]):
                    pa[sl] += oa[j]
                    pb[sl] += ob[j]
                    cnt[sl] += 1
            pa /= np.maximum(cnt, 1)
            pb /= np.maximum(cnt, 1)
            p = args.weight * pa + (1 - args.weight) * pb
            pred = torch.from_numpy((p > args.th).astype(np.float32))
            gt = torch.from_numpy(m.astype(np.float32))
            dices.append(case_dice(pred, gt))
            ious.append(case_iou(pred, gt))
    print(f"fold {aa['fold']}  w={args.weight}  th={args.th}  n={len(dices)}")
    print(f"dice {np.mean(dices):.4f}  iou {np.mean(ious):.4f}")


if __name__ == "__main__":
    main()
