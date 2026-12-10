"""E7d：同折 deep（11 通道） + 描述子的概率集成。

deep 与描述子用同一折的同一训练集；在 val 上按权重 w 平均概率（w 为 deep 权重）。
注意 deep 的 best.pth 是按该 val AUC 选的，集成评估略偏乐观。

    python -m valve_train.lbbb_ens \
        --runs "logs/20261209_141352 logs/20261209_151221 logs/20261209_162033"
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from valve_prep.common import GRIDS, WORK
from valve_train.cls import LBBBDataset, MerlinCls, build_entries
from valve_train.lbbb_tab import FEATURES, extract, metrics


FEAT_CACHE = {}


def get_feat(e):
    cid = e["case_id"]
    if cid not in FEAT_CACHE:
        FEAT_CACHE[cid] = extract(e)
    return FEAT_CACHE[cid]


def desc_probs(train_e, val_e):
    def feats(entries):
        X = np.array([[get_feat(e)[k] for k in FEATURES] for e in entries], dtype=float)
        y = np.array([e["label"] for e in entries])
        return X, y
    Xtr, ytr = feats(train_e)
    Xva, yva = feats(val_e)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1], yva


def deep_probs(run, val_e, device):
    ck = torch.load(f"{run}/best.pth", map_location="cpu")
    a = ck["args"]
    model = MerlinCls(a.get("merlin_ckpt"), adabn=a.get("adabn", False)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ds = LBBBDataset(val_e, *GRIDS["merlin"]["hu"])
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    ps, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += torch.sigmoid(model(x.to(device))).cpu().tolist()
            ys += y.tolist()
    return np.array(ps), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True,
                    help="三折的 cls run 目录，空格分隔")
    ap.add_argument("--labels", default=f"{WORK}/lbbb_labels.csv")
    ap.add_argument("--label", default="outcome", choices=["outcome", "strict"])
    args = ap.parse_args()
    runs = args.runs.split()
    assert len(runs) == 3, "需要 fold 0/1/2 三个 run 目录"

    labels = {r["pid"]: r for r in csv.DictReader(open(args.labels, encoding="utf-8"))}
    dl = json.load(open(f"{WORK}/merlin/datalist.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
    res = {w: [] for w in weights}
    per_fold = []
    for f in range(3):
        train_e = build_entries(dl, labels, f, "train", args.label)
        val_e = build_entries(dl, labels, f, "val", args.label)
        pd_, yd = deep_probs(runs[f], val_e, device)
        pt, yt = desc_probs(train_e, val_e)
        assert np.array_equal(yd, yt), "val 顺序不一致"
        for w in weights:
            res[w].append(metrics(yt, w * pd_ + (1 - w) * pt))
        per_fold.append({"deep": metrics(yt, pd_), "desc": metrics(yt, pt)})
        print(f"fold {f}: deep F1 {per_fold[-1]['deep']['f1']:.3f} "
              f"AUC {per_fold[-1]['deep']['auc']:.3f} | "
              f"desc F1 {per_fold[-1]['desc']['f1']:.3f} "
              f"AUC {per_fold[-1]['desc']['auc']:.3f}")

    print("w(deep)  meanF1  meanAUC")
    best_w, best_auc = 0.5, -1
    for w in weights:
        f1 = np.mean([r["f1"] for r in res[w]])
        auc = np.mean([r["auc"] for r in res[w]])
        print(f"{w:.1f}      {f1:.3f}   {auc:.3f}")
        if auc > best_auc:
            best_auc, best_w = auc, w
    print("best w", best_w, "mean AUC", round(best_auc, 3),
          "mean F1", round(np.mean([r["f1"] for r in res[best_w]]), 3))


if __name__ == "__main__":
    main()
