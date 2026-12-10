"""E7b：基于 GT 解剖描述子的 LBBB 二分类（逻辑回归 / GBDT）。

从 Merlin 裁剪数据和 GT 栅格计算可解释特征：钙化体积/连通块、相对瓣环平面的高度与周向分布、
R-N 连合下方"危险区"、冠脉开口高度、瓣环几何、点间距、root 体积等；用与 E7 相同的 3 折评估。

    python -m valve_train.lbbb_tab --label outcome
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from valve_prep.common import GRIDS, WORK

SP = np.array(GRIDS["merlin"]["spacing"], dtype=float)
VOX_ML = float(np.prod(SP)) / 1000.0
FEATURES = [
    "calc_vol_ml", "calc_ncomp", "calc_maxcomp_ml", "calc_mean_hu",
    "calc_centroid_h", "calc_centroid_r", "calc_min_h", "calc_max_h",
    "calc_vol_below_ml", "calc_vol_above_ml",
    "calc_vol_L_ml", "calc_vol_R_ml", "calc_vol_N_ml", "calc_vol_danger_ml",
    "root_vol_ml", "annulus_radius", "annulus_h_std",
    "LCA_h_mm", "RCA_h_mm", "dist_LR", "dist_RN", "dist_NL",
]


def _mm(idx):
    return np.asarray(idx, dtype=np.float64) * SP


def extract(e):
    img = nib.load(e["image"])
    arr = np.asanyarray(img.dataobj).astype(np.float32)
    calc = np.asanyarray(nib.load(e["calc"]).dataobj) > 0
    root = np.asanyarray(nib.load(e["root"]).dataobj) > 0
    f = {k: np.nan for k in FEATURES}
    f["root_vol_ml"] = float(root.sum()) * VOX_ML
    n = int(calc.sum())
    f["calc_vol_ml"] = n * VOX_ML
    if n:
        f["calc_mean_hu"] = float(arr[calc].mean())
        lab, nc = ndimage.label(calc, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:] if nc else np.array([0])
        f["calc_ncomp"] = float(nc)
        f["calc_maxcomp_ml"] = float(sizes.max()) * VOX_ML

    lm_p = os.path.join(os.path.dirname(e["image"]), "landmarks_voxel.json")
    lm = json.load(open(lm_p))["voxel_xyz"] if os.path.exists(lm_p) else {}

    ring_p = os.path.join(e["targets"], "annulus_ring.nii.gz")
    if not os.path.exists(ring_p):
        return f
    ring = np.asanyarray(nib.load(ring_p).dataobj) > 0.1
    ridx = np.argwhere(ring)
    if len(ridx) < 20:
        return f
    rp = _mm(ridx)
    c = rp.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((rp - c).T))
    nrm = evecs[:, int(np.argmin(evals))]
    v = rp - c
    h_ring = v @ nrm
    r_ring = np.linalg.norm(v - np.outer(h_ring, nrm), axis=1)
    f["annulus_radius"] = float(np.median(r_ring))
    f["annulus_h_std"] = float(np.std(h_ring))

    # 法向符号：让冠脉开口在瓣环上方（h>0）
    ost = [_mm(lm[k]) for k in ("LCA", "RCA") if k in lm]
    if ost and np.mean([(p - c) @ nrm for p in ost]) < 0:
        nrm = -nrm

    if n:
        p = _mm(np.argwhere(calc))
        v = p - c
        h = v @ nrm
        vperp = v - np.outer(h, nrm)
        r = np.linalg.norm(vperp, axis=1)
        f["calc_centroid_h"] = float(h.mean())
        f["calc_centroid_r"] = float(r.mean())
        f["calc_min_h"] = float(h.min())
        f["calc_max_h"] = float(h.max())
        f["calc_vol_below_ml"] = float((h < 0).sum()) * VOX_ML
        f["calc_vol_above_ml"] = float((h >= 0).sum()) * VOX_ML

        dirs = {}
        for name in ("L", "R", "N"):
            if name in lm:
                vv = _mm(lm[name]) - c
                vv = vv - (vv @ nrm) * nrm
                nn = np.linalg.norm(vv)
                if nn > 1e-6:
                    dirs[name] = vv / nn
        if dirs:
            names = list(dirs)
            u = vperp / np.maximum(r[:, None], 1e-6)
            assign = np.argmax(u @ np.stack([dirs[k] for k in names]).T, axis=1)
            for k, name in enumerate(names):
                f[f"calc_vol_{name}_ml"] = float((assign == k).sum()) * VOX_ML
        if "R" in lm and "N" in lm:
            m = (_mm(lm["R"]) + _mm(lm["N"])) / 2
            m = (m - c) - ((m - c) @ nrm) * nrm
            d = np.linalg.norm(vperp - m, axis=1)
            f["calc_vol_danger_ml"] = float(((h >= -15) & (h <= 0) & (d < 10)).sum()) * VOX_ML

    for name in ("LCA", "RCA"):
        if name in lm:
            f[f"{name}_h_mm"] = float((_mm(lm[name]) - c) @ nrm)
    for a, b in (("L", "R"), ("R", "N"), ("N", "L")):
        if a in lm and b in lm:
            f[f"dist_{a}{b}"] = float(np.linalg.norm(_mm(lm[a]) - _mm(lm[b])))
    return f


def metrics(y, p, th=0.5):
    pred = (p >= th).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return dict(f1=2 * tp / max(2 * tp + fp + fn, 1), auc=roc_auc_score(y, p),
                acc=(tp + tn) / max(len(y), 1),
                sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="outcome", choices=["outcome", "strict"])
    ap.add_argument("--labels", default=f"{WORK}/lbbb_labels.csv")
    ap.add_argument("--cv", default="folds", choices=["folds", "sk5"],
                    help="folds=标志点同一套 3 折；sk5=分层 5 折重复")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    labels = {}
    for r in csv.DictReader(open(args.labels, encoding="utf-8")):
        labels[r["pid"]] = r
    dl = json.load(open(f"{WORK}/merlin/datalist.json"))

    rows, fold_of = {}, {}
    for fold in range(3):
        for part in ("train", "val"):
            for e in dl["folds"][f"fold_{fold}"][part]:
                cid = e["case_id"]
                if cid in rows:
                    if part == "val":
                        fold_of[cid] = fold
                    continue
                pid = cid.split("_", 1)[-1]
                r = labels.get(pid)
                d = os.path.dirname(e["image"])
                root_p = f"{d}/root_crop.nii.gz"
                calc_p = f"{d}/calcification_crop.nii.gz"
                if r is None or not (os.path.exists(root_p) and os.path.exists(calc_p)):
                    continue
                feat = extract(dict(image=e["image"], root=root_p, calc=calc_p,
                                    targets=f"{d}/targets"))
                feat["case_id"] = cid
                feat["label"] = int(float(r[args.label]))
                rows[cid] = feat
                if part == "val":
                    fold_of[cid] = fold
    cids = sorted(rows)
    print(f"cases {len(cids)}  pos {sum(rows[c]['label'] for c in cids)}")

    X = np.array([[rows[c][f] for f in FEATURES] for c in cids], dtype=float)
    y = np.array([rows[c]["label"] for c in cids])
    fold = np.array([fold_of.get(c, -1) for c in cids])

    for name, make in (
        ("LR", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=1.0, class_weight="balanced",
                                                        max_iter=5000))),
        ("HGB", lambda: HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300,
            class_weight="balanced", random_state=0)),
    ):
        print("==", name)
        fs = []
        if args.cv == "folds":
            for f in range(3):
                tr, va = fold != f, fold == f
                m = make().fit(X[tr], y[tr])
                p = m.predict_proba(X[va])[:, 1]
                r = metrics(y[va], p)
                fs.append(r)
                print(f"  fold {f} n={va.sum()} F1 {r['f1']:.3f} AUC {r['auc']:.3f} "
                      f"acc {r['acc']:.3f} sens {r['sens']:.2f} spec {r['spec']:.2f}")
        else:
            from sklearn.model_selection import StratifiedKFold
            for rep in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True, random_state=rep)
                for tr, va in skf.split(X, y):
                    m = make().fit(X[tr], y[tr])
                    p = m.predict_proba(X[va])[:, 1]
                    fs.append(metrics(y[va], p))
        print(f"  mean F1 {np.mean([r['f1'] for r in fs]):.3f} "
              f"± {np.std([r['f1'] for r in fs]):.3f}  "
              f"AUC {np.mean([r['auc'] for r in fs]):.3f} "
              f"± {np.std([r['auc'] for r in fs]):.3f}  (n_eval {len(fs)})")

    # 可解释性：全量拟合的标准化 LR 系数（示意）
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    lr.fit(X, y)
    coef = lr[-1].coef_[0]
    order = np.argsort(-np.abs(coef))
    print("top LR coef:", [(FEATURES[i], round(float(coef[i]), 2)) for i in order[:8]])


if __name__ == "__main__":
    main()
