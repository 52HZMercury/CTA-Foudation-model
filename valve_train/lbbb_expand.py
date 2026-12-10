"""E7c：用预训练池扩样本做 LBBB 描述子分类。

预训练池里 1082 例有 LBBB 标签且带 annulus 标注；没有 GT 钙化 mask，用
"瓣环坐标系内 HU>=800 + 小连通块（<=1000 vox）"作钙化代理（对下游 GT 的 Dice 0.764）。
特征与 E7b 同族；评估：合并队列分层 5 折、预训练→下游迁移、下游 127 对照。

    python -m valve_train.lbbb_expand
"""
from __future__ import annotations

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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from valve_prep.common import GRIDS, LANDMARKS, RELEASE, WORK

SP = np.array(GRIDS["merlin"]["spacing"], dtype=float)
VOX_ML = float(np.prod(SP)) / 1000.0
HU_T = 800.0
FEATURES = [
    "calc_vol_ml", "calc_ncomp", "calc_maxcomp_ml", "calc_mean_hu",
    "calc_centroid_h", "calc_centroid_r", "calc_min_h", "calc_max_h",
    "calc_vol_below_ml", "calc_vol_above_ml",
    "calc_vol_L_ml", "calc_vol_R_ml", "calc_vol_N_ml", "calc_vol_danger_ml",
    "annulus_radius", "annulus_h_std",
    "LCA_h_mm", "RCA_h_mm", "dist_LR", "dist_RN", "dist_NL",
]


def read_mrk(path):
    if not path or not os.path.exists(path):
        return None
    doc = json.load(open(path))
    for m in doc.get("markups", []):
        cps = m.get("controlPoints") or []
        if cps:
            return np.asarray([cp["position"] for cp in cps], dtype=float)
    return None


def lps_to_mm(pts_lps, affine):
    ras = np.c_[pts_lps[:, 0] * -1, pts_lps[:, 1] * -1, pts_lps[:, 2],
                np.ones(len(pts_lps))]
    idx = ras @ np.linalg.inv(affine).T
    return idx[:, :3] * SP


def proxy_calc(arr, center, normal):
    """HU>=T 且 |h|<25、r<30 的小连通块（<=1000 vox）。"""
    coords = np.argwhere(arr >= HU_T)
    if len(coords) == 0:
        return np.zeros(arr.shape, bool)
    mm = coords * SP
    v = mm - center
    h = v @ normal
    vperp = v - h[:, None] * normal
    r = np.linalg.norm(vperp, axis=1)
    keep = (np.abs(h) < 25) & (r < 30)
    m = np.zeros(arr.shape, bool)
    if keep.any():
        kc = coords[keep]
        m[kc[:, 0], kc[:, 1], kc[:, 2]] = True
    lab, nc = ndimage.label(m, structure=np.ones((3, 3, 3)))
    if nc == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    ids = [i + 1 for i, s in enumerate(sizes) if s <= 1000]
    return np.isin(lab, ids)


def extract(image_p, gt_dir, lm_names=LANDMARKS):
    img = nib.load(image_p)
    arr = np.asanyarray(img.dataobj).astype(np.float32)
    A = img.affine
    ann = read_mrk(f"{gt_dir}/annulus.mrk.json")
    f = {k: np.nan for k in FEATURES}
    if ann is None or len(ann) < 3:
        return f
    ap = lps_to_mm(ann, A)
    c = ap.mean(0)
    ev, evec = np.linalg.eigh(np.cov((ap - c).T))
    nrm = evec[:, int(np.argmin(ev))]
    v = ap - c
    hh = v @ nrm
    rr = np.linalg.norm(v - np.outer(hh, nrm), axis=1)
    f["annulus_radius"] = float(np.median(rr))
    f["annulus_h_std"] = float(np.std(hh))

    lm = {}
    for name in lm_names:
        pts = read_mrk(f"{gt_dir}/{name}.mrk.json")
        if pts is not None:
            lm[name] = lps_to_mm(pts, A).mean(0)
    ost = [lm[k] for k in ("LCA", "RCA") if k in lm]
    if ost and np.mean([(p - c) @ nrm for p in ost]) < 0:
        nrm = -nrm
    for name in ("LCA", "RCA"):
        if name in lm:
            f[f"{name}_h_mm"] = float((lm[name] - c) @ nrm)
    for a, b in (("L", "R"), ("R", "N"), ("N", "L")):
        if a in lm and b in lm:
            f[f"dist_{a}{b}"] = float(np.linalg.norm(lm[a] - lm[b]))

    calc = proxy_calc(arr, c, nrm)
    n = int(calc.sum())
    f["calc_vol_ml"] = n * VOX_ML
    if n:
        f["calc_mean_hu"] = float(arr[calc].mean())
        lab, nc = ndimage.label(calc, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:] if nc else np.array([0])
        f["calc_ncomp"] = float(nc)
        f["calc_maxcomp_ml"] = float(sizes.max()) * VOX_ML
        p = np.argwhere(calc) * SP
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
                vv = lm[name] - c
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
            m = (lm["R"] + lm["N"]) / 2
            m = (m - c) - ((m - c) @ nrm) * nrm
            d = np.linalg.norm(vperp - m, axis=1)
            f["calc_vol_danger_ml"] = float(((h >= -15) & (h <= 0) & (d < 10)).sum()) * VOX_ML
    return f


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return dict(f1=2 * tp / max(2 * tp + fp + fn, 1), auc=roc_auc_score(y, p))


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def make_hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                          class_weight="balanced", random_state=0)


def main():
    labels = {r["pid"]: r for r in csv.DictReader(open(f"{WORK}/lbbb_labels.csv",
                                                       encoding="utf-8"))}
    cases = json.load(open(f"{WORK}/cases.json"))

    rows = []
    for k, c in cases.items():
        if c["split"] != "pretrain":
            continue
        pid = c["dirname"].split("_")[2]
        if pid not in labels or not c.get("gt_dir"):
            continue
        img_p = f"{WORK}/merlin/{k}/image_crop.nii.gz"
        if not os.path.exists(img_p):
            continue
        f = extract(img_p, c["gt_dir"])
        f["label"] = int(float(labels[pid]["outcome"]))
        f["src"] = "pretrain"
        rows.append(f)
    print("pretrain rows", len(rows))

    # 下游 127（用同一代理特征，便于迁移评估）
    dl = json.load(open(f"{WORK}/merlin/datalist.json"))
    down = []
    seen = set()
    for fold in range(3):
        for part in ("train", "val"):
            for e in dl["folds"][f"fold_{fold}"][part]:
                cid = e["case_id"]
                if cid in seen:
                    continue
                pid = cid.split("_", 1)[-1]
                r = labels.get(pid)
                c = cases.get(cid)
                if r is None or c is None:
                    continue
                d = os.path.dirname(e["image"])
                if not (os.path.exists(f"{d}/root_crop.nii.gz")
                        and os.path.exists(f"{d}/calcification_crop.nii.gz")):
                    continue
                gt = f"{RELEASE}/downstream/{c['split']}/{c['dirname']}/gt"
                f = extract(e["image"], gt)
                f["label"] = int(float(r["outcome"]))
                f["src"] = "downstream"
                down.append(f)
                seen.add(cid)
    print("downstream rows", len(down))

    X = np.array([[r[f] for f in FEATURES] for r in rows + down], dtype=float)
    y = np.array([r["label"] for r in rows + down])
    src = np.array([r["src"] for r in rows + down])
    print("all", len(y), "pos", int(y.sum()),
          "pretrain pos", int(y[src == "pretrain"].sum()))

    for name, make in (("LR", make_lr), ("HGB", make_hgb)):
        fs = []
        for rep in range(3):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            for tr, va in skf.split(X, y):
                m = make().fit(X[tr], y[tr])
                fs.append(metrics(y[va], m.predict_proba(X[va])[:, 1]))
        print(name, "combined 5-fold F1", round(np.mean([r["f1"] for r in fs]), 3),
              "AUC", round(np.mean([r["auc"] for r in fs]), 3))

    # 预训练 -> 下游 迁移
    for name, make in (("LR", make_lr), ("HGB", make_hgb)):
        tr = src == "pretrain"
        va = src == "downstream"
        m = make().fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        r = metrics(y[va], p)
        print(name, "pretrain->downstream F1", round(r["f1"], 3),
              "AUC", round(r["auc"], 3))


if __name__ == "__main__":
    main()
