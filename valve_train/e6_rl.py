"""E6：窦最低点（L/R/N）+ 左冠开口（LCA）定位的 CNN 基线 + 全局特征残差精修（BC → PPO）。

- CNN 基线：E3c 5 点 landmark 模型的 OOF 预测（每折 val 用没见过该病例的模型）。
- 状态：E3c 编码器 layer4 GAP 特征（2048）+ 点 one-hot（4）+ 当前点相对 CNN 预测的归一化偏移（3）。
- 动作：归一化 3D 偏移（[-1,1] × 3 mm 连续动作，高斯策略）；默认 T=1（BC 一步回归，PPO 在 BC 基础上微调）。
- 奖励：距离减少量（mm），d<1 mm 给终止奖励；先用 BC（MSE 回归 GT 偏移）热启动，再 PPO 精修。
- 按 BAV 代理（N 缺失）和 TAV 分组报告逐点平均距离。

    bash run_e6.sh --fold 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.utils.data import DataLoader

from valve_prep.common import GRIDS, LANDMARKS, WORK
from valve_train.data import LandmarkDataset, subvoxel_peak
from valve_train.train import build_model

E6 = [0, 1, 2, 3]          # L, R, N, LCA
DEFAULT_RUNS = "logs/20261125_212250 logs/20261125_224049 logs/20261126_000251"


def build_oof(cnn_runs, grid, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    dl = json.load(open(f"{WORK}/{grid}/datalist.json"))
    out = {}
    for f, d in enumerate(cnn_runs.split()):
        ck = torch.load(f"{d}/best.pth", map_location="cpu")
        a = ck["args"]
        model = build_model(a["arch"], len(LANDMARKS), a["init_filters"],
                            [int(v) for v in a["blocks_down"].split(",")],
                            a.get("merlin_ckpt"), a.get("adabn", False)).cuda()
        model.load_state_dict(ck["model"]); model.eval()
        val = dl["folds"][f"fold_{f}"]["val"]
        loader = DataLoader(LandmarkDataset(val, *GRIDS[grid]["hu"]), batch_size=4)
        with torch.no_grad():
            for bi, (img, pts, exist) in enumerate(loader):
                pred = subvoxel_peak(torch.sigmoid(model(img.cuda()))).cpu().numpy()
                for j, e in enumerate(val[bi * 4:(bi + 1) * 4]):
                    out[e["case_id"]] = dict(
                        pred=pred[j].tolist(), gt=pts[j].tolist(),
                        exist=[int(v) for v in e["existence"]], fold=f)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


def build_feats(cnn_runs, grid, cache_npy, cache_ids):
    if os.path.exists(cache_npy) and os.path.exists(cache_ids):
        ids = json.load(open(cache_ids))
        return {c: i for i, c in enumerate(ids)}, np.load(cache_npy)
    dl = json.load(open(f"{WORK}/{grid}/datalist.json"))
    ids, feats = [], []
    for f, d in enumerate(cnn_runs.split()):
        ck = torch.load(f"{d}/best.pth", map_location="cpu")
        a = ck["args"]
        model = build_model(a["arch"], len(LANDMARKS), a["init_filters"],
                            [int(v) for v in a["blocks_down"].split(",")],
                            a.get("merlin_ckpt"), a.get("adabn", False)).cuda().eval()
        model.load_state_dict(ck["model"])
        val = dl["folds"][f"fold_{f}"]["val"]
        loader = DataLoader(LandmarkDataset(val, *GRIDS[grid]["hu"]), batch_size=4)
        with torch.no_grad():
            for bi, (img, pts, exist) in enumerate(loader):
                x = torch.flip(img.cuda(), dims=(2, 3))
                _, _, skips = model.encoder(x)
                v = skips[5].mean(dim=(2, 3, 4)).cpu().numpy()
                for j, e in enumerate(val[bi * 4:(bi + 1) * 4]):
                    ids.append(e["case_id"]); feats.append(v[j].astype(np.float32))
        del model
        torch.cuda.empty_cache()
    feats = np.array(feats, np.float32)
    np.save(cache_npy, feats)
    json.dump(ids, open(cache_ids, "w"))
    return {c: i for i, c in enumerate(ids)}, feats


class Policy(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(D + 4 + 3, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(inplace=True))
        self.actor = nn.Linear(128, 3)
        self.log_std = nn.Parameter(torch.full((3,), math.log(0.3)))
        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        h = self.net(x)
        return self.actor(h), self.log_std, self.critic(h).squeeze(-1)


class Env:
    def __init__(self, oof, feats):
        self.dev = torch.device("cuda")
        self.sp = np.array(GRIDS["merlin"]["spacing"], float)
        self.step_mm = 3.0
        self.info = oof
        self.fidx, self.feats = feats
        self.cids = sorted(oof)

    def dist(self, p, gt):
        return float(np.linalg.norm((np.asarray(p) - np.asarray(gt)) * self.sp))

    def obs(self, cid, k, p):
        info = self.info[cid]
        cur = (np.asarray(p, float) - np.asarray(info["pred"][k], float)) * self.sp / self.step_mm
        oh = np.zeros(4, np.float32); oh[k] = 1.0
        v = np.concatenate([self.feats[self.fidx[cid]], oh, np.clip(cur, -4, 4).astype(np.float32)])
        return torch.from_numpy(v).to(self.dev)

    def target_norm(self, p, gt):
        off_mm = (np.asarray(gt) - np.asarray(p)) * self.sp
        return np.clip(off_mm, -self.step_mm, self.step_mm) / self.step_mm

    def move(self, p, a_norm):
        a = np.clip(np.asarray(a_norm, float), -1.0, 1.0)
        return np.asarray(p, float) + a * self.step_mm / self.sp


def eval_split(env, policy, ids, T):
    policy.eval()
    rows = []
    with torch.no_grad():
        for cid in ids:
            info = env.info[cid]
            for k in E6:
                if not info["exist"][k]:
                    continue
                p = np.array(info["pred"][k], float)
                gt = info["gt"][k]
                bav = not info["exist"][2]
                d0 = env.dist(p, gt)
                for _ in range(T):
                    mean, _, _ = policy(env.obs(cid, k, p))
                    p = env.move(p, mean.cpu().numpy())
                    if env.dist(p, gt) < 1.0:
                        break
                rows.append(dict(cid=cid, lm=LANDMARKS[k], k=k, bav=bav,
                                 d0=d0, d1=env.dist(p, gt)))
    policy.train()
    return rows


def report(rows, tag):
    d0 = np.array([r["d0"] for r in rows])
    d1 = np.array([r["d1"] for r in rows])
    print(f"[{tag}] n={len(rows)} CNN {d0.mean():.2f} (med {np.median(d0):.2f}) -> "
          f"RL {d1.mean():.2f} (med {np.median(d1):.2f})  Δ {d1.mean()-d0.mean():+.2f} mm")
    for grp, sel in (("TAV", lambda r: not r["bav"]), ("BAV", lambda r: r["bav"])):
        sub = [r for r in rows if sel(r)]
        if sub:
            a = np.array([r["d0"] for r in sub]); b = np.array([r["d1"] for r in sub])
            print(f"   {grp}: n={len(sub)} {a.mean():.2f} -> {b.mean():.2f} (Δ {b.mean()-a.mean():+.2f})")
    for lm in ("L", "R", "N", "LCA"):
        sub = [r for r in rows if r["lm"] == lm]
        if sub:
            a = np.array([r["d0"] for r in sub]); b = np.array([r["d1"] for r in sub])
            print(f"   {lm}: n={len(sub)} {a.mean():.2f} -> {b.mean():.2f}")
    return float(d1.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="merlin")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn-runs", default=DEFAULT_RUNS)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--bc-epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    oof = build_oof(args.cnn_runs, args.grid, f"{WORK}/e6_oof.json")
    feats = build_feats(args.cnn_runs, args.grid, f"{WORK}/e6_feats.npy", f"{WORK}/e6_feats_ids.json")
    env = Env(oof, feats)
    train_ids = [c for c in env.cids if env.info[c]["fold"] != args.fold]
    val_ids = [c for c in env.cids if env.info[c]["fold"] == args.fold]
    D = env.feats.shape[1]
    print(f"fold {args.fold}: train cases {len(train_ids)} val cases {len(val_ids)} D={D} "
          f"T={args.T}", flush=True)

    policy = Policy(D).to(env.dev)
    # ---- BC：状态 = 特征 + one-hot + 当前偏移（从 pred 附近随机起步），回归 GT 偏移
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3, weight_decay=1e-3)
    for ep in range(args.bc_epochs):
        X, T_ = [], []
        for cid in train_ids:
            info = env.info[cid]
            for k in E6:
                if not info["exist"][k]:
                    continue
                p = np.array(info["pred"][k], float)
                gt = info["gt"][k]
                for _ in range(args.T):
                    X.append(env.obs(cid, k, p).cpu().numpy())
                    a = env.target_norm(p, gt)
                    T_.append(a)
                    p = env.move(p, a)
                    if env.dist(p, gt) < 1.0:
                        break
        Xt = torch.tensor(np.array(X, dtype=np.float32), device=env.dev)
        Tt = torch.tensor(np.array(T_, dtype=np.float32), device=env.dev)
        perm = torch.randperm(len(Xt), device=env.dev)
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            mean, _, _ = policy(Xt[b])
            loss = F.mse_loss(mean, Tt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    base_rows = eval_split(env, policy, val_ids, args.T)
    base_d1 = report(base_rows, f"fold {args.fold} after BC")

    # ---- PPO
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    log_path = f"{args.out}/log.csv"
    fields = ["update", "train_reward", "val_d0", "val_d1", "val_bav_d0", "val_bav_d1"]
    best, best_up = float("inf"), -1
    for up in range(args.updates):
        obs_l, u_l, logp_l, val_l, adv_l = [], [], [], [], []
        total_r = []
        for _ in range(args.episodes):
            cid = train_ids[np.random.randint(len(train_ids))]
            info = env.info[cid]
            pts = [k for k in E6 if info["exist"][k]]
            k = pts[np.random.randint(len(pts))]
            p = np.array(info["pred"][k], float) + np.random.randn(3) * 0.5
            gt = info["gt"][k]
            obs_e, u_e, logp_e, val_e, rew_e = [], [], [], [], []
            done = False
            for t in range(args.T):
                o = env.obs(cid, k, p)
                with torch.no_grad():
                    mean, log_std, v = policy(o)
                    std = log_std.exp()
                    u = mean + std * torch.randn(3, device=env.dev)
                    logp = Normal(mean, std).log_prob(u).sum()
                p_new = env.move(p, u.cpu().numpy())
                d_old, d_new = env.dist(p, gt), env.dist(p_new, gt)
                r = d_old - d_new
                if d_new < 1.0 and not done:
                    r += 1.0; done = True
                obs_e.append(o); u_e.append(u); logp_e.append(float(logp))
                val_e.append(float(v)); rew_e.append(r)
                p = p_new
                if done:
                    break
            adv = 0.0
            advs = [0.0] * len(rew_e)
            for t in reversed(range(len(rew_e))):
                next_v = val_e[t + 1] if t + 1 < len(val_e) else 0.0
                delta = rew_e[t] + 0.99 * next_v - val_e[t]
                adv = delta + 0.99 * 0.95 * adv
                advs[t] = adv
            for t in range(len(rew_e)):
                obs_l.append(obs_e[t]); u_l.append(u_e[t]); logp_l.append(logp_e[t])
                val_l.append(val_e[t]); adv_l.append(advs[t])
            total_r.append(sum(rew_e))
        obs = torch.stack(obs_l)
        u_t = torch.stack(u_l)
        old_logp = torch.tensor(logp_l, device=env.dev, dtype=torch.float32)
        old_v = torch.tensor(val_l, device=env.dev, dtype=torch.float32)
        adv = torch.tensor(adv_l, device=env.dev, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = adv + old_v
        n = len(old_logp)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(n, device=env.dev)
            for i in range(0, n, 64):
                idx = perm[i:i + 64]
                mean, log_std, v = policy(obs[idx])
                d = Normal(mean, log_std.exp())
                logp = d.log_prob(u_t[idx]).sum(-1)
                ratio = (logp - old_logp[idx]).exp()
                s1 = ratio * adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * adv[idx]
                loss = -torch.min(s1, s2).mean() + 0.5 * (v - ret[idx]).pow(2).mean() \
                    - 0.01 * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        row = {"update": up, "train_reward": float(np.mean(total_r))}
        if (up + 1) % args.eval_every == 0 or up == args.updates - 1:
            rows = eval_split(env, policy, val_ids, args.T)
            d0 = np.array([r["d0"] for r in rows]); d1 = np.array([r["d1"] for r in rows])
            bav = np.array([r["bav"] for r in rows])
            row.update(val_d0=float(d0.mean()), val_d1=float(d1.mean()),
                       val_bav_d0=float(d0[bav].mean()) if bav.any() else "",
                       val_bav_d1=float(d1[bav].mean()) if bav.any() else "")
            print(f"up {up:3d} train_reward {row['train_reward']:+.3f} | val {d0.mean():.2f} -> "
                  f"{d1.mean():.2f}  BAV {row['val_bav_d0']:.2f} -> {row['val_bav_d1']:.2f}", flush=True)
            if d1.mean() < best:
                best, best_up = float(d1.mean()), up
                torch.save({"model": policy.state_dict(), "update": up, "args": vars(args)},
                           f"{args.out}/best.pth")
            torch.save({"model": policy.state_dict(), "update": up, "args": vars(args)},
                       f"{args.out}/last.pth")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})
    print(f"done. best val after BC {base_d1:.2f} -> {best:.2f} @ update {best_up}")
    report(eval_split(env, policy, val_ids, args.T), f"fold {args.fold} final")


if __name__ == "__main__":
    main()
