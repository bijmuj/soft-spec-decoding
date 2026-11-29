"""Large paragraph-plan predictor with long context (28 Nov).

The plan_pw runs paired a 23M decoder with a 15M plan predictor P that read only the 32 states of the current chunk
(8 positions x 4 layers). A predictor that reads the same inputs as the decoder can add no information at drafting
time. Here the predictor is about 150M and also reads the states of the C positions before the chunk (layers 30 and
36), which the decoder never sees, so its plan can carry information the decoder lacks.

The plan encoder E and the decoder come frozen from a plan_pw checkpoint (oracle-trained). Only the new predictor
trains, offset 0 (the drafted block is the plan's first block).
  --loss mse   regress E(true future) (unit power), as the small P was trained
  --loss tok   NLL of the target's top-1 through the frozen decoder and head (the plan is free to differ from E's)

Scored on the plan_reeval/ft_pred dev rounds, one draft, accepted per round out of 9:
  big     the new predictor's plan (unit power)
  small   the checkpoint's own P (unit power), the earlier result
  zero    plan zeroed
  oracle  E(true future), no channel noise
  ctrl    the separately trained no-plan decoder (plan_pw_G8c0), the baseline to beat
with paired bootstrap 95% intervals of big minus ctrl and big minus zero.

Run:    python plan_bigpred.py --ckpt plan_pw_G32c16s0.25 --loss mse [--C 56] [--smoke]
Output: results/bigpred_<ckpt>_<loss>_C<C>.json, ckpt/bigpred_<...>.pt
"""
import argparse
import json
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ae_gate import CKPT, Data, tblock
from common import DATA, RES
from plan_gist import K, LAYERS, Decoder, PlanEnc, PlanPred, RawIn, load_stats, pack, round_ok

CTX_LAYERS = [30, 36]


class BigPred(nn.Module):
    def __init__(self, G, c, D, C, d=1024, depth=12):
        super().__init__()
        self.raw = RawIn(D, d)
        self.C = C
        if C:
            self.cin = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
            self.cpos = nn.Parameter(torch.randn(len(CTX_LAYERS) * C, d) * 0.02)
        self.q = nn.Parameter(torch.randn(G, d) * 0.02)
        self.body = tblock(d, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c))

    def forward(self, raw, ctx):                # raw (B, 32, D), ctx (B, 2C, D) zeros where outside the answer
        parts = [self.raw(raw)]
        if self.C:
            parts.insert(0, self.cin(ctx) + self.cpos)
        h = torch.cat(parts + [self.q.expand(len(raw), -1, -1)], 1)
        return self.out(self.body(h)[:, -len(self.q):])


def get_ctx(dt, s, C):
    """States of rows s-C..s-1 at CTX_LAYERS, z-scored like Data.get, zero where the row is outside s's answer."""
    B, n = len(s), len(dt.seq)
    rows = s[:, None] + np.arange(-C, 0)[None]
    ok = (rows >= 0) & (dt.seq[np.clip(rows, 0, n - 1)] == dt.seq[s][:, None])
    flat = np.clip(rows, 0, n - 1).reshape(-1)
    srt = np.argsort(flat)
    xs = []
    for l in CTX_LAYERS:
        i = LAYERS.index(l)
        m, (mean, std, mask) = dt.mm[i], dt.stats[i]
        a = np.empty((len(flat), m.shape[1]), np.float16)
        a[srt] = m[flat[srt]]
        x = (torch.from_numpy(a).float() - mean) / std
        x[:, mask] = 0
        xs.append(x.view(B, C, -1) * torch.from_numpy(ok)[:, :, None])
    return torch.cat(xs, 1)


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean((1, 2), keepdim=True) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--loss", choices=["mse", "tok"], required=True)
    ap.add_argument("--C", type=int, default=56)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train_cache", default="cache_pb")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.B = 30, 16
    dev = "cuda"
    tag = f"{args.ckpt}_{args.loss}_C{args.C}" + (f"_d{args.d}x{args.depth}" if (args.d, args.depth) != (1024, 12) else "") + \
          (f"_st{args.steps}" if args.steps != 10000 else "") + ("_smoke" if args.smoke else "")
    ck = torch.load(os.path.join(CKPT, f"{args.ckpt}.pt"), map_location="cpu", weights_only=False)
    a = ck["args"]
    G, c = a["G"], a["c"]
    assert c and not a.get("phist") and not a.get("rel"), "needs a plain plan_pw checkpoint with a plan"
    cache = os.path.join(DATA, "cache")
    stats = load_stats(cache)
    W = torch.load(os.path.join(cache, "lm_head.pt")).to(dev)
    D = W.shape[1]
    fmean, fstd = stats[-1][0].to(dev), stats[-1][1].to(dev)

    def logp(h):
        return ((h.float() * fstd + fmean).to(torch.bfloat16) @ W.T).float().log_softmax(-1)

    E = PlanEnc(G, D, c).to(dev).eval()
    E.load_state_dict(ck["E"])
    dec = Decoder(G, c, D).to(dev).eval()
    dec.load_state_dict(ck["dec"])
    Ps = PlanPred(G, c, D).to(dev).eval()
    Ps.load_state_dict(ck["P"])
    ckc = torch.load(os.path.join(CKPT, "plan_pw_G8c0.pt"), map_location="cpu", weights_only=False)
    ctrl = Decoder(8, 0, D).to(dev).eval()
    ctrl.load_state_dict(ckc["dec"])
    for m in (E, dec, Ps, ctrl):
        m.requires_grad_(False)
    net = BigPred(G, c, D, args.C, args.d, args.depth).to(dev)
    count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    print(f"=== bigpred {tag}: plan {G * K} tokens, predictor {count(net):.1f}M (small P {count(Ps):.1f}M), "
          f"decoder {count(dec):.1f}M, context {args.C} positions", flush=True)

    def batch(dt, T1, s):
        raw, raw_a, ids, m, lab, o, _, _ = pack(dt, T1, s, s, G)
        return raw, get_ctx(dt, s, args.C) if args.C else torch.zeros(len(s), 0, D), ids, m, lab, o

    def evaluate(n_max=None):
        net.eval()
        res, per = {}, {}
        for sp in ["dev_math", "dev_code", "dev_chat"]:
            dt = Data(cache, sp, LAYERS, K, stats)
            T1 = np.load(os.path.join(cache, f"{sp}_meta.npz"))["top1"].astype(np.int64)
            st = np.arange(len(dt.seq))
            st = st[round_ok(dt.seq, st, 2 * K)]
            keep, last = [], -10 ** 9
            for s in st:
                if s >= last + 2 * K:
                    keep.append(s)
                    last = s
            rounds = np.array(keep)[:n_max] if n_max else np.array(keep)
            acc = {k: [] for k in ["big", "small", "zero", "oracle", "ctrl"]}
            mse = []
            with torch.no_grad():
                for i in range(0, len(rounds), 32):
                    s = rounds[i:i + 32]
                    raw, ctx, ids, m, lab, o = [x.to(dev) for x in batch(dt, T1, s)]
                    B = len(s)
                    with torch.autocast("cuda", torch.bfloat16):
                        mu = unit(E(W[ids], m))
                        yb = unit(net(raw, ctx))
                        mse.append((yb - mu).pow(2).mean((1, 2)).cpu())
                        plans = {"big": yb, "small": unit(Ps(raw)), "zero": torch.zeros_like(mu), "oracle": mu}
                        for k, y in plans.items():
                            lp = logp(dec(y, o, raw))
                            acc[k].append(((lp.argmax(-1) == lab).int().cumprod(1).sum(1) + 1).float().cpu())
                        lp = logp(ctrl(torch.zeros(B, 8, 1, device=dev), o, raw))
                        acc["ctrl"].append(((lp.argmax(-1) == lab).int().cumprod(1).sum(1) + 1).float().cpu())
            acc = {k: torch.cat(v).numpy() for k, v in acc.items()}
            r = {"rounds": int(len(rounds)), "plan_mse_dev": torch.cat(mse).mean().item()}
            r.update({k: float(v.mean()) for k, v in acc.items()})
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(rounds), (10000, len(rounds)))
            for ref in ["ctrl", "zero", "small"]:
                dlt = acc["big"] - acc[ref]
                bs = dlt[idx].mean(1)
                r[f"big_minus_{ref}"] = [float(dlt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[sp] = r
            print(sp, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        net.train()
        return res

    dt = Data(os.path.join(DATA, args.train_cache), "train", LAYERS, K, stats)
    T1 = np.load(os.path.join(DATA, args.train_cache, "train_meta.npz"))["top1"].astype(np.int64)
    st = np.arange(len(dt.seq))
    st = st[round_ok(dt.seq, st, 2 * K)]
    q = queue.Queue(maxsize=6)
    rng = np.random.default_rng(1)

    def work():
        for _ in range(args.steps):
            q.put(batch(dt, T1, rng.choice(st, args.B)))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    n = args.steps
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * max(0.1, 0.5 * (1 + np.cos(np.pi * min(1, s / n)))))
    t0, log, step = time.time(), [], 0
    net.train()
    while True:
        b = q.get()
        if b is None:
            break
        raw, ctx, ids, m, lab, o = [x.to(dev, non_blocking=True) for x in b]
        with torch.autocast("cuda", torch.bfloat16):
            y = unit(net(raw, ctx))
            with torch.no_grad():
                mu = unit(E(W[ids], m))
            mse = (y - mu).pow(2).mean()
            if args.loss == "mse":
                loss = mse
            else:
                loss = F.nll_loss(logp(dec(y, o, raw)).flatten(0, 1), lab.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if step % 500 == 0 or step == n - 1:
            r = {"step": step, "loss": loss.item(), "mse": mse.item(), "min": (time.time() - t0) / 60}
            log.append(r)
            print(json.dumps(r), flush=True)
            if not np.isfinite(loss.item()):
                raise SystemExit("non-finite loss")
        step += 1
    out = {"args": vars(args), "src_args": a, "params_M": count(net), "train_log": log,
           "dev": evaluate(128 if args.smoke else None)}
    if not args.smoke:
        torch.save({"net": net.state_dict(), "args": vars(args)}, os.path.join(CKPT, f"bigpred_{tag}.pt"))
    json.dump(out, open(os.path.join(RES, f"bigpred_{tag}.json"), "w"), indent=1)
    print(f"=== bigpred {tag} done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
