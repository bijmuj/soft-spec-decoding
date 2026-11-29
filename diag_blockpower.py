"""Diagnostic for a planfull ae checkpoint: per-block gist power and per-block dev NLL / match with the oracle gist.
Run: python diag_blockpower.py planfull_ae_G32c16s0.25"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from ae_gate import CKPT, Data
from common import DATA
from plan_gist import K, LAYERS, PlanEnc, load_stats, round_ok
from plan_full import SpanDec, span

name = sys.argv[1]
dev = "cuda"
ck = torch.load(os.path.join(CKPT, f"{name}.pt"), map_location="cpu", weights_only=False)
a = ck["args"]
G, c, L = a["G"], a["c"], a["G"] * K
cache = os.path.join(DATA, a["dev_cache"])
stats = load_stats(cache)
W = torch.load(os.path.join(cache, "lm_head.pt")).to(dev)
D = W.shape[1]
fmean, fstd = stats[-1][0].to(dev), stats[-1][1].to(dev)
E = PlanEnc(G, D, c).to(dev).eval()
E.load_state_dict(ck["E"])
dec = SpanDec(G, c, D, a["d"], a["depth"], 0).to(dev).eval()
dec.load_state_dict(ck["dec"])

for sp in ["dev_math", "dev_chat"]:
    dt = Data(cache, sp, LAYERS, K, stats)
    T1 = np.load(os.path.join(cache, f"{sp}_meta.npz"))["top1"].astype(np.int64)
    st = np.arange(len(dt.seq))
    st = st[round_ok(dt.seq, st, 2 * K)]
    keep, last = [], -10 ** 9
    for s in st:
        if s >= last + 2 * K:
            keep.append(s)
            last = s
    rounds = np.array(keep)[:256]
    pw, nll, hit, cnt, full = torch.zeros(G), torch.zeros(G), torch.zeros(G), torch.zeros(G), 0
    with torch.no_grad():
        for i in range(0, len(rounds), 16):
            s = rounds[i:i + 16]
            raw = dt.get(s)[0].to(dev)
            lab, m = [x.to(dev) for x in span(dt, T1, s, L)]
            full += int(m.all(1).sum())
            with torch.autocast("cuda", torch.bfloat16):
                mu = E(W[lab], m).float()
                h = dec(mu, raw)
                lg = ((h.float() * fstd + fmean).to(torch.bfloat16) @ W.T).float()
            pw += mu.pow(2).mean(2).sum(0).cpu()
            ce = F.cross_entropy(lg.flatten(0, 1), lab.flatten(), reduction="none").view(len(s), L)
            mb = m.float()
            nll += (ce * mb).view(len(s), G, K).sum((0, 2)).cpu()
            hit += (((lg.argmax(-1) == lab).float()) * mb).view(len(s), G, K).sum((0, 2)).cpu()
            cnt += mb.view(len(s), G, K).sum((0, 2)).cpu()
    pw /= len(rounds)
    print(sp, f"rounds {len(rounds)}, rounds with full span in answer {full}")
    print("  power per block   ", np.round(pw.numpy(), 3).tolist())
    print("  NLL per block     ", np.round((nll / cnt.clamp(min=1)).numpy(), 2).tolist())
    print("  match per block   ", np.round((hit / cnt.clamp(min=1)).numpy(), 3).tolist())
    print("  positions per block", cnt.int().tolist())
