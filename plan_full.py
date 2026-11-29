"""Full-span gist drafter (28 Nov). The gist covers the next L = G*8 tokens and the decoder drafts all L of them in one
parallel pass, so one round can accept up to L + 1 tokens (the 8-token decoders cap at 9).

Stage "ae": gist autoencoder, trained together.
  E    PlanEnc: the target's own top-1 tokens over the span (LM-head rows) -> G x c numbers, unit average power,
       Gaussian channel noise sigma (warmed up), so the gist holds at most G*c*0.5*log2(1+1/sigma^2) bits.
  dec  SpanDec: [G gist tokens | 32 raw states of the verified chunk (4 layers x 8 rows) | L position queries]
       -> L head inputs -> frozen LM head. Loss: NLL of the target's top-1 at --npos positions per round
       (the first 8 always, the rest uniform over the span), so the head cost does not grow with L.
  --c 0 is the control: the same decoder and span with no gist.
Stage "flow": gist denoiser. E and dec frozen from --ae. A network reading the raw states and the C positions before
  the chunk (layers 30, 36) denoises the gist from noise (rectified flow); --pmode det regresses it instead.

Stage "ft": the decoder is fine-tuned on the gist the predictor actually produces (not the true-future gist it was
  trained on), and with --dec_ctx it also reads the C context positions. --e2e also trains a det predictor through
  the token loss (plus --lat_w x MSE to the true gist). --mix_oracle: fraction of rounds that keep the noisy true gist.
  With a c = 0 --ae and no --pred this is the matched control (same steps, same context, no gist).
Stage "tta": online adaptation on dev, in the spirit of Test-Time Speculation (arXiv 2605.09329). Answers are
  processed in order, the model is reset at the start of each answer, and before drafting round s it takes one Adam
  step on the previous round's span with labels only at rows < s + 8 (rows the target has already produced). Scored
  for each --tta_lr; lr 0 is the same model without adaptation on the same rounds.

--dec mdm (ae stage): the decoder denoises the span instead of drafting it in one pass (masked diffusion, as in
  MaskGIT / MDLM). Training masks each span position with probability t ~ U(0, 1) and shows the target's top-1 token
  (its LM-head row) at the unmasked ones; the loss is the NLL at --npos masked positions. Drafting starts fully masked
  and takes --T steps, each fixing the most confident masked positions (cosine schedule), so later tokens condition on
  the ones already filled. Positions past the end of the answer stay masked in training.

Dev: non-overlapping rounds (spacing 16, as in plan_gist), the same rounds for every L, so runs pair round by round.
Accepted per round = leading matches of the argmax draft against the target's top-1 inside the answer, + 1.
Also reported capped at 9 for comparison with the 8-token drafters. Per-round arrays go to results/*_rounds.npz.
Every --dev_every steps: dev NLL on fixed rounds, next to train NLL, to see over- or under-fitting.

Run:    python plan_full.py --stage ae --G 32 --c 16 --sigma 0.25 [--smoke]
        python plan_full.py --stage flow --ae planfull_ae_G32c16s0.25 [--pmode det]
        python plan_full.py --stage ft --pred planfull_det_... --dec_ctx [--e2e]
        python plan_full.py --stage tta --model planfull_ft_... --tta_lr 0,1e-5,3e-5,1e-4
Output: results/<tag>.json, results/<tag>_rounds.npz, ckpt/<tag>.pt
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
from torch.utils.checkpoint import checkpoint

from ae_gate import CKPT, Data, tblock
from common import DATA, RES
from plan_gist import K, LAYERS, PlanEnc, RawIn, load_stats, round_ok, temb
from plan_bigpred import CTX_LAYERS, get_ctx


class SpanDec(nn.Module):
    def __init__(self, G, c, D, d=768, depth=8, C=0, mdm=False):
        super().__init__()
        self.G, self.L, self.C, self.mdm = G, G * K, C, mdm
        if mdm:                                 # known span tokens enter as their LM-head rows, masked ones as mtok
            self.tin = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
            self.mtok = nn.Parameter(torch.zeros(d))
        if C:                                   # the C positions before the chunk (layers 30, 36)
            self.cin = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
            self.cpos = nn.Parameter(torch.randn(len(CTX_LAYERS) * C, d) * 0.02)
        self.up = nn.Linear(max(c, 1), d)
        self.gpos = nn.Parameter(torch.randn(G, d) * 0.02)
        self.raw = RawIn(D, d)
        self.q = nn.Parameter(torch.randn(G * K, d) * 0.02)
        self.body = tblock(d, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, D))
        self.gc = False

    def forward(self, y, raw, ctx=None, xe=None, known=None):   # y (B, G, c) gist, raw (B, 32, D) -> (B, L, D)
        qq = self.q.expand(len(raw), -1, -1)
        if self.mdm:                            # xe (B, L, D) head rows of known tokens, known (B, L) bool
            if known is None:
                qq = qq + self.mtok
            else:
                qq = qq + torch.where(known[:, :, None], self.tin(xe), self.mtok)
        parts = [self.up(y) + self.gpos, self.raw(raw), qq]
        if self.C:
            parts.insert(0, self.cin(ctx) + self.cpos)
        h = torch.cat(parts, 1)
        if self.gc and self.training:
            for lyr in self.body.layers:
                h = checkpoint(lyr, h, use_reentrant=False)
        else:
            h = self.body(h)
        return self.out(h[:, -self.L:])


class GistFlow(nn.Module):
    def __init__(self, G, c, D, C, d=1024, depth=12):
        super().__init__()
        self.G, self.C = G, C
        self.raw = RawIn(D, d)
        if C:
            self.cin = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
            self.cpos = nn.Parameter(torch.randn(len(CTX_LAYERS) * C, d) * 0.02)
        self.xin = nn.Linear(c, d)
        self.gpos = nn.Parameter(torch.randn(G, d) * 0.02)
        self.te = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.body = tblock(d, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c))

    def forward(self, raw, ctx, x, t):
        parts = [self.raw(raw), self.xin(x) + self.gpos + self.te(temb(t))[:, None]]
        if self.C:
            parts.insert(0, self.cin(ctx) + self.cpos)
        return self.out(self.body(torch.cat(parts, 1))[:, -self.G:])

    @torch.no_grad()
    def sample(self, raw, ctx, c, nfe, g, t_shift):
        x = torch.randn(len(raw), self.G, c, device=raw.device, generator=g)
        ts = [tmap(i / nfe, t_shift) for i in range(nfe + 1)]
        for i in range(nfe):
            t = torch.full((len(raw),), ts[i], device=raw.device)
            x = x + self.forward(raw, ctx, x, t).float() * (ts[i + 1] - ts[i])
        return x


def tmap(u, s):                                  # data at t=1; s > 1 spends more steps near noise
    sig = 1 - u
    return 1 - s * sig / (1 + (s - 1) * sig)


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean((1, 2), keepdim=True) + 1e-6)


def span(dt, T1, s, L):
    """Labels and in-answer mask over rows s+8 .. s+8+L-1 (the drafted span = the gist's span)."""
    seq, n = dt.seq, len(dt.seq)
    rows = (s + K)[:, None] + np.arange(L)[None]
    rc = np.clip(rows, 0, n - 1)
    m = (rows < n) & (seq[rc] == seq[s][:, None])
    return torch.from_numpy(T1[rc]), torch.from_numpy(m)


def tta(args, tag, devs, batch, dec, net, drafter_gist, nll_at, argmax_span, accepted, L, dev):
    """Online adaptation: reset per answer, one Adam step per round on the previous round's known labels."""
    lrs = [float(x) for x in args.tta_lr.split(",")]
    assert lrs[0] == 0, "the first --tta_lr must be 0 (the unadapted baseline)"
    mods = [dec] + ([net] if net is not None and args.pmode == "det" else [])
    base = [{k_: v.clone() for k_, v in m_.state_dict().items()} for m_ in mods]
    params = [p for m_ in mods for p in m_.parameters()]
    for p in params:
        p.requires_grad_(True)
    t0, res, arrays = time.time(), {}, {}
    for lr in lrs:
        res[f"lr{lr:g}"] = {}
        for sp, (dt, T1, rounds) in devs.items():
            if args.smoke:
                rounds = rounds[:48]
            ans = dt.seq[rounds]
            acc, cap, bag = [], [], []
            rng = np.random.default_rng(0)
            g = torch.Generator(device=dev).manual_seed(0)
            for a_id in np.unique(ans):
                rs = rounds[ans == a_id]
                for m_, b_ in zip(mods, base):
                    m_.load_state_dict(b_)
                opt = torch.optim.Adam(params, lr=lr) if lr > 0 else None
                prev = None
                for s in rs:
                    if opt is not None and prev is not None:
                        for m_ in mods:
                            m_.train()
                        raw, lab, m, pos, ctx = [x.to(dev) for x in batch(dt, T1, np.array([prev]), rng)]
                        known = torch.arange(L, device=dev)[None] + prev + K < s + K      # rows already produced
                        pos = torch.arange(L, device=dev)[None]
                        with torch.autocast("cuda", torch.bfloat16):
                            y, _ = drafter_gist(raw, ctx, lab, m, grad=len(mods) > 1)
                            loss = nll_at(dec(y, raw, ctx), lab, m & known, pos)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                    for m_ in mods:
                        m_.eval()
                    raw, lab, m, pos, ctx = [x.to(dev) for x in batch(dt, T1, np.array([s]), rng)]
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        y, _ = drafter_gist(raw, ctx, lab, m, g)
                        tok = argmax_span(dec(y, raw, ctx))
                    f_, c_ = accepted(tok, lab, m)
                    acc.append(f_.item())
                    cap.append(c_.item())
                    hit = (lab[:, :, None] == tok[:, None, :]).any(-1) & m
                    bag.append((hit.sum() / m.sum().clamp(min=1)).item())
                    prev = s
            arrays[f"lr{lr:g}/{sp}/acc"], arrays[f"lr{lr:g}/{sp}/cap9"] = np.array(acc), np.array(cap)
            r = {"rounds": len(acc), "answers": int(len(np.unique(ans))), "accepted": float(np.mean(acc)),
                 "cap9": float(np.mean(cap)), "bag": float(np.mean(bag))}
            if lr > 0:
                for key in ["acc", "cap9"]:
                    dlt = arrays[f"lr{lr:g}/{sp}/{key}"] - arrays[f"lr0/{sp}/{key}"]
                    idx = np.random.default_rng(0).integers(0, len(dlt), (10000, len(dlt)))
                    bs = dlt[idx].mean(1)
                    r[f"{key}_minus_lr0"] = [float(dlt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[f"lr{lr:g}"][sp] = r
            print(f"lr {lr:g}", sp, json.dumps(r), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    json.dump({"args": vars(args), "dev": res}, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    np.savez(os.path.join(RES, f"{tag}_rounds.npz"), **arrays)
    print(f"=== {tag} done {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ae", "flow", "ft", "tta"], required=True)
    ap.add_argument("--pred", default="", help="ft: predictor checkpoint (flow or det stage)")
    ap.add_argument("--dec_ctx", action="store_true", help="ft: the decoder also reads the C context positions")
    ap.add_argument("--e2e", action="store_true", help="ft: also train the det predictor through the token loss")
    ap.add_argument("--lat_w", type=float, default=1.0, help="ft --e2e: weight of the MSE to the true gist")
    ap.add_argument("--mix_oracle", type=float, default=0.0, help="ft: fraction of rounds with the noisy true gist")
    ap.add_argument("--model", default="", help="tta: checkpoint to adapt (any stage)")
    ap.add_argument("--tta_lr", default="0,1e-5,3e-5,1e-4")
    ap.add_argument("--G", type=int, default=32, help="gist blocks of 8 tokens (32 = 256 tokens)")
    ap.add_argument("--c", type=int, default=16, help="numbers per block latent; 0 = control with no gist")
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--warm", type=int, default=3000)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--npos", type=int, default=64, help="loss positions per round (first 8 always included)")
    ap.add_argument("--ae", default="", help="flow stage: ckpt/<this>.pt from the ae stage")
    ap.add_argument("--pmode", default="flow", choices=["flow", "det"])
    ap.add_argument("--C", type=int, default=56, help="flow stage: context positions before the chunk")
    ap.add_argument("--pd", type=int, default=1024)
    ap.add_argument("--pdepth", type=int, default=12)
    ap.add_argument("--t_shift", type=float, default=3.0)
    ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--bestk", default="4,8")
    ap.add_argument("--train_cache", default="cache_pb")
    ap.add_argument("--dev_cache", default="cache")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--dec", default="par", choices=["par", "mdm"], help="par: one parallel pass; mdm: masked denoising")
    ap.add_argument("--T", default="16", help="mdm: denoising steps at eval (comma list; arms for later values get _T<n>)")
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--micro", type=int, default=32, help="micro-batch; gradients accumulate to --B")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dev_every", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.B, args.micro, args.dev_every = 20, 16, 8, 10
    dev = "cuda"
    assert args.B % args.micro == 0
    assert args.dec == "par" or args.stage == "ae", "--dec mdm is implemented for the ae stage only"
    cache = os.path.join(DATA, args.dev_cache)
    stats = load_stats(cache)
    W = torch.load(os.path.join(cache, "lm_head.pt")).to(dev)
    D = W.shape[1]
    fmean, fstd = stats[-1][0].to(dev), stats[-1][1].to(dev)

    ldk = lambda name: torch.load(os.path.join(CKPT, f"{name}.pt"), map_location="cpu", weights_only=False)
    ck = ckp = None
    args.has_net = False
    if args.stage == "ft" and args.pred:
        ckp = ldk(args.pred)
        for k_ in ["C", "pd", "pdepth", "pmode", "t_shift", "nfe"]:
            setattr(args, k_, ckp["args"][k_])
        args.ae = ckp["args"]["ae"]
    if args.stage == "tta":
        ck = ldk(args.model)
        for k_ in ["G", "c", "sigma", "d", "depth", "C", "pd", "pdepth", "pmode", "t_shift", "nfe"]:
            setattr(args, k_, ck["args"][k_])
        args.dec_ctx = ck["args"].get("dec_ctx", False)
        args.has_net = ck["net"] is not None
    if args.stage in ("flow", "ft"):
        ck = ldk(args.ae)
        for k_ in ["G", "c", "sigma", "d", "depth"]:
            setattr(args, k_, ck["args"][k_])
        assert args.c or args.stage == "ft", "flow stage needs an ae checkpoint with a gist"
        assert not (args.e2e and args.pmode != "det"), "--e2e trains a det predictor"
    G, c, L = args.G, args.c, args.G * K
    bits = G * c * 0.5 * np.log2(1 + 1 / args.sigma ** 2) if c else 0
    tr_list = args.train_cache.split(",")
    data_tag = "" if args.train_cache == "cache_pb" else "_" + "+".join(tr_list)
    if args.stage == "ae":
        tag = f"planfull_ae_G{G}c{c}" + (f"s{args.sigma:g}" if c else "") + ("_mdm" if args.dec == "mdm" else "")
    elif args.stage == "flow":
        tag = f"planfull_{args.pmode}_{args.ae.replace('planfull_ae_', '')}_C{args.C}_p{args.pd}x{args.pdepth}"
    elif args.stage == "ft":
        tag = f"planfull_ft_{args.ae.replace('planfull_ae_', '')}" + (f"_{args.pmode}pred" if args.pred else "_nopred") + \
            ("_e2e" if args.e2e else "") + (f"_mix{args.mix_oracle:g}" if args.mix_oracle else "") + \
            (f"_dctx{args.C}" if args.dec_ctx else "")
    else:
        tag = f"planfull_tta_{args.model.replace('planfull_', '')}"
    tag += (f"_d{args.d}x{args.depth}" if (args.d, args.depth) != (768, 8) and args.stage == "ae" else "") + \
        data_tag + (f"_st{args.steps}" if args.steps != 10000 else "") + ("_smoke" if args.smoke else "")

    def head_in(h):
        return (h.float() * fstd + fmean).to(torch.bfloat16)

    def chunk_nll(h, lab):
        return F.cross_entropy((head_in(h) @ W.T).float(), lab, reduction="sum")

    def nll_at(h, lab, m, pos):                 # h (B, L, D); pos (B, P) loss positions
        hb = h.gather(1, pos[:, :, None].expand(-1, -1, h.shape[2]))
        lb, mb = lab.gather(1, pos), m.gather(1, pos)
        hb, lb = hb[mb], lb[mb]
        tot = torch.zeros((), device=dev)
        for i in range(0, len(lb), 2048):
            tot = tot + checkpoint(chunk_nll, hb[i:i + 2048], lb[i:i + 2048], use_reentrant=False)
        return tot / max(1, len(lb))

    @torch.no_grad()
    def argmax_span(h):                         # (B, L, D) -> (B, L) argmax tokens
        out = []
        flat = h.flatten(0, 1)
        for i in range(0, len(flat), 4096):
            out.append((head_in(flat[i:i + 4096]) @ W.T).argmax(-1))
        return torch.cat(out).view(h.shape[0], h.shape[1])

    @torch.no_grad()
    def conf_span(h):                           # (B, L, D) -> argmax tokens and their log-probabilities
        toks, lps = [], []
        flat = h.flatten(0, 1)
        for i in range(0, len(flat), 2048):
            lg = (head_in(flat[i:i + 2048]) @ W.T).float()
            mx, am = lg.max(-1)
            toks.append(am)
            lps.append(mx - torch.logsumexp(lg, -1))
        return torch.cat(toks).view(h.shape[0], h.shape[1]), torch.cat(lps).view(h.shape[0], h.shape[1])

    @torch.no_grad()
    def mdm_decode(y, raw, ctx, T):
        """Start fully masked; each step fixes the most confident masked positions (cosine schedule)."""
        B_ = len(raw)
        tok = torch.zeros(B_, L, dtype=torch.long, device=dev)
        known = torch.zeros(B_, L, dtype=torch.bool, device=dev)
        for k in range(T):
            am, lp = conf_span(dec(y, raw, ctx, W[tok], known))
            n_known = L - int(np.floor(L * np.cos(np.pi / 2 * (k + 1) / T)))
            add = n_known - int(known[0].sum())
            if add <= 0:
                continue
            idx = lp.masked_fill(known, -float("inf")).topk(add, 1).indices
            tok.scatter_(1, idx, am.gather(1, idx))
            known.scatter_(1, idx, True)
        return tok

    def accepted(tok, lab, m):                  # leading matches inside the answer, + 1
        ok = ((tok == lab) & m).int().cumprod(1)
        lead = ok.sum(1)
        return (lead + 1).float(), (lead.clamp(max=K) + 1).float()

    E = PlanEnc(G, D, c).to(dev) if c else None
    dec = SpanDec(G, c, D, args.d, args.depth, args.C if args.dec_ctx else 0, args.dec == "mdm").to(dev)
    dec.gc = L >= 256
    net = None
    if args.stage == "ae":
        params = list(dec.parameters()) + (list(E.parameters()) if E is not None else [])
        trainable = [m_ for m_ in (E, dec) if m_ is not None]
    else:
        if E is not None:
            E.load_state_dict(ck["E"])
            E.eval().requires_grad_(False)
        miss = dec.load_state_dict(ck["dec"], strict=False)
        assert not miss.unexpected_keys and all(k_.startswith(("cin", "cpos")) for k_ in miss.missing_keys), miss
        if args.stage == "flow":
            dec.eval().requires_grad_(False)
            net = GistFlow(G, c, D, args.C, args.pd, args.pdepth).to(dev)
            params, trainable = list(net.parameters()), [net]
        elif args.stage == "ft":
            if ckp is not None:
                net = GistFlow(G, c, D, args.C, args.pd, args.pdepth).to(dev)
                net.load_state_dict(ckp["net"])
                if not args.e2e:
                    net.eval().requires_grad_(False)
            params = list(dec.parameters()) + (list(net.parameters()) if args.e2e else [])
            trainable = [dec] + ([net] if args.e2e else [])
        else:                                   # tta
            if args.has_net:
                net = GistFlow(G, c, D, args.C, args.pd, args.pdepth).to(dev)
                net.load_state_dict(ck["net"])
            params, trainable = [], []
            dec.gc = False
    count = lambda m_: sum(p.numel() for p in m_.parameters()) / 1e6 if m_ is not None else 0
    print(f"=== {tag}: span {L} tokens, gist {G} x {c} ({bits:.0f} bits), E {count(E):.1f}M, decoder {count(dec):.1f}M"
          + (f", {args.pmode} predictor {count(net):.1f}M, context {args.C}" if net is not None else ""), flush=True)

    def gist(ids, m):
        return E(W[ids], m).float()

    # data
    trs = []
    for cn in tr_list:
        dt = Data(os.path.join(DATA, cn), "train", LAYERS, K, stats)
        T1 = np.load(os.path.join(DATA, cn, "train_meta.npz"))["top1"].astype(np.int64)
        st = np.arange(len(dt.seq))
        trs.append((dt, T1, st[round_ok(dt.seq, st, 2 * K)]))
    w = np.array([len(x[2]) for x in trs], float)
    print(f"train rounds {int(w.sum())} over {len(trs)} caches", flush=True)
    need_ctx = args.C > 0 and (args.stage == "flow" or args.dec_ctx or net is not None)

    def batch(dt, T1, s, rng):
        raw = dt.get(s)[0]
        lab, m = span(dt, T1, s, L)
        rest = np.stack([rng.choice(np.arange(K, L), args.npos - K, replace=False) for _ in s]) if args.npos < L \
            else np.broadcast_to(np.arange(K, L), (len(s), L - K))
        pos = torch.from_numpy(np.concatenate([np.broadcast_to(np.arange(K), (len(s), K)), rest], 1).astype(np.int64))
        ctx = get_ctx(dt, s, args.C) if need_ctx else torch.zeros(len(s), 0, D)
        return raw, lab, m, pos, ctx

    n_micro = args.B // args.micro
    q = queue.Queue(maxsize=8)

    def work():
        rng = np.random.default_rng(1)
        for _ in range(args.steps * n_micro):
            i = rng.choice(len(trs), p=w / w.sum())
            dt, T1, st = trs[i]
            q.put(batch(dt, T1, rng.choice(st, args.micro), rng))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()

    devs = {}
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
        devs[sp] = (dt, T1, np.array(keep))
    rng_d = np.random.default_rng(5)
    dev_probe = [(sp, np.sort(rng_d.choice(devs[sp][2], 64, replace=False))) for sp in devs]

    def pred_gist(raw, ctx, mu, g=None, grad=False):
        if args.pmode == "det":
            with torch.set_grad_enabled(grad):
                return unit(net(raw, ctx, torch.zeros_like(mu), torch.zeros(len(raw), device=dev)))
        return net.sample(raw, ctx, c, args.nfe, g, args.t_shift)

    def drafter_gist(raw, ctx, lab, m, g=None, grad=False):
        """The gist the deployed drafter uses: the predictor's, or none for a c = 0 model."""
        if not c:
            return torch.zeros(len(raw), G, 1, device=dev), None
        with torch.no_grad():
            mu = gist(lab, m)
        return (pred_gist(raw, ctx, mu, g, grad) if net is not None else mu), mu

    def loss_of(raw, lab, m, pos, ctx, step, train=True):
        """ae: decoder NLL with the noisy gist. flow: denoising MSE (or det MSE) on the clean gist.
        ft: decoder NLL with the predicted gist (plus the e2e MSE)."""
        if args.stage == "ft":
            y, mu = drafter_gist(raw, ctx, lab, m, grad=args.e2e)
            extra = torch.zeros((), device=dev)
            if c and args.e2e:
                extra = args.lat_w * F.mse_loss(y, mu)
            if c and args.mix_oracle:
                keep = (torch.rand(len(raw), 1, 1, device=dev) < args.mix_oracle).float()
                y = keep * (mu + args.sigma * torch.randn_like(mu)) + (1 - keep) * y
            return nll_at(dec(y, raw, ctx), lab, m, pos) + extra
        if args.stage == "ae":
            if c:
                mu = gist(lab, m)
                sig = args.sigma * min(1.0, 0.1 + 0.9 * step / max(1, args.warm))
                y = mu + sig * torch.randn_like(mu)
            else:
                y = torch.zeros(len(raw), G, 1, device=dev)
            if args.dec == "mdm":
                t = torch.rand(len(raw), 1, device=dev).clamp(min=1.0 / L)
                masked = torch.rand(len(raw), L, device=dev) < t
                known = ~masked & m
                lm = masked & m
                pos = torch.where(lm, torch.rand(len(raw), L, device=dev), torch.full_like(t.expand(-1, L), -1.0)) \
                    .topk(min(args.npos, L), 1).indices
                return nll_at(dec(y, raw, ctx, W[lab], known), lab, lm, pos)
            return nll_at(dec(y, raw, ctx), lab, m, pos)
        with torch.no_grad():
            mu = gist(lab, m)
        if args.pmode == "det":
            yh = net(raw, ctx, torch.zeros_like(mu), torch.zeros(len(raw), device=dev)).float()
            return F.mse_loss(yh, mu)
        x0 = torch.randn_like(mu)
        t = torch.tensor([tmap(u, args.t_shift) for u in np.random.rand(len(raw))], device=dev, dtype=torch.float32)
        xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * mu
        return F.mse_loss(net(raw, ctx, xt, t).float(), mu - x0)

    @torch.no_grad()
    def dev_loss():
        tot, n = 0.0, 0
        mods = [m_ for m_ in (E, dec, net) if m_ is not None]
        states = [m_.training for m_ in mods]
        for m_ in mods:
            m_.eval()
        r = np.random.default_rng(0)
        for sp, s in dev_probe:
            dt, T1, _ = devs[sp]
            raw, lab, m, pos, ctx = [x.to(dev) for x in batch(dt, T1, s, r)]
            with torch.autocast("cuda", torch.bfloat16):
                if args.stage in ("ae", "ft"):
                    torch.manual_seed(0)
                    tot += loss_of(raw, lab, m, pos, ctx, args.warm).item()
                else:
                    torch.manual_seed(0)
                    np.random.seed(0)
                    tot += loss_of(raw, lab, m, pos, ctx, 0).item()
            n += 1
        for m_, s_ in zip(mods, states):
            m_.train(s_)
        return tot / n

    if args.stage == "tta":
        return tta(args, tag, devs, batch, dec, net, drafter_gist, nll_at, argmax_span, accepted, L, dev)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    n = args.steps
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * max(0.1, 0.5 * (1 + np.cos(np.pi * min(1, s / n)))))
    t0, log = time.time(), []
    for m_ in trainable:
        m_.train()
    step, run, nrun = 0, 0.0, 0
    while step < n:
        opt.zero_grad(set_to_none=True)
        for _ in range(n_micro):
            b = q.get()
            raw, lab, m, pos, ctx = [x.to(dev, non_blocking=True) for x in b]
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_of(raw, lab, m, pos, ctx, step)
            (loss / n_micro).backward()
            run += loss.item() / n_micro
        nrun += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        if step % args.dev_every == 0 or step == n - 1:
            r = {"step": step, "train": run / max(1, nrun),
                 "dev": dev_loss(), "min": (time.time() - t0) / 60}
            log.append(r)
            print(json.dumps(r), flush=True)
            if not np.isfinite(r["train"]):
                raise SystemExit("non-finite loss")
            run, nrun = 0.0, 0
        step += 1
    if True:                                    # smoke checkpoints carry _smoke in the tag
        torch.save({"E": E.state_dict() if E is not None else None, "dec": dec.state_dict(),
                    "net": net.state_dict() if net is not None else None, "args": vars(args)},
                   os.path.join(CKPT, f"{tag}.pt"))

    # evaluation
    for m_ in (E, dec, net):
        if m_ is not None:
            m_.eval()
    res, arrays = {}, {}
    bk = [int(x) for x in args.bestk.split(",") if x] if net is not None and args.pmode == "flow" else []
    g = torch.Generator(device=dev).manual_seed(0)
    for sp, (dt, T1, rounds) in devs.items():
        if args.smoke:
            rounds = rounds[:64]
        acc, pa = {}, {}
        with torch.no_grad():
            for i in range(0, len(rounds), 16):
                s = rounds[i:i + 16]
                raw, lab, m, pos, ctx = [x.to(dev) for x in batch(dt, T1, s, np.random.default_rng(0))]
                with torch.autocast("cuda", torch.bfloat16):
                    arms = {}
                    if c:
                        mu = gist(lab, m)
                        arms["oracle_clean"] = mu
                        arms["oracle_noisy"] = mu + args.sigma * torch.randn(mu.shape, device=dev, generator=g)
                        arms["zero"] = torch.zeros_like(mu)
                    else:
                        arms["ctrl"] = torch.zeros(len(s), G, 1, device=dev)
                    if net is not None and c:
                        arms["pred"] = pred_gist(raw, ctx, mu, g)
                        if args.pmode == "flow":
                            for kb in bk:
                                best = None
                                for _ in range(kb):
                                    a_, _ = accepted(argmax_span(dec(net.sample(raw, ctx, c, args.nfe, g, args.t_shift), raw, ctx)), lab, m)
                                    best = a_ if best is None else torch.maximum(best, a_)
                                acc.setdefault(f"best{kb}", []).append(best.cpu())
                    if "pred" in arms:                  # how close the predicted gist is to the oracle gist
                        acc.setdefault("pred_gist_cos", []).append(
                            F.cosine_similarity(arms["pred"].flatten(1).float(), mu.flatten(1), dim=1).cpu())
                    if args.dec == "mdm":           # each arm decoded at every --T; arms after the first T get _T<n>
                        Ts = [int(x) for x in args.T.split(",")]
                        arms = {k_ + ("" if j == 0 else f"_T{T_}"): (y, T_) for j, T_ in enumerate(Ts) for k_, y in arms.items()}
                    else:
                        arms = {k_: (y, 0) for k_, y in arms.items()}
                    for k_, (y, T_) in arms.items():
                        tok = mdm_decode(y, raw, ctx, T_) if T_ else argmax_span(dec(y, raw, ctx))
                        full, cap = accepted(tok, lab, m)
                        acc.setdefault(k_, []).append(full.cpu())
                        acc.setdefault(k_ + "_cap9", []).append(cap.cpu())
                        hit = ((tok == lab) & m).float()
                        p_ = pa.setdefault(k_, [torch.zeros(L), torch.zeros(L)])
                        p_[0] += hit.sum(0).cpu()
                        p_[1] += m.float().sum(0).cpu()
                        bag = (lab[:, :, None] == tok[:, None, :]).any(-1) & m     # target tokens found anywhere in the draft
                        acc.setdefault(k_ + "_bag", []).append((bag.sum(1).float() / m.sum(1).clamp(min=1)).cpu())
        acc = {k_: torch.cat(v).numpy() for k_, v in acc.items()}
        r = {"rounds": int(len(rounds))}
        r.update({k_: float(v.mean()) for k_, v in acc.items()})
        edges = [b_ for b_ in [0, 8, 32, 64, 128, 256, 512] if b_ < L] + [L]
        for k_, (h_, n_) in pa.items():                  # per-position match rate (not only the leading prefix)
            r[k_ + "_posacc"] = {f"{edges[j] + 1}-{edges[j + 1]}": float(h_[edges[j]:edges[j + 1]].sum() / n_[edges[j]:edges[j + 1]].sum().clamp(min=1))
                                 for j in range(len(edges) - 1)}
        res[sp] = r
        for k_, v in acc.items():
            arrays[f"{sp}/{k_}"] = v
        arrays[f"{sp}/s"] = rounds
        print(sp, json.dumps({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in r.items() if not isinstance(v, dict)}), flush=True)
        for k_ in pa:
            print("  ", k_, "position match", json.dumps({a_: round(b_, 3) for a_, b_ in r[k_ + "_posacc"].items()}), flush=True)
    out = {"args": vars(args), "bits": bits, "params_M": {"E": count(E), "dec": count(dec), "pred": count(net)},
           "train_log": log, "dev": res}
    json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    np.savez(os.path.join(RES, f"{tag}_rounds.npz"), **arrays)
    print(f"=== {tag} done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
