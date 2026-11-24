"""Joint fine-tuning of the stage-1 autoencoder and the stage-2 search network.

Starts from a trained stage-1 checkpoint (ae_gate.py) and, optionally, a deterministic stage-2 checkpoint (stage2.py,
--mode det, --hist 1). Each step takes B pairs of consecutive chunks from the same answer: x_t = states p-7..p and
x_t1 = states p+1..p+8. Then:

  z_t   = E(x_t)                                  encoder, trainable
  z_hat = S(z_t)                                  search network, trainable
  draft = CE(head(Dec(z_hat)) on the final row, the target's own top-1 for p+2..p+9)     the acceptance objective
  rec   = the stage-1 loss (ae_gate.py) on x_t and x_t1, weight rec_w                     reconstruction anchor
  lat   = MSE(z_hat, stopgrad(E_ema(x_t1))), weight lat_w                                latent target

Collapse guard: the only latent-space target comes from a stop-gradient EMA copy of the encoder, the draft loss is in
token space (collapsing the latent cannot satisfy it), and rec keeps the decoder reconstructing real chunks. This is
the ChainFlow recipe: the VAE is trained jointly with the drafter for acceptance, with a small reconstruction anchor.

Control (--freeze_ae): the same script with the autoencoder frozen and no rec loss, so only the search network trains.
This is stage2.py's setup and gives the matched baseline (same steps, data and losses).

Scores, on dev, before and after training (non-overlapping rounds, as in stage2.py, at most k+1 = 9 per round):
  pred / oracle / copy accepted per round, and the stage-1 agreement on the oracle path (ae_gate.py's agree).

Pass/fail, fixed before running: joint training is worth keeping if accepted_pred beats the --freeze_ae control on
all three dev sets, and the stage-1 agreement drops by at most 0.5 points on each dev set from the starting checkpoint.

Run:    python joint.py --ae gist_hf_z2048_repro [--s2 <stage2 tag>] [--freeze_ae] [--smoke]
Output: results/joint_<name>.json, ckpt/joint_<name>.pt
"""
import argparse
import copy
import json
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from ae_gate import AE, CKPT, Data, nonoverlap
from common import DATA, RES
from stage2 import Search


def load_ae(name):
    ck = torch.load(os.path.join(CKPT, f"ae_{name}.pt"), map_location="cpu")
    a = ck["args"]
    assert not a.get("ctx") or a.get("nocond"), "context-conditioned stage-1 models are not supported here"
    return ck["model"], a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True, help="stage-1 checkpoint name (ckpt/ae_<name>.pt)")
    ap.add_argument("--s2", default="", help="stage-2 checkpoint tag to start the search network from (ckpt/stage2_<tag>.pt)")
    ap.add_argument("--name", default="")
    ap.add_argument("--freeze_ae", action="store_true", help="control: train only the search network")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--B", type=int, default=64, help="chunk pairs per step")
    ap.add_argument("--lr", type=float, default=3e-4, help="search network learning rate")
    ap.add_argument("--ae_lr", type=float, default=1e-4, help="autoencoder learning rate")
    ap.add_argument("--rec_w", type=float, default=0.5)
    ap.add_argument("--lat_w", type=float, default=1.0)
    ap.add_argument("--draft_w", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not args.name:
        args.name = f"{args.ae}{'_frozen' if args.freeze_ae else ''}"
    if args.smoke:
        args.steps, args.B = 30, 8
    dev = "cuda"
    torch.manual_seed(0)

    sd, a = load_ae(args.ae)
    cache = os.path.join(DATA, "cache_smoke" if args.smoke else a.get("cache", "cache"))
    layers = [18, 24, 30, 36] if a["rows"] == "full" else [36]
    stats = []
    for l in layers:
        s = torch.load(os.path.join(cache, f"stats_L{l}.pt"))
        mx = s["maxabs"]
        mask = (mx > 20 * mx.median()) if l != 36 else torch.zeros_like(mx, dtype=torch.bool)
        stats.append((s["mean"], s["std"].clamp_min(1e-3 * s["std"].median().item()), mask))
    W = torch.load(os.path.join(cache, "lm_head.pt")).to(dev)
    D, R, k = W.shape[1], len(layers), a["k"]
    fin = slice((R - 1) * k, R * k)
    fmean, fstd = stats[-1][0].to(dev), stats[-1][1].to(dev)
    keep = torch.stack([~s_[2] for s_ in stats]).to(dev).float()

    ae = AE(D, R, k, a["zdim"], d=a.get("d", 512), depth=a.get("depth", 4), headfeat=a.get("headfeat", False))
    ae.load_state_dict(sd)
    ae = ae.to(dev)
    nq, zq = ae.nq, ae.zq

    def unz(x):
        return x * fstd + fmean

    def logp(h):
        return (h.to(torch.bfloat16) @ W.T).float().log_softmax(-1)

    def head_rows(x):                           # frozen head row of each final-row state's own top-1 (--headfeat)
        with torch.no_grad():
            lp = logp(unz(x[:, fin]).flatten(0, 1))
        hf = W[lp.argmax(-1)].view(len(x), k, -1).float() if ae.hf is not None else None
        return lp, hf

    def encode(model, x):
        _, hf = head_rows(x)
        with torch.autocast("cuda", torch.bfloat16):
            mu, lv = model.encode(x, None, hf)
        return mu.float(), lv.float()

    def dec_final(z):
        with torch.autocast("cuda", torch.bfloat16):
            return unz(ae.decode(z).float()[:, fin])

    datas = {sp: Data(cache, sp, layers, k, stats) for sp in ["train", "dev_math", "dev_code", "dev_chat"]}
    T1 = {sp: np.load(os.path.join(cache, f"{sp}_meta.npz"))["top1"].astype(np.int64) for sp in datas}

    def pairs_of(dt):
        n = len(dt.seq)
        valid = np.zeros(n, bool)
        valid[dt.starts] = True
        pair = np.zeros(n, bool)
        pair[:n - k] = valid[:n - k] & valid[k:] & (dt.seq[:n - k] == dt.seq[k:])
        return np.nonzero(pair)[0]
    tr_pairs = pairs_of(datas["train"])

    # latent normalisation, fixed for the whole run (from the stage-2 checkpoint if given, else the starting encoder)
    net = Search(nq, zq, args.d, args.depth, 1).to(dev)
    if args.s2:
        ck = torch.load(os.path.join(CKPT, f"stage2_{args.s2}.pt"), map_location="cpu")
        assert ck["args"]["mode"] == "det" and ck["args"].get("hist", 1) == 1, "need a det, hist-1 stage-2 checkpoint"
        net.load_state_dict(ck["model"])
        zm, zs = ck["zm"].to(dev), ck["zs"].to(dev)
    else:
        ae.eval()
        sub = np.random.default_rng(1).choice(tr_pairs, min(20000, len(tr_pairs)), replace=False)
        with torch.no_grad():
            mus = [encode(ae, datas["train"].get(sub[i:i + 256])[0].to(dev))[0] for i in range(0, len(sub), 256)]
        mus = torch.cat(mus)
        zm, zs = mus.mean(0), mus.std(0).clamp_min(1e-4)

    def search(z):                              # raw z_t -> raw z_hat_t+1
        zn = (z - zm) / zs
        with torch.autocast("cuda", torch.bfloat16):
            out = net(zn, torch.zeros_like(zn), torch.zeros(len(zn), device=dev)).float()
        return out * zs + zm

    @torch.no_grad()
    def evaluate():
        ae.eval()
        net.eval()
        out = {}
        for sp in ["dev_math", "dev_code", "dev_chat"]:
            dt, top1 = datas[sp], T1[sp]
            # stage-1 agreement on the oracle path, same chunks as ae_gate.py
            st_all = nonoverlap(dt.starts, k)
            ag = []
            for i in range(0, len(st_all), 64):
                x, _, _ = dt.get(st_all[i:i + 64])
                x = x.to(dev)
                lp, _ = head_rows(x)
                mu, _ = encode(ae, x)
                ag.append((logp(dec_final(mu).flatten(0, 1)).argmax(-1) == lp.argmax(-1)).float().cpu())
            # accepted per round, non-overlapping rounds as in stage2.py
            keep_, last = [], -10 ** 9
            for s in pairs_of(dt):
                if s >= last + 2 * k:
                    keep_.append(s)
                    last = s
            rounds = np.array(keep_)
            acc = {"pred": [], "oracle": [], "copy": []}
            for i in range(0, len(rounds), 64):
                s = rounds[i:i + 64]
                xa, _, _ = dt.get(np.concatenate([s, s + k]))
                mu, _ = encode(ae, xa.to(dev))
                zt, zt1 = mu[:len(s)], mu[len(s):]
                lab = torch.from_numpy(top1[(s + k)[:, None] + np.arange(k)[None]])
                for kind, z in (("pred", search(zt)), ("oracle", zt1), ("copy", zt)):
                    tok = logp(dec_final(z).flatten(0, 1)).argmax(-1).view(len(s), k).cpu()
                    acc[kind].append((tok == lab).int().cumprod(1).sum(1) + 1)
            out[sp] = {"rounds": len(rounds), "stage1_agree": torch.cat(ag).mean().item(),
                       **{f"accepted_{kk}": torch.cat(v).float().mean().item() for kk, v in acc.items()}}
        ae.train(not args.freeze_ae)
        net.train()
        return out

    t0 = time.time()
    res = {"args": vars(args), "stage1": a, "before": evaluate(), "train_log": []}
    print("before", json.dumps(res["before"]), f"{(time.time() - t0) / 60:.1f} min", flush=True)

    if args.freeze_ae:
        for p in ae.parameters():
            p.requires_grad_(False)
        ema = ae
        groups = [{"params": net.parameters(), "lr": args.lr}]
    else:
        ema = copy.deepcopy(ae).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        groups = [{"params": net.parameters(), "lr": args.lr}, {"params": ae.parameters(), "lr": args.ae_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * max(0.1, 0.5 * (1 + np.cos(np.pi * min(1, s / args.steps)))))
    params = list(net.parameters()) + ([] if args.freeze_ae else list(ae.parameters()))

    q = queue.Queue(maxsize=6)

    def work():
        rng = np.random.default_rng(0)
        for _ in range(args.steps):
            s = rng.choice(tr_pairs, args.B)
            x, _, _ = datas["train"].get(np.concatenate([s, s + k]))
            q.put((s, x))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()

    ae.train(not args.freeze_ae)
    net.train()
    step = 0
    while True:
        item = q.get()
        if item is None:
            break
        s, x = item
        x = x.to(dev, non_blocking=True)
        B = len(s)
        lp_all, hf_all = head_rows(x)
        t1_all = lp_all.argmax(-1)
        with torch.autocast("cuda", torch.bfloat16):
            mu, lv = ae.encode(x, None, hf_all)
        mu, lv = mu.float(), lv.float()
        # draft: search from z_t, decode, the target's own top-1 for the next chunk
        z_hat = search(mu[:B])
        lq_d = logp(dec_final(z_hat).flatten(0, 1))
        draft = F.nll_loss(lq_d, t1_all.view(2 * B, k)[B:].flatten())
        # latent target from the EMA encoder, stop-gradient
        with torch.no_grad():
            tgt = mu[B:].detach() if args.freeze_ae else encode(ema, x[B:])[0]
        lat = F.mse_loss((z_hat - zm) / zs, (tgt - zm) / zs)
        loss = args.draft_w * draft + args.lat_w * lat
        rec = torch.zeros((), device=dev)
        if not args.freeze_ae:                  # the stage-1 loss (ae_gate.py) on both chunks
            with torch.autocast("cuda", torch.bfloat16):
                z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
                z = F.dropout(z, a["zdrop"])
                y = ae.decode(z).float()
            fh = unz(y[:, fin])
            lq = logp(fh.flatten(0, 1))
            kl = (lp_all.exp() * (lp_all - lq)).sum(-1).mean()
            cos = 1 - F.cosine_similarity(fh, unz(x[:, fin]), dim=-1).mean()
            rec = kl + a.get("cos_w", 1.0) * cos + a.get("ce", 0.0) * F.nll_loss(lq, t1_all)
            if R > 1:
                e = (y[:, :fin.start] - x[:, :fin.start]).pow(2).view(2 * B, R - 1, k, D)
                rec = rec + a.get("mid_w", 0.1) * (e * keep[:R - 1, None, :]).sum() / (keep[:R - 1].sum() * k * 2 * B)
            klz = (0.5 * (mu ** 2 + lv.exp() - 1 - lv)).mean((0, 1)).clamp_min(a["floor"]).sum()
            rec = rec + a["beta"] * klz
            loss = loss + args.rec_w * rec
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if not args.freeze_ae:
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), ae.parameters()):
                    pe.lerp_(p, 1 - args.ema)
        if step % 500 == 0 or step == args.steps - 1:
            r = {"step": step, "draft": draft.item(), "lat": lat.item(), "rec": rec.item(),
                 "draft_top1": (lq_d.argmax(-1) == t1_all.view(2 * B, k)[B:].flatten()).float().mean().item(),
                 "min": (time.time() - t0) / 60}
            res["train_log"].append(r)
            print(json.dumps(r), flush=True)
            if not np.isfinite(loss.item()):
                raise SystemExit("non-finite loss")
        if not args.smoke and step > 0 and step % 2000 == 0:   # periodic save, in case the machine locks up
            torch.save({"ae": ae.state_dict(), "search": net.state_dict(), "args": vars(args), "stage1": a,
                        "zm": zm.cpu(), "zs": zs.cpu(), "step": step}, os.path.join(CKPT, f"joint_{args.name}.pt"))
        step += 1

    if not args.smoke:
        torch.save({"ae": ae.state_dict(), "search": net.state_dict(), "args": vars(args), "stage1": a,
                    "zm": zm.cpu(), "zs": zs.cpu(), "step": step}, os.path.join(CKPT, f"joint_{args.name}.pt"))
    res["after"] = evaluate()
    print("after", json.dumps(res["after"]), flush=True)
    res["stage1_drop_ok"] = all(res["before"][sp]["stage1_agree"] - res["after"][sp]["stage1_agree"] <= 0.005
                                for sp in res["after"])
    json.dump(res, open(os.path.join(RES, f"joint_{args.name}{'_smoke' if args.smoke else ''}.json"), "w"), indent=1)
    print(f"=== joint {args.name} done", flush=True)


if __name__ == "__main__":
    main()
