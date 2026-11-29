"""Learned routing over specialized DFlash drafters (Qwen3-8B, 4-bit), teacher-forced on held-out dev answers.

Main question: does a learned router that sends each draft round to one of several specialized drafters (like the
gate of a mixture of experts) beat one generic drafter trained on the same data for the same number of steps?

Drafters, all LoRA copies of the released z-lab DFlash drafter (rank 16 on every linear of the 5 blocks, lr 2e-4,
8 blocks per answer, one pass, the untuned kv_lora.py settings), trained on the target's own top-1 tokens:
  math, code, chat : domain specialists, 400 answers each from q3_train + q3_train_more,
  generic          : the same 1,200 answers in one shuffled pass (same data, as many steps as the 3 together),
  rand0..2         : the same 1,200 answers split at random into 3 mixed sets of 400. Routing over these separates
                     domain specialization from just having three drafters to choose between.
Routers are trained separately from the drafters, offline, on a router split of 100 more training answers per
domain (code has 77) that no drafter saw. Input: the target's final hidden state at the last context position
(available at the start of every round). A 2-layer MLP regresses each drafter's accepted chain length, and the
router picks the argmax (WhiFlash-style regression rather than a domain label). One router over the specialists,
one over rand0..2.

Per block, at node budgets 16, 32, 64 (a chain is 15 nodes), the eval reports chain and per-slot top-4 tree
(best-first by product of slot probabilities) for every drafter, plus
  route    : the specialist named by the prompt's domain (per-prompt routing, deployable),
  conf     : the specialist whose own chain has the highest expected accepted length (training-free),
  router   : the learned router's pick,
  best     : the specialist with the longest accepted chain (per-block oracle ceiling),
  rand_*   : the same over rand0..2,
  mix      : one tree merging the 3 specialists' best-first prefixes (max log-probability, cut to the budget),
  mix_ctrl : the same merge over base + generic.
Acceptance is scored against the HF target's own top-1: count draft tokens while they equal the target's top-1 and
stop after a position where the dataset text differs from it. `base_text` scores the base chain against the text
to check the pipeline against the earlier tables (7.46 / 6.77 / 2.96).

Run:  python mix_drafters.py selftest                     (CPU, random weights, logic only)
      python mix_drafters.py train --variant <v> [--smoke]  for v in math code chat generic rand0 rand1 rand2
      python mix_drafters.py router_data [--smoke]          (GPU: drafter accept lengths on the router split)
      python mix_drafters.py router_train [--smoke]         (CPU is enough)
      python mix_drafters.py eval [--smoke]
Output: ckpt/mix_lora_<v>.pt, data/mix_router_data.pt, ckpt/mix_router_{spec,rand}.pt, results/mix_drafters.json
"""
import argparse
import heapq
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CKPT, DATA, RES, load_items
from dflash_plan import B, CTX_LAYERS, ORACLE_N
from kv_lora import add_lora, lora_state

SPECS = ["math", "code", "chat"]
RANDS = ["rand0", "rand1", "rand2"]
VARIANTS = SPECS + ["generic"] + RANDS
GROUPS = {"spec": SPECS, "rand": RANDS}
BUDGETS = [16, 32, 64]
K = 4
N_PER, N_ROUTER = 400, 100
GATE_ROUTER, GATE_HARM, GATE_CEIL, GATE_CAPTURE = 0.05, -0.02, 0.10, 0.5


# ---------------------------------------------------------------- data

def domain_of(tok, prompt_ids):
    from data_stats import kind, user_text
    return kind(user_text(tok, prompt_ids))


def select_items(tok, n_per=N_PER, n_router=N_ROUTER, min_resp=B + 4):
    """Fixed-seed splits. Specialists get n_per answers of their domain. generic = their union, shuffled. rand0..2 =
    that shuffled union cut into 3 parts of n_per. router = up to n_router further answers per domain, unseen by
    every drafter."""
    items = (load_items("q3_train") or []) + (load_items("q3_train_more") or [])
    by, seen = {k: [] for k in SPECS}, set()
    for x in items:
        if len(x["resp"]) > min_resp and tuple(x["prompt"]) not in seen:   # one prompt appears twice in the data
            seen.add(tuple(x["prompt"]))
            by[domain_of(tok, x["prompt"])].append(x)
    out = {"router": []}
    for k in SPECS:
        random.Random(0).shuffle(by[k])
        assert len(by[k]) > n_per, (k, len(by[k]), n_per)
        out[k] = by[k][:n_per]
        out["router"] += [dict(x, dom=k) for x in by[k][n_per:n_per + n_router]]
    gen = [x for k in SPECS for x in out[k]]
    random.Random(1).shuffle(gen)
    out["generic"] = gen
    for i, v in enumerate(RANDS):
        out[v] = gen[i * n_per:(i + 1) * n_per]
    return out


# ---------------------------------------------------------------- model pieces

@torch.no_grad()
def feats(t, ids):
    """One target forward: DFlash context features (layers 1, 9, 17, 25, 33), the target's top-1 per position
    (top1[p] is its greedy token for position p + 1) and the final hidden state per position (router input)."""
    out = t(input_ids=ids[None], output_hidden_states=True)
    ctx = torch.cat([out.hidden_states[l + 1][0] for l in CTX_LAYERS], dim=-1)
    return ctx, out.logits[0].argmax(-1), out.hidden_states[-1][0].float()


def block_logits(t, d, ids, ctx, s):
    """Drafter logits for slots 1..15 of the block whose slot 0 is ids[s], context = target features before s."""
    dev = ids.device
    blk = torch.full((1, B), d.mask_token_id, dtype=torch.long, device=dev)
    blk[0, 0] = ids[s]
    emb = t.model.embed_tokens(blk)
    pos = torch.arange(0, s + B, device=dev)[None]
    h = d(target_hidden=ctx[None, :s], noise_embedding=emb, position_ids=pos, is_causal=False)
    return t.lm_head(h[:, 1:, :]).float()[0]


def set_lora(d, state):
    """Load one variant's LoRA weights in place. state None = released drafter (all B matrices zero)."""
    if state is None:
        for n, p in d.named_parameters():
            if n.endswith(".B"):
                p.data.zero_()
    else:
        dev = next(d.parameters()).device
        d.load_state_dict({k: v.to(dev) for k, v in state.items()}, strict=False)


def block_starts(n0, n):
    return list(range(n0 + 1, n - B - ORACLE_N // 4, 16))


class Router(nn.Module):
    """Standardized final hidden state -> predicted accepted chain length per drafter."""
    def __init__(self, din, n_out, hidden=512):
        super().__init__()
        self.register_buffer("mu", torch.zeros(din))
        self.register_buffer("sd", torch.ones(din))
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


# ---------------------------------------------------------------- scoring

def accept_chain(draft, top1, text):
    """Accepted + 1. draft, top1, text: lists for slots 1..15."""
    n = 0
    for j in range(len(top1)):
        if draft[j] != top1[j]:
            break
        n += 1
        if text[j] != top1[j]:
            break
    return n + 1


def accept_tree(sel, top1, text):
    n = 0
    for j in range(len(top1)):
        if tuple(top1[:j + 1]) not in sel:
            break
        n += 1
        if text[j] != top1[j]:
            break
    return n + 1


def ordered_prefixes(lp, idx, budget):
    """Best-first over per-slot top-K: list of (prefix, logprob) in pop order (decreasing logprob), so the first N
    entries are the budget-N tree. Prefix-closed at every cut."""
    out, heap = [], [(-lp[0][k], (idx[0][k],)) for k in range(len(idx[0]))]
    heapq.heapify(heap)
    while heap and len(out) < budget:
        nlp, pre = heapq.heappop(heap)
        out.append((pre, -nlp))
        dd = len(pre)
        if dd < len(idx):
            for k in range(len(idx[dd])):
                heapq.heappush(heap, (nlp - lp[dd][k], pre + (idx[dd][k],)))
    return out


def merge(lists, budget):
    """Union of several drafters' best-first prefixes, each scored by its max logprob over drafters, cut to `budget`.
    Ancestors score at least as high as descendants and ties go to shorter prefixes, so every cut is prefix-closed."""
    best = {}
    for lst in lists:
        for pre, sc in lst[:budget]:
            if sc > best.get(pre, -math.inf):
                best[pre] = sc
    order = sorted(best.items(), key=lambda kv: (-kv[1], len(kv[0])))
    return set(p for p, _ in order[:budget])


def exp_accept(lp_top1):
    """Drafter's own expected accepted length of its chain: sum_k prod_{j<=k} p_j."""
    return float(torch.exp(torch.cumsum(torch.tensor(lp_top1), 0)).sum())


def score_block(tops, top1, text, dom, picks):
    """tops: variant -> (lp, idx), each 15 x K lists. picks: {"spec": variant, "rand": variant} from the routers.
    Returns metric -> value for one block."""
    r = {}
    lists = {v: ordered_prefixes(lp, idx, max(BUDGETS)) for v, (lp, idx) in tops.items()}
    chains = {v: [row[0] for row in idx] for v, (lp, idx) in tops.items()}
    for v in tops:
        r[f"{v}_chain"] = accept_chain(chains[v], top1, text)
        for b in BUDGETS:
            r[f"{v}_tree{b}"] = accept_tree(set(p for p, _ in lists[v][:b]), top1, text)
    r["base_text"] = accept_chain(chains["base"], text, text)

    def alias(name, v):
        r[f"{name}_chain"] = r[f"{v}_chain"]
        for b in BUDGETS:
            r[f"{name}_tree{b}"] = r[f"{v}_tree{b}"]

    for g, members in GROUPS.items():
        pre = "" if g == "spec" else "rand_"
        conf = max(members, key=lambda v: exp_accept([row[0] for row in tops[v][0]]))
        best = max(members, key=lambda v: r[f"{v}_chain"])
        alias(pre + "conf", conf)
        alias(pre + "best", best)
        alias(pre + "router", picks[g])
        r[pre + "router_hit"] = int(r[f"{picks[g]}_chain"] == r[f"{best}_chain"])
        r[pre + "conf_hit"] = int(r[f"{conf}_chain"] == r[f"{best}_chain"])
        r[pre + "first_agree"] = int(len({chains[v][0] for v in members}) == 1)
        for b in BUDGETS:
            r[f"{pre}mix{b}"] = accept_tree(merge([lists[v] for v in members], b), top1, text)
    alias("route", dom)
    for b in BUDGETS:
        r[f"mix_ctrl{b}"] = accept_tree(merge([lists["base"], lists["generic"]], b), top1, text)
    r["router_pick"] = picks["spec"]
    return r


# ---------------------------------------------------------------- stats and gates

def boot_ratio(rows, a, b, reps=2000):
    """Sequence-level bootstrap of mean(a)/mean(b) - 1. rows: list of per-sequence lists of block dicts."""
    def rel(sample):
        return sum(r[a] for s in sample for r in s) / sum(r[b] for s in sample for r in s) - 1
    rng = random.Random(0)
    vals = sorted(rel([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(reps))
    return {"rel": rel(rows), "lo": vals[int(0.025 * reps)], "hi": vals[int(0.975 * reps)]}


def summarize(per_seq):
    blocks = [r for s in per_seq for r in s]
    keys = [k for k, v in blocks[0].items() if isinstance(v, (int, float))]
    m = {k: sum(r[k] for r in blocks) / len(blocks) for k in keys}
    out = {"blocks": len(blocks), "seqs": len(per_seq), "mean": m}
    out["router_pick"] = {v: sum(r["router_pick"] == v for r in blocks) / len(blocks) for v in SPECS}
    cmp = {"best_chain_vs_generic_chain": ("best_chain", "generic_chain"),
           "best_chain_vs_rand_best_chain": ("best_chain", "rand_best_chain"),
           "router_chain_vs_generic_chain": ("router_chain", "generic_chain"),
           "router_chain_vs_route_chain": ("router_chain", "route_chain"),
           "router_chain_vs_rand_router_chain": ("router_chain", "rand_router_chain"),
           "route_chain_vs_generic_chain": ("route_chain", "generic_chain"),
           "generic_chain_vs_base_chain": ("generic_chain", "base_chain")}
    for b in BUDGETS:
        cmp[f"router_tree{b}_vs_generic_tree{b}"] = (f"router_tree{b}", f"generic_tree{b}")
        cmp[f"router_tree{b}_vs_rand_router_tree{b}"] = (f"router_tree{b}", f"rand_router_tree{b}")
        cmp[f"best_tree{b}_vs_generic_tree{b}"] = (f"best_tree{b}", f"generic_tree{b}")
        cmp[f"mix{b}_vs_generic_tree{b}"] = (f"mix{b}", f"generic_tree{b}")
        cmp[f"mix{b}_vs_router_tree{b}"] = (f"mix{b}", f"router_tree{b}")
    out["paired"] = {k: boot_ratio(per_seq, a, b) for k, (a, b) in cmp.items()}
    out["captured"] = {s: (m[f"router_{s}"] - m[f"generic_{s}"]) / max(1e-9, m[f"best_{s}"] - m[f"generic_{s}"])
                       for s in ["chain"] + [f"tree{b}" for b in BUDGETS]}
    return out


def gates(sets):
    """Fixed in advance, see the design note. Primary comparison is the 64-node tree."""
    ref = {"math": 7.46, "code": 6.77, "chat": 2.96}
    g = {"pipeline_check": {s: round(sets[s]["mean"]["base_text"], 3) for s in sets}}
    g["pipeline_pass"] = all(abs(sets[s]["mean"]["base_text"] - ref[s]) <= 0.1 for s in sets if s in ref)

    def rule(key, thr):
        rel = {s: sets[s]["paired"][key] for s in sets}
        win = [s for s, x in rel.items() if x["rel"] >= thr and x["lo"] > 0]
        harm = [s for s, x in rel.items() if x["rel"] < GATE_HARM]
        return {"pass": bool(win) and not harm, "wins": win, "harms": harm,
                "rel": {s: round(x["rel"], 4) for s, x in rel.items()}}
    g["ceiling"] = rule("best_tree64_vs_generic_tree64", GATE_CEIL)
    g["router"] = rule("router_tree64_vs_generic_tree64", GATE_ROUTER)
    g["router_chain"] = rule("router_chain_vs_generic_chain", GATE_ROUTER)
    g["capture_tree64"] = {s: round(sets[s]["captured"]["tree64"], 3) for s in sets}
    g["capture_pass"] = any(sets[s]["captured"]["tree64"] >= GATE_CAPTURE for s in g["router"]["wins"])
    g["specialization_vs_random_split"] = {s: round(sets[s]["paired"]["router_tree64_vs_rand_router_tree64"]["rel"], 4) for s in sets}
    g["mix_vs_router_tree64"] = {s: round(sets[s]["paired"]["mix64_vs_router_tree64"]["rel"], 4) for s in sets}
    return g


# ---------------------------------------------------------------- train drafters

def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")


def train(args):
    from dflash_eval import load_drafter, load_target
    items = select_items(tokenizer())[args.variant]
    if args.smoke:
        items = items[:3]
    t, d = load_target(), load_drafter()
    run_train(t, d, items, args, feats)


def run_train(t, d, items, args, feats_fn):
    for p in d.parameters():
        p.requires_grad_(False)
    params = add_lora(d)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = len(items)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(1, i / total))))
    d.train()
    dev = next(d.parameters()).device
    log, t0 = [], time.time()
    blocks = 2 if args.smoke else args.blocks
    for step, it in enumerate(items, 1):
        ids = torch.tensor(it["prompt"] + it["resp"], device=dev)
        n0 = len(it["prompt"])
        ctx, top1, _ = feats_fn(t, ids)
        lo, hi = n0 + 1, len(ids) - B
        starts = random.Random(step).sample(range(lo, hi), min(blocks, hi - lo)) if hi > lo else []
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for s in starts:
            loss = F.cross_entropy(block_logits(t, d, ids, ctx, s), top1[s:s + B - 1]) / len(starts)
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        log.append(tot)
        if step % 25 == 0 or step == total:
            print(f"step {step}/{total}  loss {sum(log[-25:]) / len(log[-25:]):.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
    suf = "_smoke" if args.smoke else ""
    torch.save({"lora": lora_state(d), "loss": log, "n_items": total, "args": vars(args)},
               os.path.join(CKPT, f"mix_lora_{args.variant}{suf}.pt"))
    print("saved", flush=True)


def load_states(suf):
    states = {"base": None}
    for v in VARIANTS:
        states[v] = torch.load(os.path.join(CKPT, f"mix_lora_{v}{suf}.pt"))["lora"]
    return states


# ---------------------------------------------------------------- routers

@torch.no_grad()
def router_data(args):
    from dflash_eval import load_drafter, load_target
    items = select_items(tokenizer())["router"]
    if args.smoke:
        items = [x for k in SPECS for x in [y for y in items if y["dom"] == k][:2]]
    t, d = load_target(), load_drafter()
    add_lora(d)
    d.eval()
    suf = "_smoke" if args.smoke else ""
    data = run_router_data(t, d, load_states(suf), items, feats)
    torch.save(data, os.path.join(DATA, f"mix_router_data{suf}.pt"))
    print("saved", len(data["x"]), "blocks", flush=True)


def run_router_data(t, d, states, items, feats_fn):
    """Per block of the router split: router input (final hidden state before the block) and each specialist's and
    random-split drafter's accepted chain length, scored against the target's top-1."""
    dev = next(d.parameters()).device
    xs, acc, seq, dom = [], {v: [] for v in SPECS + RANDS}, [], []
    t0 = time.time()
    for i, it in enumerate(items):
        ids = torch.tensor(it["prompt"] + it["resp"], device=dev)
        starts = block_starts(len(it["prompt"]), len(ids))
        if not starts:
            continue
        ctx, top1, hfin = feats_fn(t, ids)
        for v in SPECS + RANDS:
            set_lora(d, states[v])
            for s in starts:
                chain = block_logits(t, d, ids, ctx, s).argmax(-1).tolist()
                acc[v].append(accept_chain(chain, top1[s:s + B - 1].tolist(), ids[s + 1:s + B].tolist()))
        for s in starts:
            xs.append(hfin[s - 1].half().cpu())
            seq.append(i)
            dom.append(it["dom"])
        if (i + 1) % 25 == 0:
            print(f"router data {i + 1}/{len(items)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return {"x": torch.stack(xs), "acc": {v: torch.tensor(a, dtype=torch.float) for v, a in acc.items()},
            "seq": torch.tensor(seq), "dom": dom}


def fit_router(x, y, seq, epochs=40, lr=1e-3, seed=0):
    """MSE regression of accepted lengths, AdamW. 10% of router-split sequences are held out to choose the epoch by
    the mean accepted length of the router's picks (never dev). Returns the router and a training log."""
    torch.manual_seed(seed)
    seqs = sorted(set(seq.tolist()))
    random.Random(seed).shuffle(seqs)
    held = set(seqs[:max(1, len(seqs) // 10)])
    hm = torch.tensor([s in held for s in seq.tolist()])
    xt, yt, xh, yh = x[~hm].float(), y[~hm], x[hm].float(), y[hm]
    r = Router(x.shape[1], y.shape[1])
    r.mu.copy_(xt.mean(0))
    r.sd.copy_(xt.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(r.net.parameters(), lr=lr, weight_decay=0.01)
    best, best_state, log = -1.0, None, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        r.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 256):
            j = perm[i:i + 256]
            loss = F.mse_loss(r(xt[j]), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        r.eval()
        with torch.no_grad():
            pick = r(xh).argmax(-1)
        val = float(yh[torch.arange(len(yh)), pick].mean())
        log.append({"epoch": ep, "loss": float(loss), "held_pick_mean": val,
                    "held_oracle": float(yh.max(-1).values.mean()), "held_best_single": float(yh.mean(0).max())})
        if val > best:
            best, best_state = val, {k: v.clone() for k, v in r.state_dict().items()}
    r.load_state_dict(best_state)
    return r, log


def router_train(args):
    suf = "_smoke" if args.smoke else ""
    data = torch.load(os.path.join(DATA, f"mix_router_data{suf}.pt"))
    for g, members in GROUPS.items():
        y = torch.stack([data["acc"][v] for v in members], -1)
        r, log = fit_router(data["x"], y, data["seq"], epochs=2 if args.smoke else 40)
        torch.save({"state": r.state_dict(), "members": members, "log": log, "din": data["x"].shape[1]},
                   os.path.join(CKPT, f"mix_router_{g}{suf}.pt"))
        print(g, "held-out", {k: round(v, 3) for k, v in log[-1].items() if k != "epoch"},
              "best epoch pick", round(max(e["held_pick_mean"] for e in log), 3), flush=True)


def load_routers(suf):
    out = {}
    for g in GROUPS:
        ck = torch.load(os.path.join(CKPT, f"mix_router_{g}{suf}.pt"))
        r = Router(ck["din"], len(ck["members"]))
        r.load_state_dict(ck["state"])
        out[g] = (r.eval(), ck["members"])
    return out


# ---------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(args):
    from dflash_eval import load_drafter, load_target
    t, d = load_target(), load_drafter()
    add_lora(d)
    d.eval()
    suf = "_smoke" if args.smoke else ""
    seqsets = {s: load_items(f"q3_dev_{s}_40") for s in args.sets}
    if args.smoke:
        seqsets = {s: v[:2] for s, v in seqsets.items()}
    res = run_eval(t, d, load_states(suf), load_routers(suf), seqsets, args, feats)
    json.dump(res, open(os.path.join(RES, args.out + suf + ".json"), "w"), indent=1)
    print("wrote", os.path.join(RES, args.out + suf + ".json"))


def run_eval(t, d, states, routers, seqsets, args, feats_fn):
    res = {"args": vars(args), "sets": {}}
    dev = next(d.parameters()).device
    t0 = time.time()
    for s_name, seqs in seqsets.items():
        per_seq = []
        for it in seqs:
            ids = torch.tensor(it["prompt"] + it["resp"], device=dev)
            starts = block_starts(len(it["prompt"]), len(ids))
            if not starts:
                continue
            ctx, top1, hfin = feats_fn(t, ids)
            tops = {s: {} for s in starts}
            for v, st in states.items():
                set_lora(d, st)
                for s in starts:
                    tp = torch.log_softmax(block_logits(t, d, ids, ctx, s), -1).topk(K, -1)
                    tops[s][v] = (tp.values.cpu().tolist(), tp.indices.cpu().tolist())
            x = torch.stack([hfin[s - 1].half().float().cpu() for s in starts])
            picks = {g: [mem[i] for i in r(x).argmax(-1).tolist()] for g, (r, mem) in routers.items()}
            rows = [score_block(tops[s], top1[s:s + B - 1].tolist(), ids[s + 1:s + B].tolist(), s_name,
                                {g: picks[g][i] for g in picks}) for i, s in enumerate(starts)]
            per_seq.append(rows)
        res["sets"][s_name] = summarize(per_seq)
        m = res["sets"][s_name]["mean"]
        show = ["base_text", "base_chain", "generic_chain", "route_chain", "conf_chain", "router_chain", "best_chain",
                "rand_router_chain", "rand_best_chain", "generic_tree64", "router_tree64", "best_tree64", "mix64",
                "router_hit", "conf_hit"]
        print(s_name, {k: round(m[k], 3) for k in show}, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    res["gates"] = gates(res["sets"])
    print("gates", json.dumps(res["gates"]), flush=True)
    return res


# ---------------------------------------------------------------- CPU self-test

def selftest():
    """Random tiny drafter + fake target on CPU: scoring, merging, router fitting, training and eval end to end."""
    from transformers import Qwen3Config
    from huggingface_hub import snapshot_download
    from dflash_model import DFlashDraftModel

    assert accept_chain([1, 2, 3], [1, 2, 3], [1, 2, 3]) == 4
    assert accept_chain([1, 9, 3], [1, 2, 3], [1, 2, 3]) == 2
    assert accept_chain([1, 2, 3], [1, 2, 3], [1, 7, 3]) == 3       # text leaves top-1 at slot 2: stop after it
    assert accept_tree({(1,), (1, 2), (1, 2, 3)}, [1, 2, 3], [1, 2, 3]) == 4
    assert accept_tree({(5,), (1,), (1, 2)}, [1, 2, 3], [1, 2, 3]) == 3
    rng = torch.Generator().manual_seed(0)
    for _ in range(50):
        lps = [torch.log_softmax(torch.randn(15, 50, generator=rng), -1).topk(K, -1) for _ in range(3)]
        lists = [ordered_prefixes(x.values.tolist(), x.indices.tolist(), 64) for x in lps]
        for lst in lists:
            assert all(lst[i][1] >= lst[i + 1][1] - 1e-9 for i in range(len(lst) - 1))
        for b in BUDGETS:
            m = merge(lists, b)
            assert len(m) == b and all(p[:-1] in m for p in m if len(p) > 1), "merge not prefix-closed"
            assert merge([lists[0]] * 3, b) == set(p for p, _ in lists[0][:b])
    # planted block: only math knows the chain, code has it as 2nd choice; router picks are honoured
    lab = list(range(100, 115))
    wrong = ([[-0.1, -2.5, -3.0, -3.5]] * 15, [[7, 8, 1, 2]] * 15)
    tops = {v: wrong for v in ["base", "generic", "chat"] + RANDS}
    tops["math"] = ([[-0.01, -2.5, -3.0, -3.5]] * 15, [[lab[j], 8, 1, 2] for j in range(15)])
    tops["code"] = ([[-0.1, -2.5, -3.0, -3.5]] * 15, [[7, lab[j], 1, 2] for j in range(15)])
    r = score_block(tops, lab, lab, "chat", {"spec": "math", "rand": "rand0"})
    assert r["router_chain"] == 16 and r["router_hit"] == 1 and r["best_chain"] == 16 and r["route_chain"] == 1
    assert r["conf_chain"] == 16 and r["mix16"] == 16 and r["mix64"] == 16 and r["generic_tree64"] == 1
    assert r["code_tree64"] > 1 and r["rand_best_chain"] == 1 and r["mix_ctrl64"] == 1
    r = score_block(tops, lab, lab, "math", {"spec": "chat", "rand": "rand0"})
    assert r["router_chain"] == 1 and r["router_hit"] == 0 and r["route_chain"] == 16
    # router learns a planted rule: drafter 0 wins when feature 0 > 0, drafter 2 otherwise
    x = torch.randn(3000, 64, generator=rng)
    y = torch.stack([3 + 4 * (x[:, 0] > 0).float(), torch.full((3000,), 4.0), 3 + 4 * (x[:, 0] <= 0).float()], -1)
    rt, log = fit_router(x.half(), y, torch.arange(3000) // 10, epochs=10)
    acc_ = float((rt(x).argmax(-1) == torch.where(x[:, 0] > 0, 0, 2)).float().mean())
    assert acc_ > 0.9, acc_
    print("scoring, merge and router checks ok", round(acc_, 3))

    path = snapshot_download("z-lab/Qwen3-8B-DFlash-b16", allow_patterns=["config.json"])
    cfg = Qwen3Config.from_pretrained(path)
    cfg._attn_implementation = "sdpa"
    cfg.num_hidden_layers = 1
    torch.manual_seed(0)
    d = DFlashDraftModel(cfg).float().eval()
    V, H = 300, cfg.hidden_size

    class FakeT(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(max(V, d.mask_token_id + 1), H)
            self.lm_head = nn.Linear(H, V, bias=False)
    t = FakeT()
    for p in t.parameters():
        p.requires_grad_(False)

    def fake_feats(t_, ids):
        g = torch.Generator().manual_seed(int(ids.sum()))
        return torch.randn(len(ids), H * len(CTX_LAYERS), generator=g), ids.roll(-1), torch.randn(len(ids), H, generator=g)

    def item(n0, n1, seed, dom="math"):
        g = torch.Generator().manual_seed(seed)
        return {"prompt": torch.randint(0, V, (n0,), generator=g).tolist(),
                "resp": torch.randint(0, V, (n1,), generator=g).tolist(), "dom": dom}
    args = argparse.Namespace(lr=2e-4, blocks=2, smoke=True, variant="selftest", sets=SPECS, out="mix_selftest")
    d0 = {k: v.clone() for k, v in d.state_dict().items()}
    run_train(t, d, [item(8, 60, i) for i in range(3)], args, fake_feats)
    ck = torch.load(os.path.join(CKPT, "mix_lora_selftest_smoke.pt"))
    os.remove(os.path.join(CKPT, "mix_lora_selftest_smoke.pt"))
    assert any(v.abs().sum() > 0 for k, v in ck["lora"].items() if k.endswith(".B")), "LoRA did not move"
    d.eval()
    set_lora(d, None)
    sd = d.state_dict()
    for k, v in d0.items():
        kk = k.replace(".weight", ".base.weight")
        assert torch.equal(sd[kk] if kk in sd else sd[k], v), k
    ids = torch.tensor(item(8, 60, 99)["prompt"] + item(8, 60, 99)["resp"])
    ctx, _, _ = fake_feats(t, ids)
    with torch.no_grad():
        a = block_logits(t, d, ids, ctx, 10)
    states = {"base": None}
    for i, v in enumerate(VARIANTS):
        g = torch.Generator().manual_seed(i)
        states[v] = {k: torch.randn(p.shape, generator=g) * 0.02 for k, p in ck["lora"].items()}
    set_lora(d, states["math"]); set_lora(d, None)
    with torch.no_grad():
        assert torch.equal(block_logits(t, d, ids, ctx, 10), a), "swapping LoRA back to base changed outputs"
        data = run_router_data(t, d, states, [item(8, 70, 50 + k, SPECS[k % 3]) for k in range(6)], fake_feats)
    assert len(data["x"]) == len(data["acc"]["math"]) == len(data["seq"]) > 0
    routers = {}
    for g, members in GROUPS.items():
        rr, _ = fit_router(data["x"], torch.stack([data["acc"][v] for v in members], -1), data["seq"], epochs=2)
        routers[g] = (rr.eval(), members)
    seqsets = {s: [item(8, 70, 10 * j + k, s) for k in range(2)] for j, s in enumerate(SPECS)}
    with torch.no_grad():
        res = run_eval(t, d, states, routers, seqsets, args, fake_feats)
    for s in SPECS:
        m = res["sets"][s]["mean"]
        for key in ["chain"] + [f"tree{b}" for b in BUDGETS]:
            assert m[f"best_{key}"] >= m[f"router_{key}"] - 1e-9 or key != "chain"
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "router_data", "router_train", "eval", "selftest"])
    ap.add_argument("--variant", choices=VARIANTS, default="generic")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sets", nargs="+", default=SPECS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="mix_drafters")
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    else:
        {"train": train, "router_data": router_data, "router_train": router_train, "eval": evaluate}[a.mode](a)
