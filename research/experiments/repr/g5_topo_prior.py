#!/usr/bin/env python3
"""Step 1b (pre-registered in EXPERIMENT_LOG §82.42.69 "Step 1b Pre-registration"): Explicit topological prior — "subtree budget splitting" model.

Generation process (top-down, breadth-first; condition = anatomy, dataset, total branch count N)
  The virtual root (depth 0) branches into N branches. Implementation sets the budget for the virtual root n_0 = N + 1, so that "the number of remaining descendants D = n − 1" holds uniformly for all nodes
  (Pre-registration writes "Budget of virtual root = N", meaning the total number of its branches = N).
  Budget node n: D = n − 1 = 0 → leaf; otherwise, child count k ~ Cat(π), only take 1..min(D, K_max) (softmax within allowed range);
  When the range is only {1}, k = 1 is determined with probability 1; D offspring are distributed to k child nodes in brother slot order: R_1 = D; the j-th slot (j < k)
  m_j − 1 ~ BetaBinomial(free_j, α_j, β_j), free_j = R_j − (k − j + 1) (remaining − slots yet to be filled, including current slot); R_{j+1} = R_j − m_j;
  Last slot take remainder m_k = R_k; when free_j = 0, set m_j = 1 determined.
  Given N, ordered sibling forest ↔ decision sequence is bijective, so log p(tree | N) = sum of log probabilities of each decision, exact value (not a bound).
  K_max = G1.2 maximum number of branches observed (including virtual roots) in the training set (train portion of split.json).
Condition feature: node [log n / 8, depth / 16, log n_parent / 8, n / n_parent] + anatomy one-hot + dataset one-hot; split event additionally added
  [k / 8, j / 8, (k − j) / 8, log R_j / 8, 1] (five-dimensional child event is 0). Virtual root's n_parent := n_0; root's n_parent = n_0.
Network: an MLP (default 2 × 128, SiLU) → K_max π logit outputs (k = 1..K_max) and (log α, log β) (soft clipping ±7); node events use the former, split events use the latter.
Training (fit): Training set = training set of topological segment G1.2 (split.json's train; excluding sel_ref); event-level mini-batch Adam (cosine learning rate); compute on sel_ref per epoch
  Negative log-likelihood (float64, bit/tree), best.pt, early stop if validation loss does not improve for patience rounds; resume training state last.pt (weights + optimizer + steps + random state).
  Write bits_sel_ref.json at the end using best.pt (per-tree bits, compared with G1.2). τ = 1, no temperature tuning.
Sampling (sample): sel_ref each anatomy each index i: N = G1.2 τ = 1 value N from same-index symbol file (sample step N; skip if error present),
  dataset = hierarchical decomposition of g0_common.strata(an, "sel_ref"), identical to g12_sample.py; each tree independently random flow.
  Output aligned with G1.2 symbol file: <out>/symbols/tau_<an>_tp_<i>.npz (nchild, gpar, N, logp_topo, bits_topo, n_reject = 0);
  Note that logp_topo is in bits (log2 p, negative; logp_topo in G1.2 file is in nat).
Evaluation (eval): g5_topo_stats's stats / desc / one_nna / js_sig / summarise, reference set and standardization same as g5_topo_stats.main;
  Additionally report 11 standardized effect sizes (÷ anatomy train SD, i.e., one_nna SD) and two-sample KS; draw conclusions according to pre-registered criteria.
Read only Train (bank_R12s_B3/Train, split.json, subsets.json), do not read Val / Test. Interpreter nnunet_v4; default CPU (--gpu N for GPU).
Usage:
  python experiments/repr/g5_topo_prior.py fit --out outputs/gen5/topo_prior [--limit-per-anat 20 --max-epochs 3] (latter = mini-batch)
  python experiments/repr/g5_topo_prior.py sample --ckpt outputs/gen5/topo_prior/best.pt --out outputs/gen5/topo_prior/gen_tau
  python experiments/repr/g5_topo_prior.py eval   --sym outputs/gen5/topo_prior/gen_tau/symbols --out outputs/gen5/topo_prior/eval_l1_train.json
"""
import argparse, copy, glob, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g1_common as C1                                                               # noqa: E402

if any(x == "--gpu" or x.startswith("--gpu=") for x in sys.argv):
    GPU = C1.pin_gpu()                                                               # Bind card first, then import torch
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""; GPU = None
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

ROOT = C1.ROOT
BANK = ROOT / "outputs/gen4/bank_R12s_B3/Train"
G12T1 = ROOT / "outputs/repr/g1/g12/arm_noro/gen_tau/t1/symbols"                     # G1.2 Main arm τ = 1 Train phase (sel_ref layer) symbol
G12BITS = ROOT / "outputs/repr/g1/g12/bits_sel_ref.json"
STATS1 = ROOT / "outputs/gen5/topo_stats_train.json"                                 # Save to disk result of step 1 (G1.2 τ = 1 score = threshold adopted)
OUT = ROOT / "outputs/gen5/topo_prior"
LOGA_MAX = 7.0
SEED_SAMPLE = 20261022
MAIN4 = ("airway", "pulmonary", "coronary", "liver")
LN2 = math.log(2)
COLS = ("tree", "typ", "n", "depth", "npar", "ai", "di", "kn", "j", "R", "free", "kallow", "y")


# ------------------------------------------------------------------------------------------------
# Data: Real tree (generation order) → Decision event
# ------------------------------------------------------------------------------------------------
def load_trees(part):
    """split.json's part (train / sel_ref) → [dict(uid, an, ai, ds, nchild, gpar, N)], ordered by AN_ORDER, then by split order."""
    sp = C1.load_split()[part]; out = []
    for ai, an in enumerate(C1.AN_ORDER):
        for u in sp[an]:
            z = np.load(BANK / f"{u}.npz"); assert str(z["anatomy"]) == an
            nc = z["nchild"].astype(np.int64)
            out.append(dict(uid=u, an=an, ai=ai, ds=str(z["ds"]), nchild=nc, gpar=z["gpar"].astype(np.int64), N=len(nc) - 1))
    return out


def first_per_anat(trees, L):
    if not L:
        return trees
    cnt = {}; out = []
    for t in trees:
        if cnt.get(t["an"], 0) < L:
            out.append(t); cnt[t["an"]] = cnt.get(t["an"], 0) + 1
    return out


def tree_struct(nchild):
    """Generated order of child count (position 0 = virtual root) → (gpar, first child position start, depth, subtree size). Subtree size includes itself; virtual root = N + 1."""
    nc = np.asarray(nchild, np.int64); N = len(nc) - 1
    assert N >= 1 and int(nc.sum()) == N, "The sum of offspring must equal the branch count"
    gp = np.zeros(N + 1, np.int64); gp[1:] = np.repeat(np.arange(N + 1), nc)
    start = 1 + np.cumsum(nc) - nc
    depth = np.zeros(N + 1, np.int64); lev = []; lo, hi = 0, 1
    while True:                                                                      # Breadth-first: the child nodes of one layer are exactly the next layer (consecutive positions)
        nlo, nhi = int(start[lo]), int(start[hi - 1] + nc[hi - 1])
        if nhi <= nlo:
            break
        depth[nlo:nhi] = depth[lo] + 1; lev.append((nlo, nhi)); lo, hi = nlo, nhi
    assert lev[-1][1] == N + 1
    size = np.ones(N + 1, np.int64)
    for lo, hi in reversed(lev):
        np.add.at(size, gp[lo:hi], size[lo:hi])
    assert size[0] == N + 1
    return gp, start, depth, size


def tree_events(nchild, ai, di, kmax, tree=0):
    """A tree → event list (int64). typ 0 = child event (node with D ≥ 2; y = k); typ 1 = split event (j < k and free ≥ 1; y = m_j − 1).
    Deterministic decision (D = 1 when k = 1; free = 0 when m_j = 1; last slot) probability is 1, no event generated."""
    nc = np.asarray(nchild, np.int64); N = len(nc) - 1
    gp, start, depth, size = tree_struct(nc)
    D = size - 1; npar = np.empty(N + 1, np.int64); npar[0] = size[0]; npar[1:] = size[gp[1:]]
    p = np.nonzero(D >= 2)[0]; kal = np.minimum(D[p], kmax)
    assert (nc[p] >= 1).all() and (nc[p] <= kal).all(), "Number of offspring exceeds allowed range (K_max insufficient)"
    c = np.arange(1, N + 1); q = gp[c]; j = c - start[q] + 1; k = nc[q]
    Sx = np.zeros(N + 2, np.int64); Sx[2:] = np.cumsum(size[1:])                     # Sx[c] = Σ_{1 ≤ i < c} size[i]
    R = D[q] - (Sx[c] - Sx[start[q]]); free = R - (k - j + 1); y = size[c] - 1
    last = j == k
    assert (size[c][last] == R[last]).all(), "Last cleft ≠ remainder"
    assert (y[(j < k) & (free == 0)] == 0).all()
    s = (j < k) & (free >= 1)
    assert (y[s] >= 0).all() and (y[s] <= free[s]).all()
    npi, ns = len(p), int(s.sum()); ev = {key: np.zeros(npi + ns, np.int64) for key in COLS}
    ev["tree"][:] = tree; ev["typ"][npi:] = 1; ev["ai"][:] = ai; ev["di"][:] = di
    ev["n"][:npi] = size[p]; ev["depth"][:npi] = depth[p]; ev["npar"][:npi] = npar[p]; ev["kallow"][:npi] = kal; ev["y"][:npi] = nc[p]
    qs = q[s]
    ev["n"][npi:] = size[qs]; ev["depth"][npi:] = depth[qs]; ev["npar"][npi:] = npar[qs]; ev["kn"][npi:] = k[s]; ev["j"][npi:] = j[s]
    ev["R"][npi:] = R[s]; ev["free"][npi:] = free[s]; ev["y"][npi:] = y[s]
    return ev


def build_events(trees, kmax, ds_names):
    evs = [tree_events(t["nchild"], t["ai"], ds_names.index(t["ds"]), kmax, i) for i, t in enumerate(trees)]
    return {key: np.concatenate([e[key] for e in evs]) for key in COLS}


# ------------------------------------------------------------------------------------------------
# Model and exact likelihood
# ------------------------------------------------------------------------------------------------
class Prior(nn.Module):
    def __init__(self, n_an, n_ds, kmax, width=128, depth=2):
        super().__init__()
        self.n_an, self.n_ds, self.kmax = n_an, n_ds, kmax; L, d = [], 4 + n_an + n_ds + 5
        for _ in range(depth):
            L += [nn.Linear(d, width), nn.SiLU()]; d = width
        self.body = nn.Sequential(*L); self.head = nn.Linear(d, kmax + 2)

    def forward(self, x):
        h = self.head(self.body(x)); K = self.kmax
        return h[:, :K], LOGA_MAX * torch.tanh(h[:, K] / LOGA_MAX), LOGA_MAX * torch.tanh(h[:, K + 1] / LOGA_MAX)


def featurize(c, n_an, n_ds, dtype):
    f = lambda key: c[key].to(dtype)
    n, npar, sp = f("n"), f("npar"), (c["typ"] == 1).to(dtype)
    kn, j, R = f("kn"), f("j"), f("R").clamp(min=1)
    num = torch.stack([torch.log(n) / 8, f("depth") / 16, torch.log(npar) / 8, n / npar], -1)
    spf = torch.stack([kn / 8, j / 8, (kn - j) / 8, torch.log(R) / 8, torch.ones_like(n)], -1) * sp[:, None]
    return torch.cat([num, F.one_hot(c["ai"], n_an).to(dtype), F.one_hot(c["di"], n_ds).to(dtype), spf], -1)


def lbb(x, f, a, b):
    """log BetaBinomial(x; f, a, b) (float64)."""
    lg = torch.lgamma
    return lg(f + 1) - lg(x + 1) - lg(f - x + 1) + lg(x + a) + lg(f - x + b) - lg(f + a + b) - lg(a) - lg(b) + lg(a + b)


def event_logp(model, c):
    """event_list (torch.long) → log probabilities of each event (nat, float64)."""
    dtype = next(model.parameters()).dtype
    logits, la, lb = model(featurize(c, model.n_an, model.n_ds, dtype))
    pi = c["typ"] == 0; K = model.kmax; one = torch.ones_like(c["y"]); zero = torch.zeros_like(c["y"])
    kal = torch.where(pi, c["kallow"], one); ar = torch.arange(1, K + 1, device=logits.device)
    lsm = torch.log_softmax(logits.double().masked_fill(ar[None] > kal[:, None], float("-inf")), -1)
    lp_pi = lsm.gather(1, (torch.where(pi, c["y"], one) - 1)[:, None])[:, 0]
    lp_bb = lbb(torch.where(pi, zero, c["y"]).double(), torch.where(pi, zero, c["free"]).double(), la.double().exp(), lb.double().exp())
    return torch.where(pi, lp_pi, lp_bb)


def to_t(ev, sl, dev):
    return {k: torch.as_tensor(v[sl], device=dev) for k, v in ev.items() if k != "tree"}


@torch.no_grad()
def tree_bits(model64, ev, n_tree, dev, chunk=200_000):
    """→ each tree −log2 p(tree | anatomy, dataset, N) (float64 forward)."""
    m = len(ev["typ"])
    lp = np.concatenate([event_logp(model64, to_t(ev, slice(s, s + chunk), dev)).cpu().numpy() for s in range(0, m, chunk)]) if m else np.zeros(0)
    return -np.bincount(ev["tree"], weights=lp, minlength=n_tree) / LN2


def make_model(cfg):
    return Prior(cfg["n_an"], cfg["n_ds"], cfg["kmax"], cfg["width"], cfg["depth"])


def load_ckpt(path, dev, double=True):
    ck = torch.load(path, map_location="cpu", weights_only=False); m = make_model(ck["cfg"]); m.load_state_dict(ck["model"])
    m = (m.double() if double else m).to(dev).eval()
    return m, ck


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)


def commit_hash():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------------------------
def cmd_fit(a):
    t_start = time.time(); dev = torch.device("cuda:0" if GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = load_trees("train"); kmax = int(max(int(t["nchild"].max()) for t in full)); ds_names = sorted({t["ds"] for t in full})
    tr = first_per_anat(full, a.limit_per_anat); ref = first_per_anat(load_trees("sel_ref"), a.limit_per_anat)
    assert not {t["uid"] for t in tr} & {t["uid"] for t in ref} and {t["ds"] for t in ref} <= set(ds_names)
    ev_tr = build_events(tr, kmax, ds_names); ev_ref = build_events(ref, kmax, ds_names); n_ev = len(ev_tr["typ"])
    t_data = time.time() - t_start
    print(f"training trees {len(tr)} ({sum(t['N'] for t in tr)} branch, event {n_ev}: child count {int((ev_tr['typ'] == 0).sum())} /split {int((ev_tr['typ'] == 1).sum())}); "
          f"sel_ref {len(ref)} trees (events {len(ev_ref['typ'])}); K_max = {kmax}; dataset {len(ds_names)}; build table {t_data:.1f}s", flush=True)
    cfg = dict(n_an=len(C1.AN_ORDER), n_ds=len(ds_names), kmax=kmax, width=a.width, depth=a.depth, loga_max=LOGA_MAX)
    torch.manual_seed(a.seed); random.seed(a.seed); model = make_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); rng = np.random.default_rng([a.seed, 1])
    spe = math.ceil(n_ev / a.batch); total = a.max_epochs * spe
    st = dict(epoch=0, step=0, best=None, best_epoch=0, bad=0, done=False)
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False); assert ck["cfg"] == cfg
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); st = ck["state"]
        rng.bit_generator.state = ck["rng_np"]; torch.set_rng_state(ck["rng_torch"]); random.setstate(ck["rng_py"])
        print(f"Resuming at {st['epoch']} epochs (step {st['step']})resume", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    if not (out / "config.json").exists() or not a.resume:
        (out / "config.json").write_text(json.dumps(dict(
            section="EXPERIMENT_LOG §82.42.69 Step 1b (subtree budget split topology prior)", cfg=cfg, n_params=npar, ds_names=ds_names, an_order=list(C1.AN_ORDER),
            args={k: str(v) for k, v in vars(a).items()}, n_train_tree=len(tr), n_train_branch=int(sum(t["N"] for t in tr)), n_train_event=n_ev,
            n_train_event_pi=int((ev_tr["typ"] == 0).sum()), n_train_event_split=int((ev_tr["typ"] == 1).sum()), n_ref_tree=len(ref),
            n_ref_event=int(len(ev_ref["typ"])), steps_per_epoch=spe, kmax_rule="G1.2 Maximum number of children (including root) observed in the training set (from split.json’s train)",
            bank=str(BANK), split=str(C1.SPLIT), commit=commit_hash(), cmd=" ".join(sys.argv), device=str(dev), gpu=GPU,
            time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
    fh = open(out / "train_log.jsonl", "a"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start", pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"), n_params=npar, resume_epoch=st["epoch"], device=str(dev))
    Ttr = {k: torch.as_tensor(v, device=dev) for k, v in ev_tr.items() if k != "tree"}
    ia = {an: np.array([i for i, t in enumerate(ref) if t["an"] == an]) for an in C1.AN_ORDER}
    while not st["done"] and st["epoch"] < a.max_epochs:
        model.train(); perm = torch.as_tensor(rng.permutation(n_ev), device=dev); acc = 0.0; t0 = time.time()
        for s in range(0, n_ev, a.batch):
            idx = perm[s:s + a.batch]; c = {k: v[idx] for k, v in Ttr.items()}
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * min(1.0, st["step"] / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = -event_logp(model, c).mean()
            if not torch.isfinite(loss):
                log(kind="stop", step=st["step"], reason="Nonfinite loss"); raise SystemExit("Nonfinite loss")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); st["step"] += 1; acc += float(loss) * len(idx)
        st["epoch"] += 1; t_ep = time.time() - t0
        m64 = copy.deepcopy(model).double().eval(); bits = tree_bits(m64, ev_ref, len(ref), dev); mb = float(bits.mean())
        by = {an: round(float(bits[ia[an]].mean()), 2) for an in C1.AN_ORDER if len(ia[an])}
        if st["best"] is None or mb < st["best"] - 1e-9:
            st.update(best=mb, best_epoch=st["epoch"], bad=0)
            atomic_save(dict(cfg=cfg, model=model.state_dict(), epoch=st["epoch"], step=st["step"], sel_ref_bits_per_tree=mb, ds_names=ds_names,
                             an_order=list(C1.AN_ORDER)), out / "best.pt")
        else:
            st["bad"] += 1
        if st["bad"] >= a.patience:
            st["done"] = True
        atomic_save(dict(cfg=cfg, model=model.state_dict(), opt=opt.state_dict(), state=st, rng_np=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                         rng_py=random.getstate(), ds_names=ds_names, an_order=list(C1.AN_ORDER), args=vars(a)), out / "last.pt")
        log(kind="epoch", epoch=st["epoch"], step=st["step"], lr=lr, train_nat_per_event=acc / n_ev, sel_ref_bits_per_tree=mb, sel_ref_by_anat=by,
            best=st["best"], best_epoch=st["best_epoch"], bad=st["bad"], sec_epoch=round(t_ep, 2), elapsed=round(time.time() - t_start, 1))
        print(f"epochs {st['epoch']:3d} steps {st['step']:6d} lr {lr:.2e} training {acc / n_ev:.4f} nat/event sel_ref {mb:.2f} bit/tree (optimal {st['best']:.2f} @ {st['best_epoch']})"
              f"  {t_ep:.1f}s", flush=True)
    log(kind="stop", reason="early stopping" if st["done"] else "Reach maximum iteration count", epoch=st["epoch"], best_epoch=st["best_epoch"], best=st["best"],
        elapsed=round(time.time() - t_start, 1))
    write_bits(out, ref, ev_ref, dev)
    print(f"End: optimal round {st['best_epoch']}, sel_ref {st['best']:.2f} bit/tree, time used {time.time() - t_start:.0f}s", flush=True)


def write_bits(out, ref, ev_ref, dev):
    """bit-wise exact per-tree bit on sel_ref for best.pt (float64); tree-wise comparison with G1.2 (bits_topo from bits_sel_ref.json)."""
    m64, ck = load_ckpt(out / "best.pt", dev); bits = tree_bits(m64, ev_ref, len(ref), dev)
    rows = {t["uid"]: dict(an=t["an"], ds=t["ds"], nb=t["N"], bits_topo=float(b)) for t, b in zip(ref, bits)}
    g12 = json.loads(G12BITS.read_text())["rows"] if G12BITS.exists() else {}
    agg = lambda v, nb: dict(mean=float(np.mean(v)), median=float(np.median(v)), per_branch=float(np.sum(v) / np.sum(nb)))
    by = {}
    for an in C1.AN_ORDER:
        us = [u for u, r in rows.items() if r["an"] == an]
        if not us:
            continue
        nb = np.array([rows[u]["nb"] for u in us]); tp = np.array([rows[u]["bits_topo"] for u in us]); d = dict(n_tree=len(us), TP=agg(tp, nb))
        if all(u in g12 for u in us):
            assert all(g12[u]["nb"] == rows[u]["nb"] for u in us)
            gg = np.array([g12[u]["bits_topo"] for u in us]); d["G12"] = agg(gg, nb)
            d["paired_TP_minus_G12"] = dict(mean=float(np.mean(tp - gg)), median=float(np.median(tp - gg)), frac_TP_lower=float(np.mean(tp < gg)))
        by[an] = d
    allu = list(rows); tp = np.array([rows[u]["bits_topo"] for u in allu]); nb = np.array([rows[u]["nb"] for u in allu])
    tot = dict(n_tree=len(allu), TP=agg(tp, nb))
    if all(u in g12 for u in allu):
        gg = np.array([g12[u]["bits_topo"] for u in allu]); tot["G12"] = agg(gg, nb)
        tot["paired_TP_minus_G12"] = dict(mean=float(np.mean(tp - gg)), median=float(np.median(tp - gg)), frac_TP_lower=float(np.mean(tp < gg)))
    res = dict(note="sel_ref (holdout in Train, G1.2 topology segment same instance) exact negative log-likelihood per tree, bit/tree. TP (this model) = −log2 p(brother-ordered forest) | anatomy, dataset, N), "
                    "N = number of real branches; distribution normalized over exactly N branches forest given N, exact value. G12 = outputs/repr/g1/g12/bits_sel_ref.json’s bits_topo: "
                    "−log2 p_AR(generated order subsequence count) | anatomy, dataset, N), teacher forcing, N = true branch count; autoregressive model does not enforce Σ child count = N (probability mass may fall on other sizes), "
                    "Checkpoint topo_n_es/best.pt also selects based on sel_ref likelihood. The probability that both are the same object (subsequence of generation order) is identical (anatomy, dataset, N); "
                    "do not include log p(N). likelihood not used for selection (pre-registration). per_branch = total bit ÷ total branch count.",
               ckpt=str(out / "best.pt"), ckpt_sha256=sha256(out / "best.pt"), best_epoch=int(ck["epoch"]), g12_source=str(G12BITS) if g12 else None,
               all=tot, by_anat=by, rows=rows, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "bits_sel_ref.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("sel_ref bit / tree: TP %.2f" % tot["TP"]["mean"] + (", G1.2 %.2f" % tot["G12"]["mean"] if "G12" in tot else ""), flush=True)
    for an, d in by.items():
        print(f"  {an:10s} n={d['n_tree']:3d} TP mean {d['TP']['mean']:.1f} median {d['TP']['median']:.1f} per branch {d['TP']['per_branch']:.4f}"
              + (f" | G1.2 Mean {d['G12']['mean']:.1f} median {d['G12']['median']:.1f} per branch {d['G12']['per_branch']:.4f}"
                 f" | paired difference mean {d['paired_TP_minus_G12']['mean']:+.1f}" if "G12" in d else ""), flush=True)


# ------------------------------------------------------------------------------------------------
# sample
# ------------------------------------------------------------------------------------------------
def bb_sample(free, a, b, u):
    """Inverse CDF sample BetaBinomial(free, a, b) (float64, piecewise flat) → (x, log pmf(x))."""
    from scipy.special import gammaln
    L = free + 1; off = np.cumsum(L) - L; seg = np.repeat(np.arange(len(free)), L); x = np.arange(int(L.sum())) - np.repeat(off, L)
    f, A, B = free[seg].astype(np.float64), a[seg], b[seg]; xf = x.astype(np.float64)
    lp = (gammaln(f + 1) - gammaln(xf + 1) - gammaln(f - xf + 1) + gammaln(xf + A) + gammaln(f - xf + B) - gammaln(f + A + B)
          - gammaln(A) - gammaln(B) + gammaln(A + B))
    cs = np.cumsum(np.exp(lp)); base = np.concatenate([[0.0], cs])[off]; cdf = cs - np.repeat(base, L)
    xs = np.minimum(np.add.reduceat((cdf < u[seg]).astype(np.int64), off), free)
    return xs, lp[off + xs]


@torch.no_grad()
def sample_trees(model, jobs, seed):
    """jobs: [dict(ai, di, N, i)] → (list of nchild, list of gpar, logp (nat)). Batch by level (across trees); uniform count per tree = default_rng([seed, ai, i])
    Pre-draw 2(N + 1) items: the number of child events at position p is denoted by U[p], and the splitting event determining the budget for the child node at position c is denoted by U[N + 1 + c]—independent of batching, reproducible."""
    dev = next(model.parameters()).device; K = model.kmax; T = len(jobs)
    Ns = np.array([j["N"] for j in jobs], np.int64); off = np.concatenate([[0], np.cumsum(Ns + 1)]); uoff = 2 * off
    Uf = np.concatenate([np.random.default_rng([seed, j["ai"], j["i"]]).random(2 * (j["N"] + 1)) for j in jobs])
    AI = np.array([j["ai"] for j in jobs], np.int64); DI = np.array([j["di"] for j in jobs], np.int64)
    ncf = np.zeros(off[-1], np.int64); gpf = np.zeros(off[-1], np.int64); logp = np.zeros(T)
    t = np.arange(T); p = np.zeros(T, np.int64); n = Ns + 1; dep = np.zeros(T, np.int64); npar = Ns + 1; nxt = np.ones(T, np.int64)

    def mlp(r, kn=None, j=None, R=None):
        m = len(r); z = np.zeros(m, np.int64)
        c = dict(typ=np.zeros(m, np.int64) if kn is None else np.ones(m, np.int64), n=n[r], depth=dep[r], npar=npar[r], ai=AI[t[r]], di=DI[t[r]],
                 kn=z if kn is None else kn, j=z if j is None else j, R=z if R is None else R)
        return model(featurize({k: torch.as_tensor(v, device=dev) for k, v in c.items()}, model.n_an, model.n_ds, torch.float64))

    while len(t):
        D = n - 1; k = (D >= 1).astype(np.int64); s = np.nonzero(D >= 2)[0]
        if len(s):                                                                   # child count
            logits, _, _ = mlp(s); kal = np.minimum(D[s], K)
            lg = logits.double().masked_fill(torch.arange(1, K + 1, device=dev)[None] > torch.as_tensor(kal, device=dev)[:, None], float("-inf"))
            lsm = torch.log_softmax(lg, -1).cpu().numpy(); cdf = np.cumsum(np.exp(lsm), 1)
            u = Uf[uoff[t[s]] + p[s]]; kk = np.minimum(1 + (cdf < u[:, None]).sum(1), kal)
            k[s] = kk; np.add.at(logp, t[s], lsm[np.arange(len(s)), kk - 1])
        ncf[off[t] + p] = k
        ck = np.cumsum(k) - k; first = np.r_[True, t[1:] != t[:-1]]; base = np.maximum.accumulate(np.where(first, ck, 0))
        fc = nxt[t] + ck - base; np.add.at(nxt, t, k)                              # Generation position of the first child node
        R = D.copy(); kmx = int(k.max()); M = np.zeros((len(t), max(kmx, 1)), np.int64)
        for j in range(1, kmx):                                                      # Slot j = 1..k − 1 (last slot takes remainder)
            act = k > j; free = R - (k - j + 1)
            M[act & (free == 0), j - 1] = 1
            dr = np.nonzero(act & (free >= 1))[0]
            if len(dr):
                _, la, lb = mlp(dr, k[dr], np.full(len(dr), j, np.int64), R[dr])
                u = Uf[uoff[t[dr]] + Ns[t[dr]] + 1 + fc[dr] + j - 1]
                x, lpx = bb_sample(free[dr], np.exp(la.double().cpu().numpy()), np.exp(lb.double().cpu().numpy()), u)
                M[dr, j - 1] = x + 1; np.add.at(logp, t[dr], lpx)
            R[act] -= M[act, j - 1]
        h = np.nonzero(k >= 1)[0]; M[h, k[h] - 1] = R[h]
        rep = np.repeat(np.arange(len(t)), k); slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
        cm = M[rep, slot]; assert (cm >= 1).all(), "Child node budget < 1"
        ct, cp = t[rep], fc[rep] + slot; gpf[off[ct] + cp] = p[rep]
        t, p, n, dep, npar = ct, cp, cm, dep[rep] + 1, n[rep]
    assert (nxt == Ns + 1).all(), "Position not exactly exhausted"
    return [ncf[off[i]:off[i + 1]].copy() for i in range(T)], [gpf[off[i]:off[i + 1]].copy() for i in range(T)], logp


def cmd_sample(a):
    import g0_common as G
    t_start = time.time(); dev = torch.device("cuda:0" if GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    model, ck = load_ckpt(a.ckpt, dev); ds_names = ck["ds_names"]; sym = Path(a.out) / "symbols"; sym.mkdir(parents=True, exist_ok=True)
    jobs, skipped = [], []
    for ai, an in enumerate(C1.AN_ORDER):
        dl = [d for d, c in G.strata(an, "sel_ref") for _ in range(c)]
        for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
            f = G12T1 / f"tau_{an}_t1_{i:04d}.npz"
            if not f.exists():
                skipped.append(dict(an=an, i=i, why="Missing G1.2 file")); continue
            z = np.load(f)
            if "error" in z.files:
                skipped.append(dict(an=an, i=i, why=str(z["error"]))); continue
            jobs.append(dict(an=an, ai=ai, i=i, ds=ds, di=ds_names.index(ds), N=int(z["N"]), nb_g12=len(z["nchild"]) - 1, src=str(f)))
    print(f"jobs {len(jobs)}, skipped {len(skipped)}", flush=True)
    t0 = time.time(); ncs, gps, logp = sample_trees(model, jobs, a.seed); t_samp = time.time() - t0
    # Verify: Σ child count = N, gpar compliant, recoverable bitstream index; teacher-enforced recompute log probability and sampling cumulative value consistent
    kmax = model.kmax; trees = []
    for jb, nc, gp in zip(jobs, ncs, gps):
        assert len(nc) == jb["N"] + 1 and int(nc.sum()) == jb["N"], f"Σ child count ≠ N: {jb['an']} {jb['i']}"
        assert np.array_equal(gp[1:], np.repeat(np.arange(jb["N"] + 1), nc)) and nc[0] >= 1
        C1.gen_to_stream(nc); trees.append(dict(nchild=nc, ai=jb["ai"], ds=jb["ds"], N=jb["N"]))
    ev = build_events(trees, kmax, ds_names); bits_tf = tree_bits(model, ev, len(trees), dev); bits_s = -logp / LN2
    dmax = float(np.max(np.abs(bits_tf - bits_s))); assert dmax < 1e-6, f"Accumulated sampling and teacher-forcing log probabilities differ: {dmax}"
    for jb, nc, gp, b in zip(jobs, ncs, gps, bits_tf):
        f = sym / f"tau_{jb['an']}_tp_{jb['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, nchild=nc.astype(np.int16), gpar=gp.astype(np.int32), N=np.array(jb["N"]), logp_topo=np.array(-b), bits_topo=np.array(b),
                            logp_unit=np.array("bit"), n_reject=np.array(0), an=np.array(jb["an"]), ds=np.array(jb["ds"]), seed=np.array([a.seed, jb["ai"], jb["i"]]),
                            n_src=np.array(jb["src"]))
        os.replace(tmp, f)
    by = {}
    for an in C1.AN_ORDER:
        js = [x for x, jb in enumerate(jobs) if jb["an"] == an]
        if js:
            by[an] = dict(n=len(js), N_eq_nb_g12=int(sum(jobs[x]["N"] == jobs[x]["nb_g12"] for x in js)), bits_topo_mean=float(np.mean(bits_tf[js])),
                          n_root_median=float(np.median([ncs[x][0] for x in js])))
    meta = dict(section="EXPERIMENT_LOG §82.42.69 Step 1b", ckpt=str(a.ckpt), ckpt_sha256=sha256(a.ckpt), ckpt_epoch=int(ck["epoch"]), seed=a.seed, tau=1.0,
                n_source="G1.2 τ = 1 same-number symbol file’s N (" + str(G12T1) + ")", ds_rule="g0_common.strata(an, ’sel_ref’) expand (= g12_sample.py’s worksheet)",
                n_jobs=len(jobs), skipped=skipped, by_anat=by, max_abs_bits_diff_sample_vs_teacher=dmax, all_sum_nchild_eq_N=True,
                sec_sample=round(t_samp, 2), sec_total=round(time.time() - t_start, 2), cmd=" ".join(sys.argv), commit=commit_hash(),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.out) / "sampler.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("skipped",)}, ensure_ascii=False, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------
# eval: L1 complete (protocol same as g5_topo_stats.main)
# ------------------------------------------------------------------------------------------------
def cmd_eval(a):
    import g0_common as G
    import g5_topo_stats as TS
    import g5_topo_asym as TA
    from scipy.stats import ks_2samp
    t_start = time.time(); sp = C1.load_split()["sel_ref"]; B = TS.BANK / "Train"; res = {}
    arms = {"G12_t1": lambda an: sorted(glob.glob(str(TS.G12 / "t1" / "symbols" / f"tau_{an}_t1_*.npz"))),
            "TP": lambda an: sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz")))}
    def sk(Dg, Dr, _sd=None):
        """Standardized difference = (mean_generated - mean_reference) / std_reference (ddof 0; same as quick check in step 1 of §82.42.69),
        Recalculate G1.2 τ1 airway/lung asymmetry +1.32 / +0.97, root Strahler −0.73 / −0.60; record None when reference standard deviation is 0. ks = two-sample KS statistic."""
        out = {}
        for f, nm in enumerate(TS.DESC):
            s = float(Dr[:, f].std())
            out[nm] = dict(smd=round(float((Dg[:, f].mean() - Dr[:, f].mean()) / s), 3) if s > 0 else None, ks=round(float(ks_2samp(Dg[:, f], Dr[:, f]).statistic), 3))
        return out
    asym = {}
    for an in C1.AN_ORDER:                                                           # Reference set, sampling, and standardization alongside g5_topo_stats.main (results verbatim comparison with step 1 save to disk)
        ok = lambda u: (B / f"{u}.npz").exists(); P = lambda u: np.load(B / f"{u}.npz")["par"]
        real_u = [u for u in sp[an] if ok(u)]
        sel = set(sp[an]); others = [u for u in G.by_anat("Train")[an] if u not in sel and ok(u)]
        rng = np.random.default_rng(20261022); pick = [others[i] for i in rng.choice(len(others), min(len(real_u), len(others)), replace=False)]
        allr = [TS.stats(P(u)) for u in G.by_anat("Train")[an][:2000] if ok(u)]
        Dall = np.array([TS.desc(r) for r in allr]); mu, sd = Dall.mean(0), Dall.std(0) + 1e-9
        pars = dict(real=[P(u) for u in real_u], real2=[P(u) for u in pick])
        for arm, files in arms.items():
            pars[arm] = []
            for f in files(an):
                z = np.load(f)
                if "error" not in z.files:
                    if arm == "TP":
                        assert int(z["nchild"].astype(np.int64).sum()) == int(z["N"]) == len(z["nchild"]) - 1
                    pars[arm].append(z["gpar"][1:] - 1)                              # gpar: parent position in generation order, 0 = virtual root
        S = {arm: [TS.stats(p) for p in v] for arm, v in pars.items()}; real = S["real"]; Dref = np.array([TS.desc(r) for r in real])
        res[an] = dict(real=TS.summarise(real))
        for arm in ("real2", "G12_t1", "TP"):
            g = S[arm]; res[an][arm] = TS.summarise(g)
            if g:
                Dg = np.array([TS.desc(r) for r in g])
                res[an][arm].update(L1_1NNA=TS.one_nna(Dg, Dref, mu, sd), JS_sig2=TS.js_sig(g, real), smd_ks=sk(Dg, Dref, sd))
        # Coordinator append (g5_topo_asym's topo_feats / agg, read-only import): main fork proportion, maximum subtree proportion per generation / by subtree size
        asym[an] = {arm: TA.agg([TA.topo_feats(np.asarray(p, np.int64))[0] for p in v]) for arm, v in pars.items() if v}
    res["_asym"] = dict(source="topo_feats / agg (unmodified)", note=TA.__doc__.split("\n")[1].strip(), by_anat=asym)
    # Verify with step 1 save result (G1.2 τ = 1, exact character-by-character match between true and true)
    s1 = json.loads(STATS1.read_text()); chk = {}
    for an in C1.AN_ORDER:
        for arm, k1 in (("G12_t1", "G12_t1"), ("real2", "real2")):
            chk[f"{an}/{arm}"] = (res[an][arm]["L1_1NNA"] == s1[an][k1]["L1_1NNA"]) and (res[an][arm]["JS_sig2"] == s1[an][k1]["JS_sig2"])
    thr = float(s1["_select"]["score"]["G12_t1"])
    score = {arm: float(np.mean([abs(res[an][arm]["L1_1NNA"]["acc"] - 50) for an in C1.AN_ORDER])) for arm in ("real2", "G12_t1", "TP") if all(res[an][arm] for an in C1.AN_ORDER)}
    n_pass = {arm: int(sum(res[an][arm]["L1_1NNA"]["acc"] <= 60 for an in MAIN4)) for arm in score}
    adopt = bool(n_pass.get("TP", 0) >= 3 and score.get("TP", 1e9) < thr)
    res["_adopt"] = dict(rule="Step 1b: L1-1NNA ≤ 60 for at least three of the four primary anatomies (airway, pulmonary, coronary, hepatic) and mean |L1-1NNA − 50| across seven anatomies < "
                              "G1.2 τ = 1 value (Step 1 save to disk 11.73, log writing 11.7) → adopt as topological layer; otherwise retain G1.2 τ = 1, this model records negative result",
                         threshold_G12_t1=thr, score=score, n_main_pass=n_pass, verdict="ADOPT" if adopt else "NOT ADOPT",
                         check_vs_step1=chk, check_all_equal=all(chk.values()))
    res["_meta"] = dict(sym=str(a.sym), cmd=" ".join(sys.argv), commit=commit_hash(), sec=round(time.time() - t_start, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        note="Reference = Train sel_ref true tree; Standardization of L1-1NNA = mean / std of the anatomy Train first 2000 cases (same as g5_topo_stats.main); smd = (generated mean − reference mean) ÷ reference (sel_ref true) std (ddof 0, same as quick validation from step 1); "
                             "ks = KS statistic between two samples. real2 = trees in Train with sel_ref excluded, same anatomy and same size (real vs. real).")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("Compare save to disk with step 1 (G1.2 τ1, real-to-real) entirely the same: ", all(chk.values()), {k: v for k, v in chk.items() if not v})
    print(f"\n{'anatomy':10s} {'real to real':>18s} {'G1.2 τ1':>18s} {'TP':>18s}   JS(real2/G12/TP)")
    for an in C1.AN_ORDER:
        f = lambda arm: f"{res[an][arm]['L1_1NNA']['acc']:5.1f} [{res[an][arm]['L1_1NNA']['ci95'][0]:4.1f},{res[an][arm]['L1_1NNA']['ci95'][1]:5.1f}]"
        print(f"{an:10s} {f('real2'):>18s} {f('G12_t1'):>18s} {f('TP'):>18s}   {res[an]['real2']['JS_sig2']}/{res[an]['G12_t1']['JS_sig2']}/{res[an]['TP']['JS_sig2']}")
    print("seven anatomies |L1 − 50| mean: ", {k: round(v, 2) for k, v in score.items()}, " anatomy ≤ 60 count: ", n_pass, " threshold <", round(thr, 4))
    print("conclusion: ", res["_adopt"]["verdict"])
    for an in C1.AN_ORDER:
        print(f"\n== {an} Standardized MAD / KS (real vs. real) | G1.2 τ1 | TP)")
        for nm in TS.DESC:
            print(f"  {nm:16s} " + " | ".join((f"{res[an][arm]['smd_ks'][nm]['smd']:+.2f}" if res[an][arm]['smd_ks'][nm]['smd'] is not None else "  —  ") + f" / {res[an][arm]['smd_ks'][nm]['ks']:.2f}" for arm in ("real2", "G12_t1", "TP")))
        for arm in ("real", "real2", "G12_t1", "TP"):
            s = res[an][arm]
            print(f"  {arm:7s} n={s['n']:3d} N={s['N'][1]:.0f}[{s['N'][0]:.0f},{s['N'][2]:.0f}depth={s['max_depth'][1]:.0f}[{s['max_depth'][0]:.0f},{s['max_depth'][2]:.0f}] "
                  f"LeafDepth={s['mean_leaf_depth'][1]:.1f} Root Strahler ={s['root_strahler'][1]:.0f}[{s['root_strahler'][0]:.0f},{s['root_strahler'][2]:.0f}] "
                  f"asymmetric={s['asym_mean'][1]:.3f}[{s['asym_mean'][0]:.3f},{s['asym_mean'][2]:.3f}branching ={s['asym_root'][1]:.2f} number_of_roots={s['n_roots'][1]:.0f} "
                  f"offspring_count% ={s['nch_pct']} Signature type ={s['n_distinct_sig2']} most common={s['top_sig2'][:2]}")
        for arm, s in asym[an].items():
            print(f"  [Asymmetric] {arm:7s} main bifurcation ratio p10/50/90 {s['main_share']}(median position in the current generation {s['main_depth']:.0f})")
            print(f"            per generation {s['bydepth']}")
            print(f"            by subtree size {s['bysize']}")


@torch.no_grad()
def cmd_diag(a):
    """Descriptive diagnosis (read-only best.pt and sample; no training, no sampling, no conclusion modification):
    ① Node count = 1 proportion split into "budget 2 mandatory" (subtree size = 2) and "π select 1" (subtree size ≥ 3): sel_ref vs model sample; also report even-sized subtree proportion.
    Calibration of π for k = 1, 2, 3: mean predicted probability vs observed frequency on true sel_ref subevent (D ≥ 2).
    Discrete dispersion of binary fission: expected "large subtree proportion" (BB exact summation) from model predictions vs. observed for k = 2 fission events in true sel_ref, categorized by depth/size tier."""
    from scipy.special import gammaln
    dev = torch.device("cpu"); torch.set_num_threads(16); model, ck = load_ckpt(a.ckpt, dev); ds_names = ck["ds_names"]; K = model.kmax
    ref = load_trees("sel_ref"); ev = build_events(ref, K, ds_names); an_of = np.array([t["ai"] for t in ref])[ev["tree"]]
    logits, la, lb = model(featurize(to_t(ev, slice(None), dev), model.n_an, model.n_ds, torch.float64))
    pi = ev["typ"] == 0; kal = torch.as_tensor(np.where(pi, ev["kallow"], 1))
    P = torch.softmax(logits.double().masked_fill(torch.arange(1, K + 1)[None] > kal[:, None], float("-inf")), -1).numpy()
    A, Bb = np.exp(la.double().numpy()), np.exp(lb.double().numpy())
    # Binary fission: j = 1, k = 2 → R = D, free = D − 2, m_1 = x + 1; large subtree proportion = max(m_1, D − m_1) / D
    s = np.nonzero((ev["typ"] == 1) & (ev["kn"] == 2))[0]; fr = ev["free"][s]; D = ev["R"][s]
    L = fr + 1; off = np.cumsum(L) - L; seg = np.repeat(np.arange(len(s)), L); x = (np.arange(int(L.sum())) - np.repeat(off, L)).astype(np.float64)
    f, a_, b_ = fr[seg].astype(np.float64), A[s][seg], Bb[s][seg]
    lp = gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + a_) + gammaln(f - x + b_) - gammaln(f + a_ + b_) - gammaln(a_) - gammaln(b_) + gammaln(a_ + b_)
    Dd = D[seg].astype(np.float64); sh = np.maximum(x + 1, Dd - x - 1) / Dd
    e_model = np.add.reduceat(np.exp(lp) * sh, off); m1 = ev["y"][s] + 1; obs = np.maximum(m1, D - m1) / D
    dep = ev["depth"][s]; nn_ = ev["n"][s]; ans = an_of[s]
    dbin = lambda d: "1" if d == 1 else "2" if d == 2 else "3" if d == 3 else "4–6" if d <= 6 else "≥7"
    zbin = lambda n: "4–9" if n < 10 else "10–49" if n < 50 else "50–199" if n < 200 else "≥200"
    out = dict(note=cmd_diag.__doc__, ckpt=str(a.ckpt), by_anat={})
    for ai, an in enumerate(C1.AN_ORDER):
        d = {}
        # ①
        rows = {}
        for arm, trees in (("real", [t["nchild"] for t in ref if t["an"] == an]),
                           ("TP", [np.load(f)["nchild"].astype(np.int64) for f in sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz")))])):
            n1f = n1c = nev = tot = 0
            for nc in trees:
                _, _, _, size = tree_struct(nc); k = nc[1:]; z = size[1:]
                n1f += int(((k == 1) & (z == 2)).sum()); n1c += int(((k == 1) & (z >= 3)).sum()); nev += int((z % 2 == 0).sum()); tot += len(k)
            rows[arm] = dict(n_tree=len(trees), pct_1child_forced_size2=round(100 * n1f / tot, 2), pct_1child_chosen=round(100 * n1c / tot, 2),
                             pct_even_size=round(100 * nev / tot, 2))
        d["one_child"] = rows
        # ②
        m = pi & (an_of == ai)
        d["pi_calib"] = {f"k{k}": dict(model=round(float(P[m, k - 1].mean()), 4), real=round(float((ev["y"][m] == k).mean()), 4)) for k in (1, 2, 3)}
        d["pi_calib"]["n_event"] = int(m.sum())
        # ③
        g = ans == ai
        for name, keyf, keys in (("binary_share_by_depth", dbin, ("1", "2", "3", "4–6", "≥7")), ("binary_share_by_size", zbin, ("4–9", "10–49", "50–199", "≥200"))):
            lab = np.array([keyf(v) for v in (dep if name.endswith("depth") else nn_)[g]]) if g.any() else np.array([])
            d[name] = {k: dict(n=int((lab == k).sum()), obs=round(float(obs[g][lab == k].mean()), 3), model=round(float(e_model[g][lab == k].mean()), 3))
                       for k in keys if (lab == k).sum() >= 5}
        out["by_anat"][an] = d
        print(f"== {an}  Child count 1 (forced / chosen) % real {rows['real']['pct_1child_forced_size2']} / {rows['real']['pct_1child_chosen']}  TP {rows['TP']['pct_1child_forced_size2']} / "
              f"{rows['TP']['pct_1child_chosen']}; even-sized subtree % real {rows['real']['pct_even_size']} TP {rows['TP']['pct_even_size']}")
        print(f"   π calibration (model / measured): " + "  ".join(f"{k} {v['model']}/{v['real']}" for k, v in d["pi_calib"].items() if k != "n_event"))
        print(f"   Binary fission subtree proportion by depth (observed / model expected): " + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_depth"].items()))
        print(f"   Percentage of binary split subtrees by size (measured / model expected): " + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_size"].items()))
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); out["cmd"] = " ".join(sys.argv)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--out", default=str(OUT)); f.add_argument("--limit-per-anat", type=int, default=0)
    f.add_argument("--width", type=int, default=128); f.add_argument("--depth", type=int, default=2); f.add_argument("--batch", type=int, default=8192)
    f.add_argument("--lr", type=float, default=2e-3); f.add_argument("--lr-min", type=float, default=2e-5); f.add_argument("--max-epochs", type=int, default=200)
    f.add_argument("--patience", type=int, default=20); f.add_argument("--seed", type=int, default=0); f.add_argument("--threads", type=int, default=16)
    f.add_argument("--resume", action="store_true"); f.add_argument("--gpu", default=None)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", default=str(OUT / "best.pt")); s.add_argument("--out", default=str(OUT / "gen_tau"))
    s.add_argument("--limit", type=int, default=0, help="Perform anatomy only for the first few indices (small batch)"); s.add_argument("--seed", type=int, default=SEED_SAMPLE)
    s.add_argument("--threads", type=int, default=16); s.add_argument("--gpu", default=None)
    e = sub.add_parser("eval"); e.add_argument("--sym", default=str(OUT / "gen_tau" / "symbols")); e.add_argument("--out", default=str(OUT / "eval_l1_train.json"))
    e.add_argument("--gpu", default=None)
    d = sub.add_parser("diag"); d.add_argument("--ckpt", default=str(OUT / "best.pt")); d.add_argument("--sym", default=str(OUT / "gen_tau" / "symbols"))
    d.add_argument("--out", default=str(OUT / "diag_train.json"))
    a = ap.parse_args()
    {"fit": cmd_fit, "sample": cmd_sample, "eval": cmd_eval, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
