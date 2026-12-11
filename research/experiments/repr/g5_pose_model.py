#!/usr/bin/env python3
"""G5 姿态层 p(t, o | a, d)（设计稿 experiments/repr/g5_DESIGN.md v1 §1.2；协议 §82.42.70：模型族 ≤ 2 档、按 sel_ref 负对数似然选）。
只读 Train：拟合只用 G1 训练集（outputs/gen5/pose/Train.npz 的 split = train），选择只用 sel_ref；不读 Val / Test。CPU，numpy / scipy。

对象（与解码所用逐位相同，见 g5_pose_bank）：t = 根弦方向（单位向量，pose_sym 网格上），o = 根位置（mm，1/256 mm 格），每个 (解剖, 数据集) 一组。
数据集决定解剖，所以「每组」= 每个数据集。

两个模型族（每组各自拟合；超参数只在 G1 训练集上定，sel_ref 只用于两族之间的选择与报告）：
  vmf     t ~ von Mises–Fisher 混合（K ∈ {1..4}，EM，κ 用 Banerjee 近似 + 一步牛顿；K 按训练集 BIC 取；每个 K 8 个初值取似然最大）；
          o ~ 三维高斯（训练集最大似然协方差 + 1 mm² · I 的岭）；t 与 o 独立。
  kernel  核混合（「该数据集训练帧的核混合」）：p(t, o) = (1/n) Σ_j vMF(t; t_j, κ) · N(o; o_j, h² I)，j 取该组全部训练帧；
          (κ, h) 在网格 κ ∈ 10^[0, 4.5]（37 点）× h ∈ 10^[0, 2.5]（31 点，mm）上按训练集留一对数似然取最大。t 与 o 通过同一个 j 相关。
比特（每例，精确到网格；R：密度 × 格的测度）：
  t：−log2( f(t) · ΔΩ_k )，ΔΩ_k = (2π / ANG)·(cos θ_lo − cos θ_hi)，[θ_lo, θ_hi] = [θ_k − π/(2(ANG−1)), θ_k + π/(2(ANG−1))] ∩ [0, π]，
     θ_k = k·π/(ANG − 1)，ANG = 2^16（geo_bitstream.pose_sym 的方向网格：θ 格 k、φ 格宽 2π/ANG）；
  o：−log2( f(o) · (1/256)^3 )（pose_sym 的位置格 1/256 mm）；kernel 族按联合密度 f(t, o) 一次算。
  格内密度按格中心取值（格宽约 0.003°、0.004 mm，近似误差远小于 1e-6 bit）。切换标志 sw 是 t 的确定函数，不另计比特。
采样：先在连续空间抽 (t, o)，再量化到 pose_sym 网格（pose_sym → pose_from；取不动点，逐例断言 pose_from∘pose_sym 幂等），
  Fr = _frame0(t_q)；返回的比特按量化后的值算。
姿态读数（采样 vs 真实 sel_ref；描述性）：每组按 sel_ref 的例数 × 20 抽（种子固定），量：t 到该组训练集平均方向的夹角（度）的 W1 / |Δp50| / |Δp90|、
  换轴比例、o 逐轴 W1（mm）；另报「供体位姿」（同组训练帧有放回重抽 = 现任的做法）作参照行。
子命令：fit（两族拟合 + sel_ref NLL + 选择 + 读数 → outputs/gen5/pose_model/）。库用法：PoseModel.load(path).sample(an, ds, rng)。
解释器 nnunet_v4。
"""
import argparse, hashlib, json, math, pickle, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g4_common as G4                                                               # noqa: E402（设好 geo_bitstream / tree_codec 的路径）
import geo_bitstream as GBS                                                          # noqa: E402
from tree_codec import _frame0                                                       # noqa: E402

BANK = ROOT / "outputs/repfix/gen/pose/Train.npz"
OUT = ROOT / "outputs/repfix/gen/pose_model"
LN2 = math.log(2.0)
ANG = GBS.ANG
H_TH = math.pi / (2 * (ANG - 1))
LOG_POS_CELL = -3 * math.log(GBS.POS_SCALE)                                          # log((1/256)^3)
KAPPA_GRID = 10 ** np.linspace(0, 4.5, 37)
H_GRID = 10 ** np.linspace(0, 2.5, 31)
K_MAX, N_INIT, RIDGE = 4, 8, 1.0
N_READ = 20                                                                          # 读数：每个 sel_ref 例抽 20 个
FAMILIES = ("vmf", "kernel")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# 网格测度与量化
# ------------------------------------------------------------------------------------------------
def log_cell_omega(k_theta):
    th = np.asarray(k_theta, np.float64) * math.pi / (ANG - 1); lo = np.clip(th - H_TH, 0, math.pi); hi = np.clip(th + H_TH, 0, math.pi)
    return np.log(2 * math.pi / ANG) + np.log(np.cos(lo) - np.cos(hi))


def quantize(t, o):
    """连续 (t, o) → pose_sym 网格的不动点：(s (5,), o_q, t_q, Fr)。"""
    t = np.asarray(t, np.float64); t = t / np.linalg.norm(t); Fr = _frame0(t)
    s = GBS.pose_sym(np.asarray(o, np.float64), Fr)
    for _ in range(4):
        oq, Fq = GBS.pose_from(s); s2 = GBS.pose_sym(oq, Fq)
        if list(s2) == list(s):
            return np.asarray(s, np.int64), oq, Fq[0].copy(), Fq
        s = s2
    raise RuntimeError("pose_sym 不动点迭代未收敛")


# ------------------------------------------------------------------------------------------------
# vMF
# ------------------------------------------------------------------------------------------------
def vmf_logc(kappa):
    """S² 上 vMF 的对数归一化常数（相对 exp(κ(μ·x − 1))）：log κ − log(2π(1 − e^{−2κ}))。"""
    k = np.asarray(kappa, np.float64)
    return np.log(k) - np.log(2 * math.pi) - np.log(-np.expm1(-2 * k))


def vmf_logpdf(X, mu, kappa):
    """X (n, 3)、mu (K, 3)、kappa (K,) → (n, K)。"""
    return vmf_logc(kappa)[None] + kappa[None] * (X @ mu.T - 1.0)


def vmf_sample(mu, kappa, rng):
    """Wood（1994），S²：w = 1 + log(u + (1 − u)e^{−2κ}) / κ。"""
    u = rng.random(); w = 1.0 + math.log(u + (1 - u) * math.exp(-2 * kappa)) / kappa; w = min(1.0, max(-1.0, w))
    v = rng.standard_normal(3); v -= (v @ mu) * mu; v /= max(np.linalg.norm(v), 1e-12)
    return w * mu + math.sqrt(max(0.0, 1 - w * w)) * v


def kappa_of(rbar):
    """Banerjee 近似 + 一步牛顿（A3(κ) = coth κ − 1/κ）。"""
    r = min(max(rbar, 1e-6), 1 - 1e-9); k = r * (3 - r * r) / (1 - r * r)
    for _ in range(3):
        A = 1 / math.tanh(k) - 1 / k; dA = 1 - A * A - 2 * A / k; k = max(1e-3, k - (A - r) / dA)
    return float(k)


def fit_vmf_mix(X, K, rng, iters=300):
    n = len(X); best = None
    for _ in range(N_INIT):
        mu = X[rng.choice(n, K, replace=False)].copy(); kap = np.full(K, 10.0); w = np.full(K, 1.0 / K); prev = -np.inf
        for _ in range(iters):
            L = np.log(w)[None] + vmf_logpdf(X, mu, kap); ll = np.logaddexp.reduce(L, 1); R = np.exp(L - ll[:, None]); cur = float(ll.sum())
            Nk = R.sum(0) + 1e-12; w = Nk / n; S = R.T @ X; nr = np.linalg.norm(S, axis=1); mu = S / np.maximum(nr, 1e-12)[:, None]
            kap = np.array([kappa_of(nr[k] / Nk[k]) for k in range(K)])
            if cur - prev < 1e-9 * abs(cur):
                break
            prev = cur
        L = np.log(w)[None] + vmf_logpdf(X, mu, kap); ll = float(np.logaddexp.reduce(L, 1).sum())
        if best is None or ll > best[0]:
            best = (ll, w.copy(), mu.copy(), kap.copy())
    return best


def gauss_logpdf(O, m, S):
    d = O - m; Si = np.linalg.inv(S); _, ld = np.linalg.slogdet(S)
    return -0.5 * (np.einsum("ni,ij,nj->n", d, Si, d) + ld + 3 * math.log(2 * math.pi))


# ------------------------------------------------------------------------------------------------
# 两个族
# ------------------------------------------------------------------------------------------------
class VmfFam:
    name = "vmf"

    def __init__(self, T, O, seed):
        rng = np.random.default_rng(seed); n = len(T); fits = []
        for K in range(1, min(K_MAX, max(1, n // 5)) + 1):
            ll, w, mu, kap = fit_vmf_mix(T, K, rng); npar = K * 3 + (K - 1); fits.append((-2 * ll + npar * math.log(n), K, w, mu, kap, ll))
        bic, self.K, self.w, self.mu, self.kap, self.ll_t = min(fits, key=lambda x: x[0]); self.bic = {f[1]: round(f[0], 2) for f in fits}
        self.om = O.mean(0); self.oS = np.cov(O.T, bias=True) + RIDGE * np.eye(3)

    def logpdf(self, T, O):
        lt = np.logaddexp.reduce(np.log(self.w)[None] + vmf_logpdf(T, self.mu, self.kap), 1)
        return lt, gauss_logpdf(O, self.om, self.oS)

    def sample(self, rng):
        k = int(rng.choice(self.K, p=self.w)); return vmf_sample(self.mu[k], self.kap[k], rng), rng.multivariate_normal(self.om, self.oS)

    def params(self):
        return dict(K=int(self.K), bic_by_K=self.bic, w=self.w.round(4).tolist(), kappa=self.kap.round(2).tolist(), mu=self.mu.round(4).tolist(),
                    o_mean=self.om.round(2).tolist(), o_sd=np.sqrt(np.diag(self.oS)).round(2).tolist())


class KernFam:
    name = "kernel"

    def __init__(self, T, O, seed):
        self.T, self.O = T.copy(), O.copy(); n = len(T)
        G = T @ T.T; D2 = ((O[:, None] - O[None]) ** 2).sum(-1); off = ~np.eye(n, dtype=bool); best = None
        for kp in KAPPA_GRID:
            At = vmf_logc(kp) + kp * (G - 1.0)
            for h in H_GRID:
                A = At - 0.5 * D2 / h ** 2 - 1.5 * math.log(2 * math.pi * h * h)
                A = np.where(off, A, -np.inf); loo = float((np.logaddexp.reduce(A, 1) - math.log(n - 1)).sum())
                if best is None or loo > best[0]:
                    best = (loo, kp, h)
        self.loo, self.kappa, self.h = best
        self.edge = dict(kappa_at_edge=bool(self.kappa in (KAPPA_GRID[0], KAPPA_GRID[-1])), h_at_edge=bool(self.h in (H_GRID[0], H_GRID[-1])))

    def logpdf(self, T, O):
        At = vmf_logc(self.kappa) + self.kappa * (T @ self.T.T - 1.0)
        Ao = -0.5 * ((O[:, None] - self.O[None]) ** 2).sum(-1) / self.h ** 2 - 1.5 * math.log(2 * math.pi * self.h ** 2)
        lj = np.logaddexp.reduce(At + Ao, 1) - math.log(len(self.T))
        lt = np.logaddexp.reduce(At, 1) - math.log(len(self.T))
        return lt, lj - lt                                                            # (log f(t), log f(o | t))：和 = 联合

    def sample(self, rng):
        j = int(rng.integers(len(self.T))); return vmf_sample(self.T[j], self.kappa, rng), self.O[j] + self.h * rng.standard_normal(3)

    def params(self):
        return dict(n=int(len(self.T)), kappa=round(float(self.kappa), 2), h_mm=round(float(self.h), 3), loo_ll=round(self.loo, 2), **self.edge)


def bits_of(fam, T, O, sym):
    lt, lo = fam.logpdf(T, O); bt = -(lt + log_cell_omega(sym[:, 3])) / LN2; bo = -(lo + LOG_POS_CELL) / LN2
    return bt, bo


# ------------------------------------------------------------------------------------------------
# 库对象
# ------------------------------------------------------------------------------------------------
class PoseModel:
    def __init__(self, fams, family, meta, sha256=None):
        self.fams = fams; self.family = family; self.meta = meta; self.sha256 = sha256

    @classmethod
    def load(cls, path):
        path = Path(path or OUT / "pose_model.pkl")
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(d["fams"], d["family"], d["meta"], sha(path))

    def info(self):
        return dict(family=self.family, sha256=self.sha256, path=str(OUT / "pose_model.pkl"), section="§82.42.71（g5_pose_model.py）")

    def sample(self, an, ds, rng, family=None):
        fam = self.fams[family or self.family][ds]
        t, o = fam.sample(rng); s, oq, tq, Fr = quantize(t, o); bt, bo = bits_of(fam, tq[None], oq[None], s[None])
        return dict(t=tq, o=oq, Fr=Fr, sw=bool(abs(float(tq[2])) > 0.9), pose_sym=s, source=f"prior:{family or self.family}", bits=float(bt[0] + bo[0]),
                    bits_t=float(bt[0]), bits_o=float(bo[0]))


# ------------------------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------------------------
def readout(T, O, Tref_mean, Ts, Os):
    from scipy.stats import wasserstein_distance as W
    ang = lambda X: np.degrees(np.arccos(np.clip(X @ Tref_mean, -1, 1)))
    a, b = ang(Ts), ang(T); sw = lambda X: float(np.mean(np.abs(X[:, 2]) > 0.9))
    return dict(ang_W1=round(float(W(a, b)), 2), ang_dp50=round(float(abs(np.median(a) - np.median(b))), 2), ang_dp90=round(float(abs(np.percentile(a, 90) - np.percentile(b, 90))), 2),
                ang_p50_gen=round(float(np.median(a)), 2), ang_p50_real=round(float(np.median(b)), 2), switch_gen=round(sw(Ts), 3), switch_real=round(sw(T), 3),
                o_W1_mm=[round(float(W(Os[:, k], O[:, k])), 2) for k in range(3)])


def cmd_fit(a):
    t0 = time.time(); z = np.load(BANK); OUT.mkdir(parents=True, exist_ok=True)
    an, ds, sp, T, O, S = z["anatomy"], z["ds"], z["split"], z["t"].astype(np.float64), z["o"].astype(np.float64), z["pose_sym"].astype(np.int64)
    groups = sorted(set(zip(an.tolist(), ds.tolist())), key=lambda x: (x[0], x[1]))
    fams = {f: {} for f in FAMILIES}; per = {}; nll = {f: dict(t=[], o=[], tot=[]) for f in FAMILIES}; nll_an = {}
    for gi, (A, Dn) in enumerate(groups):
        tr = (ds == Dn) & (sp == "train"); te = (ds == Dn) & (sp == "sel_ref")
        Tt, Ot = T[tr], O[tr]; row = dict(an=A, n_train=int(tr.sum()), n_sel_ref=int(te.sum()))
        for f, Cls in (("vmf", VmfFam), ("kernel", KernFam)):
            fam = Cls(Tt, Ot, seed=[20261022, gi]); fams[f][Dn] = fam
            bt, bo = bits_of(fam, T[te], O[te], S[te]); row[f] = dict(params=fam.params(), sel_ref_bits_t=round(float(bt.mean()), 3), sel_ref_bits_o=round(float(bo.mean()), 3),
                                                                     sel_ref_bits=round(float((bt + bo).mean()), 3))
            nll[f]["t"] += bt.tolist(); nll[f]["o"] += bo.tolist(); nll[f]["tot"] += (bt + bo).tolist()
            acc = nll_an.setdefault(A, {}).setdefault(f, []); acc += (bt + bo).tolist()
        per[Dn] = row
        print(f"{A:10s} {Dn:15s} n {row['n_train']:4d}/{row['n_sel_ref']:3d}  vmf K={row['vmf']['params']['K']} {row['vmf']['sel_ref_bits']:.2f}  "
              f"kernel κ={row['kernel']['params']['kappa']} h={row['kernel']['params']['h_mm']} {row['kernel']['sel_ref_bits']:.2f} bit", flush=True)
    summ = {f: dict(mean_bits=round(float(np.mean(v["tot"])), 3), mean_bits_t=round(float(np.mean(v["t"])), 3), mean_bits_o=round(float(np.mean(v["o"])), 3), n=len(v["tot"]))
            for f, v in nll.items()}
    family = min(FAMILIES, key=lambda f: summ[f]["mean_bits"])
    d = np.array(nll["vmf"]["tot"]) - np.array(nll["kernel"]["tot"])
    from scipy.stats import wilcoxon
    paired = dict(mean_vmf_minus_kernel=round(float(d.mean()), 3), frac_kernel_better=round(float(np.mean(d > 0)), 3), wilcoxon_p=float(wilcoxon(d).pvalue))
    # 读数：每组按 sel_ref 例数抽（种子固定），对照 = 供体位姿（同组训练帧有放回重抽）
    rd = {f: {} for f in FAMILIES + ("donor",)}
    for gi, (A, Dn) in enumerate(groups):
        tr = (ds == Dn) & (sp == "train"); te = (ds == Dn) & (sp == "sel_ref"); n = int(te.sum())
        if n == 0:
            continue
        m = T[tr].mean(0); m /= np.linalg.norm(m)
        for f in FAMILIES:
            rng = np.random.default_rng([20261022, gi, 77]); pm = PoseModel(fams, f, {})
            smp = [pm.sample(A, Dn, rng) for _ in range(n * N_READ)]; rd[f][Dn] = readout(T[te], O[te], m, np.array([x["t"] for x in smp]), np.array([x["o"] for x in smp]))
        rng = np.random.default_rng([20261022, gi, 78]); j = rng.integers(int(tr.sum()), size=n * N_READ)
        rd["donor"][Dn] = readout(T[te], O[te], m, T[tr][j], O[tr][j])
    rd_an = {}
    for f in rd:
        for A in sorted(set(an.tolist())):
            rows = [(per[Dn]["n_sel_ref"], rd[f][Dn]) for Dn in rd[f] if per[Dn]["an"] == A]
            wsum = sum(w for w, _ in rows)
            rd_an.setdefault(A, {})[f] = {k: round(sum(w * r[k] for w, r in rows) / wsum, 2) for k in ("ang_W1", "ang_dp50", "ang_dp90", "switch_gen", "switch_real")}
    meta = dict(section="EXPERIMENT_LOG §82.42.71：G5 姿态层 p(t, o | a, d)（设计稿 v1 §1.2）", bank=str(BANK.relative_to(ROOT)), bank_sha256=sha(BANK),
                script_sha256=sha(__file__), fit_on="G1 训练集（split = train）", select_on="sel_ref", families=FAMILIES,
                rule="两族中 sel_ref 平均比特（t + o）最小者", chosen=family, sel_ref_nll=summ, paired_vmf_minus_kernel=paired,
                sel_ref_nll_by_anat={A: {f: round(float(np.mean(v)), 3) for f, v in x.items()} for A, x in nll_an.items()},
                per_group=per, readout_by_group=rd, readout_by_anat=rd_an, wall_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                note="readout：每组按 sel_ref 例数 × 20 抽；ang = t 到该组训练集平均方向的夹角（度）；donor = 同组训练帧有放回重抽（现任的位姿来源）")
    with open(OUT / "pose_model.pkl", "wb") as fh:
        pickle.dump(dict(fams=fams, family=family, meta=meta), fh, protocol=5)
    meta["pkl_sha256"] = sha(OUT / "pose_model.pkl")
    (OUT / "fit.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(chosen=family, sel_ref_nll=summ, paired=paired, by_anat=meta["sel_ref_nll_by_anat"]), ensure_ascii=False, indent=1))
    for A, x in rd_an.items():
        print(A, json.dumps(x, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True); sub.add_parser("fit")
    a = ap.parse_args(); {"fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    import g5_pose_model as _self                                                    # 以模块身份运行，使 pickle 里的类可被 g5_sample 导入
    _self.main()
