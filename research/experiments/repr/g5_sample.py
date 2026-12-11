#!/usr/bin/env python3
"""G5 采样链（设计稿 experiments/repr/g5_DESIGN.md v1 §1.1；协议 EXPERIMENT_LOG §82.42.70 / outputs/gen5/FREEZE_G5_PROTOCOL.json）。
几何生成器可插拔：D、V 两框架各自在自己的模块里实现同一接口；本文件内置 kind = "g4"（冻结的 G4 去噪器，忽略姿态 = 现任）。

链（chain 模式，§1.1）：
  (解剖 a, 数据集 d)（sel_ref 的分层：g0_common.strata(a, 'sel_ref') 展开，第 i 例 = 第 i 个数据集）
  → 拓扑：冻结的 v3 独立版（outputs/gen5/topo_prior_v3/FREEZE_TOPO_V3.json），用其冻结 CLI 预先抽好的符号文件
          （g5_topo_prior_v3.py sample --variant standalone --seed 20261023 + 1000·s；s = 0 即 §82.42.69 第 1e 步的 s0）
  → 姿态：--pose donor（现任：供体的量化根位姿，同 g4_sample）或 prior（g5_pose_model 的 p(t, o | a, d)，量化到 pose_sym 网格）
  → 多根布局：--layout off（现任：根 token 由生成器自己生成）| multi（n_root ≥ 2 的树）| all（所有树）：g5_rootlayout 生成各根的
          [z(12), log s_b]，作为「已知元素」交给生成器（D 用替换法注入，V 作为第 1 代）
  → 每分支码 x：生成器 gen.sample(...)
  → 解码：g4_sample.decode_case（与重建相同的 B 表面与掩膜链；u 只出 sample 一份）；姿态 = 上面选定的 (o, Fr)：
          把供体表征的 root_pos / root_frame 换成生成的量化位姿（pose_from(pose_sym(·)) 幂等，逐例断言），其余（间距、rdeg、basis）仍取供体。
  sid = tau_<解剖>_t1_<i:04d>（与 g4_eval gen-sel --topo-tau 1 的样本号一致）；diag 另存 root_frame / root_pos / pose_sym / pose_source。
condT 模式（L2 主键，§82.42.70 R2 / R16）：sel_ref 每例真实拓扑 + 本例自己的量化位姿（作为生成器的条件）；根 token 在 --layout 开时由布局层生成，
  否则由生成器生成；每例 M 个样本，第 m 个写到 <out>/m<m>/，sid = condT_<解剖>_<i:04d>；种子见下。
  缺省只出码（--codes-only）：解码锚点（g4_common.build_rr，本例位姿 + 码流补边，同 g4_sample 的 condT）写 diag/<sid>.npz 与 jsonl 行，
  不渲染掩膜——这正是 g5_eval_l2 eval 需要的全部输入。--render 时改走 g4_sample.decode_case（掩膜 + diag）。

种子（FREEZE_G5_PROTOCOL.json protocol.seeds；R2）：
  第 i 例（chain）或第 i 例第 m 个样本（condT）：seed = SEED_BASE[阶段] + 100000·s + 10000·m + i（chain 的 m = 0）；阶段 = tau（s ∈ {0..6} ∪ {100..106}，SEED_BASE 0）
  或 val（s ∈ {200..206}，SEED_BASE 1,000,000）。由 seed 派生的流（与 g4_sample 同 TAG）：
    x_T 噪声 SeedSequence([seed, 解剖序号, 0x6734])；已知元素替换法的固定噪声 [.., 0x6735]；供体 [.., 0x6736]；姿态 [.., 0x6737]；布局 [.., 0x6738]。
  因此 D、V、现任在同一 s 下共用同一分层 / 供体流（g5_decide 的 check_streams 核对 stratum 与 donor）。
  拓扑符号的种子：v3 冻结采样器的基种子 20261023 + 1000·s（每棵树每次尝试 default_rng([基种子, 解剖序号, i, 尝试号])）。

生成器接口（D、V 在自己的模块 experiments/repr/<模块>.py 里实现；--gen <模块名>，模块须提供 load_generator(ckpt, dev, **kw)）：
  gen = load_generator(kind, ckpt, dev)            kind = "g4" 为内置；其余 = 模块名
  gen.codec                                        g4_common.TokCodec（标准化 ↔ 原值；本链用它逆变换）
  gen.kind / gen.uses_pose / gen.info()            名字、是否以姿态为条件、写进 sampler.json 的说明（含检查点 sha256）
  gen.sample(items, seed, knobs) → [np.ndarray (n + 1, D) float64]   标准化 token，G4 生成顺序布局（行 0 = 超根），掩码外（G4.elem_mask）任意；
      items：每棵树一个 dict（见 make_item）：
        sid、an、an_idx（C1.AN_ORDER 下标）、ds、seed（上面的逐例种子）、m、s；
        拓扑：n、nchild (n + 1,)、gpar (n + 1,)、droot (n + 1,)（生成顺序，位置 0 = 超根）、par / order（码流编号父指针与生成→码流映射）；
        pose：dict(t (3,), o (3,), Fr (3, 3)（行 = 轴，病人系 = 局部 @ Fr + o）, sw（_frame0 换轴标志）, pose_sym (5,), source)；
        known：None 或 dict(tok (n + 1, D) 原值, mask (n + 1, D) bool)——已知元素（布局层给的根 token）；生成器须原样保留（替换法 / 作为第 1 代）；
        g：None 或全局向量（A1 / A2 臂；由生成器自己的先验 / SNIS 取时可不填）。
      knobs：dict（λ_abs 不是采样旋钮；η、l 温度等由各框架定义）；seed：运行级种子 s（逐例随机性一律用 item["seed"] 派生，保证与批组成无关）。
  gen.bits(items, toks) → 可选（比特只作上界报告，不进任何选择）。
  本链在逆变换后核对：已知元素与给定值的差 ≤ 半个 Δ 格（否则报错）。

纪律：Val（s ∈ {200..206} 或 --stage val）要求 outputs/gen5/FREEZE_G5_FINAL.json 已存在且登记了本次的生成器 kind 与检查点 sha256
  （以及用到的姿态 / 布局模型 sha256），否则拒绝运行；condT 只在 Train sel_ref 上做（L2 套件只在 sel_ref 上实现，R15）。
  kind = g4 时核对 outputs/gen4/FREEZE_G4.json（检查点 sha256、DDIM 50 步）。不读 Test。

用法（解释器 nnunet_v4）：
  # 现任整链（种子 s = 100；拓扑符号先由 v3 冻结 CLI 抽好）
  python experiments/repr/g5_sample.py chain --gpu 0 --gen g4 --s 100 --topo-dir outputs/gen5/p1/topo/s100 --pose donor --layout off \\
      --out outputs/gen5/p1/chain/s100 [--shard 0 --shards 2]
  # 现任 condT（M = 4，只出码）
  python experiments/repr/g5_sample.py condT --gpu 0 --gen g4 --s 100 --M 4 --out outputs/gen5/p1/condT/s100
  # 只出码的整链（码层姿态 / 布局读数；如「G4 + 姿态层 + 多根布局」参照）：chain ... --codes-only --pose prior --pose-model ... --layout multi --layout-ckpt ...
  # 小批量（每解剖前 --limit 例）
  python experiments/repr/g5_sample.py chain ... --limit 2
"""
import argparse, hashlib, importlib, json, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                                    # 解码进程池里每进程单线程（torch 主进程另设 4 线程）

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_diff as DG                                                                 # noqa: E402（先按 --gpu 绑定设备再 import torch）
import torch                                                                         # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g4_common as G4                                                               # noqa: E402
import g0_common as G                                                                # noqa: E402

ROOT = G4.ROOT
OUT5 = ROOT / "outputs/gen5"
FREEZE_G4 = G4.OUT / "FREEZE_G4.json"
FREEZE_TOPO = OUT5 / "topo_prior_v3" / "FREEZE_TOPO_V3.json"
FREEZE_PROTO = OUT5 / "FREEZE_G5_PROTOCOL.json"
FREEZE_FINAL = Path(os.environ["G5_FREEZE_FINAL"]) if os.environ.get("G5_FREEZE_FINAL") else OUT5 / "FREEZE_G5_FINAL.json"   # §82.42.79：k = 4 版用 FREEZE_G5_FINAL_k4.json（环境变量指定；缺省仍为原文件）                                         # P5 之后、Val 之前写（届时另行规定内容）；Val 采样的放行条件
G4_CKPT = G4.OUT / "diff_R12s_B3" / "ckpt_014000.pt"
TAG_X, TAG_K, TAG_D, TAG_P, TAG_L = 0x6734, 0x6735, 0x6736, 0x6737, 0x6738
TOPO_BASE = 20261023
SEEDS_TAU = set(range(0, 7)) | set(range(100, 107))
SEEDS_VAL = set(range(200, 207))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text())


def stage_of(s):
    if s in SEEDS_TAU:
        return "tau"
    if s in SEEDS_VAL:
        return "val"
    raise SystemExit(f"种子 s = {s} 不在协议的种子集合里（{{0..6}} ∪ {{100..106}} ∪ {{200..206}}）")


def seed_of(stage, s, i, m=0):
    """= FREEZE_G5_PROTOCOL protocol.seeds.rule / m_samples（R2）。"""
    assert 0 <= i < 10000 and 0 <= m < 10
    return int(G.SEED_BASE[stage] + 100000 * s + 10000 * m + i)


def rng_of(seed, ai, tag):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(ai), int(tag)]))


# =================================================================================================
# 生成器
# =================================================================================================
class G4Gen:
    """冻结的 G4 去噪器（B3，14k 步 EMA，DDIM 50，η = 0）：忽略姿态与全局向量。已知元素用 g4_diff.ddim 的替换法（逐元素掩码）。
    无已知元素时与 g4_diff.sample_trees 逐运算相同（同样的按大小分批、同样的 x_T）。"""
    kind = "g4"
    uses_pose = False

    def __init__(self, ckpt=None, dev=None, steps=50, batch_tokens=48_000):
        ckpt = Path(ckpt or G4_CKPT); fz = jload(FREEZE_G4); self.ckpt_sha = sha(ckpt)
        assert self.ckpt_sha == fz["diff"]["sha256"] and steps == fz["ddim_steps"], "G4 检查点或 DDIM 步数与 FREEZE_G4.json 不一致"
        self.model, self.codec, ck = DG.load_model(ckpt, dev); self.sc = DG.DF.Sched(dev); self.ds_names = list(self.model.cfg.datasets)
        self.dev = dev; self.steps = steps; self.tokens = batch_tokens; self.ckpt = str(ckpt); self.step = int(ck["step"])

    def info(self):
        return dict(kind=self.kind, ckpt=self.ckpt, ckpt_sha256=self.ckpt_sha, step=self.step, ddim_steps=self.steps, eta=0.0, uses_pose=False,
                    freeze=str(FREEZE_G4.relative_to(ROOT)), note="现任几何 / 表面（FREEZE_G4）；姿态与全局向量不进模型")

    def _tree(self, it):
        t, par, order = G4.topo_tree(it["nchild"], it["an"], it["ds"], self.ds_names, self.codec.D, uid=it["sid"])
        assert np.array_equal(par, it["par"]) and np.array_equal(order, it["order"]), it["sid"]
        if it.get("known") is not None:
            t["tok"] = np.where(it["known"]["mask"], it["known"]["tok"], 0.0).astype(np.float32)
        return t

    @torch.no_grad()
    def sample(self, items, seed=None, knobs=None):
        D = self.codec.D; trees = [self._tree(it) for it in items]
        noises = [rng_of(it["seed"], it["an_idx"], TAG_X).standard_normal((t["n"] + 1, D)).astype(np.float32) for it, t in zip(items, trees)]
        has_k = [it.get("known") is not None for it in items]
        keps = [rng_of(it["seed"], it["an_idx"], TAG_K).standard_normal((t["n"] + 1, D)).astype(np.float32) if h else None
                for it, t, h in zip(items, trees, has_k)]
        out = [None] * len(trees); order = np.argsort([t["n"] for t in trees], kind="stable"); s = 0      # = g4_diff.sample_trees 的分批
        while s < len(order):
            e = s + 1
            while e < len(order) and (e + 1 - s) * (trees[order[e]]["n"] + 1) <= self.tokens:
                e += 1
            cur = [int(i) for i in order[s:e]]; s = e; ts = [trees[i] for i in cur]
            b = DG.to_dev(G4.collate(ts, self.codec), self.dev); Tm = b["nchild"].shape[1]
            xT = np.zeros((len(cur), Tm, D), np.float32)
            for x, i in enumerate(cur):
                xT[x, :trees[i]["n"] + 1] = noises[i]
            kw = {}
            if any(has_k[i] for i in cur):
                km = np.zeros((len(cur), Tm, D), bool); ke = np.zeros_like(xT)
                for x, i in enumerate(cur):
                    if has_k[i]:
                        km[x, :trees[i]["n"] + 1] = items[i]["known"]["mask"]; ke[x, :trees[i]["n"] + 1] = keps[i]
                kw = dict(known=b["x0"], kmask=torch.as_tensor(km, device=self.dev), keps=torch.as_tensor(ke, device=self.dev))
            x = DG.ddim(self.model, self.sc, b, torch.as_tensor(xT, device=self.dev), self.steps, **kw).cpu().numpy()
            for x_, i in enumerate(cur):
                out[i] = np.asarray(x[x_, :trees[i]["n"] + 1], np.float64)
        return out

    def bits(self, items, toks):
        return None


def load_generator(kind, ckpt, dev, **kw):
    """kind = "g4"（内置）或 experiments/repr 下的模块名（须提供 load_generator(ckpt, dev, **kw)）。"""
    if kind == "g4":
        return G4Gen(ckpt, dev, **kw)
    mod = importlib.import_module(kind)
    gen = mod.load_generator(ckpt, dev, **kw)
    for a in ("codec", "sample", "info"):
        assert hasattr(gen, a), f"生成器 {kind} 缺接口 {a}"
    return gen


# =================================================================================================
# 共用件
# =================================================================================================
def topo_arrays(nchild):
    nchild = np.asarray(nchild, np.int64); par, sidx = C1.gen_to_stream(nchild); g = C1.stream_to_gen(par); assert np.array_equal(g["nchild"], nchild)
    n = len(par); droot = np.zeros(n + 1, bool); droot[1:] = g["gpar"][1:] == 0
    return dict(n=n, nchild=nchild, gpar=g["gpar"].astype(np.int64), droot=droot, par=par, order=g["order"].astype(np.int64))


def pose_of_rep(rep, source):
    import geo_bitstream as GBS
    o, Fr = G4.quant_pose(rep); s = GBS.pose_sym(rep["root_pos"], rep["root_frame"])
    return dict(t=np.asarray(Fr[0], np.float64), o=np.asarray(o, np.float64), Fr=np.asarray(Fr, np.float64), sw=bool(abs(float(Fr[0][2])) > 0.9),
                pose_sym=np.asarray(s, np.int64), source=source)


def rep_with_pose(rep, pose):
    """供体表征换上生成的量化位姿（其余字段不动）；核对 quant_pose 后逐位等于给定位姿。"""
    r = dict(rep); r["root_pos"] = np.asarray(pose["o"], np.float64); r["root_frame"] = np.asarray(pose["Fr"], np.float64)
    o2, F2 = G4.quant_pose(r); assert np.array_equal(o2, pose["o"]) and np.array_equal(F2, pose["Fr"]), "位姿不在 pose_sym 网格上（pose_from∘pose_sym 不幂等）"
    return r


def make_item(sid, an, ds, seed, s, m, topo, pose):
    return dict(sid=sid, an=an, an_idx=C1.AN_ORDER.index(an), ds=ds, seed=int(seed), s=int(s), m=int(m), pose=pose, known=None, g=None, **topo)


def to_stream(gen, it, x_std):
    """标准化 (n + 1, D) → 原值（= g4_diff.sample_trees：codec.inv × elem_mask）→ 码流编号 token (n, D)；核对已知元素。"""
    D = gen.codec.D; em = G4.elem_mask(it["n"], it["droot"], D); raw = gen.codec.inv(np.asarray(x_std, np.float64)) * em
    if it.get("known") is not None:
        km = it["known"]["mask"] & em; err = np.abs(raw - it["known"]["tok"])[km]
        tol = 0.5 * np.broadcast_to(gen.codec.delta, raw.shape)[km]
        assert (err <= tol + 1e-9).all(), f"{it['sid']}：生成器没有保留已知元素（最大差 {err.max():.3g}）"
    return G4.gen_to_stream_tok(raw, it["order"])


def apply_layout(lay, items, mode, seed_tag=TAG_L):
    """布局层给根 token（已知元素）。mode：multi = 只给 n_root ≥ 2 的树；all = 所有树。"""
    if lay is None or mode == "off":
        return
    for it in items:
        nr = int(it["nchild"][0])
        if mode == "multi" and nr < 2:
            continue
        rng = rng_of(it["seed"], it["an_idx"], seed_tag)
        rt = lay.sample_tree(it["nchild"], it["gpar"], it["pose"], it["an"], it["ds"], rng)      # → (n_root, 13) 原值 [z(12), log s_b]，按根的生成位置 1..n_root
        D = it["known_D"]; tok = np.zeros((it["n"] + 1, D)); mask = np.zeros((it["n"] + 1, D), bool)
        tok[1:nr + 1, :G4.ZD + 1] = rt; mask[1:nr + 1, :G4.ZD + 1] = True
        it["known"] = dict(tok=tok, mask=mask); it["layout_bits"] = float(lay.last_bits) if getattr(lay, "last_bits", None) is not None else None


def check_val_gate(stage, gen, pose_model, lay, a=None):
    if stage != "val":
        return None
    if not FREEZE_FINAL.exists():
        raise SystemExit(f"Val 采样要求 {FREEZE_FINAL.relative_to(ROOT)} 已存在（全部冻结之后才能读 Val）：拒绝运行")
    fz = jload(FREEZE_FINAL); inf = gen.info(); hit = [g for g in fz.get("generators", []) if g.get("kind") == inf["kind"] and g.get("ckpt_sha256") == inf.get("ckpt_sha256")]
    if not hit:
        raise SystemExit(f"生成器 {inf['kind']}（{inf.get('ckpt_sha256')}）未在 {FREEZE_FINAL.name} 登记：拒绝运行")
    if a is not None:                                                                 # §82.42.78：登记项里写了的采样旋钮 / 布局 / 姿态 / 渲染清理，须与本次参数逐项一致
        g = hit[0]; mode = getattr(a, "cmd", None)
        chk = [("knobs", dict(a.knobs)), ("layout", a.layout)]
        if mode == "chain":
            chk += [("pose", a.pose)]
            if not a.codes_only:
                chk += [("render_clean6", bool(a.clean6))]
        for k, v in chk:
            if k in g and g[k] != v:
                raise SystemExit(f"{k} = {v!r} 与 FREEZE_G5_FINAL.json 登记的 {g[k]!r} 不一致：拒绝运行")
        if mode == "chain" and not a.codes_only and fz.get("surface_arm", {}).get("arm") and g.get("framework") != "incumbent" and fz["surface_arm"]["arm"] != a.arm:
            raise SystemExit(f"--arm {a.arm} 与 {FREEZE_FINAL.name} 登记的表面层臂 {fz['surface_arm']['arm']} 不一致：拒绝运行")   # §82.42.79
        for k, f in (("module_sha256", None),):
            for path, h in (g.get(k) or {}).items():
                if sha(ROOT / path) != h:
                    raise SystemExit(f"{path} 的 sha256 与 FREEZE_G5_FINAL.json 登记不一致：拒绝运行")
    for nm, obj in (("pose_model", pose_model), ("layout", lay)):
        if obj is not None and fz.get(nm, {}).get("sha256") != obj.sha256:
            raise SystemExit(f"{nm} 的 sha256 与 FREEZE_G5_FINAL.json 不一致：拒绝运行")
    return "frozen"


def load_aux(a, dev):
    pm = lay = None
    if getattr(a, "pose", "donor") == "prior":
        import g5_pose_model as PM
        pm = PM.PoseModel.load(a.pose_model)
    if a.layout != "off":
        import g5_rootlayout as RL
        lay = RL.Layout.load(a.layout_ckpt, dev)
    return pm, lay


def write_meta(a, gen, extra):
    meta = dict(section="G5 采样链（g5_sample.py；设计稿 v1 §1.1，协议 §82.42.70）", script_sha256=sha(__file__), generator=gen.info(),
                args={k: str(v) for k, v in vars(a).items()}, gpu=DG.GPU, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                protocol_freeze_sha256=sha(FREEZE_PROTO) if FREEZE_PROTO.exists() else None, **extra)
    a.out.mkdir(parents=True, exist_ok=True); (a.out / f"sampler_{getattr(a, 'shard', 0):02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


# =================================================================================================
# chain
# =================================================================================================
def topo_items(a, an, stage):
    """→ [(i, ds, topo 或 dict(error))]：冻结 v3 独立版的符号文件（核对采样器的种子与检查点）。"""
    which = "sel_ref" if stage == "tau" else stage
    dl = [d for d, c in G.strata(an, which) for _ in range(c)]
    sym = Path(a.topo_dir) / "symbols"; out = []
    for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
        f = sym / f"tau_{an}_tp_{i:04d}.npz"
        if not f.exists():
            raise SystemExit(f"缺拓扑符号 {f}")
        z = np.load(f)
        if "error" in z.files:
            out.append((i, ds, dict(error=str(z["error"])))); continue
        assert str(z["ds"]) == ds and str(z["an"]) == an and str(z["variant"]) == "standalone", f
        assert int(z["seed"][0]) == TOPO_BASE + 1000 * a.s, f"{f}：拓扑基种子 {int(z['seed'][0])} ≠ 20261023 + 1000·{a.s}"
        tp = topo_arrays(z["nchild"]); tp.update(N=int(z["N"]), n_reject=int(z["n_reject"]), bits_topo=float(z["bits_topo"]), bits_L=float(z["bits_L"]))
        out.append((i, ds, tp))
    return out


def check_topo_dir(a):
    sj = jload(Path(a.topo_dir) / "sampler.json"); fz = jload(FREEZE_TOPO)
    assert sj["variant"] == "standalone" and int(sj["seed"]) == TOPO_BASE + 1000 * a.s, "拓扑目录不是本种子的 v3 独立版"
    assert sj["ckpt_sha256"] == fz["sha256"]["outputs/gen5/topo_prior_v3/best.pt"], "拓扑检查点与 FREEZE_TOPO_V3 不一致"
    for k in ("experiments/repr/g5_topo_prior.py", "experiments/repr/g5_topo_prior_v2.py", "experiments/repr/g5_topo_prior_v3.py"):
        assert sha(ROOT / k) == fz["sha256"][k], f"{k} 与 FREEZE_TOPO_V3 不一致"
    return dict(topo_dir=str(a.topo_dir), topo_seed=int(sj["seed"]), topo_ckpt_sha256=sj["ckpt_sha256"], topo_n_failed=sj.get("n_failed"))


def cmd_chain(a):
    import g4_sample as GS
    stage = stage_of(a.s); assert a.stage in (None, stage), "--stage 与种子不符"
    from multiprocessing import get_context
    pool = get_context("fork").Pool(a.workers) if a.codes_only else None          # CUDA 初始化之前 fork
    dev = torch.device("cpu" if DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    gen = load_generator(a.gen, a.ckpt, dev); pm, lay = load_aux(a, dev); fz = check_val_gate(stage, gen, pm, lay, a)
    if a.pose == "prior" and pm is None:
        raise SystemExit("--pose prior 需要 --pose-model")
    tinfo = check_topo_dir(a)
    if a.codes_only:
        S = GD = None; K = float(torch.load(G4.SHAPE0, map_location="cpu", weights_only=False)["K"])
    else:
        S = GS.Surf(a.arm, dev); GD = GS.Guards(); K = S.K; assert gen.codec.k == S.k, "生成器的 k 与表面层臂不一致"
    write_meta(a, gen, dict(stage=stage, val_gate=fz, mode="chain", codes_only=bool(a.codes_only), topo=tinfo, pose_model=None if pm is None else pm.info(),
                            layout=None if lay is None else lay.info(), surf_arm=a.arm, surf_sha256=None if S is None else S.sha, K=K, u_modes=["sample"]))
    donors_by_ds = G.train_by_ds(); fh = open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8"); t_all = time.monotonic()
    for an in a.anat.split(","):
        ai = C1.AN_ORDER.index(an); t0 = time.monotonic(); items, errs = [], []
        for j, (i, ds, tp) in enumerate(topo_items(a, an, stage)):
            if j % a.shards != a.shard:
                continue
            sid = f"{stage}_{an}_t1_{i:04d}"
            if (a.out / ("diag" if a.codes_only else "u_sample/masks") / f"{sid}.npz").exists():
                continue
            seed = seed_of(stage, a.s, i)
            if "error" in tp:
                errs.append(dict(sid=sid, an=an, error=tp["error"], stratum=ds)); continue
            dl = donors_by_ds[ds]; donor = dl[int(rng_of(seed, ai, TAG_D).integers(len(dl)))]
            rep = G4.load_rep(donor, "os2s2")
            pose = pose_of_rep(rep, "donor") if a.pose == "donor" else pm.sample(an, ds, rng_of(seed, ai, TAG_P))
            it = make_item(sid, an, ds, seed, a.s, 0, tp, pose); it.update(donor=donor, rep=rep, known_D=gen.codec.D); items.append(it)
        for e in errs:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n"); fh.flush()
        if not items:
            continue
        apply_layout(lay, items, a.layout)
        X = []
        for k in range(0, len(items), a.chunk):                                     # 生成器内部自己按 token 预算分批；这里分块只为控制内存
            X += gen.sample(items[k:k + a.chunk], a.s, dict(a.knobs))
        if a.codes_only:
            toks = [to_stream(gen, it, x) for it, x in zip(items, X)]
            rows = pool.map(_codes_job, [(it["sid"], an, None, it["donor"], False, it["par"], tk, str(a.out), K, it["pose"]) for it, tk in zip(items, toks)], chunksize=2)
            for it, row in zip(items, rows):
                row.update(stratum=it["ds"], n_reject=it.get("n_reject", 0), N=it.get("N"), bits_topo=it.get("bits_topo"), geo="sample", u_modes=["sample"],
                           steps=getattr(gen, "steps", None), seed=it["seed"], s=a.s, pose_source=it["pose"]["source"], pose_bits=it["pose"].get("bits"),
                           layout=a.layout, layout_bits=it.get("layout_bits"), generator=gen.kind)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush(); X = []
        for it, x in zip(items, X):
            try:
                tok = to_stream(gen, it, x); base = it["rep"] if a.pose == "donor" else rep_with_pose(it["rep"], it["pose"]); _, sp = G4.grid_of(it["donor"])
                row = GS.decode_case(S, GD, it["sid"], an, it["par"], {"sample": tok}, base, False, sp, None, it["donor"], a.out, a.workers, keep=True, clean=a.clean6)
                dp = a.out / "diag" / f"{it['sid']}.npz"
                if dp.exists():
                    d = dict(np.load(dp)); d.update(root_frame=np.asarray(it["pose"]["Fr"]), root_pos=np.asarray(it["pose"]["o"]), pose_sym=np.asarray(it["pose"]["pose_sym"]),
                                                    pose_source=np.array(it["pose"]["source"])); np.savez_compressed(dp, **d)
            except Exception as e:                                                   # noqa: BLE001（逐例记错，不中断）
                row = dict(sid=it["sid"], an=an, uid=None, donor=it["donor"], error=f"{type(e).__name__}: {e}")
            row.update(stratum=it["ds"], n_reject=it.get("n_reject", 0), N=it.get("N"), bits_topo=it.get("bits_topo"), geo="sample", u_modes=["sample"],
                       steps=getattr(gen, "steps", None), seed=it["seed"], s=a.s, pose_source=it["pose"]["source"], pose_bits=it["pose"].get("bits"),
                       layout=a.layout, layout_bits=it.get("layout_bits"), generator=gen.kind)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
        print(f"[g5_sample chain] s{a.s} {an}：{len(items)} 例（拓扑失败 {len(errs)}），{time.monotonic() - t0:.0f}s", flush=True)
    if pool is not None:
        pool.close(); pool.join()
    print(f"[g5_sample chain] 完成，{time.monotonic() - t_all:.0f}s", flush=True)


# =================================================================================================
# condT
# =================================================================================================
def _codes_job(args):
    """只出码：本例位姿 + 码流补边（= g4_sample 的 condT 解码，real = True），锚点 → diag 与 jsonl 行。"""
    sid, an, uid, base_uid, real, par, tok, out, K, pose = args                    # condT：base_uid = uid、real = True；chain：base_uid = 供体、real = False
    try:
        z, sb, _ = G4.split_tok(tok, par); row = dict(sid=sid, an=an, uid=uid, donor=None if real else base_uid, nb=int(len(par)), n_root=int((np.asarray(par) < 0).sum()), codes_only=True)
        row["finite"] = bool(np.isfinite(tok).all() and np.isfinite(z).all() and np.isfinite(sb).all())
        if not row["finite"]:
            row["error"] = "非有限的 token"; return row
        rep = rep_with_pose(G4.load_rep(base_uid, "os2s2"), pose); rr = G4.build_rr(par, z, sb, an, rep, real); C, R, own, t = G4.anchors(rr, K); row["n_anchor"] = int(len(C))
        if len(C) == 0 or not np.isfinite(C).all() or not np.isfinite(R).all():
            row["empty_reason"] = "无锚点或锚点非有限"; return row
        _, sp = G4.grid_of(base_uid); lo, shape = G4.grid_box(C, R, sp); row.update(grid_lo=lo.tolist(), grid_shape=list(shape), spacing=[float(x) for x in sp])
        assert np.array_equal(rr["root_frame"], pose["Fr"]) and np.array_equal(rr["root_pos"], pose["o"])
        diag = dict(par=np.asarray(par, np.int32), C=C.astype(np.float32), R=R.astype(np.float32), owner=own.astype(np.int32), t=np.asarray(t, np.float32),
                    sb=sb.astype(np.float32), grid_lo=lo, spacing=np.asarray(sp), K=np.array(K), tok_sample=np.asarray(tok, np.float32),
                    root_frame=np.asarray(pose["Fr"]), root_pos=np.asarray(pose["o"]), pose_sym=np.asarray(pose["pose_sym"]), pose_source=np.array(pose["source"]))
        (Path(out) / "diag").mkdir(parents=True, exist_ok=True); tmp = Path(out) / "diag" / f"{sid}.tmp.npz"
        np.savez_compressed(tmp, **diag); os.replace(tmp, Path(out) / "diag" / f"{sid}.npz")
        return row
    except Exception as e:                                                           # noqa: BLE001
        return dict(sid=sid, an=an, uid=uid, error=f"{type(e).__name__}: {e}")


def cmd_condT(a):
    stage = stage_of(a.s)                                                             # §82.42.78 C（预登记）：Val 上也做一次 condT（M = 4），只在 FREEZE_G5_FINAL 之后（门见下）
    from multiprocessing import get_context
    pool = get_context("fork").Pool(a.workers) if not a.render else None         # 先开进程池（CUDA 初始化之前 fork；子进程只做 numpy 解码）
    dev = torch.device("cpu" if DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    a.pose = "own"; gen = load_generator(a.gen, a.ckpt, dev); _, lay = load_aux(a, dev); fz = check_val_gate(stage, gen, None, lay, a)
    K = float(torch.load(G4.SHAPE0, map_location="cpu", weights_only=False)["K"]); S = GD = GS = None
    if a.render:
        import g4_sample as GS
        S = GS.Surf(a.arm, dev); GD = GS.Guards(); K = S.K
    ms = [int(x) for x in a.ms.split(",")] if a.ms else list(range(a.M))
    for m in ms:
        o = a.out / f"m{m}"; o.mkdir(parents=True, exist_ok=True); aa = argparse.Namespace(**{**vars(a), "out": o})
        write_meta(aa, gen, dict(stage=stage, val_gate=fz, mode="condT", m=m, M=a.M, codes_only=not a.render, layout=None if lay is None else lay.info(), K=K,
                                 pose="本例自己的量化位姿（g4_common.quant_pose），作为生成器条件；解码同 g4_sample condT（real = True）"))
    if stage == "val":
        sel = G.by_anat("Val"); bank = G4.OUT / "bank_R12s_B3" / "Val"
    else:
        sel = C1.load_split()["sel_ref"]; bank = G4.OUT / "bank_R12s_B3" / "Train"
    t_all = time.monotonic()
    for an in a.anat.split(","):
        ai = C1.AN_ORDER.index(an); uids = list(sel[an]); uids = uids[:a.limit] if a.limit else uids; t0 = time.monotonic(); base = []
        for i, u in enumerate(uids):
            if i % a.shards != a.shard:
                continue
            bt = G4.GB.load_tree(bank / f"{u}.npz"); tp = topo_arrays(bt["nchild"])
            assert np.array_equal(tp["par"], bt["par"].astype(np.int64)) and np.array_equal(tp["order"], bt["order"].astype(np.int64)), u
            rep = G4.load_rep(u, "os2s2"); base.append((i, u, bt["ds"], tp, pose_of_rep(rep, "own")))
        for m in ms:
            o = a.out / f"m{m}"; items = []
            for i, u, ds, tp, pose in base:
                sid = f"condT_{an}_{i:04d}"
                if (o / "diag" / f"{sid}.npz").exists() and not a.render or a.render and (o / "u_sample" / "masks" / f"{sid}.npz").exists():
                    continue
                it = make_item(sid, an, ds, seed_of(stage, a.s, i, m), a.s, m, tp, pose); it.update(uid=u, known_D=gen.codec.D); items.append(it)
            if not items:
                continue
            apply_layout(lay, items, a.layout)
            X = []
            for k in range(0, len(items), a.chunk):
                X += gen.sample(items[k:k + a.chunk], a.s, dict(a.knobs))
            toks = [to_stream(gen, it, x) for it, x in zip(items, X)]
            if a.render:
                rows = []
                for it, tk in zip(items, toks):
                    try:
                        _, sp = G4.grid_of(it["uid"])
                        r = GS.decode_case(S, GD, it["sid"], an, it["par"], {"sample": tk}, G4.load_rep(it["uid"], "os2s2"), True, sp, it["uid"], None, o, a.workers, clean=a.clean6)
                    except Exception as e:                                           # noqa: BLE001
                        r = dict(sid=it["sid"], an=an, uid=it["uid"], error=f"{type(e).__name__}: {e}")
                    rows.append(r)
            else:
                rows = pool.map(_codes_job, [(it["sid"], an, it["uid"], it["uid"], True, it["par"], tk, str(o), K, it["pose"]) for it, tk in zip(items, toks)], chunksize=2)
            with open(o / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8") as fh:
                for it, r in zip(items, rows):
                    r.update(stratum=it["ds"], geo="sample", u_modes=["sample"], steps=getattr(gen, "steps", None), seed=it["seed"], s=a.s, m=it["m"],
                             pose_source="own", layout=a.layout, layout_bits=it.get("layout_bits"), generator=gen.kind)
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            nerr = sum("error" in r or "empty_reason" in r for r in rows)
            print(f"[g5_sample condT] s{a.s} m{m} {an}：{len(items)} 例（失败 {nerr}），{time.monotonic() - t0:.0f}s", flush=True)
    if pool is not None:
        pool.close(); pool.join()
    print(f"[g5_sample condT] 完成，{time.monotonic() - t_all:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("chain", "condT"):
        s = sub.add_parser(nm)
        s.add_argument("--gpu", required=True); s.add_argument("--gen", default="g4", help="g4（内置）或生成器模块名"); s.add_argument("--ckpt", default=None)
        s.add_argument("--s", type=int, required=True, help="协议种子 s"); s.add_argument("--out", type=Path, required=True)
        s.add_argument("--layout", default="off", choices=["off", "multi", "all"]); s.add_argument("--layout-ckpt", default=None)
        s.add_argument("--knobs", type=json.loads, default={}, help='JSON，如 {"eta": 1}')
        s.add_argument("--anat", default=",".join(C1.AN_ORDER)); s.add_argument("--limit", type=int, default=0, help="每解剖前 N 例（小批量）")
        s.add_argument("--shard", type=int, default=0); s.add_argument("--shards", type=int, default=1); s.add_argument("--chunk", type=int, default=256)
        s.add_argument("--arm", default="R12s_B3"); s.add_argument("--workers", type=int, default=8); s.add_argument("--mem-gb", type=float, default=14.0)
        s.add_argument("--clean6", action="store_true", help="§82.42.78 A：渲染链在 keep_components 之后做 g5_clean.clean6（缺省关；只在渲染掩膜时起作用）")
        if nm == "chain":
            s.add_argument("--topo-dir", type=Path, required=True); s.add_argument("--pose", default="donor", choices=["donor", "prior"])
            s.add_argument("--pose-model", default=None); s.add_argument("--stage", default=None, choices=[None, "tau", "val"])
            s.add_argument("--codes-only", action="store_true", help="只出码（diag + jsonl，不渲染）：供码层姿态 / 布局读数（g5_eval_l2 无条件运行）")
        else:
            s.add_argument("--M", type=int, default=4); s.add_argument("--ms", default="", help="只跑这些 m（逗号分隔）")
            s.add_argument("--render", action="store_true", help="渲染掩膜（缺省只出码）")
    a = ap.parse_args()
    {"chain": cmd_chain, "condT": cmd_condT}[a.cmd](a)


if __name__ == "__main__":
    main()
