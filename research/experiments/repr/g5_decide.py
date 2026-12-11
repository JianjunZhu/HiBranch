#!/usr/bin/env python3
"""G5 判定脚本（EXPERIMENT_LOG §82.42.70 预登记「G5 评估与判定协议」P0；设计稿 experiments/repr/g5_DESIGN.md §4–§5）。
只读 Train（sel_ref、G1 训练集、Train 全部）；不读 Val / Test。本脚本不训练、不采样、不渲染。解释器：baselines（与 g4_eval gen-sel 同；scipy 版本写进输出）。

子命令
  ref-prep   参照侧的一次性量 → outputs/gen5/decide/ref_prep.json：
             · R1′(sel_ref) 的 S6（= G1 render_select/gen_real_selref 的 cap 渲染，即 sel_ref 真实几何码经同一渲染器；tau_cc = 0，同 g4_eval gen-sel）；
             · sel_ref 每例到该解剖全部 Train（排除自身）与到 G1 训练集的最近邻 CD（mm、去质心；= g1_eval.dist_to_train）；
             · τ_copy（每解剖）= G0 R1 块（Train 病例：真实 vs R1 重建）往返 CD 的 p95，按 gen_eval.cmd_metrics 同式在 Train 上重算（不读任何 Val 文件）。
  s9         一个生成目录的一个模式（如 u_sample）→ 每个样本到全部 Train / G1 训练集的最近邻 CD（无效样本记 NaN）、复制率 → --out JSON。
             生成样本须已测量（g4_eval measure）；有未测的样本则拒绝（同 g1_eval.Ctx.assert_complete）。
  decide     读清单（manifest JSON，格式见 MANIFEST_DOC）→ 姿态 / 布局层 NLL 选择、P3 框架内选择、P4 资格守门、P5 D 对 V、P5b 对现任
             → --out 目录下 decision.json / decision.md。--stage val：P6（Val 只读一次），不选择、不守门，只报整链比较（R15）。

判定口径（逐条对应 §82.42.70；未写明处的取法见 RESOLUTIONS，同样写进冻结文件）：
  L2 主键   condT 每例 M 个样本的能量分数（g5_eval_l2 eval 的 per_case.ES，mm）；4 个主解剖（airway、pulmonary、coronary、liver）按例数加权
            = 这 4 个解剖全部病例的 ES 简单平均；技能分 = 1 − ES / ES_现任（同一组病例）；配对 Wilcoxon（按例，4 个主解剖合并，双侧 α = 0.05）。
  整链主键  每个种子一个值：4 个主解剖 |P1a − 50| 的等权平均（P1a 取 g4_eval gen-sel 的 <解剖>.json[<集合>].P1a.acc）。
  小解剖守门 cerebral、aorta、mesenteric 各自 |P1a − 50|：种子均值 − 现任种子均值 ≤ 2 × 合并种子标准差（合并 SD = √(((n1−1)s1² + (n2−1)s2²)/(n1+n2−2))）。
  1-SE      每个配置 ≥ 2 个种子，每种子一个 L2 主键；最优 = 均值最小；候选 = 均值 ≤ 最优均值 + 最优的种子标准误；候选中取「非简单档个数」最少者，
            并列取均值小者（简单档：λ_abs = 0、η = 0、温度 1）。
  D 对 V    7 对 7 双侧 Mann–Whitney U（精确），U = min(U1, U2) ≤ 8 为显著；Cliff δ = P(D > V) − P(D < V)（主键越小越好，δ < 0 偏向 D）；
            均值差（D − V）的种子自助 95% 区间（各臂种子有放回重抽，B = 10000，种子 20261022）；L2 门：胜者在 L2 上不得显著更差。
  现任对照  胜者（或按 L2 点估计取的主框架）对现任：整链 U ≤ 8 且均值更小、L2 配对 Wilcoxon p < 0.05 且 ES 更小、小解剖守门全过 → G5 优于现任；
            否则 G5 记负结果（生成保留 G4，换 v3 拓扑）。
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
OUT = ROOT / "outputs/gen5/decide"
REF_PREP = OUT / "ref_prep.json"
OUT1 = ROOT / "outputs/repr/g1"
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")
SMALL_AN = ("cerebral", "aorta", "mesenteric")
ALPHA = 0.05
U_CRIT_7v7 = 8
BOOT_B, BOOT_SEED = 10000, 20261022
M_PREREG = 4
SEEDS_SELECT = tuple(range(0, 7)); SEEDS_FINAL = tuple(range(100, 107)); SEEDS_VAL = tuple(range(200, 207))
SIMPLE = dict(lambda_abs=0, eta=0, l_temp=1.0)
GLOBAL_L2 = ("ES", "nna_centred", "nna_rigid", "cross_W1", "sibling_absdiff", "split_geo_vol_W1")

PROTOCOL = dict(
    source="EXPERIMENT_LOG §82.42.70（预登记，2026-10-22 13:5x）；设计稿 experiments/repr/g5_DESIGN.md v1 §4–§5",
    seeds=dict(select=list(SEEDS_SELECT), final=list(SEEDS_FINAL), val=list(SEEDS_VAL),
               rule="第 i 例的种子 = SEED_BASE + 100000·s + i；D、V、现任共用同一供体 / 分层流",
               seed_base="g0_common.SEED_BASE[阶段]：Train（选择与判定，s ∈ {0..6} ∪ {100..106}）用 'tau' = 0；Val（s ∈ {200..206}）用 'val' = 1,000,000",
               m_samples="condT 每例 M = 4 个样本：第 m 个（m = 0..3）的种子 = SEED_BASE + 100000·s + 10000·m + i（i < 10000；m = 0 即原规则）"),
    knob_layer_table={
        "L1": "无旋钮（拓扑层 = 冻结的 v3 独立版，τ = 1）",
        "pose_layout": "p(t, o | a, d) 与多根布局模型按 sel_ref 负对数似然选（模型族各 ≤ 2 档）",
        "L2": "λ_abs ∈ {0, 1}；采样旋钮各 1 个、2 档（D：η ∈ {0, 1}；V：l 温度 ∈ {1, 0.85}）；按 L2 主键选，≥ 2 个种子，1-SE 规则偏向简单档（λ_abs = 0、η = 0、温度 1）",
        "global_arm": "A0 / A1 / A2 按设计稿 §1.5 的保留规则（≥ 7 个种子）",
        "fixed": "表外一律固定（拓扑 τ = 1、g 温度 = 1）"},
    L2_key=f"condT（各例真实拓扑与自身位姿；A2 的 g 由自归一化重要性采样从 p(g | N, T, a, d) 取，K = 256）下每例 M = {M_PREREG} 个样本的能量分数，"
           "按 4 个主解剖的例数加权平均，对现任的技能分 1 − ES/ES_现任；配对 Wilcoxon（按例）",
    chain_key="4 个主解剖平均 |P1a − 50|（每个种子一个值）；脑、主动脉、肠系膜作守门（种子均值不得比现任差 2 个合并种子标准差以上）",
    gates=dict(S6="有效率 S6(+V6) ≥ 0.8 × R1′(sel_ref)", J4="复制率 ≤ 10 %（到全部 Train，τ_copy）且最近邻比（生成→G1 训练集中位 ÷ sel_ref→G1 训练集中位）≥ 0.5",
               data_copy="生成→G1 训练集最近邻 CD 不小于 sel_ref→G1 训练集：单侧 Mann–Whitney（备择：生成更小）不显著（α = 0.05）",
               g_space="A2 的 g 空间最近邻比 ≥ 0.8", maturity_V="V：不含自由比特的 ELBO 有限且下降、主动单元 ≥ 50 %（另 A2 的 g 探针）",
               g_intervention="D / A2 的 g 干预响应", immature="因不成熟而不合格记 INCOMPLETE，不算对方赢"),
    thresholds=dict(S6_ratio=0.8, copy_rate_max=10.0, nn_ratio_min=0.5, g_nn_ratio_min=0.8, active_units_min=0.5, alpha=ALPHA,
                    mw_7v7_U_crit=U_CRIT_7v7, small_guard_k_pooled_sd=2.0, one_se=1.0, min_seeds_select=2, min_seeds_global=7, n_seeds_final=7,
                    M=M_PREREG, boot_B=BOOT_B, boot_seed=BOOT_SEED),
    D_vs_V="两框架各自冻结的最佳配置，在 7 个全新种子上算整链主键；双侧 Mann–Whitney U（7 对 7，U ≤ 8 显著），报 Cliff δ、均值差的种子区间；"
           "L2 主键配对 Wilcoxon 作门（胜者不得在 L2 上显著更差）。不显著 → 记「无显著差别」，主框架按 L2 主键的点估计取（并注明 NOT VERIFIED）",
    incumbent="现任 = G4 冻结几何 / 表面（B3、14k、DDIM 50）+ 冻结 v3 拓扑 + 供体位姿；同一协议下 7 个种子（兼作噪声标定）。G5 胜者须在整链主键与 L2 主键上都显著优于现任，"
              "否则 G5 记负结果，生成保留 G4（换 v3 拓扑）",
    val="冻结全部后读一次；D、V、现任同用 7 个种子（s ∈ {200..206}）、同一脚本；证据等级 5，注明「Val 已被适应性复用（第 9 次生成读）」；Val 不改变选择，反转如实报告。Test 何时读由用户决定",
    bits="只报上界，不进任何选择或判定")

RESOLUTIONS = [
    "R1 L2 主键的「例数加权」= 4 个主解剖全部病例 ES（mm，非 ES/尺度）的简单平均；ES/尺度只作次读数。",
    "R2 种子与 M 的关系：一个「种子」s 是一次 condT 运行，内含每例 M = 4 个样本（第 m 个的种子 = SEED_BASE + 100000·s + 10000·m + i）；"
    "1-SE 的标准误 = 各种子 L2 主键的样本标准差 / √种子数。SEED_BASE 取 g0_common.SEED_BASE：Train 阶段 'tau' = 0，Val 'val' = 1,000,000。",
    "R3 某例 M 个样本部分失败时，ES 用成功的样本算（g5_eval_l2 原样）；全部失败的例不进 ES。配对比较取两臂都有 ES 的病例交集，丢弃数逐臂报告；"
    "失败率由 S6 守门管。M < 4 的病例数记为协议偏离（干跑 M = 1 时必然出现）。",
    "R4 多个 L2 种子时，配对 Wilcoxon 的每例值 = 该例在各种子上 ES 的平均；4 个主解剖的病例合并成一次检验。",
    "R5 守门对 4 个主解剖逐个判，任一主解剖不过即该守门不过；小解剖只描述。多种子时：S6 取种子均值；复制率取种子均值；最近邻中位取合并样本；"
    "数据复制检验逐种子做单侧 Mann–Whitney，种子间 p 的中位 < 0.05（即过半种子显著）记为不过。",
    "R6 R1′(sel_ref) = G1 的 render_select/gen_real_selref（sel_ref 真实几何码，cap 渲染器）；S6 用 tau_cc = 0（同 g4_eval gen-sel）。"
    "它不是 G4 / G5 的渲染链（G4 链没有 sel_ref 的真实码渲染），这一点在输出里注明。",
    "R7 τ_copy 按 G0 原定义（R1 块往返 CD 的 p95）在 Train 病例上重算；这些病例全部属于 Train（R1 块的 uid 全在 Train）。",
    "R8 g 干预响应、g 探针的阈值预登记里没有给出：本脚本只读取输入 JSON 的布尔结论（g_intervention_ok / g_probe_ok），该判据须在读之前另行预登记；"
    "要求该守门的臂（D 的 A2 臂：g 干预；V 的 A2 臂：g 探针；所有 A2 臂：g 空间比；所有 V 臂：成熟度）缺输入时记 MISSING（不合格、按 INCOMPLETE 处理），"
    "不要求的臂记「不适用」。「ELBO 下降」= 全部有限且最后一个值 < 第一个值（序列为不含自由比特的负 ELBO 或 ELBO 损失，越小越好）。",
    "R9 P3 → P4 按设计稿顺序：先在框架内按 L2 选出冻结配置，再对它做资格守门；选出的配置不合格时不回头改选，该框架记不合格（成熟度原因记 INCOMPLETE）。",
    "R10 全局臂保留规则（§1.5）里「全局 L2 指标」取 g5_eval_l2 的 6 项树级量：ES 均值、|L2-1NNA 去质心 − 50|、|L2-1NNA 刚性 − 50|、穿插 W1、兄弟同侧 |Δ|、"
    "主分叉外框体积占比 W1（均越小越好）；「超出噪声带」= 按种子配对的 Wilcoxon 双侧 p < 0.05 且配对差中位方向更好；"
    "「不变差」= 逐分支 W1/IQR 均值在任何主解剖上都没有显著变差（同一检验），L1 因拓扑共用而不适用，复制率在选择阶段（condT）不适用、由 P4 的 J4 查。"
    "A1、A2 都保留时按 1-SE 在两者间取（A1 视为更简单）。",
    "R11 D 对 V 显著但胜者在 L2 上显著更差 → 记「冲突，无胜者」，主框架按 L2 点估计取并注明 NOT VERIFIED（与不显著同一处理）。"
    "一方因成熟度不合格 → 结论 INCOMPLETE，不判对方赢；一方因其他守门不合格 → 另一方因资格成为主框架（不是显著胜出）。",
    "R12 小解剖守门只在对现任时用（P5b）；D 对 V 时只描述。现任本身不过守门（它是参照），其 S6 / J4 只描述。",
    "R13 均值差的种子区间 = 各臂种子有放回重抽（B = 10000、种子 20261022）的百分位 95% 区间；Cliff δ = P(A > B) − P(A < B)。",
    "R15 Val 阶段（--stage val）：种子 s ∈ {200..206}；不做 P3 / P4（冻结配置与 Train 阶段守门结论由清单 frozen / train_gate_status 给出）；整链主键用 g4_eval gen-val 式输出"
    "（参照 = Val，同样的 <解剖>.json[<集合>].P1a.acc）；L2 套件只在 Train sel_ref 上实现，Val 阶段 L2 不适用；结论只报告，不改变选择。",
    "R16 condT 的 M = 4 个样本以 4 个生成目录（每个 m 一个，按 m 顺序）传给 g5_eval_l2 eval --gen-dir；所有臂（含现任）同一种传法。"
    "原因：多目录时点云抽样种子取「sid@目录序号」，与单目录不同，L2-1NNA 会有抽样级差异（ES 不受影响，逐位相同）。",
    "R14 Mann–Whitney 用 scipy.stats.mannwhitneyu(method='exact', alternative='two-sided')，U = min(U1, n1·n2 − U1)；7 对 7 时以 U ≤ 8 判显著"
    "（等价于精确双侧 p ≤ 0.038）；种子数不是 7 对 7 时（只在干跑出现）改用精确 p < 0.05 并注明。",
]

MANIFEST_DOC = """清单（JSON）：
{ "label": str, "synthetic": bool, "incumbent": "<配置名>",
  "configs": { "<配置名>": {
      "framework": "D" | "V" | "incumbent" | "standin",
      "global_arm": "A0" | "A1" | "A2",
      "knobs": {"lambda_abs": 0|1, "eta": 0|1 (D), "l_temp": 1|0.85 (V)},
      "select": { "<s>": {"l2": "<g5_eval_l2 eval 的 JSON>"} , ... },            # 选择种子 s ∈ {0..6}
      "final":  { "<s>": {"chain": "<gen-sel 输出目录>", "chain_set": "g4_sample", "gen_dir": "<生成目录，可选，用于核对分层流>",
                          "s9": "<g5_decide s9 的 JSON>", "l2": "<g5_eval_l2 JSON，可选>"} , ... },   # 判定种子 s ∈ {100..106}
      "extra": {"g_nn_ratio": float, "elbo_nofb": [..], "active_units_frac": float, "g_probe_ok": bool, "g_intervention_ok": bool} } },
  "pose_layout_nll": {"pose": {"<模型>": sel_ref NLL, ...}, "layout": {...}},          # 可选；各 ≤ 2 档，取最小
  "frozen": {"D": "<配置名>", "V": "<配置名>"}, "train_gate_status": {"D": "ELIGIBLE", ...}, "main_framework": "D" | "V" }
                                                                        # 后三项只在 --stage val 时用（判定种子换成 s ∈ {200..206}）"""


# =================================================================================================
# 通用
# =================================================================================================
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jdump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_js), encoding="utf-8"); tmp.replace(p)


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def fin(x):
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def r_(x, d=4):
    return None if not fin(x) else round(float(x), d)


def scipy_ver():
    import scipy
    return scipy.__version__


# =================================================================================================
# ref-prep / s9（baselines 解释器；用 g1_eval 的测量索引与 dist_to_train）
# =================================================================================================
def _ctx():
    import g1_eval as V
    import gen_eval as E
    import g0_common as G
    return V, E, G


def nn_rows(V, c, keys, an, workers):
    """→ (d_all, d_g1)：每个条目到该解剖全部 Train（排除自身）/ 只到 G1 训练集的最近邻 CD；无效条目 NaN。同 g12_eval.s9_of。"""
    import g0_common as G
    tr_all = G.by_anat("Train")[an]; g1tr = set(jload(OUT1 / "split.json")["train"][an]); col_g1 = np.array([u in g1tr for u in tr_all])
    Dt = V.dist_to_train(c, keys, tr_all, workers)
    with np.errstate(all="ignore"):
        d_all = np.where(np.isnan(Dt).all(1), np.nan, np.nanmin(np.where(np.isnan(Dt), np.inf, Dt), 1))
        d_g1 = np.where(np.isnan(Dt).all(1), np.nan, np.nanmin(np.where(np.isnan(Dt[:, col_g1]), np.inf, Dt[:, col_g1]), 1))
    return d_all, d_g1, int(len(tr_all)), int(col_g1.sum())


def s9_summary(d_all, d_g1, tcopy):
    d_all, d_g1 = np.asarray(d_all, float), np.asarray(d_g1, float); fa, fg = d_all[np.isfinite(d_all)], d_g1[np.isfinite(d_g1)]
    return dict(copy_rate=float(100 * np.mean(np.where(np.isfinite(d_all), d_all <= tcopy, False))) if len(d_all) else float("nan"),
                n=int(len(d_all)), n_measured=int(len(fa)), nn_g1train_median=float(np.median(fg)) if len(fg) else float("nan"),
                nn_g1train_q=[float(q) for q in np.percentile(fg, [5, 25, 50, 75, 95])] if len(fg) else None)


def cmd_ref_prep(a):
    V, E, G = _ctx(); c = V.Ctx(); s = G.load_subsets(); bl = E.load_blocks(); t0 = time.time()
    kr = c.add("rsel", "cap", OUT1 / "render_select/meas", [OUT1 / "render_select/gen_real_selref"])
    out = dict(section="G5 P0 ref-prep（§82.42.70）：R1′(sel_ref) 的 S6、sel_ref 到 Train 的最近邻 CD、τ_copy（Train 上重算）", by_anat={},
               r1p_source="outputs/repr/g1/render_select/gen_real_selref（sel_ref 真实几何码，cap 渲染器；G1 时期，非 G4 / G5 渲染链）；S6 用 tau_cc = 0（同 g4_eval gen-sel）",
               script_sha256=sha(__file__), scipy=scipy_ver())
    tr = G.by_anat("Train")
    for an in a.anat.split(","):
        t1 = time.time(); n = len(s["sel_ref"][an]); keys = [f"real_{an}_t1_{i:04d}" for i in range(n)]
        c.assert_complete({"R1p": [(kr, k) for k in keys]}, an)
        recs = [c.rec[kr][k] for k in keys]                              # 真实渲染记录的 donor = 该 sel_ref 病例本身
        assert [r.get("donor") for r in recs] == list(s["sel_ref"][an]), f"{an}：R1′ 记录与 sel_ref 顺序不一致"
        s6 = E.validity_cascade(c.store, kr, keys, c.rec[kr], c.lim, 0.0)
        # τ_copy：R1 块（Train 病例）真实 vs R1 重建 的 CD 的 p95（= gen_eval.cmd_metrics 的 _s9.tau_copy 同式）
        trs = set(tr[an]); rt = []
        for r in bl["r1"][an]:
            assert r["uid"] in trs, f"R1 块病例 {r['uid']} 不在 Train"
            x, y = c.store.get("real", r["uid"]), c.store.get("r1", r["uid"])
            if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]):
                rt.append(E.cd_pair(E.ok_cloud(x, "pc"), E.ok_cloud(y, "pc")))
        tcopy = float(np.percentile(rt, 95))
        d_all, d_g1, ntr, ng1 = nn_rows(V, c, [("real", u) for u in s["sel_ref"][an]], an, a.workers)
        out["by_anat"][an] = dict(n_sel_ref=n, S6_R1p=s6, tau_copy=tcopy, n_roundtrip=len(rt), n_train=ntr, n_g1train=ng1,
                                  sel_ref=dict(uid=list(s["sel_ref"][an]), d_all=d_all.tolist(), d_g1=d_g1.tolist(), **s9_summary(d_all, d_g1, tcopy)),
                                  sec=round(time.time() - t1, 1))
        print(an, "S6(+V6)", round(s6["+V6"], 2), "τ_copy", round(tcopy, 4), "sel_ref nn_g1 中位", round(out["by_anat"][an]["sel_ref"]["nn_g1train_median"], 3),
              f"{time.time() - t1:.0f}s", flush=True)
    old = jload(REF_PREP)["by_anat"] if REF_PREP.exists() else {}
    out["by_anat"] = {**old, **out["by_anat"]}; out["wall_s"] = round(time.time() - t0, 1); out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    jdump(REF_PREP, out); print("→", REF_PREP)


def cmd_s9(a):
    V, E, G = _ctx(); c = V.Ctx(); rp = jload(REF_PREP)["by_anat"]; t0 = time.time()
    kd = c.add(a.name, f"u_{a.mode}", Path(a.gen_dir) / "meas", [Path(a.gen_dir)]); rec = c.rec[kd]
    out = dict(section="G5 P0 s9：生成样本到 Train 的最近邻 CD（复制率 / J4 / 数据复制检验的输入）", gen_dir=str(a.gen_dir), mode=a.mode, by_anat={},
               script_sha256=sha(__file__), ref_prep_sha256=sha(REF_PREP))
    for an in a.anat.split(","):
        sids = sorted(k for k, r in rec.items() if r.get("an") == an)
        if not sids:
            continue
        keys = [(kd, k) for k in sids]; c.assert_complete({"gen": keys}, an)
        valid_pre = [c.pre_ok(*k) for k in keys]
        d_all, d_g1, _, _ = nn_rows(V, c, keys, an, a.workers); tc = rp[an]["tau_copy"]
        out["by_anat"][an] = dict(sid=sids, stratum=[rec[k].get("stratum") for k in sids], donor=[rec[k].get("donor") for k in sids],
                                  pre_ok=valid_pre, d_all=d_all.tolist(), d_g1=d_g1.tolist(), tau_copy=tc, **s9_summary(d_all, d_g1, tc))
        print(an, len(sids), "copy", round(out["by_anat"][an]["copy_rate"], 2), "nn_g1 中位", round(out["by_anat"][an]["nn_g1train_median"], 3), flush=True)
    out["wall_s"] = round(time.time() - t0, 1); out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); jdump(a.out, out); print("→", a.out)


# =================================================================================================
# 统计件
# =================================================================================================
def mw_two_sided(x, y):
    """双侧 Mann–Whitney：→ dict(U = min(U1, U2), U1, p_exact, sig)。7 对 7 时 sig ⇔ U ≤ 8；否则 sig ⇔ p < α（R14）。"""
    from scipy.stats import mannwhitneyu
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    ties = len(np.unique(np.r_[x, y])) < n1 + n2
    r = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic" if ties else "exact")
    U1 = float(r.statistic); U = min(U1, n1 * n2 - U1)
    sig = (U <= U_CRIT_7v7) if (n1 == 7 and n2 == 7) else bool(r.pvalue < ALPHA)
    return dict(U=U, U1=U1, n1=n1, n2=n2, p=float(r.pvalue), method="asymptotic（有并列）" if ties else "exact",
                rule="7 对 7：U ≤ 8" if (n1 == 7 and n2 == 7) else f"非 7 对 7（{n1} 对 {n2}）：p < {ALPHA}（只在干跑出现）", sig=bool(sig))


def cliff_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); d = np.sign(x[:, None] - y[None, :])
    return float(d.mean())                                            # = P(x > y) − P(x < y)


def boot_mean_diff(x, y, B=BOOT_B, seed=BOOT_SEED):
    x, y = np.asarray(x, float), np.asarray(y, float); rng = np.random.default_rng(seed)
    bx = x[rng.integers(len(x), size=(B, len(x)))].mean(1); by = y[rng.integers(len(y), size=(B, len(y)))].mean(1); d = bx - by
    return dict(diff=float(x.mean() - y.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], B=B, seed=seed)


def wilcoxon_paired(d):
    """配对差 d（a − b）的双侧 Wilcoxon 符号秩；全为 0 → p = 1。"""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if not len(d) or not np.any(d != 0):
        return dict(n=int(len(d)), p=1.0, median_diff=float(np.median(d)) if len(d) else None, mean_diff=float(d.mean()) if len(d) else None, note="差全为 0 或无数据")
    r = wilcoxon(d)
    return dict(n=int(len(d)), p=float(r.pvalue), median_diff=float(np.median(d)), mean_diff=float(d.mean()))


def mw_less(x, y):
    """单侧 Mann–Whitney：备择 x 随机地小于 y。"""
    from scipy.stats import mannwhitneyu
    x, y = np.asarray(x, float), np.asarray(y, float); x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if not len(x) or not len(y):
        return dict(p=None, n_gen=int(len(x)), n_ref=int(len(y)))
    r = mannwhitneyu(x, y, alternative="less")
    return dict(p=float(r.pvalue), U=float(r.statistic), n_gen=int(len(x)), n_ref=int(len(y)), median_gen=float(np.median(x)), median_ref=float(np.median(y)))


def pooled_sd(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    if n1 + n2 - 2 <= 0:
        return float("nan")
    v = ((n1 - 1) * (x.var(ddof=1) if n1 > 1 else 0.0) + (n2 - 1) * (y.var(ddof=1) if n2 > 1 else 0.0)) / (n1 + n2 - 2)
    return float(np.sqrt(v))


# =================================================================================================
# 读输入
# =================================================================================================
_L2_CACHE = {}


def load_l2(p):
    p = str(p)
    if p not in _L2_CACHE:
        _L2_CACHE[p] = jload(ROOT / p if not Path(p).is_absolute() else p)
    return _L2_CACHE[p]


def l2_cases(paths):
    """一个或多个（种子）L2 JSON → {uid: dict(an, ES 各种子均值, M_min, n_seed)}，只取 4 个主解剖。"""
    acc = {}
    for p in paths:
        js = load_l2(p)
        for u, r in js["per_case"].items():
            if r.get("an") in MAIN_AN and fin(r.get("ES")):
                x = acc.setdefault(u, dict(an=r["an"], ES=[], M=[])); x["ES"].append(float(r["ES"])); x["M"].append(int(r.get("M", 0)))
    return {u: dict(an=x["an"], ES=float(np.mean(x["ES"])), M_min=min(x["M"]), n_seed=len(x["ES"])) for u, x in acc.items()}


def l2_key(path):
    """一个种子的 L2 主键：4 个主解剖全部病例 ES 的简单平均（= 按例数加权）。"""
    cs = l2_cases([path]); E_ = [v["ES"] for v in cs.values()]
    n_by = {an: sum(1 for v in cs.values() if v["an"] == an) for an in MAIN_AN}
    return dict(key=float(np.mean(E_)) if E_ else float("nan"), n=len(E_), n_by_anat=n_by, n_M_lt_prereg=int(sum(v["M_min"] < M_PREREG for v in cs.values())))


def l2_metric(js, an, name):
    B = js["by_anat"].get(an)
    if B is None:
        return float("nan")
    acc = lambda v: v.get("acc", v.get("acc_mean"))
    try:
        if name == "ES":
            return float(B["ES"]["mean"])
        if name == "nna_centred":
            return abs(float(acc(B["L2_1NNA"]["centred"])) - 50.0)
        if name == "nna_rigid":
            return abs(float(acc(B["L2_1NNA"]["rigid"])) - 50.0)
        if name == "cross_W1":
            return float(B["crossing"]["W1"])
        if name == "sibling_absdiff":
            return float(B["sibling"]["abs_diff"])
        if name == "split_geo_vol_W1":
            return float(B["main_split"]["geo_vol"]["W1"])
        if name == "branch_W1_mean4":
            return float(B["branch_W1"]["mean4"])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    raise KeyError(name)


def chain_reading(d, set_name):
    """gen-sel 输出目录 → {解剖: dict(P1a, dev = |P1a − 50|, S6)}。"""
    out = {}
    for an in MAIN_AN + SMALL_AN:
        f = (ROOT / d if not Path(d).is_absolute() else Path(d)) / f"{an}.json"
        if not f.exists():
            continue
        js = jload(f)
        if set_name not in js:
            continue
        x = js[set_name]; p = float(x["P1a"]["acc"])
        out[an] = dict(P1a=p, dev=abs(p - 50.0), S6=float(x["S6"]["+V6"]) if "S6" in x else float("nan"), n_gen=x["P1a"].get("n_gen"),
                       n_gen_valid=x["P1a"].get("n_gen_valid"), synthetic=bool(js.get("_synthetic", False)))
    return out


def chain_key(rd):
    if not all(an in rd for an in MAIN_AN):
        return float("nan")
    return float(np.mean([rd[an]["dev"] for an in MAIN_AN]))


# =================================================================================================
# P3：框架内选择
# =================================================================================================
def n_nonsimple(knobs):
    k = 0
    if knobs.get("lambda_abs", 0) != SIMPLE["lambda_abs"]:
        k += 1
    if "eta" in knobs and knobs["eta"] != SIMPLE["eta"]:
        k += 1
    if "l_temp" in knobs and float(knobs["l_temp"]) != SIMPLE["l_temp"]:
        k += 1
    return k


def select_one_se(cands, cfgs, viol, tag):
    """cands：配置名列表（同一框架、同一全局臂）→ 1-SE 选择。"""
    rows = {}
    for nm in cands:
        sel = cfgs[nm].get("select", {})
        ks = {s: l2_key(v["l2"]) for s, v in sorted(sel.items(), key=lambda t: int(t[0]))}
        vals = np.array([v["key"] for v in ks.values()], float)
        if len(vals) < PROTOCOL["thresholds"]["min_seeds_select"]:
            viol.append(f"{tag}/{nm}：选择种子 {len(vals)} 个 < 2")
        bad = [s for s in ks if int(s) not in SEEDS_SELECT]
        if bad:
            viol.append(f"{tag}/{nm}：选择种子 {bad} 不在 {{0..6}}")
        n_lt = sum(v["n_M_lt_prereg"] for v in ks.values())
        if n_lt:
            viol.append(f"{tag}/{nm}：{n_lt} 个（病例 × 种子）的 M < {M_PREREG}")
        se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else float("nan")
        rows[nm] = dict(knobs=cfgs[nm].get("knobs", {}), n_nonsimple=n_nonsimple(cfgs[nm].get("knobs", {})), seeds=list(ks), per_seed=[v["key"] for v in ks.values()],
                        mean=float(vals.mean()) if len(vals) else float("nan"), se=se, n_cases=[v["n"] for v in ks.values()])
    seedsets = {tuple(r["seeds"]) for r in rows.values()}
    if len(seedsets) > 1:
        viol.append(f"{tag}：各配置的选择种子不一致 {sorted(seedsets)}")
    ok = {k: v for k, v in rows.items() if fin(v["mean"])}
    if not ok:
        return dict(rows=rows, chosen=None, note="无可用配置")
    best = min(ok, key=lambda k: ok[k]["mean"]); se_b = ok[best]["se"]; thr = ok[best]["mean"] + (se_b if fin(se_b) else 0.0)
    within = [k for k, v in ok.items() if v["mean"] <= thr + 1e-12]
    chosen = min(within, key=lambda k: (ok[k]["n_nonsimple"], ok[k]["mean"]))
    return dict(rows=rows, best=best, threshold=thr, within_1se=within, chosen=chosen,
                note="1-SE：候选 = 均值 ≤ 最优均值 + 最优的种子标准误；候选中非简单档最少者，并列取均值小者" + ("" if fin(se_b) else "（最优只有 1 个种子，SE 无法估计，按 0 计——协议偏离）"))


def global_retention(fw, chosen_by_arm, cfgs, viol):
    """§1.5 保留规则：A1 / A2（各自 1-SE 选出的配置）对 A0，按种子配对。"""
    if "A0" not in chosen_by_arm:
        return dict(applicable=False, note="没有 A0 配置", final_arm=None)
    a0 = chosen_by_arm["A0"]; res = {}
    for arm in ("A1", "A2"):
        if arm not in chosen_by_arm:
            continue
        x = chosen_by_arm[arm]; sx, s0 = cfgs[x].get("select", {}), cfgs[a0].get("select", {}); common = sorted(set(sx) & set(s0), key=int)
        r = dict(config=x, vs=a0, seeds=common)
        if len(common) < PROTOCOL["thresholds"]["min_seeds_global"]:
            r.update(retained=False, status="INCOMPLETE", note=f"共同种子 {len(common)} 个 < 7，不能判保留（按不保留处理）")
            viol.append(f"{fw}/{arm}：全局臂保留规则的共同种子 {len(common)} < 7"); res[arm] = r; continue
        by_an = {}
        for an in MAIN_AN:
            mets = {}
            for m in GLOBAL_L2 + ("branch_W1_mean4",):
                d = np.array([l2_metric(load_l2(sx[s]["l2"]), an, m) - l2_metric(load_l2(s0[s]["l2"]), an, m) for s in common])
                w = wilcoxon_paired(d); better = bool(w["p"] < ALPHA and w["median_diff"] is not None and w["median_diff"] < 0)
                worse = bool(w["p"] < ALPHA and w["median_diff"] is not None and w["median_diff"] > 0)
                mets[m] = dict(**w, better=better, worse=worse)
            nb = sum(mets[m]["better"] for m in GLOBAL_L2)
            by_an[an] = dict(metrics=mets, n_better=nb, pass_=nb >= 2, branch_W1_worse=mets["branch_W1_mean4"]["worse"])
        c1 = sum(v["pass_"] for v in by_an.values()) >= 3; c2 = not any(v["branch_W1_worse"] for v in by_an.values())
        r.update(by_anat=by_an, cond_ge3_anat=c1, cond_no_branchW1_worse=c2, L1="不适用（拓扑层共用）", copy_rate="不适用（选择阶段为 condT；由 P4 J4 查）",
                 retained=bool(c1 and c2), status="判定")
        res[arm] = r
    kept = [arm for arm in ("A1", "A2") if res.get(arm, {}).get("retained")]
    if not kept:
        final = "A0"; why = "A1 / A2 都未达到保留条件：全局向量只作为插值能力报告"
    elif len(kept) == 1:
        final = kept[0]; why = f"{kept[0]} 保留"
    else:
        m = {arm: np.mean([l2_key(v["l2"])["key"] for v in cfgs[chosen_by_arm[arm]]["select"].values()]) for arm in kept}
        se = {arm: np.std([l2_key(v["l2"])["key"] for v in cfgs[chosen_by_arm[arm]]["select"].values()], ddof=1) / np.sqrt(len(cfgs[chosen_by_arm[arm]]["select"])) for arm in kept}
        b = min(kept, key=lambda k: m[k]); final = "A1" if m["A1"] <= m[b] + se[b] else b; why = "A1、A2 都保留：1-SE 取（A1 更简单）"
    return dict(applicable=True, by_arm=res, final_arm=final, final_config=chosen_by_arm.get(final), note=why)


# =================================================================================================
# P4：资格守门
# =================================================================================================
def gates(nm, cfg, ref, viol):
    fw, arm = cfg.get("framework"), cfg.get("global_arm", "A0"); fs = cfg.get("final", {}); thr = PROTOCOL["thresholds"]
    out = dict(config=nm, framework=fw, global_arm=arm, by_anat={}, small_anat={})
    chains = {s: chain_reading(v["chain"], v.get("chain_set", "g4_sample")) for s, v in fs.items() if v.get("chain")}
    s9s = {s: jload(ROOT / v["s9"] if not Path(v["s9"]).is_absolute() else v["s9"]) for s, v in fs.items() if v.get("s9")}
    for an in MAIN_AN + SMALL_AN:
        g = {}
        # S6
        s6 = [c[an]["S6"] for c in chains.values() if an in c]
        if s6 and an in ref:
            r1 = ref[an]["S6_R1p"]["+V6"]; v = float(np.mean(s6)); g["S6"] = dict(value=v, per_seed=s6, R1p=r1, threshold=thr["S6_ratio"] * r1, ok=bool(v >= thr["S6_ratio"] * r1))
        else:
            g["S6"] = dict(ok=None, status="MISSING（无整链读数）")
        # J4 与数据复制
        rows = [x["by_anat"][an] for x in s9s.values() if an in x["by_anat"]]
        if rows and an in ref:
            sr = ref[an]["sel_ref"]; cr = float(np.mean([x["copy_rate"] for x in rows])); dg = np.concatenate([np.asarray(x["d_g1"], float) for x in rows])
            med = float(np.nanmedian(dg)) if np.isfinite(dg).any() else float("nan"); ratio = med / sr["nn_g1train_median"] if sr["nn_g1train_median"] else float("nan")
            g["J4"] = dict(copy_rate=cr, copy_ok=bool(cr <= thr["copy_rate_max"]), nn_g1train_median=med, nn_g1train_median_sel_ref=sr["nn_g1train_median"],
                           ratio=ratio, ratio_ok=bool(fin(ratio) and ratio >= thr["nn_ratio_min"]), tau_copy=ref[an]["tau_copy"])
            g["J4"]["ok"] = bool(g["J4"]["copy_ok"] and g["J4"]["ratio_ok"])
            tests = [mw_less(x["d_g1"], sr["d_g1"]) for x in rows]; ps = [t["p"] for t in tests if t["p"] is not None]
            pm = float(np.median(ps)) if ps else None
            g["data_copy"] = dict(per_seed=tests, p_median=pm, ok=None if pm is None else bool(pm >= ALPHA),
                                  rule="单侧 MW（备择：生成→G1 训练集最近邻 CD 更小）；种子间 p 中位 < 0.05 → 不过")
        else:
            g["J4"] = dict(ok=None, status="MISSING（无 s9 输入）"); g["data_copy"] = dict(ok=None, status="MISSING（无 s9 输入）")
        (out["by_anat"] if an in MAIN_AN else out["small_anat"])[an] = g
    # 主解剖汇总（R5）
    agg = {}
    for k in ("S6", "J4", "data_copy"):
        v = [out["by_anat"][an][k]["ok"] for an in MAIN_AN]
        agg[k] = dict(ok=None if any(x is None for x in v) else bool(all(v)), status=("MISSING" if any(x is None for x in v) else ("PASS" if all(v) else "FAIL")),
                      failed_anat=[an for an in MAIN_AN if out["by_anat"][an][k]["ok"] is False])
    ex = cfg.get("extra", {}) or {}
    # g 空间比（A2）
    if arm == "A2":
        x = ex.get("g_nn_ratio"); agg["g_space"] = dict(ok=None, status="MISSING") if x is None else dict(value=x, ok=bool(x >= thr["g_nn_ratio_min"]), status="PASS" if x >= thr["g_nn_ratio_min"] else "FAIL")
    else:
        agg["g_space"] = dict(ok=True, status="不适用（非 A2）")
    # V 成熟度
    if fw == "V":
        el, au = ex.get("elbo_nofb"), ex.get("active_units_frac")
        if el is None or au is None:
            agg["maturity"] = dict(ok=None, status="MISSING")
        else:
            el = np.asarray(el, float); e_ok = bool(len(el) >= 2 and np.isfinite(el).all() and el[-1] < el[0]); a_ok = bool(au >= thr["active_units_min"])
            agg["maturity"] = dict(elbo_finite_decreasing=e_ok, active_units_frac=au, active_ok=a_ok, ok=bool(e_ok and a_ok), status="PASS" if (e_ok and a_ok) else "FAIL")
        if arm == "A2":
            gp = ex.get("g_probe_ok"); agg["g_probe"] = dict(ok=None, status="MISSING") if gp is None else dict(ok=bool(gp), status="PASS" if gp else "FAIL")
    else:
        agg["maturity"] = dict(ok=True, status="不适用（非 V）")
    if fw == "D" and arm == "A2":
        gi = ex.get("g_intervention_ok"); agg["g_intervention"] = dict(ok=None, status="MISSING") if gi is None else dict(ok=bool(gi), status="PASS" if gi else "FAIL")
    elif fw not in ("D", "V"):
        agg["g_intervention"] = dict(ok=True, status="不适用（替身 / 现任）")
    else:
        agg["g_intervention"] = dict(ok=True, status="不适用（非 D-A2）")
    immature_keys = ("maturity", "g_probe", "g_intervention")
    fails = [k for k, v in agg.items() if v.get("ok") is False]; missing = [k for k, v in agg.items() if v.get("ok") is None]
    if not fails and not missing:
        st = "ELIGIBLE"
    elif any(k in immature_keys for k in fails + missing) or missing:
        st = "INCOMPLETE"
    else:
        st = "INELIGIBLE"
    out.update(summary=agg, failed=fails, missing=missing, status=st,
               note="INCOMPLETE = 因不成熟或输入缺失而不合格，不算对方赢；INELIGIBLE = 其他守门不过")
    return out


# =================================================================================================
# P5 / P5b：比较
# =================================================================================================
def final_chain(cfg):
    fs = cfg.get("final", {}); seeds = sorted(fs, key=int); rd = {s: chain_reading(fs[s]["chain"], fs[s].get("chain_set", "g4_sample")) for s in seeds if fs[s].get("chain")}
    return rd


def l2_pair(cfg_a, cfg_b):
    pa = [v["l2"] for v in cfg_a.get("final", {}).values() if v.get("l2")]; pb = [v["l2"] for v in cfg_b.get("final", {}).values() if v.get("l2")]
    if not pa or not pb:
        return dict(status="MISSING", note="判定种子没有 L2 输入", p=None)
    A, B = l2_cases(pa), l2_cases(pb); u = sorted(set(A) & set(B))
    d = np.array([A[k]["ES"] - B[k]["ES"] for k in u]); w = wilcoxon_paired(d)
    ea, eb = float(np.mean([A[k]["ES"] for k in u])), float(np.mean([B[k]["ES"] for k in u]))
    return dict(status="OK", n_common=len(u), dropped_a=len(A) - len(u), dropped_b=len(B) - len(u), ES_a=ea, ES_b=eb, skill_a_vs_b=1 - ea / eb,
                n_l2_seeds_a=len(pa), n_l2_seeds_b=len(pb), M_min_a=min(A[k]["M_min"] for k in u) if u else None, M_min_b=min(B[k]["M_min"] for k in u) if u else None, **w,
                a_sig_better=bool(w["p"] < ALPHA and w["mean_diff"] is not None and w["mean_diff"] < 0),
                a_sig_worse=bool(w["p"] < ALPHA and w["mean_diff"] is not None and w["mean_diff"] > 0))


def check_streams(cfg_names, cfgs, viol, tag):
    """同一种子下各臂的分层流（stratum，及都有时的 donor）须一致。"""
    seeds = set.intersection(*[set(cfgs[n].get("final", {})) for n in cfg_names]) if cfg_names else set()
    rep = {}
    for s in sorted(seeds, key=int):
        sig = {}
        for n in cfg_names:
            gd = cfgs[n]["final"][s].get("gen_dir")
            if not gd:
                continue
            rows = {}
            for f in sorted((ROOT / gd).glob("samples_s*.jsonl")):
                for line in open(f, encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line); rows[r["sid"].split("_t")[0] + "_" + r["sid"].rsplit("_", 1)[-1]] = (r.get("stratum"), r.get("donor"))
            sig[n] = rows
        if len(sig) >= 2:
            names = list(sig); a0 = sig[names[0]]; bad = 0
            for n in names[1:]:
                for k, (st, dn) in sig[n].items():
                    if k not in a0 or a0[k][0] != st or (a0[k][1] is not None and dn is not None and a0[k][1] != dn):
                        bad += 1
            rep[s] = dict(compared=names, n_mismatch=bad)
            if bad:
                viol.append(f"{tag} 种子 {s}：{bad} 个样本的分层流 / 供体不一致")
    return rep


def compare_chain(rd_a, rd_b):
    ka = [chain_key(rd_a[s]) for s in sorted(rd_a, key=int)]; kb = [chain_key(rd_b[s]) for s in sorted(rd_b, key=int)]
    na, nb = sum(not fin(x) for x in ka), sum(not fin(x) for x in kb)
    ka, kb = np.array([x for x in ka if fin(x)]), np.array([x for x in kb if fin(x)])
    if len(ka) < 1 or len(kb) < 1:
        return dict(status="MISSING")
    out = dict(status="OK", n_nan_a=na, n_nan_b=nb, key_a=ka.tolist(), key_b=kb.tolist(), mean_a=float(ka.mean()), mean_b=float(kb.mean()), cliff_delta_a_vs_b=cliff_delta(ka, kb),
               mean_diff_ci=boot_mean_diff(ka, kb))
    out["mw"] = mw_two_sided(ka, kb) if (len(ka) >= 2 and len(kb) >= 2) else dict(sig=False, note="种子不足 2 个，不能检验")
    return out


def small_guards(rd_c, rd_i):
    out = {}
    for an in SMALL_AN:
        c = np.array([rd_c[s][an]["dev"] for s in rd_c if an in rd_c[s]]); i = np.array([rd_i[s][an]["dev"] for s in rd_i if an in rd_i[s]])
        if not len(c) or not len(i):
            out[an] = dict(ok=None, status="MISSING"); continue
        sd = pooled_sd(c, i); lim = PROTOCOL["thresholds"]["small_guard_k_pooled_sd"] * sd if fin(sd) else float("nan")
        diff = float(c.mean() - i.mean())
        out[an] = dict(mean_cand=float(c.mean()), mean_inc=float(i.mean()), diff=diff, pooled_sd=sd, limit=lim,
                       ok=None if not fin(lim) else bool(diff <= lim), status=("MISSING（合并 SD 无法估计：种子 < 2）" if not fin(lim) else ("PASS" if diff <= lim else "FAIL")))
    return out


def cmd_decide(a):
    man = jload(a.manifest); cfgs = man["configs"]; viol = []; t0 = time.time()
    ref = jload(REF_PREP)["by_anat"]; synthetic = bool(man.get("synthetic", False)); inc = man.get("incumbent")
    res = dict(section="G5 判定（§82.42.70 P3–P5b）", label=man.get("label"), synthetic=synthetic, dry_run=bool(a.dry_run),
               manifest=str(a.manifest), manifest_sha256=sha(a.manifest), script_sha256=sha(__file__), ref_prep_sha256=sha(REF_PREP), scipy=scipy_ver(),
               resolutions=RESOLUTIONS, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if synthetic:
        res["WARNING"] = "合成数据（自助重抽 / 人为平移）：只为检查统计代码，不是结果，不得引用"
    val = a.stage == "val"; seeds_exp = SEEDS_VAL if val else SEEDS_FINAL
    res["stage"] = a.stage
    if val:
        res["VAL_NOTE"] = ("Val 只读一次：D、V、现任同用 7 个种子（s ∈ {200..206}）、同一脚本；证据等级 5；Val 已被适应性复用（第 9 次生成读）；"
                           "Val 不改变选择（冻结配置取自清单 frozen），反转如实报告。L2 套件只在 Train sel_ref 上实现，Val 阶段 L2 不适用（R15）")
    # ---- 姿态 / 布局层：按 sel_ref 负对数似然选（模型族各 ≤ 2 档） ----
    pl = {}
    for layer, cands in (man.get("pose_layout_nll") or {}).items():
        if len(cands) > 2:
            viol.append(f"姿态 / 布局层 {layer}：模型族 {len(cands)} 档 > 2")
        best = min(cands, key=lambda k: cands[k]) if cands else None
        pl[layer] = dict(nll=cands, chosen=best, rule="sel_ref 负对数似然最小")
    res["pose_layout"] = pl or dict(status="不适用（清单无 pose_layout_nll 输入）")
    # ---- P3 框架内选择 ----
    p3 = {}; frozen = {}
    for fw in ("D", "V", "standin") if not val else ():
        names = [n for n, c in cfgs.items() if c.get("framework") == fw]
        if not names:
            continue
        by_arm = {}
        for arm in ("A0", "A1", "A2"):
            cand = [n for n in names if cfgs[n].get("global_arm", "A0") == arm and cfgs[n].get("select")]
            if cand:
                by_arm[arm] = select_one_se(cand, cfgs, viol, f"{fw}/{arm}")
        chosen = {arm: r["chosen"] for arm, r in by_arm.items() if r.get("chosen")}
        gr = global_retention(fw, chosen, cfgs, viol) if len(chosen) > 1 else dict(applicable=False, final_arm=next(iter(chosen), None),
                                                                                   final_config=next(iter(chosen.values()), None), note="只有一个全局臂")
        p3[fw] = dict(knob_selection=by_arm, global_arm=gr)
        fc = gr.get("final_config")
        if fc is None and not chosen:                                     # 没有选择阶段的配置（例如只给了判定种子）：唯一配置直接冻结
            only = [n for n in names if cfgs[n].get("final")]
            fc = only[0] if len(only) == 1 else None
        frozen[fw] = fc
    if val:
        frozen = dict(man.get("frozen") or {}); p3 = dict(status="Val 阶段不选择：冻结配置取自清单 frozen")
        if not frozen:
            raise SystemExit("Val 阶段须在清单里给 frozen（Train 阶段 decision.json 的 frozen）")
    res["P3"] = p3; res["frozen"] = frozen
    # ---- P4 资格守门 ----
    p4 = {}
    if val:                                                               # Val 不改变选择：守门结论沿用 Train 阶段（清单 train_gate_status）
        st = man.get("train_gate_status") or {}
        for fw, nm in frozen.items():
            p4[fw] = dict(config=nm, status=st.get(fw, "MISSING"), summary={}, by_anat={}, small_anat={}, note="沿用 Train 阶段的守门结论")
    else:
        for fw, nm in frozen.items():
            if nm:
                p4[fw] = gates(nm, cfgs[nm], ref, viol)
        if inc:
            p4["incumbent（只描述）"] = gates(inc, cfgs[inc], ref, viol)
    res["P4"] = p4
    # ---- 种子规则核对 ----
    arms_final = [n for n in list(frozen.values()) + ([inc] if inc else []) if n]
    for n in arms_final:
        ss = sorted(cfgs[n].get("final", {}), key=int)
        if tuple(int(s) for s in ss) != seeds_exp:
            viol.append(f"{n}：判定种子 {ss} ≠ {{{seeds_exp[0]}..{seeds_exp[-1]}}}")
    res["streams"] = check_streams(arms_final, cfgs, viol, "分层流")
    # ---- P5 D 对 V ----
    p5 = dict(status="不适用（缺 D 或 V）")
    if frozen.get("D") and frozen.get("V"):
        d, v = frozen["D"], frozen["V"]; sd, sv = p4["D"]["status"], p4["V"]["status"]
        cc = compare_chain(final_chain(cfgs[d]), final_chain(cfgs[v])); lp = l2_pair(cfgs[d], cfgs[v]) if not val else dict(status="不适用（Val）", p=None)
        p5 = dict(D=d, V=v, gate_status=dict(D=sd, V=sv), chain=cc, L2=lp)
        if "INCOMPLETE" in (sd, sv):
            p5.update(outcome="INCOMPLETE", main_framework=None, note="有一方因不成熟或输入缺失不合格：不判对方赢")
        elif sd == "INELIGIBLE" and sv == "INELIGIBLE":
            p5.update(outcome="两方都不合格", main_framework=None)
        elif sd == "INELIGIBLE" or sv == "INELIGIBLE":
            mf = "V" if sd == "INELIGIBLE" else "D"; p5.update(outcome=f"{mf} 因资格成为主框架（另一方守门不过；不是显著胜出）", main_framework=mf)
        else:
            sig = cc.get("mw", {}).get("sig", False)
            l2_pt = None if lp["status"] != "OK" else ("D" if lp["ES_a"] < lp["ES_b"] else "V")
            if "U" not in cc.get("mw", {}):
                p5.update(outcome="整链无法检验（种子不足或缺读数）；主框架按 L2 点估计取（NOT VERIFIED）", main_framework=l2_pt, verified=False)
            elif val:
                w = "D" if cc["mean_a"] < cc["mean_b"] else "V"
                p5.update(outcome=(f"Val 读数：{w} 整链显著更好" if sig else "Val 读数：整链无显著差别") + "（L2 在 Val 不适用；只报告，不改变选择）",
                          main_framework=None, val_direction=w if sig else None)
            elif sig:
                w = "D" if cc["mean_a"] < cc["mean_b"] else "V"
                worse = None if lp["status"] != "OK" else (lp["a_sig_worse"] if w == "D" else lp["a_sig_better"])
                if worse is None:
                    p5.update(outcome=f"整链显著（{w} 更好），L2 门输入缺失 → 胜出 NOT VERIFIED", main_framework=w, verified=False)
                elif worse:
                    p5.update(outcome="冲突：整链显著但胜者在 L2 上显著更差 → 无胜者；主框架按 L2 点估计取（NOT VERIFIED）", main_framework=l2_pt, verified=False)
                else:
                    p5.update(outcome=f"{w} 显著更好（整链 U ≤ 8，L2 门通过）", main_framework=w, verified=True)
            else:
                p5.update(outcome="无显著差别；主框架按 L2 主键的点估计取（NOT VERIFIED）", main_framework=l2_pt, verified=False)
    res["P5"] = p5
    # ---- P5b 对现任 ----
    p5b = dict(status="不适用（无现任或无主框架）")
    cand_fw = p5.get("main_framework") if frozen.get("D") and frozen.get("V") else next((fw for fw in ("D", "V", "standin") if frozen.get(fw)), None)
    if val:
        cand_fw = man.get("main_framework")                                  # Val：主框架取 Train 阶段的判定（清单给出），不由 Val 改变
    if inc and cand_fw and frozen.get(cand_fw):
        cn = frozen[cand_fw]; rc, ri = final_chain(cfgs[cn]), final_chain(cfgs[inc])
        cc = compare_chain(rc, ri); lp = l2_pair(cfgs[cn], cfgs[inc]) if not val else dict(status="不适用（Val）", p=None); sg = small_guards(rc, ri)
        testable = cc.get("status") == "OK" and "U" in cc.get("mw", {})
        chain_ok = None if not testable else bool(cc["mw"]["sig"] and cc["mean_a"] < cc["mean_b"])
        l2_ok = (True if val else None) if lp["status"] != "OK" else bool(lp["a_sig_better"])          # Val：L2 不适用，不进 Val 的报告结论
        g_ok = None if any(v["ok"] is None for v in sg.values()) else all(v["ok"] for v in sg.values())
        elig = p4.get(cand_fw, {}).get("status"); e_ok = None if elig == "INCOMPLETE" else (elig == "ELIGIBLE")
        parts = dict(chain=chain_ok, L2=l2_ok, small_guards=g_ok, eligibility=e_ok)
        if val:
            oc = "Val 读数：" + ("候选整链显著优于现任" if chain_ok else ("候选整链未显著优于现任" if chain_ok is False else "整链无法检验")) + "（只报告，不改变结论；L2 不适用）"
        elif all(v is True for v in parts.values()):
            oc = "G5 显著优于现任"
        elif any(v is False for v in parts.values()):
            oc = "G5 未显著优于现任 → 记负结果，生成保留 G4（换 v3 拓扑）"
        else:
            oc = "无法判定（输入缺失或不成熟：" + "、".join(k for k, v in parts.items() if v is None) + "）"
        p5b = dict(candidate=cn, incumbent=inc, chain=cc, L2=lp, small_guards=sg, chain_sig_better=chain_ok, L2_sig_better=l2_ok, guards_ok=g_ok, candidate_gate_status=elig,
                   parts=parts, outcome=oc, failed=[k for k, v in parts.items() if v is False], missing=[k for k, v in parts.items() if v is None])
    res["P5b"] = p5b
    for tag, blk in (("P5", p5), ("P5b", p5b)):
        c_ = blk.get("chain") or {}
        if c_.get("n_nan_a") or c_.get("n_nan_b"):
            viol.append(f"{tag}：整链主键有缺读数的种子（{c_.get('n_nan_a')} / {c_.get('n_nan_b')}），已剔除")
    res["protocol_violations"] = viol
    res["verdict_valid"] = bool(not viol and not synthetic and not a.dry_run)
    res["wall_s"] = round(time.time() - t0, 1)
    out = Path(a.out); jdump(out / "decision.json", res); (out / "decision.md").write_text(md(res), encoding="utf-8")
    print("→", out / "decision.json"); print(json.dumps(dict(frozen=frozen, P4={k: v["status"] for k, v in p4.items()}, P5=p5.get("outcome"), P5b=p5b.get("outcome"),
                                                       n_violations=len(viol)), ensure_ascii=False))


# =================================================================================================
# markdown
# =================================================================================================
def f_(x, d=2):
    return "—" if not fin(x) else f"{float(x):.{d}f}"


def md(r):
    L = [f"# G5 判定：{r.get('label')}", ""]
    if r.get("synthetic"):
        L += [f"> **{r['WARNING']}**", ""]
    if r.get("dry_run"):
        L += ["> 干跑（P0）：输入是 G4 已有产物充当的替身，判定无意义，只检查代码路径。", ""]
    L += [f"- 脚本 sha256 {r['script_sha256'][:12]}…；清单 {r['manifest']}（{r['manifest_sha256'][:12]}…）；scipy {r['scipy']}；{r['time']}",
          f"- 判定有效：{'是' if r['verdict_valid'] else '否'}；协议偏离 {len(r['protocol_violations'])} 条", ""]
    if r.get("VAL_NOTE"):
        L += [f"> {r['VAL_NOTE']}", ""]
    L += ["## 姿态 / 布局层", "", json.dumps(r.get("pose_layout"), ensure_ascii=False), "", "## P3 框架内选择", ""]
    for fw, x in (r["P3"].items() if "status" not in r["P3"] else []):
        for arm, s in x["knob_selection"].items():
            L += [f"### {fw} / {arm}", "", "| 配置 | 旋钮 | 非简单档 | 各种子 L2 主键 | 均值 | SE |", "|---|---|---|---|---|---|"]
            for nm, row in s["rows"].items():
                L.append(f"| {nm}{' ★' if nm == s.get('chosen') else ''} | {json.dumps(row['knobs'], ensure_ascii=False)} | {row['n_nonsimple']} | "
                         f"{', '.join(f_(v, 3) for v in row['per_seed'])} | {f_(row['mean'], 3)} | {f_(row['se'], 3)} |")
            L += ["", f"最优 {s.get('best')}，阈 {f_(s.get('threshold'), 3)}，1-SE 内 {s.get('within_1se')}，选 **{s.get('chosen')}**", ""]
        g = x["global_arm"]
        L += [f"全局臂：{g.get('final_arm')}（{g.get('note')}）", ""]
        for arm, rr in (g.get("by_arm") or {}).items():
            L.append(f"- {arm} 对 A0：{rr.get('status')}；保留 {rr.get('retained')}；" + ("；".join(f"{an} 更好 {v['n_better']} 项" for an, v in rr.get("by_anat", {}).items()) or rr.get("note", "")))
        L.append("")
    L += ["## P4 资格守门（4 个主解剖逐个；小解剖只描述）", "", "| 臂 | 状态 | S6 | J4 | 数据复制 | g 空间 | 成熟度 | g 干预 / 探针 |", "|---|---|---|---|---|---|---|---|"]
    for k, g in r["P4"].items():
        s = g["summary"]; st = lambda q: s.get(q, {}).get("status", "—")
        if not s:
            L.append(f"| {k}（{g['config']}） | {g['status']}（{g.get('note', '')}） | | | | | | |"); continue
        L.append(f"| {k}（{g['config']}） | {g['status']} | {st('S6')} | {st('J4')} | {st('data_copy')} | {st('g_space')} | {st('maturity')} | {st('g_intervention')} {st('g_probe') if 'g_probe' in s else ''} |")
    L += ["", "| 臂 | 解剖 | S6 / 阈 | 复制率 % | 最近邻比 | 数据复制 p（种子中位） |", "|---|---|---|---|---|---|"]
    for k, g in r["P4"].items():
        for an, x in {**g["by_anat"], **g["small_anat"]}.items():
            s6, j4, dc = x["S6"], x["J4"], x["data_copy"]
            L.append(f"| {k} | {an}{'' if an in MAIN_AN else '（描述）'} | {f_(s6.get('value'), 1)} / {f_(s6.get('threshold'), 1)} | {f_(j4.get('copy_rate'), 2)} | "
                     f"{f_(j4.get('ratio'), 3)} | {f_(dc.get('p_median'), 4)} |")
    L += ["", "## P5 D 对 V", ""]
    p5 = r["P5"]
    if "chain" in p5:
        c = p5["chain"]; mw = c.get("mw", {})
        L += [f"- 整链主键（各种子）D {[round(x, 2) for x in c.get('key_a', [])]}，V {[round(x, 2) for x in c.get('key_b', [])]}",
              f"- U = {f_(mw.get('U'), 1)}（{mw.get('rule')}），p = {f_(mw.get('p'), 4)}，显著 {mw.get('sig')}；Cliff δ(D, V) = {f_(c.get('cliff_delta_a_vs_b'), 3)}；"
              f"均值差 D − V = {f_(c.get('mean_diff_ci', {}).get('diff'), 2)}，种子自助 95% 区间 {[round(x, 2) for x in c.get('mean_diff_ci', {}).get('ci95', [])]}",
              f"- L2 门：{p5['L2'].get('status')}，ES D {f_(p5['L2'].get('ES_a'), 2)} / V {f_(p5['L2'].get('ES_b'), 2)}，p = {f_(p5['L2'].get('p'), 4)}"]
    L += [f"- 结论：**{p5.get('outcome', p5.get('status'))}**；主框架 {p5.get('main_framework')}", "", "## P5b 对现任", ""]
    b = r["P5b"]
    if "chain" in b:
        c = b["chain"]; mw = c.get("mw", {})
        L += [f"- 候选 {b['candidate']} 对现任 {b['incumbent']}：整链主键均值 {f_(c.get('mean_a'), 2)} 对 {f_(c.get('mean_b'), 2)}；U = {f_(mw.get('U'), 1)}，p = {f_(mw.get('p'), 4)}，"
              f"显著更好 {b['chain_sig_better']}；Cliff δ = {f_(c.get('cliff_delta_a_vs_b'), 3)}；均值差区间 {[round(x, 2) for x in c.get('mean_diff_ci', {}).get('ci95', [])]}",
              f"- L2：{b['L2'].get('status')}，ES {f_(b['L2'].get('ES_a'), 2)} 对 {f_(b['L2'].get('ES_b'), 2)}，技能分 {f_(b['L2'].get('skill_a_vs_b'), 4)}，p = {f_(b['L2'].get('p'), 4)}，显著更好 {b['L2_sig_better']}",
              "- 小解剖守门：" + "；".join(f"{an} 差 {f_(v.get('diff'), 2)} / 限 {f_(v.get('limit'), 2)} {v.get('status')}" for an, v in b["small_guards"].items())]
    L += [f"- 结论：**{b.get('outcome', b.get('status'))}**", "", "## 协议偏离", ""] + ([f"- {x}" for x in r["protocol_violations"]] or ["- 无"])
    L += ["", "## 未写明处的取法（RESOLUTIONS）", ""] + [f"- {x}" for x in r["resolutions"]]
    return "\n".join(L) + "\n"


# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__ + "\n" + MANIFEST_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ref-prep"); s.add_argument("--workers", type=int, default=32); s.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    s = sub.add_parser("s9"); s.add_argument("--gen-dir", required=True); s.add_argument("--mode", default="sample"); s.add_argument("--name", required=True)
    s.add_argument("--out", required=True); s.add_argument("--workers", type=int, default=32); s.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    s = sub.add_parser("decide"); s.add_argument("--manifest", required=True); s.add_argument("--out", required=True); s.add_argument("--dry-run", action="store_true")
    s.add_argument("--stage", default="train", choices=["train", "val"])
    a = ap.parse_args()
    dict(**{"ref-prep": cmd_ref_prep, "s9": cmd_s9, "decide": cmd_decide})[a.cmd](a)


if __name__ == "__main__":
    main()
