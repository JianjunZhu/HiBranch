#!/usr/bin/env python3
"""G4 第 2 阶段（EXPERIMENT_LOG §82.42.66）的采样与解码：拓扑 →（DDIM）[z, log s_b, u] → r12n_common.decode 的控制点 → 表面层展开网络 + 读出网络 → 掩膜。

拓扑来源（--topo）
  g12files  G1.2 主臂（τ = 0.5）已落盘的拓扑（同 g13_sample：选步数阶段 = g12/arm_noro/gen_tau/t0.5/symbols/tau_<解剖>_t0.5_<i>.npz；
            Val 阶段 = g12/arm_noro/gen_val/symbols/val_<解剖>_t0.5_<i>.npz）→ 与 G1.2 / G1.3 逐样本同拓扑；作业表由 g0_common.strata 重建。
  g12model  用 G1.2 冻结的拓扑段（outputs/repr/g1/g12/topo_n_es/best.pt，带 N 早停版第 2,800 步，τ = 0.5）现抽（g12_topo.sample_trees；同一作业表）。
  real      真实病例的拓扑（码库 bank_<臂>/<split>/<uid>.npz）；--real-set val（Val）/ sel_ref（Train 内留出）/ ladder（G0 阶梯病例，Train）。
几何（--geo）：sample = 扩散生成；true = 真实几何（只在 --topo real 时可用）。
表面码（--u-modes，逗号分隔，同一几何各出一份掩膜）：
  sample  扩散生成。几何也是生成时 = 联合采样；几何为真实值时 = 条件采样（替换法：每个 DDIM 步把几何维换成 q(x_t | 真实几何) 的样本，见 g4_diff.ddim）。
  zero    u = 0（共享网络给的「平均表面」）。
  true    真实 (c) 码（只在 --topo real 且 --geo true 时可用；对照 / 上限）。
  --geo true 且 --u-modes 只含 zero / true 时不用扩散模型（重建对照，不需要 --diff）。
解码（与重建一致的部分）：r12n_common.decode（r12ns）→ rr（g4_common.build_rr：真实病例 = 本例量化根位姿 + 码流同款 junc；生成 = 供体的根位姿 / 间距 /
  deg / rdeg / basis（同 G0 / G1.x：同数据集随机一例 Train，按种子抽）+ 不含补边的 junc）→ decode_graph_meta 锚点（K 取 shape_150000.pt）→
  展开网络 sb_model.BNeck(臂).expand(x, u)（观测张量填 0；只有编码端用它）→ (Zs, Zj) → 臂自己的读出网络 shape_joint.pt：
  支撑（锚点球并集）内每个体素中心求 Φ（query_patches + train_b1.blend，同 encode_shape.Support.rasterise）→ Φ < 0 为前景。
  网格 = 支撑包围盒外扩 8 体素（同 G1.x grid_info）；V3 预检与计算保护同 G1.x（tube_ext > 1.5 × Train 最大 / 网格 > 2 × Train 最大裁剪框 → 不光栅化）。
  评估用掩膜再做 keep_components（同 G0 的网络渲染）；真实病例另记 keep_components 之前的掩膜对库中原掩膜的 Dice（进程内诊断量，正式重建指标走 eval_masks.py）。
产物（布局同 g1_sample.write_sample，可直接给 gen_eval.py measure gen:<out>:u_<模式>）：
  <out>/u_<模式>/masks/<sid>.npz（bits / shape / spacing / donor / grid_lo）；<out>/samples_s<分片>.jsonl（每 sid 一行：validity_pre 要的字段 + Dice 等）；
  <out>/diag/<sid>.npz（par、锚点 C / R / owner / t、s_b、grid_lo、spacing、各模式的码流编号 token，供 g4_eval 的表面合理性指标）；<out>/sampler.json。
  sid：生成拓扑 = <stage>_<解剖>_t0.5_<i>（与 G1.2 / G1.3 同号）；真实拓扑 + 生成几何 = condT_<解剖>_<i>；真实拓扑 + 真实几何 = condG_<解剖>_<i>。
纪律：Val 阶段用到扩散模型（--stage val，或 --real-set val 且需要扩散）要求 outputs/gen4/FREEZE_G4.json 已落盘且检查点 sha256 / DDIM 步数一致；
  --allow-mini（每解剖 ≤ 5 例）只用于冒烟。不读 Test。

用法：
  # 生成（Val 阶段，冻结之后）：G1.2 主臂拓扑 + 联合扩散，u 采样与 u = 0 两份掩膜
  python experiments/repr/g4_sample.py --gpu 0 --diff outputs/gen4/diff_R12s_B3/best.pt --arm R12s_B3 --topo g12files --stage val \\
      --u-modes sample,zero --steps 100 --out outputs/gen4/gen_R12s_B3/val
  # 表面层对照（Val，真实拓扑 + 真实几何；u = 条件采样 / 0 / 真码）
  python experiments/repr/g4_sample.py --gpu 0 --diff outputs/gen4/diff_R12s_B3/best.pt --arm R12s_B3 --topo real --real-set val --geo true \\
      --u-modes sample,zero,true --steps 100 --out outputs/gen4/gen_R12s_B3/condG_val
  # 冒烟（CPU，1 例，2 个 DDIM 步）
  python experiments/repr/g4_sample.py --gpu cpu --diff <scratch>/diff/final.pt --arm R12s_B3 --topo real --real-set val --bank <scratch>/bank/bank_R12s_B3 \\
      --geo true --u-modes sample,zero,true --steps 2 --uids DATASET__EXAMPLE --allow-mini --out <scratch>/sample
解释器 nnunet_v4。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_diff as DG                                                                 # noqa: E402（先绑定设备再 import torch；--gpu cpu 隐藏 GPU）
import torch                                                                         # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g4_common as G4                                                               # noqa: E402
import g0_common as G                                                                # noqa: E402

TAG_X, TAG_K, TAG_D = 0x6734, 0x6735, 0x6736                                          # x_T、条件采样的固定噪声、供体
FREEZE = G4.OUT / "FREEZE_G4.json"
MAX_MINI = 5


# ------------------------------------------------------------------------------------------------
# 解码网络
# ------------------------------------------------------------------------------------------------
class Surf:
    """一个臂的展开网络 + 读出网络（冻结，FREEZE_B 同一检查点）。"""

    def __init__(self, arm, dev, ckpts=G4.SB_CKPTS, shape0=G4.SHAPE0):
        import sb_model as SB
        from generalize_b1 import Gen
        from learned_local import Decoder
        self.K = float(torch.load(shape0, map_location="cpu", weights_only=False)["K"])
        s = torch.load(Path(ckpts) / arm / "final.pt", map_location="cpu", weights_only=False)
        self.net = SB.BNeck(arm, s["hidden"], s["layers"]).to(dev); self.net.load_state_dict(s["net"]); self.net.eval()
        ck = torch.load(Path(ckpts) / arm / "shape_joint.pt", map_location="cpu", weights_only=False); assert float(ck.get("K", self.K)) == self.K
        self.gen = Gen(0, 7, ck["latent_dim"]).to(dev); self.dec = Decoder(ck["latent_dim"], ck["dec_hidden"], ck["dec_layers"]).to(dev)
        self.gen.load_state_dict(ck["gen"]); self.dec.load_state_dict(ck["dec"]); self.gen.eval(); self.dec.eval()
        for p in list(self.net.parameters()) + list(self.gen.parameters()) + list(self.dec.parameters()):
            p.requires_grad_(False)
        self.arm = arm; self.k = self.net.d; self.dev = dev; self.step = int(s["step"])
        self.sha = {n: hashlib.sha256((Path(ckpts) / arm / n).read_bytes()).hexdigest() for n in ("final.pt", "shape_joint.pt")}

    @torch.no_grad()
    def codes(self, inp, u):
        import se_model as SM
        x = SM.to_dev(inp, self.K, self.dev); Zs, Zj = self.net.expand(x, torch.as_tensor(np.asarray(u, np.float32), device=self.dev))
        return Zs, Zj

    @torch.no_grad()
    def rasterise(self, inp, Zs, Zj, Cg, R, shape, sp, chunk=250_000, workers=8):
        """= encode_shape.Support.rasterise / rasterise（支撑内体素中心求 Φ，Φ < 0 为前景）。Cg：自身网格的 mm 坐标。"""
        from common import support_mask
        from tree_graph import query_patches
        from train_b1 import blend
        dev = self.dev; T = lambda v, t=torch.float32: torch.as_tensor(v, dtype=t, device=dev)
        own = np.asarray(inp["owner"]); on_br = T(own >= 0, torch.bool); oc = T(np.maximum(own, 0), torch.int64); jid = T(np.maximum(inp["jid"], 0), torch.int64)
        res_br = torch.einsum("nk,nkd->nd", T(inp["B"]), Zs[oc]); z = self.gen(None, T(inp["F"])) + torch.where(on_br[:, None], res_br, Zj[jid])
        cand = np.argwhere(support_mask(Cg, R, shape, sp)); out = np.zeros(shape, bool)
        for i in range(0, len(cand), chunk):
            v = cand[i:i + chunk]; idx, wgt, off, rad = query_patches(v * sp, Cg, R, warn=False, workers=workers); cov = (idx >= 0).any(1)
            if cov.any():
                phi = blend(z, self.dec, T(idx[cov], torch.int64), T(wgt[cov]), T(off[cov]), T(rad[cov])).cpu().numpy()
                w = v[cov][phi < 0]; out[w[:, 0], w[:, 1], w[:, 2]] = True
        return out


# ------------------------------------------------------------------------------------------------
# 一例：几何 + 各模式 u → 掩膜
# ------------------------------------------------------------------------------------------------
class Guards:
    def __init__(self):
        te = G.OUT / "train_ext.json"; tc = G.OUT / "train_crop.json"
        self.lim = json.loads(te.read_text())["by_anat"] if te.exists() else {a: [np.inf] * 3 for a in G.AN_ORDER}
        self.crop_max = {a: v["max"] for a, v in json.loads(tc.read_text())["by_anat"].items()} if tc.exists() else {a: np.inf for a in G.AN_ORDER}


def decode_case(S, GD, sid, an, par, toks, base_rep, real, sp, uid, donor, out, workers, keep=True, clean=False):
    """toks：{模式: 码流编号 token (n, D)}（几何各模式相同）。→ jsonl 的一行（并写掩膜与 diag）。
    clean（§82.42.78 A，缺省关）：keep_components 之后再做 g5_clean.clean6（删无 6 邻居的前景体素），行里记 clean6 = {模式: {passes, removed}}。"""
    from tree_reconstruct import keep_components
    t0 = time.monotonic(); m0 = next(iter(toks)); z, sb, _ = G4.split_tok(toks[m0], par)
    for m, tk in toks.items():                                               # 几何维必须逐位相同（各模式只换 u）
        assert np.array_equal(G4.split_tok(tk, par)[0], z) and np.array_equal(G4.split_tok(tk, par)[1], sb), m
    row = dict(sid=sid, an=an, uid=uid, donor=donor, nb=int(len(par)), n_root=int((np.asarray(par) < 0).sum()), spacing=[float(x) for x in sp], real_geometry=bool(real))
    finite = bool(np.isfinite(z).all() and np.isfinite(sb).all() and all(np.isfinite(t).all() for t in toks.values())); row["finite"] = finite
    if not finite:
        row["error"] = "非有限的 token"; return row
    rr = G4.build_rr(par, z, sb, an, base_rep, real); C, R, own, t = G4.anchors(rr, S.K); row["n_anchor"] = int(len(C))
    if len(C) == 0 or not np.isfinite(C).all() or not np.isfinite(R).all():
        row["empty_reason"] = "无锚点或锚点非有限"; return row
    r = R / S.K; row["tube_ext_mm"] = ((C + r[:, None]).max(0) - (C - r[:, None]).min(0)).tolist()
    lo, shape = G4.grid_box(C, R, sp); row["grid_lo"] = lo.tolist(); row["grid_shape"] = list(shape)
    if np.any(np.asarray(row["tube_ext_mm"]) > 1.5 * np.asarray(GD.lim[an])):
        row["skip_recon"] = "tube_ext>1.5×Train_max"
    elif float(np.prod(shape)) > 2.0 * GD.crop_max[an]:
        row["skip_recon"] = "grid_guard"
    depth = np.zeros(len(par), np.int64)
    for i in range(len(par)):
        depth[i] = depth[par[i]] + 1 if par[i] >= 0 else 0
    row["depth"] = int(depth.max()) + 1
    diag = dict(par=np.asarray(par, np.int32), C=C.astype(np.float32), R=R.astype(np.float32), owner=own.astype(np.int32), t=np.asarray(t, np.float32), sb=sb.astype(np.float32),
                grid_lo=lo, spacing=np.asarray(sp), K=np.array(S.K), **{f"tok_{m}": np.asarray(tk, np.float32) for m, tk in toks.items()})
    (out / "diag").mkdir(parents=True, exist_ok=True); np.savez_compressed(out / "diag" / f"{sid}.npz", **diag)
    if "skip_recon" in row:
        return row
    Cg = C - lo * sp; inp = G4.expand_inputs(rr, Cg, R, own, t, sp, S.K)
    row["mask_vox"] = {}; row["mask_ext_mm_by"] = {}; row["dice_raw"] = {}; row["t_decode"] = {}
    for m, tk in toks.items():
        t1 = time.monotonic(); _, _, u = G4.split_tok(tk, par); Zs, Zj = S.codes(inp, u)
        P = S.rasterise(inp, Zs, Zj, Cg, R, shape, sp, workers=workers)
        if uid is not None and real:
            row["dice_raw"][f"u_{m}"] = G4.dice_vs_bank(P, lo, uid)
        Pk = keep_components(P) if (keep and P.any()) else P; v = f"u_{m}"
        if clean:
            import g5_clean as CL
            Pk, st = CL.clean6(Pk); row.setdefault("clean6", {})[v] = st
        G.save_mask(out / v / "masks" / f"{sid}.npz", Pk, spacing=np.asarray(sp), donor=np.asarray(donor or ""), grid_lo=lo)
        row["mask_vox"][v] = int(Pk.sum())
        if Pk.any():
            idx = np.argwhere(Pk); row["mask_ext_mm_by"][v] = ((idx.max(0) - idx.min(0) + 1) * sp).tolist()
        row["t_decode"][v] = round(time.monotonic() - t1, 2)
    row["mask_ext_mm"] = row["mask_ext_mm_by"].get(f"u_{m0}"); row["t_total"] = round(time.monotonic() - t0, 2)
    return row


# ------------------------------------------------------------------------------------------------
# 作业
# ------------------------------------------------------------------------------------------------
def gen_jobs(a, an):
    """生成拓扑的作业表（同 g13_sample.cmd_symbols）：[(i, seed, ds)]。"""
    st = G.strata(an, "sel_ref" if a.stage == "tau" else "val")
    return [(i, G.SEED_BASE[a.stage] + i, ds) for i, ds in enumerate([d for d, c in st for _ in range(c)])]


def topo_g12files(a, an, jobs):
    assert a.stage == "tau" or a.topo_tau == G4.TOPO_TAU, "G1.2 的 Val 拓扑只按冻结的 τ = 0.5 落过盘；别的 τ 用 --topo g12model"
    src = G4.G12_SYM / ("gen_tau" if a.stage == "tau" else "gen_val"); src = (src / f"t{a.topo_tau:g}" if a.stage == "tau" else src) / "symbols"
    out = []
    for i, seed, ds in jobs:
        z = np.load(src / f"{a.stage}_{an}_t{a.topo_tau:g}_{i:04d}.npz")
        out.append(dict(error=str(z["error"])) if "error" in z.files else dict(nchild=z["nchild"].astype(np.int64), n_reject=int(z["n_reject"]), N=int(z["N"]),
                                                                              logp_N=float(z["logp_N"]), logp_topo=float(z["logp_topo"])))
    return out


def topo_g12model(a, an, jobs, dev):
    import g12_common as C2
    import g12_topo as TP
    model, ck = TP.load_model(G4.TOPO_CKPT, dev); tr, _, ds_names, _ = C2.load_data(0); lpN, _ = C2.n_prior(tr, ds_names)
    assert ds_names == model.cfg.datasets
    caps = {k: v["cap"] for k, v in json.loads((G.OUT / "cap.json").read_text())["by_anat"].items()}; ai = C1.AN_ORDER.index(an)
    res = TP.sample_trees(model, [(ai, ds_names.index(ds) + 1) for _, _, ds in jobs], caps, lpN, dev, a.topo_tau, seed=a.topo_seed)
    return [dict(error="拓扑连续超上限") if r["nchild"] is None else dict(nchild=r["nchild"].astype(np.int64), n_reject=r["n_reject"], N=r["N"], logp_topo=r["logp"]) for r in res]


def real_uids(a, an):
    if a.uids:
        return [u for u in a.uids.split(",") if G4.GB.load_tree(Path(a.bank) / a.bank_split_of(u) / f"{u}.npz")["anatomy"] == an]
    if a.real_set == "val":
        us = G.by_anat("Val")[an]
    elif a.real_set == "sel_ref":
        us = list(C1.load_split()["sel_ref"][an])
    else:
        us = [r["uid"] for r in json.loads((G.OUT / "ladder.json").read_text())["by_anat"][an]]
    return us[:a.limit] if a.limit else us


def need_freeze(a, uses_val):
    if not uses_val or a.diff is None:
        return None
    if not FREEZE.exists():
        if a.allow_mini and a.limit and a.limit <= MAX_MINI or (a.allow_mini and a.uids and len(a.uids.split(",")) <= MAX_MINI):
            print(f"[g4_sample] 冒烟：FREEZE_G4.json 不存在，--allow-mini 放行（≤ {MAX_MINI} 例 / 解剖）", flush=True); return "mini"
        raise SystemExit("FREEZE_G4.json 不存在：Val 上用扩散模型的采样要在冻结之后做（冒烟用 --allow-mini 且 --limit / --uids ≤ 5）")
    fz = json.loads(FREEZE.read_text())
    assert hashlib.sha256(Path(a.diff).read_bytes()).hexdigest() == fz["diff"]["sha256"] and a.steps == fz["ddim_steps"], "检查点或采样步数与冻结记录不一致"
    return "frozen"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="卡号，或 cpu（冒烟）"); ap.add_argument("--diff", type=Path, default=None, help="g4_diff 的检查点（EMA）")
    ap.add_argument("--arm", required=True, help="表面层臂（与扩散模型的 k 一致）"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--topo", default="g12files", choices=["g12files", "g12model", "real"]); ap.add_argument("--stage", default="tau", choices=["tau", "val", "smoke"])
    ap.add_argument("--real-set", default="sel_ref", choices=["val", "sel_ref", "ladder"]); ap.add_argument("--uids", default="", help="逗号分隔（--topo real 的冒烟）")
    ap.add_argument("--bank", type=Path, default=None, help="码库目录（缺省 outputs/gen4/bank_<臂>）")
    ap.add_argument("--geo", default="sample", choices=["sample", "true"]); ap.add_argument("--u-modes", default="sample,zero")
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--anat", default=",".join(C1.AN_ORDER)); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topo-tau", type=float, default=G4.TOPO_TAU, help="§82.42.69：拓扑段的 τ（缺省沿用 G1.2 冻结的 0.5）"); ap.add_argument("--topo-seed", type=int, default=20261020); ap.add_argument("--batch-tokens", type=int, default=48_000); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--allow-mini", action="store_true")
    ap.add_argument("--no-keep", action="store_true", help="不做 keep_components"); ap.add_argument("--mem-gb", type=float, default=30.0)
    ap.add_argument("--clean6", action="store_true", help="§82.42.78 A：keep_components 之后做 g5_clean.clean6（缺省关）")
    a = ap.parse_args(); modes = [m for m in a.u_modes.split(",") if m]
    assert set(modes) <= {"sample", "zero", "true"} and modes, modes
    if a.geo == "true" or "true" in modes:
        assert a.topo == "real", "真实几何 / 真码只在 --topo real 时可用"
    if "true" in modes:
        assert a.geo == "true", "u = true 只在真实几何下可用（对照）"
    need_model = a.geo == "sample" or "sample" in modes
    assert not need_model or a.diff is not None, "需要 --diff"
    dev = torch.device("cpu" if DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    a.bank = a.bank or (G4.OUT / f"bank_{a.arm}")
    a.bank_split_of = lambda u: "Val" if (Path(a.bank) / "Val" / f"{u}.npz").exists() else "Train"
    uses_val = (a.topo != "real" and a.stage == "val") or (a.topo == "real" and (a.real_set == "val" or bool(a.uids)))
    fz = need_freeze(a, uses_val and need_model)
    model = codec = sc = None
    if need_model:
        model, codec, ck = DG.load_model(a.diff, dev); sc = DG.DF.Sched(dev); ds_names = model.cfg.datasets
    S = Surf(a.arm, dev); GD = Guards()
    if codec is not None:
        assert codec.k == S.k, f"扩散模型 k = {codec.k} 与臂 {a.arm} 的 k = {S.k} 不一致"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sampler.json").write_text(json.dumps(dict(section="EXPERIMENT_LOG §82.42.66 第 2 阶段（G4 采样）", diff=str(a.diff), diff_step=int(ck["step"]) if need_model else None,
                                                        arm=a.arm, arm_sha256=S.sha, K=S.K, freeze=fz, args={k: str(v) for k, v in vars(a).items() if k != "bank_split_of"},
                                                        gpu=DG.GPU, time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False), encoding="utf-8")
    donors_by_ds = G.train_by_ds(); fh = open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8")
    for an in a.anat.split(","):
        ai = C1.AN_ORDER.index(an); t0 = time.monotonic(); items = []
        if a.topo == "real":
            for i, u in enumerate(real_uids(a, an)):
                bt = G4.GB.load_tree(Path(a.bank) / a.bank_split_of(u) / f"{u}.npz")
                sid = f"{'condG' if a.geo == 'true' else 'condT'}_{an}_{i:04d}"
                items.append(dict(i=i, sid=sid, seed=G.SEED_BASE["val"] + i, ds=bt["ds"], uid=u, bank=bt, nchild=bt["nchild"].astype(np.int64)))
        else:
            jobs = gen_jobs(a, an); jobs = jobs[:a.limit] if a.limit else jobs
            topo = topo_g12files(a, an, jobs) if a.topo == "g12files" else topo_g12model(a, an, jobs, dev)
            for (i, seed, ds), tp in zip(jobs, topo):
                items.append(dict(i=i, sid=f"{a.stage}_{an}_t{a.topo_tau:g}_{i:04d}", seed=seed, ds=ds, uid=None, **tp))
        items = [it for j, it in enumerate(items) if j % a.shards == a.shard and not any((a.out / f"u_{m}" / "masks" / f"{it['sid']}.npz").exists() for m in modes)]
        if not items:
            continue
        ok = [it for it in items if "error" not in it]
        for it in items:
            if "error" in it:
                fh.write(json.dumps(dict(sid=it["sid"], an=an, error=it["error"]), ensure_ascii=False) + "\n"); fh.flush()
        # 1. 扩散（每解剖成批）
        if need_model and ok:
            trees, noises, keps = [], [], []
            for it in ok:
                if a.topo == "real":
                    t = G4.prep_tree(it["bank"], ds_names); par = it["bank"]["par"].astype(np.int64); order = it["bank"]["order"].astype(np.int64)
                else:
                    t, par, order = G4.topo_tree(it["nchild"], an, it["ds"], ds_names, codec.D, uid=it["sid"])
                it["par"], it["order"] = par, order; trees.append(t)
                noises.append(np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_X])).standard_normal((t["n"] + 1, codec.D)).astype(np.float32))
                keps.append(np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_K])).standard_normal((t["n"] + 1, codec.D)).astype(np.float32))
            kmask = None
            if a.geo == "true":
                kmask = np.zeros(codec.D, bool); kmask[codec.geo_dims] = True
            res = DG.sample_trees(model, sc, codec, trees, noises, a.steps, dev, a.batch_tokens, known="tok" if kmask is not None else None, kmask=kmask,
                                  keps=keps if kmask is not None else None)
            for it, x in zip(ok, res):
                it["tok_s"] = G4.gen_to_stream_tok(x, it["order"])
        # 2. 各模式的 token → 解码
        for it in ok:
            if a.topo == "real":
                bt = it["bank"]; par = bt["par"].astype(np.int64); base = G4.load_rep(it["uid"], "os2s2"); _, sp = G4.grid_of(it["uid"]); real = True; donor = None
                tru = np.concatenate([bt["z"], bt["logsb"][:, None], bt["u"]], 1).astype(np.float64)
            else:
                par = it["par"]; rng = np.random.default_rng(np.random.SeedSequence([int(it["seed"]), ai, TAG_D])); dl = donors_by_ds[it["ds"]]
                donor = dl[int(rng.integers(len(dl)))]; base = G4.load_rep(donor, "os2s2"); _, sp = G4.grid_of(donor); real = False; tru = None
            geo = tru if a.geo == "true" else it["tok_s"]; toks = {}
            for m in modes:
                tk = np.array(geo, np.float64, copy=True)
                if m == "sample":
                    tk[:, G4.ZD + 1:] = it["tok_s"][:, G4.ZD + 1:]
                elif m == "zero":
                    tk[:, G4.ZD + 1:] = 0.0
                else:
                    tk[:, G4.ZD + 1:] = tru[:, G4.ZD + 1:]
                toks[m] = tk
            try:
                row = decode_case(S, GD, it["sid"], an, par, toks, base, real, sp, it["uid"], donor, a.out, a.workers, keep=not a.no_keep, clean=a.clean6)
            except Exception as e:                                           # noqa: BLE001（逐例记错，不中断）
                row = dict(sid=it["sid"], an=an, uid=it["uid"], error=f"{type(e).__name__}: {e}")
            row.update(stratum=it["ds"], n_reject=it.get("n_reject", 0), N=it.get("N"), logp_topo=it.get("logp_topo"), geo=a.geo, u_modes=modes, steps=a.steps if need_model else None)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            print(f"  {row['sid']}：nb {row.get('nb')}，锚点 {row.get('n_anchor')}，体素 {row.get('mask_vox')}，Dice（未去小块）{row.get('dice_raw')}"
                  f"{'，' + row['error'] if 'error' in row else ''}{'，' + row['skip_recon'] if 'skip_recon' in row else ''}", flush=True)
        print(f"[g4_sample] {an}：{len(items)} 例，{time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
