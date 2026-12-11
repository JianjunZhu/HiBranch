#!/usr/bin/env python3
"""G11：把已落盘的 G9-1a 样本（diag 里的 token + 同种子重建的位姿 + 同一供体）按 G11 的确定性几何先验重新解码 / 渲染。
不重新采样几何（token 原样），只改解码前的局部系曲线：
  rootonly（根弦约束）：真实码里根分支的弦按定义就是位姿方向 t（局部系 e_x；真实 0–1°，G9-1a 生成中位 4° / 43° / 25° / 34°，§82.42.161）；
             把第一个根分支绕其起点最小旋转到 e_x，其余分支整体平移到新的根末端（子树形状与朝向不变）。
渲染链与 G9-1a 相同（g4_sample.decode_case：R12s_B4 表面层、clean6、keep_components）；不改任何冻结文件（只在本进程内包一层 G4.build_rr）。
用法：python g11_render.py --pick <select.json 或 "sid=目录" 列表文件> --out <目录> [--gpu cpu|N] [--fix rootonly] [--shard i --shards n]
解释器 nnunet_v4。只读 Train（--allow-val 才处理 val_ 样本，供冻结后的 Val 一次使用）。"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
if "--gpu" not in sys.argv:
    sys.argv[1:1] = ["--gpu", "cpu"]
import g5_sample as S5  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

G4 = S5.G4
_orig_build_rr = G4.build_rr
FIX = {"mode": ""}


def rot_min(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if c < -0.999999:
        ax = np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [0, 0, 1]); ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + Vx + Vx @ Vx / (1 + c)


def rootonly(curve, par):
    par = np.asarray(par); Dc = np.asarray(curve, np.float64).reshape(len(par), 4, 3).copy(); r0 = int(np.flatnonzero(par < 0)[0])
    Rm = rot_min(Dc[r0, 0] - Dc[r0, 3], np.array([1.0, 0, 0])); old_end = Dc[r0, 0].copy()
    Dc[r0] = (Dc[r0] - Dc[r0, 3]) @ Rm.T + Dc[r0, 3]; delta = Dc[r0, 0] - old_end
    sub = np.zeros(len(par), bool); sub[r0] = True
    for i in range(len(par)):
        if par[i] >= 0 and sub[par[i]]:
            sub[i] = True
    sub[r0] = False; Dc[sub] += delta
    return Dc.reshape(len(par), 12)


def build_rr_fixed(par, z, sb, anatomy, base_rep, real):
    rr = _orig_build_rr(par, z, sb, anatomy, base_rep, real)
    if FIX["mode"] in ("rootonly", "g11b"):
        rr["curve"] = rootonly(rr["curve"], par)
    if FIX["mode"] == "g11b":
        import g11b_layout as LB, fig_orient as FO
        rr["curve"] = LB.apply(rr["curve"], rr, par, anatomy, 3.0, FO.zyx_to_lps(FIX["donor"]))
    elif FIX["mode"] not in ("", "rootonly"):
        raise ValueError(FIX["mode"])
    return rr


def records(d):
    out = {}
    for f in sorted(Path(d).glob("samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); out[r["sid"]] = r
    return out


def main():
    import g4_sample as GS
    import g5_pose_model as PMm
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="cpu"); ap.add_argument("--pick", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fix", default="rootonly"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--allow-val", action="store_true"); ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--anat", default="")
    a = ap.parse_args(); FIX["mode"] = a.fix; G4.build_rr = build_rr_fixed
    torch.set_num_threads(a.threads); dev = torch.device("cpu" if S5.DG.GPU == "cpu" else "cuda:0")
    # pick：select.json（report[an].chosen[sid].stream + args.streams）或 每行 "sid<TAB>目录"
    picks = []
    if a.pick.suffix == ".json":
        js = json.load(open(a.pick))
        # streams 条目格式 名=代码 pkl:掩膜目录
        smap = {s.split("=", 1)[0]: s.split("=", 1)[1].split(":", 1)[1] for s in js["args"]["streams"]}
        for an, rep in js["report"].items():
            for sid, c in rep["chosen"].items():
                picks.append((sid, ROOT / smap[c["stream"]]))
    else:
        for l in open(a.pick):
            if l.strip():
                sid, d = l.split(); picks.append((sid, ROOT / d))
    # 拼合目录（符号链接）→ 解析到真正的采样目录（diag 与 samples jsonl 在那里）
    import os
    picks = sorted((sid, Path(os.path.realpath(d / "u_sample" / "masks" / f"{sid}.npz")).parents[2]) for sid, d in picks)
    if a.anat:
        picks = [p for p in picks if p[0].split("_")[1] in a.anat.split(",")]
    picks = [p for i, p in enumerate(picks) if i % a.shards == a.shard]
    assert a.allow_val or not any(s.startswith("val_") for s, _ in picks), "Val 样本需 --allow-val（只在冻结后）"
    assert a.allow_test or not any(s.startswith("test_") for s, _ in picks), "Test 样本需 --allow-test（只在最终冻结后）"
    pm = PMm.PoseModel.load(ROOT / "outputs/gen5/pose_model/pose_model.pkl"); Sf = GS.Surf("R12s_B4", dev); GD = GS.Guards()
    a.out.mkdir(parents=True, exist_ok=True); recs_cache = {}; rows = []; t0 = time.monotonic()
    meta = dict(script=str(Path(__file__).relative_to(ROOT)), sha256=S5.sha(__file__), fix=a.fix, pick=str(a.pick), time=time.strftime("%F %T"))
    (a.out / f"render_{a.shard:02d}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    for k, (sid, d) in enumerate(picks):
        if (a.out / "u_sample" / "masks" / f"{sid}.npz").exists():
            continue
        if str(d) not in recs_cache:
            recs_cache[str(d)] = records(d)
        r = recs_cache[str(d)][sid]; an = r["an"]; ai = S5.C1.AN_ORDER.index(an)
        z = np.load(d / "diag" / f"{sid}.npz"); par = z["par"].astype(np.int64); tok = z["tok_sample"].astype(np.float64)
        pose = pm.sample(an, r["stratum"], S5.rng_of(r["seed"], ai, S5.TAG_P)); base = S5.rep_with_pose(G4.load_rep(r["donor"], "os2s2"), pose)
        # 核对：不加先验时与落盘锚点一致（同种子位姿重建正确）
        if k < 3:
            FIX["mode"] = ""; zz, sb, _ = G4.split_tok(tok, par); C0, *_ = G4.anchors(G4.build_rr(par, zz, sb, an, base, False), float(z["K"])); FIX["mode"] = a.fix
            assert C0.shape == z["C"].shape and np.abs(C0 - z["C"]).max() < 1e-3, f"{sid} 位姿重建不一致"
        _, sp = G4.grid_of(r["donor"]); FIX["donor"] = r["donor"]
        try:
            row = GS.decode_case(Sf, GD, sid, an, par, {"sample": tok}, base, False, sp, None, r["donor"], a.out, a.workers, clean=True)
        except Exception as e:                                                       # noqa: BLE001
            row = dict(sid=sid, an=an, uid=None, error=f"{type(e).__name__}: {e}")
        row.update(stratum=r["stratum"], topo=r.get("topo"), pose_source=r.get("pose_source"), seed=r["seed"], s=r.get("s"), m=r.get("m"), stage=r.get("stage"),
                   generator=r.get("generator"), g11_fix=a.fix, g11_src=str(Path(d).relative_to(ROOT)))
        with open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(picks)} {time.monotonic() - t0:.0f}s", flush=True)
    print("完成", len(picks), f"{time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
