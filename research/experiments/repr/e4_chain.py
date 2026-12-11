#!/usr/bin/env python3
"""E4（属性控制）的整链采样：g10_chain.py 先验拓扑 / 先验位姿路径（= G9-1a 的 L3，§82.42.117）的派生，新文件；冻结文件不改。
与 g10_chain prior/prior 逐项相同的部分：拓扑 = --topo-dir 第 i 个符号；渲染供体 = rng_of(seed, 解剖序号, TAG_D) 在 train_by_ds 里抽；
  位姿 = vmf 先验 pm.sample(an, ds, rng_of(seed, ai, TAG_P))；渲染 = g4_sample.decode_case（R12s_B4，clean6）；sid = <stage>_<解剖>_t1_<i>。
另加：
  --m：候选号（种子 seed_of(stage, s, i, m)；m = 0 即 G9-1a 的样本种子）——无条件拒绝采样的候选池用。
  --stage val：Val 拓扑（--topo-dir outputs/gen5/g5final/C/topo/s200）、种子 seed_of('val', s, i, m)、Val 分层；要求 outputs/e4/FREEZE_E4.json 已存在。无 test 分支。
  --topo-free：拓扑目录不核对 v3 独立版的种子 / 变体（E4a 按叶数条件抽的符号目录用；只核对解剖与分层）。
  每个样本：属性（e4_attr.attrs_raw，生成顺序原值 token）写进 jsonl 行的 attrs；码（码流 token、par、order、gpar）写 codes/<sid>.npz。
  --codes-only：只出码与属性，不渲染。
  --from <目录>（不带 --post-scale）：读该目录 codes/ 的码原样渲染（码以 float32 存；渲染链 split_tok 本来就把 z、s_b、u 过 float32，所以与直接渲染一致）。
      --m 须与出码时相同（种子 / 供体 / 位姿由 m 派生，逐例断言种子与渲染供体一致）。
  --post-scale <属性> --from <目录>：后处理缩放对照——读 <目录>/codes 的码，所有分支 log s_b 加 log(目标 / 实得)（s_b 等比缩放整树位置与管径），
      目标取 --targets；再按同一渲染链渲染（供体、位姿取原样本的）。
knobs 原样交给生成器（--gen e4_attr；属性引导见 e4_attr.py）。解释器 nnunet_v4。
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_sample as S5                                                               # noqa: E402（其 import 链先按 --gpu 绑定设备）
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402
import e4_attr as EA                                                                 # noqa: E402

G4, C1, G = S5.G4, S5.C1, S5.G
ARM = "R12s_B4"


def topo_free(a, an, stage):
    which = "sel_ref" if stage == "tau" else "val"
    dl = [d for d, c in G.strata(an, which) for _ in range(c)]; sym = Path(a.topo_dir) / "symbols"; out = []
    for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
        z = np.load(sym / f"tau_{an}_tp_{i:04d}.npz")
        if "error" in z.files:
            out.append((i, ds, dict(error=str(z["error"])))); continue
        assert str(z["ds"]) == ds and str(z["an"]) == an, sym
        tp = S5.topo_arrays(z["nchild"]); tp.update(N=int(z["N"]), L=int(z["L"])); out.append((i, ds, tp))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--s", type=int, default=100); ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--stage", default="tau", choices=["tau", "val"]); ap.add_argument("--topo-dir", default=None); ap.add_argument("--topo-free", action="store_true")
    ap.add_argument("--gen", default="e4_attr"); ap.add_argument("--ckpt", default="outputs/gen7/train/TA03/best.pt")
    ap.add_argument("--knobs", type=json.loads, default={}); ap.add_argument("--knobs-map", type=json.loads, default={})
    ap.add_argument("--pose-model", default="outputs/gen5/pose_model/pose_model.pkl")
    ap.add_argument("--anat", default="airway,pulmonary,coronary,liver"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--mem-gb", type=float, default=12.0)
    ap.add_argument("--codes-only", action="store_true"); ap.add_argument("--post-scale", default=None, choices=[None, *EA.SCALE_ATTRS]); ap.add_argument("--from", dest="src", type=Path, default=None)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--choice", default=None, help="json {sid: m}：拒绝采样选中的候选号（逐例覆盖 --m）；配 --from-pre <目录前缀>（<前缀><m>/codes）只渲染选中者")
    ap.add_argument("--from-pre", default=None)
    a = ap.parse_args()
    assert S5.stage_of(a.s) == a.stage; assert not (a.post_scale and a.src is None), "--post-scale 需要 --from"
    if a.stage == "val":
        assert (S5.ROOT / "outputs/e4/FREEZE_E4.json").exists(), "Val 采样要求 outputs/e4/FREEZE_E4.json 已存在"
    a.topo_dir = a.topo_dir or (f"outputs/gen5/p1/topo/s{a.s}" if a.stage == "tau" else "outputs/gen5/g5final/C/topo/s200")
    import g4_sample as GS
    import g5_pose_model as PMm
    dev = torch.device("cpu" if S5.DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    gen = S5.load_generator(a.gen, S5.ROOT / a.ckpt, dev); D = gen.codec.D
    Sf = GDd = None
    if not a.codes_only:
        Sf = GS.Surf(ARM, dev); GDd = GS.Guards()
    pm = PMm.PoseModel.load(S5.ROOT / a.pose_model); donors_by_ds = G.train_by_ds()
    tgt = json.loads((S5.ROOT / a.targets).read_text()) if a.targets else {}
    choice = json.loads((S5.ROOT / a.choice).read_text()) if a.choice else None
    if choice is not None:
        assert a.from_pre and a.src is None and not a.post_scale, "--choice 配 --from-pre"
    a.out.mkdir(parents=True, exist_ok=True); (a.out / "codes").mkdir(exist_ok=True)
    meta = dict(section="E4（e4_chain.py，派生自 g10_chain prior/prior）", script_sha256=S5.sha(__file__), e4_attr_sha256=S5.sha(EA.__file__), generator=gen.info(),
                knobs=a.knobs, knobs_map=a.knobs_map, arm=ARM, clean6=True, args={k: str(v) for k, v in vars(a).items()}, time=time.strftime("%F %T"))
    t_all = time.monotonic()
    for an in a.anat.split(","):
        ai = C1.AN_ORDER.index(an); t0 = time.monotonic(); items = []
        tps = topo_free(a, an, a.stage) if a.topo_free else S5.topo_items(a, an, a.stage)
        for i, ds, tp in tps:
            if i % a.shards != a.shard or "error" in tp:
                continue
            sid = f"{a.stage}_{an}_t1_{i:04d}"
            if (a.out / ("codes" if a.codes_only else "u_sample/masks") / f"{sid}.npz").exists():
                continue
            if choice is not None and sid not in choice:                              # 拒绝采样只渲染被选中的候选：不在选择表里的样本位跳过
                continue
            m_i = int(choice[sid]) if choice is not None else a.m
            seed = S5.seed_of(a.stage, a.s, i, m_i); dl = donors_by_ds[ds]; rdon = dl[int(S5.rng_of(seed, ai, S5.TAG_D).integers(len(dl)))]
            pose = pm.sample(an, ds, S5.rng_of(seed, ai, S5.TAG_P))
            it = S5.make_item(sid, an, ds, seed, a.s, m_i, tp, pose); it.update(uid=None, rep=G4.load_rep(rdon, "os2s2"), real=False, render_uid=rdon, known_D=D, i=i)
            items.append(it)
        if not items:
            continue
        toks = []
        if choice is not None:                                                        # 拒绝采样：逐例从 <前缀><m>/codes 读选中候选的码
            for it in items:
                z = np.load(Path(a.from_pre + str(it["m"])) / "codes" / f"{it['sid']}.npz"); assert int(z["seed"]) == it["seed"] and str(z["render_uid"]) == it["render_uid"], it["sid"]
                toks.append(np.asarray(z["tok"], np.float64))
        elif a.src is not None:                                                         # 读已出的码：原样渲染（--from），或后处理缩放（--post-scale）
            for it in items:
                z = np.load(a.src / "codes" / f"{it['sid']}.npz"); assert np.array_equal(z["par"], it["par"]) and int(z["seed"]) == it["seed"], it["sid"]
                assert str(z["render_uid"]) == it["render_uid"], it["sid"]
                tk = np.asarray(z["tok"], np.float64).copy()
                if a.post_scale:
                    ag = EA.stream_to_gen_tok(tk, it["order"]); cur = EA.attrs_raw(ag, it["gpar"], an)[a.post_scale]; tv = tgt[it["sid"]][a.post_scale]
                    c = float(np.log(tv / cur)) if (np.isfinite(tv) and cur > 0) else 0.0
                    tk[:, G4.ZD] += c; it["post_scale_log"] = c
                toks.append(tk)
        else:
            kn = dict(a.knobs); kn.update(a.knobs_map.get(an, {}))
            X = []
            for k in range(0, len(items), a.chunk):
                X += gen.sample(items[k:k + a.chunk], a.s, dict(kn))
            toks = [S5.to_stream(gen, it, x) for it, x in zip(items, X)]
        rows = []
        for it, tk in zip(items, toks):
            ag = EA.stream_to_gen_tok(tk, it["order"]); A = EA.attrs_raw(ag, it["gpar"], an)
            np.savez_compressed(a.out / "codes" / f"{it['sid']}.npz", tok=np.asarray(tk, np.float32), par=np.asarray(it["par"], np.int32), order=np.asarray(it["order"], np.int32),
                                gpar=np.asarray(it["gpar"], np.int32), seed=np.array(it["seed"]), render_uid=np.array(it["render_uid"]))
            if a.codes_only:
                r = dict(sid=it["sid"], an=an)
            else:
                try:
                    base = S5.rep_with_pose(it["rep"], it["pose"]); _, sp = G4.grid_of(it["render_uid"])
                    r = GS.decode_case(Sf, GDd, it["sid"], an, it["par"], {"sample": tk}, base, False, sp, None, it["render_uid"], a.out, a.workers, clean=True)
                except Exception as e:                                               # noqa: BLE001
                    r = dict(sid=it["sid"], an=an, uid=None, error=f"{type(e).__name__}: {e}")
            r.update(stratum=it["ds"], topo="prior", pose_source="prior", seed=it["seed"], s=a.s, m=it["m"], stage=a.stage, generator=gen.kind, attrs=A,
                     target=tgt.get(it["sid"]), n_branch=int(it["n"]), post_scale_log=it.get("post_scale_log"))
            rows.append(r)
        with open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[e4_chain] {an}：{len(items)} 例（失败 {sum('error' in r or 'empty_reason' in r for r in rows)}），{time.monotonic() - t0:.0f}s", flush=True)
    meta.update(generator_after=gen.info(), sec=round(time.monotonic() - t_all, 1))
    (a.out / f"sampler_{a.shard:02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[e4_chain] 完成，{time.monotonic() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
