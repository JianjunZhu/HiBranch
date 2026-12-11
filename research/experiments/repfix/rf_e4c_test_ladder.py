#!/usr/bin/env python3
"""【修正表示 Test 副本，EXPERIMENT_LOG §82.42.201 第 2 项；源 experiments/repfix/rf_e4c_val_ladder.py，只把集合换成 Test：by_anat("Test")（显式 allow_test）、
码库 outputs/repfix/gen/bank_R12s_B4/Test、种子 seed_of("test", 300, i, 0)、样本号 test_<解剖>_t1_<i>、冻结记录 freeze_e4_repfix_test.json；方法与旋钮逐字相同】
E4c 分层条件的 Val 版（EXPERIMENT_LOG E4 §82.42.145 预登记；只为逐例 Dice 等参照读数与定性图）。新文件；冻结文件一律只 import、不改。

与 Train 上 E4c（scripts/e4_e4c.sh）逐项同口径，只把 sel_ref 换成 Val：
  L0 real：拓扑、几何、表面码全部真实（码库 bank_R12s_B4/Val 的 token 作为已知元素，替换法原样保留）
           —— 同 g6_ladder --known real（生成器加载 g5_guide + TA03；全元素已知，生成器不起作用）。
  L1 geo ：拓扑、几何真实，表面码 u 生成 —— 同 g6_ladder --known geo --ckpt TA03 --eta 1 --guide-w 12（knobs geo_exact）。
  L2 none：拓扑真实 + 本例量化位姿，几何 + 表面生成 —— 同 g7_ladder --gen g7_gen --ckpt TA03 --knobs <G9-1a knobs>。
样本号 val_<解剖>_t1_<i>（i = g0_common.by_anat("Val")[解剖] 的第 i 例；与 E4 Val 目标配对 targets_val_src.json 一致）；
种子 seed_of('val', 200, i, 0)；渲染 R12s_B4 + clean6（g4_sample.decode_case）。
要求 configs/experiments/freeze_e4c_val.json 已存在（冻结后才在 Val 上出样）。不读 Test。解释器 nnunet_v4。
用法：python experiments/repr/e4c_val_ladder.py --gpu 5 --known {real,geo,none} --out <目录> [--anat ...] [--shard i --shards n] [--workers 4]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_sample as S5                                                               # noqa: E402（其 import 链先按 --gpu 绑定设备）
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

G4, C1, G = S5.G4, S5.C1, S5.G
ARM = "R12s_B4"
CKPT = "outputs/repfix/gen/train/TA03/best.pt"                                 # 修正：TA03′
K_G91A = {"eta": 1, "guide_w": 12, "guide": "geo", "g_m": 3.0, "g_kappa": 10.0, "g_npts": 12, "geo_anat": ["airway", "pulmonary", "liver"]}
FREEZE = S5.ROOT / "configs/experiments/freeze_e4_repfix_test.json"            # Test：本轮 Test 冻结记录
import os                                                                             # noqa: E402
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK 须指向修正视图"



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True); ap.add_argument("--known", required=True, choices=["real", "geo", "none"])
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--s", type=int, default=300)
    ap.add_argument("--anat", default="airway,pulmonary,coronary,liver"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--mem-gb", type=float, default=10.0)
    a = ap.parse_args()
    assert a.s == 300 and FREEZE.exists() and str(a.out).startswith("outputs/repfix/e4/test/"), "Test 出样要求 freeze_e4_repfix_test.json 已存在、s = 300、输出在 outputs/repfix/e4/test/"
    import g4_sample as GS
    dev = torch.device("cpu" if S5.DG.GPU == "cpu" else "cuda:0"); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    if a.known == "none":
        gen = S5.load_generator("g7_gen", S5.ROOT / CKPT, dev); knobs = dict(K_G91A)
    else:
        gen = S5.load_generator("g5_guide", S5.ROOT / CKPT, dev); knobs = {"eta": 1, "guide_w": 12.0, **({"geo_exact": True} if a.known == "geo" else {})}
    Sf = GS.Surf(ARM, dev); GD = GS.Guards(); D = gen.codec.D
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(section="E4 §82.42.145（e4c_val_ladder.py）", script_sha256=S5.sha(__file__), g5_sample_sha256=S5.sha(S5.__file__), generator=gen.info(),
                known=a.known, knobs=knobs, arm=ARM, clean6=True, pose="本例自己的量化位姿", args={k: str(v) for k, v in vars(a).items()}, time=time.strftime("%F %T"))
    va = G.by_anat("Test", allow_test=True); bank4 = S5.ROOT / "outputs/repfix/gen" / f"bank_{ARM}" / "Test"; bank3 = bank4; t_all = time.monotonic()   # 修正：修正码库 B4（修正链无 B3 码库；拓扑 nchild / par / order 与 B3 相同，原脚本本身就断言两库一致）
    for an in a.anat.split(","):
        uids = list(va[an]); uids = uids[:a.limit] if a.limit else uids; items = []; t0 = time.monotonic()
        for i, u in enumerate(uids):
            if i % a.shards != a.shard:
                continue
            sid = f"test_{an}_t1_{i:04d}"
            if (a.out / "u_sample" / "masks" / f"{sid}.npz").exists():
                continue
            bt = G4.GB.load_tree(bank3 / f"{u}.npz"); tp = S5.topo_arrays(bt["nchild"])
            assert np.array_equal(tp["par"], bt["par"].astype(np.int64)) and np.array_equal(tp["order"], bt["order"].astype(np.int64)), u
            rep = G4.load_rep(u, "os2s2")
            it = S5.make_item(sid, an, bt["ds"], S5.seed_of("test", a.s, i, 0), a.s, 0, tp, S5.pose_of_rep(rep, "own")); it.update(uid=u, known_D=D)
            if a.known != "none":
                b4 = G4.GB.load_tree(bank4 / f"{u}.npz")
                assert np.array_equal(b4["par"], bt["par"]) and np.array_equal(b4["order"], bt["order"]) and b4["tok"].shape == (tp["n"] + 1, D), u
                em = G4.elem_mask(tp["n"], tp["droot"], D); mask = em.copy()
                if a.known == "geo":
                    mask[:, G4.ZD + 1:] = False                                          # 只给几何维 z(12) + log s_b
                it["known"] = dict(tok=np.where(mask, b4["tok"].astype(np.float64), 0.0), mask=mask)
            items.append(it)
        if not items:
            continue
        X = []
        for k in range(0, len(items), a.chunk):
            X += gen.sample(items[k:k + a.chunk], a.s, dict(knobs))
        rows = []
        for it, x in zip(items, X):
            try:
                tk = S5.to_stream(gen, it, x); _, sp = G4.grid_of(it["uid"])
                r = GS.decode_case(Sf, GD, it["sid"], an, it["par"], {"sample": tk}, G4.load_rep(it["uid"], "os2s2"), True, sp, it["uid"], None, a.out,
                                   a.workers, clean=True)
            except Exception as e:                                                   # noqa: BLE001
                r = dict(sid=it["sid"], an=an, uid=it["uid"], error=f"{type(e).__name__}: {e}")
            r.update(stratum=it["ds"], known=a.known, seed=it["seed"], s=a.s, pose_source="own", generator=gen.kind); rows.append(r)
        with open(a.out / f"samples_s{a.shard:02d}.jsonl", "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        nerr = sum("error" in r or "empty_reason" in r for r in rows)
        print(f"[e4c_val {a.known}] {an}：{len(items)} 例（失败 {nerr}），{time.monotonic() - t0:.0f}s", flush=True)
    meta.update(generator_after=gen.info(), sec=round(time.monotonic() - t_all, 1))
    (a.out / f"sampler_{a.shard:02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[e4c_val {a.known}] 完成，{time.monotonic() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
