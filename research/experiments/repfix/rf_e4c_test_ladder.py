#!/usr/bin/env python3
"""Corrected representation Test copy, EXPERIMENT_LOG §82.42.20.2; source experiments/repfix/rf_e4c_val_ladder.py, replace collection with Test: by_anat("Test") (explicitly allow_test),
code bank outputs/repfix/gen/bank_R12s_B4/Test, seed_of("test", 300, i, 0), sample test_<anatomy>_t1_<i>, freeze record freeze_e4_repfix_test.json; method and settings identical
Val version of E4c layering conditions (EXPERIMENT_LOG E4 §82.42.145 pre-enrollment; for per-case Dice reference readings and qualitative images only). New file; frozen files shall only import, not modify.

Same protocol as Train on E4c (scripts/e4_e4c.sh), only replace sel_ref with Val:
  L0 real: topological, geometry, surface code all real (token from code bank bank_R12s_B4/Val is treated as known element and preserved verbatim by substitution)
           -- same as g6_ladder --known real (generator loads g5_guide + TA03; all elements known, generator inactive).
  L1 geo: topological, geometric realistic, surface code u generation —— same as g6_ladder --known geo --ckpt TA03 --eta 1 --guide-w 12 (knobs geo_exact).
  L2 none: topology real + this case pose quantification, geometry + surface generation —— same as g7_ladder --gen g7_gen --ckpt TA03 --knobs <G9-1a knobs>.
sample_id val_<anatomy>_t1_<i> (i = g0_common.by_anat("Val")[anatomy][i]; matches E4 Val reference targets_val_src.json);
seed_of('val', 200, i, 0); render R12s_B4 + clean6(g4_sample.decode_case).
config file configs/experiments/freeze_e4c_val.json must exist (validation samples are only generated after freezing). Test data is not read. Interpreter: nnunet_v4.
Usage: python experiments/repr/e4c_val_ladder.py --gpu 5 --known {real,geo,none} --out <directory> [--anat ...] [--shard i --shards n] [--workers 4]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_sample as S5                                                               # noqa: E402 (its import chain is bound to the device via --gpu)
import numpy as np                                                                   # noqa: E402
import torch                                                                         # noqa: E402

G4, C1, G = S5.G4, S5.C1, S5.G
ARM = "R12s_B4"
CKPT = "outputs/repfix/gen/train/TA03/best.pt"                                 # Correct: TA03′
K_G91A = {"eta": 1, "guide_w": 12, "guide": "geo", "g_m": 3.0, "g_kappa": 10.0, "g_npts": 12, "geo_anat": ["airway", "pulmonary", "liver"]}
FREEZE = S5.ROOT / "configs/experiments/freeze_e4_repfix_test.json"            # Test: Current Test freeze record
import os                                                                             # noqa: E402
assert os.environ.get("ARBOR_BANK", "").rstrip("/").endswith("_fix"), "ARBOR_BANK must point to the corrected bank view"



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True); ap.add_argument("--known", required=True, choices=["real", "geo", "none"])
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--s", type=int, default=300)
    ap.add_argument("--anat", default="airway,pulmonary,coronary,liver"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--mem-gb", type=float, default=10.0)
    a = ap.parse_args()
    assert a.s == 300 and FREEZE.exists() and str(a.out).startswith("outputs/repfix/e4/test/"), "Test output requirement: freeze_e4_repfix_test.json exists, s = 300, output in outputs/repfix/e4/test/"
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
    meta = dict(section="E4 §82.42.145 (e4c_val_ladder.py)", script_sha256=S5.sha(__file__), g5_sample_sha256=S5.sha(S5.__file__), generator=gen.info(),
                known=a.known, knobs=knobs, arm=ARM, clean6=True, pose="This case’s own quantified pose", args={k: str(v) for k, v in vars(a).items()}, time=time.strftime("%F %T"))
    va = G.by_anat("Test", allow_test=True); bank4 = S5.ROOT / "outputs/repfix/gen" / f"bank_{ARM}" / "Test"; bank3 = bank4; t_all = time.monotonic()   # Fix: Code bank B4 (correction chain without B3 code bank; topology nchild/par/order identical to B3, originally script asserts consistency between the two banks)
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
                    mask[:, G4.ZD + 1:] = False                                          # geometry z(12) + log s_b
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
        print(f"[e4c_val {a.known}] {an}: {len(items)} cases (failures {nerr}), {time.monotonic() - t0:.0f}s", flush=True)
    meta.update(generator_after=gen.info(), sec=round(time.monotonic() - t_all, 1))
    (a.out / f"sampler_{a.shard:02d}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[e4c_val {a.known}] Completed, {time.monotonic() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
