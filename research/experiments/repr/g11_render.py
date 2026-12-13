#!/usr/bin/env python3
"""G11: Decode/render the saved G9-1a sample (diag tokens + pose from same seed reconstruction + same donor) using G11's deterministic geometry prior.
Do not resample geometry (tokens unchanged), only modify the local curve before decoding:
  rootonly (root chord constraint): in the real code, the chord of the root branch is defined by the pose direction t (local system e_x; real 0–1°, G9-1a generated midpose 4° / 43° / 25° / 34°, §82.42.161);
             Rotate the first root branch minimally around its origin to align with e_x; translate all other branches as a whole to the new root tip, preserving subtree shape and orientation.
Render chain is the same as G9-1a (g4_sample.decode_case: R12s_B4 surface layer, clean6, keep_components); do not modify any frozen files (only add one layer of G4.build_rr within this process).
Usage: python g11_render.py --pick <select.json or "sid=directory" list file> --out <directory> [--gpu cpu]|N] [--fix rootonly] [--shard i --shards n]
Interpreter nnunet_v4. Read-only Train (--allow-val to process val_ samples, for frozen Val once use)."""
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
    # pick: select.json (report[an].chosen[sid].stream + args.streams) or each line "sid<TAB>directory"
    picks = []
    if a.pick.suffix == ".json":
        js = json.load(open(a.pick))
        # streams entry format name=code pkl:mask_directory
        smap = {s.split("=", 1)[0]: s.split("=", 1)[1].split(":", 1)[1] for s in js["args"]["streams"]}
        for an, rep in js["report"].items():
            for sid, c in rep["chosen"].items():
                picks.append((sid, ROOT / smap[c["stream"]]))
    else:
        for l in open(a.pick):
            if l.strip():
                sid, d = l.split(); picks.append((sid, ROOT / d))
    # Merge directory (symbolic link) → resolve to actual sampling directory (diag and samples.jsonl located here)
    import os
    picks = sorted((sid, Path(os.path.realpath(d / "u_sample" / "masks" / f"{sid}.npz")).parents[2]) for sid, d in picks)
    if a.anat:
        picks = [p for p in picks if p[0].split("_")[1] in a.anat.split(",")]
    picks = [p for i, p in enumerate(picks) if i % a.shards == a.shard]
    assert a.allow_val or not any(s.startswith("val_") for s, _ in picks), "Val sample needs --allow-val (only after freeze)"
    assert a.allow_test or not any(s.startswith("test_") for s, _ in picks), "Test sample needs --allow-test (only after final freeze)"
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
        # Verify: Consistent with save-to-disk anchor when no prior knowledge is applied (correct reconstruction of seed pose)
        if k < 3:
            FIX["mode"] = ""; zz, sb, _ = G4.split_tok(tok, par); C0, *_ = G4.anchors(G4.build_rr(par, zz, sb, an, base, False), float(z["K"])); FIX["mode"] = a.fix
            assert C0.shape == z["C"].shape and np.abs(C0 - z["C"]).max() < 1e-3, f"{sid} Pose reconstruction inconsistency"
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
    print("done", len(picks), f"{time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
