#!/usr/bin/env python3
"""Frozen Test-only COIN, TrIND, INR, explicit-reference and DGCI adapters.

The original numerical functions remain unchanged. The wrapper verifies the frozen
sources and exact Test membership before calling per-case functions, rather than
changing any original Train/Val cohort guard. ``--describe`` lists dependencies
and environments without importing a model or opening a case.
"""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_OUTPUT = ROOT / "outputs/e1_test_resume_20261112"
METHODS = ("coin", "trind", "inr", "explicit", "dgci", "dgci-prep")
SHARED = ["scripts/e1_test_legacy_20261112.py", "configs/experiments/splits_v2.json",
          "experiments/mixed/common.py", "experiments/mixed/build_bank.py"]
SOURCES = {
    "coin": ["experiments/baselines/coin/coin_fit.py", "third_party/coin/siren.py"],
    "trind": ["experiments/baselines/trind/trind_fit.py", "third_party/trind/src/models.py"],
    "inr": ["experiments/baselines/inr_codec.py", "configs/inr_fit.json"],
    "explicit": ["experiments/baselines/cap_masks.py", "experiments/mixed/evaluate.py",
                 "experiments/data_prep/probe_datasets.py"],
    "dgci": ["experiments/dgci/scripts/heldout_latent.py", "experiments/dgci/scripts/dgci_to_masks.py",
             "experiments/dgci/scripts/fit_anat_orchestrator.py", "experiments/dgci/scripts/prep_mix_dgci.py",
             "experiments/mixed/build_far.py", "experiments/baselines/deepsdf_global.py",
             "experiments/dgci/patched/dcinet.py", "third_party/dgci/dataset.py"],
}
SOURCES["dgci-prep"] = SOURCES["dgci"]
ENVIRONMENTS = {"coin": "nnunet_v4", "trind": "trind", "inr": "nnunet_v4",
                "explicit": "nnunet_v4", "dgci": "nnunet_v4", "dgci-prep": "nnunet_v4"}
DGCI_CLASSES = ("airway", "pulmonary", "coronary", "liver", "cerebral", "aorta", "mesenteric")
DGCI_SELECTED = os.getenv("HIBRANCH_DGCI_ANATOMIES", ",".join(DGCI_CLASSES)).split(",")
_MODULES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths(method, tier):
    paths = SHARED + SOURCES[method]
    if method == "dgci":
        if not set(DGCI_SELECTED) <= set(DGCI_CLASSES):
            raise ValueError("Invalid HIBRANCH_DGCI_ANATOMIES")
        paths += ["experiments/dgci/logs/anat_{}{}/checkpoints/model_final.pth".format(c, tier)
                  for c in DGCI_SELECTED]
    return paths


def validate_freeze(path, method, tier):
    data = json.loads(path.read_text())
    assert data["split"] == "Test", "freeze must explicitly authorize Test"
    hashes = data["sha256"]
    missing = [p for p in source_paths(method, tier) if p not in hashes and str(ROOT / p) not in hashes]
    assert not missing, "required sources absent from freeze: " + repr(missing)
    for name, digest in hashes.items():
        p = Path(name)
        p = p if p.is_absolute() else ROOT / p
        assert sha(p) == digest, "frozen hash mismatch: " + str(p)
    return sha(path)


def module(name, relpath):
    if name in _MODULES:
        return _MODULES[name]
    p = ROOT / relpath
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    _MODULES[name] = m
    return m


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def done(arm, uid):
    p = arm / "bytes.jsonl"
    if not p.exists() or not (arm / "masks" / (uid + ".npz")).is_file():
        return False
    with p.open() as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("uid") == uid and r.get("ok"):
                    return True
    return False


def save_mask(arm, uid, raw):
    import numpy as np
    d = arm / "masks"
    d.mkdir(parents=True, exist_ok=True)
    p = d / (uid + ".npz")
    tmp = d / ("." + uid + ".{}.tmp.npz".format(os.getpid()))
    with tmp.open("wb") as f:
        np.savez_compressed(f, bits=np.packbits(raw.ravel()), shape=np.asarray(raw.shape))
    tmp.replace(p)
    with np.load(p) as z:
        back = np.unpackbits(z["bits"])[:raw.size].reshape(tuple(z["shape"])).astype(bool)
    assert np.array_equal(back, raw), "mask serialization mismatch"


def coin(uid, tier, arm, a):
    import numpy as np
    import torch
    m = module("e1_coin_impl", "experiments/baselines/coin/coin_fit.py")
    assert tier in ("L5W20", "L5W30", "L10W28")
    work = a.output_root / "work/coin" / tier
    work.mkdir(parents=True, exist_ok=True)
    cfg = SimpleNamespace(seed=0, num_iters=50000, batch=60000, select_every=1000)
    Siren = m.official_siren()
    original = m.run_case(Siren, uid, tier, work, cfg, torch.device("cuda"))
    append(work / "bytes.jsonl", original)
    assert original["ok"] and not original["nan"], "original COIN fitting failed"
    weight = work / "weights_fp32" / (uid + ".pt")
    z = torch.load(weight, map_location="cpu")
    assert all(t.dtype == torch.float32 for t in z["best_model"].values())
    raw = m.decode(Siren, z["best_model"], z["num_layers"], z["layer_size"],
                   tuple(z["shape"]), torch.device("cuda"), half=False)
    save_mask(arm, uid, raw)
    n = m.n_params_of(*m.TIERS[tier])
    return dict(original, precision="fp32", bytes=4 * n + 6, n_scalars=n,
                dice=round(m.dice(raw, m.load_mask(uid)), 6), weights_path=str(weight),
                weights_sha256=sha(weight), kc=False, mask_roundtrip_ok=True,
                bytes_kind="fp32 network plus three uint16 shape scalars; nominal storage")


def trind(uid, tier, arm, a):
    import numpy as np
    import torch
    m = module("e1_trind_impl", "experiments/baselines/trind/trind_fit.py")
    assert tier in m.TIERS
    d = np.load(m.BANK / (uid + ".npz"))
    mk = m.load_mask(d)
    sp = d["spacing"].astype(np.float64)
    t0 = time.monotonic()
    mesh = m.mask_mesh(mk, sp)
    mesh_n, center, scale = m.normalise(mesh)
    model = m.official_models()
    L, D = m.TIERS[tier]
    snap, snap_i, final, losses, stats = m.fit(model, mesh_n, mesh_n.contains, L, D,
                                             torch.device("cuda"), epochs=6000, seed=1997, foreach=False)
    assert snap_i == 5500 and np.isfinite(losses).all(), "TrIND snapshot/loss failure"
    (arm / "weights").mkdir(parents=True, exist_ok=True)
    (arm / "logs").mkdir(parents=True, exist_ok=True)
    wp = arm / "weights" / (uid + ".pth")
    torch.save(dict(state_dict={k: v.cpu() for k, v in snap.items()}, center=center.tolist(),
                    scale=float(scale), n_blocks=L, d_hidden=D, shape=list(mk.shape),
                    spacing=sp.tolist(), snapshot_iter=snap_i), wp)
    z = torch.load(wp, map_location="cpu")
    assert all(torch.equal(z["state_dict"][k], snap[k].cpu()) for k in snap)
    raw = m.decode(model, z["state_dict"], L, D, tuple(z["shape"]), z["spacing"],
                   np.asarray(z["center"]), z["scale"], torch.device("cuda"))
    save_mask(arm, uid, raw)
    n = sum(v.numel() for v in snap.values())
    rec = dict(uid=uid, ds=uid.split("__")[0], tier=tier, ok=True, n_scalars=n, bytes=4 * n,
               side_scalars=4, labels="mesh", snapshot_iter=snap_i, seed=1997, adam_foreach=False,
               kc=False, precision="fp32", dice=round(m.dice(raw, mk), 6), shape=list(mk.shape),
               loss_first=losses[0], loss_last=losses[-1], total_sec=round(time.monotonic()-t0, 2),
               weights_path=str(wp), weights_sha256=sha(wp))
    (arm / "logs" / (uid + ".json")).write_text(json.dumps(dict(rec, loss_every10=losses,
                                                                  resample_stats=stats)))
    return rec


def inr(uid, tier, arm, a):
    import torch
    m = module("e1_inr_impl", "experiments/baselines/inr_codec.py")
    w = int(tier.removeprefix("w")) if hasattr(str, "removeprefix") else int(tier.lstrip("w"))
    assert w in (24, 32, 48, 64)
    choice = json.loads((ROOT / "configs/inr_fit.json").read_text())
    assert float(choice["sigma"]) == 2.0
    cfg = SimpleNamespace(steps=15000, lr=1e-3, batch=65536, seed=0)
    rec = m.run_case_fp32(uid, w, float(choice["sigma"]), arm, cfg, torch.device("cuda"))
    rec.update(kc=False, choice_sha256=sha(ROOT / "configs/inr_fit.json"))
    return rec


def explicit(uid, tier, arm, a):
    m = module("e1_explicit_impl", "experiments/baselines/cap_masks.py")
    # The frozen no-KC reference uses the same decode/rasterization functions.
    # Replacing only this postprocessor is exactly nk_b5.py's published raw path.
    m.keep_components = lambda raw: raw
    m.OUT_DIR = arm
    (arm / "masks").mkdir(parents=True, exist_ok=True)
    rec = m.one(uid)
    rec["kc"] = False
    return rec


def dgci_prep(uid, tier, arm, a):
    import numpy as np
    work = a.output_root / "work/dgci"
    bank = work / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    src = Path(os.environ.get("HIBRANCH_TEST_BANK", ROOT / "data/test_bank")) / (uid + ".npz")
    assert src.is_file(), "missing frozen Test supervision: " + str(src)
    dst = bank / (uid + ".npz")
    if not dst.exists():
        dst.symlink_to(src.resolve())
    if dst.resolve() != src.resolve():
        raise ValueError(f"Different cached supervision for {uid}")
    far = module("e1_dgci_far", "experiments/mixed/build_far.py")
    far.BANK = bank
    farfile = bank / (uid + ".far.npz")
    if not farfile.exists():
        data = far.one(uid, 20000, int(hashlib.sha1(uid.encode()).hexdigest()[:8], 16))
        tmp = bank / (uid + ".far.{}.tmp.npz".format(os.getpid()))
        np.savez_compressed(tmp, **data)
        tmp.replace(farfile)
    box = module("e1_dgci_box", "experiments/baselines/deepsdf_global.py")
    box.BANK = bank
    box.BOXDIR = work / "box"
    box.BOXDIR.mkdir(parents=True, exist_ok=True)
    box.box_one(uid)
    prep = module("e1_dgci_prep", "experiments/dgci/scripts/prep_mix_dgci.py")
    prep.BANK = bank
    prep.BOX = box.BOXDIR
    data = work / "data"
    rec = prep.prep_one(uid, data)
    assert not rec.get("FAILED"), rec
    assert (data / "surface_pts_n_normal" / (uid + ".mat")).is_file()
    assert (data / "free_space_pts" / (uid + ".mat")).is_file()
    return dict(rec, ok=True, data_path=str(data))


def dgci(uid, tier, arm, a):
    import numpy as np
    import torch
    D = int(tier)
    assert D in (128, 1152, 2304, 2880, 3072)
    # Multiple capacity tasks may request the same deterministic preparation.
    lk = a.output_root / "work/dgci/prep_locks" / uid
    lk.parent.mkdir(parents=True, exist_ok=True)
    with lk.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prep_rec = dgci_prep(uid, tier, arm, a)
    d = np.load(Path(os.environ.get("HIBRANCH_TEST_BANK", ROOT / "data/test_bank")) / (uid + ".npz"))
    cls = str(d["anatomy"])
    if cls not in DGCI_SELECTED:
        raise ValueError(f"Anatomy {cls} not covered by frozen checkpoints")
    recipe = module("dgci_recipe", "experiments/dgci/scripts/fit_anat_orchestrator.py")
    ckpt = ROOT / "experiments/dgci/logs" / ("anat_{}{}".format(cls, D)) / "checkpoints/model_final.pth"
    latents = a.output_root / "work/dgci/latents" / ("anat_{}{}".format(cls, D))
    out = latents / uid
    out.mkdir(parents=True, exist_ok=True)
    lj = out / (uid + "_latent.json")
    if not lj.exists():
        fit = module("e1_dgci_fit", "experiments/dgci/scripts/heldout_latent.py")
        args0 = sys.argv[:]
        sys.argv = recipe.fit_args(ckpt, D, uid, prep_rec["data_path"], out)
        try:
            with (out / ("fit_{}.log".format(time.time_ns()))).open("w") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    fit.main()
        finally:
            sys.argv = args0
    latent = json.loads(lj.read_text())
    assert latent["steps"] == 5000 and latent["frozen_max_delta"] == 0.0
    dec = module("e1_dgci_decode", "experiments/dgci/scripts/dgci_to_masks.py")
    ns = SimpleNamespace(ckpt=str(ckpt), latent_dim=D, num_instances=recipe.instances(ckpt, D), latents=str(latents),
                         no_kc=True, voxel_offset=0.0)
    dec.BANK = Path(os.environ.get("HIBRANCH_TEST_BANK", ROOT / "data/test_bank"))
    dec.OUT_DIR = arm
    (arm / "masks").mkdir(parents=True, exist_ok=True)
    model = dec.load_model(ns)
    rec = dec.one(uid, model, ns)
    rec.update(anat=cls, fit_steps=5000, fit_precision="bf16", latent_precision="fp32",
               decode_precision="fp32", latent_sha256=sha(lj), ckpt_sha256=sha(ckpt),
               frozen_max_delta=0.0, seed=0, latent_path=str(lj))
    del model
    torch.cuda.empty_cache()
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--tier", default="")
    p.add_argument("--arm")
    p.add_argument("--freeze", type=Path)
    p.add_argument("--uids-file", type=Path)
    p.add_argument("--output-root", type=Path, default=ALLOWED_OUTPUT)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--mem-gb", type=float, default=0)
    p.add_argument("--describe", action="store_true")
    a = p.parse_args()
    if a.describe:
        methods = [a.method] if a.method else list(METHODS)
        print(json.dumps({m: dict(environment=ENVIRONMENTS[m], required_hash_paths=source_paths(m, a.tier or "128"))
                          for m in methods}, indent=2))
        return
    assert a.method and a.freeze and a.uids_file
    a.output_root = a.output_root.resolve()
    a.output_root.relative_to(ALLOWED_OUTPUT.resolve())
    assert a.tier or a.method in ("explicit", "dgci-prep")
    frozen_sha = validate_freeze(a.freeze, a.method, a.tier)
    split = json.loads((ROOT / "configs/experiments/splits_v2.json").read_text())["datasets"]
    expected = {ds + "__" + u.replace("/", "~") for ds, v in split.items() for u in v["Test"]}
    assert expected
    ids = [u.strip() for u in a.uids_file.read_text().splitlines() if u.strip()]
    assert ids and len(ids) == len(set(ids)) and set(ids) <= expected, "requires unique exact Test UIDs"
    arm_name = a.arm or {"coin": "coin_{}_fp32", "trind": "trind_{}_nokc", "inr": "inr704fp32_{}",
                         "explicit": "b5_explicit_nokc", "dgci": "dgci_anat{}_hv0", "dgci-prep": "dgci_prep"}[a.method].format(a.tier)
    assert Path(arm_name).name == arm_name
    arm = a.output_root / "arms" / arm_name
    arm.mkdir(parents=True, exist_ok=True)
    if a.method not in ("explicit", "dgci-prep"):
        import torch
        torch.set_num_threads(a.threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if a.mem_gb:
            torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    fn = globals()[a.method.replace("-", "_")]
    failed = 0
    for uid in ids:
        lockpath = a.output_root / "work/locks" / arm_name / uid
        lockpath.parent.mkdir(parents=True, exist_ok=True)
        with lockpath.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("BUSY", uid, flush=True)
                continue
            if done(arm, uid) and a.method != "dgci-prep":
                print("REUSE", uid, flush=True)
                continue
            t0 = time.monotonic()
            try:
                rec = fn(uid, a.tier, arm, a)
            except Exception as ex:
                traceback.print_exc()
                rec = dict(uid=uid, ok=False, error=repr(ex))
            rec.update(split="Test", method=a.method, tier=a.tier, freeze_sha256=frozen_sha,
                       gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""), pid=os.getpid(),
                       adapter_sec=round(time.monotonic()-t0, 3), finished=time.strftime("%F %T"))
            append(arm / "bytes.jsonl", rec)
            print("CASE_DONE", json.dumps({k: rec.get(k) for k in ("uid", "method", "tier", "ok", "adapter_sec", "error")}), flush=True)
            if not rec.get("ok"):
                failed += 1
    if failed:
        raise SystemExit("{} cases failed; retained errors for bounded retry".format(failed))
    print("E1_LEGACY_GROUP_DONE", flush=True)


if __name__ == "__main__":
    main()
