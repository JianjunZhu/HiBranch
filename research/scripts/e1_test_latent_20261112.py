#!/usr/bin/env python3
"""Frozen E1 Test adapters for custom/official DeepSDF and Occupancy Networks.

This file changes cohort admission, cache/output locations and raw-mask storage.
It calls the archived numerical implementations; model fitting recipes and model
selection are read from the already-recorded Val configurations. Run --dependencies
before creating the Test freeze. No GPU work is performed by that command.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/baselines"
SPLITS = ROOT / "configs/experiments/splits_v2.json"
METHODS = ("deepsdf_custom", "occnet_custom", "deepsdf_official", "occnet_official")
RAW_BANK = None


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_module(name, path):
    path = Path(path)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def cohort():
    d = json.loads(SPLITS.read_text())["datasets"]
    ids = [ds + "__" + u.replace("/", "~") for ds, v in d.items() for u in v["Test"]]
    assert ids and len(ids) == len(set(ids))
    return set(ids)


def only_test(ids):
    ids = list(ids)
    assert len(ids) == len(set(ids)), "Duplicate requested Test UIDs"
    assert set(ids) <= cohort(), "Adapter admits only the exact frozen Test cohort"
    return ids


def recorded_custom(method, tier, validation_arm=None):
    family = method.split("_")[0]
    allowed = {"deepsdf": ("z64", "z256", "z1024", "z2048", "z4096_refit"),
               "occnet": ("z64", "z256", "z1024")}[family]
    assert tier in allowed, (family, tier, allowed)
    arm = family + "_" + tier
    configs = sorted((validation_arm or BASE / arm).glob("fit_config_*.json"))
    assert configs, "Missing recorded Val fit configuration: " + arm
    cfg = json.loads(configs[0].read_text())
    for p in configs[1:]:
        other = json.loads(p.read_text())
        assert cfg == other, "Recorded shard recipes disagree: " + str(p)
    if int(cfg["dim"]) != int(tier[1:].split("_")[0]):
        raise ValueError(f"Validation code dimension disagrees with {tier}")
    ckpt = Path(cfg["ckpt"])
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    assert ckpt.is_file(), str(ckpt)
    return arm + "_nokc", cfg, configs[0], ckpt


def ds_sources(a):
    if a.experiment_dir:
        return a.experiment_dir / "specs.json", a.experiment_dir / "ModelParameters"
    pack = BASE / "deepsdf_official/resume_pack_e2000"
    return pack / "config/specs.json", pack / "state/ModelParameters"


def occnet_state(a):
    return a.experiment_dir or BASE / "occnet_official/resume_pack_it426923/state"


def dependencies(a):
    paths = [Path(__file__).resolve(), SPLITS,
             ROOT / "experiments/mixed/common.py",
             ROOT / "experiments/mixed/build_bank.py",
             ROOT / "experiments/spectral/scripts/tree_graph.py"]
    if a.method.endswith("_custom"):
        _, _, config, ckpt = recorded_custom(a.method, a.tier, a.validation_arm)
        paths += [config, ckpt, ROOT / "experiments/baselines/deepsdf_global.py",
                  ROOT / "experiments/baselines/occnet_global.py",
                  ROOT / "experiments/mixed/build_far.py",
                  ROOT / "experiments/spectral/scripts/deepsdf_baseline.py"]
    else:
        family = a.method.split("_")[0]
        repo = a.official_root / ("DeepSDF" if family == "deepsdf" else "occupancy_networks")
        paths += [ROOT / "experiments/baselines/official/off_common.py",
                  ROOT / "experiments/baselines/official/off_mesh.py",
                  ROOT / ("experiments/baselines/official/ds_decode.py" if family == "deepsdf"
                          else "experiments/baselines/official/on_decode.py")]
        if family == "deepsdf":
            specs, params = ds_sources(a)
            paths += [specs, params / "latest.pth",
                      repo / "reconstruct.py", repo / "bin/PreprocessMesh",
                      a.official_root / "shim/egl_device_shim.so"]
            paths += sorted((repo / "deep_sdf").glob("*.py"))
            paths += sorted((repo / "networks").glob("*.py"))
        else:
            paths += [occnet_state(a) / "model.pt", repo / "scripts/sample_mesh.py",
                      repo / "configs/pointcloud/onet.yaml", repo / "configs/default.yaml"]
            paths += sorted((repo / "im2mesh").rglob("*.py"))
            paths += sorted((repo / "im2mesh/utils/libmesh").glob("*.so"))
    return sorted(set(p.resolve() for p in paths), key=str)


def verify_freeze(a):
    assert a.freeze and a.freeze.is_file(), "--freeze is required before Test access"
    frozen = json.loads(a.freeze.read_text())
    assert frozen.get("split") == "Test", "Freeze must explicitly identify split Test"
    hashes = {}
    for key, value in frozen["sha256"].items():
        p = Path(key)
        hashes[str((p if p.is_absolute() else ROOT / p).resolve())] = value
    for p in dependencies(a):
        assert str(p) in hashes, "Required dependency absent from freeze: " + str(p)
        assert p.is_file() and sha(p) == hashes[str(p)], "Frozen dependency mismatch: " + str(p)
    return sha(a.freeze)


@contextlib.contextmanager
def locked_append_open(path, mode="r", *args, **kwargs):
    """Original official decoders append one complete JSON record per context."""
    with builtins.open(path, mode, *args, **kwargs) as f:
        if "a" in mode and Path(path).name == "bytes.jsonl":
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield f
        finally:
            if "a" in mode and Path(path).name == "bytes.jsonl":
                f.flush()
                fcntl.flock(f, fcntl.LOCK_UN)


def official_open(path, mode="r", *args, **kwargs):
    if "a" in mode and Path(path).name == "bytes.jsonl":
        return locked_append_open(path, mode, *args, **kwargs)
    return builtins.open(path, mode, *args, **kwargs)


def raw_post(args):
    """Storage adapter: preserve the original decode_grid output without KC."""
    import numpy as np
    uid, bits, shape, arm, rec = args
    only_test([uid])
    raw = np.unpackbits(bits)[:int(np.prod(shape))].reshape(shape).astype(bool)
    with np.load(RAW_BANK / (uid + ".npz")) as d:
        target = np.unpackbits(d["mask_bits"])[:raw.size].reshape(shape).astype(bool)
    assert raw.shape == target.shape
    dest = Path(arm) / "masks" / (uid + ".npz")
    tmp = dest.with_name(uid + "." + str(os.getpid()) + ".tmp.npz")
    np.savez_compressed(tmp, bits=np.packbits(raw.ravel()), shape=np.asarray(shape))
    tmp.replace(dest)
    denominator = int(raw.sum()) + int(target.sum())
    score = 2.0 * int((raw & target).sum()) / max(denominator, 1)
    rec.update(ok=True, dice=round(score, 6), dice_prekeep=round(score, 6),
               n_fg=int(raw.sum()), n_fg_raw=int(raw.sum()), n_fg_ref=int(target.sum()),
               inner_kc=False, mask_sha256=sha(dest), test_adapter="20261112")
    assert np.isfinite(rec.get("tto_last", float("nan"))), "Non-finite final latent objective"
    return rec


def prepare_custom(a, ids):
    """Same original Test supervision, far sampler and box sampler, new cache root."""
    import numpy as np
    bank = a.output_root / "work/latent/bank"
    boxes = a.output_root / "work/latent/box"
    bank.mkdir(parents=True, exist_ok=True)
    boxes.mkdir(parents=True, exist_ok=True)
    base = load_module("e1_test_deepsdf_cache", ROOT / "experiments/baselines/deepsdf_global.py")
    far = load_module("e1_test_far_cache", ROOT / "experiments/mixed/build_far.py")
    base.BANK, base.BOXDIR, far.BANK = bank, boxes, bank
    for uid in ids:
        with locked(a.output_root / "work/latent/locks" / (uid + ".lock")):
            source = a.supervised_bank / (uid + ".npz")
            assert source.is_file(), "Missing frozen Test supervision: " + str(source)
            p = bank / (uid + ".npz")
            if not p.exists():
                p.symlink_to(source.resolve())
            assert p.resolve() == source.resolve()
            with np.load(source) as d:
                assert all(k in d for k in ("P", "y", "y_mesh", "C", "R")), uid
            dst = bank / (uid + ".far.npz")
            if not dst.exists():
                rec = far.one(uid, 20000, int(hashlib.sha1(uid.encode()).hexdigest()[:8], 16))
                tmp = dst.with_name(uid + ".far." + str(os.getpid()) + ".tmp.npz")
                np.savez_compressed(tmp, **rec)
                tmp.replace(dst)
            base.box_one(uid)
            append(a.output_root / "work/latent/prepared.jsonl", dict(uid=uid, source=str(source),
                   source_sha256=sha(source), far_sha256=sha(dst),
                   box_sha256=sha(boxes / (uid + ".npz"))))
    return bank, boxes


def custom(a, ids):
    global RAW_BANK
    arm_name, cfg, _, ckpt = recorded_custom(a.method, a.tier, a.validation_arm)
    RAW_BANK, boxes = prepare_custom(a, ids)
    if a.prepare_only:
        return
    mod = load_module("e1_test_" + a.method,
                      ROOT / ("experiments/baselines/" + a.method.split("_")[0] + "_global.py"))
    mod.BANK, mod.BOXDIR = RAW_BANK, boxes
    mod.assert_not_test, mod.post_one = only_test, raw_post
    # Input list was checked before invoking original fitting code. Its independent
    # train-overlap assertion and numerical self-check remain intact.
    mod.resolve_uids = lambda spec: only_test(ids)
    arm = a.output_root / "arms" / arm_name
    arm.mkdir(parents=True, exist_ok=True)
    pts = cfg["pts"]
    kw = dict(ckpt=str(ckpt), arm_dir=str(arm), uids="adapter-checked-test", shard="0/1",
              batch=a.batch, micro=a.micro if a.micro is not None else cfg["micro"],
              tto_steps=cfg["tto_steps"], tto_lr=cfg["tto_lr"], tto_init_std=cfg["tto_init_std"],
              pts=pts["band"], far_pts=pts["far"], box_pts=pts["box"],
              post_workers=a.post_workers, device="cuda:0", threads=a.threads,
              ctr_pts=pts.get("ctr", 0), use_train_codes=False, n_train_codes=0)
    mod.fit_main(SimpleNamespace(**kw))


def official_modules(a):
    """Only the cohort guard changes; mask loading and meshing remain original."""
    work = a.output_root / "work/official"
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "experiments/baselines/official"))
    common = load_module("off_common", ROOT / "experiments/baselines/official/off_common.py")
    common.assert_not_test, common.read_uids = only_test, lambda p: only_test(Path(p).read_text().splitlines())
    common.BANK, common.WORK = a.native_bank, work
    mesh = load_module("e1_off_mesh", ROOT / "experiments/baselines/official/off_mesh.py")
    mesh.MESH = work / "mesh"
    return common, mesh, work


def prepare_official(a, ids, common, mesh, work):
    family = a.method.split("_")[0]
    repo = a.official_root / ("DeepSDF" if family == "deepsdf" else "occupancy_networks")
    sys.path.insert(0, str(repo))
    if family == "occnet":
        # Use the archived official sample_mesh numerical code and compiled
        # extensions, in the compatible official_occnet Python environment.
        sample = load_module("e1_onet_sample", repo / "scripts/sample_mesh.py")
        pc, points = work / "onet_build/4_pointcloud", work / "onet_build/4_points"
        pc.mkdir(parents=True, exist_ok=True); points.mkdir(parents=True, exist_ok=True)
        options = sample.parser.parse_args([str(work / "mesh/off"), "--resize", "--packbits", "--float16",
                                           "--pointcloud_folder", str(pc), "--points_folder", str(points)])
    for uid in ids:
        with locked(work / "locks" / (uid + ".lock")):
            mesh.one(uid)
            if family == "occnet":
                if not (pc / (uid + ".npz")).exists() or not (points / (uid + ".npz")).exists():
                    sample.process_path(str(work / "mesh/off" / (uid + ".off")), options)
                assert (pc / (uid + ".npz")).is_file() and (points / (uid + ".npz")).is_file(), \
                    "Official sample_mesh rejected mesh: " + uid
            else:
                dst = work / "deepsdf_data/SdfSamples/mixed" / uid.split("__")[0] / (uid + ".npz")
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, PANGOLIN_WINDOW_URI="headless://",
                               EGL_DEVICE_ID=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                               LD_PRELOAD=str(a.official_root / "shim/egl_device_shim.so"))
                    env["LD_LIBRARY_PATH"] = str(a.official_root / "deps/install/lib") + ":" + env.get("LD_LIBRARY_PATH", "")
                    subprocess.run([str(repo / "bin/PreprocessMesh"), "-m",
                                    str(work / "mesh/obj" / uid.split("__")[0] / uid / "model.obj"),
                                    "-o", str(dst), "-t"], env=env, check=True, timeout=1800)
                assert dst.is_file(), str(dst)
    return repo


def official(a, ids):
    common, mesh, work = official_modules(a)
    repo = prepare_official(a, ids, common, mesh, work)
    if a.prepare_only:
        return
    family = a.method.split("_")[0]
    arm = a.output_root / "arms" / a.method
    arm.mkdir(parents=True, exist_ok=True)
    job_id = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]
    lists = work / "lists" / job_id
    lists.mkdir(parents=True, exist_ok=True)
    uidfile = lists / "test.txt"
    uidfile.write_text("\n".join(ids) + "\n")
    os.chdir(repo)
    if family == "deepsdf":
        specs, params = ds_sources(a)
        exp = work / "deepsdf_exp"
        exp.mkdir(parents=True, exist_ok=True)
        with locked(work / "locks/deepsdf_exp.lock"):
            for link, source in ((exp / "specs.json", specs), (exp / "ModelParameters", params)):
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(source.resolve())
                if link.resolve() != source.resolve():
                    raise ValueError(f"Different checkpoint already linked at {link}. Use a fresh --output-root.")
        split = {"mixed": {}}
        for uid in ids:
            split["mixed"].setdefault(uid.split("__")[0], []).append(uid)
        splitfile = lists / "test.json"
        splitfile.write_text(json.dumps(split))
        # The archived D3 patch only skips mesh extraction. Optimization stays
        # exactly the original 800-step reconstruct.py implementation.
        text = (repo / "reconstruct.py").read_text()
        assert "save_latvec_only = True" in text, "Requires archived D3 compatibility patch"
        sys.argv = [str(repo / "reconstruct.py"), "-e", str(exp), "-c", "latest", "--split", str(splitfile),
                    "-d", str(work / "deepsdf_data"), "--skip"]
        runpy.run_path(str(repo / "reconstruct.py"), run_name="__main__")
        mod = load_module("e1_ds_decode", ROOT / "experiments/baselines/official/ds_decode.py")
        mod.open = official_open
        sys.argv = [str(mod.__file__), "-e", str(exp), "-c", "latest", "--uids-file", str(uidfile), "--arm-dir", str(arm)]
        mod.main()
    else:
        cat = work / "onet_data" / job_id / "mixed"
        cat.mkdir(parents=True, exist_ok=True)
        for uid in ids:
            target = cat / uid
            target.mkdir(exist_ok=True)
            for kind, filename in (("4_points", "points.npz"), ("4_pointcloud", "pointcloud.npz")):
                dest = target / filename
                if not dest.exists():
                    dest.symlink_to((work / "onet_build" / kind / (uid + ".npz")).resolve())
        (cat / "test.lst").write_text("\n".join(ids))
        state = occnet_state(a)
        cfg = lists / "onet_test.yaml"
        cfg.write_text("inherit_from: " + str(repo / "configs/pointcloud/onet.yaml") + "\n"
                       "data:\n  path: " + str(cat.parent) + "\n  voxels_file: null\n"
                       "training:\n  out_dir: " + str(state) + "\n")
        mod = load_module("e1_on_decode", ROOT / "experiments/baselines/official/on_decode.py")
        mod.open = official_open
        sys.argv = [str(mod.__file__), str(cfg), "--model-file", "model.pt", "--arm-dir", str(arm)]
        mod.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--tier", default="z256")
    parser.add_argument("--uids-file", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/e1_test_resume_20261112")
    parser.add_argument("--supervised-bank", type=Path, default=Path(os.environ.get("HIBRANCH_TEST_BANK", ROOT / "data/test_bank")))
    parser.add_argument("--native-bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", ROOT / "work/mixed_bank_v1")))
    parser.add_argument("--official-root", type=Path,
                        default=ROOT / "third_party")
    parser.add_argument("--experiment-dir", type=Path, help="Upstream experiment with specs.json and ModelParameters/latest.pth (DeepSDF), or model.pt (OccNet)")
    parser.add_argument("--validation-arm", type=Path, help="Directory of custom fit_config_*.json files")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--post-workers", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dependencies", action="store_true")
    a = parser.parse_args()
    for key in ("output_root", "official_root", "supervised_bank", "native_bank"):
        setattr(a, key, getattr(a, key).resolve())
    if a.method.endswith("_custom") and a.experiment_dir:
        parser.error("Use --validation-arm with custom models")
    if a.method.endswith("_official") and a.validation_arm:
        parser.error("Use --experiment-dir with official models")
    for key in ("experiment_dir", "validation_arm", "uids_file", "freeze"):
        if getattr(a, key):
            setattr(a, key, getattr(a, key).resolve())
    os.environ["HIBRANCH_OFFICIAL_ROOT"] = str(a.official_root)
    if a.dependencies:
        print(json.dumps([str(p) for p in dependencies(a)], indent=2))
        return
    os.chdir(ROOT)
    freeze_hash = verify_freeze(a)
    # Isolate cached meshes, codes and masks across different freezes.
    marker = a.output_root / "freezes" / (a.method + "_" + a.tier + ".sha256")
    if Path(a.tier).name != a.tier:
        parser.error("Invalid tier")
    with locked(marker.with_suffix(".lock")):
        if marker.exists() and marker.read_text() != freeze_hash:
            raise ValueError("Changed freeze. Use a fresh --output-root.")
        marker.write_text(freeze_hash)
    assert a.uids_file and a.uids_file.is_file(), "--uids-file required"
    ids = only_test([x.strip() for x in a.uids_file.read_text().splitlines() if x.strip()])
    assert ids, "Empty requested cohort"
    assert a.batch > 0 and a.threads > 0 and a.post_workers > 0
    run_id = str(os.getpid()) + "_" + str(time.time_ns())
    record = dict(run_id=run_id, method=a.method, tier=a.tier, split="Test", n=len(ids),
                  uids_sha256=sha(a.uids_file), freeze_sha256=freeze_hash,
                  gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), command=sys.argv,
                  batch=a.batch, micro=a.micro, started=time.time())
    append(a.output_root / "adapter_runs.jsonl", dict(record, status="STARTED"))
    try:
        (custom if a.method.endswith("_custom") else official)(a, ids)
    except BaseException:
        append(a.output_root / "adapter_runs.jsonl", dict(record, status="FAILED", error=traceback.format_exc()))
        raise
    append(a.output_root / "adapter_runs.jsonl", dict(record, status="PREPARED" if a.prepare_only else "COMPLETE", ended=time.time()))


if __name__ == "__main__":
    main()
