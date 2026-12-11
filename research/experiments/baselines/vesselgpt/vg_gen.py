#!/usr/bin/env python3
"""§82.42.87 / §82.42.88 VesselGPT 正式采样 + 供体约定出掩膜（只读 Train）。

采样（官方 test-stage2.ipynb 口径，同 vg_sample.py）：起始 = [EOS] + 参考树 token 的前 16 个（根节点）；generate(max_length = n_positions,
temperature 1.0, do_sample, num_beams 1, eos 256, pad 257)；解码 = tokens_to_data → |x| < 1e-2 置 0 → deserialize_pre_order_k。
token 数非 16 的倍数 / 中间含 EOS·PAD（官方解码会抛错）、或反序列化为空 → 解码失败，按缺失计（§82.42.88 第 5 条），不补采。
种子：生成 torch 种子 = sha1(vg-gen, 解剖, s, i)；参考树 = 该解剖训练 token（runs/<解剖>/tok/*.tok 排序）中按 sha1(vg-ref, 解剖, s, i) 抽一条。

样本数与命名（§82.42.88 第 3 条）：
  - 主动脉：sel_ref 主动脉例数（40），样本名 tau_aorta_t1_<i:04d>。
  - 冠脉：按单棵连通树出样【方案 A 数据适配】——样本数 = sel_ref 冠脉各例的连通树数之和（连通树定义同训练：锚点图最小生成森林中
    ≥ 2 个锚点的分量）；按 sel_ref 例的顺序 j、例内按锚点数降序的树号 k 展开，样本名 tau_coronary_t1_<i:04d>，(j, k) 记入记录。

供体（§82.42.88 第 1 条）：
  - 主动脉：G1 训练名单（split.json train 的该解剖部分）中按 sha1(vg-donor, 解剖, s, i) 抽 1 例。
  - 冠脉：每个 sel_ref 例槽 j 按 sha1(vg-donor, coronary, s, j) 抽 1 个供体例（同一例槽的各棵树共用一个供体例）；
    供体树 = 该供体例中锚点数第 k 大的连通树（「同序号」：0 = 最大，一般即左冠）；供体树少于 k + 1 棵时取其最小的一棵（记 donor_tree_fallback）。
  - 供体树对应的掩膜分量 = 该树锚点落点最多的 26 连通分量（同 vg_prep）。用其体素包围盒（mm，体素中心 i·间距）与间距。
放回体素：样本（归一化单位）的胶囊包围盒（节点 ± 半径）中心 → 供体分量包围盒中心；尺度 = 供体包围盒最长半边 / 样本包围盒最长半边
（各向同性缩放，不旋转）；在供体体素坐标系里按供体间距（可各向异性）光栅化锥台胶囊（probe_datasets.rasterise_capsules，
节点半径 = 截面 B 样条 50 点到节点中心平均距离，即等效圆截面；退化截面沿用父节点）。存盘网格 = 前景包围盒外扩 8 体素，
grid_lo 为供体体素坐标系下标；网格体素数 > 2 × Train 最大裁剪框（gen_eval 的计算保护）则不光栅化，记 skip_recon。
记录字段同 OccNet（§82.42.86 执行记录 2）：n_anchor = 节点数、finite、tube_ext_mm = 胶囊包围盒（mm）、mask_* 等。
输出 <out>/samples_s<shard>.jsonl、<out>/u_sample/masks/<sid>.npz、<out>/tok/<sid>.tok、<out>/npy/<sid>.npy（解码数组）。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vg_common as G                                         # noqa: E402

G.pin_gpu()
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
from transformers import GPT2LMHeadModel                      # noqa: E402
from Stage1.modelsMultitalk.stage1_vocaset import VQAutoEncoder   # noqa: E402
from tree_functions import tokens_to_data, deserialize_pre_order_k   # noqa: E402

sys.path.insert(0, str(G.ROOT / "experiments/data_prep"))
import probe_datasets as PD                                   # noqa: E402
import vg_tomask as TM                                        # noqa: E402

BANK = Path(os.environ.get("ARBOR_BANK", Path(__file__).resolve().parents[3] / "data/mixed_bank_v1"))
MARGIN = 8
GRID_FACTOR = 2.0


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_mask(d):
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def trees_of(uid):
    """→ (掩膜, 间距, [(锚点数, 掩膜分量号)] 按锚点数降序)；连通树 = 锚点图最小生成森林中 ≥ 2 个锚点的分量（同 vg_prep）。"""
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
    d = np.load(BANK / f"{uid}.npz"); M = load_mask(d); sp = d["spacing"].astype(np.float64)
    C = d["C"].astype(np.float64); E = d["E_all"].astype(np.int64); E = E[E[:, 0] != E[:, 1]]; E = np.unique(np.sort(E, 1), axis=0); n = len(C)
    w = np.linalg.norm(C[E[:, 0]] - C[E[:, 1]], axis=1) + 1e-9
    T = minimum_spanning_tree(coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n))).tocoo()
    nc, comp = connected_components(coo_matrix((np.ones(len(T.row)), (T.row, T.col)), shape=(n, n)), directed=False)
    lab, _ = ndi.label(M, structure=np.ones((3, 3, 3)))
    alab = lab[tuple(np.clip(np.rint(C / sp).astype(np.int64), 0, np.array(M.shape) - 1).T)]
    out = []
    for c in range(nc):
        idx = np.flatnonzero(comp == c)
        if len(idx) < 2:
            continue
        L = alab[idx]; L = L[L > 0]
        out.append((len(idx), int(np.bincount(L).argmax()) if len(L) else -1))
    out.sort(key=lambda x: -x[0])
    return lab, sp, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--anat", required=True, choices=["aorta", "coronary"])
    ap.add_argument("--run", required=True, help="runs/<解剖>（含 stage1/、gpt2/、tok/）")
    ap.add_argument("--e1", type=int, required=True)
    ap.add_argument("--e2", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "vesselgpt" else ["tau", "val"], help="10-28 §82.42.127 加：val = Val 一次，样本名 val_<解剖>_t1_<i>，例槽按 --ref-list 的 Val 名单（同 Train 时按 sel_ref）；缺省 tau 行为不变")
    ap.add_argument("--ref-list", default="", help="--stage val 时的 Val 名单 JSON {解剖: [uid…]}（g0_common.by_anat('Val') 顺序）")
    a = ap.parse_args()
    an = a.anat; run = Path(a.run); out = Path(a.out)
    (out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (out / "tok").mkdir(exist_ok=True); (out / "npy").mkdir(exist_ok=True)
    sp_json = json.loads((G.ROOT / "outputs/repr/g1/split.json").read_text())
    if a.stage in ("val", "test"):
        sel = list(json.loads(Path(a.ref_list).read_text())[an])
    else:
        sel = list(json.loads((G.ROOT / "outputs/repr/g0/subsets.json").read_text())["sel_ref"][an])
        assert sel == list(sp_json["sel_ref"][an]), "sel_ref 顺序不一致"
    train = list(sp_json["train"][an])
    crop_max = json.loads((G.ROOT / "outputs/repr/g0/train_crop.json").read_text())["by_anat"][an]["max"]
    if an == "aorta":
        slots = [dict(j=i, k=0) for i in range(len(sel))]
    else:
        slots = []
        for j, u in enumerate(sel):
            _, _, tr = trees_of(u)
            slots += [dict(j=j, k=k, sel_uid=u) for k in range(len(tr))]
    (out / f"slots_{an}.json").write_text(json.dumps(slots))
    device = torch.device("cuda")
    gpt_dir = run / "gpt2" / f"ep{a.e2}"
    model = GPT2LMHeadModel.from_pretrained(gpt_dir).to(device).eval(); max_size = model.config.n_positions
    ae = VQAutoEncoder(G.Args()).to(device)
    ae.load_state_dict(torch.load(run / "stage1" / f"ep{a.e1}.pth", map_location=device, weights_only=False)["model_state_dict"]); ae.eval()
    refs = sorted((run / "tok").glob("*.tok"))
    logf = out / f"samples_s{a.shard:02d}.jsonl"
    done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    donor_cache = {}
    for i, sl in enumerate(slots):
        sid = f"{a.stage}_{an}_t1_{i:04d}"
        if sid in done:
            continue
        t0 = time.monotonic()
        sg = seed_of("vg-gen", an, a.s, i); ref = refs[int(np.random.default_rng(seed_of("vg-ref", an, a.s, i)).integers(len(refs)))]
        dkey = i if an == "aorta" else sl["j"]
        donor = train[int(np.random.default_rng(seed_of("vg-donor", an, a.s, dkey)).integers(len(train)))]
        rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, slot=sl, seed_gen=sg, ref_tok=ref.name, generator="vesselgpt_official",
                   ckpt_gpt=str(gpt_dir), ckpt_vq=str(run / "stage1" / f"ep{a.e1}.pth"), n_positions=max_size, single_tree=(an == "coronary"))
        torch.manual_seed(sg)
        prefix = torch.load(ref, weights_only=False)[:16].unsqueeze(0).to(device)
        start = torch.cat((torch.tensor([[G.EOS]]).to(device), prefix), dim=1)
        with torch.no_grad():
            tokens = model.generate(start, max_length=max_size, temperature=1.0, do_sample=True, eos_token_id=G.EOS, pad_token_id=G.PAD, num_beams=1).flatten()
        torch.save(tokens.cpu(), out / "tok" / f"{sid}.tok")
        body = tokens[1:]
        if body.numel() and body[-1] == G.EOS:
            body = body[:-1]
        rec.update(n_tok=int(tokens.numel()), ended_eos=bool(tokens[-1].item() == G.EOS), n_body_tok_mod16=int(body.numel() % 16), n_special_inside=int((body >= 256).sum()))
        ok = False
        try:
            if rec["n_body_tok_mod16"] or rec["n_special_inside"] or body.numel() == 0:
                raise ValueError("官方解码会失败")
            data = tokens_to_data(tokens, device, ae).numpy()[0]; data[abs(data) < 1e-2] = 0
            np.save(out / "npy" / f"{sid}.npy", data)
            tree, rest = deserialize_pre_order_k(list(data.flatten()), k=39)
            if tree is None:
                raise ValueError("空树")
            C, R, E = TM.tree_to_graph(tree)
            ok = bool(np.isfinite(C).all() and np.isfinite(R).all())
            rec.update(slots=int(len(data)), leftover_slots=int(len(rest) // 39), n_anchor=int(len(C)), finite=ok)
        except Exception as e:                                                   # noqa: BLE001
            rec.update(error=repr(e)[:200], finite=False, n_anchor=0)
        if ok:
            if donor not in donor_cache:
                donor_cache[donor] = trees_of(donor)
            lab, sp, tr = donor_cache[donor]
            k = sl["k"]; kk = min(k, len(tr) - 1); rec["donor_tree"] = kk; rec["donor_tree_fallback"] = kk != k
            idx = np.argwhere(lab == tr[kk][1]) if tr[kk][1] > 0 else np.argwhere(lab > 0)
            dlo = idx.min(0) * sp; dhi = idx.max(0) * sp; dc = (dlo + dhi) / 2; dhalf = float(((dhi - dlo) / 2).max())
            R = np.abs(R); ulo = (C - R[:, None]).min(0); uhi = (C + R[:, None]).max(0); uc = (ulo + uhi) / 2; uhalf = float(((uhi - ulo) / 2).max())
            scale = dhalf / max(uhalf, 1e-12)
            Cm = (C - uc) * scale + dc; Rm = R * scale
            tlo = (Cm - Rm[:, None]).min(0); thi = (Cm + Rm[:, None]).max(0)
            ilo = np.floor(tlo / sp).astype(np.int64) - MARGIN; ihi = np.ceil(thi / sp).astype(np.int64) + MARGIN
            shp = tuple(int(x) for x in (ihi - ilo + 1))
            rec.update(spacing=sp.tolist(), scale_mm_per_unit=scale, donor_bbox_lo_mm=dlo.round(3).tolist(), donor_bbox_hi_mm=dhi.round(3).tolist(),
                       tube_ext_mm=(thi - tlo).tolist(), tube_lo_mm=tlo.tolist(), tube_hi_mm=thi.tolist(), radius_mm_median=float(np.median(Rm)))
            if float(np.prod(shp)) > GRID_FACTOR * crop_max:
                rec.update(skip_recon=True, grid_shape=list(shp), grid_lo=ilo.tolist(), mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None})
            else:
                P = PD.rasterise_capsules(Cm - ilo * sp, Rm, E, shp, sp); nz = np.argwhere(P)
                if len(nz):
                    a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = np.minimum(nz.max(0) + 1 + MARGIN, shp)
                    Q = P[tuple(slice(int(a0[t]), int(a1[t])) for t in range(3))]
                    ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist(); glo = (ilo + a0).tolist()
                    TM_save = out / "u_sample" / "masks" / f"{sid}.npz"; tmp = TM_save.with_suffix(".tmp.npz")
                    np.savez(tmp, bits=np.packbits(Q.ravel()), shape=np.array(Q.shape), spacing=sp, donor=donor, grid_lo=np.asarray(glo, np.int64)); tmp.replace(TM_save)
                    rec.update(grid_lo=glo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext})
                else:
                    rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0], mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, empty=True)
        else:
            rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None}, tube_ext_mm=None)
        rec["t_total"] = round(time.monotonic() - t0, 2)
        with open(logf, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(sid, donor, rec.get("n_anchor"), rec["mask_vox"]["u_sample"], rec["t_total"], flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
