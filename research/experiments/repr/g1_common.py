#!/usr/bin/env python3
"""T2a 生成第 1 关（G1，EXPERIMENT_LOG §82.42.30）共用：路径、GPU 绑定、符号库读写、生成顺序 ↔ 码流编号。

只依赖 numpy（不 import torch），因此可在绑定 GPU 之前 import。只读 Train（经 g0_common / common 的划分文件），不读 Val / Test。

生成顺序（外层 Transformer 的 token 顺序）
  位置 0      虚拟超根：它的「子分支数」= 这棵（森林）的根数。Train 4505 例中 1169 例有多个根（冠脉全部 ≥ 2），
              码流用头部的 nb 让 topo_decode 知道还要再开一棵树；生成时没有 nb，所以把根数当作超根的子分支数来生成。
  位置 1..nb  全部分支，按深度逐层；同层内按父分支的顺序、再按兄弟序（= 码流编号升序）。即以超根为起点的广度优先顺序。
码流编号（geo_bitstream.topo_decode / pop_order 的规则）：栈空时新开一个根，取下一个编号；弹出分支 b 时它的子分支取连续编号、
  按编号升序入栈。gen_to_stream 按这一规则把生成顺序换回码流编号；真实数据上 stream_to_gen → gen_to_stream 恒等（建库时逐例断言）。
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/repr/g1"
SYM = OUT / "symbols"
SPLIT = OUT / "split.json"
PIDS = OUT / "pids"

P = 24                                   # 几何码维数（= geo_ctx.P）
NF = P + 2                               # 每分支字段数：k、yq×24、子分支数（子分支数在最后）
AR_N = 64                                # 子分支数支撑 0..63（= geo_bitstream.AR_N）
YQ_S = 4095                              # 几何码支撑 ±4095（= geo_bitstream.YQ_S）
AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]   # = g0_common.AN_ORDER


def pin_gpu(default=None):
    """先设 CUDA_VISIBLE_DEVICES 再 import torch（本项目出过先初始化 CUDA 误用 GPU 0 的事故）。
    取命令行的 --gpu N（没有则用已设的环境变量；都没有就报错，绝不落到缺省的 GPU 0）。绑定后脚本内一律用 cuda:0。"""
    assert "torch" not in sys.modules, "pin_gpu 必须在 import torch 之前调用"
    gpu = default
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            gpu = sys.argv[i + 1]
        elif a.startswith("--gpu="):
            gpu = a.split("=", 1)[1]
    if gpu is None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu is None or gpu == "":
        raise SystemExit("必须用 --gpu N 或环境变量 CUDA_VISIBLE_DEVICES 指定一张卡")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return str(gpu)


# ------------------------------------------------------------------------------------------------
# 生成顺序 ↔ 码流编号
# ------------------------------------------------------------------------------------------------
def bfs_order(par):
    """→ 码流编号的数组，按生成顺序排列（根按编号升序；逐层；层内按父分支顺序、再按兄弟序）。"""
    par = np.asarray(par, np.int64); nb = len(par); kids = [[] for _ in range(nb)]; order = []
    for c in range(nb):
        (kids[par[c]] if par[c] >= 0 else order).append(c)
    i = 0
    while i < len(order):
        order += kids[order[i]]; i += 1
    assert len(order) == nb, "父指针里有环或悬空"
    return np.asarray(order, np.int64)


def stream_to_gen(par, k=None, yq=None):
    """码流编号的 (par, k, yq) → 生成顺序的数组（长度 nb + 1，位置 0 = 超根）。
    gpar：父分支的生成位置（根的父 = 0）；nchild：子分支数（位置 0 = 根数）；depth：超根 0、根 1、…；sib：兄弟序（根 = 第几个根）；
    rootid：所属的根是第几个根；order：生成位置 i ≥ 1 对应的码流编号 order[i − 1]。"""
    par = np.asarray(par, np.int64); nb = len(par); order = bfs_order(par)
    pos = np.empty(nb, np.int64); pos[order] = np.arange(1, nb + 1)          # 码流编号 → 生成位置
    ar = np.bincount(par[par >= 0], minlength=nb)
    gpar = np.zeros(nb + 1, np.int64); gpar[1:] = np.where(par[order] >= 0, pos[np.maximum(par[order], 0)], 0)
    nchild = np.zeros(nb + 1, np.int64); nchild[0] = int((par < 0).sum()); nchild[1:] = ar[order]
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])                # 位置 p 的第一个子分支的生成位置
    sib = np.zeros(nb + 1, np.int64); sib[1:] = np.arange(1, nb + 1) - start[gpar[1:]]
    depth = np.zeros(nb + 1, np.int64); rootid = np.zeros(nb + 1, np.int64)
    for i in range(1, nb + 1):                                               # 父位置总在前面
        depth[i] = depth[gpar[i]] + 1; rootid[i] = sib[i] if gpar[i] == 0 else rootid[gpar[i]]
    out = dict(gpar=gpar, nchild=nchild, depth=depth, sib=sib, rootid=rootid, order=order)
    if k is not None:
        kk = np.zeros(nb + 1, np.int64); kk[1:] = np.asarray(k, np.int64)[order]; out["k"] = kk
    if yq is not None:
        yy = np.zeros((nb + 1, P), np.int64); yy[1:] = np.asarray(yq, np.int64)[order]; out["yq"] = yy
    return out


def gen_to_stream(nchild):
    """生成顺序的子分支数（位置 0 = 根数）→ (码流编号的 par, sidx)；sidx[i] = 生成位置 i ≥ 1 的码流编号（sidx[0] = −1）。
    编号规则与 geo_bitstream.topo_decode 相同：栈空时新开一个根；弹出 b 时其子分支取连续编号、按升序入栈。"""
    nchild = np.asarray(nchild, np.int64); nb = len(nchild) - 1
    assert int(nchild.sum()) == nb, "子分支数之和必须等于分支数（广度优先队列恰好排空）"
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])
    sidx = np.full(nb + 1, -1, np.int64); par = np.full(nb, -1, np.int64); nxt = 0
    for r in range(int(start[0]), int(start[0] + nchild[0])):
        sidx[r] = nxt; nxt += 1; st = [r]
        while st:
            b = st.pop(); ch = list(range(int(start[b]), int(start[b] + nchild[b])))
            for c in ch:
                sidx[c] = nxt; par[nxt] = sidx[b]; nxt += 1
            st.extend(ch)
    assert nxt == nb and (sidx[1:] >= 0).all()
    return par, sidx


# ------------------------------------------------------------------------------------------------
# 符号库：每解剖一个 npz（uid、ds、off、par、k、yq）
# ------------------------------------------------------------------------------------------------
def save_library(an, rows, path=None):
    """rows：[dict(uid, ds, par, k, yq)]（码流编号）。原子写入。"""
    path = Path(path or SYM / f"{an}.npz"); path.parent.mkdir(parents=True, exist_ok=True)
    nb = np.array([len(r["par"]) for r in rows], np.int64); off = np.concatenate([[0], np.cumsum(nb)])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, uid=np.array([r["uid"] for r in rows]), ds=np.array([r["ds"] for r in rows]), anatomy=np.array(an),
                        off=off, par=np.concatenate([r["par"] for r in rows]).astype(np.int32),
                        k=np.concatenate([r["k"] for r in rows]).astype(np.int16),
                        yq=np.concatenate([r["yq"] for r in rows]).astype(np.int16).reshape(-1, P))
    tmp.replace(path)


def load_library(anats=AN_ORDER):
    """→ {uid: dict(uid, ds, an, par, k, yq)}（码流编号，int64）。"""
    out = {}
    for an in anats:
        z = np.load(SYM / f"{an}.npz"); off = z["off"]; par, k, yq = z["par"], z["k"], z["yq"]
        for i, (u, ds) in enumerate(zip(z["uid"], z["ds"])):
            s = slice(int(off[i]), int(off[i + 1]))
            out[str(u)] = dict(uid=str(u), ds=str(ds), an=an, par=par[s].astype(np.int64), k=k[s].astype(np.int64), yq=yq[s].astype(np.int64))
    return out


def load_split():
    return json.loads(SPLIT.read_text())


def note_pid(name, pid):
    PIDS.parent.mkdir(parents=True, exist_ok=True)
    with open(PIDS, "a") as fh:
        fh.write(f"{name} {pid}\n")


# ------------------------------------------------------------------------------------------------
# 模型输入：一棵树的生成顺序数组；一批树补齐
# ------------------------------------------------------------------------------------------------
def prep_tree(sym, an_idx, ds_idx):
    """符号库的一行（码流编号）→ 生成顺序数组（位置 0 = 超根）。ds_idx：数据集下标（1 起；0 留给「不给数据集」）。"""
    g = stream_to_gen(sym["par"], sym["k"], sym["yq"])
    return dict(uid=sym["uid"], an=sym["an"], ds=sym["ds"], an_idx=int(an_idx), ds_idx=int(ds_idx), n=len(sym["par"]),
                k=g["k"].astype(np.int16), yq=g["yq"].astype(np.int16), nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32),
                depth=g["depth"].astype(np.int16), sib=g["sib"].astype(np.int16), rootid=g["rootid"].astype(np.int16))


def collate(trees, need_anc=False, ds_drop=None):
    """→ numpy 数组的 dict，补齐到 (B, T)，T = 批内最大分支数 + 1。ds_drop：(B,) 布尔，True 的树数据集下标换成 0。
    need_anc：另给祖先矩阵 anc (B, T, T)（anc[b, j, a] = a 是 j 的祖先，超根是所有分支的祖先）；补齐的行只看位置 0，避免整行被屏蔽。"""
    B = len(trees); T = max(t["n"] for t in trees) + 1
    out = dict(k=np.zeros((B, T), np.int64), yq=np.zeros((B, T, P), np.int64), nchild=np.zeros((B, T), np.int64), gpar=np.zeros((B, T), np.int64),
               depth=np.zeros((B, T), np.int64), sib=np.zeros((B, T), np.int64), rootid=np.zeros((B, T), np.int64), valid=np.zeros((B, T), bool),
               an=np.array([t["an_idx"] for t in trees], np.int64), ds=np.array([t["ds_idx"] for t in trees], np.int64))
    if ds_drop is not None:
        out["ds"] = np.where(ds_drop, 0, out["ds"])
    if need_anc:
        out["anc"] = np.zeros((B, T, T), bool)
    for b, t in enumerate(trees):
        n = t["n"] + 1
        for key in ("k", "yq", "nchild", "gpar", "depth", "sib", "rootid"):
            out[key][b, :n] = t[key]
        out["valid"][b, :n] = True
        if need_anc:
            A = out["anc"][b]; gp = t["gpar"]
            for i in range(1, n):
                A[i] = A[gp[i]]; A[i, gp[i]] = True
            A[n:, 0] = True
    return out


def make_batches(lens, max_tokens, rng=None, max_sq=None, chunk=256):
    """按补齐后的 token 数（批内树数 × 最长树的位置数）凑批。rng 给定：先打乱、再在每 chunk 棵内按长度排序、最后打乱批的顺序
    （训练）；不给：全体按长度排序（评估，顺序固定）。max_sq：另限制 树数 × 位置数²（ancestors 模式的显式注意力掩码按它占显存）。"""
    lens = np.asarray(lens); n = len(lens)
    if rng is None:
        idx = np.argsort(lens, kind="stable")
    else:
        p = rng.permutation(n); idx = np.concatenate([p[i:i + chunk][np.argsort(lens[p[i:i + chunk]], kind="stable")] for i in range(0, n, chunk)])
    out, cur, mx = [], [], 0
    for i in idx:
        L = int(lens[i]) + 1; m2 = max(mx, L)
        if cur and ((len(cur) + 1) * m2 > max_tokens or (max_sq and (len(cur) + 1) * m2 * m2 > max_sq)):
            out.append(cur); cur, m2 = [], L
        cur.append(int(i)); mx = m2
    if cur:
        out.append(cur)
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out
