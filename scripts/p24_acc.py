#!/usr/bin/env python3
"""P2-4 视觉塔 patches 候选 vs 旧版: 精度对照(214帧真实画面, warm B 组协议)。
- 先做纯 CPU 校验: 快速打包(RGBPacker patches) 与 numpy 参考排列逐字节一致(全部帧)
- old chain: vision_full (NC1HWC2) -> prefixA -> prefixB -> action
- new chain: vision_patches ([512,588] fp16) -> prefixA -> prefixB -> action
比较 features / 最终动作 / 夹爪 / 有限性 / max_abs / rel_L2 / cosine; 首帧与热启动分开。
用法: p24_acc.py [--P-list 522,533] [--frames 214]
输出: /userdata/pi05-deploy/p2-test/results/p24_acc.json
"""
import argparse, ctypes as C
import io, json, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import prep_views, prep_u8, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

CASES = "/userdata/pi05-deploy/p2-test/P2-4/cases"
sys.path.insert(0, CASES)
from p2_pack import RGBPacker  # noqa: E402

VIS_OLD = ("/userdata/pi05-deploy/vision-full-core8/vision_full.rknn",
           "/userdata/pi05-deploy/vision-full-core8/vision_full.weight")
VIS_NEW = ("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
           "/userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight")
PA = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight")
PB = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight")
ACT = ("/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn",
       "/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight")
PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
TASK_JSON = "/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"
NORM = "/userdata/pi05-deploy/models/pi05_libero_base/norm_stats.json"
OUT = "/userdata/pi05-deploy/p2-test/results/p24_acc.json"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4}

Q01 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q01"], float)[:7]
Q99 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q99"], float)[:7]


def unnorm_first(chunk):
    return (chunk[0, :7].astype(np.float64) + 1.0) * (Q99 - Q01) / 2.0 + Q01


def metrics(a, b):
    fa = a.astype(np.float64).ravel(); fb = b.astype(np.float64).ravel()
    d = fa - fb
    denom = np.linalg.norm(fb)
    rel = float(np.linalg.norm(d) / denom) if denom > 0 else 0.0
    na, nb = np.linalg.norm(fa), np.linalg.norm(fb)
    cos = float((fa * fb).sum() / (na * nb)) if na > 0 and nb > 0 else 1.0
    return {"max_abs": float(np.abs(d).max()), "rel_l2": rel, "cosine": cos,
            "finite": bool(np.isfinite(fa).all() and np.isfinite(fb).all())}


def ref_patches(x):
    return np.ascontiguousarray(
        x.reshape(2, 3, 16, 14, 16, 14).transpose(0, 2, 4, 1, 3, 5).reshape(512, 588),
        dtype=np.float16)


class Shared:
    def __init__(self, m_pa, m_pb, m_act):
        self.m_pa, self.m_pb, self.m_act = m_pa, m_pb, m_act
        self.ia = {n: m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
        self.oa = {n: m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
        self.ib = {n: m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
        self.ob = m_pb.output_names.index("kv_all")
        self.ic = {n: m_act.input_names.index(n) for n in
                   ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
        self.cur_P = None
        self.kv_shared = None
        self.mod_cold = self._mod_bufs(MODS_BIN, DEN_STEPS)
        self.mod_warm = self._mod_bufs(f"{WARM_MODS_DIR}/mods_warm_n{WARM_N}_f16.bin", WARM_N)

    def _mod_bufs(self, path, n):
        mods = np.fromfile(path, dtype=np.float16).reshape(n, 37, 3072)
        mattr = self.m_act.in_attrs[self.ic["mods_step"]]
        bufs = []
        for i in range(n):
            mem = C.cast(self.m_act.lib.rknn3_create_mem(self.m_act.ctx, C.c_uint64(mattr.aligned_size), C.c_int32(0),
                                                         C.c_int32(FLAG_MEMORY_CACHEABLE)), C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            self.m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            bufs.append(mem)
        return bufs

    def _rebind_kv(self):
        if self.kv_shared is not None:
            self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
            self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
            self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
            self.kv_shared = None
        need = max(int(self.m_pb.out_attrs[self.ob].aligned_size),
                   int(self.m_act.in_attrs[self.ic["kv_b"]].aligned_size))
        self.kv_shared = self.m_pb.lib.rknn3_create_mem(self.m_pb.ctx, C.c_uint64(need), C.c_int32(0),
                                                        C.c_int32(FLAG_MEMORY_CACHEABLE))
        self.m_pb._out_tensors[self.ob].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))
        self.m_act._in_tensors[self.ic["kv_b"]].mem = C.cast(self.kv_shared, C.POINTER(rknn3_tensor_mem))

    def release_kv(self):
        if self.kv_shared is not None:
            self.m_pb._out_tensors[self.ob].mem = self.m_pb.out_mems[self.ob]
            self.m_act._in_tensors[self.ic["kv_b"]].mem = self.m_act.in_mems[self.ic["kv_b"]]
            self.m_pb.lib.rknn3_destroy_mem(self.m_pb.ctx, C.cast(self.kv_shared, C.c_void_p))
            self.kv_shared = None

    def set_P(self, P):
        if P == self.cur_P:
            return
        sid_pa = next(i for i, sh, _ in self.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
        sid_pb = next(i for i, sh, _ in self.m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
        sid_act = next(i for i, sh, _ in self.m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
        self.m_pa.set_shape(sid_pa); self.m_pb.set_shape(sid_pb); self.m_act.set_shape(sid_act)
        cosT, sinT = rope_np(P)
        self.m_pa.set_input(self.ia["rope_cos"], cosT); self.m_pa.set_input(self.ia["rope_sin"], sinT)
        self.m_pb.set_input(self.ib["rope_cos"], cosT); self.m_pb.set_input(self.ib["rope_sin"], sinT)
        ca, sa = rope_np(H, offset=P)
        self.m_act.set_input(self.ic["rope_cos_a"], ca[:, None, :])
        self.m_act.set_input(self.ic["rope_sin_a"], sa[:, None, :])
        self._rebind_kv()
        self.cur_P = P

    def run_chain(self, vis_bytes, tok_b, x_init, t_start, n, mods):
        m_pa, m_pb, m_act = self.m_pa, self.m_pb, self.m_act
        m_pa.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0, sync=False)
        m_pa.set_input_bytes(self.ia["prefix_in"], tok_b, 512 * 2048 * 2, sync=True)
        m_pa.run_raw()
        hm_b = m_pa.get_output_bytes(self.oa["hidden_mid"], sync=True)
        kv_b = m_pa.get_output_bytes(self.oa["kv_all"], sync=True)
        assert np.isfinite(np.frombuffer(hm_b, dtype=np.float16)).all()
        assert np.isfinite(np.frombuffer(kv_b, dtype=np.float16)).all()
        m_pb.set_input_bytes(self.ib["hidden_mid"], hm_b, 0, sync=True)
        m_act.set_input_bytes(self.ic["kv_a"], kv_b, 0, sync=True)
        m_pb.run_raw()
        state = x_init.copy()
        for i in range(n):
            m_act.set_input(self.ic["state"], state)
            m_act._in_tensors[self.ic["mods_step"]].mem = mods[i]
            vel = m_act.run_now()[0]
            state = state + vel * (-t_start / n)
        return state


def tok_bytes_for(tokens):
    from safetensors import safe_open
    with safe_open(f"{CKPT}/model.safetensors", framework="np") as f:
        ek = "paligemma_with_expert.paligemma.lm_head.weight"
        ek = ek if ek in f.keys() else f"model.{ek}"
        sl = f.get_slice(ek)
        rows = np.stack([sl[t] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    return rows.astype(np.float16).tobytes()


def dec(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def summarize(rows):
    if not rows:
        return None
    out = {"n": len(rows)}
    for key in ("features", "action"):
        vals = [r[key] for r in rows]
        out[key] = {
            "finite": all(v["finite"] for v in vals),
            "max_abs_max": max(v["max_abs"] for v in vals),
            "rel_l2_median": float(np.median([v["rel_l2"] for v in vals])),
            "rel_l2_p95": float(np.percentile([v["rel_l2"] for v in vals], 95)),
            "rel_l2_max": max(v["rel_l2"] for v in vals),
            "cosine_min": min(v["cosine"] for v in vals),
        }
    out["features_byte_eq_frames"] = sum(r["feat_byte_eq"] for r in rows)
    out["gripper_sign_mismatch"] = sum(r["grip_mismatch"] for r in rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P-list", default="533,522")
    ap.add_argument("--frames", type=int, default=214)
    args = ap.parse_args()
    P_list = [int(x) for x in args.P_list.split(",")]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = pd.read_parquet(PQ)
    n = min(args.frames, len(df))
    frames = [{"agentview_image": dec(df.iloc[i]["image"]),
               "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])} for i in range(n)]
    print(f"P_list={P_list} frames={n}", flush=True)

    # 纯 CPU 校验: 全部帧快速打包 bytes == numpy 参考排列 bytes
    packer = RGBPacker(patches=True)
    pack_eq = 0
    grid_max = 0.0
    for fi, obs in enumerate(frames):
        views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        pix = (views + np.float32(1.0)) * np.float32(127.5)
        grid_max = max(grid_max, float(np.abs(pix - np.rint(pix)).max()))
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        fast = packer.pack(f8, w8)
        rp = ref_patches(views)
        if fast.tobytes() == rp.tobytes():
            pack_eq += 1
    print(f"CPU校验: 快速打包==参考排列 {pack_eq}/{n} 帧; 8bit网格max偏差 {grid_max:.2e}", flush=True)
    assert pack_eq == n, "快速打包与参考排列不一致, 停止"

    # 加载模型
    t_load = time.time()
    m_vis_old = Rknn3Model(*VIS_OLD, CARD0)
    m_vis_new = Rknn3Model(*VIS_NEW, CARD0)
    m_pa = Rknn3Model(*PA, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    print(f"模型加载完成 {time.time()-t_load:.1f}s", flush=True)
    shared = Shared(m_pa, m_pb, m_act)

    def run_old_vis(obs):
        views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        m_vis_old.run([views])
        return m_vis_old.get_output_bytes(0, sync=False)

    def run_new_vis(obs):
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        packed = packer.pack(f8, w8)
        mem = m_vis_new.in_mems[0].contents
        C.memmove(mem.virt_addr, packed.ctypes.data, packed.nbytes)
        m_vis_new._maybe_sync(m_vis_new.in_mems[0], SYNC_TO_DEVICE)
        m_vis_new.run_raw()
        return m_vis_new.get_output_bytes(0, sync=True)

    ttask = json.load(open(TASK_JSON))
    res = {"frames": n, "P_list": P_list, "pack_fast_eq_ref_frames": pack_eq,
           "grid_max_dev": grid_max, "results": {}}
    for P in P_list:
        tokens = ttask[str(TASK_FOR_P[P])]["tokens"]
        tok_b = tok_bytes_for(tokens)
        shared.set_P(P)
        prev_old = prev_new = None
        cold_rows, warm_rows = [], []
        t0 = time.time()
        for fi, obs in enumerate(frames):
            eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
            if fi == 0:
                xo, xn = eps, eps
                t_start, steps, mods = 1.0, DEN_STEPS, shared.mod_cold
            else:
                so = np.concatenate([prev_old[1:], prev_old[-1:]], 0)
                sn = np.concatenate([prev_new[1:], prev_new[-1:]], 0)
                xo = (0.5 * so + 0.5 * eps).astype(np.float32)
                xn = (0.5 * sn + 0.5 * eps).astype(np.float32)
                t_start, steps, mods = 0.5, WARM_N, shared.mod_warm
            vo = run_old_vis(obs)
            vn = run_new_vis(obs)
            ao = shared.run_chain(vo, tok_b, xo, t_start, steps, mods)
            an = shared.run_chain(vn, tok_b, xn, t_start, steps, mods)
            prev_old, prev_new = ao.copy(), an.copy()
            fo = np.frombuffer(vo, dtype=np.float16); fn_ = np.frombuffer(vn, dtype=np.float16)
            row = {"feat_byte_eq": vo == vn, "features": metrics(fn_, fo), "action": metrics(an, ao),
                   "grip_mismatch": bool(np.sign(unnorm_first(ao)[6]) != np.sign(unnorm_first(an)[6]))}
            (cold_rows if fi == 0 else warm_rows).append(row)
            if fi % 50 == 49:
                print(f"  P{P} frame {fi+1}/{n} ({(time.time()-t0)/60:.1f}min) feat_eq={row['feat_byte_eq']} "
                      f"feat_rel={row['features']['rel_l2']:.3g} act_rel={row['action']['rel_l2']:.3g}", flush=True)
        res["results"][str(P)] = {"cold": summarize(cold_rows), "warm": summarize(warm_rows),
                                  "all": summarize(cold_rows + warm_rows)}
        s = res["results"][str(P)]["all"]
        print(f"== P{P} ALL: feat byte_eq={s['features_byte_eq_frames']}/{n} max_abs={s['features']['max_abs_max']:.4g} "
              f"rel_med={s['features']['rel_l2_median']:.4g} cos_min={s['features']['cosine_min']:.8f} | "
              f"act max_abs={s['action']['max_abs_max']:.4g} rel_med={s['action']['rel_l2_median']:.4g} "
              f"cos_min={s['action']['cosine_min']:.8f} grip_mism={s['gripper_sign_mismatch']} "
              f"finite={s['features']['finite'] and s['action']['finite']}", flush=True)
        json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    shared.release_kv()
    for m in (m_vis_old, m_vis_new, m_pa, m_pb, m_act):
        m.close()
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
