#!/usr/bin/env python3
"""P2-3 前缀A less_subgraph 候选 vs 旧版(less_mem) 精度对照。

同帧同噪声同历史动作(214帧真实画面, 首帧7步+后续warm1步), 每条链使用自身实际中间输出:
  old chain: vision(旧) -> prefixA_old -> prefixB -> action
  new chain: vision(旧) -> prefixA_new -> prefixB -> action
比较 hidden_mid / kv_all / 最终动作 / 夹爪 / 有限性 / max_abs / rel_L2 / cosine。
6 档 P 全量 214 帧。输出 /userdata/pi05-deploy/p2-test/results/p23_acc.json
用法: p23_acc.py [--P-list 522,533,...] [--frames N]
"""
import argparse, ctypes as C
import io, json, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE
from p2_policy import prep_views, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

VIS = ("/userdata/pi05-deploy/vision-full-core8/vision_full.rknn",
       "/userdata/pi05-deploy/vision-full-core8/vision_full.weight")
PA_OLD = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
          "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight")
PA_NEW = ("/userdata/pi05-deploy/p2-test/P2-3/prefix_chunk_a_dyn_fused.rknn",
          "/userdata/pi05-deploy/p2-test/P2-3/prefix_chunk_a_dyn_fused.weight")
PB = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight")
ACT = ("/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn",
       "/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight")
PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
TASK_JSON = "/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"
NORM = "/userdata/pi05-deploy/models/pi05_libero_base/norm_stats.json"
OUT = "/userdata/pi05-deploy/p2-test/results/p23_acc.json"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4, 526: 0, 527: 7, 528: 3, 532: 6}
P_ORDER = [522, 533, 526, 527, 528, 532]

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


class Shared:
    """卡1: prefixB + action 共享部分(含 kv_b 零拷贝别名与调制片)。"""

    def __init__(self, m_pb, m_act):
        self.m_pb, self.m_act = m_pb, m_act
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
        assert need > 0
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
        sid_pb = next(i for i, sh, _ in self.m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
        sid_act = next(i for i, sh, _ in self.m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
        self.m_pb.set_shape(sid_pb)
        self.m_act.set_shape(sid_act)
        cosT, sinT = rope_np(P)
        self.m_pb.set_input(self.ib["rope_cos"], cosT)
        self.m_pb.set_input(self.ib["rope_sin"], sinT)
        ca, sa = rope_np(H, offset=P)
        self.m_act.set_input(self.ic["rope_cos_a"], ca[:, None, :])
        self.m_act.set_input(self.ic["rope_sin_a"], sa[:, None, :])
        self._rebind_kv()
        self.cur_P = P

    def run_pb_action(self, hm_b, kv_a_b, x_init, t_start, n, mods_list):
        m_pb, m_act = self.m_pb, self.m_act
        m_pb.set_input_bytes(self.ib["hidden_mid"], hm_b, 0, sync=True)
        m_act.set_input_bytes(self.ic["kv_a"], kv_a_b, 0, sync=True)
        m_pb.run_raw()
        state = x_init.copy()
        for i in range(n):
            m_act.set_input(self.ic["state"], state)
            m_act._in_tensors[self.ic["mods_step"]].mem = mods_list[i]
            vel = m_act.run_now()[0]
            state = state + vel * (-t_start / n)
        return state


class PrefixA:
    def __init__(self, m_pa, tag):
        self.m_pa, self.tag = m_pa, tag
        self.ia = {n: m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
        self.oa = {n: m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
        self.cur_P = None
        self.prev = None

    def set_P(self, P):
        if P == self.cur_P:
            return
        sid = next(i for i, sh, _ in self.m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
        self.m_pa.set_shape(sid)
        cosT, sinT = rope_np(P)
        self.m_pa.set_input(self.ia["rope_cos"], cosT)
        self.m_pa.set_input(self.ia["rope_sin"], sinT)
        self.cur_P = P
        self.prev = None

    def run_pa(self, vis_bytes, tok_bytes):
        m = self.m_pa
        m.set_input_bytes(self.ia["prefix_in"], vis_bytes, 0, sync=False)
        m.set_input_bytes(self.ia["prefix_in"], tok_bytes, 512 * 2048 * 2, sync=True)
        m.run_raw()
        hm_b = m.get_output_bytes(self.oa["hidden_mid"], sync=True)
        kv_b = m.get_output_bytes(self.oa["kv_all"], sync=True)
        assert np.isfinite(np.frombuffer(hm_b, dtype=np.float16)).all(), f"{self.tag} hidden_mid 非有限"
        assert np.isfinite(np.frombuffer(kv_b, dtype=np.float16)).all(), f"{self.tag} kv_all 非有限"
        return hm_b, kv_b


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
    for key in ("hidden_mid", "kv_all", "action"):
        vals = [r[key] for r in rows]
        out[key] = {
            "finite": all(v["finite"] for v in vals),
            "max_abs_max": max(v["max_abs"] for v in vals),
            "rel_l2_median": float(np.median([v["rel_l2"] for v in vals])),
            "rel_l2_p95": float(np.percentile([v["rel_l2"] for v in vals], 95)),
            "rel_l2_max": max(v["rel_l2"] for v in vals),
            "cosine_min": min(v["cosine"] for v in vals),
        }
    out["byte_eq_frames"] = {"hidden_mid": sum(r["hm_byte_eq"] for r in rows),
                             "kv_all": sum(r["kv_byte_eq"] for r in rows)}
    out["gripper_sign_mismatch"] = sum(r["grip_mismatch"] for r in rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P-list", default=",".join(map(str, P_ORDER)))
    ap.add_argument("--frames", type=int, default=214)
    args = ap.parse_args()
    P_list = [int(x) for x in args.P_list.split(",")]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ttask = json.load(open(TASK_JSON))
    df = pd.read_parquet(PQ)
    n = min(args.frames, len(df))
    frames = [{"agentview_image": dec(df.iloc[i]["image"]),
               "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])} for i in range(n)]
    print(f"P_list={P_list} frames={n}", flush=True)

    # 1) 旧视觉塔生成每帧 vis_bytes(生产路径), 保留主机内存后关闭视觉塔
    m_vis = Rknn3Model(*VIS, CARD0)
    vis_bytes_list = []
    for fi, obs in enumerate(frames):
        views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        m_vis.run([views])
        vis_bytes_list.append(m_vis.get_output_bytes(0, sync=False))
        if fi % 50 == 49:
            print(f"  vis {fi+1}/{n}", flush=True)
    m_vis.close()
    print("视觉输出已备好并关闭视觉塔", flush=True)

    # 2) 加载 prefixA old/new(卡0), prefixB/action(卡1)
    m_pa_old = Rknn3Model(*PA_OLD, CARD0)
    m_pa_new = Rknn3Model(*PA_NEW, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    print("模型加载完成(old+new prefixA + prefixB + action)", flush=True)
    shared = Shared(m_pb, m_act)
    pa_old = PrefixA(m_pa_old, "old")
    pa_new = PrefixA(m_pa_new, "new")

    res = {"frames": n, "P_list": P_list, "results": {}}
    for P in P_list:
        tokens = ttask[str(TASK_FOR_P[P])]["tokens"]
        tok_b = tok_bytes_for(tokens)
        shared.set_P(P)
        pa_old.set_P(P)
        pa_new.set_P(P)
        cold_rows, warm_rows = [], []
        t0 = time.time()
        for fi in range(n):
            eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
            if fi == 0:
                xo, xn = eps, eps
                t_start, steps = 1.0, DEN_STEPS
                mods = shared.mod_cold
            else:
                so = np.concatenate([pa_old.prev[1:], pa_old.prev[-1:]], 0)
                sn = np.concatenate([pa_new.prev[1:], pa_new.prev[-1:]], 0)
                xo = (0.5 * so + 0.5 * eps).astype(np.float32)
                xn = (0.5 * sn + 0.5 * eps).astype(np.float32)
                t_start, steps = 0.5, WARM_N
                mods = shared.mod_warm
            # old chain
            hmo, kvo = pa_old.run_pa(vis_bytes_list[fi], tok_b)
            ao = shared.run_pb_action(hmo, kvo, xo, t_start, steps, mods)
            # new chain
            hmn, kvn = pa_new.run_pa(vis_bytes_list[fi], tok_b)
            an = shared.run_pb_action(hmn, kvn, xn, t_start, steps, mods)
            pa_old.prev = ao.copy(); pa_new.prev = an.copy()
            hmo_a = np.frombuffer(hmo, dtype=np.float16); hmn_a = np.frombuffer(hmn, dtype=np.float16)
            kvo_a = np.frombuffer(kvo, dtype=np.float16); kvn_a = np.frombuffer(kvn, dtype=np.float16)
            row = {"hm_byte_eq": hmo == hmn, "kv_byte_eq": kvo == kvn,
                   "hidden_mid": metrics(hmn_a, hmo_a), "kv_all": metrics(kvn_a, kvo_a),
                   "action": metrics(an, ao),
                   "grip_mismatch": bool(np.sign(unnorm_first(ao)[6]) != np.sign(unnorm_first(an)[6]))}
            (cold_rows if fi == 0 else warm_rows).append(row)
            if fi % 50 == 49:
                print(f"  P{P} frame {fi+1}/{n} ({(time.time()-t0)/60:.1f}min) hm_eq={row['hm_byte_eq']} "
                      f"kv_eq={row['kv_byte_eq']} act_rel={row['action']['rel_l2']:.3g}", flush=True)
        res["results"][str(P)] = {"cold": summarize(cold_rows), "warm": summarize(warm_rows),
                                  "all": summarize(cold_rows + warm_rows)}
        s = res["results"][str(P)]
        print(f"== P{P} ALL: hm max_abs={s['all']['hidden_mid']['max_abs_max']:.4g} "
              f"rel_med={s['all']['hidden_mid']['rel_l2_median']:.4g} cos_min={s['all']['hidden_mid']['cosine_min']:.8f} "
              f"eq={s['all']['byte_eq_frames']['hidden_mid']}/{n} | "
              f"kv max_abs={s['all']['kv_all']['max_abs_max']:.4g} rel_med={s['all']['kv_all']['rel_l2_median']:.4g} "
              f"cos_min={s['all']['kv_all']['cosine_min']:.8f} eq={s['all']['byte_eq_frames']['kv_all']}/{n} | "
              f"act max_abs={s['all']['action']['max_abs_max']:.4g} rel_med={s['all']['action']['rel_l2_median']:.4g} "
              f"cos_min={s['all']['action']['cosine_min']:.8f} grip_mism={s['all']['gripper_sign_mismatch']} "
              f"finite={s['all']['hidden_mid']['finite'] and s['all']['kv_all']['finite'] and s['all']['action']['finite']}",
              flush=True)
        json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    shared.release_kv()
    m_pa_old.close(); m_pa_new.close(); m_pb.close(); m_act.close()
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
