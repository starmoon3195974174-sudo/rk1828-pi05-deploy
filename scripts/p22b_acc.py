#!/usr/bin/env python3
"""P2-2 第二阶段: 六档独立进程 + 214 帧逐字节精度对照 (P2-4 原路径 vs P2-4+零拷贝路径)。
- 视觉塔: P2-4 vision_patches [512,588]; 前缀A: 原版; 动作: V5 FP16 mods; warm1 协议
- 原路径(orig): 视觉输出读回主机 -> 写 prefix_in + 文本行每次写+同步
- 零拷贝(zc): 视觉输出与 prefix_in 共享同卡 offset0 设备 mem; 文本行常驻(切任务写一次)
- 每帧比较: 视觉输出字节(共享 mem 读回 vs 基线)、hidden_mid、kv_all、最终动作字节、夹爪、有限性、尾部完整性
遇到属性异常/不一致立即保存现场并退出非零。
用法: p22b_acc.py --P 522 --frames 214
输出: /userdata/pi05-deploy/results/p2_2_zerocopy/acc_P{P}.json
"""
import argparse, ctypes as C
import io, json, os, sys, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import prep_u8, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

CASES = "/userdata/pi05-deploy/p2-test/P2-4/cases"
sys.path.insert(0, CASES)
from p2_pack import RGBPacker  # noqa: E402

VIS = ("/userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn",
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
OUT_DIR = "/userdata/pi05-deploy/results/p2_2_zerocopy"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4, 526: 0, 527: 7, 528: 3, 532: 6}
TAIL_OFF = 512 * 2048 * 2
Q01 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q01"], float)[:7]
Q99 = np.asarray(json.load(open(NORM))["norm_stats"]["actions"]["q99"], float)[:7]


def unnorm_first(chunk):
    return (chunk[0, :7].astype(np.float64) + 1.0) * (Q99 - Q01) / 2.0 + Q01


def dec(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def tok_bytes_for(tokens):
    from safetensors import safe_open
    with safe_open(f"{CKPT}/model.safetensors", framework="np") as f:
        ek = "paligemma_with_expert.paligemma.lm_head.weight"
        ek = ek if ek in f.keys() else f"model.{ek}"
        sl = f.get_slice(ek)
        rows = np.stack([sl[t] for t in tokens]).astype(np.float32) * np.float32(np.sqrt(2048.0))
    return rows.astype(np.float16).tobytes()


def attr_check(a, tag, exp_shape=None, exp_stride=None):
    name = a.name.split(b"\0")[0].decode()
    shape = [int(a.shape[k]) for k in range(a.n_dims)]
    stride = [int(a.stride[k]) for k in range(a.n_stride)]
    n_elems = int(a.n_elems)
    ok = (n_elems > 0 and int(a.aligned_size) >= n_elems * 2 and int(a.dtype) == 1 and
          int(a.layout) == 0 and int(a.core_id) == 0 and
          (exp_shape is None or shape == exp_shape) and
          (exp_stride is None or stride == exp_stride) and int(np.prod(shape)) == n_elems)
    rec = {"tag": tag, "name": name, "shape": shape, "stride": stride, "n_elems": n_elems,
           "aligned_size": int(a.aligned_size), "dtype": int(a.dtype), "layout": int(a.layout),
           "core_id": int(a.core_id), "ok": bool(ok)}
    if not ok:
        os.makedirs(OUT_DIR, exist_ok=True)
        raw = C.string_at(C.byref(a), C.sizeof(a))
        fn = f"{OUT_DIR}/attr_anomaly_{tag}_{int(time.time())}.bin"
        open(fn, "wb").write(raw)
        rec["raw_dump"] = fn
        raise RuntimeError(f"属性异常 {tag}: {rec}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, required=True, choices=list(TASK_FOR_P))
    ap.add_argument("--frames", type=int, default=214)
    args = ap.parse_args()
    P = args.P
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(PQ)
    n = min(args.frames, len(df))
    frames = [{"agentview_image": dec(df.iloc[i]["image"]),
               "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])} for i in range(n)]
    ttask = json.load(open(TASK_JSON))
    tok_b = tok_bytes_for(ttask[str(TASK_FOR_P[P])]["tokens"])
    assert len(tok_b) == (P - 512) * 2048 * 2, (len(tok_b), (P - 512) * 2048 * 2)
    packer = RGBPacker(patches=True)
    print(f"P={P} frames={n}", flush=True)

    t_load = time.time()
    m_vis = Rknn3Model(*VIS, CARD0)
    m_pa = Rknn3Model(*PA, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    print(f"加载 {time.time()-t_load:.1f}s", flush=True)
    ia = {n_: m_pa.input_names.index(n_) for n_ in ("prefix_in", "rope_cos", "rope_sin")}
    oa = {n_: m_pa.output_names.index(n_) for n_ in ("hidden_mid", "kv_all")}
    ib = {n_: m_pb.input_names.index(n_) for n_ in ("hidden_mid", "rope_cos", "rope_sin")}
    ob = m_pb.output_names.index("kv_all")
    ic = {n_: m_act.input_names.index(n_) for n_ in
          ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
    sid_pa = next(i for i, sh, _ in m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_pb = next(i for i, sh, _ in m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_act = next(i for i, sh, _ in m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
    m_pa.set_shape(sid_pa); m_pb.set_shape(sid_pb); m_act.set_shape(sid_act)
    attrs = [
        attr_check(m_vis.in_attrs[0], "vis_in", [512, 588], [588, 1]),
        attr_check(m_vis.out_attrs[0], "vis_out", [512, 2048], [2048, 1]),
        attr_check(m_pa.in_attrs[ia["prefix_in"]], "pa_prefix_in", [P, 2048], [2048, 1]),
    ]
    vis_out_aligned = int(m_vis.out_attrs[0].aligned_size)
    pa_in_aligned = int(m_pa.in_attrs[ia["prefix_in"]].aligned_size)
    assert TAIL_OFF == vis_out_aligned
    shared_size = max(vis_out_aligned, pa_in_aligned)
    cosT, sinT = rope_np(P)
    m_pa.set_input(ia["rope_cos"], cosT); m_pa.set_input(ia["rope_sin"], sinT)
    m_pb.set_input(ib["rope_cos"], cosT); m_pb.set_input(ib["rope_sin"], sinT)
    ca, sa = rope_np(H, offset=P)
    m_act.set_input(ic["rope_cos_a"], ca[:, None, :])
    m_act.set_input(ic["rope_sin_a"], sa[:, None, :])
    need_kv = max(int(m_pb.out_attrs[ob].aligned_size), int(m_act.in_attrs[ic["kv_b"]].aligned_size))
    kv_shared = m_pb.lib.rknn3_create_mem(m_pb.ctx, C.c_uint64(need_kv), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
    m_pb._out_tensors[ob].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))
    m_act._in_tensors[ic["kv_b"]].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))

    def make_mods(path, cnt):
        mods = np.fromfile(path, dtype=np.float16).reshape(cnt, 37, 3072)
        mattr = m_act.in_attrs[ic["mods_step"]]
        bufs = []
        for i in range(cnt):
            mem = C.cast(m_act.lib.rknn3_create_mem(m_act.ctx, C.c_uint64(mattr.aligned_size), C.c_int32(0),
                                                    C.c_int32(FLAG_MEMORY_CACHEABLE)), C.POINTER(rknn3_tensor_mem))
            h = mods[i].tobytes()
            C.memmove(mem.contents.virt_addr, h, len(h))
            m_act._maybe_sync(mem, SYNC_TO_DEVICE)
            bufs.append(mem)
        return bufs
    mod_cold = make_mods(MODS_BIN, DEN_STEPS)
    mod_warm = make_mods(f"{WARM_MODS_DIR}/mods_warm_n{WARM_N}_f16.bin", WARM_N)

    # 共享 mem (同卡 card0, offset0)
    m_pa.lib.rknn3_create_mem.restype = C.c_void_p
    m_pa.lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]
    shared_raw = m_pa.lib.rknn3_create_mem(m_pa.ctx, C.c_uint64(shared_size), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
    if not shared_raw:
        raise RuntimeError("共享 mem 创建失败")
    shared_ptr = C.cast(shared_raw, C.POINTER(rknn3_tensor_mem))
    # 文本行常驻: 仅写一次 + 一次 TO 同步
    C.memmove(shared_ptr.contents.virt_addr + TAIL_OFF, tok_b, len(tok_b))
    m_pa._maybe_sync(shared_ptr, SYNC_TO_DEVICE)

    def run_vis(obs):
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        packed = packer.pack(f8, w8)
        mem = m_vis.in_mems[0].contents
        C.memmove(mem.virt_addr, packed.ctypes.data, packed.nbytes)
        m_vis._maybe_sync(m_vis.in_mems[0], SYNC_TO_DEVICE)
        m_vis.run_raw()

    def pb_action(hm_b, ka_b, x_init, t_start, steps, mods):
        m_pb.set_input_bytes(ib["hidden_mid"], hm_b, 0, sync=True)
        m_act.set_input_bytes(ic["kv_a"], ka_b, 0, sync=True)
        m_pb.run_raw()
        state = x_init.copy()
        for i in range(steps):
            m_act.set_input(ic["state"], state)
            m_act._in_tensors[ic["mods_step"]].mem = mods[i]
            vel = m_act.run_now()[0]
            state = state + vel * (-t_start / steps)
        return state

    def run_orig(obs, x_init, t_start, steps, mods):
        # 原路径: 默认输出 mem -> 主机读回 -> 默认 prefix_in mem + 文本行每次写
        m_vis._out_tensors[0].mem = m_vis.out_mems[0]
        m_pa._in_tensors[ia["prefix_in"]].mem = m_pa.in_mems[ia["prefix_in"]]
        run_vis(obs)
        m_vis._maybe_sync(m_vis.out_mems[0], SYNC_FROM_DEVICE)
        vis_b = C.string_at(m_vis.out_mems[0].contents.virt_addr, vis_out_aligned)
        m_pa.set_input_bytes(ia["prefix_in"], vis_b, 0, sync=False)
        m_pa.set_input_bytes(ia["prefix_in"], tok_b, TAIL_OFF, sync=True)
        m_pa.run_raw()
        hm = m_pa.get_output_bytes(oa["hidden_mid"], sync=True)
        kv = m_pa.get_output_bytes(oa["kv_all"], sync=True)
        st = pb_action(hm, kv, x_init, t_start, steps, mods)
        return st, vis_b, hm, kv

    def run_zc(obs, x_init, t_start, steps, mods):
        # 零拷贝: 视觉输出直写共享 mem; 前缀A 直读共享 mem(无主机中转/无主机同步); 文本行常驻
        m_vis._out_tensors[0].mem = shared_ptr
        m_pa._in_tensors[ia["prefix_in"]].mem = shared_ptr
        run_vis(obs)
        m_pa.run_raw()
        hm = m_pa.get_output_bytes(oa["hidden_mid"], sync=True)
        kv = m_pa.get_output_bytes(oa["kv_all"], sync=True)
        st = pb_action(hm, kv, x_init, t_start, steps, mods)
        # 调试读回(仅精度对照): 共享 mem 前512行 + 尾部文本
        m_pa._maybe_sync(shared_ptr, SYNC_FROM_DEVICE)
        vis_b = C.string_at(shared_ptr.contents.virt_addr, vis_out_aligned)
        tail_b = C.string_at(shared_ptr.contents.virt_addr + TAIL_OFF, len(tok_b))
        return st, vis_b, hm, kv, tail_b

    rng = None
    prev_o = prev_z = None
    mism = {"vis": 0, "hm": 0, "kv": 0, "action": 0, "tail": 0, "grip": 0, "nonfinite": 0}
    t0 = time.time()
    for fi, obs in enumerate(frames):
        eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
        if fi == 0:
            xo = xz = eps
            t_start, steps, mods = 1.0, DEN_STEPS, mod_cold
        else:
            so = np.concatenate([prev_o[1:], prev_o[-1:]], 0)
            sz = np.concatenate([prev_z[1:], prev_z[-1:]], 0)
            xo = (0.5 * so + 0.5 * eps).astype(np.float32)
            xz = (0.5 * sz + 0.5 * eps).astype(np.float32)
            t_start, steps, mods = 0.5, WARM_N, mod_warm
        ao, vo, hmo, kvo = run_orig(obs, xo, t_start, steps, mods)
        az, vz, hmz, kvz, tail = run_zc(obs, xz, t_start, steps, mods)
        prev_o, prev_z = ao.copy(), az.copy()
        if vo != vz:
            mism["vis"] += 1
        if hmo != hmz:
            mism["hm"] += 1
        if kvo != kvz:
            mism["kv"] += 1
        if ao.tobytes() != az.tobytes():
            mism["action"] += 1
        if tail != tok_b:
            mism["tail"] += 1
        if not (np.isfinite(ao).all() and np.isfinite(az).all()):
            mism["nonfinite"] += 1
        if np.sign(unnorm_first(ao)[6]) != np.sign(unnorm_first(az)[6]):
            mism["grip"] += 1
        if fi % 50 == 49:
            print(f"  P{P} frame {fi+1}/{n} ({(time.time()-t0)/60:.1f}min) mism={mism}", flush=True)

    res = {"P": P, "frames": n, "task": TASK_FOR_P[P], "attrs": attrs,
           "binding": {"vis_out_aligned": vis_out_aligned, "pa_in_aligned": pa_in_aligned,
                       "shared_size": shared_size, "tail_offset": TAIL_OFF, "tail_bytes": len(tok_b)},
           "mismatches": mism,
           "passed": all(v == 0 for v in mism.values())}
    json.dump(res, open(f"{OUT_DIR}/acc_P{P}.json", "w"), indent=1, ensure_ascii=False)
    print(f"== P{P} {'PASS' if res['passed'] else 'FAIL'}: mismatches={mism} 已存 {OUT_DIR}/acc_P{P}.json", flush=True)

    m_vis._out_tensors[0].mem = m_vis.out_mems[0]
    m_pa._in_tensors[ia["prefix_in"]].mem = m_pa.in_mems[ia["prefix_in"]]
    m_pa.lib.rknn3_destroy_mem(m_pa.ctx, C.cast(shared_ptr, C.c_void_p))
    m_pb.lib.rknn3_destroy_mem(m_pb.ctx, kv_shared)
    for m in (m_vis, m_pa, m_pb, m_act):
        m.close()
    if not res["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
