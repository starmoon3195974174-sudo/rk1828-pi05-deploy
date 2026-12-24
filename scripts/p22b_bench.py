#!/usr/bin/env python3
"""P2-2 第二阶段性能对照: P2-4 原路径(orig) vs P2-4+零拷贝路径(zerocopy)。
V5 FP16 + warm1 协议: 首帧7步, 后续 warm1步; 5 预热 + 50 正式; 正/逆序各一遍; 每变体独立进程。
记录: 视觉读回(out_sync/out_read/vis_bytes)、前缀输入同步(vis_to_prefix/tok_write_sync)、
      前缀A段、前缀B段、动作段、端到端 P50/P95。计时不含额外调试读回。
用法: p22b_bench.py --mode orig|zerocopy --P 522|533 --order fwd|rev
输出: /userdata/pi05-deploy/results/p2_2_zerocopy/perf_{mode}_{P}_{order}.json
"""
import argparse, ctypes as C
import io, json, os, resource, sys, threading, time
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
OUT_DIR = "/userdata/pi05-deploy/results/p2_2_zerocopy"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4}
TAIL_OFF = 512 * 2048 * 2
KEYS = ["prep", "pack", "memmove", "sync_in", "npu", "out_sync", "out_read", "vis_bytes",
        "vis_to_prefix", "tok_write_sync", "prefixA_run", "hm_read", "hm_write_sync",
        "prefixB_run", "kva_worker", "kva_sync", "action", "vision_seg", "prefixA_seg",
        "prefixB_seg", "e2e"]


def cpu_time_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["orig", "zerocopy"])
    ap.add_argument("--P", type=int, required=True, choices=[522, 533])
    ap.add_argument("--order", default="fwd", choices=["fwd", "rev"])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=50)
    args = ap.parse_args()
    mode, P, order = args.mode, args.P, args.order
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== P2-2 性能 mode={mode} P={P} order={order} ===", flush=True)
    t_load = time.time()
    m_vis = Rknn3Model(*VIS, CARD0)
    m_pa = Rknn3Model(*PA, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    load_s = round(time.time() - t_load, 2)
    print(f"加载 {load_s}s", flush=True)
    packer = RGBPacker(patches=True)
    ia = {n: m_pa.input_names.index(n) for n in ("prefix_in", "rope_cos", "rope_sin")}
    oa = {n: m_pa.output_names.index(n) for n in ("hidden_mid", "kv_all")}
    ib = {n: m_pb.input_names.index(n) for n in ("hidden_mid", "rope_cos", "rope_sin")}
    ob = m_pb.output_names.index("kv_all")
    ic = {n: m_act.input_names.index(n) for n in
          ("state", "kv_a", "kv_b", "rope_cos_a", "rope_sin_a", "mods_step")}
    sid_pa = next(i for i, sh, _ in m_pa.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_pb = next(i for i, sh, _ in m_pb.query_dynamic_shapes() if sh[0] == [P, 2048])
    sid_act = next(i for i, sh, _ in m_act.query_dynamic_shapes() if [18 * P, 256] in sh)
    m_pa.set_shape(sid_pa); m_pb.set_shape(sid_pb); m_act.set_shape(sid_act)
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

    ttask = json.load(open(TASK_JSON))
    tokens = ttask[str(TASK_FOR_P[P])]["tokens"]
    tok_b = tok_bytes_for(tokens)
    assert len(tok_b) == (P - 512) * 2048 * 2
    df = pd.read_parquet(PQ)
    frames = [{"agentview_image": dec(df.iloc[i]["image"]),
               "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])} for i in range(0, 214, 4)]

    shared_ptr = None
    setup_ms = 0.0
    if mode == "zerocopy":
        vis_out_aligned = int(m_vis.out_attrs[0].aligned_size)
        pa_in_aligned = int(m_pa.in_attrs[ia["prefix_in"]].aligned_size)
        assert TAIL_OFF == vis_out_aligned
        shared_size = max(vis_out_aligned, pa_in_aligned)
        m_pa.lib.rknn3_create_mem.restype = C.c_void_p
        m_pa.lib.rknn3_create_mem.argtypes = [C.c_void_p, C.c_uint64, C.c_int32, C.c_int32]
        shared_raw = m_pa.lib.rknn3_create_mem(m_pa.ctx, C.c_uint64(shared_size), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
        if not shared_raw:
            raise RuntimeError("共享 mem 创建失败")
        shared_ptr = C.cast(shared_raw, C.POINTER(rknn3_tensor_mem))
        ts = time.perf_counter()
        C.memmove(shared_ptr.contents.virt_addr + TAIL_OFF, tok_b, len(tok_b))
        m_pa._maybe_sync(shared_ptr, SYNC_TO_DEVICE)
        setup_ms = (time.perf_counter() - ts) * 1000
        m_vis._out_tensors[0].mem = shared_ptr
        m_pa._in_tensors[ia["prefix_in"]].mem = shared_ptr
        print(f"零拷贝绑定完成 shared={shared_size}B, 文本行常驻初始化 {setup_ms:.2f}ms", flush=True)

    def one_round(obs, x_init, t_start, n, mods):
        t0 = time.perf_counter()
        f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        t1 = time.perf_counter()
        packed = packer.pack(f8, w8)
        t2 = time.perf_counter()
        C.memmove(m_vis.in_mems[0].contents.virt_addr, packed.ctypes.data, packed.nbytes)
        t3 = time.perf_counter()
        m_vis._maybe_sync(m_vis.in_mems[0], SYNC_TO_DEVICE)
        t4 = time.perf_counter()
        m_vis.run_raw()
        t5 = time.perf_counter()
        if mode == "orig":
            m_vis._maybe_sync(m_vis.out_mems[0], SYNC_FROM_DEVICE)
            t6 = time.perf_counter()
            nout = m_vis.out_attrs[0].n_elems
            raw = C.string_at(m_vis.out_mems[0].contents.virt_addr, nout * 2)
            _arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            t7 = time.perf_counter()
            vis_bytes = m_vis.get_output_bytes(0, sync=False)
            t8 = time.perf_counter()
            m_pa.set_input_bytes(ia["prefix_in"], vis_bytes, 0, sync=False)
            t9 = time.perf_counter()
            m_pa.set_input_bytes(ia["prefix_in"], tok_b, TAIL_OFF, sync=True)
            t10 = time.perf_counter()
        else:
            t6 = t7 = t8 = t9 = t10 = t5
        m_pa.run_raw()
        t11 = time.perf_counter()
        hm_b = m_pa.get_output_bytes(oa["hidden_mid"], sync=True)
        t12 = time.perf_counter()
        m_pb.set_input_bytes(ib["hidden_mid"], hm_b, 0, sync=True)
        t13 = time.perf_counter()
        kva = {}
        def _w():
            kva["s"] = time.perf_counter()
            ka = m_pa.get_output_bytes(oa["kv_all"], sync=True)
            m_act.set_input_bytes(ic["kv_a"], ka, 0, sync=False)
            kva["e"] = time.perf_counter()
        th = threading.Thread(target=_w); th.start()
        m_pb.run_raw()
        t14 = time.perf_counter()
        th.join()
        m_act._maybe_sync(m_act.in_mems[ic["kv_a"]], SYNC_TO_DEVICE)
        t15 = time.perf_counter()
        state = x_init.copy()
        step_pure = []
        for i in range(n):
            t = t_start * (1 - i / n)
            m_act.set_input(ic["state"], state)
            m_act._in_tensors[ic["mods_step"]].mem = mods[i]
            tp = time.perf_counter()
            vel = m_act.run_now()[0]
            step_pure.append((time.perf_counter() - tp) * 1000)
            state = state + vel * (-t_start / n)
        t16 = time.perf_counter()
        S = {"prep": (t1-t0)*1000, "pack": (t2-t1)*1000, "memmove": (t3-t2)*1000,
             "sync_in": (t4-t3)*1000, "npu": (t5-t4)*1000, "out_sync": (t6-t5)*1000,
             "out_read": (t7-t6)*1000, "vis_bytes": (t8-t7)*1000,
             "vis_to_prefix": (t9-t8)*1000, "tok_write_sync": (t10-t9)*1000,
             "prefixA_run": (t11-t10)*1000, "hm_read": (t12-t11)*1000, "hm_write_sync": (t13-t12)*1000,
             "prefixB_run": (t14-t13)*1000, "kva_worker": (kva["e"]-kva["s"])*1000,
             "kva_sync": (t15-t14)*1000, "action": (t16-t15)*1000,
             "vision_seg": (t8-t0)*1000, "prefixA_seg": (t13-t8)*1000,
             "prefixB_seg": (t15-t13)*1000, "e2e": (t16-t0)*1000,
             "action_step_pure": step_pure}
        return S, state

    rng = np.random.default_rng(7)
    prev = None
    rec = {"formal": [], "cold": None}
    total = args.warmup + args.rounds
    t_all = time.time(); cpu0 = cpu_time_s()
    for rd in range(total):
        obs = frames[rd % len(frames)]
        eps = rng.standard_normal((H, 32)).astype(np.float32)
        if rd == 0 or prev is None:
            x_init, t_start, n, mods = eps, 1.0, DEN_STEPS, mod_cold
        else:
            shifted = np.concatenate([prev[1:], prev[-1:]], 0)
            x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
            t_start, n, mods = 0.5, WARM_N, mod_warm
        S, st = one_round(obs, x_init, t_start, n, mods)
        prev = st.copy()
        if rd == 0:
            rec["cold"] = S
        if rd >= args.warmup:
            rec["formal"].append(S)
    wall = time.time() - t_all
    cpu = cpu_time_s() - cpu0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"mode": mode, "P": P, "order": order, "load_s": load_s,
           "cpu_pct_avg": round(cpu / wall * 100, 1), "peak_rss_mb": round(rss_kb / 1024, 1),
           "setup_text_sync_ms": setup_ms, "groups": {}}
    for k in KEYS:
        vals = np.array([s[k] for s in rec["formal"]])
        out["groups"][k] = {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)),
                            "mean": float(vals.mean())}
    out["cold"] = {k: rec["cold"][k] for k in KEYS if k != "action_step_pure"}
    out["cold"]["action_step_pure_p50"] = float(np.percentile(rec["cold"]["action_step_pure"], 50))
    fn = f"{OUT_DIR}/perf_{mode}_{P}_{order}.json"
    json.dump(out, open(fn, "w"), indent=1)
    g = out["groups"]
    print(f"mode={mode} P={P} order={order}: e2e P50={g['e2e']['p50']:.1f} P95={g['e2e']['p95']:.1f} | "
          f"vision_seg={g['vision_seg']['p50']:.1f} (out_sync {g['out_sync']['p50']:.1f} out_read {g['out_read']['p50']:.1f} "
          f"vis_bytes {g['vis_bytes']['p50']:.1f} vis_to_prefix {g['vis_to_prefix']['p50']:.1f} "
          f"tok_write_sync {g['tok_write_sync']['p50']:.1f}) | prefixA_seg={g['prefixA_seg']['p50']:.1f} "
          f"prefixB_seg={g['prefixB_seg']['p50']:.1f} action={g['action']['p50']:.1f} | cold e2e={out['cold']['e2e']:.1f} "
          f"| CPU%avg={out['cpu_pct_avg']} peakRSS={out['peak_rss_mb']}MB 已存 {fn}", flush=True)
    if shared_ptr is not None:
        m_vis._out_tensors[0].mem = m_vis.out_mems[0]
        m_pa._in_tensors[ia["prefix_in"]].mem = m_pa.in_mems[ia["prefix_in"]]
        m_pa.lib.rknn3_destroy_mem(m_pa.ctx, C.cast(shared_ptr, C.c_void_p))
    m_pb.lib.rknn3_destroy_mem(m_pb.ctx, kv_shared)
    for m in (m_vis, m_pa, m_pb, m_act):
        m.close()


if __name__ == "__main__":
    main()
