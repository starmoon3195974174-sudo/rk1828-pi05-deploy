#!/usr/bin/env python3
"""V5 + 热启动 B 组 + 视觉塔 W8A8 性能测试: A=FP16 视觉塔 / B=W8A8 视觉塔(其余完全相同)。
协议: 首帧7步, 后续 warm1步; 组间每轮交替; 5 预热 + 50 正式; 正/逆序各一遍; P522/P533 独立进程。
计时不含额外调试读回。只测时间( W8A8 精度已知失败, 不用于生产)。
用法: p25_w8a8_bench.py --P 522|533 --order fwd|rev
输出: /userdata/pi05-deploy/results/w8a8_warm_bench/p25_perf_{P}_{order}.json
"""
import argparse, ctypes as C
import io, json, os, resource, sys, threading, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import Rknn3Model, rknn3_tensor_mem, FLAG_MEMORY_CACHEABLE, SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import prep_views, rope_np, H, DEN_STEPS, WARM_N, WARM_MODS_DIR, MODS_BIN, CKPT

VIS_FP16 = ("/userdata/pi05-deploy/vision-full-core8/vision_full.rknn",
            "/userdata/pi05-deploy/vision-full-core8/vision_full.weight")
VIS_W8A8 = ("/userdata/pi05-deploy/vision_w8a8/vision_full_w8a8.rknn",
            "/userdata/pi05-deploy/vision_w8a8/vision_full_w8a8.weight")
PA = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight")
PB = ("/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn",
      "/userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight")
ACT = ("/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn",
       "/userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight")
PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
TASK_JSON = "/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"
OUT_DIR = "/userdata/pi05-deploy/results/w8a8_warm_bench"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
TASK_FOR_P = {522: 8, 533: 4}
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
    ap.add_argument("--P", type=int, required=True, choices=[522, 533])
    ap.add_argument("--order", default="fwd", choices=["fwd", "rev"])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=50)
    args = ap.parse_args()
    P, order = args.P, args.order
    order_groups = ["A", "B"] if order == "fwd" else ["B", "A"]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== V5+warm1+W8A8 视觉塔 性能 P={P} order={order} 组序={order_groups} ===", flush=True)
    t_load = time.time()
    m_vis_a = Rknn3Model(*VIS_FP16, CARD0)
    m_vis_b = Rknn3Model(*VIS_W8A8, CARD0)
    m_pa = Rknn3Model(*PA, CARD0)
    m_pb = Rknn3Model(*PB, CARD1)
    m_act = Rknn3Model(*ACT, CARD1)
    load_s = round(time.time() - t_load, 2)
    print(f"加载 {load_s}s", flush=True)
    # 属性记录(不参与计时)
    for tag, m in (("FP16", m_vis_a), ("W8A8", m_vis_b)):
        a = m.in_attrs[0]; o = m.out_attrs[0]
        print(f"[{tag}] in {a.name.split(bytes([0]))[0].decode()} shape={[int(a.shape[k]) for k in range(a.n_dims)]} "
              f"dtype={int(a.dtype)} layout={int(a.layout)} stride={[int(a.stride[k]) for k in range(a.n_stride)]} "
              f"aligned={int(a.aligned_size)} core={int(a.core_id)} | out shape={[int(o.shape[k]) for k in range(o.n_dims)]} "
              f"aligned={int(o.aligned_size)}", flush=True)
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
    need = max(int(m_pb.out_attrs[ob].aligned_size), int(m_act.in_attrs[ic["kv_b"]].aligned_size))
    kv_shared = m_pb.lib.rknn3_create_mem(m_pb.ctx, C.c_uint64(need), C.c_int32(0), C.c_int32(FLAG_MEMORY_CACHEABLE))
    m_pb._out_tensors[ob].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))
    m_act._in_tensors[ic["kv_b"]].mem = C.cast(kv_shared, C.POINTER(rknn3_tensor_mem))

    def make_mods(path, n):
        mods = np.fromfile(path, dtype=np.float16).reshape(n, 37, 3072)
        mattr = m_act.in_attrs[ic["mods_step"]]
        bufs = []
        for i in range(n):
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
    df = pd.read_parquet(PQ)
    frames = [{"agentview_image": dec(df.iloc[i]["image"]),
               "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])} for i in range(0, 214, 4)]

    def one_round(mode, obs, x_init, t_start, n, mods):
        m = m_vis_a if mode == "A" else m_vis_b
        t0 = time.perf_counter()
        views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
        t1 = time.perf_counter()
        h = m._pack_input(views, m.in_attrs[0])
        t2 = time.perf_counter()
        C.memmove(m.in_mems[0].contents.virt_addr, h, len(h))
        t3 = time.perf_counter()
        m._maybe_sync(m.in_mems[0], SYNC_TO_DEVICE)
        t4 = time.perf_counter()
        m.run_raw()
        t5 = time.perf_counter()
        m._maybe_sync(m.out_mems[0], SYNC_FROM_DEVICE)
        t6 = time.perf_counter()
        nout = m.out_attrs[0].n_elems
        raw = C.string_at(m.out_mems[0].contents.virt_addr, nout * 2)
        _arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        t7 = time.perf_counter()
        vis_bytes = m.get_output_bytes(0, sync=False)
        t8 = time.perf_counter()
        m_pa.set_input_bytes(ia["prefix_in"], vis_bytes, 0, sync=False)
        t9 = time.perf_counter()
        m_pa.set_input_bytes(ia["prefix_in"], tok_b, 512 * 2048 * 2, sync=True)
        t10 = time.perf_counter()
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

    rngs = {g: np.random.default_rng(7) for g in ("A", "B")}
    prev = {"A": None, "B": None}
    rec = {g: {"formal": [], "cold": None} for g in ("A", "B")}
    total = args.warmup + args.rounds
    t_all = time.time(); cpu0 = cpu_time_s()
    for rd in range(total):
        obs = frames[rd % len(frames)]
        for g in order_groups:
            eps = rngs[g].standard_normal((H, 32)).astype(np.float32)
            if rd == 0 or prev[g] is None:
                x_init, t_start, n, mods = eps, 1.0, DEN_STEPS, mod_cold
            else:
                shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                t_start, n, mods = 0.5, WARM_N, mod_warm
            S, st = one_round(g, obs, x_init, t_start, n, mods)
            prev[g] = st.copy()
            if rd == 0:
                rec[g]["cold"] = S
            if rd >= args.warmup:
                rec[g]["formal"].append(S)
    wall = time.time() - t_all
    cpu = cpu_time_s() - cpu0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"P": P, "order": order, "load_s": load_s, "cpu_pct_avg": round(cpu / wall * 100, 1),
           "peak_rss_mb": round(rss_kb / 1024, 1), "groups": {}}
    for g in order_groups:
        row = {}
        for k in KEYS:
            vals = np.array([s[k] for s in rec[g]["formal"]])
            row[k] = {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)),
                      "mean": float(vals.mean())}
        row["cold"] = {k: rec[g]["cold"][k] for k in KEYS if k != "action_step_pure"}
        row["cold"]["action_step_pure_p50"] = float(np.percentile(rec[g]["cold"]["action_step_pure"], 50))
        out["groups"][g] = row
        print(f"组{g}({'FP16' if g=='A' else 'W8A8'}): e2e P50={row['e2e']['p50']:.1f} P95={row['e2e']['p95']:.1f} | "
              f"vision_seg P50={row['vision_seg']['p50']:.1f} (prep {row['prep']['p50']:.1f} pack {row['pack']['p50']:.1f} "
              f"mm {row['memmove']['p50']:.1f} sync {row['sync_in']['p50']:.1f} npu {row['npu']['p50']:.1f} "
              f"osync {row['out_sync']['p50']:.1f} oread {row['out_read']['p50']:.1f}) | "
              f"prefixA {row['prefixA_seg']['p50']:.1f} prefixB {row['prefixB_seg']['p50']:.1f} action {row['action']['p50']:.1f} | "
              f"cold e2e={row['cold']['e2e']:.1f}", flush=True)
    fn = f"{OUT_DIR}/p25_perf_{P}_{order}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"CPU%avg={out['cpu_pct_avg']} peakRSS={out['peak_rss_mb']}MB 已存 {fn}", flush=True)
    m_pb.lib.rknn3_destroy_mem(m_pb.ctx, C.cast(kv_shared, C.c_void_p))
    for m in (m_vis_a, m_vis_b, m_pa, m_pb, m_act):
        m.close()


if __name__ == "__main__":
    main()
