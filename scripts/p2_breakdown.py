#!/usr/bin/env python3
"""P2 视觉塔耗时精细拆解: 生产路径逐段打点(同轮计时), 含前缀A/B段与并发重叠。

10 段(任务二): 1 rot90校正 / 2 resize / 3 归一化 / 4 NC1HWC2打包 / 5 主机缓冲拷贝 /
6 输入同步 / 7 视觉NPU纯计算 / 8 输出同步及读回 / 9 视觉特征写入prefix_in / 10 文本行写入+同步
另加(P2-3): prefixA纯计算 / hidden_mid读回 / hidden_mid写入+同步 / prefixB计算 / kv_a传输(并发) / 重叠 / kv_a补同步 / 动作段
输出: /userdata/pi05-deploy/logs/p2_breakdown.json
"""
import ctypes as C
import json, os, sys, threading, time
import numpy as np
import pandas as pd
from PIL import Image
import io

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import P2Policy, H, DEN_STEPS

PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
OUT = "/userdata/pi05-deploy/logs/p2_breakdown.json"
TASK_FOR_P = {522: 8, 533: 4}
P = int(os.environ.get("P2_BREAK_P", "522"))
WARM, ROUNDS = 5, 30


def dec(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def main():
    ttask = json.load(open("/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"))
    df = pd.read_parquet(PQ)
    frames = [{"agentview_image": dec(df.iloc[i]["image"]), "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])}
              for i in range(0, 214, 2)]  # 真实变化画面, 隔帧取

    policy = P2Policy()
    policy.set_task(ttask[str(TASK_FOR_P[P])]["tokens"])
    assert policy.cur_P == P
    # 打印视觉输入属性(确认 [2,1,224,224,16]/NC1HWC2/FP16)
    va = policy.m_vis.in_attrs[0]
    print("视觉输入 attrs:", va.name.split(b"\0")[0].decode(), "shape", [int(va.shape[k]) for k in range(va.n_dims)],
          "dtype", int(va.dtype), "layout", int(va.layout), "stride", [int(va.stride[k]) for k in range(va.n_stride)],
          "aligned", int(va.aligned_size), flush=True)
    for nm, m in (("m_pa", policy.m_pa), ("m_pb", policy.m_pb)):
        try:
            m.lib.rknn3_profile_mem(m.ctx)
        except Exception as e:
            print(nm, "profile_mem err", e, flush=True)

    keys = ["rot90", "resize", "normalize", "pack", "memmove", "sync_in", "vis_npu", "vis_read",
            "vis_to_prefix", "tok_write_sync", "prefixA_run", "hm_read", "hm_write_sync",
            "prefixB_run", "kva_worker", "kva_sync", "action"]
    segs = {k: [] for k in keys}
    overlap, e2e_l, sumchk = [], [], []
    rng = np.random.default_rng(7)
    prev = None
    frames_i = 0
    for rd in range(WARM + ROUNDS):
        obs = frames[frames_i % len(frames)]
        frames_i += 1
        eps = rng.standard_normal((H, 32)).astype(np.float32)
        if rd == 0 or prev is None:
            x_init = eps
            t_start, n = 1.0, DEN_STEPS
        else:
            shifted = np.concatenate([prev[1:], prev[-1:]], 0)
            x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
            t_start, n = 0.5, 1

        t0 = time.perf_counter()
        a0 = np.rot90(obs["agentview_image"], 2); b0 = np.rot90(obs["robot0_eye_in_hand_image"], 2)
        t1 = time.perf_counter()
        ra = Image.fromarray(a0).resize((224, 224), Image.BILINEAR)
        rb = Image.fromarray(b0).resize((224, 224), Image.BILINEAR)
        t2 = time.perf_counter()
        af = np.asarray(ra, np.float32); bf = np.asarray(rb, np.float32)
        views = ((np.stack([af, bf], 0) * (2.0 / 255.0) - 1.0).transpose(0, 3, 1, 2)).astype(np.float32)
        t3 = time.perf_counter()
        h = policy.m_vis._pack_input(views, policy.m_vis.in_attrs[0])
        t4 = time.perf_counter()
        C.memmove(policy.m_vis.in_mems[0].contents.virt_addr, h, len(h))
        t5 = time.perf_counter()
        policy.m_vis._maybe_sync(policy.m_vis.in_mems[0], SYNC_TO_DEVICE)
        t6 = time.perf_counter()
        policy.m_vis.run_raw()
        t7 = time.perf_counter()
        # 输出同步+读回(与 run_now→_read_outputs 相同: sync FROM + string_at + fp16→f32; 再加生产里的 get_output_bytes)
        policy.m_vis._maybe_sync(policy.m_vis.out_mems[0], SYNC_FROM_DEVICE)
        nout = policy.m_vis.out_attrs[0].n_elems
        raw = C.string_at(policy.m_vis.out_mems[0].contents.virt_addr, nout * 2)
        _arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        vis_bytes = policy.m_vis.get_output_bytes(0, sync=False)
        t8 = time.perf_counter()
        policy.m_pa.set_input_bytes(policy.ia["prefix_in"], vis_bytes, 0, sync=False)
        t9 = time.perf_counter()
        policy.m_pa.set_input_bytes(policy.ia["prefix_in"], policy._tok_bytes, 512 * 2048 * 2, sync=True)
        t10 = time.perf_counter()
        policy.m_pa.run_raw()
        t11 = time.perf_counter()
        hm_b = policy.m_pa.get_output_bytes(policy.oa["hidden_mid"])
        t12 = time.perf_counter()
        policy.m_pb.set_input_bytes(policy.ib["hidden_mid"], hm_b, 0, sync=True)
        t13 = time.perf_counter()
        kva = {}
        def _w():
            kva["s"] = time.perf_counter()
            ka = policy.m_pa.get_output_bytes(policy.oa["kv_all"])
            policy.m_act.set_input_bytes(policy.ic["kv_a"], ka, 0, sync=False)
            kva["e"] = time.perf_counter()
        th = threading.Thread(target=_w); th.start()
        policy.m_pb.run_raw()
        t14 = time.perf_counter()
        th.join()
        policy.m_act._maybe_sync(policy.m_act.in_mems[policy.ic["kv_a"]], SYNC_TO_DEVICE)
        t15 = time.perf_counter()
        mods_list = policy.mod_cold if (n == DEN_STEPS and t_start == 1.0) else policy.mod_warm
        state = x_init.copy()
        for i in range(n):
            policy.m_act.set_input(policy.ic["state"], state)
            policy.m_act._in_tensors[policy.ic["mods_step"]].mem = mods_list[i]
            vel = policy.m_act.run_now()[0]
            state = state + vel * (-t_start / n)
        t16 = time.perf_counter()
        prev = state.copy()

        if rd >= WARM:
            s = segs
            s["rot90"].append((t1 - t0) * 1000); s["resize"].append((t2 - t1) * 1000)
            s["normalize"].append((t3 - t2) * 1000); s["pack"].append((t4 - t3) * 1000)
            s["memmove"].append((t5 - t4) * 1000); s["sync_in"].append((t6 - t5) * 1000)
            s["vis_npu"].append((t7 - t6) * 1000); s["vis_read"].append((t8 - t7) * 1000)
            s["vis_to_prefix"].append((t9 - t8) * 1000); s["tok_write_sync"].append((t10 - t9) * 1000)
            s["prefixA_run"].append((t11 - t10) * 1000); s["hm_read"].append((t12 - t11) * 1000)
            s["hm_write_sync"].append((t13 - t12) * 1000); s["prefixB_run"].append((t14 - t13) * 1000)
            s["kva_worker"].append((kva["e"] - kva["s"]) * 1000)
            s["kva_sync"].append((t15 - t14) * 1000); s["action"].append((t16 - t15) * 1000)
            ov = max(0.0, min(kva["e"], t14) - max(kva["s"], t13)) * 1000
            overlap.append(ov)
            e2e = (t16 - t0) * 1000
            e2e_l.append(e2e)
            # 对账: 顺序段之和(并发块只算到 join 后) == e2e
            blocksum = (t1-t0)+(t2-t1)+(t3-t2)+(t4-t3)+(t5-t4)+(t6-t5)+(t7-t6)+(t8-t7)+(t9-t8)+(t10-t9)+(t11-t10)+(t12-t11)+(t13-t12)+(t15-t13)+(t16-t15)
            sumchk.append(e2e - blocksum * 1000)
        if rd % 10 == 0:
            print(f"  round {rd} done e2e={(t16-t0)*1000:.0f}ms", flush=True)

    out = {"P": P, "rounds": ROUNDS, "warmup": WARM}
    for k in keys:
        a = np.array(segs[k])
        out[k] = {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}
    out["overlap_p50"] = float(np.percentile(overlap, 50))
    out["e2e_p50"] = float(np.percentile(e2e_l, 50))
    out["e2e_p95"] = float(np.percentile(e2e_l, 95))
    out["reconcile_max_abs_ms"] = float(np.abs(sumchk).max())
    # 汇总
    vis_parts = ["rot90", "resize", "normalize", "pack", "memmove", "sync_in", "vis_npu", "vis_read"]
    out["vision_total_p50"] = sum(out[k]["p50"] for k in vis_parts)
    out["vision_cpu_host_p50"] = sum(out[k]["p50"] for k in ["rot90", "resize", "normalize", "pack", "memmove"])
    out["vision_npu_p50"] = out["vis_npu"]["p50"]
    out["vision_sync_read_p50"] = out["sync_in"]["p50"] + out["vis_read"]["p50"]
    json.dump(out, open(OUT, "w"), indent=1)
    print("\n=== 拆解(P50 ms) ===", flush=True)
    for k in keys:
        print(f"  {k:14s} P50={out[k]['p50']:.2f} P95={out[k]['p95']:.2f}")
    print(f"  [overlap kva∥prefixB] P50={out['overlap_p50']:.2f}")
    print(f"  视觉塔合计 P50={out['vision_total_p50']:.2f} = CPU主机(rot90/resize/norm/pack/memmove) {out['vision_cpu_host_p50']:.2f} "
          f"+ NPU纯计算 {out['vision_npu_p50']:.2f} + 同步读回 {out['vision_sync_read_p50']:.2f}", flush=True)
    print(f"  e2e P50={out['e2e_p50']:.1f} P95={out['e2e_p95']:.1f} | 对账最大误差 {out['reconcile_max_abs_ms']:.3f}ms", flush=True)
    print("已存", OUT, flush=True)


if __name__ == "__main__":
    main()
