#!/usr/bin/env python3
"""P2-1 诊断: 新旧视觉打包路径在 act_full 内逐项打点(同进程交替), 定位 e2e 差异来源。
只读诊断, 不改生产。输出 /userdata/pi05-deploy/logs/p2_diag.json
"""
import ctypes as C
import io, json, os, sys, threading, time
import numpy as np
import pandas as pd
from PIL import Image

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from rknn3_ctypes import SYNC_TO_DEVICE, SYNC_FROM_DEVICE
from p2_policy import P2Policy, prep_views, prep_u8, H, DEN_STEPS

PQ = "/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet"
OUT = "/userdata/pi05-deploy/logs/p2_diag.json"
TASK_FOR_P = {522: 8, 533: 4}
P = int(os.environ.get("P2_DIAG_P", "522"))
WARM, ROUNDS = 3, 25

KEYS = ["prep", "pack", "memmove", "sync_in", "npu", "out_sync", "out_read", "vis_bytes",
        "prefixA", "prefixB_kv", "action", "vision_seg", "e2e"]


def dec(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def main():
    ttask = json.load(open("/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"))
    df = pd.read_parquet(PQ)
    frames = [{"agentview_image": dec(df.iloc[i]["image"]), "robot0_eye_in_hand_image": dec(df.iloc[i]["wrist_image"])}
              for i in range(0, 214, 4)]

    # 纯 CPU 预处理微基准(交替, 不碰 NPU)
    prep_old_ms, prep_u8_ms = [], []
    for i in range(60):
        obs = frames[i % len(frames)]
        if i % 2 == 0:
            t = time.perf_counter(); prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"]); a = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"]); b = (time.perf_counter() - t) * 1000
        else:
            t = time.perf_counter(); prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"]); b = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"]); a = (time.perf_counter() - t) * 1000
        if i >= 10:
            prep_old_ms.append(a); prep_u8_ms.append(b)
    print(f"CPU prep_views P50={np.percentile(prep_old_ms,50):.2f}  prep_u8 P50={np.percentile(prep_u8_ms,50):.2f}", flush=True)

    policy = P2Policy()
    policy.set_task(ttask[str(TASK_FOR_P[P])]["tokens"])
    assert policy.cur_P == P
    print(f"m_vis non_cacheable={policy.m_vis.non_cacheable} sync_count_before={getattr(policy.m_vis,'sync_count',0)}", flush=True)
    m = policy.m_vis
    vis_attr = m.in_attrs[0]
    nout = m.out_attrs[0].n_elems

    rec = {g: {k: [] for k in KEYS} for g in ("A", "B")}
    rng = np.random.default_rng(7)
    prev = {"A": None, "B": None}

    def step(g, obs, x_init, t_start, n):
        S = {}
        t0 = time.perf_counter()
        if g == "A":
            views = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            t1 = time.perf_counter()
            h = m._pack_input(views, vis_attr)
            t2 = time.perf_counter()
            C.memmove(m.in_mems[0].contents.virt_addr, h, len(h))
            t3 = time.perf_counter()
            m._maybe_sync(m.in_mems[0], SYNC_TO_DEVICE)
            t4 = time.perf_counter()
        else:
            front, wrist = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
            t1 = time.perf_counter()
            packed = policy.packer.pack(front, wrist)
            t2 = time.perf_counter()
            C.memmove(m.in_mems[0].contents.virt_addr, packed.ctypes.data, packed.nbytes)
            t3 = time.perf_counter()
            m._maybe_sync(m.in_mems[0], SYNC_TO_DEVICE)
            t4 = time.perf_counter()
        m.run_raw()
        t5 = time.perf_counter()
        m._maybe_sync(m.out_mems[0], SYNC_FROM_DEVICE)
        t6 = time.perf_counter()
        raw = C.string_at(m.out_mems[0].contents.virt_addr, nout * 2)
        _arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        t7 = time.perf_counter()
        vis_bytes = m.get_output_bytes(0, sync=False)
        t8 = time.perf_counter()
        policy.m_pa.set_input_bytes(policy.ia["prefix_in"], vis_bytes, 0, sync=False)
        policy.m_pa.set_input_bytes(policy.ia["prefix_in"], policy._tok_bytes, 512 * 2048 * 2, sync=True)
        policy.m_pa.run_raw()
        hm_b = policy.m_pa.get_output_bytes(policy.oa["hidden_mid"])
        policy.m_pb.set_input_bytes(policy.ib["hidden_mid"], hm_b, 0, sync=True)
        t9 = time.perf_counter()
        kv_err = []

        def _w():
            try:
                ka = policy.m_pa.get_output_bytes(policy.oa["kv_all"])
                policy.m_act.set_input_bytes(policy.ic["kv_a"], ka, 0, sync=False)
            except Exception as e:
                kv_err.append(e)
        th = threading.Thread(target=_w); th.start()
        policy.m_pb.run_raw()
        th.join()
        if kv_err:
            raise kv_err[0]
        policy.m_act._maybe_sync(policy.m_act.in_mems[policy.ic["kv_a"]], SYNC_TO_DEVICE)
        t10 = time.perf_counter()
        mods_list = policy.mod_cold if (n == DEN_STEPS and t_start == 1.0) else policy.mod_warm
        state = x_init.copy()
        for i in range(n):
            policy.m_act.set_input(policy.ic["state"], state)
            policy.m_act._in_tensors[policy.ic["mods_step"]].mem = mods_list[i]
            vel = policy.m_act.run_now()[0]
            state = state + vel * (-t_start / n)
        t11 = time.perf_counter()
        S = {"prep": (t1-t0)*1000, "pack": (t2-t1)*1000, "memmove": (t3-t2)*1000,
             "sync_in": (t4-t3)*1000, "npu": (t5-t4)*1000, "out_sync": (t6-t5)*1000,
             "out_read": (t7-t6)*1000, "vis_bytes": (t8-t7)*1000,
             "vision_seg": (t8-t0)*1000,
             "prefixA": (t9-t8)*1000, "prefixB_kv": (t10-t9)*1000,
             "action": (t11-t10)*1000, "e2e": (t11-t0)*1000}
        return S, state

    for rd in range(WARM + ROUNDS):
        obs = frames[rd % len(frames)]
        order = ("A", "B") if rd % 2 == 0 else ("B", "A")
        for g in order:
            eps = rng.standard_normal((H, 32)).astype(np.float32)
            if rd == 0 or prev[g] is None:
                x_init, t_start, n = eps, 1.0, DEN_STEPS
            else:
                shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                t_start, n = 0.5, 1
            S, st = step(g, obs, x_init, t_start, n)
            prev[g] = st.copy()
            if rd >= WARM:
                for k in KEYS:
                    rec[g][k].append(S[k])
        if rd % 5 == 0:
            print(f"round {rd} A e2e={rec['A']['e2e'][-1] if rec['A']['e2e'] else 0:.1f} B e2e={rec['B']['e2e'][-1] if rec['B']['e2e'] else 0:.1f}", flush=True)

    out = {"P": P, "rounds": ROUNDS, "warmup": WARM,
           "cpu_prep_views_p50": float(np.percentile(prep_old_ms, 50)),
           "cpu_prep_u8_p50": float(np.percentile(prep_u8_ms, 50)),
           "m_vis_non_cacheable": bool(m.non_cacheable),
           "sync_count_after": int(getattr(m, "sync_count", 0)), "groups": {}}
    for g in ("A", "B"):
        row = {}
        for k in KEYS:
            a = np.array(rec[g][k])
            row[k] = {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}
        out["groups"][g] = row
    json.dump(out, open(OUT, "w"), indent=1)
    print("\n=== 诊断 P50 (ms) ===", flush=True)
    print(f"{'段':12s} {'A(old)':>9s} {'B(new)':>9s} {'差(B-A)':>9s}")
    for k in KEYS:
        a = out["groups"]["A"][k]["p50"]; b = out["groups"]["B"][k]["p50"]
        print(f"{k:12s} {a:9.2f} {b:9.2f} {b-a:+9.2f}")
    print(f"sync_count_after={out['sync_count_after']} 已存 {OUT}", flush=True)


if __name__ == "__main__":
    main()
