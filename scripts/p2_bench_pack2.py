#!/usr/bin/env python3
"""P2-1 性能对照 v2: 打包微计时移到正式轮之后(修复 v1 中微计时预热 CPU 导致 A 偏快的干扰)。
A=原生产视觉打包路径 / B=C查表+常驻缓冲打包路径。

- 以 P0 B 组为基线(V5 FP16, 首帧7步, 后续 warm1, alpha=0.5, t_start=0.5)
- 每档(P522/P533)独立进程; 组间轮转交替; 预热5轮+正式50轮; 正/逆序各一遍
- 记录: 打包耗时(P50/P95) / 视觉塔完整耗时 / e2e P50/P95/mean / CPU% / peak RSS
用法: p2_bench_pack.py --P 522 --order fwd|rev
"""
import argparse, json, os, resource, sys, time
import numpy as np

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p2_policy import P2Policy, H

OUT_DIR = "/userdata/pi05-deploy/results/p2_host_pack"
TASK_FOR_P = {522: 8, 533: 4}
GROUPS = {"A": "old", "B": "new"}


def cpu_time_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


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
    print(f"=== P2-1 打包对照 P={P} order={order} 组序={order_groups} ===", flush=True)

    policy = P2Policy()
    print(f"加载总耗时 {policy.load_total_s}s", flush=True)
    ttask = json.load(open("/userdata/pi05-deploy/converted_dyn_packed/task_tokens.json"))
    policy.set_task(ttask[str(TASK_FOR_P[P])]["tokens"])
    assert policy.cur_P == P

    # 真实变化画面(从 214 帧 parquet 取)
    import io as _io
    import pandas as pd
    from PIL import Image
    df = pd.read_parquet("/userdata/pi05-deploy/libero_sample/data/chunk-000/episode_000000.parquet")
    frames = []
    for i in range(0, 214, 4):
        r = df.iloc[i]
        frames.append({"agentview_image": np.array(Image.open(_io.BytesIO(r["image"]["bytes"]))),
                       "robot0_eye_in_hand_image": np.array(Image.open(_io.BytesIO(r["wrist_image"]["bytes"])))})

    rngs = {g: np.random.default_rng(7) for g in GROUPS}
    prev = {g: None for g in GROUPS}
    rec = {g: {"formal": [], "cold": None, "pack_ms": []} for g in GROUPS}
    total = args.warmup + args.rounds
    t_all = time.time()
    cpu0 = cpu_time_s()
    for rd in range(total):
        obs = frames[rd % len(frames)]
        for g in order_groups:
            mode = GROUPS[g]
            eps = rngs[g].standard_normal((H, 32)).astype(np.float32)
            if rd == 0:
                x_init, t_start, n = eps, 1.0, None
            else:
                shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                t_start, n = 0.5, 1
            c0 = cpu_time_s()
            chunk = policy.act_full(obs, x_init, t_start=t_start, steps=n, pack=mode, timing=True)
            c1 = cpu_time_s()
            seg = dict(policy.last_seg)
            seg["cpu_ms"] = (c1 - c0) * 1000
            prev[g] = chunk.copy()
            if rd == 0:
                rec[g]["cold"] = seg
            if rd >= args.warmup:
                rec[g]["formal"].append(seg)
    # 独立打包微计时放到全部正式轮之后, 避免干扰计时轮 CPU 状态
    from p2_policy import prep_views, prep_u8
    for i in range(args.warmup + args.rounds):
        obs = frames[i % len(frames)]
        for g in order_groups:
            if GROUPS[g] == "old":
                v = prep_views(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
                tp = time.perf_counter()
                policy.m_vis._pack_input(v, policy.m_vis.in_attrs[0])
                pack_ms = (time.perf_counter() - tp) * 1000
            else:
                f8, w8 = prep_u8(obs["agentview_image"], obs["robot0_eye_in_hand_image"])
                tp = time.perf_counter()
                policy.packer.pack(f8, w8)
                pack_ms = (time.perf_counter() - tp) * 1000
            if i >= args.warmup:
                rec[g]["pack_ms"].append(pack_ms)
    wall = time.time() - t_all
    cpu = cpu_time_s() - cpu0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    out = {"P": P, "order": order, "load_total_s": policy.load_total_s,
           "cpu_pct_avg": round(cpu / wall * 100, 1), "peak_rss_mb": round(rss_kb / 1024, 1), "groups": {}}
    for g in order_groups:
        fs = rec[g]["formal"]

        def p(k, q=50):
            return float(np.percentile([s[k] for s in fs], q))

        pk = np.array(rec[g]["pack_ms"])
        e2e = np.array([s["e2e"] for s in fs])
        row = {"pack_p50": float(np.percentile(pk, 50)), "pack_p95": float(np.percentile(pk, 95)),
               "vision_p50": p("vision"), "vision_p95": p("vision", 95),
               "vision_run_p50": p("vision_run"), "prep_p50": p("prep"),
               "vis_read_p50": p("vis_read"),
               "prefixA_p50": p("prefixA"), "prefixB_kv_p50": p("prefixB_kv"), "action_p50": p("action"),
               "cpu_ms_p50": p("cpu_ms"), "cpu_ms_mean": float(np.mean([s["cpu_ms"] for s in fs])),
               "e2e_p50": float(np.percentile(e2e, 50)), "e2e_p95": float(np.percentile(e2e, 95)),
               "e2e_mean": float(e2e.mean()),
               "cold": {"e2e": rec[g]["cold"]["e2e"], "vision": rec[g]["cold"]["vision"]}}
        out["groups"][g] = row
        print(f"组{g}({GROUPS[g]}): 打包P50={row['pack_p50']:.3f}ms P95={row['pack_p95']:.3f} | "
              f"视觉塔P50={row['vision_p50']:.1f} P95={row['vision_p95']:.1f} | e2e P50={row['e2e_p50']:.1f} "
              f"P95={row['e2e_p95']:.1f} mean={row['e2e_mean']:.1f} | 前缀A {row['prefixA_p50']:.0f} 前缀B+KV {row['prefixB_kv_p50']:.0f} "
              f"动作 {row['action_p50']:.0f}", flush=True)
    fn = f"{OUT_DIR}/perf2_{P}_{order}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"CPU%avg={out['cpu_pct_avg']} peakRSS={out['peak_rss_mb']}MB 已存 {fn} ({wall:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
