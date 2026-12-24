#!/usr/bin/env python3
"""KV_A 补同步交叠 + 视觉零拷贝: 四组对照性能 (A/B/C/D 同进程每轮交替)。
A: P2-4 基线 (orig, 主线程 kva_sync)
B: P2-4 + KV_A 补同步交叠 (worker 内 kva_sync 与前缀B交叠)
C: P2-4 + P2-2 视觉零拷贝 (orig kva_sync)
D: P2-4 + KV_A交叠 + 视觉零拷贝
协议: V5+warm1; 5 预热 + 50 正式; P522/P533 独立进程; 正/逆序各一遍; 计时不含调试读回。
记录: 前缀B纯计算(prefixB_run)、KV_A读写/同步(kva_read/kva_write/kva_sync)、交叠(overlap)、
      剩余串行等待(serial_after_pb)、各分段与端到端 P50/P95。
用法: p27_bench.py --P 522|533 --order fwd|rev
输出: /userdata/pi05-deploy/results/p27_kva_overlap/perf_{P}_{order}.json
"""
import argparse, json, os, resource, sys, time, traceback
import numpy as np
import pandas as pd
from PIL import Image
import io

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p27_lib import Policy, OUT_DIR, TASK_FOR_P, dec, tok_bytes_for, PQ, TASK_JSON, H, DEN_STEPS, WARM_N

GROUPS = {
    "A": {"zc": False, "kvoverlap": False},
    "B": {"zc": False, "kvoverlap": True},
    "C": {"zc": True, "kvoverlap": False},
    "D": {"zc": True, "kvoverlap": True},
}
KEYS = ["prep", "pack", "memmove", "sync_in", "npu", "out_sync", "out_read", "vis_bytes",
        "vis_to_prefix", "tok_write_sync", "prefixA_run", "hm_read", "hm_write_sync",
        "prefixB_run", "kva_worker_total", "kva_read", "kva_write", "kva_sync",
        "overlap", "join_wait", "serial_after_pb", "prefixB_seg", "action",
        "vision_seg", "prefixA_seg", "e2e"]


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
    order_groups = ["A", "B", "C", "D"] if order == "fwd" else ["D", "C", "B", "A"]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"=== P2-7 KV_A交叠 性能 P={P} order={order} 组序={order_groups} ===", flush=True)
    ttask = json.load(open(TASK_JSON))
    tok_b = tok_bytes_for(ttask[str(TASK_FOR_P[P])]["tokens"])
    df = pd.read_parquet(PQ)
    frames = [{"agentview_image": dec(df["image"][i]), "robot0_eye_in_hand_image": dec(df["wrist_image"][i])}
              for i in range(0, 214, 4)]
    res = {"P": P, "order": order, "groups": {}}
    pol = Policy()
    try:
        res["attrs"] = pol.set_P(P, tok_b)
        res["load_s"] = pol.load_s
        res["binding"] = {"shared_size": pol.shared_size, "tail_bytes": len(tok_b)}
        print(f"加载 {pol.load_s}s shared={pol.shared_size}", flush=True)
        rngs = {g: np.random.default_rng(7) for g in GROUPS}
        prev = {g: None for g in GROUPS}
        rec = {g: {"formal": [], "cold": None} for g in GROUPS}
        total = args.warmup + args.rounds
        t_all = time.time(); cpu0 = cpu_time_s()
        for rd in range(total):
            obs = frames[rd % len(frames)]
            for g in order_groups:
                cfg = GROUPS[g]
                eps = rngs[g].standard_normal((H, 32)).astype(np.float32)
                if rd == 0 or prev[g] is None:
                    x_init, t_start, steps, mods = eps, 1.0, DEN_STEPS, pol.mods["cold"]
                else:
                    shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                    x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                    t_start, steps, mods = 0.5, WARM_N, pol.mods["warm"]
                o = pol.run_chain(obs, tok_b, x_init, t_start, steps, mods,
                                  zc=cfg["zc"], kvoverlap=cfg["kvoverlap"], timing=True, debug=False)
                prev[g] = o["state"].copy()
                S = {k: o["T"][k] for k in KEYS}
                if rd == 0:
                    rec[g]["cold"] = S
                if rd >= args.warmup:
                    rec[g]["formal"].append(S)
        wall = time.time() - t_all
        cpu = cpu_time_s() - cpu0
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        res["cpu_pct_avg"] = round(cpu / wall * 100, 1)
        res["peak_rss_mb"] = round(rss_kb / 1024, 1)
        for g in ("A", "B", "C", "D"):
            row = {}
            for k in KEYS:
                vals = np.array([s[k] for s in rec[g]["formal"]])
                row[k] = {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)),
                          "mean": float(vals.mean())}
            row["cold"] = rec[g]["cold"]
            res["groups"][g] = row
            print(f"组{g}({'zc' if GROUPS[g]['zc'] else 'orig'}{'+kvov' if GROUPS[g]['kvoverlap'] else ''}): "
                  f"e2e P50={row['e2e']['p50']:.2f} P95={row['e2e']['p95']:.2f} | "
                  f"prefixB_run={row['prefixB_run']['p50']:.2f} kva_worker={row['kva_worker_total']['p50']:.2f} "
                  f"(read {row['kva_read']['p50']:.2f} write {row['kva_write']['p50']:.2f} sync {row['kva_sync']['p50']:.2f}) "
                  f"overlap={row['overlap']['p50']:.2f} join_wait={row['join_wait']['p50']:.2f} "
                  f"serial_after_pb={row['serial_after_pb']['p50']:.2f} | vision_seg={row['vision_seg']['p50']:.2f} "
                  f"prefixA_seg={row['prefixA_seg']['p50']:.2f} prefixB_seg={row['prefixB_seg']['p50']:.2f} "
                  f"action={row['action']['p50']:.2f} | cold e2e={row['cold']['e2e']:.1f}", flush=True)
        fn = f"{OUT_DIR}/perf_{P}_{order}.json"
        json.dump(res, open(fn, "w"), indent=1, ensure_ascii=False)
        print(f"CPU%avg={res['cpu_pct_avg']} peakRSS={res['peak_rss_mb']}MB 已存 {fn}", flush=True)
        pol.close()
    except Exception:
        res["error"] = traceback.format_exc()
        json.dump(res, open(f"{OUT_DIR}/perf_{P}_{order}_error.json", "w"), indent=1, ensure_ascii=False)
        print(res["error"], flush=True)
        try:
            pol.close()
        except Exception:
            pass
        sys.exit(2)


if __name__ == "__main__":
    main()
