#!/usr/bin/env python3
"""KV_A 补同步交叠: 六档独立进程 × 214 帧精度对照 (A 基线 / B +KV_A交叠 / D +两项组合)。
- B: kvoverlap=True (kva_sync 入 worker, 与前缀B交叠)
- D: zc=True + kvoverlap=True
- 每帧对拍 B vs A、D vs A: 视觉字节、hidden_mid、kv_all、最终动作逐字节、kv_a 输入缓冲新鲜度(=当前帧 kv_all)、
  共享 mem 尾部文本完整性(D)、夹爪符号一致、非有限值。
输出: /userdata/pi05-deploy/results/p27_kva_overlap/acc_P{P}.json
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import pandas as pd
from PIL import Image
import io

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p27_lib import (Policy, OUT_DIR, TASK_FOR_P, dec, tok_bytes_for, unnorm_first,
                     PQ, TASK_JSON, H, DEN_STEPS, WARM_N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, required=True, choices=list(TASK_FOR_P))
    ap.add_argument("--frames", type=int, default=214)
    args = ap.parse_args()
    P = args.P
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(PQ)
    n = min(args.frames, len(df))
    frames = [{"agentview_image": dec(df["image"][i]), "robot0_eye_in_hand_image": dec(df["wrist_image"][i])}
              for i in range(n)]
    ttask = json.load(open(TASK_JSON))
    tok_b = tok_bytes_for(ttask[str(TASK_FOR_P[P])]["tokens"])
    res = {"P": P, "frames": n, "task": TASK_FOR_P[P], "groups": ["A", "B", "D"]}
    pol = Policy()
    try:
        res["attrs"] = pol.set_P(P, tok_b)
        res["binding"] = {"shared_size": pol.shared_size, "tail_bytes": len(tok_b)}
        print(f"P{P} frames={n} load={pol.load_s}s shared={pol.shared_size}", flush=True)
        prev = {g: None for g in ("A", "B", "D")}
        cfg = {"A": (False, False), "B": (False, True), "D": (True, True)}
        mism = {g: {k: 0 for k in ("vis_eq", "hm_eq", "kv_eq", "action_eq", "kv_a_fresh", "kv_a_eq_A",
                                  "finite", "grip_eq", "tail_ok")} for g in ("B", "D")}
        t0 = time.time()
        for fi, obs in enumerate(frames):
            eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
            outs = {}
            for g in ("A", "B", "D"):
                zc, kvo = cfg[g]
                if fi == 0:
                    x_init, t_start, steps, mods = eps, 1.0, DEN_STEPS, pol.mods["cold"]
                else:
                    shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                    x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                    t_start, steps, mods = 0.5, WARM_N, pol.mods["warm"]
                o = pol.run_chain(obs, tok_b, x_init, t_start, steps, mods,
                                  zc=zc, kvoverlap=kvo, timing=False, debug=True)
                prev[g] = o["state"].copy()
                outs[g] = o
            A = outs["A"]
            for g in ("B", "D"):
                G = outs[g]
                zc = cfg[g][0]
                chk = {
                    "vis_eq": G["vis"] == A["vis"],
                    "hm_eq": G["hm"] == A["hm"],
                    "kv_eq": G["kv"] == A["kv"],
                    "action_eq": G["state"].tobytes() == A["state"].tobytes(),
                    "kv_a_fresh": G["kv_a_mem"] == G["kv"],
                    "kv_a_eq_A": G["kv_a_mem"] == A["kv"],
                    "finite": bool(np.isfinite(G["state"]).all() and np.isfinite(A["state"]).all()),
                    "grip_eq": bool(np.sign(unnorm_first(G["state"])[6]) == np.sign(unnorm_first(A["state"])[6])),
                    "tail_ok": (G["tail"] == tok_b) if zc else True,
                }
                for k, v in chk.items():
                    if not v:
                        mism[g][k] += 1
            if fi % 50 == 49:
                print(f"  P{P} frame {fi+1}/{n} ({(time.time()-t0)/60:.1f}min) mism={mism}", flush=True)
        res["mismatches"] = mism
        res["passed"] = all(v == 0 for m in mism.values() for v in m.values())
        json.dump(res, open(f"{OUT_DIR}/acc_P{P}.json", "w"), indent=1, ensure_ascii=False)
        print(f"== P{P} {'PASS' if res['passed'] else 'FAIL'} mism={mism}", flush=True)
        pol.close()
        if not res["passed"]:
            sys.exit(2)
    except Exception:
        res["error"] = traceback.format_exc()
        json.dump(res, open(f"{OUT_DIR}/acc_P{P}_error.json", "w"), indent=1, ensure_ascii=False)
        print(res["error"], flush=True)
        try:
            pol.close()
        except Exception:
            pass
        sys.exit(2)


if __name__ == "__main__":
    main()
