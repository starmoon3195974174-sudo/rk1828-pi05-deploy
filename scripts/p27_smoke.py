#!/usr/bin/env python3
"""KV_A 补同步交叠: P522 单档独立进程冒烟验证(四组 A/B/C/D 同帧对拍)。
A: P2-4 基线; B: +KV_A 补同步交叠; C: +P2-2 视觉零拷贝; D: B+C
检查: 动作/hidden_mid/kv_all/视觉字节一致, kv_a 输入缓冲==当前帧 kv_all(新鲜度/缓存一致性),
      尾部文本完整, 夹爪一致, 全有限; 记录交叠/串行等待时间。
输出: /userdata/pi05-deploy/results/p27_kva_overlap/smoke_P522.json
"""
import json, os, sys, time, traceback
import numpy as np

SC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SC)
from p27_lib import Policy, OUT_DIR, TASK_FOR_P, dec, tok_bytes_for, unnorm_first, PQ, TASK_JSON, H, DEN_STEPS, WARM_N

GROUPS = {
    "A": {"zc": False, "kvoverlap": False},
    "B": {"zc": False, "kvoverlap": True},
    "C": {"zc": True, "kvoverlap": False},
    "D": {"zc": True, "kvoverlap": True},
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ttask = json.load(open(TASK_JSON))
    tok_b = tok_bytes_for(ttask[str(TASK_FOR_P[522])]["tokens"])
    import pandas as pd
    from PIL import Image
    import io
    df = pd.read_parquet(PQ)
    n = 5
    frames = []
    for i in range(n):
        r = df.iloc[i]
        frames.append({"agentview_image": np.array(Image.open(io.BytesIO(r["image"]["bytes"]))),
                       "robot0_eye_in_hand_image": np.array(Image.open(io.BytesIO(r["wrist_image"]["bytes"])))})
    res = {"P": 522, "frames": n, "groups": {}}
    pol = Policy()
    print(f"加载 {pol.load_s}s", flush=True)
    try:
        attrs = pol.set_P(522, tok_b)
        res["attrs"] = attrs
        res["binding"] = {"shared_size": pol.shared_size, "tail_bytes": len(tok_b)}
        prev = {g: None for g in GROUPS}
        outs_by_frame = []
        for fi, obs in enumerate(frames):
            eps = np.random.default_rng(fi).standard_normal((H, 32)).astype(np.float32)
            fout = {}
            for g, cfg in GROUPS.items():
                if fi == 0:
                    x_init, t_start, steps, mods = eps, 1.0, DEN_STEPS, pol.mods["cold"]
                else:
                    shifted = np.concatenate([prev[g][1:], prev[g][-1:]], 0)
                    x_init = (0.5 * shifted + 0.5 * eps).astype(np.float32)
                    t_start, steps, mods = 0.5, WARM_N, pol.mods["warm"]
                o = pol.run_chain(obs, tok_b, x_init, t_start, steps, mods,
                                  zc=cfg["zc"], kvoverlap=cfg["kvoverlap"], timing=True, debug=True)
                prev[g] = o["state"].copy()
                fout[g] = o
                if fi in (0, 1):
                    T = o["T"]
                    res["groups"].setdefault(g, []).append({
                        "frame": fi, "e2e": T["e2e"], "prefixB_run": T["prefixB_run"],
                        "kva_worker_total": T["kva_worker_total"], "kva_read": T["kva_read"],
                        "kva_write": T["kva_write"], "kva_sync": T["kva_sync"],
                        "overlap": T["overlap"], "join_wait": T["join_wait"],
                        "serial_after_pb": T["serial_after_pb"], "action": T["action"]})
            # 逐帧比较
            A = fout["A"]
            for g in ("B", "C", "D"):
                G = fout[g]
                checks = {
                    "vis_eq": G["vis"] == A["vis"],
                    "hm_eq": G["hm"] == A["hm"],
                    "kv_eq": G["kv"] == A["kv"],
                    "action_eq": G["state"].tobytes() == A["state"].tobytes(),
                    "kv_a_fresh_eq_kv": G["kv_a_mem"] == G["kv"],
                    "kv_a_eq_A_kv": G["kv_a_mem"] == A["kv"],
                    "finite": bool(np.isfinite(G["state"]).all() and np.isfinite(A["state"]).all()),
                    "grip_eq": bool(np.sign(unnorm_first(G["state"])[6]) == np.sign(unnorm_first(A["state"])[6])),
                    "tail_ok": (G["tail"] == tok_b) if cfg_tail(GROUPS[g]) else True,
                }
                fout[g]["checks"] = checks
            outs_by_frame.append(fout)
            print(f"frame{fi} checks: " + " ".join(
                f"{g}:{all(fout[g]['checks'].values())}" for g in ("B", "C", "D")), flush=True)
        # 汇总
        mism = {}
        for g in ("B", "C", "D"):
            keys = outs_by_frame[0][g]["checks"].keys()
            mism[g] = {k: sum(0 if fr[g]["checks"][k] else 1 for fr in outs_by_frame) for k in keys}
        # 新鲜度: frame0 vs frame1 必须不同 (A组)
        fresh = {"action_0_ne_1": outs_by_frame[0]["A"]["state"].tobytes() != outs_by_frame[1]["A"]["state"].tobytes(),
                 "kv_0_ne_1": outs_by_frame[0]["A"]["kv"] != outs_by_frame[1]["A"]["kv"]}
        res["mismatches"] = mism
        res["freshness"] = fresh
        res["passed"] = bool(all(all(v == 0 for v in m.values()) for m in mism.values())
                             and fresh["action_0_ne_1"] and fresh["kv_0_ne_1"])
        json.dump(res, open(f"{OUT_DIR}/smoke_P522.json", "w"), indent=1, ensure_ascii=False)
        print("PASSED" if res["passed"] else "FAILED", "mism:", mism, "fresh:", fresh, flush=True)
    except Exception:
        res["error"] = traceback.format_exc()
        os.makedirs(OUT_DIR, exist_ok=True)
        json.dump(res, open(f"{OUT_DIR}/smoke_P522_error.json", "w"), indent=1, ensure_ascii=False)
        print(res["error"], flush=True)
        pol.close()
        sys.exit(2)
    pol.close()
    if not res["passed"]:
        sys.exit(2)


def cfg_tail(cfg):
    return cfg["zc"]


if __name__ == "__main__":
    main()
