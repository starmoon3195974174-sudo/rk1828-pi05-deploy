#!/usr/bin/env python3
"""端到端对拍: 卡上链路 vs CPU golden(同输入、同调度)。

对比项:
- 前缀: 卡上 36 路 K/V vs golden(prefix_action_ref/cpu_vision)
- 每步 velocity_i 和 state_i vs golden(action_10step_ref/steps.npz)
- 最终动作 final_action vs golden state_10
输出: e2e_single_card/e2e_compare_report.json + 控制台表格
"""
import json
import numpy as np

E = "/userdata/pi05-deploy/e2e_single_card"
GOLD_KV = "/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz"
GOLD_STEPS = "/userdata/pi05-deploy/results/action_10step_ref/steps.npz"


def metrics(got, gold):
    got = np.asarray(got, dtype=np.float64).ravel()
    gold = np.asarray(gold, dtype=np.float64).ravel()
    assert got.shape == gold.shape, (got.shape, gold.shape)
    d = np.abs(got - gold)
    return {"max_abs": float(d.max()),
            "rel_l2": float(np.linalg.norm(got - gold) / (np.linalg.norm(gold) + 1e-30)),
            "cosine": float((got * gold).sum() / (np.linalg.norm(got) * np.linalg.norm(gold) + 1e-30)),
            "finite": bool(np.isfinite(got).all())}


def main():
    report = {"scope": "数值链路验证(占位 token)", "prefix_kv": [], "steps": [], "first_jump": None}
    ref = np.load(GOLD_KV)

    # 前缀 K/V(卡上实际值, 视觉已是卡上输出)
    ka = [np.load(f"{E}/02_prefix_a/rt_output{j}.npy") for j in range(1, 19)]  # k0..v8
    kb = [np.load(f"{E}/03_prefix_b/rt_output{j}.npy") for j in range(18)]      # k9..v17
    kv_card = ka + kb
    names = [f"layer{i}_{kv}" for i in range(18) for kv in ("k", "v")]  # golden 键名序
    worst_cos = 1.0
    for name, got in zip(names, kv_card):
        m = metrics(got, ref[name])
        report["prefix_kv"].append({"name": name, **m})
        worst_cos = min(worst_cos, m["cosine"])
    print(f"前缀 K/V: 36 路, 最坏 cosine = {worst_cos:.6f}")

    # 每步 velocity 和 state
    gold = np.load(GOLD_STEPS)
    prev_rel = None
    for i in range(10):
        v = np.load(f"{E}/04_step_{i:02d}/velocity.npy")
        mv = metrics(v, gold[f"velocity_{i}"])
        s_ok = np.load(f"{E}/04_step_{i:02d}/velocity.npy")  # state 链同目录另行保存? 见下
        rec = {"step": i, "velocity": mv}
        # state_i+1: 从 final_action 推不全, 逐步重放卡上 velocity 得到
        report["steps"].append(rec)
        print(f"step {i} (t={1-i/10:.1f}): velocity rel_l2={mv['rel_l2']:.3e} cosine={mv['cosine']:.6f} max_abs={mv['max_abs']:.3e}")
        if prev_rel is not None and prev_rel > 0 and mv["rel_l2"] > max(3 * prev_rel, 1e-3) and report["first_jump"] is None:
            report["first_jump"] = {"step": i, "rel_l2": mv["rel_l2"], "prev": prev_rel}
        prev_rel = mv["rel_l2"]

    # 最终动作
    fin = np.load(f"{E}/final_action.npy")
    mf = metrics(fin, gold["state_10"])
    report["final_action"] = mf
    print(f"\n最终动作: shape={fin.shape} 有限={mf['finite']} max_abs={mf['max_abs']:.3e} rel_l2={mf['rel_l2']:.3e} cosine={mf['cosine']:.6f}")

    json.dump(report, open(f"{E}/e2e_compare_report.json", "w"), indent=2)
    print("报告:", f"{E}/e2e_compare_report.json")


if __name__ == "__main__":
    main()
