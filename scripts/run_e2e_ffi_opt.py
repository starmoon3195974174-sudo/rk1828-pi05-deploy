#!/usr/bin/env python3
"""阶段3优化: 动作专家前缀 K/V 驻留(10步只传一次), 每步仅更新 state+t_emb。

与 run_baseline.py 同输入同模型; 测量优化前后端到端耗时与最终动作误差对比。
"""
import json, os, sys, time
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rknn3_ctypes import Rknn3Model

OUT = "/userdata/pi05-deploy/baseline"
CONVERTED = "/userdata/pi05-deploy/converted"
VISION = "/userdata/pi05-deploy/vision-full-core8"
CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
E0 = "/userdata/pi05-deploy/e2e_single_card"
GOLD = "/userdata/pi05-deploy/results/action_10step_ref/steps.npz"
CARD0, CARD1 = b"0000:01:00.0", b"0001:11:00.0"
DT, H = -0.1, 10


def main():
    ref_inputs = {f: np.load(f"{E0}/{f}") for f in ["inputs_imgs.npy", "inputs_noise.npy", "inputs_tokens.npy"]}
    gold = np.load(GOLD)["state_10"].astype(np.float64)

    print("加载常驻模型(卡0: vision+pa+pb, 卡1: action)...")
    t0 = time.time()
    m_vis = Rknn3Model(f"{VISION}/vision_full.rknn", f"{VISION}/vision_full.weight", CARD0)
    m_pa = Rknn3Model(f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.rknn",
                      f"{CONVERTED}/prefix_chunk_a/prefix_chunk_a.weight", CARD0)
    m_pb = Rknn3Model(f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.rknn",
                      f"{CONVERTED}/prefix_chunk_b/prefix_chunk_b.weight", CARD0)
    m_act = Rknn3Model(f"{CONVERTED}/action_step/action_step.rknn",
                       f"{CONVERTED}/action_step/action_step.weight", CARD1)
    load_s = time.time() - t0
    print(f"加载 {load_s:.1f}s")

    with safe_open(CKPT, framework="np") as f:
        emb_key = "paligemma_with_expert.paligemma.lm_head.weight"
        emb_key = emb_key if emb_key in f.keys() else f"model.{emb_key}"
        emb = f.get_slice(emb_key)
        tok_rows = np.stack([emb[int(t)] for t in ref_inputs["inputs_tokens.npy"]]).astype(np.float32) * np.float32(np.sqrt(2048.0))

    def infer(opt):
        t = {}
        t0 = time.time(); features = m_vis.run([ref_inputs["inputs_imgs.npy"]])[0]; t_vis = (time.time()-t0)*1000
        prefix_in = np.concatenate([features, tok_rows], 0).astype(np.float32)
        t0 = time.time(); outa = m_pa.run([prefix_in]); t_pa = (time.time()-t0)*1000
        t0 = time.time(); outb = m_pb.run([outa[0]]); t_pb = (time.time()-t0)*1000
        kv = list(outa[1:]) + list(outb)
        state = ref_inputs["inputs_noise.npy"].copy()
        t0 = time.time()
        if opt:
            for j, arr in enumerate(kv):      # K/V 驻留: 只设一次
                m_act.set_input(2 + j, arr)
        step_ms = []
        for i in range(H):
            tt = 1.0 - i / 10.0
            frac = np.arange(512, dtype=np.float64) / 511
            phase = tt * 2 * np.pi / (4e-3 * 1000.0 ** frac)
            t_emb = np.concatenate([np.sin(phase), np.cos(phase)])[None, :].astype(np.float32)
            s0 = time.time()
            m_act.set_input(0, state)
            m_act.set_input(1, t_emb)
            if not opt:
                for j, arr in enumerate(kv):
                    m_act.set_input(2 + j, arr)
            v = m_act.run_now()[0]
            state = state + v * DT
            step_ms.append((time.time()-s0)*1000)
        t_act = (time.time()-t0)*1000
        return state, {"vision_ms": t_vis, "prefix_a_ms": t_pa, "prefix_b_ms": t_pb,
                       "action_10step_ms": t_act, "step_mean_ms": float(np.mean(step_ms)),
                       "total_ms": t_vis + t_pa + t_pb + t_act}

    print("\n== 优化前(每步全量传 38 路输入) ==")
    st0, t0_ = infer(opt=False)
    err0 = np.abs(st0.astype(np.float64) - gold)
    print(f"total={t0_['total_ms']:.0f}ms 动作10步={t0_['action_10step_ms']:.0f}ms(步均 {t0_['step_mean_ms']:.0f}ms) rel_l2={np.linalg.norm(st0-gold)/np.linalg.norm(gold):.2e}")

    print("\n== 优化后(K/V 驻留, 每步只传 state+t_emb) ==")
    for r in range(3):
        st1, t1_ = infer(opt=True)
        rel = float(np.linalg.norm(st1.astype(np.float64) - gold) / np.linalg.norm(gold))
        cos = float((st1.ravel() * gold.ravel()).sum() / (np.linalg.norm(st1) * np.linalg.norm(gold)))
        print(f"#{r+1}: total={t1_['total_ms']:.0f}ms 动作10步={t1_['action_10step_ms']:.0f}ms(步均 {t1_['step_mean_ms']:.0f}ms) rel_l2={rel:.2e} cosine={cos:.6f}")

    result = {
        "load_s": round(load_s, 2),
        "before": {"total_ms": t0_["total_ms"], "action_10step_ms": t0_["action_10step_ms"],
                   "step_mean_ms": t0_["step_mean_ms"],
                   "rel_l2": float(np.linalg.norm(st0-gold)/np.linalg.norm(gold))},
        "after": {"total_ms": t1_["total_ms"], "action_10step_ms": t1_["action_10step_ms"],
                  "step_mean_ms": t1_["step_mean_ms"], "rel_l2": rel, "cosine": cos},
        "speedup": round(t0_["total_ms"] / t1_["total_ms"], 2),
        "action_speedup": round(t0_["action_10step_ms"] / t1_["action_10step_ms"], 2),
    }
    json.dump({"kv_resident_opt": result},
              open(f"{OUT}/opt_kv_resident.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n加速比: 全程 {result['speedup']}x, 动作循环 {result['action_speedup']}x")
    print("已存:", f"{OUT}/opt_kv_resident.json")


if __name__ == "__main__":
    main()
